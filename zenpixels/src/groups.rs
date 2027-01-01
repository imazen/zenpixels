//! Unified dynamic primary signals (`ImageSignal` / `ImageSignalView<'a>`), zero-allocation
//! static gain-map pairs (`GainMapImage` / `GainMapView<'a>`), and multi-sidecar containers
//! (`ImageBuf` / `ImageView<'a>`, `PlaneGroupBuf` / `PlaneGroupView<'a>`).
//!
//! Replaces PR #188's generic `Raster<B, S, G>` algebra: `ImageBuf::as_view()` is **O(1),
//! infallible, and performs zero heap allocations**, and `GainMapView<'a>` borrows base + map
//! on the stack with zero `Vec` or `Arc` allocation.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::iter::FusedIterator;
use whereat::At;

use crate::claims::SampleClaims;
use crate::color::{
    AlphaMode, ColorOrigin, ColorSpace, GainMapColorSpace, GainMapMetadata, HdrMetadata,
};
use crate::layout::{BitPacking, ChannelOrder, PixelRect, PlaneRole, SampleType};
use crate::orientation::Orientation;
use crate::pixel::{PixelBuf, PixelView};
use crate::pixel_ops::{BufferError, err_at};
use crate::planar::{PlanarBuf, PlanarView};

/// Spatial registration of an auxiliary signal relative to the primary image grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GridRegistration {
    /// Identical dimensions and coordinates; spatial crops apply in lockstep.
    CoSited,
    /// Independent dimensions with no declared pixel mapping; spatial crops refuse this group.
    Unregistered,
    /// Pixel-center proportional mapping across the complete primary extent (e.g. 1/4-res gain map).
    Proportional,
}

/// Physical interpretation of depth values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DepthKind {
    /// Linear distance values in caller-declared units.
    Linear,
    /// Inverse depth / disparity values.
    Disparity,
    /// Depth with no declared distance or disparity convention.
    Unspecified,
}

/// Physical interpretation of matte samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MatteKind {
    /// Foreground opacity / coverage.
    Foreground,
    /// Semantic segmentation labels.
    Segmentation,
    /// Selection coverage, independent of display alpha.
    Selection,
}

/// Meaning of one numerical [channel](GroupRole::Channel). The primary
/// retains its own color and alpha interpretation. Keeping a channel never
/// instructs a consumer to composite it or change the primary's color model.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum ChannelKind {
    /// Opacity with its declared association (straight, premultiplied or opaque).
    Alpha(AlphaMode),
    /// Depth or disparity.
    Depth(DepthKind),
    /// Selection, coverage or labels.
    Matte(MatteKind),
    /// Ink coverage with the same interpretation as [an ink plate](GroupRole::SpotColor).
    SpotColor {
        /// Finite linear RGBA ink parameters.
        linear_rgba: [f32; 4],
        /// Whether the ink has already contributed to the primary.
        applied: bool,
    },
    /// Black/key ink coverage. This alone does not establish a CMYK profile.
    Black {
        /// When true the nominal maximum means no ink. Otherwise zero means no ink.
        inverted: bool,
    },
    /// Color filter array component, carrying its filter index without assuming RGB.
    Cfa {
        /// Filter index, independent of the channel's identity in the image.
        channel: u32,
    },
    /// Thermal / radiance values.
    Thermal,
    /// Numerical samples with no known interpretation. Source codes stay with the codec.
    Unknown,
}

/// Semantic role of an auxiliary signal attached to [`ImageBuf`] / [`ImageView<'a>`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum GroupRole {
    /// ISO 21496-1 gain map with optional alternate application color space.
    #[non_exhaustive]
    GainMap {
        /// Validated rational ISO 21496-1 metadata.
        metadata: GainMapMetadata,
        /// Alternate application color interpretation (required when `application_space() == Alternate`).
        alternate_color: Option<ColorSpace>,
    },
    /// Depth or disparity map.
    #[non_exhaustive]
    Depth {
        /// Numerical depth interpretation.
        kind: DepthKind,
    },
    /// Selection, foreground or semantic segmentation matte.
    #[non_exhaustive]
    Matte {
        /// Matte interpretation.
        kind: MatteKind,
    },
    /// Named spot-color ink plate.
    #[non_exhaustive]
    SpotColor {
        /// Linear RGBA ink color.
        linear_rgba: [f32; 4],
        /// Whether the ink has already been composited into the primary image.
        applied: bool,
    },
    /// Thermal / radiance map.
    Thermal,
    /// One independently addressable scalar channel. Unlike a whole auxiliary
    /// image, this requires untagged single-component storage. The channel
    /// kind supplies its meaning, even when several channels share that kind.
    #[non_exhaustive]
    Channel {
        /// Unique among channels in this image, independent of group order.
        /// May be sparse. No continuity across animation frames is implied.
        index: u32,
        /// Interpretation of the stored samples.
        kind: ChannelKind,
        /// Optional untrusted label. Names may repeat and may contain private data.
        name: Option<Arc<str>>,
    },
    /// Application-defined numerical signal.
    #[non_exhaustive]
    Data {
        /// Stable application identifier.
        id: u16,
        /// Optional application name.
        name: Option<Arc<str>>,
    },
}

impl GroupRole {
    /// Construct a [`GroupRole::GainMap`] variant.
    #[inline]
    #[must_use]
    pub const fn gain_map(metadata: GainMapMetadata, alternate_color: Option<ColorSpace>) -> Self {
        Self::GainMap {
            metadata,
            alternate_color,
        }
    }

    /// Construct a [`GroupRole::Depth`] variant.
    #[inline]
    #[must_use]
    pub const fn depth(kind: DepthKind) -> Self {
        Self::Depth { kind }
    }

    /// Construct a [`GroupRole::Matte`] variant.
    #[inline]
    #[must_use]
    pub const fn matte(kind: MatteKind) -> Self {
        Self::Matte { kind }
    }

    /// Construct a [`GroupRole::SpotColor`] variant.
    #[inline]
    #[must_use]
    pub const fn spot_color(linear_rgba: [f32; 4], applied: bool) -> Self {
        Self::SpotColor {
            linear_rgba,
            applied,
        }
    }

    /// Identify a scalar channel stored as an untagged single-component
    /// pixel buffer or one full-resolution [generic plane](PlaneRole::Generic).
    /// The index is separate from application
    /// [data IDs](GroupRole::Data) and survives filtering and reordering.
    #[inline]
    #[must_use]
    pub const fn channel(index: u32, kind: ChannelKind, name: Option<Arc<str>>) -> Self {
        Self::Channel { index, kind, name }
    }

    /// Construct a [`GroupRole::Data`] variant.
    #[inline]
    #[must_use]
    pub const fn data(id: u16, name: Option<Arc<str>>) -> Self {
        Self::Data { id, name }
    }
}

/// Owned dynamic primary signal: either interleaved [`PixelBuf`] or multi-plane [`PlanarBuf`]
/// (each supporting both single-slab and intrinsic horizontal bands).
#[derive(Clone, Debug)]
pub enum ImageSignal {
    /// Packed color pixels (single-slab or banded).
    Packed(PixelBuf),
    /// Multi-plane primary image (YCbCr, NV12, P010, planar RGB/Oklab; single or co-banded).
    Planar(PlanarBuf),
}

impl ImageSignal {
    /// Stored width in pixels (`const fn`).
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        match self {
            Self::Packed(p) => p.width(),
            Self::Planar(p) => p.width(),
        }
    }

    /// Stored height in rows (`const fn`).
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        match self {
            Self::Packed(p) => p.height(),
            Self::Planar(p) => p.height(),
        }
    }

    /// `(width, height)`.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width(), self.height())
    }

    /// Pending display orientation.
    #[inline]
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        match self {
            Self::Packed(p) => p.orientation(),
            Self::Planar(p) => p.orientation(),
        }
    }

    /// Display dimensions after pending orientation.
    #[inline]
    #[must_use]
    pub const fn display_dimensions(&self) -> (u32, u32) {
        self.orientation()
            .output_dimensions(self.width(), self.height())
    }

    /// Set pending orientation (builder).
    #[inline]
    #[must_use]
    pub fn with_orientation(mut self, o: Orientation) -> Self {
        self.set_orientation(o);
        self
    }

    /// Set pending orientation in place.
    #[inline]
    pub fn set_orientation(&mut self, o: Orientation) {
        match self {
            Self::Packed(p) => p.set_orientation(o),
            Self::Planar(p) => p.set_orientation(o),
        }
    }

    /// Borrow HDR metadata if non-empty.
    #[inline]
    #[must_use]
    pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
        match self {
            Self::Packed(p) => p.hdr_ref(),
            Self::Planar(p) => p.hdr_ref(),
        }
    }

    /// HDR metadata by value.
    #[inline]
    #[must_use]
    pub fn hdr(&self) -> HdrMetadata {
        match self {
            Self::Packed(p) => p.hdr(),
            Self::Planar(p) => p.hdr(),
        }
    }

    /// Borrow original container provenance.
    #[inline]
    #[must_use]
    pub fn origin(&self) -> Option<&ColorOrigin> {
        match self {
            Self::Packed(p) => Some(p.origin()),
            Self::Planar(p) => p.origin(),
        }
    }

    /// Attached sample claims.
    #[inline]
    #[must_use]
    pub const fn attached_claims(&self) -> SampleClaims {
        match self {
            Self::Packed(p) => p.attached_claims(),
            Self::Planar(p) => p.attached_claims(),
        }
    }

    /// Borrow as a zero-allocation covariant [`ImageSignalView<'_>`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> ImageSignalView<'_> {
        match self {
            Self::Packed(p) => ImageSignalView::Packed(p.as_view()),
            Self::Planar(p) => ImageSignalView::Planar(p.as_view()),
        }
    }

    /// Borrow as packed `&PixelBuf` if `Packed`.
    #[inline]
    #[must_use]
    pub fn as_packed(&self) -> Option<&PixelBuf> {
        match self {
            Self::Packed(p) => Some(p),
            Self::Planar(_) => None,
        }
    }

    /// Borrow as planar `&PlanarBuf` if `Planar`.
    #[inline]
    #[must_use]
    pub fn as_planar(&self) -> Option<&PlanarBuf> {
        match self {
            Self::Planar(p) => Some(p),
            Self::Packed(_) => None,
        }
    }

    /// Borrow as mutable packed `&mut PixelBuf` if `Packed`.
    #[inline]
    #[must_use]
    pub fn as_packed_mut(&mut self) -> Option<&mut PixelBuf> {
        match self {
            Self::Packed(p) => Some(p),
            Self::Planar(_) => None,
        }
    }

    /// Borrow as mutable planar `&mut PlanarBuf` if `Planar`.
    #[inline]
    #[must_use]
    pub fn as_planar_mut(&mut self) -> Option<&mut PlanarBuf> {
        match self {
            Self::Planar(p) => Some(p),
            Self::Packed(_) => None,
        }
    }

    /// Consume into [`PixelBuf`] if `Packed`.
    #[allow(clippy::result_large_err)]
    #[inline]
    pub fn into_packed(self) -> Result<PixelBuf, Self> {
        match self {
            Self::Packed(p) => Ok(p),
            other => Err(other),
        }
    }

    /// Consume into [`PlanarBuf`] if `Planar`.
    #[allow(clippy::result_large_err)]
    #[inline]
    pub fn into_planar(self) -> Result<PlanarBuf, Self> {
        match self {
            Self::Planar(p) => Ok(p),
            other => Err(other),
        }
    }

    /// Zero-copy owned crop.
    pub fn into_crop(self, rect: PixelRect) -> Result<Self, At<BufferError>> {
        match self {
            Self::Packed(p) => Ok(Self::Packed(p.into_crop(rect)?)),
            Self::Planar(p) => Ok(Self::Planar(p.into_crop(rect)?)),
        }
    }
}

impl From<PixelBuf> for ImageSignal {
    #[inline]
    fn from(p: PixelBuf) -> Self {
        Self::Packed(p)
    }
}

impl From<PlanarBuf> for ImageSignal {
    #[inline]
    fn from(p: PlanarBuf) -> Self {
        Self::Planar(p)
    }
}

/// Borrowed covariant dynamic primary signal (`Packed(PixelView<'a>) | Planar(PlanarView<'a>)`).
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // PlanarView is intentionally stack-inline for zero-alloc borrowing
pub enum ImageSignalView<'a> {
    /// Packed color pixels (single-slab or banded).
    Packed(PixelView<'a>),
    /// Multi-plane primary image (single or co-banded).
    Planar(PlanarView<'a>),
}

impl<'a> ImageSignalView<'a> {
    /// Stored width in pixels (`const fn`).
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        match self {
            Self::Packed(p) => p.width(),
            Self::Planar(p) => p.width(),
        }
    }

    /// Stored height in rows (`const fn`).
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        match self {
            Self::Packed(p) => p.height(),
            Self::Planar(p) => p.height(),
        }
    }

    /// `(width, height)`.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width(), self.height())
    }

    /// Pending orientation.
    #[inline]
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        match self {
            Self::Packed(p) => p.orientation(),
            Self::Planar(p) => p.orientation(),
        }
    }

    /// Display dimensions after pending orientation.
    #[inline]
    #[must_use]
    pub const fn display_dimensions(&self) -> (u32, u32) {
        self.orientation()
            .output_dimensions(self.width(), self.height())
    }

    /// Borrow HDR metadata if non-empty.
    #[inline]
    #[must_use]
    pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
        match self {
            Self::Packed(p) => p.hdr_ref(),
            Self::Planar(p) => p.hdr_ref(),
        }
    }

    /// HDR metadata by value.
    #[inline]
    #[must_use]
    pub fn hdr(&self) -> HdrMetadata {
        match self {
            Self::Packed(p) => p.hdr(),
            Self::Planar(p) => p.hdr(),
        }
    }

    /// Borrow original container provenance.
    #[inline]
    #[must_use]
    pub fn origin(&self) -> Option<&ColorOrigin> {
        match self {
            Self::Packed(p) => p.origin(),
            Self::Planar(p) => p.origin(),
        }
    }

    /// Attached sample claims.
    #[inline]
    #[must_use]
    pub const fn attached_claims(&self) -> SampleClaims {
        match self {
            Self::Packed(p) => p.attached_claims(),
            Self::Planar(p) => p.attached_claims(),
        }
    }

    /// Borrow as `&PixelView<'a>` if `Packed`.
    #[inline]
    #[must_use]
    pub fn as_packed(&self) -> Option<&PixelView<'a>> {
        match self {
            Self::Packed(p) => Some(p),
            Self::Planar(_) => None,
        }
    }

    /// Consume into `PixelView<'a>` if `Packed`.
    #[inline]
    #[must_use]
    pub fn into_packed(self) -> Option<PixelView<'a>> {
        match self {
            Self::Packed(p) => Some(p),
            Self::Planar(_) => None,
        }
    }

    /// Borrow as `&PlanarView<'a>` if `Planar`.
    #[inline]
    #[must_use]
    pub fn as_planar(&self) -> Option<&PlanarView<'a>> {
        match self {
            Self::Planar(p) => Some(p),
            Self::Packed(_) => None,
        }
    }

    /// Consume into `PlanarView<'a>` if `Planar`.
    #[inline]
    #[must_use]
    pub fn into_planar(self) -> Option<PlanarView<'a>> {
        match self {
            Self::Planar(p) => Some(p),
            Self::Packed(_) => None,
        }
    }

    /// Zero-allocation crop.
    pub fn crop(&self, rect: PixelRect) -> Result<Self, At<BufferError>> {
        match self {
            Self::Packed(p) => Ok(Self::Packed(p.crop(rect)?)),
            Self::Planar(p) => Ok(Self::Planar(p.crop(rect)?)),
        }
    }

    /// Set pending orientation on the view.
    #[inline]
    #[must_use]
    pub fn with_orientation(self, o: Orientation) -> Self {
        match self {
            Self::Packed(p) => Self::Packed(p.with_orientation(o)),
            Self::Planar(p) => Self::Planar(p.with_orientation(o)),
        }
    }
}

impl<'a> From<PixelView<'a>> for ImageSignalView<'a> {
    #[inline]
    fn from(p: PixelView<'a>) -> Self {
        Self::Packed(p)
    }
}

impl<'a> From<PlanarView<'a>> for ImageSignalView<'a> {
    #[inline]
    fn from(p: PlanarView<'a>) -> Self {
        Self::Planar(p)
    }
}

/// One owned auxiliary signal group inside [`ImageBuf`].
#[derive(Clone, Debug)]
pub struct PlaneGroupBuf {
    role: GroupRole,
    registration: GridRegistration,
    signal: ImageSignal,
}

impl PlaneGroupBuf {
    /// Construct an owned auxiliary group.
    #[inline]
    #[must_use]
    pub fn new(
        role: GroupRole,
        registration: GridRegistration,
        signal: impl Into<ImageSignal>,
    ) -> Self {
        Self {
            role,
            registration,
            signal: signal.into(),
        }
    }

    /// Auxiliary role.
    #[inline]
    #[must_use]
    pub fn role(&self) -> &GroupRole {
        &self.role
    }

    /// Spatial registration relative to primary.
    #[inline]
    #[must_use]
    pub const fn registration(&self) -> GridRegistration {
        self.registration
    }

    /// Auxiliary signal.
    #[inline]
    #[must_use]
    pub fn signal(&self) -> &ImageSignal {
        &self.signal
    }

    /// Mutably borrow the auxiliary signal.
    #[inline]
    #[must_use]
    pub fn signal_mut(&mut self) -> &mut ImageSignal {
        &mut self.signal
    }

    /// Consume into the underlying auxiliary [`ImageSignal`].
    #[inline]
    #[must_use]
    pub fn into_signal(self) -> ImageSignal {
        self.signal
    }

    /// Borrow as a [`PlaneGroupView<'_>`] with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> PlaneGroupView<'_> {
        PlaneGroupView {
            role: self.role.clone(),
            registration: self.registration,
            signal: self.signal.as_view(),
        }
    }
}

/// One borrowed auxiliary signal group (covariant in `'a`, constructible on the stack).
#[derive(Clone, Debug)]
pub struct PlaneGroupView<'a> {
    role: GroupRole,
    registration: GridRegistration,
    signal: ImageSignalView<'a>,
}

impl<'a> PlaneGroupView<'a> {
    /// Construct a borrowed auxiliary group on the stack (0 heap allocations).
    #[inline]
    #[must_use]
    pub fn new(
        role: GroupRole,
        registration: GridRegistration,
        signal: impl Into<ImageSignalView<'a>>,
    ) -> Self {
        Self {
            role,
            registration,
            signal: signal.into(),
        }
    }

    /// Convenience constructor for a depth/disparity auxiliary group.
    #[inline]
    #[must_use]
    pub fn depth(
        signal: impl Into<ImageSignalView<'a>>,
        kind: DepthKind,
        registration: GridRegistration,
    ) -> Self {
        Self::new(GroupRole::Depth { kind }, registration, signal)
    }

    /// Convenience constructor for a matte auxiliary group.
    #[inline]
    #[must_use]
    pub fn matte(
        signal: impl Into<ImageSignalView<'a>>,
        kind: MatteKind,
        registration: GridRegistration,
    ) -> Self {
        Self::new(GroupRole::Matte { kind }, registration, signal)
    }

    /// Auxiliary role.
    #[inline]
    #[must_use]
    pub fn role(&self) -> &GroupRole {
        &self.role
    }

    /// Spatial registration.
    #[inline]
    #[must_use]
    pub const fn registration(&self) -> GridRegistration {
        self.registration
    }

    /// Borrowed auxiliary signal.
    #[inline]
    #[must_use]
    pub fn signal(&self) -> &ImageSignalView<'a> {
        &self.signal
    }
}

/// Check whether two auxiliary group roles conflict (at most one per kind except
/// spot colors, distinct data IDs and distinct scalar channel indices).
fn same_group_role(a: &GroupRole, b: &GroupRole) -> bool {
    match (a, b) {
        (GroupRole::Channel { index: a, .. }, GroupRole::Channel { index: b, .. }) => a == b,
        (GroupRole::Data { id: a, .. }, GroupRole::Data { id: b, .. }) => a == b,
        (GroupRole::SpotColor { .. }, GroupRole::SpotColor { .. }) => false,
        _ => core::mem::discriminant(a) == core::mem::discriminant(b),
    }
}

/// Allowed sample storage for ISO 21496-1 numeric gain maps.
fn gain_layout(s: SampleType, p: BitPacking) -> bool {
    matches!(s, SampleType::U8 | SampleType::U16 | SampleType::F32)
        && matches!(
            p,
            BitPacking::Full | BitPacking::Lsb { .. } | BitPacking::Msb { .. }
        )
}

/// Check whether a color space is a valid RGB/Gray/1-or-3-ch-ICC base or alternate space.
fn is_valid_gain_map_color_space(c: &ColorSpace) -> bool {
    matches!(
        c,
        ColorSpace::Rgb { .. }
            | ColorSpace::RgbCustom { .. }
            | ColorSpace::Gray { .. }
            | ColorSpace::Icc {
                color_channels: 1 | 3,
                ..
            }
    )
}

/// Validate gain-map metadata, base/map color & sample layouts, alternate color, and orientation.
fn validate_gain_map_pair(
    base: &ImageSignalView<'_>,
    map: &ImageSignalView<'_>,
    metadata: &GainMapMetadata,
    alternate_color: Option<&ColorSpace>,
) -> Result<GridRegistration, At<BufferError>> {
    if base.orientation() != map.orientation() {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    if !metadata.is_valid() {
        return Err(err_at(BufferError::InvalidGainMapMetadata));
    }
    let base_color = match base {
        ImageSignalView::Packed(p) => Some(p.format().color()),
        ImageSignalView::Planar(p) => p.color(),
    };
    let base_ok = base_color.is_some_and(is_valid_gain_map_color_space);
    let planar_base = matches!(
        base,
        ImageSignalView::Planar(p) if p.planes().iter().any(|pl| pl.format().role() == PlaneRole::Y)
    );
    if !base_ok && !planar_base {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    match map {
        ImageSignalView::Packed(p) => {
            if !matches!(
                p.format().color(),
                ColorSpace::Untagged {
                    total_channels: 1 | 3,
                    alpha: AlphaMode::None
                }
            ) {
                return Err(err_at(BufferError::IncompatibleLayout));
            }
            let l = p.format().layout();
            if !matches!(
                l.order(),
                ChannelOrder::Gray | ChannelOrder::Rgb | ChannelOrder::Generic(1 | 3)
            ) || !gain_layout(l.sample(), l.packing())
            {
                return Err(err_at(BufferError::IncompatibleLayout));
            }
        }
        ImageSignalView::Planar(p) => {
            if !matches!(
                p.color(),
                None | Some(ColorSpace::Untagged {
                    total_channels: 1 | 3,
                    alpha: AlphaMode::None
                })
            ) {
                return Err(err_at(BufferError::IncompatibleLayout));
            }
            let total_components: usize = p
                .planes()
                .iter()
                .map(|pl| usize::from(pl.format().components()))
                .sum();
            if !matches!(total_components, 1 | 3)
                || p.planes().iter().any(|pl| {
                    !gain_layout(pl.format().sample(), pl.format().packing())
                        || pl.format().role() == PlaneRole::Alpha
                })
            {
                return Err(err_at(BufferError::IncompatibleLayout));
            }
        }
    }
    if metadata.application_space() == GainMapColorSpace::Alternate && alternate_color.is_none() {
        return Err(err_at(BufferError::InvalidGainMapMetadata));
    }
    if let Some(c) = alternate_color {
        if !is_valid_gain_map_color_space(c) {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
    }
    let registration = if base.size() == map.size() {
        GridRegistration::CoSited
    } else {
        GridRegistration::Proportional
    };
    Ok(registration)
}

// The numerical samples have no transfer function or embedded alpha.
// Planar validation requires a full-resolution plane. A lone generic plane is scalar.
fn scalar_channel(signal: &ImageSignalView<'_>) -> bool {
    let untagged = ColorSpace::untagged(1, AlphaMode::None);
    match signal {
        ImageSignalView::Packed(p) => p.format().color() == &untagged,
        ImageSignalView::Planar(p) => {
            p.color().is_none_or(|c| c == &untagged)
                && matches!(p.planes(), [plane] if plane.format().role().is_generic())
        }
    }
}

/// Validate a single auxiliary group against the primary signal.
fn validate_group_signal(
    primary: &ImageSignalView<'_>,
    role: &GroupRole,
    registration: GridRegistration,
    signal: &ImageSignalView<'_>,
) -> Result<(), At<BufferError>> {
    if primary.orientation() != signal.orientation()
        || (registration == GridRegistration::CoSited && primary.size() != signal.size())
    {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    if let GroupRole::Channel { kind, .. } = role {
        if !scalar_channel(signal)
            || matches!(
                kind,
                ChannelKind::Alpha(AlphaMode::None | AlphaMode::Undefined)
            )
        {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
    }
    if let GroupRole::SpotColor { linear_rgba, .. }
    | GroupRole::Channel {
        kind: ChannelKind::SpotColor { linear_rgba, .. },
        ..
    } = role
    {
        if linear_rgba.iter().any(|v| !v.is_finite()) {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
    }
    if let GroupRole::GainMap {
        metadata,
        alternate_color,
    } = role
    {
        // Also checked by zenpixels-convert for older versions of this crate.
        let expected = validate_gain_map_pair(primary, signal, metadata, alternate_color.as_ref())?;
        if registration != expected {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
    }
    Ok(())
}

/// Owned static zero-`Vec` ISO 21496-1 / UltraHDR dual-layer HDR carrier over packed OR planar
/// [`ImageSignal`] layers.
#[derive(Clone, Debug)]
pub struct GainMapImage {
    base: ImageSignal,
    gain_map: ImageSignal,
    metadata: GainMapMetadata,
    alternate_color: Option<ColorSpace>,
    registration: GridRegistration,
}

impl GainMapImage {
    /// Construct and validate a dual-layer gain-map image (`base` and `gain_map` must declare
    /// matching pending orientations).
    pub fn new(
        base: impl Into<ImageSignal>,
        gain_map: impl Into<ImageSignal>,
        metadata: GainMapMetadata,
        alternate_color: Option<ColorSpace>,
    ) -> Result<Self, At<BufferError>> {
        let base = base.into();
        let gain_map = gain_map.into();
        let registration = validate_gain_map_pair(
            &base.as_view(),
            &gain_map.as_view(),
            &metadata,
            alternate_color.as_ref(),
        )?;
        Ok(Self {
            base,
            gain_map,
            metadata,
            alternate_color,
            registration,
        })
    }

    /// Infallible base rendition.
    #[inline]
    #[must_use]
    pub fn base(&self) -> &ImageSignal {
        &self.base
    }

    /// Infallible numeric gain map.
    #[inline]
    #[must_use]
    pub fn gain_map(&self) -> &ImageSignal {
        &self.gain_map
    }

    /// Validated ISO 21496-1 metadata.
    #[inline]
    #[must_use]
    pub const fn metadata(&self) -> &GainMapMetadata {
        &self.metadata
    }

    /// Optional alternate application color space.
    #[inline]
    #[must_use]
    pub fn alternate_color(&self) -> Option<&ColorSpace> {
        self.alternate_color.as_ref()
    }

    /// Spatial registration (`CoSited` when equal dimensions, else `Proportional`).
    #[inline]
    #[must_use]
    pub const fn registration(&self) -> GridRegistration {
        self.registration
    }

    /// Shared pending orientation.
    #[inline]
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        self.base.orientation()
    }

    /// Borrow as a zero-allocation stack [`GainMapView<'_>`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> GainMapView<'_> {
        GainMapView {
            base: self.base.as_view(),
            gain_map: self.gain_map.as_view(),
            metadata: self.metadata.clone(),
            alternate_color: self.alternate_color.clone(),
            registration: self.registration,
        }
    }

    /// Decompose into `(base, gain_map, metadata, alternate_color)`.
    #[inline]
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (
        ImageSignal,
        ImageSignal,
        GainMapMetadata,
        Option<ColorSpace>,
    ) {
        (
            self.base,
            self.gain_map,
            self.metadata,
            self.alternate_color,
        )
    }
}

/// Zero-allocation stack-borrowed ISO 21496-1 / UltraHDR dual-layer HDR pair (covariant in `'a`).
#[derive(Clone, Debug)]
pub struct GainMapView<'a> {
    base: ImageSignalView<'a>,
    gain_map: ImageSignalView<'a>,
    metadata: GainMapMetadata,
    alternate_color: Option<ColorSpace>,
    registration: GridRegistration,
}

impl<'a> GainMapView<'a> {
    /// Construct and validate a zero-allocation borrowed gain-map pair (`base` and `gain_map`
    /// must declare matching pending orientations).
    pub fn new(
        base: impl Into<ImageSignalView<'a>>,
        gain_map: impl Into<ImageSignalView<'a>>,
        metadata: GainMapMetadata,
        alternate_color: Option<ColorSpace>,
    ) -> Result<Self, At<BufferError>> {
        let base = base.into();
        let gain_map = gain_map.into();
        let registration =
            validate_gain_map_pair(&base, &gain_map, &metadata, alternate_color.as_ref())?;
        Ok(Self {
            base,
            gain_map,
            metadata,
            alternate_color,
            registration,
        })
    }

    /// Infallible borrowed base rendition.
    #[inline]
    #[must_use]
    pub fn base(&self) -> &ImageSignalView<'a> {
        &self.base
    }

    /// Infallible borrowed gain map.
    #[inline]
    #[must_use]
    pub fn gain_map(&self) -> &ImageSignalView<'a> {
        &self.gain_map
    }

    /// Validated ISO 21496-1 metadata.
    #[inline]
    #[must_use]
    pub const fn metadata(&self) -> &GainMapMetadata {
        &self.metadata
    }

    /// Optional alternate application color space.
    #[inline]
    #[must_use]
    pub fn alternate_color(&self) -> Option<&ColorSpace> {
        self.alternate_color.as_ref()
    }

    /// Spatial registration (`CoSited` or `Proportional`).
    #[inline]
    #[must_use]
    pub const fn registration(&self) -> GridRegistration {
        self.registration
    }

    /// Shared pending orientation.
    #[inline]
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        self.base.orientation()
    }
}

/// Owned cross-codec container combining a primary [`ImageSignal`] (`Packed` or `Planar`)
/// with `0..N` registered [`PlaneGroupBuf`] auxiliaries. See [`GroupRole`].
#[derive(Clone, Debug)]
pub struct ImageBuf {
    primary: ImageSignal,
    groups: Vec<PlaneGroupBuf>,
}

impl ImageBuf {
    /// Wrap a primary signal (`PixelBuf`, `PlanarBuf`, or `ImageSignal`) with zero group allocations.
    #[inline]
    #[must_use]
    pub fn from_primary(primary: impl Into<ImageSignal>) -> Self {
        Self {
            primary: primary.into(),
            groups: Vec::new(),
        }
    }

    /// Construct an [`ImageBuf`] containing a primary signal and one validated ISO 21496-1 gain map.
    pub fn with_gain_map(
        base: impl Into<ImageSignal>,
        gain_map: impl Into<ImageSignal>,
        metadata: GainMapMetadata,
        alternate_color: Option<ColorSpace>,
    ) -> Result<Self, At<BufferError>> {
        let gm = GainMapImage::new(base, gain_map, metadata, alternate_color)?;
        Ok(Self::from(gm))
    }

    /// Validate and attach an auxiliary group (failure leaves existing groups intact).
    pub fn add_group(
        &mut self,
        role: GroupRole,
        registration: GridRegistration,
        signal: impl Into<ImageSignal>,
    ) -> Result<(), At<BufferError>> {
        let signal = signal.into();
        validate_group_signal(
            &self.primary.as_view(),
            &role,
            registration,
            &signal.as_view(),
        )?;
        if self.groups.iter().any(|g| same_group_role(&g.role, &role)) {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        self.groups
            .try_reserve(1)
            .map_err(|_| err_at(BufferError::AllocationFailed))?;
        self.groups.push(PlaneGroupBuf {
            role,
            registration,
            signal,
        });
        Ok(())
    }

    /// Stored primary width.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.primary.width()
    }

    /// Stored primary height.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.primary.height()
    }

    /// Stored primary dimensions.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        self.primary.size()
    }

    /// Borrow primary signal.
    #[inline]
    #[must_use]
    pub fn primary(&self) -> &ImageSignal {
        &self.primary
    }

    /// Borrow the only signal, or return `None` when any group would be lost.
    /// For intentional primary-only streaming use `image.primary().strips(rows)`.
    #[must_use]
    pub fn single_signal(&self) -> Option<&ImageSignal> {
        (self.group_count() == 0).then(|| self.primary())
    }

    /// Borrow auxiliary groups slice.
    #[inline]
    #[must_use]
    pub fn groups(&self) -> &[PlaneGroupBuf] {
        &self.groups
    }

    /// Number of attached auxiliary groups.
    #[inline]
    #[must_use]
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    /// Pending orientation shared by primary and auxiliary signals.
    #[inline]
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        self.primary.orientation()
    }

    /// Display dimensions after pending orientation.
    #[inline]
    #[must_use]
    pub const fn display_dimensions(&self) -> (u32, u32) {
        self.primary.display_dimensions()
    }

    /// Set orientation across primary and all auxiliary signals together.
    #[must_use]
    pub fn with_orientation(mut self, o: Orientation) -> Self {
        self.primary.set_orientation(o);
        for g in &mut self.groups {
            g.signal.set_orientation(o);
        }
        self
    }

    /// Compose orientation across primary and all auxiliary signals together.
    #[must_use]
    pub fn compose_orientation(self, delta: Orientation) -> Self {
        let next = self.orientation().then(delta);
        self.with_orientation(next)
    }

    /// O(1), **infallible, zero-allocation** borrow of primary signal + all auxiliary groups.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> ImageView<'_> {
        let groups = if self.groups.is_empty() {
            GroupSlice::Empty
        } else {
            GroupSlice::OwnedRef {
                groups: &self.groups,
                crop: None,
            }
        };
        ImageView {
            primary: self.primary.as_view(),
            groups,
        }
    }

    /// Project the first attached ISO 21496-1 gain map as a static [`GainMapView<'_>`].
    #[inline]
    #[must_use]
    pub fn gain_map(&self) -> Option<GainMapView<'_>> {
        self.as_view().gain_map()
    }

    /// Decompose into `(primary, groups)`.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (ImageSignal, Vec<PlaneGroupBuf>) {
        (self.primary, self.groups)
    }

    /// Reconstruct from `(primary, groups)` after validating registration and orientation.
    pub fn from_parts(
        primary: ImageSignal,
        groups: Vec<PlaneGroupBuf>,
    ) -> Result<Self, At<BufferError>> {
        let mut out = Self::from_primary(primary);
        for g in groups {
            out.add_group(g.role, g.registration, g.signal)?;
        }
        Ok(out)
    }
}

impl From<PixelBuf> for ImageBuf {
    #[inline]
    fn from(p: PixelBuf) -> Self {
        Self::from_primary(p)
    }
}

impl From<PlanarBuf> for ImageBuf {
    #[inline]
    fn from(p: PlanarBuf) -> Self {
        Self::from_primary(p)
    }
}

impl From<GainMapImage> for ImageBuf {
    fn from(gm: GainMapImage) -> Self {
        let role = GroupRole::GainMap {
            metadata: gm.metadata,
            alternate_color: gm.alternate_color,
        };
        Self {
            primary: gm.base,
            groups: alloc::vec![PlaneGroupBuf {
                role,
                registration: gm.registration,
                signal: gm.gain_map,
            }],
        }
    }
}

/// Private zero-allocation group backing inside [`ImageView<'a>`].
#[derive(Clone, Copy, Debug)]
enum GroupSlice<'a> {
    Empty,
    OwnedRef {
        groups: &'a [PlaneGroupBuf],
        crop: Option<PixelRect>,
    },
    Borrowed {
        groups: &'a [PlaneGroupView<'a>],
        crop: Option<PixelRect>,
    },
}

/// Zero-allocation borrowed view of a primary [`ImageSignalView<'a>`] plus `0..N`
/// auxiliary groups (covariant in `'a`).
#[derive(Clone, Debug)]
pub struct ImageView<'a> {
    primary: ImageSignalView<'a>,
    groups: GroupSlice<'a>,
}

impl<'a> ImageView<'a> {
    /// Wrap a primary signal with zero auxiliary groups (0 heap allocs).
    #[inline]
    #[must_use]
    pub fn from_primary(primary: impl Into<ImageSignalView<'a>>) -> Self {
        Self {
            primary: primary.into(),
            groups: GroupSlice::Empty,
        }
    }

    /// Construct a zero-allocation multi-group view over a stack slice `&'a [PlaneGroupView<'a>]`.
    pub fn with_groups(
        primary: impl Into<ImageSignalView<'a>>,
        groups: &'a [PlaneGroupView<'a>],
    ) -> Result<Self, At<BufferError>> {
        let primary = primary.into();
        for (i, g) in groups.iter().enumerate() {
            validate_group_signal(&primary, &g.role, g.registration, &g.signal)?;
            if groups[..i]
                .iter()
                .any(|prev| same_group_role(&prev.role, &g.role))
            {
                return Err(err_at(BufferError::IncompatibleLayout));
            }
        }
        Ok(Self {
            primary,
            groups: if groups.is_empty() {
                GroupSlice::Empty
            } else {
                GroupSlice::Borrowed { groups, crop: None }
            },
        })
    }

    /// Borrow primary signal.
    #[inline]
    #[must_use]
    pub fn primary(&self) -> ImageSignalView<'a> {
        self.primary.clone()
    }

    /// Borrow the only signal, or return `None` when any group would be lost.
    /// For intentional primary-only streaming use `image.primary().strips(rows)`.
    #[must_use]
    pub fn single_signal(&self) -> Option<ImageSignalView<'a>> {
        (self.group_count() == 0).then(|| self.primary())
    }

    /// Stored primary width.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.primary.width()
    }

    /// Stored primary height.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.primary.height()
    }

    /// Stored primary dimensions.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        self.primary.size()
    }

    /// Pending orientation.
    #[inline]
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        self.primary.orientation()
    }

    /// Display dimensions after pending orientation.
    #[inline]
    #[must_use]
    pub const fn display_dimensions(&self) -> (u32, u32) {
        self.primary.display_dimensions()
    }

    /// Set pending orientation on the view (zero allocation).
    #[inline]
    #[must_use]
    pub fn with_orientation(mut self, o: Orientation) -> Self {
        self.primary = self.primary.with_orientation(o);
        self
    }

    /// Compose pending orientation with `delta` (zero allocation).
    #[inline]
    #[must_use]
    pub fn compose_orientation(self, delta: Orientation) -> Self {
        let next = self.orientation().then(delta);
        self.with_orientation(next)
    }

    /// Number of attached auxiliary groups.
    #[inline]
    #[must_use]
    pub fn group_count(&self) -> usize {
        match self.groups {
            GroupSlice::Empty => 0,
            GroupSlice::OwnedRef { groups, .. } => groups.len(),
            GroupSlice::Borrowed { groups, .. } => groups.len(),
        }
    }

    /// Project the `idx`-th auxiliary group as [`PlaneGroupView<'a>`] with zero heap allocation.
    #[must_use]
    pub fn group(&self, idx: usize) -> Option<PlaneGroupView<'a>> {
        match self.groups {
            GroupSlice::Empty => None,
            GroupSlice::OwnedRef { groups, crop } => {
                let g = groups.get(idx)?;
                let mut sig = g
                    .signal
                    .as_view()
                    .with_orientation(self.primary.orientation());
                if let Some(r) = crop {
                    sig = sig.crop(r).expect("validated co-sited crop");
                }
                Some(PlaneGroupView {
                    role: g.role.clone(),
                    registration: g.registration,
                    signal: sig,
                })
            }
            GroupSlice::Borrowed { groups, crop } => {
                let g = groups.get(idx)?;
                let mut sig = g
                    .signal
                    .clone()
                    .with_orientation(self.primary.orientation());
                if let Some(r) = crop {
                    sig = sig.crop(r).expect("validated co-sited crop");
                }
                Some(PlaneGroupView {
                    role: g.role.clone(),
                    registration: g.registration,
                    signal: sig,
                })
            }
        }
    }

    /// Iterate all attached auxiliary groups with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn groups_iter(&self) -> GroupViews<'a> {
        GroupViews {
            view: self.clone(),
            next_idx: 0,
            end_idx: self.group_count(),
        }
    }

    /// Project the first attached ISO 21496-1 gain map as a static [`GainMapView<'a>`].
    #[must_use]
    pub fn gain_map(&self) -> Option<GainMapView<'a>> {
        for g in self.groups_iter() {
            if let GroupRole::GainMap {
                metadata,
                alternate_color,
            } = g.role
            {
                return Some(GainMapView {
                    base: self.primary.clone(),
                    gain_map: g.signal,
                    metadata,
                    alternate_color,
                    registration: g.registration,
                });
            }
        }
        None
    }

    /// Alias for [`Self::gain_map`].
    #[inline]
    #[must_use]
    pub fn find_gain_map(&self) -> Option<GainMapView<'a>> {
        self.gain_map()
    }

    /// Crop in stored coordinates, before any pending orientation.
    /// This zero-allocation operation succeeds for full-frame identity crops on any image, and for
    /// proper sub-rectangle crops only when every attached auxiliary group is `CoSited` (or no
    /// auxiliary groups are present).
    pub fn crop(&self, rect: PixelRect) -> Result<ImageView<'a>, At<BufferError>> {
        let full = PixelRect::new(0, 0, self.width(), self.height());
        let cropped_primary = self.primary.crop(rect)?;
        if rect == full {
            return Ok(ImageView {
                primary: cropped_primary,
                groups: self.groups,
            });
        }
        let compose = |prev: Option<PixelRect>| -> PixelRect {
            match prev {
                Some(p) => PixelRect::new(p.x + rect.x, p.y + rect.y, rect.width, rect.height),
                None => rect,
            }
        };
        let next_groups = match self.groups {
            GroupSlice::Empty => GroupSlice::Empty,
            GroupSlice::OwnedRef { groups, crop } => {
                for g in groups {
                    if g.registration != GridRegistration::CoSited {
                        return Err(err_at(BufferError::IncompatibleLayout));
                    }
                }
                GroupSlice::OwnedRef {
                    groups,
                    crop: Some(compose(crop)),
                }
            }
            GroupSlice::Borrowed { groups, crop } => {
                for g in groups {
                    if g.registration != GridRegistration::CoSited {
                        return Err(err_at(BufferError::IncompatibleLayout));
                    }
                }
                GroupSlice::Borrowed {
                    groups,
                    crop: Some(compose(crop)),
                }
            }
        };
        Ok(ImageView {
            primary: cropped_primary,
            groups: next_groups,
        })
    }
}

/// Zero-allocation iterator over auxiliary [`PlaneGroupView<'a>`]s in an [`ImageView<'a>`].
#[derive(Clone, Debug)]
pub struct GroupViews<'a> {
    view: ImageView<'a>,
    next_idx: usize,
    end_idx: usize,
}

impl<'a> Iterator for GroupViews<'a> {
    type Item = PlaneGroupView<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.next_idx >= self.end_idx {
            return None;
        }
        let idx = self.next_idx;
        self.next_idx += 1;
        self.view.group(idx)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.end_idx.saturating_sub(self.next_idx);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for GroupViews<'_> {}
impl FusedIterator for GroupViews<'_> {}
