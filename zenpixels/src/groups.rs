//! Registered auxiliary signal groups, separate from primary component planes.
use crate::grid::*;
use crate::pixel_ops::err_at;
use crate::raster::*;
use crate::{
    AlphaMode, At, BitPacking, BufferError, ColorSpace, GainMapColorSpace, GainMapMetadata,
    Orientation, PixelRect, SampleType,
};
use alloc::{sync::Arc, vec::Vec};
/// Spatial registration of an auxiliary raster to the primary pixel grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridRegistration {
    /// Identical coordinates and dimensions; crops apply in lockstep.
    CoSited,
    /// Independent dimensions with no declared pixel mapping. Spatial crops refuse this group.
    Unregistered,
    /// Pixel-center proportional mapping across the complete primary extent.
    Proportional,
}
/// Physical interpretation of depth values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthKind {
    /// Linear distance values in caller-declared units.
    Linear,
    /// Inverse depth/disparity values.
    Disparity,
}
/// Physical interpretation of matte samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatteKind {
    /// Foreground opacity/coverage.
    Foreground,
    /// Semantic segmentation labels.
    Segmentation,
}
/// Auxiliary role independent of the signal's physical component layout.
#[derive(Clone, Debug, PartialEq)]
pub enum GroupRole {
    /// ISO 21496-1 gain map with explicit alternate color interpretation when required.
    GainMap {
        /// Validated gain-map transform.
        metadata: GainMapMetadata,
        /// Alternate application color interpretation.
        alternate_color: Option<Arc<ColorSpace>>,
    },
    /// Depth or disparity values.
    Depth {
        /// Numerical depth interpretation.
        kind: DepthKind,
    },
    /// Foreground or semantic matte.
    Matte {
        /// Matte interpretation.
        kind: MatteKind,
    },
    /// Named spot-color coverage.
    SpotColor {
        /// Linear RGBA ink color.
        linear_rgba: [f32; 4],
        /// Whether the spot has already been composited into the primary signal.
        applied: bool,
    },
    /// Thermal/radiance samples.
    Thermal,
    /// Application-defined numerical signal.
    Data {
        /// Stable application identifier.
        id: u16,
        /// Optional application name.
        name: Option<Arc<str>>,
    },
}
/// One auxiliary raster and its declared registration.
pub struct PlaneGroup<B: RasterBacking> {
    pub(crate) role: GroupRole,
    pub(crate) registration: GridRegistration,
    pub(crate) raster: Raster<B, AnySignalFor<B>>,
}
impl<B: RasterBacking> PlaneGroup<B> {
    /// Auxiliary role.
    #[inline]
    pub fn role(&self) -> &GroupRole {
        &self.role
    }
    /// Spatial registration.
    #[inline]
    pub fn registration(&self) -> GridRegistration {
        self.registration
    }
    /// Group's physical and semantic raster.
    #[inline]
    pub fn raster(&self) -> &Raster<B, AnySignalFor<B>> {
        &self.raster
    }
}
impl<B: RasterBacking> core::fmt::Debug for PlaneGroup<B>
where
    Raster<B, AnySignalFor<B>>: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PlaneGroup")
            .field("role", &self.role)
            .field("registration", &self.registration)
            .field("raster", &self.raster)
            .finish()
    }
}
/// Zero allocations when empty; descriptors are heap-backed when groups exist.
pub struct Groups<B: RasterBacking> {
    pub(crate) entries: Vec<PlaneGroup<B>>,
}
impl<B: RasterBacking> Default for Groups<B> {
    #[inline]
    fn default() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
}
impl<B: RasterBacking> Groups<B> {
    /// Auxiliary group descriptors.
    #[inline]
    pub fn as_slice(&self) -> &[PlaneGroup<B>] {
        &self.entries
    }
}
impl<B: RasterBacking> Drop for Groups<B> {
    #[inline(never)]
    fn drop(&mut self) {
        self.entries.clear();
    }
}
impl<B: RasterBacking> core::fmt::Debug for Groups<B>
where
    PlaneGroup<B>: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.entries.fmt(f)
    }
}
/// Owned primary raster with registered auxiliary groups.
pub type ImageBuf = Raster<AnyOwned, AnySignalOwned, Groups<AnyOwned>>;
/// Borrowed primary raster with auxiliary group descriptors.
pub type ImageView<'a> = Raster<AnyRef<'a>, AnySignal<'a>, Groups<AnyRef<'a>>>;
impl ImageBuf {
    /// Wrap a primary signal without allocating group descriptors.
    #[inline]
    pub fn from_primary(p: RasterBuf) -> Self {
        Self {
            signal: p.signal,
            metadata: p.metadata,
            groups: Groups::default(),
        }
    }
    /// Validate and attach an auxiliary group. Failure preserves existing groups.
    #[inline]
    pub fn add_group(
        &mut self,
        role: GroupRole,
        registration: GridRegistration,
        raster: RasterBuf,
    ) -> Result<(), At<BufferError>> {
        raw_add_group(self, role, registration, raster)
    }
    /// Construct a gain-map image, accepting packed or primary-planar signals.
    #[inline]
    pub fn with_gain_map(
        base: impl Into<RasterBuf>,
        map: impl Into<RasterBuf>,
        metadata: GainMapMetadata,
        alternate_color: Option<Arc<ColorSpace>>,
    ) -> Result<Self, At<BufferError>> {
        raw_gain_image(base.into(), map.into(), metadata, alternate_color)
    }
    /// Primary signal borrowed without descriptor allocation.
    #[inline]
    pub fn primary(&self) -> RasterView<'_> {
        raw_image_primary(self)
    }
    /// Stored primary width, before pending orientation.
    #[inline]
    pub fn width(&self) -> u32 {
        self.size().0
    }
    /// Stored primary height, before pending orientation.
    #[inline]
    pub fn height(&self) -> u32 {
        self.size().1
    }
    /// Stored primary dimensions, before pending orientation.
    #[inline]
    pub fn size(&self) -> (u32, u32) {
        match &self.signal {
            AnySignalData::Interleaved(s) => s.grid.size(),
            AnySignalData::Planar(s) => (s.width, s.height),
        }
    }
    /// Auxiliary groups.
    #[inline]
    pub fn groups(&self) -> &[PlaneGroup<AnyOwned>] {
        self.groups.as_slice()
    }
    /// Pending image orientation, shared by every signal.
    #[inline]
    pub fn orientation(&self) -> Orientation {
        self.metadata.orientation
    }
    /// Change orientation of primary and auxiliary signals together.
    #[inline]
    pub fn with_orientation(mut self, o: Orientation) -> Self {
        raw_image_orientation(&mut self, o);
        self
    }
    /// Compose orientation of every signal together.
    #[inline]
    pub fn compose_orientation(self, o: Orientation) -> Self {
        let next = self.orientation().then(o);
        self.with_orientation(next)
    }
    /// Dimensions after pending orientation.
    #[inline]
    pub fn display_dimensions(&self) -> (u32, u32) {
        let p = self.primary();
        self.orientation().output_dimensions(p.width(), p.height())
    }
    /// Borrow pixels with newly allocated group descriptors.
    /// Panics if descriptor allocation fails; use [`Self::try_as_view`] for fallible admission.
    #[inline]
    pub fn as_view(&self) -> ImageView<'_> {
        self.try_as_view()
            .expect("image group descriptor allocation failed")
    }
    /// Fallibly reserve borrowed group descriptors; pixel allocations remain borrowed.
    #[inline]
    pub fn try_as_view(&self) -> Result<ImageView<'_>, At<BufferError>> {
        raw_image_view(self)
    }
    /// Decompose the primary owner and all auxiliary owners without changing metadata.
    #[inline]
    pub fn into_parts(self) -> (RasterBuf, Groups<AnyOwned>) {
        (
            Raster {
                signal: self.signal,
                metadata: self.metadata,
                groups: NoGroups,
            },
            self.groups,
        )
    }
    /// Validate decomposed owners and their explicit orientation.
    #[inline]
    pub fn from_parts(
        primary: RasterBuf,
        groups: Groups<AnyOwned>,
    ) -> Result<Self, At<BufferError>> {
        raw_image_from_parts(primary, groups)
    }
}
impl<'a> ImageView<'a> {
    /// Borrow primary signal.
    #[inline]
    pub fn primary(&self) -> RasterView<'a> {
        Raster {
            signal: crate::dynamic::raw_crop_signal(
                &self.signal,
                PixelRect::new(
                    0,
                    0,
                    crate::dynamic::raw_size(&self.signal).0,
                    crate::dynamic::raw_size(&self.signal).1,
                ),
            )
            .expect("validated image"),
            metadata: self.metadata.clone(),
            groups: NoGroups,
        }
    }
    /// Stored primary width, before pending orientation.
    #[inline]
    pub fn width(&self) -> u32 {
        self.size().0
    }
    /// Stored primary height, before pending orientation.
    #[inline]
    pub fn height(&self) -> u32 {
        self.size().1
    }
    /// Stored primary dimensions, before pending orientation.
    #[inline]
    pub fn size(&self) -> (u32, u32) {
        crate::dynamic::raw_size(&self.signal)
    }
    /// Auxiliary group descriptors.
    #[inline]
    pub fn groups(&self) -> &[PlaneGroup<AnyRef<'a>>] {
        self.groups.as_slice()
    }
    /// Pending orientation of every signal.
    #[inline]
    pub fn orientation(&self) -> Orientation {
        self.metadata.orientation
    }
    /// Crop only when every auxiliary signal has a declared co-sited registration.
    #[inline]
    pub fn crop(&self, r: PixelRect) -> Result<ImageView<'a>, At<BufferError>> {
        raw_crop_image(self, r)
    }
}
#[inline(never)]
fn raw_gain_image(
    base: RasterBuf,
    map: RasterBuf,
    metadata: GainMapMetadata,
    alternate_color: Option<Arc<ColorSpace>>,
) -> Result<ImageBuf, At<BufferError>> {
    let mut image = ImageBuf::from_primary(base);
    let registration = if image.primary().size() == map.size() {
        GridRegistration::CoSited
    } else {
        GridRegistration::Proportional
    };
    image.add_group(
        GroupRole::GainMap {
            metadata,
            alternate_color,
        },
        registration,
        map,
    )?;
    Ok(image)
}
#[inline(never)]
fn raw_image_primary(p: &ImageBuf) -> RasterView<'_> {
    // Borrowing the primary does not clone owners or metadata.
    let signal = crate::dynamic::raw_borrow_owned_data(&p.signal);
    Raster {
        signal,
        metadata: crate::planar::borrowed_metadata(&p.metadata),
        groups: NoGroups,
    }
}
#[inline(never)]
fn raw_add_group(
    p: &mut ImageBuf,
    role: GroupRole,
    registration: GridRegistration,
    raster: RasterBuf,
) -> Result<(), At<BufferError>> {
    raw_validate_group(&p.primary(), &role, registration, &raster.as_view())?;
    if p.groups
        .entries
        .iter()
        .any(|g| raw_same_role(&g.role, &role))
    {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    p.groups
        .entries
        .try_reserve_exact(1)
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    p.groups.entries.push(PlaneGroup {
        role,
        registration,
        raster,
    });
    Ok(())
}
#[inline(never)]
fn raw_same_role(a: &GroupRole, b: &GroupRole) -> bool {
    match (a, b) {
        (GroupRole::Data { id: a, .. }, GroupRole::Data { id: b, .. }) => a == b,
        (GroupRole::SpotColor { .. }, GroupRole::SpotColor { .. }) => false,
        _ => core::mem::discriminant(a) == core::mem::discriminant(b),
    }
}
#[inline(never)]
fn raw_validate_group(
    base: &RasterView<'_>,
    role: &GroupRole,
    registration: GridRegistration,
    map: &RasterView<'_>,
) -> Result<(), At<BufferError>> {
    if base.orientation() != map.orientation()
        || registration == GridRegistration::CoSited && base.size() != map.size()
    {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    if let GroupRole::SpotColor { linear_rgba, .. } = role {
        if linear_rgba.iter().any(|v| !v.is_finite()) {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
    }
    if let GroupRole::GainMap {
        metadata,
        alternate_color,
    } = role
    {
        raw_validate_gain(base, map, *metadata, alternate_color.as_deref())?;
    }
    Ok(())
}
#[inline(never)]
fn raw_validate_gain(
    base: &RasterView<'_>,
    map: &RasterView<'_>,
    meta: GainMapMetadata,
    alt: Option<&ColorSpace>,
) -> Result<(), At<BufferError>> {
    if !meta.is_valid() {
        return Err(err_at(BufferError::InvalidGainMapMetadata));
    }
    let base_ok = matches!(
        base.color(),
        Some(
            ColorSpace::Rgb { .. }
                | ColorSpace::RgbCustom { .. }
                | ColorSpace::Gray { .. }
                | ColorSpace::Icc {
                    color_channels: 1 | 3,
                    ..
                }
        )
    );
    let planar_base = matches!(&base.signal,AnySignalData::Planar(s) if s.planes.as_slice().iter().any(|p|p.layout().role()==crate::PlaneRole::Y));
    if !base_ok && !planar_base {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    let map_raw = matches!(
        map.color(),
        None | Some(ColorSpace::Untagged {
            total_channels: 1 | 3,
            alpha: AlphaMode::None
        })
    );
    if !map_raw {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    match &map.signal {
        AnySignalData::Interleaved(s) => {
            let l = s.grid.layout();
            if !matches!(
                l.order(),
                crate::ChannelOrder::Gray
                    | crate::ChannelOrder::Rgb
                    | crate::ChannelOrder::Generic(1 | 3)
            ) || !gain_layout(l.sample(), l.packing())
            {
                return Err(err_at(BufferError::IncompatibleLayout));
            }
        }
        AnySignalData::Planar(s) => {
            if !matches!(
                s.planes
                    .as_slice()
                    .iter()
                    .map(|p| usize::from(p.layout().components()))
                    .sum::<usize>(),
                1 | 3
            ) || s.planes.as_slice().iter().any(|p| {
                !gain_layout(p.layout().sample(), p.layout().packing())
                    || p.layout().role() == crate::PlaneRole::Alpha
            }) {
                return Err(err_at(BufferError::IncompatibleLayout));
            }
        }
    }
    if meta.application_space() == GainMapColorSpace::Alternate && alt.is_none() {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    if let Some(c) = alt {
        if !matches!(
            c,
            ColorSpace::Rgb { .. }
                | ColorSpace::RgbCustom { .. }
                | ColorSpace::Gray { .. }
                | ColorSpace::Icc {
                    color_channels: 1 | 3,
                    ..
                }
        ) {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
    }
    Ok(())
}
#[inline(never)]
fn gain_layout(s: SampleType, p: BitPacking) -> bool {
    matches!(s, SampleType::U8 | SampleType::U16 | SampleType::F32)
        && matches!(
            p,
            BitPacking::Full | BitPacking::Lsb { .. } | BitPacking::Msb { .. }
        )
}
#[inline(never)]
fn raw_image_orientation(p: &mut ImageBuf, o: Orientation) {
    p.metadata.orientation = o;
    for g in &mut p.groups.entries {
        g.raster.metadata.orientation = o;
    }
}
#[inline(never)]
fn raw_image_view(p: &ImageBuf) -> Result<ImageView<'_>, At<BufferError>> {
    let primary = p.primary();
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(p.groups.entries.len())
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    for g in &p.groups.entries {
        entries.push(PlaneGroup {
            role: g.role.clone(),
            registration: g.registration,
            raster: g.raster.as_view(),
        });
    }
    Ok(Raster {
        signal: primary.signal,
        metadata: primary.metadata,
        groups: Groups { entries },
    })
}
#[inline(never)]
fn raw_image_from_parts(
    primary: RasterBuf,
    groups: Groups<AnyOwned>,
) -> Result<ImageBuf, At<BufferError>> {
    for (i, g) in groups.entries.iter().enumerate() {
        raw_validate_group(
            &primary.as_view(),
            &g.role,
            g.registration,
            &g.raster.as_view(),
        )?;
        if groups.entries[..i]
            .iter()
            .any(|p| raw_same_role(&g.role, &p.role))
        {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
    }
    Ok(Raster {
        signal: primary.signal,
        metadata: primary.metadata,
        groups,
    })
}
#[inline(never)]
fn raw_crop_image<'a>(p: &ImageView<'a>, r: PixelRect) -> Result<ImageView<'a>, At<BufferError>> {
    let size = crate::dynamic::raw_size(&p.signal);
    crate::grid::raw_check_crop(size, r)?;
    if r != PixelRect::new(0, 0, size.0, size.1)
        && p.groups
            .entries
            .iter()
            .any(|g| g.registration != GridRegistration::CoSited)
    {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(p.groups.entries.len())
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    for g in &p.groups.entries {
        entries.push(PlaneGroup {
            role: g.role.clone(),
            registration: g.registration,
            raster: if g.registration == GridRegistration::CoSited {
                g.raster.crop(r)?
            } else {
                g.raster.clone()
            },
        });
    }
    Ok(Raster {
        signal: crate::dynamic::raw_crop_signal(&p.signal, r)?,
        metadata: p.metadata.clone(),
        groups: Groups { entries },
    })
}
impl ImageBuf {
    /// Gain-map transform when this image carries a gain-map group.
    #[inline]
    pub fn gain_map_metadata(&self) -> Option<GainMapMetadata> {
        self.groups().iter().find_map(|g| match g.role {
            GroupRole::GainMap { metadata, .. } => Some(metadata),
            _ => None,
        })
    }
    /// Alternate gain-map application color, when declared.
    #[inline]
    pub fn alternate_color_space(&self) -> Option<&ColorSpace> {
        self.groups().iter().find_map(|g| match &g.role {
            GroupRole::GainMap {
                alternate_color, ..
            } => alternate_color.as_deref(),
            _ => None,
        })
    }
}
impl<'a> ImageView<'a> {
    /// Validate borrowed gain-map signals and their shared pending orientation.
    #[inline]
    pub fn with_gain_map(
        base: impl Into<RasterView<'a>>,
        map: impl Into<RasterView<'a>>,
        metadata: GainMapMetadata,
        alternate_color: Option<Arc<ColorSpace>>,
    ) -> Result<Self, At<BufferError>> {
        raw_borrowed_gain_image(base.into(), map.into(), metadata, alternate_color)
    }
}
#[inline(never)]
fn raw_borrowed_gain_image<'a>(
    mut base: RasterView<'a>,
    mut map: RasterView<'a>,
    metadata: GainMapMetadata,
    alternate_color: Option<Arc<ColorSpace>>,
) -> Result<ImageView<'a>, At<BufferError>> {
    let orientation = base.orientation();
    if base.orientation() != map.orientation() {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    let role = GroupRole::GainMap {
        metadata,
        alternate_color,
    };
    let registration = if base.size() == map.size() {
        GridRegistration::CoSited
    } else {
        GridRegistration::Proportional
    };
    raw_validate_group(&base, &role, registration, &map)?;
    base.metadata.orientation = orientation;
    map.metadata.orientation = orientation;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(1)
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    entries.push(PlaneGroup {
        role,
        registration,
        raster: map,
    });
    Ok(Raster {
        signal: base.signal,
        metadata: base.metadata,
        groups: Groups { entries },
    })
}

impl Groups<AnyOwned> {
    /// Fallibly clone group owners, preserving each physical topology.
    #[inline]
    pub fn try_clone(&self) -> Result<Self, At<BufferError>> {
        raw_clone_groups(self)
    }
}
impl Clone for Groups<AnyOwned> {
    #[inline(never)]
    fn clone(&self) -> Self {
        self.try_clone().expect("cloning auxiliary groups failed")
    }
}
#[inline(never)]
fn raw_clone_groups(g: &Groups<AnyOwned>) -> Result<Groups<AnyOwned>, At<BufferError>> {
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(g.entries.len())
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    for g in &g.entries {
        entries.push(PlaneGroup {
            role: g.role.clone(),
            registration: g.registration,
            raster: g.raster.try_clone()?,
        });
    }
    Ok(Groups { entries })
}

impl ImageBuf {
    /// Borrow the gain-map raster, if present.
    pub fn gain_map_raster(&self) -> Option<RasterView<'_>> {
        self.groups().iter().find_map(|g| {
            matches!(g.role(), GroupRole::GainMap { .. }).then(|| g.raster().as_view())
        })
    }
}
impl<'a> ImageView<'a> {
    /// Borrow the gain-map raster, if present.
    pub fn gain_map_raster(&self) -> Option<RasterView<'a>> {
        self.groups().iter().find_map(|g| {
            matches!(g.role(), GroupRole::GainMap { .. }).then(|| {
                g.raster()
                    .crop(PixelRect::new(
                        0,
                        0,
                        g.raster().width(),
                        g.raster().height(),
                    ))
                    .expect("validated group extent")
            })
        })
    }
    /// Gain-map metadata, if present.
    pub fn gain_map_metadata(&self) -> Option<GainMapMetadata> {
        self.groups().iter().find_map(|g| match g.role() {
            GroupRole::GainMap { metadata, .. } => Some(*metadata),
            _ => None,
        })
    }
    /// Alternate gain-map application color space, if declared.
    pub fn alternate_color_space(&self) -> Option<&ColorSpace> {
        self.groups().iter().find_map(|g| match g.role() {
            GroupRole::GainMap {
                alternate_color, ..
            } => alternate_color.as_deref(),
            _ => None,
        })
    }
}

impl ImageView<'_> {
    /// Change pending orientation of every borrowed signal together.
    pub fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.metadata.orientation = orientation;
        for g in &mut self.groups.entries {
            g.raster.metadata.orientation = orientation;
        }
        self
    }
    /// Compose pending orientation of every signal without touching pixels.
    pub fn compose_orientation(self, delta: Orientation) -> Self {
        let orientation = self.orientation().then(delta);
        self.with_orientation(orientation)
    }
    /// Display dimensions after the pending transform.
    pub fn display_dimensions(&self) -> (u32, u32) {
        let p = self.primary();
        self.orientation().output_dimensions(p.width(), p.height())
    }
}
impl Groups<AnyOwned> {
    /// Mutable auxiliary owners; reassembly validates shared orientation.
    pub fn as_mut_slice(&mut self) -> &mut [PlaneGroup<AnyOwned>] {
        &mut self.entries
    }
}
impl PlaneGroup<AnyOwned> {
    /// Mutably borrow this auxiliary owner.
    pub fn raster_mut(&mut self) -> &mut RasterBuf {
        &mut self.raster
    }
}
