//! Concrete, covariant multi-plane primary carriers (`PlanarBuf`, `PlanarView<'a>`,
//! `PlanarViewMut<'a>`) with stack-inline 1..=3 plane descriptors (spilling to `Box<[T]>`
//! for 4..=255 planes), intrinsic co-banded support (`PlanarBuf::new_banded`), and single-slab
//! pooled video checkout (`BufferPool::checkout_planar_with`).

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::iter::FusedIterator;
use core::num::NonZeroU32;
use whereat::At;

use crate::bands::BandSizing;
use crate::cicp::MatrixCoefficients;
use crate::claims::SampleClaims;
use crate::color::{AlphaMode, ColorOrigin, ColorSpace, HdrMetadata, SignalRange};
use crate::layout::{
    LayoutError, PixelRect, PlanarLayout, PlaneFormat, PlaneRole, RowAlign, SampleType,
};
use crate::orientation::Orientation;
use crate::pixel::{HdrSlot, OriginSlot};
use crate::pixel_ops::{BufferError, err_at};
#[cfg(feature = "allocator-api")]
use crate::plane::plane_carve_layout;
use crate::plane::{PlaneBuf, PlaneView, PlaneViewMut, plane_aligned_stride};
use crate::sample::ChromaSiting;
use crate::storage::{BufferPool, SharedAlignedSlab};

/// Number of planes stored stack-inline with zero heap allocation (covers YUVA 4:2:0 and planar CMYK).
pub(crate) const MAX_INLINE_PLANES: usize = 4;

/// Maximum number of planes supported in a planar carrier (1..=4 stack-inline, 5..=255 heap-spilled).
pub(crate) const MAX_PLANES: usize = 255;

/// Compact stack-inline storage for 1..=4 primary planes (zero heap allocation, including
/// 4-plane YUVA and planar CMYK), spilling to `Box<[T]>` for 5..=255 planes.
#[derive(Clone, Debug)]
pub(crate) enum InlinePlanes<T> {
    One([T; 1]),
    Two([T; 2]),
    Three([T; 3]),
    Four([T; 4]),
    Heap(Box<[T]>),
}

impl<T> InlinePlanes<T> {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::One(a) => a,
            Self::Two(a) => a,
            Self::Three(a) => a,
            Self::Four(a) => a,
            Self::Heap(b) => b,
        }
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::One(a) => a,
            Self::Two(a) => a,
            Self::Three(a) => a,
            Self::Four(a) => a,
            Self::Heap(b) => b,
        }
    }

    #[inline]
    pub(crate) fn from_iter(mut it: impl Iterator<Item = T>, n: usize) -> Self {
        match n {
            1 => Self::One([it.next().expect("validated plane count")]),
            2 => Self::Two([
                it.next().expect("validated plane count"),
                it.next().expect("validated plane count"),
            ]),
            3 => Self::Three([
                it.next().expect("validated plane count"),
                it.next().expect("validated plane count"),
                it.next().expect("validated plane count"),
            ]),
            4 => Self::Four([
                it.next().expect("validated plane count"),
                it.next().expect("validated plane count"),
                it.next().expect("validated plane count"),
                it.next().expect("validated plane count"),
            ]),
            5..=MAX_PLANES => {
                let mut v = Vec::with_capacity(n);
                v.extend(it.take(n));
                debug_assert_eq!(v.len(), n);
                Self::Heap(v.into_boxed_slice())
            }
            _ => unreachable!("validated 1..=255 plane count"),
        }
    }

    pub(crate) fn try_from_iter(
        mut it: impl Iterator<Item = Result<T, At<BufferError>>>,
        n: usize,
    ) -> Result<Self, At<BufferError>> {
        if n <= MAX_INLINE_PLANES {
            let mut out = [const { None }; MAX_INLINE_PLANES];
            for slot in out.iter_mut().take(n) {
                *slot = Some(it.next().expect("validated plane count")?);
            }
            Ok(Self::from_iter(
                out.into_iter().take(n).map(Option::unwrap),
                n,
            ))
        } else {
            let mut v = Vec::new();
            v.try_reserve_exact(n)
                .map_err(|_| err_at(BufferError::AllocationFailed))?;
            for _ in 0..n {
                v.push(it.next().expect("validated plane count")?);
            }
            Ok(Self::Heap(v.into_boxed_slice()))
        }
    }

    pub(crate) fn try_map<U>(
        slice: &[T],
        mut f: impl FnMut(&T) -> Result<U, At<BufferError>>,
    ) -> Result<InlinePlanes<U>, At<BufferError>> {
        InlinePlanes::try_from_iter(slice.iter().map(&mut f), slice.len())
    }

    pub(crate) fn try_map_mut<'b, U>(
        slice: &'b mut [T],
        mut f: impl FnMut(&'b mut T) -> Result<U, At<BufferError>>,
    ) -> Result<InlinePlanes<U>, At<BufferError>> {
        let n = slice.len();
        InlinePlanes::try_from_iter(slice.iter_mut().map(&mut f), n)
    }

    pub(crate) fn try_unfold<S>(
        n: usize,
        mut state: S,
        mut f: impl FnMut(S, usize) -> Result<(T, S), At<BufferError>>,
    ) -> Result<(Self, S), At<BufferError>> {
        if n <= MAX_INLINE_PLANES {
            let mut out = [const { None }; MAX_INLINE_PLANES];
            for (i, slot) in out.iter_mut().take(n).enumerate() {
                let (item, next) = f(state, i)?;
                *slot = Some(item);
                state = next;
            }
            Ok((
                Self::from_iter(out.into_iter().take(n).map(Option::unwrap), n),
                state,
            ))
        } else {
            let mut v = Vec::new();
            v.try_reserve_exact(n)
                .map_err(|_| err_at(BufferError::AllocationFailed))?;
            for i in 0..n {
                let (item, next) = f(state, i)?;
                v.push(item);
                state = next;
            }
            Ok((Self::Heap(v.into_boxed_slice()), state))
        }
    }

    pub(crate) fn try_into_map<U>(
        self,
        mut f: impl FnMut(T) -> Result<U, At<BufferError>>,
    ) -> Result<InlinePlanes<U>, At<BufferError>> {
        match self {
            Self::One([p0]) => Ok(InlinePlanes::One([f(p0)?])),
            Self::Two([p0, p1]) => Ok(InlinePlanes::Two([f(p0)?, f(p1)?])),
            Self::Three([p0, p1, p2]) => Ok(InlinePlanes::Three([f(p0)?, f(p1)?, f(p2)?])),
            Self::Four([p0, p1, p2, p3]) => {
                Ok(InlinePlanes::Four([f(p0)?, f(p1)?, f(p2)?, f(p3)?]))
            }
            Self::Heap(b) => {
                let v = b.into_vec();
                let n = v.len();
                InlinePlanes::try_from_iter(v.into_iter().map(&mut f), n)
            }
        }
    }
}

/// Private zero-alloc ColorSpace slot inside borrowed planar views.
#[derive(Clone, Debug)]
pub(crate) enum ColorSlot<'a> {
    None,
    Borrowed(&'a ColorSpace),
    Owned(ColorSpace),
}

impl<'a> ColorSlot<'a> {
    #[inline]
    pub(crate) fn from_option_ref(c: Option<&'a ColorSpace>) -> Self {
        match c {
            Some(c) => Self::Borrowed(c),
            None => Self::None,
        }
    }

    #[inline]
    pub(crate) fn as_ref(&self) -> Option<&ColorSpace> {
        match self {
            Self::None => None,
            Self::Borrowed(c) => Some(c),
            Self::Owned(c) => Some(c),
        }
    }

    #[inline]
    pub(crate) fn reborrow(&self) -> ColorSlot<'_> {
        match self {
            Self::None => ColorSlot::None,
            Self::Borrowed(c) => ColorSlot::Borrowed(c),
            Self::Owned(c) => ColorSlot::Borrowed(c),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RawPlaneInfo {
    pub(crate) format: PlaneFormat,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

#[inline(never)]
pub(crate) fn raw_validate_planes(
    w: u32,
    h: u32,
    origin: (u32, u32),
    planes: &[RawPlaneInfo],
) -> Result<(), At<BufferError>> {
    if w == 0 || h == 0 || planes.is_empty() || planes.len() > MAX_PLANES {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    let rect = PixelRect::new(origin.0, origin.1, w, h);
    if !planes
        .iter()
        .any(|p| p.format.subsampling_divisors() == (1, 1))
    {
        return Err(err_at(BufferError::InvalidLayout(
            LayoutError::InvalidSubsampling,
        )));
    }
    for p in planes {
        p.format.validate().map_err(|e| err_at(e.into()))?;
        if p.format.cropped_plane_dimensions(rect) != Some((p.width, p.height)) {
            return Err(err_at(BufferError::InvalidDimensions));
        }
    }
    if planes.len() <= 5 {
        let mut roles = [PlaneRole::Y; 5];
        for (dst, p) in roles.iter_mut().zip(planes.iter()) {
            *dst = p.format.role();
        }
        raw_validate_roles(&roles[..planes.len()])
    } else {
        let mut roles = Vec::new();
        roles
            .try_reserve_exact(planes.len())
            .map_err(|_| err_at(BufferError::AllocationFailed))?;
        for p in planes {
            roles.push(p.format.role());
        }
        raw_validate_roles(&roles)
    }
}

#[inline(never)]
pub(crate) fn raw_validate_format_roles(formats: &[PlaneFormat]) -> Result<(), At<BufferError>> {
    if formats.is_empty() || formats.len() > MAX_PLANES {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    if !formats.iter().any(|f| f.subsampling_divisors() == (1, 1)) {
        return Err(err_at(BufferError::InvalidLayout(
            LayoutError::InvalidSubsampling,
        )));
    }
    if formats.len() <= 5 {
        let mut roles = [PlaneRole::Y; 5];
        for (dst, f) in roles.iter_mut().zip(formats.iter()) {
            *dst = f.role();
        }
        raw_validate_roles(&roles[..formats.len()])
    } else {
        let mut roles = Vec::new();
        roles
            .try_reserve_exact(formats.len())
            .map_err(|_| err_at(BufferError::AllocationFailed))?;
        for f in formats {
            roles.push(f.role());
        }
        raw_validate_roles(&roles)
    }
}

#[inline(never)]
fn raw_validate_roles(roles: &[PlaneRole]) -> Result<(), At<BufferError>> {
    let mut seen = 0u32;
    for (i, &role) in roles.iter().enumerate() {
        let bit = match role {
            PlaneRole::Y => 1,
            PlaneRole::Cb => 2,
            PlaneRole::Cr => 4,
            PlaneRole::CbCr => 8,
            PlaneRole::CrCb => 16,
            PlaneRole::R => 32,
            PlaneRole::G => 64,
            PlaneRole::B => 128,
            PlaneRole::Cyan => 256,
            PlaneRole::Magenta => 512,
            PlaneRole::Yellow => 1024,
            PlaneRole::Key => 2048,
            PlaneRole::Alpha => 4096,
            PlaneRole::Generic(_) => {
                if roles[..i].contains(&role) {
                    return Err(err_at(BufferError::IncompatibleLayout));
                }
                continue;
            }
        };
        if seen & bit != 0 {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        seen |= bit;
    }
    let families =
        u8::from(seen & 31 != 0) + u8::from(seen & 224 != 0) + u8::from(seen & 3840 != 0);
    if families > 1
        || (seen & 2 != 0) != (seen & 4 != 0)
        || (seen & 8 != 0 && seen & 16 != 0)
        || (seen & 6 != 0 && seen & 24 != 0)
        || (seen & 30 != 0 && seen & 1 == 0)
        || (seen & 224 != 0 && seen & 224 != 224)
        || (seen & 3840 != 0 && seen & 3840 != 3840)
    {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    Ok(())
}

#[inline(never)]
pub(crate) fn raw_plane_crop(
    spec: PlaneFormat,
    old: (u32, u32),
    new: (u32, u32),
    w: u32,
    h: u32,
) -> Result<PixelRect, At<BufferError>> {
    let (sx, sy) = spec.subsampling_divisors();
    let (sx, sy) = (u32::from(sx), u32::from(sy));
    let (pw, ph) = spec
        .cropped_plane_dimensions(PixelRect::new(new.0, new.1, w, h))
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    Ok(PixelRect::new(
        new.0 / sx - old.0 / sx,
        new.1 / sy - old.1 / sy,
        pw,
        ph,
    ))
}

#[inline(never)]
pub(crate) fn raw_new_origin(
    size: (u32, u32),
    old: (u32, u32),
    r: PixelRect,
) -> Result<(u32, u32), At<BufferError>> {
    if r.width == 0 || r.height == 0 {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    let end_x =
        r.x.checked_add(r.width)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
    let end_y =
        r.y.checked_add(r.height)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
    if end_x > size.0 || end_y > size.1 {
        return Err(err_at(BufferError::OutOfBounds));
    }
    Ok((
        old.0
            .checked_add(r.x)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
        old.1
            .checked_add(r.y)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
    ))
}

fn validate_plane_slice<T>(
    w: u32,
    h: u32,
    origin: (u32, u32),
    planes: &[T],
    info: impl Fn(&T) -> RawPlaneInfo,
) -> Result<(), At<BufferError>> {
    if planes.is_empty() || planes.len() > MAX_PLANES {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    if planes.len() <= 5 {
        let mut infos = [RawPlaneInfo {
            format: PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            width: 0,
            height: 0,
        }; 5];
        for (dst, p) in infos.iter_mut().zip(planes.iter()) {
            *dst = info(p);
        }
        raw_validate_planes(w, h, origin, &infos[..planes.len()])
    } else {
        let mut infos = Vec::new();
        infos
            .try_reserve_exact(planes.len())
            .map_err(|_| err_at(BufferError::AllocationFailed))?;
        for p in planes {
            infos.push(info(p));
        }
        raw_validate_planes(w, h, origin, &infos)
    }
}

fn validate_views(
    w: u32,
    h: u32,
    origin: (u32, u32),
    planes: &[PlaneView<'_>],
) -> Result<(), At<BufferError>> {
    validate_plane_slice(w, h, origin, planes, |p| RawPlaneInfo {
        format: p.format(),
        width: p.width(),
        height: p.height(),
    })
}

fn validate_views_mut(
    w: u32,
    h: u32,
    origin: (u32, u32),
    planes: &[PlaneViewMut<'_>],
) -> Result<(), At<BufferError>> {
    validate_plane_slice(w, h, origin, planes, |p| RawPlaneInfo {
        format: p.format(),
        width: p.width(),
        height: p.height(),
    })
}

fn validate_bufs(
    w: u32,
    h: u32,
    origin: (u32, u32),
    planes: &[PlaneBuf],
) -> Result<(), At<BufferError>> {
    validate_plane_slice(w, h, origin, planes, |p| RawPlaneInfo {
        format: p.format(),
        width: p.width(),
        height: p.height(),
    })
}

/// One co-registered contiguous horizontal band yielded by [`PlanarView::bands`] / [`PlanarBuf::bands`].
#[derive(Clone, Debug)]
pub struct PlanarBandView<'a> {
    /// Starting luma row index relative to the parent planar view.
    pub start_y: u32,
    /// Single-slab [`PlanarView<'a>`] covering this band (with adjusted `crop_origin`).
    pub view: PlanarView<'a>,
}

#[inline]
fn band_anchor_index_views(planes: &[PlaneView<'_>]) -> usize {
    planes
        .iter()
        .position(|p| p.format().subsampling_divisors().1 == 1)
        .unwrap_or(0)
}

#[inline]
fn band_anchor_index_bufs(planes: &[PlaneBuf]) -> usize {
    planes
        .iter()
        .position(|p| p.format().subsampling_divisors().1 == 1)
        .unwrap_or(0)
}

#[inline]
fn plane_sample_offset_for(
    format: PlaneFormat,
    crop_origin: (u32, u32),
    siting: ChromaSiting,
) -> Option<(f32, f32)> {
    let (hx, vy) = format.subsampling_divisors();
    if hx == 1 && vy == 1 {
        return Some((0.0, 0.0));
    }
    let (dx, dy) = siting.offset_in_luma_pixels_for_divisors(hx, vy)?;
    let ox = if hx <= 1 {
        0.0
    } else {
        dx - (crop_origin.0 % u32::from(hx)) as f32
    };
    let oy = if vy <= 1 {
        0.0
    } else {
        dy - (crop_origin.1 % u32::from(vy)) as f32
    };
    Some((ox, oy))
}

fn layout_from_formats(formats: &[PlaneFormat], siting: ChromaSiting) -> PlanarLayout {
    PlanarLayout::from_planes(formats, siting)
        .expect("validated planar carrier always forms a valid PlanarLayout")
}

/// Iterator over co-registered contiguous [`PlanarBandView<'a>`] slices.
#[derive(Clone, Debug)]
pub struct PlanarBands<'a> {
    parent: PlanarView<'a>,
    next_band: usize,
    band_count: usize,
}

impl<'a> Iterator for PlanarBands<'a> {
    type Item = PlanarBandView<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_band >= self.band_count {
            return None;
        }
        let idx = self.next_band;
        self.next_band += 1;
        if self.band_count == 1 {
            return Some(PlanarBandView {
                start_y: 0,
                view: self.parent.clone(),
            });
        }
        // Derive luma start_y and height from the first full-vertical-resolution (`vy == 1`) plane,
        // never assuming plane 0 is unsubsampled (plane order is arbitrary).
        let all_planes = self.parent.planes();
        let anchor_idx = band_anchor_index_views(all_planes);
        let anchor = &all_planes[anchor_idx];
        let b0 = anchor.bands().nth(idx)?;
        let sy0 = u32::from(anchor.format().subsampling_divisors().1);
        let luma_start = b0.start_y() * sy0;
        let luma_h = (b0.height() * sy0).min(self.parent.height - luma_start);
        let new_origin = (
            self.parent.crop_origin.0,
            self.parent.crop_origin.1 + luma_start,
        );
        let planes = InlinePlanes::try_map(all_planes, |p| {
            let pr = raw_plane_crop(
                p.format(),
                self.parent.crop_origin,
                new_origin,
                self.parent.width,
                luma_h,
            )?;
            if let Some(band) = p.bands().nth(idx) {
                if band.start_y() == pr.y
                    && band.height() == pr.height
                    && band.width() == pr.width
                    && pr.x == 0
                {
                    Ok(band.as_plane_view())
                } else {
                    p.crop(pr)
                }
            } else {
                p.crop(pr)
            }
        })
        .ok()?;
        let view = PlanarView {
            width: self.parent.width,
            height: luma_h,
            planes,
            crop_origin: (
                self.parent.crop_origin.0,
                self.parent.crop_origin.1 + luma_start,
            ),
            chroma_siting: self.parent.chroma_siting,
            color: self.parent.color.clone(),
            matrix_coefficients: self.parent.matrix_coefficients,
            range: self.parent.range,
            alpha: self.parent.alpha,
            claims: self.parent.claims,
            hdr: self.parent.hdr.clone(),
            origin: self.parent.origin.clone(),
            orientation: self.parent.orientation,
        };
        Some(PlanarBandView {
            start_y: luma_start,
            view,
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.band_count.saturating_sub(self.next_band);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for PlanarBands<'_> {}
impl FusedIterator for PlanarBands<'_> {}

/// Concrete, covariant borrowed view of primary component planes (1..=3 stored inline on the stack
/// with zero heap allocation; 4..=255 spill to `Box<[PlaneView]>`) supporting both single-slab and
/// co-banded planar buffers.
#[derive(Clone, Debug)]
pub struct PlanarView<'a> {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) planes: InlinePlanes<PlaneView<'a>>,
    pub(crate) crop_origin: (u32, u32),
    pub(crate) chroma_siting: ChromaSiting,
    pub(crate) color: ColorSlot<'a>,
    pub(crate) matrix_coefficients: Option<MatrixCoefficients>,
    pub(crate) range: Option<SignalRange>,
    pub(crate) alpha: Option<AlphaMode>,
    pub(crate) claims: SampleClaims,
    pub(crate) hdr: HdrSlot<'a>,
    pub(crate) origin: OriginSlot<'a>,
    pub(crate) orientation: Orientation,
}

impl<'a> PlanarView<'a> {
    /// Validate primary component views at frame origin `(0, 0)`.
    pub fn new(width: u32, height: u32, planes: &[PlaneView<'a>]) -> Result<Self, At<BufferError>> {
        Self::new_with_crop_origin(width, height, (0, 0), ChromaSiting::Unknown, planes)
    }

    /// Validate primary component views with explicit absolute subsampling phase origin.
    pub fn new_with_crop_origin(
        width: u32,
        height: u32,
        crop_origin: (u32, u32),
        chroma_siting: ChromaSiting,
        planes: &[PlaneView<'a>],
    ) -> Result<Self, At<BufferError>> {
        validate_views(width, height, crop_origin, planes)?;
        Ok(Self {
            width,
            height,
            planes: InlinePlanes::from_iter(planes.iter().copied(), planes.len()),
            crop_origin,
            chroma_siting,
            color: ColorSlot::None,
            matrix_coefficients: None,
            range: None,
            alpha: None,
            claims: SampleClaims::NONE,
            hdr: HdrSlot::Empty,
            origin: OriginSlot::Empty,
            orientation: Orientation::Identity,
        })
    }

    /// Re-borrow with zero atomic ops.
    #[inline]
    #[must_use]
    pub fn reborrow(&self) -> PlanarView<'_> {
        PlanarView {
            width: self.width,
            height: self.height,
            planes: self.planes.clone(),
            crop_origin: self.crop_origin,
            chroma_siting: self.chroma_siting,
            color: self.color.reborrow(),
            matrix_coefficients: self.matrix_coefficients,
            range: self.range,
            alpha: self.alpha,
            claims: self.claims,
            hdr: self.hdr.reborrow(),
            origin: self.origin.reborrow(),
            orientation: self.orientation,
        }
    }

    /// Luma width in pixels (`const fn`).
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Luma height in rows (`const fn`).
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// `(width, height)` (`const fn`).
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Absolute crop origin preserving chroma subsampling phase.
    #[inline]
    #[must_use]
    pub const fn crop_origin(&self) -> (u32, u32) {
        self.crop_origin
    }

    /// Slice of primary [`PlaneView<'a>`]s (`1..=3` stack-inline; `4..=255` heap-spilled).
    #[inline]
    #[must_use]
    pub fn planes(&self) -> &[PlaneView<'a>] {
        self.planes.as_slice()
    }

    /// Borrow a primary plane by [`PlaneRole`] retaining `'a`.
    #[inline]
    #[must_use]
    pub fn plane_by_role(&self, role: PlaneRole) -> Option<PlaneView<'a>> {
        self.planes()
            .iter()
            .copied()
            .find(|p| p.format().role() == role)
    }

    /// Sum of tight (unpadded) active byte footprints across all planes.
    #[inline]
    #[must_use]
    pub fn tight_byte_len(&self) -> usize {
        self.planes().iter().map(|p| p.tight_byte_len()).sum()
    }

    /// Return `(Y, Cb, Cr)` planes when this is a 3-plane YCbCr image (no extra planes).
    #[inline]
    #[must_use]
    pub fn ycbcr_planes(&self) -> Option<(PlaneView<'a>, PlaneView<'a>, PlaneView<'a>)> {
        if self.planes().len() != 3 {
            return None;
        }
        let y = self.plane_by_role(PlaneRole::Y)?;
        let cb = self.plane_by_role(PlaneRole::Cb)?;
        let cr = self.plane_by_role(PlaneRole::Cr)?;
        Some((y, cb, cr))
    }

    /// Return `(Y, Cb, Cr, Option<Alpha>)` planes when this is a 3-plane YCbCr or 4-plane YCbCrA image.
    #[inline]
    #[must_use]
    pub fn ycbcra_planes(
        &self,
    ) -> Option<(
        PlaneView<'a>,
        PlaneView<'a>,
        PlaneView<'a>,
        Option<PlaneView<'a>>,
    )> {
        let y = self.plane_by_role(PlaneRole::Y)?;
        let cb = self.plane_by_role(PlaneRole::Cb)?;
        let cr = self.plane_by_role(PlaneRole::Cr)?;
        let a = self.plane_by_role(PlaneRole::Alpha);
        let expected_len = if a.is_some() { 4 } else { 3 };
        if self.planes().len() != expected_len {
            return None;
        }
        Some((y, cb, cr, a))
    }

    /// Number of horizontal bands (`1` for contiguous planar frames).
    #[inline]
    #[must_use]
    pub fn band_count(&self) -> usize {
        let planes = self.planes();
        planes[band_anchor_index_views(planes)].band_count()
    }

    /// Buffer-free [`PlanarLayout`] describing this planar view's planes and siting.
    #[must_use]
    pub fn layout(&self) -> PlanarLayout {
        let planes = self.planes();
        if planes.len() <= MAX_INLINE_PLANES {
            let mut fmts = [PlaneFormat::new(PlaneRole::Y, SampleType::U8); MAX_INLINE_PLANES];
            for (dst, p) in fmts.iter_mut().zip(planes.iter()) {
                *dst = p.format();
            }
            layout_from_formats(&fmts[..planes.len()], self.chroma_siting)
        } else {
            let fmts: Vec<PlaneFormat> = planes.iter().map(PlaneView::format).collect();
            layout_from_formats(&fmts, self.chroma_siting)
        }
    }

    /// Fractional `(dx, dy)` offset of plane `index`'s `(0, 0)` sample relative to this view's
    /// top-left `(0, 0)` pixel in luma-pixel units, accounting for both [`chroma_siting`](Self::chroma_siting)
    /// and [`crop_origin`](Self::crop_origin).
    ///
    /// Full-resolution `(1, 1)` planes always return `Some((0.0, 0.0))` even when
    /// [`chroma_siting`](Self::chroma_siting) is [`ChromaSiting::Unknown`]. Subsampled planes
    /// return `None` if `chroma_siting` is [`ChromaSiting::Unknown`] or `index` is out of bounds.
    #[inline]
    #[must_use]
    pub fn plane_sample_offset(&self, index: usize) -> Option<(f32, f32)> {
        let plane = self.planes().get(index)?;
        plane_sample_offset_for(plane.format(), self.crop_origin, self.chroma_siting)
    }

    /// Whether this planar view is co-banded across multiple slabs.
    #[inline]
    #[must_use]
    pub fn is_banded(&self) -> bool {
        self.planes().iter().any(PlaneView::is_banded)
    }

    /// Iterate co-registered contiguous [`PlanarBandView<'a>`] slices.
    #[inline]
    #[must_use]
    pub fn bands(&self) -> PlanarBands<'a> {
        PlanarBands {
            band_count: self.band_count(),
            parent: self.clone(),
            next_band: 0,
        }
    }

    /// Chroma sample siting.
    #[inline]
    #[must_use]
    pub const fn chroma_siting(&self) -> ChromaSiting {
        self.chroma_siting
    }

    /// Set chroma siting.
    #[inline]
    #[must_use]
    pub const fn with_chroma_siting(mut self, siting: ChromaSiting) -> Self {
        self.chroma_siting = siting;
        self
    }

    /// Matrix coefficients (for YCbCr / ICtCp / Identity).
    #[inline]
    #[must_use]
    pub const fn matrix_coefficients(&self) -> Option<MatrixCoefficients> {
        self.matrix_coefficients
    }

    /// Set matrix coefficients.
    #[inline]
    #[must_use]
    pub const fn with_matrix_coefficients(mut self, matrix: MatrixCoefficients) -> Self {
        self.matrix_coefficients = Some(matrix);
        self
    }

    /// Signal range override.
    #[inline]
    #[must_use]
    pub const fn range_override(&self) -> Option<SignalRange> {
        self.range
    }

    /// Set signal range override.
    #[inline]
    #[must_use]
    pub const fn with_range_override(mut self, range: SignalRange) -> Self {
        self.range = Some(range);
        self
    }

    /// Alpha mode override.
    #[inline]
    #[must_use]
    pub const fn alpha_override(&self) -> Option<AlphaMode> {
        self.alpha
    }

    /// Set alpha mode override.
    #[inline]
    #[must_use]
    pub const fn with_alpha_override(mut self, alpha: AlphaMode) -> Self {
        self.alpha = Some(alpha);
        self
    }

    /// Borrow active [`ColorSpace`] if declared.
    #[inline]
    #[must_use]
    pub fn color(&self) -> Option<&ColorSpace> {
        self.color.as_ref()
    }

    /// Attach owned [`ColorSpace`].
    #[inline]
    #[must_use]
    pub fn with_color(mut self, color: ColorSpace) -> Self {
        self.color = ColorSlot::Owned(color);
        self
    }

    /// Borrow [`ColorSpace`] without cloning.
    #[inline]
    #[must_use]
    pub fn with_color_ref(mut self, color: &'a ColorSpace) -> Self {
        self.color = ColorSlot::Borrowed(color);
        self
    }

    /// Effective signal range (explicit override or inherited from `color`).
    #[inline]
    #[must_use]
    pub fn effective_range(&self) -> Option<SignalRange> {
        self.range
            .or_else(|| self.color().and_then(ColorSpace::range))
    }

    /// Effective alpha mode (plane-aware: `None` if no `PlaneRole::Alpha` plane exists,
    /// and never `Some(AlphaMode::None)` when an `Alpha` plane is present).
    #[inline]
    #[must_use]
    pub fn effective_alpha(&self) -> Option<AlphaMode> {
        let has_alpha = self
            .planes
            .as_slice()
            .iter()
            .any(|p| p.format().role() == PlaneRole::Alpha);
        if !has_alpha {
            return None;
        }
        self.alpha
            .or_else(|| self.color().map(ColorSpace::alpha))
            .filter(|&a| a != AlphaMode::None)
    }

    /// Attached sample claims.
    #[inline]
    #[must_use]
    pub const fn attached_claims(&self) -> SampleClaims {
        self.claims
    }

    /// Attach assumed sample claims.
    #[inline]
    #[must_use]
    pub const fn with_assumed_claims(mut self, claims: SampleClaims) -> Self {
        self.claims = claims;
        self
    }

    /// Pending orientation.
    #[inline]
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// Display dimensions after pending orientation.
    #[inline]
    #[must_use]
    pub const fn display_dimensions(&self) -> (u32, u32) {
        self.orientation.output_dimensions(self.width, self.height)
    }

    /// Set pending orientation.
    #[inline]
    #[must_use]
    pub const fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Compose pending orientation.
    #[inline]
    #[must_use]
    pub const fn compose_orientation(mut self, delta: Orientation) -> Self {
        self.orientation = self.orientation.then(delta);
        self
    }

    /// Borrow HDR metadata if non-empty.
    #[inline]
    #[must_use]
    pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
        self.hdr.as_ref()
    }

    /// Descriptive HDR metadata by value.
    #[inline]
    #[must_use]
    pub fn hdr(&self) -> HdrMetadata {
        self.hdr.as_ref().cloned().unwrap_or_default()
    }

    /// Attach HDR metadata.
    #[inline]
    #[must_use]
    pub fn with_hdr(mut self, hdr: HdrMetadata) -> Self {
        self.hdr = HdrSlot::from_owned(hdr);
        self
    }

    /// Borrow HDR metadata.
    #[inline]
    #[must_use]
    pub fn with_hdr_ref(mut self, hdr: &'a HdrMetadata) -> Self {
        self.hdr = if hdr.is_empty() {
            HdrSlot::Empty
        } else {
            HdrSlot::Borrowed(hdr)
        };
        self
    }

    /// Borrow original container provenance.
    #[inline]
    #[must_use]
    pub fn origin(&self) -> Option<&ColorOrigin> {
        self.origin.as_ref()
    }

    /// Borrow container provenance.
    #[inline]
    #[must_use]
    pub fn with_origin(mut self, origin: &'a ColorOrigin) -> Self {
        self.origin = OriginSlot::Borrowed(origin);
        self
    }

    /// Zero-allocation crop preserving absolute chroma subsampling phase.
    pub fn crop(&self, rect: PixelRect) -> Result<Self, At<BufferError>> {
        let new_origin = raw_new_origin(self.size(), self.crop_origin, rect)?;
        let planes = InlinePlanes::try_map(self.planes(), |p| {
            let pr = raw_plane_crop(
                p.format(),
                self.crop_origin,
                new_origin,
                rect.width,
                rect.height,
            )?;
            p.crop(pr)
        })?;
        Ok(Self {
            width: rect.width,
            height: rect.height,
            planes,
            crop_origin: new_origin,
            chroma_siting: self.chroma_siting,
            color: self.color.clone(),
            matrix_coefficients: self.matrix_coefficients,
            range: self.range,
            alpha: self.alpha,
            claims: self.claims,
            hdr: self.hdr.clone(),
            origin: self.origin.clone(),
            orientation: self.orientation,
        })
    }

    /// Zero-allocation full-width horizontal strip.
    #[inline]
    pub fn sub_rows(&self, start_y: u32, row_count: u32) -> Result<Self, At<BufferError>> {
        self.crop(PixelRect::new(0, start_y, self.width, row_count))
    }

    /// Copy into a newly allocated tightly packed [`PlanarBuf`].
    pub fn to_tight_buf(&self) -> Result<PlanarBuf, At<BufferError>> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.planes().len())
            .map_err(|_| err_at(BufferError::AllocationFailed))?;
        for p in self.planes() {
            out.push(p.to_tight_buf()?);
        }
        Ok(PlanarBuf {
            width: self.width,
            height: self.height,
            planes: out,
            crop_origin: self.crop_origin,
            chroma_siting: self.chroma_siting,
            color: self.color().cloned().map(Arc::new),
            matrix_coefficients: self.matrix_coefficients,
            range: self.range,
            alpha: self.alpha,
            claims: self.claims,
            hdr: self.hdr_ref().map(|h| Arc::new(h.clone())),
            origin: self.origin().map(|o| Arc::new(o.clone())),
            orientation: self.orientation,
        })
    }
}

/// Exclusive mutable borrowed view of primary component planes (1..=3 stack-inline; 4..=255 heap-spilled).
#[derive(Debug)]
pub struct PlanarViewMut<'a> {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) planes: InlinePlanes<PlaneViewMut<'a>>,
    pub(crate) crop_origin: (u32, u32),
    pub(crate) chroma_siting: ChromaSiting,
    pub(crate) color: ColorSlot<'a>,
    pub(crate) matrix_coefficients: Option<MatrixCoefficients>,
    pub(crate) range: Option<SignalRange>,
    pub(crate) alpha: Option<AlphaMode>,
    pub(crate) hdr: HdrSlot<'a>,
    pub(crate) origin: OriginSlot<'a>,
    pub(crate) orientation: Orientation,
}

impl<'a> PlanarViewMut<'a> {
    /// Adopt disjoint primary mutable plane views at origin `(0, 0)`.
    pub fn new(
        width: u32,
        height: u32,
        planes: Vec<PlaneViewMut<'a>>,
    ) -> Result<Self, At<BufferError>> {
        Self::new_with_crop_origin(width, height, (0, 0), ChromaSiting::Unknown, planes)
    }

    /// Adopt disjoint primary mutable plane views with explicit crop origin.
    pub fn new_with_crop_origin(
        width: u32,
        height: u32,
        crop_origin: (u32, u32),
        chroma_siting: ChromaSiting,
        planes: Vec<PlaneViewMut<'a>>,
    ) -> Result<Self, At<BufferError>> {
        validate_views_mut(width, height, crop_origin, &planes)?;
        let n = planes.len();
        Ok(Self {
            width,
            height,
            planes: InlinePlanes::from_iter(planes.into_iter(), n),
            crop_origin,
            chroma_siting,
            color: ColorSlot::None,
            matrix_coefficients: None,
            range: None,
            alpha: None,
            hdr: HdrSlot::Empty,
            origin: OriginSlot::Empty,
            orientation: Orientation::Identity,
        })
    }

    /// Adopt a stack array of mutable plane views without allocating descriptor storage.
    #[inline]
    pub fn from_array<const N: usize>(
        width: u32,
        height: u32,
        planes: [PlaneViewMut<'a>; N],
    ) -> Result<Self, At<BufferError>> {
        Self::from_array_with_crop_origin(width, height, (0, 0), ChromaSiting::Unknown, planes)
    }

    /// Adopt a stack array of mutable plane views with explicit crop origin and siting (0 alloc).
    pub fn from_array_with_crop_origin<const N: usize>(
        width: u32,
        height: u32,
        crop_origin: (u32, u32),
        chroma_siting: ChromaSiting,
        planes: [PlaneViewMut<'a>; N],
    ) -> Result<Self, At<BufferError>> {
        validate_views_mut(width, height, crop_origin, &planes)?;
        Ok(Self {
            width,
            height,
            planes: InlinePlanes::from_iter(planes.into_iter(), N),
            crop_origin,
            chroma_siting,
            color: ColorSlot::None,
            matrix_coefficients: None,
            range: None,
            alpha: None,
            hdr: HdrSlot::Empty,
            origin: OriginSlot::Empty,
            orientation: Orientation::Identity,
        })
    }

    /// Bump-carve all planes of a [`PlanarViewMut<'a>`] out of one reusable scratch byte slice
    /// at origin `(0, 0)`, returning `(view, remaining_tail)` with zero heap allocations for
    /// `1..=3` planes.
    #[inline]
    pub fn carve_from_bytes(
        scratch: &'a mut [u8],
        width: u32,
        height: u32,
        formats: &[PlaneFormat],
        align: RowAlign,
    ) -> Result<(Self, &'a mut [u8]), At<BufferError>> {
        Self::carve_from_bytes_with_origin(scratch, width, height, (0, 0), formats, align)
    }

    /// Bump-carve all planes of a [`PlanarViewMut<'a>`] with explicit `crop_origin` out of one
    /// reusable scratch byte slice, returning `(view, remaining_tail)`.
    pub fn carve_from_bytes_with_origin(
        scratch: &'a mut [u8],
        width: u32,
        height: u32,
        crop_origin: (u32, u32),
        formats: &[PlaneFormat],
        align: RowAlign,
    ) -> Result<(Self, &'a mut [u8]), At<BufferError>> {
        if width == 0 || height == 0 || formats.is_empty() || formats.len() > MAX_PLANES {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        raw_validate_format_roles(formats)?;
        let rect = PixelRect::new(crop_origin.0, crop_origin.1, width, height);
        let n = formats.len();
        let (planes, rem) = InlinePlanes::try_unfold(n, scratch, |rem, i| {
            let fmt = formats[i];
            fmt.validate().map_err(|e| err_at(e.into()))?;
            let (pw, ph) = fmt
                .cropped_plane_dimensions(rect)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            PlaneViewMut::carve_from_bytes(rem, pw, ph, align, fmt)
        })?;
        Ok((
            Self {
                width,
                height,
                planes,
                crop_origin,
                chroma_siting: ChromaSiting::Unknown,
                color: ColorSlot::None,
                matrix_coefficients: None,
                range: None,
                alpha: None,
                hdr: HdrSlot::Empty,
                origin: OriginSlot::Empty,
                orientation: Orientation::Identity,
            },
            rem,
        ))
    }

    /// Allocate all planes of a zeroed [`PlanarViewMut<'a>`] in **one single bump allocation**
    /// inside a Rust 1.100+ arena (`&'a A`, including `!Send`, `!Sync`, non-`'static` arenas
    /// such as `bumpalo::Bump`).
    ///
    /// Backing bytes are leaked for lifetime `'a` so the arena reclaims memory in bulk when `'a`
    /// ends. Do not pass a global heap allocator (`&Global`) unless process-lifetime retention is
    /// intentional.
    #[cfg(feature = "allocator-api")]
    #[allow(clippy::incompatible_msrv)] // feature `allocator-api` explicitly requires Rust 1.100+
    #[inline]
    pub fn new_leaked_in<A: core::alloc::Allocator>(
        width: u32,
        height: u32,
        formats: &[PlaneFormat],
        align: RowAlign,
        arena: &'a A,
    ) -> Result<Self, At<BufferError>> {
        Self::new_leaked_with_origin_in(width, height, (0, 0), formats, align, arena)
    }

    /// Allocate all planes of a zeroed [`PlanarViewMut<'a>`] with explicit `crop_origin` in
    /// **one single bump allocation** inside a Rust 1.100+ arena (`&'a A`).
    #[cfg(feature = "allocator-api")]
    #[allow(clippy::incompatible_msrv)] // feature `allocator-api` explicitly requires Rust 1.100+
    pub fn new_leaked_with_origin_in<A: core::alloc::Allocator>(
        width: u32,
        height: u32,
        crop_origin: (u32, u32),
        formats: &[PlaneFormat],
        align: RowAlign,
        arena: &'a A,
    ) -> Result<Self, At<BufferError>> {
        if width == 0 || height == 0 || formats.is_empty() || formats.len() > MAX_PLANES {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        raw_validate_format_roles(formats)?;
        let rect = PixelRect::new(crop_origin.0, crop_origin.1, width, height);
        let n = formats.len();
        let mut cursor = 0usize;
        let mut slab_align = 1usize;
        let layout = InlinePlanes::try_from_iter(
            formats.iter().map(|&fmt| {
                fmt.validate().map_err(|e| err_at(e.into()))?;
                let (pw, ph) = fmt
                    .cropped_plane_dimensions(rect)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let (stride, plane_align, plane_bytes) = plane_carve_layout(pw, ph, align, fmt)?;
                slab_align = slab_align.max(plane_align);
                let offset = cursor
                    .checked_next_multiple_of(plane_align)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                cursor = offset
                    .checked_add(plane_bytes)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                Ok((pw, ph, stride, offset, plane_bytes))
            }),
            n,
        )?;
        let slab = crate::storage::leak_zeroed_bytes_in(cursor, slab_align, arena)
            .map_err(|e| err_at(e.into()))?;
        let layout_slice = layout.as_slice();
        let (planes, _) = InlinePlanes::try_unfold(n, (slab, 0usize), |(rem, consumed), i| {
            let (pw, ph, stride, offset, plane_bytes) = layout_slice[i];
            let pad = offset - consumed;
            let (_, after_pad) = rem.split_at_mut(pad);
            let (head, tail) = after_pad.split_at_mut(plane_bytes);
            let pv = PlaneViewMut::new(head, pw, ph, stride, formats[i])?;
            Ok((pv, (tail, offset + plane_bytes)))
        })?;
        Ok(Self {
            width,
            height,
            planes,
            crop_origin,
            chroma_siting: ChromaSiting::Unknown,
            color: ColorSlot::None,
            matrix_coefficients: None,
            range: None,
            alpha: None,
            hdr: HdrSlot::Empty,
            origin: OriginSlot::Empty,
            orientation: Orientation::Identity,
        })
    }

    /// Luma width.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Luma height.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// `(width, height)`.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Absolute crop origin.
    #[inline]
    #[must_use]
    pub const fn crop_origin(&self) -> (u32, u32) {
        self.crop_origin
    }

    /// Mutable plane slice (`1..=255`; `1..=3` stack-inline).
    #[inline]
    pub fn planes_mut(&mut self) -> &mut [PlaneViewMut<'a>] {
        self.planes.as_mut_slice()
    }

    /// Buffer-free [`PlanarLayout`] describing this planar view's planes and siting.
    #[must_use]
    pub fn layout(&self) -> PlanarLayout {
        let planes = self.planes.as_slice();
        if planes.len() <= MAX_INLINE_PLANES {
            let mut fmts = [PlaneFormat::new(PlaneRole::Y, SampleType::U8); MAX_INLINE_PLANES];
            for (dst, p) in fmts.iter_mut().zip(planes.iter()) {
                *dst = p.format();
            }
            layout_from_formats(&fmts[..planes.len()], self.chroma_siting)
        } else {
            let fmts: Vec<PlaneFormat> = planes.iter().map(PlaneViewMut::format).collect();
            layout_from_formats(&fmts, self.chroma_siting)
        }
    }

    /// Fractional `(dx, dy)` offset of plane `index`'s `(0, 0)` sample relative to this view's
    /// top-left `(0, 0)` pixel in luma-pixel units, accounting for both [`chroma_siting`](Self::chroma_siting)
    /// and [`crop_origin`](Self::crop_origin).
    #[inline]
    #[must_use]
    pub fn plane_sample_offset(&self, index: usize) -> Option<(f32, f32)> {
        let plane = self.planes.as_slice().get(index)?;
        plane_sample_offset_for(plane.format(), self.crop_origin, self.chroma_siting)
    }

    /// Immutable plane slice (`1..=255`; `1..=3` stack-inline).
    #[inline]
    #[must_use]
    pub fn planes(&self) -> &[PlaneViewMut<'a>] {
        self.planes.as_slice()
    }

    /// Sum of tight (unpadded) active byte footprints across all planes.
    #[inline]
    #[must_use]
    pub fn tight_byte_len(&self) -> usize {
        self.planes().iter().map(|p| p.tight_byte_len()).sum()
    }

    /// Chroma siting.
    #[inline]
    #[must_use]
    pub const fn chroma_siting(&self) -> ChromaSiting {
        self.chroma_siting
    }

    /// Set chroma siting.
    #[inline]
    #[must_use]
    pub const fn with_chroma_siting(mut self, s: ChromaSiting) -> Self {
        self.chroma_siting = s;
        self
    }

    /// Matrix coefficients.
    #[inline]
    #[must_use]
    pub const fn matrix_coefficients(&self) -> Option<MatrixCoefficients> {
        self.matrix_coefficients
    }

    /// Set matrix coefficients.
    #[inline]
    #[must_use]
    pub const fn with_matrix_coefficients(mut self, m: MatrixCoefficients) -> Self {
        self.matrix_coefficients = Some(m);
        self
    }

    /// Set signal range override.
    #[inline]
    #[must_use]
    pub const fn with_range_override(mut self, r: SignalRange) -> Self {
        self.range = Some(r);
        self
    }

    /// Set alpha mode override.
    #[inline]
    #[must_use]
    pub const fn with_alpha_override(mut self, a: AlphaMode) -> Self {
        self.alpha = Some(a);
        self
    }

    /// Optional color interpretation.
    #[inline]
    #[must_use]
    pub fn color(&self) -> Option<&ColorSpace> {
        self.color.as_ref()
    }

    /// Effective signal range.
    #[inline]
    #[must_use]
    pub fn effective_range(&self) -> Option<SignalRange> {
        self.range
            .or_else(|| self.color().and_then(ColorSpace::range))
    }

    /// Effective alpha mode (plane-aware).
    #[inline]
    #[must_use]
    pub fn effective_alpha(&self) -> Option<AlphaMode> {
        let has_alpha = self
            .planes
            .as_slice()
            .iter()
            .any(|p| p.format().role() == PlaneRole::Alpha);
        if !has_alpha {
            return None;
        }
        self.alpha
            .or_else(|| self.color().map(ColorSpace::alpha))
            .filter(|&a| a != AlphaMode::None)
    }

    /// Pending display orientation.
    #[inline]
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// Set pending orientation in place.
    #[inline]
    pub fn set_orientation(&mut self, o: Orientation) {
        self.orientation = o;
    }

    /// Attach owned color space.
    #[inline]
    #[must_use]
    pub fn with_color(mut self, c: ColorSpace) -> Self {
        self.color = ColorSlot::Owned(c);
        self
    }

    /// Mutable reference to plane `idx`.
    #[inline]
    #[must_use]
    pub fn plane_mut(&mut self, idx: usize) -> Option<&mut PlaneViewMut<'a>> {
        self.planes.as_mut_slice().get_mut(idx)
    }

    /// Downgrade into an immutable [`PlanarView<'a>`] retaining `'a`.
    #[inline]
    #[must_use]
    pub fn into_view(self) -> PlanarView<'a> {
        let planes = match self.planes {
            InlinePlanes::One([p0]) => InlinePlanes::One([p0.into_view()]),
            InlinePlanes::Two([p0, p1]) => InlinePlanes::Two([p0.into_view(), p1.into_view()]),
            InlinePlanes::Three([p0, p1, p2]) => {
                InlinePlanes::Three([p0.into_view(), p1.into_view(), p2.into_view()])
            }
            InlinePlanes::Four([p0, p1, p2, p3]) => InlinePlanes::Four([
                p0.into_view(),
                p1.into_view(),
                p2.into_view(),
                p3.into_view(),
            ]),
            InlinePlanes::Heap(b) => InlinePlanes::Heap(
                b.into_vec()
                    .into_iter()
                    .map(PlaneViewMut::into_view)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
        };
        PlanarView {
            width: self.width,
            height: self.height,
            planes,
            crop_origin: self.crop_origin,
            chroma_siting: self.chroma_siting,
            color: self.color,
            matrix_coefficients: self.matrix_coefficients,
            range: self.range,
            alpha: self.alpha,
            claims: SampleClaims::NONE,
            hdr: self.hdr,
            origin: self.origin,
            orientation: self.orientation,
        }
    }

    /// Zero-copy consuming mutable crop preserving absolute chroma phase (`crop_origin`).
    pub fn into_crop(self, rect: PixelRect) -> Result<PlanarViewMut<'a>, At<BufferError>> {
        let new_origin = raw_new_origin(self.size(), self.crop_origin, rect)?;
        let old_origin = self.crop_origin;
        let planes = self.planes.try_into_map(|p| {
            let pr = raw_plane_crop(p.format(), old_origin, new_origin, rect.width, rect.height)?;
            p.into_crop(pr)
        })?;
        Ok(PlanarViewMut {
            width: rect.width,
            height: rect.height,
            planes,
            crop_origin: new_origin,
            chroma_siting: self.chroma_siting,
            color: self.color,
            matrix_coefficients: self.matrix_coefficients,
            range: self.range,
            alpha: self.alpha,
            hdr: self.hdr,
            origin: self.origin,
            orientation: self.orientation,
        })
    }

    /// Zero-copy consuming horizontal mutable strip slice.
    #[inline]
    pub fn into_sub_rows(
        self,
        start_y: u32,
        row_count: u32,
    ) -> Result<PlanarViewMut<'a>, At<BufferError>> {
        let w = self.width;
        self.into_crop(PixelRect::new(0, start_y, w, row_count))
    }

    /// Zero-copy borrowed mutable crop preserving absolute chroma phase (`crop_origin`).
    pub fn crop_mut(&mut self, rect: PixelRect) -> Result<PlanarViewMut<'_>, At<BufferError>> {
        let new_origin = raw_new_origin(self.size(), self.crop_origin, rect)?;
        let old_origin = self.crop_origin;
        let planes = InlinePlanes::try_map_mut(self.planes.as_mut_slice(), |p| {
            let pr = raw_plane_crop(p.format(), old_origin, new_origin, rect.width, rect.height)?;
            p.crop_mut(pr)
        })?;
        Ok(PlanarViewMut {
            width: rect.width,
            height: rect.height,
            planes,
            crop_origin: new_origin,
            chroma_siting: self.chroma_siting,
            color: self.color.reborrow(),
            matrix_coefficients: self.matrix_coefficients,
            range: self.range,
            alpha: self.alpha,
            hdr: self.hdr.reborrow(),
            origin: self.origin.reborrow(),
            orientation: self.orientation,
        })
    }

    /// Zero-copy borrowed mutable horizontal strip slice.
    #[inline]
    pub fn sub_rows_mut(
        &mut self,
        start_y: u32,
        row_count: u32,
    ) -> Result<PlanarViewMut<'_>, At<BufferError>> {
        self.crop_mut(PixelRect::new(0, start_y, self.width, row_count))
    }

    /// Borrow as an immutable [`PlanarView<'_>`] (zero allocation).
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> PlanarView<'_> {
        let slice = self.planes.as_slice();
        let planes = InlinePlanes::from_iter(slice.iter().map(PlaneViewMut::as_view), slice.len());
        PlanarView {
            width: self.width,
            height: self.height,
            planes,
            crop_origin: self.crop_origin,
            chroma_siting: self.chroma_siting,
            color: self.color.reborrow(),
            matrix_coefficients: self.matrix_coefficients,
            range: self.range,
            alpha: self.alpha,
            claims: SampleClaims::NONE,
            hdr: self.hdr.reborrow(),
            origin: self.origin.reborrow(),
            orientation: self.orientation,
        }
    }
}

/// Concrete owned multi-plane primary image holding validated [`PlaneBuf`]s (`1..=255`;
/// `1..=3` views stay stack-inline with 0 allocation) with intrinsic co-banded support
/// (`PlanarBuf::new_banded`) and single-slab pooled video checkout.
#[derive(Clone, Debug)]
pub struct PlanarBuf {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) planes: Vec<PlaneBuf>,
    pub(crate) crop_origin: (u32, u32),
    pub(crate) chroma_siting: ChromaSiting,
    pub(crate) color: Option<Arc<ColorSpace>>,
    pub(crate) matrix_coefficients: Option<MatrixCoefficients>,
    pub(crate) range: Option<SignalRange>,
    pub(crate) alpha: Option<AlphaMode>,
    pub(crate) claims: SampleClaims,
    pub(crate) hdr: Option<Arc<HdrMetadata>>,
    pub(crate) origin: Option<Arc<ColorOrigin>>,
    pub(crate) orientation: Orientation,
}

impl PlanarBuf {
    /// Validate and adopt owned primary component planes at frame origin `(0, 0)`.
    pub fn new(width: u32, height: u32, planes: Vec<PlaneBuf>) -> Result<Self, At<BufferError>> {
        Self::new_with_crop_origin(width, height, (0, 0), ChromaSiting::Unknown, planes)
    }

    /// Validate and adopt owned primary component planes with explicit crop origin.
    pub fn new_with_crop_origin(
        width: u32,
        height: u32,
        crop_origin: (u32, u32),
        chroma_siting: ChromaSiting,
        planes: Vec<PlaneBuf>,
    ) -> Result<Self, At<BufferError>> {
        validate_bufs(width, height, crop_origin, &planes)?;
        Ok(Self {
            width,
            height,
            planes,
            crop_origin,
            chroma_siting,
            color: None,
            matrix_coefficients: None,
            range: None,
            alpha: None,
            claims: SampleClaims::NONE,
            hdr: None,
            origin: None,
            orientation: Orientation::Identity,
        })
    }

    /// Allocate a zeroed single-slab planar buffer with the specified [`PlaneFormat`]s.
    #[inline]
    pub fn new_zeroed(
        width: u32,
        height: u32,
        formats: &[PlaneFormat],
        align: RowAlign,
    ) -> Result<Self, At<BufferError>> {
        Self::new_zeroed_with_origin(width, height, (0, 0), formats, align)
    }

    /// Allocate a zeroed single-slab planar buffer with explicit `crop_origin` (preserving
    /// absolute chroma phase for cropped or streaming strips).
    pub fn new_zeroed_with_origin(
        width: u32,
        height: u32,
        crop_origin: (u32, u32),
        formats: &[PlaneFormat],
        align: RowAlign,
    ) -> Result<Self, At<BufferError>> {
        if width == 0 || height == 0 || formats.is_empty() || formats.len() > MAX_PLANES {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        raw_validate_format_roles(formats)?;
        let rect = PixelRect::new(crop_origin.0, crop_origin.1, width, height);
        let mut planes = Vec::new();
        planes
            .try_reserve_exact(formats.len())
            .map_err(|_| err_at(BufferError::AllocationFailed))?;
        for &fmt in formats {
            fmt.validate().map_err(|e| err_at(e.into()))?;
            let (pw, ph) = fmt
                .cropped_plane_dimensions(rect)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            planes.push(PlaneBuf::new_aligned(pw, ph, fmt, align)?);
        }
        Self::new_with_crop_origin(width, height, crop_origin, ChromaSiting::Unknown, planes)
    }

    /// Allocate a zeroed mutable [`PlanarBuf`] using a custom Rust 1.100+
    /// [`core::alloc::Allocator`].
    ///
    /// Each plane owns an independent mutable slab backed by `alloc`, so
    /// [`Self::try_as_view_mut`] and [`Self::planes_mut`] succeed in place without CoW.
    /// For one single shared 64B slab across all planes, see [`Self::new_shared_slab_with_in`].
    #[cfg(feature = "allocator-api")]
    #[inline]
    pub fn new_zeroed_in<A: core::alloc::Allocator + Clone + Send + Sync + 'static>(
        width: u32,
        height: u32,
        formats: &[PlaneFormat],
        align: RowAlign,
        alloc: A,
    ) -> Result<Self, At<BufferError>> {
        Self::new_zeroed_with_origin_in(width, height, (0, 0), formats, align, alloc)
    }

    /// Allocate a zeroed mutable [`PlanarBuf`] with explicit `crop_origin` using a custom
    /// Rust 1.100+ [`core::alloc::Allocator`].
    #[cfg(feature = "allocator-api")]
    pub fn new_zeroed_with_origin_in<A: core::alloc::Allocator + Clone + Send + Sync + 'static>(
        width: u32,
        height: u32,
        crop_origin: (u32, u32),
        formats: &[PlaneFormat],
        align: RowAlign,
        alloc: A,
    ) -> Result<Self, At<BufferError>> {
        if width == 0 || height == 0 || formats.is_empty() || formats.len() > MAX_PLANES {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        raw_validate_format_roles(formats)?;
        let rect = PixelRect::new(crop_origin.0, crop_origin.1, width, height);
        let mut planes = Vec::new();
        planes
            .try_reserve_exact(formats.len())
            .map_err(|_| err_at(BufferError::AllocationFailed))?;
        for &fmt in formats {
            fmt.validate().map_err(|e| err_at(e.into()))?;
            let (pw, ph) = fmt
                .cropped_plane_dimensions(rect)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            planes.push(PlaneBuf::new_aligned_in(pw, ph, fmt, align, alloc.clone())?);
        }
        Self::new_with_crop_origin(width, height, crop_origin, ChromaSiting::Unknown, planes)
    }

    /// Allocate **ONE** 64-byte aligned custom-allocator slab covering all planes (`1..=255`) at
    /// 64B offsets, lend simultaneous disjoint mutable [`PlaneViewMut<'_>`]s to `init`, and
    /// freeze the shared slab across every [`PlaneBuf`] in the returned [`PlanarBuf`].
    ///
    /// Does not require `A: Clone`. Dropping the returned [`PlanarBuf`] (and any clones of its
    /// planes) frees the single slab back to `alloc`.
    #[cfg(feature = "allocator-api")]
    #[allow(clippy::incompatible_msrv)] // feature `allocator-api` explicitly requires Rust 1.100+
    pub fn new_shared_slab_with_in<A: core::alloc::Allocator + Send + Sync + 'static, E>(
        width: u32,
        height: u32,
        align: RowAlign,
        formats: &[PlaneFormat],
        alloc: A,
        init: impl FnOnce(&mut [PlaneViewMut<'_>]) -> Result<(), E>,
    ) -> Result<Self, Result<At<BufferError>, E>> {
        use crate::storage::ByteStorageMut;
        if width == 0 || height == 0 || formats.is_empty() || formats.len() > MAX_PLANES {
            return Err(Ok(err_at(BufferError::InvalidDimensions)));
        }
        raw_validate_format_roles(formats).map_err(Ok)?;
        let rect = PixelRect::new(0, 0, width, height);
        let n = formats.len();
        let mut cursor = 0usize;
        let layout = InlinePlanes::try_from_iter(
            formats.iter().map(|&fmt| {
                fmt.validate().map_err(|e| err_at(e.into()))?;
                let (pw, ph) = fmt
                    .cropped_plane_dimensions(rect)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let (stride, _) = plane_aligned_stride(pw, fmt, align)?;
                let plane_bytes = (ph as usize)
                    .checked_mul(stride)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let padded_len = plane_bytes
                    .checked_next_multiple_of(64)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let offset = cursor;
                cursor = cursor
                    .checked_add(padded_len)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                Ok((pw, ph, stride, offset, padded_len))
            }),
            n,
        )
        .map_err(Ok)?;
        let layout_slice = layout.as_slice();
        let mut slab =
            crate::storage::alloc_aligned64_in(cursor, alloc).map_err(|e| Ok(err_at(e.into())))?;
        {
            let (mut views, _) = InlinePlanes::try_unfold(n, slab.as_bytes_mut(), |rem, i| {
                let (pw, ph, stride, _, padded_len) = layout_slice[i];
                let (head, tail) = rem.split_at_mut(padded_len);
                let pv = PlaneViewMut::new(head, pw, ph, stride, formats[i])?;
                Ok((pv, tail))
            })
            .map_err(Ok)?;
            init(views.as_mut_slice()).map_err(Err)?;
        }
        let shared = Arc::new(slab);
        let mut planes = Vec::new();
        planes
            .try_reserve_exact(n)
            .map_err(|_| Ok(err_at(BufferError::AllocationFailed)))?;
        for (&(pw, ph, stride, offset, _), &fmt) in layout_slice.iter().zip(formats.iter()) {
            let pb = PlaneBuf::from_external_with_byte_offset(
                shared.clone(),
                offset,
                pw,
                ph,
                stride,
                fmt,
            )
            .map_err(|(e, _)| Ok(e))?;
            planes.push(pb);
        }
        let mut planar = Self::new(width, height, planes).map_err(Ok)?;
        planar.claims = SampleClaims::NONE;
        Ok(planar)
    }

    /// Allocate a co-banded planar buffer capped by `sizing` (default 16 MiB), aligning luma
    /// band height to the maximum vertical subsampling divisor across all planes.
    #[inline]
    pub fn new_banded(
        width: u32,
        height: u32,
        formats: &[PlaneFormat],
        sizing: BandSizing,
    ) -> Result<Self, At<BufferError>> {
        Self::new_banded_aligned(width, height, formats, RowAlign::Tight, sizing)
    }

    /// Allocate a co-banded planar buffer with explicit [`RowAlign`] and [`BandSizing`].
    pub fn new_banded_aligned(
        width: u32,
        height: u32,
        formats: &[PlaneFormat],
        align: RowAlign,
        sizing: BandSizing,
    ) -> Result<Self, At<BufferError>> {
        if width == 0 || height == 0 || formats.is_empty() || formats.len() > MAX_PLANES {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        raw_validate_format_roles(formats)?;
        let rect = PixelRect::new(0, 0, width, height);
        let mut max_sy = 1u32;
        let mut total_luma_row_bytes = 0usize;
        for &fmt in formats {
            fmt.validate().map_err(|e| err_at(e.into()))?;
            let (pw, _) = fmt
                .cropped_plane_dimensions(rect)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            let (_, sy) = fmt.subsampling_divisors();
            max_sy = max_sy.max(u32::from(sy));
            let (stride, _) = plane_aligned_stride(pw, fmt, align)?;
            total_luma_row_bytes =
                total_luma_row_bytes.saturating_add(stride.div_ceil(usize::from(sy)));
        }
        let luma_band_rows = sizing.resolve_rows_per_band(total_luma_row_bytes, height, max_sy)?;
        let mut planes = Vec::new();
        planes
            .try_reserve_exact(formats.len())
            .map_err(|_| err_at(BufferError::AllocationFailed))?;
        for &fmt in formats {
            let (pw, ph) = fmt
                .cropped_plane_dimensions(rect)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            let (_, sy) = fmt.subsampling_divisors();
            let p_rows = NonZeroU32::new((luma_band_rows.get() / u32::from(sy)).max(1))
                .expect("positive plane band rows");
            planes.push(PlaneBuf::new_banded_aligned(
                pw,
                ph,
                fmt,
                align,
                BandSizing::RowsPerBand(p_rows.get()),
            )?);
        }
        Self::new(width, height, planes)
    }

    /// Luma width (`const fn`).
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Luma height (`const fn`).
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// `(width, height)`.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Absolute crop origin preserving chroma subsampling phase.
    #[inline]
    #[must_use]
    pub const fn crop_origin(&self) -> (u32, u32) {
        self.crop_origin
    }

    /// Owned primary planes (`1..=255`).
    #[inline]
    #[must_use]
    pub fn planes(&self) -> &[PlaneBuf] {
        &self.planes
    }

    /// Mutable access to owned primary planes (clears cached [`SampleClaims`]).
    #[inline]
    pub fn planes_mut(&mut self) -> &mut [PlaneBuf] {
        self.claims = SampleClaims::NONE;
        &mut self.planes
    }

    /// Find an owned primary plane by [`PlaneRole`].
    #[inline]
    #[must_use]
    pub fn plane_by_role(&self, role: PlaneRole) -> Option<&PlaneBuf> {
        self.planes.iter().find(|p| p.format().role() == role)
    }

    /// Sum of tight (unpadded) active byte footprints across all planes.
    #[inline]
    #[must_use]
    pub fn tight_byte_len(&self) -> usize {
        self.planes.iter().map(|p| p.tight_byte_len()).sum()
    }

    /// Number of horizontal bands (`1` for single-slab planar buffers).
    #[inline]
    #[must_use]
    pub fn band_count(&self) -> usize {
        self.planes[band_anchor_index_bufs(&self.planes)].band_count()
    }

    /// Buffer-free [`PlanarLayout`] describing this planar buffer's planes and siting.
    #[must_use]
    pub fn layout(&self) -> PlanarLayout {
        if self.planes.len() <= MAX_INLINE_PLANES {
            let mut fmts = [PlaneFormat::new(PlaneRole::Y, SampleType::U8); MAX_INLINE_PLANES];
            for (dst, p) in fmts.iter_mut().zip(self.planes.iter()) {
                *dst = p.format();
            }
            layout_from_formats(&fmts[..self.planes.len()], self.chroma_siting)
        } else {
            let fmts: Vec<PlaneFormat> = self.planes.iter().map(PlaneBuf::format).collect();
            layout_from_formats(&fmts, self.chroma_siting)
        }
    }

    /// Fractional `(dx, dy)` offset of plane `index`'s `(0, 0)` sample relative to this buffer's
    /// top-left `(0, 0)` pixel in luma-pixel units, accounting for both [`chroma_siting`](Self::chroma_siting)
    /// and [`crop_origin`](Self::crop_origin).
    #[inline]
    #[must_use]
    pub fn plane_sample_offset(&self, index: usize) -> Option<(f32, f32)> {
        let plane = self.planes.get(index)?;
        plane_sample_offset_for(plane.format(), self.crop_origin, self.chroma_siting)
    }

    /// Update `crop_origin` in place in O(1) with zero allocations, validating that every
    /// stored plane still matches `cropped_plane_dimensions` for the new origin.
    pub fn try_set_crop_origin(&mut self, crop_origin: (u32, u32)) -> Result<(), At<BufferError>> {
        let rect = PixelRect::new(crop_origin.0, crop_origin.1, self.width, self.height);
        for p in &self.planes {
            if p.format().cropped_plane_dimensions(rect) != Some((p.width(), p.height())) {
                return Err(err_at(BufferError::InvalidDimensions));
            }
        }
        self.crop_origin = crop_origin;
        Ok(())
    }

    /// Whether this planar buffer is co-banded across multiple slabs.
    #[inline]
    #[must_use]
    pub fn is_banded(&self) -> bool {
        self.planes.iter().any(PlaneBuf::is_banded)
    }

    /// Chroma siting.
    #[inline]
    #[must_use]
    pub const fn chroma_siting(&self) -> ChromaSiting {
        self.chroma_siting
    }

    /// Set chroma siting.
    #[inline]
    #[must_use]
    pub const fn with_chroma_siting(mut self, s: ChromaSiting) -> Self {
        self.chroma_siting = s;
        self
    }

    /// Matrix coefficients.
    #[inline]
    #[must_use]
    pub const fn matrix_coefficients(&self) -> Option<MatrixCoefficients> {
        self.matrix_coefficients
    }

    /// Set matrix coefficients.
    #[inline]
    #[must_use]
    pub const fn with_matrix_coefficients(mut self, m: MatrixCoefficients) -> Self {
        self.matrix_coefficients = Some(m);
        self
    }

    /// Signal range override.
    #[inline]
    #[must_use]
    pub const fn range_override(&self) -> Option<SignalRange> {
        self.range
    }

    /// Set signal range override.
    #[inline]
    #[must_use]
    pub const fn with_range_override(mut self, r: SignalRange) -> Self {
        self.range = Some(r);
        self
    }

    /// Alpha mode override.
    #[inline]
    #[must_use]
    pub const fn alpha_override(&self) -> Option<AlphaMode> {
        self.alpha
    }

    /// Set alpha mode override.
    #[inline]
    #[must_use]
    pub const fn with_alpha_override(mut self, a: AlphaMode) -> Self {
        self.alpha = Some(a);
        self
    }

    /// Borrow active [`ColorSpace`] if declared.
    #[inline]
    #[must_use]
    pub fn color(&self) -> Option<&ColorSpace> {
        self.color.as_deref()
    }

    /// Attach [`ColorSpace`].
    #[inline]
    #[must_use]
    pub fn with_color(mut self, color: ColorSpace) -> Self {
        self.color = Some(Arc::new(color));
        self
    }

    /// Effective signal range.
    #[inline]
    #[must_use]
    pub fn effective_range(&self) -> Option<SignalRange> {
        self.range
            .or_else(|| self.color().and_then(ColorSpace::range))
    }

    /// Effective alpha mode (plane-aware).
    #[inline]
    #[must_use]
    pub fn effective_alpha(&self) -> Option<AlphaMode> {
        let has_alpha = self
            .planes
            .iter()
            .any(|p| p.format().role() == PlaneRole::Alpha);
        if !has_alpha {
            return None;
        }
        self.alpha
            .or_else(|| self.color().map(ColorSpace::alpha))
            .filter(|&a| a != AlphaMode::None)
    }

    /// Attached sample claims.
    #[inline]
    #[must_use]
    pub const fn attached_claims(&self) -> SampleClaims {
        self.claims
    }

    /// Attach assumed sample claims.
    #[inline]
    pub fn assume_claims(&mut self, claims: SampleClaims) {
        self.claims = claims;
    }

    /// Pending orientation.
    #[inline]
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// Display dimensions after pending orientation.
    #[inline]
    #[must_use]
    pub const fn display_dimensions(&self) -> (u32, u32) {
        self.orientation.output_dimensions(self.width, self.height)
    }

    /// Set pending orientation (builder).
    #[inline]
    #[must_use]
    pub const fn with_orientation(mut self, o: Orientation) -> Self {
        self.orientation = o;
        self
    }

    /// Set pending orientation in place.
    #[inline]
    pub fn set_orientation(&mut self, o: Orientation) {
        self.orientation = o;
    }

    /// Compose pending orientation.
    #[inline]
    #[must_use]
    pub const fn compose_orientation(mut self, delta: Orientation) -> Self {
        self.orientation = self.orientation.then(delta);
        self
    }

    /// Borrow HDR metadata if non-empty.
    #[inline]
    #[must_use]
    pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
        self.hdr.as_deref()
    }

    /// Descriptive HDR metadata by value.
    #[inline]
    #[must_use]
    pub fn hdr(&self) -> HdrMetadata {
        self.hdr.as_deref().cloned().unwrap_or_default()
    }

    /// Attach HDR metadata.
    #[inline]
    #[must_use]
    pub fn with_hdr(mut self, hdr: HdrMetadata) -> Self {
        self.hdr = if hdr.is_empty() {
            None
        } else {
            Some(Arc::new(hdr))
        };
        self
    }

    /// Borrow original container provenance if attached.
    #[inline]
    #[must_use]
    pub fn origin(&self) -> Option<&ColorOrigin> {
        self.origin.as_deref()
    }

    /// Attach container provenance.
    #[inline]
    #[must_use]
    pub fn with_origin(mut self, origin: ColorOrigin) -> Self {
        self.origin = Some(Arc::new(origin));
        self
    }

    /// Borrow as an O(1), zero-allocation stack-inline [`PlanarView<'_>`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> PlanarView<'_> {
        let planes =
            InlinePlanes::from_iter(self.planes.iter().map(PlaneBuf::as_view), self.planes.len());
        PlanarView {
            width: self.width,
            height: self.height,
            planes,
            crop_origin: self.crop_origin,
            chroma_siting: self.chroma_siting,
            color: ColorSlot::from_option_ref(self.color.as_deref()),
            matrix_coefficients: self.matrix_coefficients,
            range: self.range,
            alpha: self.alpha,
            claims: self.claims,
            hdr: HdrSlot::from_option_ref(self.hdr.as_deref()),
            origin: OriginSlot::from_option_ref(self.origin.as_deref()),
            orientation: self.orientation,
        }
    }

    /// Fallibly borrow as a mutable [`PlanarViewMut<'_>`] (promoting any shared slabs via CoW).
    pub fn try_as_view_mut(&mut self) -> Result<PlanarViewMut<'_>, At<BufferError>> {
        for p in &mut self.planes {
            let rb = p.row_bytes();
            let h = p.height();
            p.backing.ensure_mutable(h, rb)?;
        }
        self.claims = SampleClaims::NONE;
        let planes = InlinePlanes::try_map_mut(&mut self.planes, PlaneBuf::try_as_view_mut)?;
        Ok(PlanarViewMut {
            width: self.width,
            height: self.height,
            planes,
            crop_origin: self.crop_origin,
            chroma_siting: self.chroma_siting,
            color: ColorSlot::from_option_ref(self.color.as_deref()),
            matrix_coefficients: self.matrix_coefficients,
            range: self.range,
            alpha: self.alpha,
            hdr: HdrSlot::from_option_ref(self.hdr.as_deref()),
            origin: OriginSlot::from_option_ref(self.origin.as_deref()),
            orientation: self.orientation,
        })
    }

    /// Borrow as a mutable [`PlanarViewMut<'_>`].
    #[inline]
    pub fn as_view_mut(&mut self) -> PlanarViewMut<'_> {
        self.try_as_view_mut()
            .expect("PlanarBuf CoW promotion failed")
    }

    /// Iterate co-registered contiguous [`PlanarBandView<'_>`] slices.
    #[inline]
    #[must_use]
    pub fn bands(&self) -> PlanarBands<'_> {
        self.as_view().bands()
    }

    /// Zero-copy borrowed mutable crop preserving absolute chroma phase.
    #[inline]
    pub fn crop_view_mut(&mut self, rect: PixelRect) -> Result<PlanarViewMut<'_>, At<BufferError>> {
        self.try_as_view_mut()?.into_crop(rect)
    }

    /// Zero-copy borrowed crop preserving absolute chroma phase.
    #[inline]
    pub fn crop_view(&self, rect: PixelRect) -> Result<PlanarView<'_>, At<BufferError>> {
        self.as_view().crop(rect)
    }

    /// Zero-copy owned crop retaining existing plane storage and updating `crop_origin`.
    pub fn into_crop(mut self, rect: PixelRect) -> Result<Self, At<BufferError>> {
        let new_origin = raw_new_origin(self.size(), self.crop_origin, rect)?;
        let old_origin = self.crop_origin;
        let mut out = Vec::new();
        out.try_reserve_exact(self.planes.len())
            .map_err(|_| err_at(BufferError::AllocationFailed))?;
        for p in self.planes {
            let pr = raw_plane_crop(p.format(), old_origin, new_origin, rect.width, rect.height)?;
            out.push(p.into_crop(pr)?);
        }
        self.width = rect.width;
        self.height = rect.height;
        self.crop_origin = new_origin;
        self.planes = out;
        Ok(self)
    }

    /// Decompose into owned primary planes.
    #[inline]
    #[must_use]
    pub fn into_planes(self) -> Vec<PlaneBuf> {
        self.planes
    }
}

impl BufferPool {
    /// Allocate ONE 64-byte aligned pooled slab covering all planes (`1..=255`; `1..=3` stack-inline)
    /// at 64B-aligned offsets, lend simultaneous disjoint mutable [`PlaneViewMut<'_>`]s to `init`
    /// via `split_at_mut`, and freeze the single slab into a [`SharedAlignedSlab`] shared by every
    /// [`PlaneBuf`].
    ///
    /// When the returned [`PlanarBuf`] (and any clones of its planes) drops, the single
    /// underlying allocation returns automatically to this [`BufferPool`].
    pub fn checkout_planar_with<E>(
        &self,
        width: u32,
        height: u32,
        align: RowAlign,
        formats: &[PlaneFormat],
        init: impl FnOnce(&mut [PlaneViewMut<'_>]) -> Result<(), E>,
    ) -> Result<PlanarBuf, Result<At<BufferError>, E>> {
        if width == 0 || height == 0 || formats.is_empty() || formats.len() > MAX_PLANES {
            return Err(Ok(err_at(BufferError::InvalidDimensions)));
        }
        raw_validate_format_roles(formats).map_err(Ok)?;
        let rect = PixelRect::new(0, 0, width, height);
        let n = formats.len();
        let mut cursor = 0usize;
        let layout = InlinePlanes::try_from_iter(
            formats.iter().map(|&fmt| {
                fmt.validate().map_err(|e| err_at(e.into()))?;
                let (pw, ph) = fmt
                    .cropped_plane_dimensions(rect)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let (stride, _) = plane_aligned_stride(pw, fmt, align)?;
                let plane_bytes = (ph as usize)
                    .checked_mul(stride)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let padded_len = plane_bytes
                    .checked_next_multiple_of(64)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let offset = cursor;
                cursor = cursor
                    .checked_add(padded_len)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                Ok((pw, ph, stride, offset, padded_len))
            }),
            n,
        )
        .map_err(Ok)?;
        let layout_slice = layout.as_slice();
        let mut pooled = self
            .checkout_pooled(cursor)
            .map_err(|e| Ok(err_at(e.into())))?;
        {
            let (mut views, _) = InlinePlanes::try_unfold(n, pooled.as_bytes_mut(), |rem, i| {
                let (pw, ph, stride, _, padded_len) = layout_slice[i];
                let (head, tail) = rem.split_at_mut(padded_len);
                let pv = PlaneViewMut::new(head, pw, ph, stride, formats[i])?;
                Ok((pv, tail))
            })
            .map_err(Ok)?;
            init(views.as_mut_slice()).map_err(Err)?;
        }
        let shared = SharedAlignedSlab::from_pooled(pooled);
        let mut planes = Vec::new();
        planes
            .try_reserve_exact(n)
            .map_err(|_| Ok(err_at(BufferError::AllocationFailed)))?;
        for (&(pw, ph, stride, offset, _), &fmt) in layout_slice.iter().zip(formats.iter()) {
            let pb = PlaneBuf::from_shared_slab(shared.clone(), offset, pw, ph, stride, fmt)
                .map_err(Ok)?;
            planes.push(pb);
        }
        let mut planar = PlanarBuf::new(width, height, planes).map_err(Ok)?;
        planar.claims = SampleClaims::NONE;
        Ok(planar)
    }
}

#[cfg(test)]
mod planar_siting_and_band_tests {
    use super::*;
    use crate::ChromaSubsampling;
    use crate::bands::BandSizing;

    #[test]
    fn plane_sample_offset_handles_full_res_and_odd_crop_phase() {
        let fmts = [
            PlaneFormat::new(PlaneRole::R, SampleType::U8),
            PlaneFormat::new(PlaneRole::G, SampleType::U8),
            PlaneFormat::new(PlaneRole::B, SampleType::U8).with_subsampling_420(),
        ];
        let mut buf = PlanarBuf::new_zeroed(16, 16, &fmts, RowAlign::Tight).unwrap();
        // Unknown siting: (1,1) planes still have exact (0.0, 0.0); subsampled plane is None.
        assert_eq!(buf.plane_sample_offset(0), Some((0.0, 0.0)));
        assert_eq!(buf.plane_sample_offset(1), Some((0.0, 0.0)));
        assert_eq!(buf.plane_sample_offset(2), None);
        assert_eq!(buf.plane_sample_offset(3), None);
        assert_eq!(buf.layout().subsampling(), ChromaSubsampling::PerPlane);

        buf = buf.with_chroma_siting(ChromaSiting::Center);
        let view = buf.as_view();
        assert_eq!(view.plane_sample_offset(0), Some((0.0, 0.0)));
        assert_eq!(view.plane_sample_offset(2), Some((0.5, 0.5)));

        // Odd crop origin (1, 3) shifts sample (0, 0) of the 2x2 plane by -(1, 1).
        let cropped = view.crop(PixelRect::new(1, 3, 7, 5)).unwrap();
        assert_eq!(cropped.crop_origin(), (1, 3));
        assert_eq!(cropped.plane_sample_offset(0), Some((0.0, 0.0)));
        assert_eq!(cropped.plane_sample_offset(2), Some((-0.5, -0.5)));

        let tl = buf.clone().with_chroma_siting(ChromaSiting::TopLeft);
        let tl_cropped = tl.as_view().crop(PixelRect::new(1, 3, 7, 5)).unwrap();
        assert_eq!(tl_cropped.plane_sample_offset(2), Some((-1.0, -1.0)));
    }

    #[test]
    fn planar_bands_anchor_on_full_vertical_res_even_when_plane_zero_is_subsampled() {
        // Plane 0 is 2x2 subsampled B; planes 1 and 2 are full-res G and R.
        let fmts = [
            PlaneFormat::new(PlaneRole::B, SampleType::U8).with_subsampling_420(),
            PlaneFormat::new(PlaneRole::G, SampleType::U8),
            PlaneFormat::new(PlaneRole::R, SampleType::U8),
        ];
        let buf = PlanarBuf::new_banded(12, 10, &fmts, BandSizing::RowsPerBand(4)).unwrap();
        let view = buf.as_view().crop(PixelRect::new(0, 1, 12, 9)).unwrap();
        let mut covered = 0u32;
        for band in view.bands() {
            assert_eq!(band.start_y, covered);
            assert_eq!(band.view.planes()[1].height(), band.view.height());
            assert_eq!(band.view.planes()[2].height(), band.view.height());
            let expected_b = fmts[0]
                .cropped_plane_dimensions(PixelRect::new(
                    0,
                    band.view.crop_origin().1,
                    12,
                    band.view.height(),
                ))
                .unwrap();
            assert_eq!(
                (
                    band.view.planes()[0].width(),
                    band.view.planes()[0].height()
                ),
                expected_b
            );
            covered += band.view.height();
        }
        assert_eq!(covered, 9);
    }
}
