//! Primary-plane rasters. Geometry and role validation are erased below the wrappers.
use crate::grid::*;
use crate::pixel_ops::{box_hdr, box_origin, err_at, origin_ref};
use crate::plane::*;
use crate::raster::*;
use crate::{
    AlphaMode, At, BufferError, ChromaSiting, ColorOrigin, ColorSpace, HdrMetadata,
    MatrixCoefficients, Orientation, PixelRect, PlaneFormat, PlaneRole, RowAlign, SampleClaims,
    SignalRange,
};
use alloc::{sync::Arc, vec::Vec};

/// A collection of physical primary planes, used at the erased signal boundary.
#[doc(hidden)]
pub trait PlaneStore<B: RasterBacking> {
    fn planes(&self) -> &[Grid<B, PlaneFormat>];
}
impl<B: RasterBacking> PlaneStore<B> for Vec<Grid<B, PlaneFormat>> {
    #[inline]
    fn planes(&self) -> &[Grid<B, PlaneFormat>] {
        self
    }
}
impl<B: RasterBacking> PlaneStore<B> for InlinePlanes<Grid<B, PlaneFormat>> {
    #[inline]
    fn planes(&self) -> &[Grid<B, PlaneFormat>] {
        self.as_slice()
    }
}
/// Concrete erased plane descriptors for validation and crop math.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RawPlaneInfo {
    pub format: PlaneFormat,
    pub width: u32,
    pub height: u32,
}
#[inline(never)]
pub(crate) fn raw_validate_planes(
    w: u32,
    h: u32,
    origin: (u32, u32),
    planes: &[RawPlaneInfo],
) -> Result<(), At<BufferError>> {
    if w == 0 || h == 0 || planes.is_empty() || planes.len() > 5 {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    let rect = PixelRect::new(origin.0, origin.1, w, h);
    let mut roles = [PlaneRole::Y; 5];
    for (i, p) in planes.iter().enumerate() {
        p.format.validate().map_err(|e| err_at(e.into()))?;
        if p.format.cropped_plane_dimensions(rect) != Some((p.width, p.height)) {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        roles[i] = p.format.role();
    }
    raw_validate_roles(&roles[..planes.len()])
}
#[inline(never)]
fn raw_validate_roles(roles: &[PlaneRole]) -> Result<(), At<BufferError>> {
    let mut seen = 0u32;
    for &role in roles {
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
    crate::grid::raw_check_crop(size, r)?;
    Ok((
        old.0
            .checked_add(r.x)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
        old.1
            .checked_add(r.y)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
    ))
}
fn plane_info<B: Backing>(p: &Grid<B, PlaneFormat>) -> RawPlaneInfo {
    RawPlaneInfo {
        format: p.layout(),
        width: p.width(),
        height: p.height(),
    }
}
fn validate_slice<B: Backing>(
    w: u32,
    h: u32,
    origin: (u32, u32),
    p: &[Grid<B, PlaneFormat>],
) -> Result<(), At<BufferError>> {
    raw_validate_plane_iter(w, h, origin, p.len(), &mut p.iter().map(plane_info))
}

// Fill once, then move into the compact enum out of line. Keeping the packer
// separate prevents each fallible mapping closure from being unrolled 15 times.
#[inline(never)]
pub(crate) fn from_iter_inline<U>(mut it: impl Iterator<Item = U>, n: usize) -> InlinePlanes<U> {
    let mut slots = core::array::from_fn(|_| None);
    for slot in &mut slots[..n] {
        *slot = Some(it.next().expect("validated primary-plane count"));
    }
    pack_inline_planes(n, slots)
}
#[inline(never)]
pub(crate) fn try_map_inline<I, U>(
    src: I,
    mut f: impl FnMut(I::Item) -> Result<U, At<BufferError>>,
) -> Result<InlinePlanes<U>, At<BufferError>>
where
    I: IntoIterator,
    I::IntoIter: ExactSizeIterator,
{
    let it = src.into_iter();
    let n = it.len();
    if !(1..=5).contains(&n) {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    let mut slots = core::array::from_fn(|_| None);
    for (slot, item) in slots.iter_mut().zip(it) {
        *slot = Some(f(item)?);
    }
    Ok(pack_inline_planes(n, slots))
}
#[inline(never)]
fn pack_inline_planes<U>(len: usize, slots: [Option<U>; 5]) -> InlinePlanes<U> {
    let [a, b, c, d, e] = slots;
    match len {
        1 => InlinePlanes::One([a.expect("filled plane")]),
        2 => InlinePlanes::Two([a.expect("filled plane"), b.expect("filled plane")]),
        3 => InlinePlanes::Three([
            a.expect("filled plane"),
            b.expect("filled plane"),
            c.expect("filled plane"),
        ]),
        4 => InlinePlanes::Four([
            a.expect("filled plane"),
            b.expect("filled plane"),
            c.expect("filled plane"),
            d.expect("filled plane"),
        ]),
        5 => InlinePlanes::Five([
            a.expect("filled plane"),
            b.expect("filled plane"),
            c.expect("filled plane"),
            d.expect("filled plane"),
            e.expect("filled plane"),
        ]),
        _ => unreachable!("validated primary-plane count"),
    }
}

impl<B: RasterBacking, C> Raster<B, Planar<C>> {
    /// Stored luma width.
    #[inline]
    pub fn width(&self) -> u32 {
        self.signal.width
    }
    /// Stored luma height.
    #[inline]
    pub fn height(&self) -> u32 {
        self.signal.height
    }
    /// Stored dimensions.
    #[inline]
    pub fn size(&self) -> (u32, u32) {
        (self.width(), self.height())
    }
    /// Absolute luma crop origin, preserving subsampled phase.
    #[inline]
    pub fn crop_origin(&self) -> (u32, u32) {
        self.signal.crop_origin
    }
    /// Primary component planes.
    #[inline]
    pub fn planes(&self) -> &[Grid<B, PlaneFormat>] {
        self.signal.planes.planes()
    }
    /// Declared chroma sample position.
    #[inline]
    pub fn chroma_siting(&self) -> ChromaSiting {
        self.signal.chroma_siting
    }
    /// Attach declared chroma sample position.
    #[inline]
    pub fn with_chroma_siting(mut self, s: ChromaSiting) -> Self {
        self.signal.chroma_siting = s;
        self
    }
    /// Matrix declaration, separate from RGB primaries.
    #[inline]
    pub fn matrix_coefficients(&self) -> Option<MatrixCoefficients> {
        self.signal.matrix_coefficients
    }
    /// Attach an explicit matrix declaration.
    #[inline]
    pub fn with_matrix_coefficients(mut self, m: MatrixCoefficients) -> Self {
        self.signal.matrix_coefficients = Some(m);
        self
    }
    /// Explicit range declaration.
    #[inline]
    pub fn range_override(&self) -> Option<SignalRange> {
        self.signal.range
    }
    /// Attach an explicit range declaration.
    #[inline]
    pub fn with_range_override(mut self, r: SignalRange) -> Self {
        self.signal.range = Some(r);
        self
    }
    /// Explicit alpha association.
    #[inline]
    pub fn alpha_override(&self) -> Option<AlphaMode> {
        self.signal.alpha
    }
    /// Attach alpha association to a primary alpha component.
    #[inline]
    pub fn with_alpha_override(mut self, a: AlphaMode) -> Self {
        self.signal.alpha = Some(a);
        self
    }
    /// Current sample evidence.
    #[inline]
    pub fn attached_claims(&self) -> SampleClaims {
        self.metadata.claims()
    }
    /// Pending display orientation.
    #[inline]
    pub fn orientation(&self) -> Orientation {
        self.metadata.orientation()
    }
    /// Dimensions after pending orientation.
    #[inline]
    pub fn display_dimensions(&self) -> (u32, u32) {
        self.orientation()
            .output_dimensions(self.width(), self.height())
    }
    /// Attach pending orientation without moving samples.
    #[inline]
    pub fn with_orientation(mut self, o: Orientation) -> Self {
        self.metadata.set_orientation(o);
        self
    }
    /// Set pending orientation without moving samples.
    #[inline]
    pub fn set_orientation(&mut self, o: Orientation) {
        self.metadata.set_orientation(o);
    }
    /// Compose pending orientation.
    #[inline]
    pub fn compose_orientation(self, o: Orientation) -> Self {
        let next = self.orientation().then(o);
        self.with_orientation(next)
    }
    /// Borrow optional HDR metadata without a reference-count operation.
    #[inline]
    pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
        self.metadata.hdr_ref()
    }
    /// Copy HDR metadata, defaulting only when absent.
    #[inline]
    pub fn hdr(&self) -> HdrMetadata {
        self.hdr_ref().copied().unwrap_or_default()
    }
}
macro_rules! planar_color {
    ($b:ty,$c:ty,$get:expr,$own:expr) => {
        impl Raster<$b, Planar<$c>> {
            /// Current optional color interpretation.
            #[inline]
            pub fn color(&self) -> Option<&ColorSpace> {
                self.signal.color.as_deref()
            }
            /// Attach current color interpretation.
            #[inline]
            pub fn with_color(mut self, c: ColorSpace) -> Self {
                self.signal.color = $own(c);
                self
            }
            /// Resolve explicit range before current color range.
            #[inline]
            pub fn effective_range(&self) -> Option<SignalRange> {
                self.range_override()
                    .or_else(|| self.color().and_then(ColorSpace::range))
            }
            /// Resolve alpha association only when an Alpha plane exists.
            #[inline]
            pub fn effective_alpha(&self) -> Option<AlphaMode> {
                raw_alpha(
                    self.planes()
                        .iter()
                        .any(|p| p.layout().role() == PlaneRole::Alpha),
                    self.alpha_override(),
                    self.color(),
                )
            }
        }
    };
}
planar_color!(
    Owned,
    Option<Arc<ColorSpace>>,
    |c: &Option<Arc<ColorSpace>>| c.as_deref(),
    |c| Some(Arc::new(c))
);
planar_color!(
    BandedOwned,
    Option<Arc<ColorSpace>>,
    |c: &Option<Arc<ColorSpace>>| c.as_deref(),
    |c| Some(Arc::new(c))
);
// Lifetime-preserving color access is kept explicit rather than hidden in generic closures.
macro_rules! borrowed_planar_color {
    ($b:ident) => {
        impl<'a> Raster<$b<'a>, Planar<Option<ColorCow<'a>>>> {
            /// Current color interpretation.
            #[inline]
            pub fn color(&self) -> Option<&ColorSpace> {
                self.signal.color.as_ref().map(ColorCow::as_color)
            }
            /// Attach shared owned color interpretation.
            #[inline]
            pub fn with_color(mut self, c: ColorSpace) -> Self {
                self.signal.color = Some(ColorCow::Owned(Arc::new(c)));
                self
            }
            /// Attach borrowed color interpretation without allocating.
            #[inline]
            pub fn with_color_ref(mut self, c: &'a ColorSpace) -> Self {
                self.signal.color = Some(ColorCow::Borrowed(c));
                self
            }
            /// Resolve range declaration.
            #[inline]
            pub fn effective_range(&self) -> Option<SignalRange> {
                self.range_override()
                    .or_else(|| self.color().and_then(ColorSpace::range))
            }
            /// Resolve primary alpha declaration.
            #[inline]
            pub fn effective_alpha(&self) -> Option<AlphaMode> {
                raw_alpha(
                    self.planes()
                        .iter()
                        .any(|p| p.layout().role() == PlaneRole::Alpha),
                    self.alpha_override(),
                    self.color(),
                )
            }
            /// Attach HDR metadata.
            #[inline]
            pub fn with_hdr(mut self, h: HdrMetadata) -> Self {
                self.metadata.hdr = HdrCow::from_owned(h);
                self
            }
            /// Borrow HDR metadata without allocating.
            #[inline]
            pub fn with_hdr_ref(mut self, h: &'a HdrMetadata) -> Self {
                self.metadata.hdr = HdrCow::from_borrowed(h);
                self
            }
            /// Original container color declarations.
            #[inline]
            pub fn origin(&self) -> Option<&'a ColorOrigin> {
                self.metadata.origin
            }
            /// Borrow original container declarations.
            #[inline]
            pub fn with_origin(mut self, o: &'a ColorOrigin) -> Self {
                self.metadata.origin = Some(o);
                self
            }
        }
    };
}
borrowed_planar_color!(Slice);
borrowed_planar_color!(SliceMut);
borrowed_planar_color!(Banded);
#[inline(never)]
fn raw_alpha(has: bool, over: Option<AlphaMode>, color: Option<&ColorSpace>) -> Option<AlphaMode> {
    if !has {
        return None;
    }
    let active = |a: &AlphaMode| {
        matches!(
            a,
            AlphaMode::Straight | AlphaMode::Premultiplied | AlphaMode::Opaque
        )
    };
    over.filter(active)
        .or_else(|| color.map(ColorSpace::alpha).filter(active))
}
macro_rules! owned_planar_metadata {
    ($b:ty) => {
        impl Raster<$b, Planar> {
            /// Attach HDR metadata.
            #[inline]
            pub fn with_hdr(mut self, h: HdrMetadata) -> Self {
                self.metadata.hdr = box_hdr(h);
                self
            }
            /// Original container declarations, with an empty absent declaration.
            #[inline]
            pub fn origin(&self) -> &ColorOrigin {
                origin_ref(&self.metadata.origin)
            }
            /// Attach original container declarations.
            #[inline]
            pub fn with_origin(mut self, o: ColorOrigin) -> Self {
                self.metadata.origin = box_origin(o);
                self
            }
        }
    };
}
owned_planar_metadata!(Owned);
owned_planar_metadata!(BandedOwned);

impl PlanarBuf {
    /// Primary planes are limited to CMYK plus alpha; auxiliaries are groups.
    pub const MAX_PLANES: usize = 5;
    /// Allocate primary component planes.
    pub fn new(w: u32, h: u32, formats: &[PlaneFormat]) -> Result<Self, At<BufferError>> {
        Self::new_aligned(w, h, formats, RowAlign::Tight)
    }
    /// Allocate primary component planes with explicit row alignment.
    pub fn new_aligned(
        w: u32,
        h: u32,
        formats: &[PlaneFormat],
        align: RowAlign,
    ) -> Result<Self, At<BufferError>> {
        raw_allocate_planar(w, h, formats, align)
    }
    /// Adopt validated primary-plane owners.
    pub fn from_planes(w: u32, h: u32, planes: Vec<PlaneBuf>) -> Result<Self, At<BufferError>> {
        validate_slice(w, h, (0, 0), &planes)?;
        Ok(Self {
            signal: PlanarData {
                width: w,
                height: h,
                planes,
                crop_origin: (0, 0),
                chroma_siting: ChromaSiting::Unknown,
                color: None,
                matrix_coefficients: None,
                range: None,
                alpha: None,
            },
            metadata: OwnedMetadata::default(),
            groups: NoGroups,
        })
    }
    /// Borrow all primary descriptors inline without allocations or atomic bumps.
    pub fn as_view(&self) -> PlanarView<'_> {
        raw_borrow_planar(self)
    }
    /// Fallible-compatible borrow (always allocation-free).
    pub fn try_as_view(&self) -> Result<PlanarView<'_>, At<BufferError>> {
        Ok(self.as_view())
    }
    /// Borrow a registered zero-copy crop.
    pub fn crop_view(&self, r: PixelRect) -> Result<PlanarView<'_>, At<BufferError>> {
        self.as_view().crop(r)
    }
    /// Borrow a registered full-width strip.
    pub fn sub_rows(&self, y: u32, h: u32) -> Result<PlanarView<'_>, At<BufferError>> {
        self.crop_view(PixelRect::new(0, y, self.width(), h))
    }
    /// Consume into primary plane owners.
    pub fn into_planes(self) -> Vec<PlaneBuf> {
        self.signal.planes
    }
    /// Look up a primary component owner.
    pub fn plane_by_role(&self, r: PlaneRole) -> Option<&PlaneBuf> {
        self.planes().iter().find(|p| p.layout().role() == r)
    }
    /// Borrow a primary component.
    pub fn plane_view_by_role(&self, r: PlaneRole) -> Option<PlaneView<'_>> {
        self.plane_by_role(r).map(|g| g.as_view())
    }
    /// Borrow one primary plane exclusively, invalidating claims.
    pub fn plane_view_mut(&mut self, i: usize) -> Option<PlaneViewMut<'_>> {
        self.metadata.claims = SampleClaims::NONE;
        self.signal.planes.get_mut(i).map(|p| p.as_view_mut())
    }
    /// Borrow one primary component exclusively.
    pub fn plane_view_mut_by_role(&mut self, r: PlaneRole) -> Option<PlaneViewMut<'_>> {
        let i = self.planes().iter().position(|p| p.layout().role() == r)?;
        self.plane_view_mut(i)
    }
    /// Fallibly clone all plane owners.
    pub fn try_clone(&self) -> Result<Self, At<BufferError>> {
        raw_clone_planar(self)
    }
    /// Fallibly borrow all planes exclusively, promoting immutable external storage.
    pub fn try_cow_view_mut(&mut self) -> Result<PlanarViewMut<'_>, At<BufferError>> {
        raw_borrow_planar_mut(self)
    }
    /// Borrow all planes exclusively.
    pub fn as_view_mut(&mut self) -> PlanarViewMut<'_> {
        self.try_cow_view_mut()
            .expect("planar copy-on-write failed")
    }
    /// Borrow an exclusive crop.
    pub fn crop_view_mut(&mut self, r: PixelRect) -> Result<PlanarViewMut<'_>, At<BufferError>> {
        crate::grid::raw_check_crop(self.size(), r)?;
        self.try_cow_view_mut()?.into_crop(r)
    }
}
#[inline(never)]
fn raw_allocate_planar(
    w: u32,
    h: u32,
    formats: &[PlaneFormat],
    align: RowAlign,
) -> Result<PlanarBuf, At<BufferError>> {
    if formats.is_empty() || formats.len() > 5 {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    if w == 0 || h == 0 {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    let mut roles = [PlaneRole::Y; 5];
    for (i, &f) in formats.iter().enumerate() {
        f.validate().map_err(|e| err_at(e.into()))?;
        roles[i] = f.role();
    }
    raw_validate_roles(&roles[..formats.len()])?;
    let mut planes = Vec::new();
    planes
        .try_reserve_exact(formats.len())
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    for &f in formats {
        f.validate().map_err(|e| err_at(e.into()))?;
        let (pw, ph) = f.plane_dimensions_for_frame(w, h);
        planes.push(Grid::<Owned, PlaneFormat>::new_aligned(pw, ph, f, align)?);
    }
    PlanarBuf::from_planes(w, h, planes)
}
#[inline(never)]
fn raw_clone_planar(p: &PlanarBuf) -> Result<PlanarBuf, At<BufferError>> {
    let mut planes = Vec::new();
    planes
        .try_reserve_exact(p.planes().len())
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    for g in p.planes() {
        planes.push(g.try_clone()?);
    }
    Ok(Raster {
        signal: PlanarData {
            width: p.width(),
            height: p.height(),
            planes,
            crop_origin: p.crop_origin(),
            chroma_siting: p.chroma_siting(),
            color: p.signal.color.clone(),
            matrix_coefficients: p.matrix_coefficients(),
            range: p.range_override(),
            alpha: p.alpha_override(),
        },
        metadata: p.metadata.clone(),
        groups: NoGroups,
    })
}
pub(crate) fn borrowed_metadata(m: &OwnedMetadata) -> BorrowedMetadata<'_> {
    BorrowedMetadata {
        claims: m.claims,
        hdr: m.hdr.as_deref().map_or(HdrCow::Empty, HdrCow::Borrowed),
        origin: m.origin.as_deref(),
        orientation: m.orientation,
    }
}
#[inline(never)]
fn raw_borrow_planar(p: &PlanarBuf) -> PlanarView<'_> {
    let planes = from_iter_inline(p.planes().iter().map(|g| g.as_view()), p.planes().len());
    Raster {
        signal: PlanarData {
            width: p.width(),
            height: p.height(),
            planes,
            crop_origin: p.crop_origin(),
            chroma_siting: p.chroma_siting(),
            color: p.color().map(ColorCow::Borrowed),
            matrix_coefficients: p.matrix_coefficients(),
            range: p.range_override(),
            alpha: p.alpha_override(),
        },
        metadata: borrowed_metadata(&p.metadata),
        groups: NoGroups,
    }
}
#[inline(never)]
fn raw_borrow_planar_mut(p: &mut PlanarBuf) -> Result<PlanarViewMut<'_>, At<BufferError>> {
    for g in &mut p.signal.planes {
        g.make_mut()?;
    }
    let n = p.signal.planes.len();
    let s = &mut p.signal;
    let planes = try_map_inline(s.planes.as_mut_slice(), |g: &mut PlaneBuf| {
        g.try_cow_view_mut()
    })?;
    p.metadata.claims = SampleClaims::NONE;
    let _ = n;
    Ok(Raster {
        signal: PlanarData {
            width: s.width,
            height: s.height,
            planes,
            crop_origin: s.crop_origin,
            chroma_siting: s.chroma_siting,
            color: s.color.as_deref().map(ColorCow::Borrowed),
            matrix_coefficients: s.matrix_coefficients,
            range: s.range,
            alpha: s.alpha,
        },
        metadata: borrowed_metadata(&p.metadata),
        groups: NoGroups,
    })
}

impl<'a> PlanarView<'a> {
    /// Validate primary component views at the frame origin.
    pub fn new(w: u32, h: u32, p: &[PlaneView<'a>]) -> Result<Self, At<BufferError>> {
        Self::new_with_crop_origin(w, h, (0, 0), ChromaSiting::Unknown, p)
    }
    /// Validate primary component views with absolute subsampling phase.
    pub fn new_with_crop_origin(
        w: u32,
        h: u32,
        o: (u32, u32),
        s: ChromaSiting,
        p: &[PlaneView<'a>],
    ) -> Result<Self, At<BufferError>> {
        validate_slice(w, h, o, p)?;
        Ok(Self {
            signal: PlanarData {
                width: w,
                height: h,
                planes: from_iter_inline(p.iter().copied(), p.len()),
                crop_origin: o,
                chroma_siting: s,
                color: None,
                matrix_coefficients: None,
                range: None,
                alpha: None,
            },
            metadata: BorrowedMetadata::default(),
            groups: NoGroups,
        })
    }
    /// Borrow a primary component retaining its backing lifetime.
    pub fn plane_by_role(&self, r: PlaneRole) -> Option<PlaneView<'a>> {
        self.planes()
            .iter()
            .copied()
            .find(|p| p.layout().role() == r)
    }
    /// Zero-allocation crop preserving parent-frame chroma phase.
    pub fn crop(&self, r: PixelRect) -> Result<Self, At<BufferError>> {
        raw_crop_planar(self, r)
    }
    /// Zero-allocation full-width strip.
    pub fn sub_rows(&self, y: u32, h: u32) -> Result<Self, At<BufferError>> {
        self.crop(PixelRect::new(0, y, self.width(), h))
    }
}
#[inline(never)]
fn raw_crop_planar<'a>(
    p: &PlanarView<'a>,
    r: PixelRect,
) -> Result<PlanarView<'a>, At<BufferError>> {
    let o = raw_new_origin(p.size(), p.crop_origin(), r)?;
    let planes = try_map_inline(p.planes(), |g: &PlaneView<'a>| {
        g.crop(raw_plane_crop(
            g.layout(),
            p.crop_origin(),
            o,
            r.width,
            r.height,
        )?)
    })?;
    Ok(Raster {
        signal: PlanarData {
            width: r.width,
            height: r.height,
            planes,
            crop_origin: o,
            chroma_siting: p.chroma_siting(),
            color: p.signal.color.clone(),
            matrix_coefficients: p.matrix_coefficients(),
            range: p.range_override(),
            alpha: p.alpha_override(),
        },
        metadata: p.metadata.clone(),
        groups: NoGroups,
    })
}

impl<'a> PlanarViewMut<'a> {
    /// Adopt disjoint primary component views, retaining inline descriptors.
    pub fn new(w: u32, h: u32, p: Vec<PlaneViewMut<'a>>) -> Result<Self, At<BufferError>> {
        Self::new_with_crop_origin(w, h, (0, 0), ChromaSiting::Unknown, p)
    }
    /// Adopt views with an explicit absolute origin.
    pub fn new_with_crop_origin(
        w: u32,
        h: u32,
        o: (u32, u32),
        s: ChromaSiting,
        p: Vec<PlaneViewMut<'a>>,
    ) -> Result<Self, At<BufferError>> {
        validate_slice(w, h, o, &p)?;
        let n = p.len();
        Ok(raw_mut_planar(
            w,
            h,
            o,
            s,
            from_iter_inline(p.into_iter(), n),
        ))
    }
    /// Adopt an inline array without allocating descriptor storage.
    #[inline]
    pub fn from_array<const N: usize>(
        w: u32,
        h: u32,
        p: [PlaneViewMut<'a>; N],
    ) -> Result<Self, At<BufferError>> {
        Self::from_array_with_crop_origin(w, h, (0, 0), ChromaSiting::Unknown, p)
    }
    /// Adopt an inline array with explicit subsampling phase.
    #[inline]
    pub fn from_array_with_crop_origin<const N: usize>(
        w: u32,
        h: u32,
        o: (u32, u32),
        s: ChromaSiting,
        p: [PlaneViewMut<'a>; N],
    ) -> Result<Self, At<BufferError>> {
        validate_slice(w, h, o, &p)?;
        Ok(raw_mut_planar(
            w,
            h,
            o,
            s,
            from_iter_inline(p.into_iter(), N),
        ))
    }
    /// Exclusive primary descriptors; sample evidence is invalidated.
    pub fn planes_mut(&mut self) -> &mut [PlaneViewMut<'a>] {
        self.metadata.claims = SampleClaims::NONE;
        self.signal.planes.as_mut_slice()
    }
    /// Exclusive primary descriptor by index.
    pub fn plane_mut(&mut self, i: usize) -> Option<&mut PlaneViewMut<'a>> {
        self.planes_mut().get_mut(i)
    }
    /// Primary component descriptor.
    pub fn plane_by_role(&self, r: PlaneRole) -> Option<&PlaneViewMut<'a>> {
        self.planes().iter().find(|p| p.layout().role() == r)
    }
    /// Exclusive primary component descriptor.
    pub fn plane_by_role_mut(&mut self, r: PlaneRole) -> Option<&mut PlaneViewMut<'a>> {
        self.planes_mut()
            .iter_mut()
            .find(|p| p.layout().role() == r)
    }
    /// Borrow all planes without allocating or bumping reference counts.
    pub fn as_view(&self) -> PlanarView<'_> {
        raw_mut_as_view(self)
    }
    /// Fallible-compatible immutable borrow.
    pub fn try_as_view(&self) -> Result<PlanarView<'_>, At<BufferError>> {
        Ok(self.as_view())
    }
    /// Downgrade all primary planes, retaining their backing lifetime.
    pub fn into_view(self) -> Result<PlanarView<'a>, At<BufferError>> {
        raw_mut_into_view(self)
    }
    /// Borrow an exclusive crop, preserving chroma phase.
    pub fn crop_mut(&mut self, r: PixelRect) -> Result<PlanarViewMut<'_>, At<BufferError>> {
        raw_mut_crop(self, r)
    }
    /// Consume into an exclusive crop retaining the backing lifetime.
    pub fn into_crop(self, r: PixelRect) -> Result<Self, At<BufferError>> {
        raw_mut_into_crop(self, r)
    }
    /// Borrow exclusive consecutive rows.
    pub fn sub_rows_mut(&mut self, y: u32, h: u32) -> Result<PlanarViewMut<'_>, At<BufferError>> {
        self.crop_mut(PixelRect::new(0, y, self.width(), h))
    }
    /// Consume into exclusive consecutive rows.
    pub fn into_sub_rows(self, y: u32, h: u32) -> Result<Self, At<BufferError>> {
        let w = self.width();
        self.into_crop(PixelRect::new(0, y, w, h))
    }
}
fn raw_mut_planar(
    w: u32,
    h: u32,
    o: (u32, u32),
    s: ChromaSiting,
    planes: InlinePlanes<PlaneViewMut<'_>>,
) -> PlanarViewMut<'_> {
    Raster {
        signal: PlanarData {
            width: w,
            height: h,
            planes,
            crop_origin: o,
            chroma_siting: s,
            color: None,
            matrix_coefficients: None,
            range: None,
            alpha: None,
        },
        metadata: BorrowedMetadata::default(),
        groups: NoGroups,
    }
}
#[inline(never)]
fn raw_mut_as_view<'p>(p: &'p PlanarViewMut<'_>) -> PlanarView<'p> {
    Raster {
        signal: PlanarData {
            width: p.width(),
            height: p.height(),
            planes: from_iter_inline(p.planes().iter().map(|g| g.as_view()), p.planes().len()),
            crop_origin: p.crop_origin(),
            chroma_siting: p.chroma_siting(),
            color: p.color().map(ColorCow::Borrowed),
            matrix_coefficients: p.matrix_coefficients(),
            range: p.range_override(),
            alpha: p.alpha_override(),
        },
        metadata: BorrowedMetadata {
            claims: p.metadata.claims,
            hdr: p.hdr_ref().map_or(HdrCow::Empty, HdrCow::Borrowed),
            origin: p.metadata.origin,
            orientation: p.orientation(),
        },
        groups: NoGroups,
    }
}
#[inline(never)]
fn raw_mut_into_view<'a>(p: PlanarViewMut<'a>) -> Result<PlanarView<'a>, At<BufferError>> {
    let n = p.planes().len();
    let s = p.signal;
    let planes = from_iter_inline(s.planes.into_iter().map(Grid::into_view), n);
    Ok(Raster {
        signal: PlanarData {
            width: s.width,
            height: s.height,
            planes,
            crop_origin: s.crop_origin,
            chroma_siting: s.chroma_siting,
            color: s.color,
            matrix_coefficients: s.matrix_coefficients,
            range: s.range,
            alpha: s.alpha,
        },
        metadata: p.metadata,
        groups: NoGroups,
    })
}
#[inline(never)]
fn raw_mut_crop<'p>(
    p: &'p mut PlanarViewMut<'_>,
    r: PixelRect,
) -> Result<PlanarViewMut<'p>, At<BufferError>> {
    let o = raw_new_origin(p.size(), p.crop_origin(), r)?;
    let s = &mut p.signal;
    let old = s.crop_origin;
    let planes = try_map_inline(s.planes.as_mut_slice(), |g: &mut PlaneViewMut<'_>| {
        g.crop_mut(raw_plane_crop(g.layout(), old, o, r.width, r.height)?)
    })?;
    p.metadata.claims = SampleClaims::NONE;
    Ok(Raster {
        signal: PlanarData {
            width: r.width,
            height: r.height,
            planes,
            crop_origin: o,
            chroma_siting: s.chroma_siting,
            color: s.color.as_ref().map(|c| ColorCow::Borrowed(c.as_color())),
            matrix_coefficients: s.matrix_coefficients,
            range: s.range,
            alpha: s.alpha,
        },
        metadata: BorrowedMetadata {
            claims: SampleClaims::NONE,
            hdr: p
                .metadata
                .hdr
                .as_ref()
                .map_or(HdrCow::Empty, HdrCow::Borrowed),
            origin: p.metadata.origin,
            orientation: p.metadata.orientation,
        },
        groups: NoGroups,
    })
}
#[inline(never)]
fn raw_mut_into_crop<'a>(
    p: PlanarViewMut<'a>,
    r: PixelRect,
) -> Result<PlanarViewMut<'a>, At<BufferError>> {
    let o = raw_new_origin(p.size(), p.crop_origin(), r)?;
    let s = p.signal;
    let old = s.crop_origin;
    let n = s.planes.as_slice().len();
    let mut it = s.planes.into_iter().map(|g| {
        let r = raw_plane_crop(g.layout(), old, o, r.width, r.height)?;
        g.into_crop(r)
    });
    macro_rules! next {
        () => {
            it.next().expect("validated plane count")?
        };
    }
    let planes = match n {
        1 => InlinePlanes::One([next!()]),
        2 => InlinePlanes::Two([next!(), next!()]),
        3 => InlinePlanes::Three([next!(), next!(), next!()]),
        4 => InlinePlanes::Four([next!(), next!(), next!(), next!()]),
        5 => InlinePlanes::Five([next!(), next!(), next!(), next!(), next!()]),
        _ => unreachable!(),
    };
    Ok(Raster {
        signal: PlanarData {
            width: r.width,
            height: r.height,
            planes,
            crop_origin: o,
            chroma_siting: s.chroma_siting,
            color: s.color,
            matrix_coefficients: s.matrix_coefficients,
            range: s.range,
            alpha: s.alpha,
        },
        metadata: p.metadata,
        groups: NoGroups,
    })
}
impl BandedPlanarBuf {
    /// Copy primary planes into co-bands aligned to every vertical subsampling divisor.
    #[inline]
    pub fn from_view(p: &PlanarView<'_>, s: BandSizing) -> Result<Self, At<BufferError>> {
        raw_banded_planar(p, s)
    }
    /// Allocate co-banded primary components.
    #[inline]
    pub fn new(w: u32, h: u32, f: &[PlaneFormat], s: BandSizing) -> Result<Self, At<BufferError>> {
        Self::from_view(&PlanarBuf::new(w, h, f)?.as_view(), s)
    }
    /// Luma rows per co-band.
    #[inline]
    pub fn rows_per_band(&self) -> u32 {
        self.planes()[0].rows_per_band()
            * u32::from(self.planes()[0].layout().subsampling_divisors().1)
    }
    /// Borrow inline plane descriptors without allocating or atomic bumps.
    #[inline]
    pub fn as_view(&self) -> BandedPlanarView<'_> {
        raw_borrow_banded_planar(self)
    }
    /// Borrow a crop, including odd origins, from resident parent co-bands.
    #[inline]
    pub fn crop(&self, r: PixelRect) -> Result<BandedPlanarView<'_>, At<BufferError>> {
        self.as_view().crop(r)
    }
    /// Borrow consecutive luma rows.
    #[inline]
    pub fn sub_rows(&self, y: u32, h: u32) -> Result<BandedPlanarView<'_>, At<BufferError>> {
        self.crop(PixelRect::new(0, y, self.width(), h))
    }
}
#[inline(never)]
fn raw_banded_planar(
    p: &PlanarView<'_>,
    s: BandSizing,
) -> Result<BandedPlanarBuf, At<BufferError>> {
    let mut multiple = 1u32;
    let mut max_stride = 0usize;
    for g in p.planes() {
        let sy = u32::from(g.layout().subsampling_divisors().1);
        multiple = raw_lcm(multiple, sy)?;
        max_stride = max_stride.max(g.row_bytes());
    }
    let rows = crate::grid::raw_resolve_rows(s, max_stride, p.height())?;
    let rows = rows
        .checked_add(multiple - 1)
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?
        / multiple
        * multiple;
    if p.height() > rows && p.crop_origin().1 % multiple != 0 {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    let mut planes = Vec::new();
    planes
        .try_reserve_exact(p.planes().len())
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    for g in p.planes() {
        let sy = u32::from(g.layout().subsampling_divisors().1);
        let plane_rows = if rows >= p.height() {
            g.height()
        } else {
            rows / sy
        };
        planes.push(Grid::<BandedOwned, PlaneFormat>::from_view(
            g,
            BandSizing::RowsPerBand(plane_rows),
        )?);
    }
    Ok(Raster {
        signal: PlanarData {
            width: p.width(),
            height: p.height(),
            planes,
            crop_origin: p.crop_origin(),
            chroma_siting: p.chroma_siting(),
            color: p.color().map(|c| Arc::new(c.clone())),
            matrix_coefficients: p.matrix_coefficients(),
            range: p.range_override(),
            alpha: p.alpha_override(),
        },
        metadata: OwnedMetadata {
            claims: p.attached_claims(),
            hdr: p.metadata.hdr.to_arc(),
            origin: p.origin().cloned().and_then(box_origin),
            orientation: p.orientation(),
        },
        groups: NoGroups,
    })
}
#[inline(never)]
fn raw_lcm(a: u32, b: u32) -> Result<u32, At<BufferError>> {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        let r = x % y;
        x = y;
        y = r;
    }
    a.checked_div(x)
        .and_then(|n| n.checked_mul(b))
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))
}
#[inline(never)]
fn raw_borrow_banded_planar(p: &BandedPlanarBuf) -> BandedPlanarView<'_> {
    Raster {
        signal: PlanarData {
            width: p.width(),
            height: p.height(),
            planes: from_iter_inline(p.planes().iter().map(|g| g.as_view()), p.planes().len()),
            crop_origin: p.crop_origin(),
            chroma_siting: p.chroma_siting(),
            color: p.color().map(ColorCow::Borrowed),
            matrix_coefficients: p.matrix_coefficients(),
            range: p.range_override(),
            alpha: p.alpha_override(),
        },
        metadata: borrowed_metadata(&p.metadata),
        groups: NoGroups,
    }
}
impl<'a> BandedPlanarView<'a> {
    /// Borrow a primary component retaining its backing lifetime.
    #[inline]
    pub fn plane_by_role(&self, r: PlaneRole) -> Option<BandedPlaneView<'a>> {
        self.planes()
            .iter()
            .copied()
            .find(|p| p.layout().role() == r)
    }
    /// Crop resident co-bands without copying pixels or allocating descriptors.
    #[inline]
    pub fn crop(&self, r: PixelRect) -> Result<Self, At<BufferError>> {
        raw_crop_banded_planar(self, r)
    }
    /// Borrow consecutive luma rows.
    #[inline]
    pub fn sub_rows(&self, y: u32, h: u32) -> Result<Self, At<BufferError>> {
        self.crop(PixelRect::new(0, y, self.width(), h))
    }
}
#[inline(never)]
fn raw_crop_banded_planar<'a>(
    p: &BandedPlanarView<'a>,
    r: PixelRect,
) -> Result<BandedPlanarView<'a>, At<BufferError>> {
    let o = raw_new_origin(p.size(), p.crop_origin(), r)?;
    let planes = try_map_inline(p.planes(), |g: &BandedPlaneView<'a>| {
        g.crop(raw_plane_crop(
            g.layout(),
            p.crop_origin(),
            o,
            r.width,
            r.height,
        )?)
    })?;
    Ok(Raster {
        signal: PlanarData {
            width: r.width,
            height: r.height,
            planes,
            crop_origin: o,
            chroma_siting: p.chroma_siting(),
            color: p.signal.color.clone(),
            matrix_coefficients: p.matrix_coefficients(),
            range: p.range_override(),
            alpha: p.alpha_override(),
        },
        metadata: p.metadata.clone(),
        groups: NoGroups,
    })
}
impl PlanarView<'_> {
    pub(crate) fn reborrow(&self) -> PlanarView<'_> {
        raw_reborrow_planar(self)
    }
}
#[inline(never)]
fn raw_reborrow_planar<'s>(p: &'s PlanarView<'_>) -> PlanarView<'s> {
    let planes = from_iter_inline(
        p.planes().iter().map(|g| {
            crate::PlaneView::new(
                g.data(),
                g.width(),
                g.height(),
                g.stride_bytes(),
                g.layout(),
            )
            .expect("validated plane")
        }),
        p.planes().len(),
    );
    Raster {
        signal: PlanarData {
            width: p.width(),
            height: p.height(),
            planes,
            crop_origin: p.crop_origin(),
            chroma_siting: p.chroma_siting(),
            color: p.color().map(ColorCow::Borrowed),
            matrix_coefficients: p.matrix_coefficients(),
            range: p.range_override(),
            alpha: p.alpha_override(),
        },
        metadata: BorrowedMetadata {
            claims: p.metadata.claims,
            hdr: p.hdr_ref().map_or(HdrCow::Empty, HdrCow::Borrowed),
            origin: p.origin(),
            orientation: p.orientation(),
        },
        groups: NoGroups,
    }
}

#[inline(never)]
fn raw_validate_plane_iter(
    w: u32,
    h: u32,
    origin: (u32, u32),
    count: usize,
    planes: &mut dyn Iterator<Item = RawPlaneInfo>,
) -> Result<(), At<BufferError>> {
    let mut info = [RawPlaneInfo {
        format: PlaneFormat::new(PlaneRole::Y, crate::SampleType::U8),
        width: 0,
        height: 0,
    }; 5];
    if count > 5 {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    for (i, p) in planes.enumerate() {
        info[i] = p;
    }
    raw_validate_planes(w, h, origin, &info[..count])
}

#[cfg(test)]
mod inline_builder_tests {
    use super::*;
    #[test]
    fn every_inline_length_preserves_order() {
        for n in 1..=5 {
            let planes = from_iter_inline(0..n, n);
            assert_eq!(planes.as_slice(), &(0..n).collect::<Vec<_>>());
            let mapped = try_map_inline(planes.as_slice(), |v| Ok(v + 10)).unwrap();
            assert_eq!(mapped.as_slice(), &(10..10 + n).collect::<Vec<_>>());
        }
    }
    #[test]
    fn fallible_mapping_drops_initialized_slots_once() {
        use core::cell::Cell;
        struct Witness<'a>(&'a Cell<usize>);
        impl Drop for Witness<'_> {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }
        let drops = Cell::new(0);
        let visits = Cell::new(0);
        let result = try_map_inline(&[0, 1, 2, 3, 4], |i| {
            visits.set(visits.get() + 1);
            if *i == 3 {
                Err(err_at(BufferError::OutOfBounds))
            } else {
                Ok(Witness(&drops))
            }
        });
        assert!(result.is_err());
        assert_eq!(visits.get(), 4);
        assert_eq!(drops.get(), 3);
    }
}
