//! Erased signal operations. Wrapper enums terminate here, above concrete byte kernels.
use crate::grid::*;
use crate::pixel_ops::err_at;
use crate::planar::{
    borrowed_metadata, from_iter_inline, raw_new_origin, raw_plane_crop, try_map_inline,
};
use crate::raster::*;
use crate::{
    At, BufferError, ColorOrigin, ColorSpace, FormatCow, HdrMetadata, Orientation, PixelFormat,
    PixelRect, PlaneFormat, SampleClaims, SampleLayout,
};
use alloc::{sync::Arc, vec::Vec};
/// Concrete borrowed signal used by crop, stitch and validation engines.
pub(crate) type RawSignalRef<'a> = AnySignalData<AnyRef<'a>, AnyColor<'a>, Option<ColorCow<'a>>>;
impl<B: RasterBacking, C: core::fmt::Debug, PC: core::fmt::Debug> core::fmt::Debug
    for AnySignalData<B, C, PC>
where
    B::Planes: core::fmt::Debug,
    B: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Interleaved(s) => s.fmt(f),
            Self::Planar(s) => s.fmt(f),
        }
    }
}
impl<B: RasterBacking + Clone, C: Clone, PC: Clone> Clone for AnySignalData<B, C, PC>
where
    B::Planes: Clone,
{
    #[inline(never)]
    fn clone(&self) -> Self {
        match self {
            Self::Interleaved(s) => Self::Interleaved(s.clone()),
            Self::Planar(s) => Self::Planar(s.clone()),
        }
    }
}
macro_rules! dynamic_meta {
    ($b:ty,$s:ty) => {
        impl Raster<$b, $s> {
            /// Stored width.
            #[inline]
            pub fn width(&self) -> u32 {
                match &self.signal {
                    AnySignalData::Interleaved(s) => s.grid.width(),
                    AnySignalData::Planar(s) => s.width,
                }
            }
            /// Stored height.
            #[inline]
            pub fn height(&self) -> u32 {
                match &self.signal {
                    AnySignalData::Interleaved(s) => s.grid.height(),
                    AnySignalData::Planar(s) => s.height,
                }
            }
            /// Stored dimensions.
            #[inline]
            pub fn size(&self) -> (u32, u32) {
                (self.width(), self.height())
            }
            /// Pending display orientation.
            #[inline]
            pub fn orientation(&self) -> Orientation {
                self.metadata.orientation()
            }
            /// Attach pending display orientation.
            #[inline]
            pub fn with_orientation(mut self, o: Orientation) -> Self {
                self.metadata.set_orientation(o);
                self
            }
            /// Compose pending display orientation.
            #[inline]
            pub fn compose_orientation(self, o: Orientation) -> Self {
                let next = self.orientation().then(o);
                self.with_orientation(next)
            }
            /// Display dimensions.
            #[inline]
            pub fn display_dimensions(&self) -> (u32, u32) {
                self.orientation()
                    .output_dimensions(self.width(), self.height())
            }
            /// Sample evidence for the complete raster.
            #[inline]
            pub fn attached_claims(&self) -> SampleClaims {
                self.metadata.claims()
            }
            /// Borrow HDR metadata.
            #[inline]
            pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
                self.metadata.hdr_ref()
            }
            /// HDR metadata by value.
            #[inline]
            pub fn hdr(&self) -> HdrMetadata {
                self.hdr_ref().copied().unwrap_or_default()
            }
            /// Original container declarations.
            #[inline]
            pub fn origin(&self) -> Option<&ColorOrigin> {
                self.metadata.origin()
            }
        }
    };
}
dynamic_meta!(AnyOwned, AnySignalOwned);
impl<'a> RasterView<'a> {
    /// Stored width.
    #[inline]
    pub fn width(&self) -> u32 {
        raw_size(&self.signal).0
    }
    /// Stored height.
    #[inline]
    pub fn height(&self) -> u32 {
        raw_size(&self.signal).1
    }
    /// Stored dimensions.
    #[inline]
    pub fn size(&self) -> (u32, u32) {
        raw_size(&self.signal)
    }
    /// Pending display orientation.
    #[inline]
    pub fn orientation(&self) -> Orientation {
        self.metadata.orientation
    }
    /// Attach pending orientation.
    #[inline]
    pub fn with_orientation(mut self, o: Orientation) -> Self {
        self.metadata.orientation = o;
        self
    }
    /// Sample evidence.
    #[inline]
    pub fn attached_claims(&self) -> SampleClaims {
        self.metadata.claims
    }
    /// HDR metadata.
    #[inline]
    pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
        self.metadata.hdr.as_ref()
    }
    /// Original color declarations.
    #[inline]
    pub fn origin(&self) -> Option<&ColorOrigin> {
        self.metadata.origin
    }
    /// Reborrow without allocating descriptors or bumping reference counts.
    #[inline]
    pub fn as_view(&self) -> RasterView<'_> {
        raw_reborrow(self)
    }
    /// Crop the physical signal, retaining parent-frame planar phase.
    #[inline]
    pub fn crop(&self, r: PixelRect) -> Result<Self, At<BufferError>> {
        Ok(Self {
            signal: raw_crop_signal(&self.signal, r)?,
            metadata: self.metadata.clone(),
            groups: NoGroups,
        })
    }
    /// Borrow consecutive rows.
    #[inline]
    pub fn sub_rows(&self, y: u32, h: u32) -> Result<Self, At<BufferError>> {
        self.crop(PixelRect::new(0, y, self.width(), h))
    }
    /// Interleaved physical grid when present.
    #[inline]
    pub fn interleaved(&self) -> Option<&Grid<AnyRef<'a>, SampleLayout>> {
        match &self.signal {
            AnySignalData::Interleaved(s) => Some(&s.grid),
            _ => None,
        }
    }
    /// Primary planes when present.
    #[inline]
    pub fn planes(&self) -> Option<&[Grid<AnyRef<'a>, PlaneFormat>]> {
        match &self.signal {
            AnySignalData::Planar(s) => Some(s.planes.as_slice()),
            _ => None,
        }
    }
    /// Current optional color interpretation.
    #[inline]
    pub fn color(&self) -> Option<&ColorSpace> {
        raw_color(&self.signal)
    }
    /// Current packed pixel format when available.
    #[inline]
    pub fn format(&self) -> Option<&PixelFormat> {
        match &self.signal {
            AnySignalData::Interleaved(InterleavedData {
                color: AnyColor::Format(f),
                ..
            }) => Some(f.as_format()),
            _ => None,
        }
    }
    /// Absolute planar origin (zero for interleaved signals).
    #[inline]
    pub fn crop_origin(&self) -> (u32, u32) {
        match &self.signal {
            AnySignalData::Planar(s) => s.crop_origin,
            _ => (0, 0),
        }
    }
    /// Fallibly gather active pixels into owned contiguous planes.
    #[inline]
    pub fn to_owned(&self) -> Result<RasterBuf, At<BufferError>> {
        raw_materialize(self)
    }
}
impl RasterBuf {
    /// Borrow erased topology and signal without allocating or atomic bumps.
    #[inline]
    pub fn as_view(&self) -> RasterView<'_> {
        raw_borrow_owned_signal(self)
    }
    /// Borrow a registered crop.
    #[inline]
    pub fn crop(&self, r: PixelRect) -> Result<RasterView<'_>, At<BufferError>> {
        self.as_view().crop(r)
    }
    /// Borrow consecutive rows.
    #[inline]
    pub fn sub_rows(&self, y: u32, h: u32) -> Result<RasterView<'_>, At<BufferError>> {
        self.crop(PixelRect::new(0, y, self.width(), h))
    }
    /// Current color interpretation.
    #[inline]
    pub fn color(&self) -> Option<&ColorSpace> {
        match &self.signal {
            AnySignalData::Interleaved(s) => match &s.color {
                AnyColorOwned::Format(f) => Some(f.color()),
                AnyColorOwned::Color(c) => Some(c),
                AnyColorOwned::Raw => None,
            },
            AnySignalData::Planar(s) => s.color.as_deref(),
        }
    }
    /// Interleaved pixel format when available.
    #[inline]
    pub fn format(&self) -> Option<&PixelFormat> {
        match &self.signal {
            AnySignalData::Interleaved(InterleavedData {
                color: AnyColorOwned::Format(f),
                ..
            }) => Some(f),
            _ => None,
        }
    }
    /// Mutate one interleaved row without replacing layout or dimensions.
    /// Returns None for planar signals. Clears sample claims and promotes CoW fallibly.
    /// Grid descriptors cannot be replaced through mutable RasterBuf access:
    /// ```compile_fail
    /// use zenpixels::{GridBuf, PixelBuf, PixelFormat, RasterBuf, SampleLayout};
    /// let mut raster: RasterBuf = PixelBuf::new(3, 1, PixelFormat::RGB8_SRGB).unwrap().into();
    /// *raster.interleaved_mut().unwrap() = GridBuf::new_zeroed(3, 1, SampleLayout::GRAY8).unwrap().into();
    /// ```
    #[inline]
    pub fn interleaved_row_bytes_mut(
        &mut self,
        y: u32,
    ) -> Result<Option<&mut [u8]>, At<BufferError>> {
        match &mut self.signal {
            AnySignalData::Interleaved(s) => {
                self.metadata.claims = SampleClaims::NONE;
                s.grid.try_row_mut(y).map(Some)
            }
            _ => Ok(None),
        }
    }
    /// Fallibly clone physical data.
    #[inline]
    pub fn try_clone(&self) -> Result<Self, At<BufferError>> {
        raw_clone_dynamic(self)
    }
}
#[inline(never)]
pub(crate) fn raw_size(s: &RawSignalRef<'_>) -> (u32, u32) {
    match s {
        AnySignalData::Interleaved(s) => s.grid.size(),
        AnySignalData::Planar(s) => (s.width, s.height),
    }
}
#[inline(never)]
fn raw_color<'s>(s: &'s RawSignalRef<'_>) -> Option<&'s ColorSpace> {
    match s {
        AnySignalData::Interleaved(s) => match &s.color {
            AnyColor::Format(f) => Some(f.as_format().color()),
            AnyColor::Color(c) => Some(c.as_color()),
            AnyColor::Raw => None,
        },
        AnySignalData::Planar(s) => s.color.as_ref().map(ColorCow::as_color),
    }
}
#[inline(never)]
pub(crate) fn raw_crop_signal<'a>(
    s: &RawSignalRef<'a>,
    r: PixelRect,
) -> Result<RawSignalRef<'a>, At<BufferError>> {
    crate::grid::raw_check_crop(raw_size(s), r)?;
    Ok(match s {
        AnySignalData::Interleaved(s) => AnySignalData::Interleaved(InterleavedData {
            grid: s.grid.crop(r)?,
            color: s.color.clone(),
        }),
        AnySignalData::Planar(s) => {
            let o = raw_new_origin((s.width, s.height), s.crop_origin, r)?;
            let planes =
                try_map_inline(s.planes.as_slice(), |p: &Grid<AnyRef<'a>, PlaneFormat>| {
                    p.crop(raw_plane_crop(
                        p.layout(),
                        s.crop_origin,
                        o,
                        r.width,
                        r.height,
                    )?)
                })?;
            AnySignalData::Planar(PlanarData {
                width: r.width,
                height: r.height,
                planes,
                crop_origin: o,
                chroma_siting: s.chroma_siting,
                color: s.color.clone(),
                matrix_coefficients: s.matrix_coefficients,
                range: s.range,
                alpha: s.alpha,
            })
        }
    })
}
#[inline(never)]
fn raw_reborrow<'s>(r: &'s RasterView<'_>) -> RasterView<'s> {
    let signal = match &r.signal {
        AnySignalData::Interleaved(s) => AnySignalData::Interleaved(InterleavedData {
            grid: s.grid.as_any_view(),
            color: match &s.color {
                AnyColor::Format(f) => AnyColor::Format(FormatCow::Borrowed(f.as_format())),
                AnyColor::Color(c) => AnyColor::Color(ColorCow::Borrowed(c.as_color())),
                AnyColor::Raw => AnyColor::Raw,
            },
        }),
        AnySignalData::Planar(s) => AnySignalData::Planar(PlanarData {
            width: s.width,
            height: s.height,
            planes: from_iter_inline(
                s.planes.as_slice().iter().map(|p| p.as_any_view()),
                s.planes.as_slice().len(),
            ),
            crop_origin: s.crop_origin,
            chroma_siting: s.chroma_siting,
            color: s.color.as_ref().map(|c| ColorCow::Borrowed(c.as_color())),
            matrix_coefficients: s.matrix_coefficients,
            range: s.range,
            alpha: s.alpha,
        }),
    };
    Raster {
        signal,
        metadata: BorrowedMetadata {
            claims: r.metadata.claims,
            hdr: r.hdr_ref().map_or(HdrCow::Empty, HdrCow::Borrowed),
            origin: r.metadata.origin,
            orientation: r.metadata.orientation,
        },
        groups: NoGroups,
    }
}
#[inline(never)]
fn raw_borrow_owned_signal(r: &RasterBuf) -> RasterView<'_> {
    Raster {
        signal: raw_borrow_owned_data(&r.signal),
        metadata: borrowed_metadata(&r.metadata),
        groups: NoGroups,
    }
}
#[inline(never)]
pub(crate) fn raw_borrow_owned_data(
    s: &AnySignalData<AnyOwned, AnyColorOwned, Option<Arc<ColorSpace>>>,
) -> RawSignalRef<'_> {
    match s {
        AnySignalData::Interleaved(s) => AnySignalData::Interleaved(InterleavedData {
            grid: s.grid.as_view(),
            color: match &s.color {
                AnyColorOwned::Format(f) => AnyColor::Format(FormatCow::Borrowed(f)),
                AnyColorOwned::Color(c) => AnyColor::Color(ColorCow::Borrowed(c)),
                AnyColorOwned::Raw => AnyColor::Raw,
            },
        }),
        AnySignalData::Planar(s) => AnySignalData::Planar(PlanarData {
            width: s.width,
            height: s.height,
            planes: from_iter_inline(s.planes.iter().map(|p| p.as_view()), s.planes.len()),
            crop_origin: s.crop_origin,
            chroma_siting: s.chroma_siting,
            color: s.color.as_deref().map(ColorCow::Borrowed),
            matrix_coefficients: s.matrix_coefficients,
            range: s.range,
            alpha: s.alpha,
        }),
    }
}
#[inline(never)]
fn raw_copy_grid(
    g: &Grid<AnyRef<'_>, SampleLayout>,
) -> Result<Grid<AnyOwned, SampleLayout>, At<BufferError>> {
    let mut out = Grid::<Owned>::new_zeroed(g.width(), g.height(), g.layout())?;
    for y in 0..g.height() {
        out.try_row_mut(y)?.copy_from_slice(g.row(y));
    }
    Ok(out.into())
}
#[inline(never)]
fn raw_copy_plane(
    g: &Grid<AnyRef<'_>, PlaneFormat>,
) -> Result<Grid<AnyOwned, PlaneFormat>, At<BufferError>> {
    let mut out = Grid::<Owned, PlaneFormat>::new_zeroed(g.width(), g.height(), g.layout())?;
    for y in 0..g.height() {
        out.try_row_mut(y)?.copy_from_slice(g.row(y));
    }
    Ok(out.into())
}
#[inline(never)]
pub(crate) fn raw_materialize(r: &RasterView<'_>) -> Result<RasterBuf, At<BufferError>> {
    let signal = match &r.signal {
        AnySignalData::Interleaved(s) => AnySignalData::Interleaved(InterleavedData {
            grid: raw_copy_grid(&s.grid)?,
            color: match &s.color {
                AnyColor::Format(f) => AnyColorOwned::Format(f.as_format().clone()),
                AnyColor::Color(c) => AnyColorOwned::Color(c.as_color().clone()),
                AnyColor::Raw => AnyColorOwned::Raw,
            },
        }),
        AnySignalData::Planar(s) => {
            let mut planes = Vec::new();
            planes
                .try_reserve_exact(s.planes.as_slice().len())
                .map_err(|_| err_at(BufferError::AllocationFailed))?;
            for p in s.planes.as_slice() {
                planes.push(raw_copy_plane(p)?);
            }
            AnySignalData::Planar(PlanarData {
                width: s.width,
                height: s.height,
                planes,
                crop_origin: s.crop_origin,
                chroma_siting: s.chroma_siting,
                color: s.color.as_ref().map(|c| Arc::new(c.as_color().clone())),
                matrix_coefficients: s.matrix_coefficients,
                range: s.range,
                alpha: s.alpha,
            })
        }
    };
    Ok(Raster {
        signal,
        metadata: OwnedMetadata {
            claims: r.metadata.claims,
            hdr: r.metadata.hdr.to_arc(),
            origin: r.origin().cloned().and_then(crate::pixel_ops::box_origin),
            orientation: r.orientation(),
        },
        groups: NoGroups,
    })
}
impl<'a> From<PixelView<'a>> for RasterView<'a> {
    #[inline]
    fn from(p: PixelView<'a>) -> Self {
        Raster {
            signal: AnySignalData::Interleaved(InterleavedData {
                grid: p.signal.grid.into(),
                color: AnyColor::Format(p.signal.color),
            }),
            metadata: p.metadata,
            groups: NoGroups,
        }
    }
}
impl<'a> From<BandedView<'a>> for RasterView<'a> {
    #[inline]
    fn from(p: BandedView<'a>) -> Self {
        Raster {
            signal: AnySignalData::Interleaved(InterleavedData {
                grid: p.signal.grid.into(),
                color: AnyColor::Format(FormatCow::Borrowed(p.signal.color)),
            }),
            metadata: p.metadata,
            groups: NoGroups,
        }
    }
}
impl<'a> From<PlanarView<'a>> for RasterView<'a> {
    #[inline]
    fn from(p: PlanarView<'a>) -> Self {
        raw_erase_planar(p)
    }
}
#[inline(never)]
fn raw_erase_planar(p: PlanarView<'_>) -> RasterView<'_> {
    let s = p.signal;
    let n = s.planes.as_slice().len();
    Raster {
        signal: AnySignalData::Planar(PlanarData {
            width: s.width,
            height: s.height,
            planes: from_iter_inline(s.planes.into_iter().map(Into::into), n),
            crop_origin: s.crop_origin,
            chroma_siting: s.chroma_siting,
            color: s.color,
            matrix_coefficients: s.matrix_coefficients,
            range: s.range,
            alpha: s.alpha,
        }),
        metadata: p.metadata,
        groups: NoGroups,
    }
}
impl From<PixelBuf> for RasterBuf {
    #[inline]
    fn from(p: PixelBuf) -> Self {
        Raster {
            signal: AnySignalData::Interleaved(InterleavedData {
                grid: p.signal.grid.into(),
                color: AnyColorOwned::Format(p.signal.color),
            }),
            metadata: p.metadata,
            groups: NoGroups,
        }
    }
}
impl From<BandedBuf> for RasterBuf {
    #[inline]
    fn from(p: BandedBuf) -> Self {
        Raster {
            signal: AnySignalData::Interleaved(InterleavedData {
                grid: p.signal.grid.into(),
                color: AnyColorOwned::Format(p.signal.color),
            }),
            metadata: p.metadata,
            groups: NoGroups,
        }
    }
}
impl From<PlanarBuf> for RasterBuf {
    #[inline]
    fn from(p: PlanarBuf) -> Self {
        raw_own_erase_planar(p)
    }
}
#[inline(never)]
fn raw_own_erase_planar(p: PlanarBuf) -> RasterBuf {
    let s = p.signal;
    Raster {
        signal: AnySignalData::Planar(PlanarData {
            width: s.width,
            height: s.height,
            planes: s.planes.into_iter().map(Into::into).collect(),
            crop_origin: s.crop_origin,
            chroma_siting: s.chroma_siting,
            color: s.color,
            matrix_coefficients: s.matrix_coefficients,
            range: s.range,
            alpha: s.alpha,
        }),
        metadata: p.metadata,
        groups: NoGroups,
    }
}
impl<'a> PixelCow<'a> {
    /// Borrow the current pixels.
    #[inline]
    pub fn as_view(&self) -> PixelView<'_> {
        match self {
            Self::Borrowed(p) => p.as_view(),
            Self::Owned(p) => p.as_view(),
        }
    }
    /// Materialize borrowed active rows, or retain an existing owner.
    #[inline]
    pub fn into_owned(self) -> Result<PixelBuf, At<BufferError>> {
        match self {
            Self::Borrowed(p) => p.to_tight_buf(),
            Self::Owned(p) => Ok(p),
        }
    }
}
impl<'a> From<BandedPlanarView<'a>> for RasterView<'a> {
    #[inline]
    fn from(p: BandedPlanarView<'a>) -> Self {
        raw_erase_banded_planar(p)
    }
}
#[inline(never)]
fn raw_erase_banded_planar(p: BandedPlanarView<'_>) -> RasterView<'_> {
    let s = p.signal;
    let n = s.planes.as_slice().len();
    Raster {
        signal: AnySignalData::Planar(PlanarData {
            width: s.width,
            height: s.height,
            planes: from_iter_inline(s.planes.into_iter().map(Into::into), n),
            crop_origin: s.crop_origin,
            chroma_siting: s.chroma_siting,
            color: s.color,
            matrix_coefficients: s.matrix_coefficients,
            range: s.range,
            alpha: s.alpha,
        }),
        metadata: p.metadata,
        groups: NoGroups,
    }
}
impl From<BandedPlanarBuf> for RasterBuf {
    #[inline]
    fn from(p: BandedPlanarBuf) -> Self {
        raw_own_erase_banded_planar(p)
    }
}
#[inline(never)]
fn raw_own_erase_banded_planar(p: BandedPlanarBuf) -> RasterBuf {
    let s = p.signal;
    Raster {
        signal: AnySignalData::Planar(PlanarData {
            width: s.width,
            height: s.height,
            planes: s.planes.into_iter().map(Into::into).collect(),
            crop_origin: s.crop_origin,
            chroma_siting: s.chroma_siting,
            color: s.color,
            matrix_coefficients: s.matrix_coefficients,
            range: s.range,
            alpha: s.alpha,
        }),
        metadata: p.metadata,
        groups: NoGroups,
    }
}
impl RasterBuf {
    /// Primary plane owners, when this is a planar signal.
    #[inline]
    pub fn planes(&self) -> Option<&[Grid<AnyOwned, PlaneFormat>]> {
        match &self.signal {
            AnySignalData::Planar(s) => Some(&s.planes),
            _ => None,
        }
    }
    /// Mutate a primary plane row without replacing geometry, role or subsampling.
    /// Returns None for interleaved signals; invalid plane/row indices return OutOfBounds.
    /// Clears sample claims and promotes immutable external storage fallibly.
    /// Primary plane descriptors likewise cannot be replaced:
    /// ```compile_fail
    /// use zenpixels::{PlaneBuf, PlaneFormat, PlaneRole, PlanarBuf, RasterBuf, SampleType};
    /// let format = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
    /// let mut raster: RasterBuf = PlanarBuf::new(3, 2, &[format]).unwrap().into();
    /// raster.planes_mut().unwrap()[0] = PlaneBuf::new(1, 1, format).unwrap().into();
    /// ```
    #[inline]
    pub fn plane_row_bytes_mut(
        &mut self,
        plane: usize,
        y: u32,
    ) -> Result<Option<&mut [u8]>, At<BufferError>> {
        match &mut self.signal {
            AnySignalData::Planar(s) => {
                let grid = s
                    .planes
                    .get_mut(plane)
                    .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
                self.metadata.claims = SampleClaims::NONE;
                grid.try_row_mut(y).map(Some)
            }
            _ => Ok(None),
        }
    }
}
impl<L: LayoutSpec> From<Raster<Owned, Interleaved<L, RawSignal>>> for RasterBuf {
    #[inline]
    fn from(p: Raster<Owned, Interleaved<L, RawSignal>>) -> Self {
        Raster {
            signal: AnySignalData::Interleaved(InterleavedData {
                grid: p.signal.grid.into_dyn_layout().into(),
                color: AnyColorOwned::Raw,
            }),
            metadata: p.metadata,
            groups: NoGroups,
        }
    }
}
impl<'a, L: LayoutSpec> From<Raster<Slice<'a>, Interleaved<L, RawSignal>>> for RasterView<'a> {
    #[inline]
    fn from(p: Raster<Slice<'a>, Interleaved<L, RawSignal>>) -> Self {
        Raster {
            signal: AnySignalData::Interleaved(InterleavedData {
                grid: p.signal.grid.into_dyn_layout().into(),
                color: AnyColor::Raw,
            }),
            metadata: p.metadata,
            groups: NoGroups,
        }
    }
}

#[inline(never)]
fn raw_clone_dynamic(p: &RasterBuf) -> Result<RasterBuf, At<BufferError>> {
    let signal = match &p.signal {
        AnySignalData::Interleaved(s) => AnySignalData::Interleaved(InterleavedData {
            grid: s.grid.try_clone()?,
            color: s.color.clone(),
        }),
        AnySignalData::Planar(s) => {
            let mut planes = Vec::new();
            planes
                .try_reserve_exact(s.planes.len())
                .map_err(|_| err_at(BufferError::AllocationFailed))?;
            for g in &s.planes {
                planes.push(g.try_clone()?);
            }
            AnySignalData::Planar(PlanarData {
                width: s.width,
                height: s.height,
                planes,
                crop_origin: s.crop_origin,
                chroma_siting: s.chroma_siting,
                color: s.color.clone(),
                matrix_coefficients: s.matrix_coefficients,
                range: s.range,
                alpha: s.alpha,
            })
        }
    };
    Ok(Raster {
        signal,
        metadata: p.metadata.clone(),
        groups: NoGroups,
    })
}

impl<'a> RasterView<'a> {
    /// Borrow a contiguous interleaved typed grid without changing interpretation.
    /// This also reads raw Depth/Data groups; planar or cross-band input refuses.
    #[inline]
    pub fn try_typed_grid<P: PixelElement>(&self) -> Result<TypedGridView<'a, P>, At<BufferError>> {
        self.interleaved()
            .ok_or_else(|| err_at(BufferError::IncompatibleLayout))?
            .try_typed_grid()
    }
}

#[cfg(test)]
mod audit_tests {
    use super::*;
    use crate::{BandSizing, BandedPlanarBuf, PlanarBuf, PlaneRole, SampleType};

    #[test]
    fn planar_row_mutation_clears_existing_claims_for_both_owners() {
        let planar =
            PlanarBuf::new(3, 2, &[PlaneFormat::new(PlaneRole::Y, SampleType::U8)]).unwrap();
        for mut raster in [
            RasterBuf::from(planar.clone()),
            RasterBuf::from(
                BandedPlanarBuf::from_view(&planar.as_view(), BandSizing::RowsPerBand(1)).unwrap(),
            ),
        ] {
            // Planar owners have no public claim setter; seed existing evidence internally.
            raster.metadata.claims = SampleClaims::NONE.with_all_grayscale(true);
            assert_ne!(raster.attached_claims(), SampleClaims::NONE);
            raster.plane_row_bytes_mut(0, 1).unwrap().unwrap()[2] = 23;
            assert_eq!(raster.attached_claims(), SampleClaims::NONE);
            assert_eq!(raster.planes().unwrap()[0].row(1), &[0, 0, 23]);
        }
    }
}
