//! Orthogonal semantic rasters over physical grids, with optional registered groups.
use crate::grid::{
    AnyOwned, AnyRef, Backing, Banded, BandedOwned, Grid, LayoutSpec, Owned, Slice, SliceMut,
};
use crate::{
    AlphaMode, ChromaSiting, ColorOrigin, ColorSpace, FormatCow, HdrMetadata, MatrixCoefficients,
    Orientation, PixelFormat, PlaneFormat, SampleClaims, SampleLayout, SignalRange,
};
use alloc::{sync::Arc, vec::Vec};
use core::marker::PhantomData;

/// A non-color numerical signal: codes, depth, normals or other raw data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RawSignal;
/// Compile-time color interpretation without runtime storage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StaticColor<Tag>(PhantomData<fn() -> Tag>);
/// Borrowed or shared color interpretation.
#[derive(Clone, Debug)]
pub enum ColorCow<'a> {
    /// Borrowed with no atomic reference-count operation.
    Borrowed(&'a ColorSpace),
    /// Shared owned color interpretation.
    Owned(Arc<ColorSpace>),
}
impl ColorCow<'_> {
    /// Current color interpretation.
    #[inline]
    pub fn as_color(&self) -> &ColorSpace {
        match self {
            Self::Borrowed(c) => c,
            Self::Owned(c) => c,
        }
    }
}
/// Explicit color versus raw-data domain.
#[derive(Clone, Debug)]
pub enum SignalDomain<'a> {
    /// Color-interpreted samples.
    Color(ColorCow<'a>),
    /// Numerical samples with no implied grayscale meaning.
    RawData,
}
/// Owned explicit color versus raw-data domain.
#[derive(Clone, Debug)]
pub enum SignalDomainOwned {
    /// Owned current color.
    Color(ColorSpace),
    /// Non-color numerical samples.
    RawData,
}
/// No unrendered gain-map or sidecar groups, proven by the type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct NoGroups;

/// Internal compact metadata representation shared by borrowed raster signals.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub enum HdrCow<'a> {
    #[default]
    Empty,
    Borrowed(&'a HdrMetadata),
    Owned(Arc<HdrMetadata>),
}
impl HdrCow<'_> {
    /// Borrow the optional HDR declaration.
    pub fn as_ref(&self) -> Option<&HdrMetadata> {
        match self {
            Self::Empty => None,
            Self::Borrowed(h) => Some(h),
            Self::Owned(h) => Some(h),
        }
    }
}
/// Metadata carried once by an owned raster.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct OwnedMetadata {
    pub(crate) claims: SampleClaims,
    pub(crate) hdr: Option<Arc<HdrMetadata>>,
    pub(crate) origin: Option<Arc<ColorOrigin>>,
    pub(crate) orientation: Orientation,
}
/// Metadata borrows parent storage without bumping its reference counts.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct BorrowedMetadata<'a> {
    pub(crate) claims: SampleClaims,
    pub(crate) hdr: HdrCow<'a>,
    pub(crate) origin: Option<&'a ColorOrigin>,
    pub(crate) orientation: Orientation,
}
/// Concrete metadata access used at the generic-to-raw boundary.
#[doc(hidden)]
pub trait MetadataAccess {
    fn claims(&self) -> SampleClaims;
    fn set_claims(&mut self, c: SampleClaims);
    fn orientation(&self) -> Orientation;
    fn set_orientation(&mut self, o: Orientation);
    fn hdr_ref(&self) -> Option<&HdrMetadata>;
    fn origin(&self) -> Option<&ColorOrigin>;
}
impl MetadataAccess for OwnedMetadata {
    #[inline]
    fn claims(&self) -> SampleClaims {
        self.claims
    }
    #[inline]
    fn set_claims(&mut self, c: SampleClaims) {
        self.claims = c;
    }
    #[inline]
    fn orientation(&self) -> Orientation {
        self.orientation
    }
    #[inline]
    fn set_orientation(&mut self, o: Orientation) {
        self.orientation = o;
    }
    #[inline]
    fn hdr_ref(&self) -> Option<&HdrMetadata> {
        self.hdr.as_deref()
    }
    #[inline]
    fn origin(&self) -> Option<&ColorOrigin> {
        self.origin.as_deref()
    }
}
impl MetadataAccess for BorrowedMetadata<'_> {
    #[inline]
    fn claims(&self) -> SampleClaims {
        self.claims
    }
    #[inline]
    fn set_claims(&mut self, c: SampleClaims) {
        self.claims = c;
    }
    #[inline]
    fn orientation(&self) -> Orientation {
        self.orientation
    }
    #[inline]
    fn set_orientation(&mut self, o: Orientation) {
        self.orientation = o;
    }
    #[inline]
    fn hdr_ref(&self) -> Option<&HdrMetadata> {
        self.hdr.as_ref()
    }
    #[inline]
    fn origin(&self) -> Option<&ColorOrigin> {
        self.origin
    }
}

/// Inline borrowed primary planes; no descriptor allocation even for CMYK+A.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub enum InlinePlanes<T> {
    One([T; 1]),
    Two([T; 2]),
    Three([T; 3]),
    Four([T; 4]),
    Five([T; 5]),
}
impl<T> InlinePlanes<T> {
    #[inline]
    /// Borrow the inline descriptors.
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::One(p) => p,
            Self::Two(p) => p,
            Self::Three(p) => p,
            Self::Four(p) => p,
            Self::Five(p) => p,
        }
    }
    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::One(p) => p,
            Self::Two(p) => p,
            Self::Three(p) => p,
            Self::Four(p) => p,
            Self::Five(p) => p,
        }
    }
}
/// Storage topology's associated metadata and primary-plane descriptor storage.
pub trait RasterBacking: Backing + Sized {
    /// Borrowed or owned metadata, chosen by topology.
    #[doc(hidden)]
    type Metadata: MetadataAccess;
    /// Inline for borrowed topology, heap descriptors for owned topology.
    #[doc(hidden)]
    type Planes: crate::planar::PlaneStore<Self>;
    /// Dynamic signal marker for this topology.
    #[doc(hidden)]
    type AnySignal: Signal<Self>;
}
macro_rules! borrowed_backing {
    ($b:ident) => {
        impl<'a> RasterBacking for $b<'a> {
            type Metadata = BorrowedMetadata<'a>;
            type Planes = InlinePlanes<Grid<Self, PlaneFormat>>;
            type AnySignal = AnySignal<'a>;
        }
    };
}
borrowed_backing!(Slice);
borrowed_backing!(SliceMut);
borrowed_backing!(Banded);
borrowed_backing!(AnyRef);
macro_rules! owned_backing {
    ($b:ident) => {
        impl RasterBacking for $b {
            type Metadata = OwnedMetadata;
            type Planes = Vec<Grid<Self, PlaneFormat>>;
            type AnySignal = AnySignalOwned;
        }
    };
}
owned_backing!(Owned);
owned_backing!(BandedOwned);
owned_backing!(AnyOwned);
/// A semantic signal selects physical grids and its current color domain.
pub trait Signal<B: RasterBacking> {
    /// Concrete signal state, never an extra owner layer.
    #[doc(hidden)]
    type Data;
}
/// Interleaved signal specialization.
#[derive(Clone, Copy, Debug)]
pub struct Interleaved<L = SampleLayout, C = ColorSpace>(PhantomData<fn() -> (L, C)>);
/// Primary component-plane signal specialization.
#[derive(Clone, Copy, Debug)]
pub struct Planar<C = Option<Arc<ColorSpace>>>(PhantomData<fn() -> C>);
/// Erased borrowed signal specialization.
#[derive(Clone, Copy, Debug)]
pub struct AnySignal<'a>(PhantomData<&'a ()>);
/// Erased owned signal specialization.
#[derive(Clone, Copy, Debug)]
pub struct AnySignalOwned;
/// Interleaved physical grid and its color/domain, with no duplicated geometry.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct InterleavedData<B: RasterBacking, L: LayoutSpec, C> {
    pub(crate) grid: Grid<B, L>,
    pub(crate) color: C,
}
/// Primary planes and the common planar interpretation.
#[doc(hidden)]
pub struct PlanarData<B: RasterBacking, C> {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) planes: B::Planes,
    pub(crate) crop_origin: (u32, u32),
    pub(crate) chroma_siting: ChromaSiting,
    pub(crate) color: C,
    pub(crate) matrix_coefficients: Option<MatrixCoefficients>,
    pub(crate) range: Option<SignalRange>,
    pub(crate) alpha: Option<AlphaMode>,
}
/// A dynamic interleaved color declaration, including explicitly raw samples.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub enum AnyColor<'a> {
    Format(FormatCow<'a>),
    Color(ColorCow<'a>),
    Raw,
}
/// Owned dynamic interleaved domain.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub enum AnyColorOwned {
    Format(PixelFormat),
    Color(ColorSpace),
    Raw,
}
/// Erased signal state. Generic construction immediately lowers algorithms to RawSignalRef.
#[doc(hidden)]
pub enum AnySignalData<B: RasterBacking, C, PC> {
    Interleaved(InterleavedData<B, SampleLayout, C>),
    Planar(PlanarData<B, PC>),
}
impl<B: RasterBacking, L: LayoutSpec, C> Signal<B> for Interleaved<L, C> {
    type Data = InterleavedData<B, L, C>;
}
impl<B: RasterBacking, C> Signal<B> for Planar<C> {
    type Data = PlanarData<B, C>;
}
impl<'a, B: RasterBacking> Signal<B> for AnySignal<'a> {
    type Data = AnySignalData<B, AnyColor<'a>, Option<ColorCow<'a>>>;
}
impl<B: RasterBacking> Signal<B> for AnySignalOwned {
    type Data = AnySignalData<B, AnyColorOwned, Option<Arc<ColorSpace>>>;
}
/// Signal marker chosen by a backing topology.
pub type AnySignalFor<B> = <B as RasterBacking>::AnySignal;

/// One semantic raster: topology, signal and group policy are independent dials.
pub struct Raster<B: RasterBacking, S: Signal<B>, G = NoGroups> {
    pub(crate) signal: S::Data,
    pub(crate) metadata: B::Metadata,
    pub(crate) groups: G,
}
impl<B: RasterBacking, S: Signal<B>, G> core::fmt::Debug for Raster<B, S, G>
where
    S::Data: core::fmt::Debug,
    B::Metadata: core::fmt::Debug,
    G: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Raster")
            .field("signal", &self.signal)
            .field("metadata", &self.metadata)
            .field("groups", &self.groups)
            .finish()
    }
}
impl<B: RasterBacking, S: Signal<B>, G: Clone> Clone for Raster<B, S, G>
where
    S::Data: Clone,
    B::Metadata: Clone,
{
    #[inline]
    fn clone(&self) -> Self {
        Self {
            signal: self.signal.clone(),
            metadata: self.metadata.clone(),
            groups: self.groups.clone(),
        }
    }
}
/// Borrowed packed color pixels.
pub type PixelView<'a, L = SampleLayout> = Raster<Slice<'a>, Interleaved<L, FormatCow<'a>>>;
/// Mutable borrowed packed color pixels.
pub type PixelViewMut<'a, L = SampleLayout> = Raster<SliceMut<'a>, Interleaved<L, FormatCow<'a>>>;
/// Owned packed color pixels.
pub type PixelBuf<L = SampleLayout> = Raster<Owned, Interleaved<L, PixelFormat>>;
/// Borrowed banded packed color pixels.
pub type BandedPixelView<'a, L = SampleLayout> =
    Raster<Banded<'a>, Interleaved<L, &'a PixelFormat>>;
/// Borrowed banded packed color pixels with runtime layout.
pub type BandedView<'a> = BandedPixelView<'a>;
/// Owned banded packed color pixels.
pub type BandedPixelBuf<L = SampleLayout> = Raster<BandedOwned, Interleaved<L, PixelFormat>>;
/// Owned banded packed color pixels with runtime layout.
pub type BandedBuf = BandedPixelBuf;
/// Borrowed primary-plane raster.
pub type PlanarView<'a> = Raster<Slice<'a>, Planar<Option<ColorCow<'a>>>>;
/// Mutable borrowed primary-plane raster.
pub type PlanarViewMut<'a> = Raster<SliceMut<'a>, Planar<Option<ColorCow<'a>>>>;
/// Owned primary-plane raster with compact heap descriptor storage.
pub type PlanarBuf = Raster<Owned, Planar>;
/// Borrowed co-banded primary-plane raster.
pub type BandedPlanarView<'a> = Raster<Banded<'a>, Planar<Option<ColorCow<'a>>>>;
/// Owned co-banded primary-plane raster.
pub type BandedPlanarBuf = Raster<BandedOwned, Planar>;
/// Borrowed topology/signal-erased raster.
pub type RasterView<'a> = Raster<AnyRef<'a>, AnySignal<'a>>;
/// Owned topology/signal-erased raster.
pub type RasterBuf = Raster<AnyOwned, AnySignalOwned>;
/// A contiguous borrowed interleaved or planar strip.
pub type Strip<'a> = Raster<Slice<'a>, AnySignal<'a>>;
/// Borrowed or owned packed pixels.
#[derive(Clone, Debug)]
pub enum PixelCow<'a> {
    /// Borrowed packed pixels.
    Borrowed(PixelView<'a>),
    /// Owned packed pixels.
    Owned(PixelBuf),
}
/// Borrowed or owned dynamic raster.
// Borrowed planar descriptors must remain inline and allocation-free.
#[allow(clippy::large_enum_variant)]
pub enum RasterCow<'a> {
    /// Borrowed raster.
    Borrowed(RasterView<'a>),
    /// Owned raster.
    Owned(RasterBuf),
}

impl<'a> HdrCow<'a> {
    pub(crate) fn from_owned(h: HdrMetadata) -> Self {
        if h.is_empty() {
            Self::Empty
        } else {
            Self::Owned(Arc::new(h))
        }
    }
    /// Borrow descriptive HDR metadata, canonicalizing an empty value to absence.
    pub fn from_borrowed(h: &'a HdrMetadata) -> Self {
        if h.is_empty() {
            Self::Empty
        } else {
            Self::Borrowed(h)
        }
    }
    pub(crate) fn to_arc(&self) -> Option<Arc<HdrMetadata>> {
        match self {
            Self::Empty => None,
            Self::Borrowed(h) => crate::pixel_ops::box_hdr(**h),
            Self::Owned(h) => Some(h.clone()),
        }
    }
}

impl<T> IntoIterator for InlinePlanes<T> {
    type Item = T;
    type IntoIter = core::iter::Flatten<core::array::IntoIter<Option<T>, 5>>;
    #[inline(never)]
    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::One([a]) => [Some(a), None, None, None, None],
            Self::Two([a, b]) => [Some(a), Some(b), None, None, None],
            Self::Three([a, b, c]) => [Some(a), Some(b), Some(c), None, None],
            Self::Four([a, b, c, d]) => [Some(a), Some(b), Some(c), Some(d), None],
            Self::Five([a, b, c, d, e]) => [Some(a), Some(b), Some(c), Some(d), Some(e)],
        }
        .into_iter()
        .flatten()
    }
}
impl<B: RasterBacking, C: core::fmt::Debug> core::fmt::Debug for PlanarData<B, C>
where
    B::Planes: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Planar")
            .field("size", &(self.width, self.height))
            .field("planes", &self.planes)
            .field("color", &self.color)
            .finish()
    }
}
impl<B: RasterBacking, C: Clone> Clone for PlanarData<B, C>
where
    B::Planes: Clone,
{
    #[inline(never)]
    fn clone(&self) -> Self {
        Self {
            width: self.width,
            height: self.height,
            planes: self.planes.clone(),
            crop_origin: self.crop_origin,
            chroma_siting: self.chroma_siting,
            color: self.color.clone(),
            matrix_coefficients: self.matrix_coefficients,
            range: self.range,
            alpha: self.alpha,
        }
    }
}
impl<B: RasterBacking, L: LayoutSpec, C> Raster<B, Interleaved<L, C>> {
    /// Physical grid, without changing its semantic interpretation.
    #[inline]
    pub fn grid(&self) -> &Grid<B, L> {
        &self.signal.grid
    }
    /// Consume the raster into its physical grid.
    #[inline]
    pub fn into_grid(self) -> Grid<B, L> {
        self.signal.grid
    }
    /// Check the element layout once while retaining color and metadata.
    #[inline]
    pub fn try_typed<P: crate::PixelElement>(self) -> LayoutCast<B, crate::Typed<P>, C> {
        Ok(Raster {
            signal: InterleavedData {
                grid: self.signal.grid.try_typed()?,
                color: self.signal.color,
            },
            metadata: self.metadata,
            groups: self.groups,
        })
    }
    /// Check full-width scalar layout once.
    #[inline]
    pub fn try_samples<T: crate::StorageSample>(self) -> LayoutCast<B, crate::Samples<T>, C> {
        Ok(Raster {
            signal: InterleavedData {
                grid: self.signal.grid.try_samples()?,
                color: self.signal.color,
            },
            metadata: self.metadata,
            groups: self.groups,
        })
    }
    /// Check native storage-word layout once, retaining bit packing.
    #[inline]
    pub fn try_raw_words<T: crate::StorageSample>(self) -> LayoutCast<B, crate::RawWords<T>, C> {
        Ok(Raster {
            signal: InterleavedData {
                grid: self.signal.grid.try_raw_words()?,
                color: self.signal.color,
            },
            metadata: self.metadata,
            groups: self.groups,
        })
    }
}
impl<B: RasterBacking, L: LayoutSpec> Raster<B, Interleaved<L, RawSignal>>
where
    B::Metadata: Default,
{
    /// Explicitly declare a physical grid to contain raw numerical values.
    #[inline]
    pub fn from_raw_grid(grid: Grid<B, L>) -> Self {
        Self {
            signal: InterleavedData {
                grid,
                color: RawSignal,
            },
            metadata: Default::default(),
            groups: NoGroups,
        }
    }
}
macro_rules! raster_layout_rows {
    ($dial:ident,$bound:path) => {
        impl<'a, T: $bound, C> Raster<Slice<'a>, Interleaved<crate::$dial<T>, C>> {
            /// Infallible native row, retaining the pixel allocation's borrow lifetime.
            #[inline]
            pub fn row(&self, y: u32) -> &'a [T] {
                self.signal.grid.row(y)
            }
        }
        impl<'a, T: $bound, C> Raster<Banded<'a>, Interleaved<crate::$dial<T>, C>> {
            /// Infallible native row from resident physical bands.
            #[inline]
            pub fn row(&self, y: u32) -> &'a [T] {
                self.signal.grid.row(y)
            }
        }
        impl<T: $bound, C> Raster<Owned, Interleaved<crate::$dial<T>, C>> {
            /// Infallible native row.
            #[inline]
            pub fn row(&self, y: u32) -> &[T] {
                self.signal.grid.row(y)
            }
            /// Fallible exclusive row, invalidating sample evidence before mutation.
            #[inline]
            pub fn try_row_mut(
                &mut self,
                y: u32,
            ) -> Result<&mut [T], crate::At<crate::BufferError>> {
                self.metadata.claims = SampleClaims::NONE;
                self.signal.grid.try_row_mut(y)
            }
        }
        impl<T: $bound> PixelBuf<crate::$dial<T>> {
            /// Borrow typed samples and current pixel format without atomic operations.
            #[inline]
            pub fn as_view(&self) -> PixelView<'_, crate::$dial<T>> {
                Raster {
                    signal: InterleavedData {
                        grid: self.signal.grid.as_view(),
                        color: FormatCow::Borrowed(&self.signal.color),
                    },
                    metadata: crate::planar::borrowed_metadata(&self.metadata),
                    groups: NoGroups,
                }
            }
            /// Current semantic pixel format retains the original channel order.
            #[inline]
            pub fn format(&self) -> &PixelFormat {
                &self.signal.color
            }
        }
        impl<T: $bound> PixelView<'_, crate::$dial<T>> {
            /// Current semantic pixel format retains the original channel order.
            #[inline]
            pub fn format(&self) -> &PixelFormat {
                self.signal.color.as_format()
            }
        }
        impl<T: $bound, C> Raster<SliceMut<'_>, Interleaved<crate::$dial<T>, C>> {
            /// Infallible native row.
            #[inline]
            pub fn row(&self, y: u32) -> &[T] {
                self.signal.grid.row(y)
            }
            /// Exclusive native row, invalidating sample evidence.
            #[inline]
            pub fn row_mut(&mut self, y: u32) -> &mut [T] {
                self.metadata.claims = SampleClaims::NONE;
                self.signal.grid.row_mut(y)
            }
        }
    };
}
raster_layout_rows!(Typed, crate::PixelElement);
raster_layout_rows!(Samples, crate::StorageSample);
raster_layout_rows!(RawWords, crate::StorageSample);

type LayoutCast<B, L, C> = Result<Raster<B, Interleaved<L, C>>, crate::At<crate::BufferError>>;
impl<B: RasterBacking, L: LayoutSpec, C> Raster<B, Interleaved<L, C>> {
    /// Stored width in physical grid elements.
    #[inline]
    pub fn width(&self) -> u32 {
        self.signal.grid.width()
    }
    /// Stored height in rows.
    #[inline]
    pub fn height(&self) -> u32 {
        self.signal.grid.height()
    }
    /// Stored physical dimensions.
    #[inline]
    pub fn size(&self) -> (u32, u32) {
        self.signal.grid.size()
    }
    /// Active bytes per row, excluding padding.
    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.signal.grid.row_bytes()
    }
}
/// A compile-time color preset for a zero-sized [`StaticColor`] marker.
pub trait StaticColorTag {
    /// The preset's complete color interpretation.
    const COLOR: ColorSpace;
}
impl<Tag: StaticColorTag> StaticColor<Tag> {
    /// Instantiate the zero-sized color preset.
    #[inline]
    pub const fn new() -> Self {
        Self(PhantomData)
    }
    /// Current preset color interpretation.
    #[inline]
    pub fn color(&self) -> ColorSpace {
        Tag::COLOR
    }
}
impl<B: RasterBacking, L: LayoutSpec, Tag: StaticColorTag>
    Raster<B, Interleaved<L, StaticColor<Tag>>>
where
    B::Metadata: Default,
{
    /// Pair a grid with a validated compile-time color preset.
    #[inline]
    pub fn from_static_grid(grid: Grid<B, L>) -> Result<Self, crate::At<crate::BufferError>> {
        raw_validate_grid_color(grid.layout().sample_layout(), Tag::COLOR)?;
        Ok(Self {
            signal: InterleavedData {
                grid,
                color: StaticColor::new(),
            },
            metadata: Default::default(),
            groups: NoGroups,
        })
    }
}
impl<B: RasterBacking, L: LayoutSpec> Raster<B, Interleaved<L, ColorSpace>>
where
    B::Metadata: Default,
{
    /// Pair a physical grid with a checked current color interpretation.
    #[inline]
    pub fn from_grid(
        grid: Grid<B, L>,
        color: ColorSpace,
    ) -> Result<Self, crate::At<crate::BufferError>> {
        raw_validate_grid_color(grid.layout().sample_layout(), color.clone())?;
        Ok(Self {
            signal: InterleavedData { grid, color },
            metadata: Default::default(),
            groups: NoGroups,
        })
    }
}
#[inline(never)]
fn raw_validate_grid_color(
    layout: SampleLayout,
    color: ColorSpace,
) -> Result<(), crate::At<crate::BufferError>> {
    PixelFormat::new(layout, color)
        .map(|_| ())
        .map_err(|e| crate::pixel_ops::err_at(crate::BufferError::InvalidFormat(*e.error())))
}

impl Raster<Owned, Interleaved<SampleLayout, RawSignal>> {
    /// Borrow runtime-layout raw samples without adding color interpretation.
    #[inline]
    pub fn as_view(&self) -> Raster<Slice<'_>, Interleaved<SampleLayout, RawSignal>> {
        Raster {
            signal: InterleavedData {
                grid: self.signal.grid.as_view(),
                color: RawSignal,
            },
            metadata: crate::planar::borrowed_metadata(&self.metadata),
            groups: NoGroups,
        }
    }
}
