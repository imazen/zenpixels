//! Physical, color-independent rectangular grids with checked typed layout dials.
//!
//! Generic entry points lower immediately to concrete raw descriptors. Geometry,
//! band lookup, cropping, allocation and row copying are implemented once below.
use crate::pixel_ops::{err_at, required_bytes};
use crate::storage::Slab;
use crate::{
    At, BufferError, ChannelOrder, F16Sample, GrayAlpha8, GrayAlpha16, GrayAlphaF16, GrayAlphaF32,
    PixelRect, PlaneFormat, RowAlign, SampleClaims, SampleLayout, SampleType, StorageSample,
    TypedElement,
};
use alloc::vec::Vec;
use core::{marker::PhantomData, num::NonZeroU32};

mod sealed {
    pub trait Backing {}
    pub trait Layout {}
}

/// An exact pixel element; named pixels enforce their channel order.
pub trait PixelElement: TypedElement {
    /// Canonical full-width layout. Arrays permit other equal-arity channel orders.
    const LAYOUT: SampleLayout;
}
macro_rules! pixels { ($($ty:ty => $layout:expr),* $(,)?) => {$(impl PixelElement for $ty { const LAYOUT:SampleLayout=$layout; })*}; }
pixels! {u8=>SampleLayout::GRAY8,u16=>SampleLayout::GRAY16,F16Sample=>SampleLayout::GRAYF16,f32=>SampleLayout::GRAYF32,
i8=>SampleLayout::new(SampleType::I8,ChannelOrder::Gray),i16=>SampleLayout::new(SampleType::I16,ChannelOrder::Gray),i32=>SampleLayout::new(SampleType::I32,ChannelOrder::Gray),i64=>SampleLayout::new(SampleType::I64,ChannelOrder::Gray),u32=>SampleLayout::new(SampleType::U32,ChannelOrder::Gray),u64=>SampleLayout::new(SampleType::U64,ChannelOrder::Gray),f64=>SampleLayout::new(SampleType::F64,ChannelOrder::Gray),
crate::Rgbx=>SampleLayout::RGBX8,crate::Bgrx=>SampleLayout::BGRX8,GrayAlpha8=>SampleLayout::GRAYA8,GrayAlpha16=>SampleLayout::GRAYA16,GrayAlphaF16=>SampleLayout::GRAYAF16,GrayAlphaF32=>SampleLayout::GRAYAF32}
macro_rules! array_pixels {($($n:literal=>$order:expr),*)=>{$(impl<S:StorageSample> PixelElement for [S;$n] { const LAYOUT:SampleLayout=SampleLayout::new(S::SAMPLE_TYPE,$order); })*};}
array_pixels! {1=>ChannelOrder::Gray,2=>ChannelOrder::GrayAlpha,3=>ChannelOrder::Rgb,4=>ChannelOrder::Rgba,5=>ChannelOrder::Generic(5)}
#[cfg(feature = "rgb")]
mod rgb_pixels {
    use super::*;
    macro_rules! rgb_pixel {($($ty:ident=>$order:ident),*)=>{$(impl<S:StorageSample> PixelElement for rgb::$ty<S> { const LAYOUT:SampleLayout=SampleLayout::new(S::SAMPLE_TYPE,ChannelOrder::$order); })*};}
    rgb_pixel! {Gray=>Gray,GrayAlpha=>GrayAlpha,Rgb=>Rgb,Rgba=>Rgba,Bgr=>Bgr,Bgra=>Bgra}
}

/// Compile-time pixel representation, with no runtime storage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Typed<P>(PhantomData<fn() -> P>);
/// Borrowed checked pixel grid; four machine words and Copy.
pub type TypedGridView<'a, P> = Grid<Slice<'a>, Typed<P>>;
/// Exclusive checked pixel grid.
pub type TypedGridViewMut<'a, P> = Grid<SliceMut<'a>, Typed<P>>;
/// Owned checked pixel grid.
pub type TypedGridBuf<P> = Grid<Owned, Typed<P>>;
/// Proven full-width scalar samples with a runtime channel order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Samples<S> {
    order: ChannelOrder,
    marker: PhantomData<fn() -> S>,
}
/// Proven native storage words, including packed bitfields and shifted codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RawWords<S> {
    layout: SampleLayout,
    marker: PhantomData<fn() -> S>,
}

/// Physical interpretation dial. Sealed so typed row proofs cannot be forged.
pub trait LayoutSpec: sealed::Layout + Copy {
    /// Element returned by infallible row access.
    type Elem: bytemuck::Pod;
    /// Runtime physical interpretation.
    fn sample_layout(self) -> SampleLayout;
    /// Plane or pixel bytes per element.
    fn bytes_per_element(self) -> usize;
    /// Required sample alignment.
    fn alignment(self) -> usize;
    /// Stride unit required by the layout proof (typed pixels use whole pixels).
    #[doc(hidden)]
    fn stride_unit(self) -> usize {
        self.alignment()
    }
    /// Plane compatibility access may expose shifted native words.
    #[doc(hidden)]
    fn plane_words(self) -> bool {
        false
    }
}
macro_rules! dyn_layout {
    ($t:ty,$sample:expr,$bpe:expr,$align:expr) => {
        impl sealed::Layout for $t {}
        impl LayoutSpec for $t {
            type Elem = u8;
            #[inline]
            fn sample_layout(self) -> SampleLayout {
                $sample(self)
            }
            #[inline]
            fn bytes_per_element(self) -> usize {
                $bpe(self)
            }
            #[inline]
            fn alignment(self) -> usize {
                $align(self)
            }
        }
    };
}
dyn_layout!(
    SampleLayout,
    |s: SampleLayout| s,
    |s: SampleLayout| s.bytes_per_pixel(),
    |s: SampleLayout| s.min_alignment()
);
impl sealed::Layout for PlaneFormat {}
impl LayoutSpec for PlaneFormat {
    type Elem = u8;
    #[inline]
    fn sample_layout(self) -> SampleLayout {
        SampleLayout::new(self.sample(), ChannelOrder::Generic(self.components()))
            .try_with_packing(self.packing())
            .expect("validated plane packing")
    }
    #[inline]
    fn bytes_per_element(self) -> usize {
        self.bytes_per_element()
    }
    #[inline]
    fn alignment(self) -> usize {
        self.sample().min_alignment()
    }
    #[inline]
    fn plane_words(self) -> bool {
        true
    }
}
impl<P: PixelElement> sealed::Layout for Typed<P> {}
impl<P: PixelElement> LayoutSpec for Typed<P> {
    type Elem = P;
    #[inline]
    fn stride_unit(self) -> usize {
        core::mem::size_of::<P>()
    }
    #[inline]
    fn sample_layout(self) -> SampleLayout {
        P::LAYOUT
    }
    #[inline]
    fn bytes_per_element(self) -> usize {
        core::mem::size_of::<P>()
    }
    #[inline]
    fn alignment(self) -> usize {
        core::mem::align_of::<P>()
    }
}
impl<S: StorageSample> sealed::Layout for Samples<S> {}
impl<S: StorageSample> LayoutSpec for Samples<S> {
    type Elem = S;
    #[inline]
    fn sample_layout(self) -> SampleLayout {
        SampleLayout::new(S::SAMPLE_TYPE, self.order)
    }
    #[inline]
    fn bytes_per_element(self) -> usize {
        self.sample_layout().bytes_per_pixel()
    }
    #[inline]
    fn alignment(self) -> usize {
        core::mem::align_of::<S>()
    }
}
impl<S: StorageSample> sealed::Layout for RawWords<S> {}
impl<S: StorageSample> LayoutSpec for RawWords<S> {
    type Elem = S;
    #[inline]
    fn sample_layout(self) -> SampleLayout {
        self.layout
    }
    #[inline]
    fn bytes_per_element(self) -> usize {
        self.layout.bytes_per_pixel()
    }
    #[inline]
    fn alignment(self) -> usize {
        core::mem::align_of::<S>()
    }
}

/// Shared strided byte storage.
#[derive(Clone, Copy, Debug)]
pub struct Slice<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) stride_bytes: usize,
}
/// Exclusive strided byte storage.
#[derive(Debug)]
pub struct SliceMut<'a> {
    pub(crate) data: &'a mut [u8],
    pub(crate) stride_bytes: usize,
}
/// Alignment-exact owned strided storage.
#[derive(Debug)]
pub struct Owned {
    pub(crate) slab: Slab,
    pub(crate) byte_offset: usize,
    pub(crate) stride_bytes: usize,
}
impl Clone for Owned {
    #[inline(never)]
    fn clone(&self) -> Self {
        raw_clone_owned(self).expect("owned grid clone failed")
    }
}
/// Default maximum individual band allocation, 16 MiB.
pub const DEFAULT_MAX_BAND_BYTES: usize = 16 * 1024 * 1024;
/// Horizontal band allocation policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BandSizing {
    /// Target bytes per band, at least one row.
    MaxBandBytes(usize),
    /// Explicit positive rows per band.
    RowsPerBand(u32),
}
impl BandSizing {
    /// Default 16 MiB cap.
    pub const DEFAULT: Self = Self::MaxBandBytes(DEFAULT_MAX_BAND_BYTES);
}
impl Default for BandSizing {
    fn default() -> Self {
        Self::DEFAULT
    }
}
/// Location of a row within a horizontal band.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BandRowLocation {
    /// Band index.
    pub band_index: usize,
    /// Row within that band.
    pub local_y: u32,
}
/// One owned physical band and its conservative sample evidence.
#[derive(Debug)]
pub struct BandChunk {
    pub(crate) storage: Owned,
    pub(crate) height: u32,
    pub(crate) claims: SampleClaims,
}
/// Borrowed crop of resident horizontal bands.
#[derive(Clone, Copy, Debug)]
pub struct Banded<'a> {
    pub(crate) bands: &'a [BandChunk],
    pub(crate) rect: PixelRect,
    pub(crate) band_rows: NonZeroU32,
    pub(crate) bpe: usize,
}
/// Owned horizontal bands; cropping retains their storage without copying.
#[derive(Debug)]
pub struct BandedOwned {
    pub(crate) bands: Vec<BandChunk>,
    pub(crate) band_rows: NonZeroU32,
    pub(crate) rect: PixelRect,
    // Checked physical layouts fit a u32 element size; keep owner descriptors compact.
    pub(crate) bpe: u32,
}
impl Clone for BandedOwned {
    #[inline(never)]
    fn clone(&self) -> Self {
        raw_clone_banded(self).expect("banded grid clone failed")
    }
}
/// Borrowed topology erasure.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum AnyRef<'a> {
    /// Contiguous strided storage.
    Slice(Slice<'a>),
    /// Horizontal bands.
    Banded(Banded<'a>),
}
/// Owned topology erasure.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum AnyOwned {
    /// Contiguous strided storage.
    Contig(Owned),
    /// Horizontal bands.
    Banded(BandedOwned),
}

/// Concrete internal byte descriptor, shared by all generic row operations.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub enum RawBackingRef<'a> {
    Slice { data: &'a [u8], stride: usize },
    Banded(Banded<'a>),
}
/// Physical backing contract, sealed to preserve checked grid invariants.
pub trait Backing: sealed::Backing {
    /// Stored height proof; slice heights derive from their exact active extent.
    #[doc(hidden)]
    type Height: Copy + core::fmt::Debug;
    /// Lower to a concrete byte descriptor.
    #[doc(hidden)]
    fn raw(&self) -> RawBackingRef<'_>;
    /// Recover the validated row count.
    #[doc(hidden)]
    fn height(&self, stored: Self::Height, width: u32, bpe: usize) -> u32;
}
macro_rules! backing {
    ($t:ty,$height:ty,$s:ident,$body:expr,$stored:ident,$w:ident,$bpe:ident,$get:expr) => {
        impl sealed::Backing for $t {}
        impl Backing for $t {
            type Height = $height;
            #[inline]
            fn raw(&self) -> RawBackingRef<'_> {
                let $s = self;
                $body
            }
            #[inline]
            fn height(&self, $stored: Self::Height, $w: u32, $bpe: usize) -> u32 {
                let $s = self;
                $get
            }
        }
    };
}
backing!(
    Slice<'_>,
    (),
    s,
    RawBackingRef::Slice {
        data: s.data,
        stride: s.stride_bytes
    },
    _stored,
    w,
    bpe,
    raw_slice_height(s.data.len(), s.stride_bytes, w, bpe)
);
backing!(
    SliceMut<'_>,
    (),
    s,
    RawBackingRef::Slice {
        data: s.data,
        stride: s.stride_bytes
    },
    _stored,
    w,
    bpe,
    raw_slice_height(s.data.len(), s.stride_bytes, w, bpe)
);
backing!(
    Owned,
    u32,
    s,
    RawBackingRef::Slice {
        data: &s.slab.as_bytes()[s.byte_offset..],
        stride: s.stride_bytes
    },
    stored,
    _w,
    _bpe,
    {
        let _ = s;
        stored
    }
);
backing!(
    Banded<'_>,
    (),
    s,
    RawBackingRef::Banded(*s),
    _stored,
    _w,
    _bpe,
    s.rect.height
);
backing!(
    BandedOwned,
    u32,
    s,
    RawBackingRef::Banded(Banded {
        bands: &s.bands,
        rect: s.rect,
        band_rows: s.band_rows,
        bpe: s.bpe as usize
    }),
    stored,
    _w,
    _bpe,
    {
        let _ = s;
        stored
    }
);
backing!(
    AnyRef<'_>,
    (),
    s,
    match s {
        AnyRef::Slice(b) => b.raw(),
        AnyRef::Banded(b) => b.raw(),
    },
    _stored,
    w,
    bpe,
    match s {
        AnyRef::Slice(s) => raw_slice_height(s.data.len(), s.stride_bytes, w, bpe),
        AnyRef::Banded(b) => b.rect.height,
    }
);
backing!(
    AnyOwned,
    u32,
    s,
    match s {
        AnyOwned::Contig(b) => b.raw(),
        AnyOwned::Banded(b) => b.raw(),
    },
    stored,
    _w,
    _bpe,
    {
        let _ = s;
        stored
    }
);
#[inline(never)]
fn raw_slice_height(len: usize, stride: usize, w: u32, bpe: usize) -> u32 {
    ((len - (w as usize) * bpe) / stride + 1) as u32
}

/// Checked physical rectangle. Typed layout dials add only their own stored state.
#[derive(Clone, Copy, Debug)]
pub struct Grid<B: Backing, L = SampleLayout> {
    pub(crate) backing: B,
    pub(crate) width: usize,
    pub(crate) height: B::Height,
    pub(crate) layout: L,
}
/// Borrowed physical grid.
pub type GridView<'a, L = SampleLayout> = Grid<Slice<'a>, L>;
/// Mutable borrowed physical grid.
pub type GridViewMut<'a, L = SampleLayout> = Grid<SliceMut<'a>, L>;
/// Owned physical grid.
pub type GridBuf<L = SampleLayout> = Grid<Owned, L>;
/// Borrowed banded physical grid.
pub type BandedGridView<'a, L = SampleLayout> = Grid<Banded<'a>, L>;
/// Owned banded physical grid.
pub type BandedGridBuf<L = SampleLayout> = Grid<BandedOwned, L>;
const _: () = assert!(
    core::mem::size_of::<Grid<Slice<'_>, Typed<[f32; 4]>>>() == 4 * core::mem::size_of::<usize>()
);

impl<B: Backing, L: LayoutSpec> Grid<B, L> {
    /// Width in row elements.
    #[inline]
    pub fn width(&self) -> u32 {
        self.width as u32
    }
    /// Number of rows.
    #[inline]
    pub fn height(&self) -> u32 {
        self.backing
            .height(self.height, self.width(), self.bytes_per_element())
    }
    /// Stored dimensions.
    #[inline]
    pub fn size(&self) -> (u32, u32) {
        (self.width(), self.height())
    }
    /// Physical element size.
    #[inline]
    pub fn bytes_per_element(&self) -> usize {
        self.layout.bytes_per_element()
    }
    /// Active bytes in one row.
    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.width * self.bytes_per_element()
    }
    /// Proven layout dial.
    #[inline]
    pub fn layout(&self) -> L {
        self.layout
    }
    /// Check a typed element once and retain that proof in the returned grid.
    /// Multi-row pitches must be whole pixels; fractional pixel pitches can narrow
    /// one row at a time. This retains backing topology: a contiguous TypedGridView
    /// additionally needs a single physical fragment when narrowing a banded Raster.
    #[inline]
    pub fn try_typed<P: PixelElement>(self) -> Result<Grid<B, Typed<P>>, At<BufferError>> {
        raw_typed(
            self.layout.sample_layout(),
            P::matches_layout(self.layout.sample_layout()),
            core::mem::size_of::<P>(),
            core::mem::align_of::<P>(),
            true,
        )?;
        raw_check_element_stride(self.backing.raw(), self.height(), core::mem::size_of::<P>())?;
        Ok(Grid {
            backing: self.backing,
            width: self.width,
            height: self.height,
            layout: Typed(PhantomData),
        })
    }
    /// Check full-width sample access once.
    #[inline]
    pub fn try_samples<S: StorageSample>(self) -> Result<Grid<B, Samples<S>>, At<BufferError>> {
        raw_sample(self.layout.sample_layout(), S::SAMPLE_TYPE, true)?;
        Ok(Grid {
            backing: self.backing,
            width: self.width,
            height: self.height,
            layout: Samples {
                order: self.layout.sample_layout().order(),
                marker: PhantomData,
            },
        })
    }
    /// Check native storage-word access once, preserving bit packing.
    #[inline]
    pub fn try_raw_words<S: StorageSample>(self) -> Result<Grid<B, RawWords<S>>, At<BufferError>> {
        raw_sample(self.layout.sample_layout(), S::SAMPLE_TYPE, false)?;
        Ok(Grid {
            backing: self.backing,
            width: self.width,
            height: self.height,
            layout: RawWords {
                layout: self.layout.sample_layout(),
                marker: PhantomData,
            },
        })
    }
    /// Erase the layout dial; Typed arrays use their canonical channel order.
    #[inline]
    pub fn into_dyn_layout(self) -> Grid<B, SampleLayout> {
        Grid {
            backing: self.backing,
            width: self.width,
            height: self.height,
            layout: self.layout.sample_layout(),
        }
    }
    /// Borrow without erasing physical topology.
    #[inline]
    pub fn as_any_view(&self) -> Grid<AnyRef<'_>, L> {
        Grid {
            backing: raw_any(
                raw_crop(
                    self.backing.raw(),
                    self.size(),
                    self.bytes_per_element(),
                    PixelRect::new(0, 0, self.width(), self.height()),
                )
                .expect("validated resident extent"),
            ),
            width: self.width,
            height: (),
            layout: self.layout,
        }
    }
    /// Borrow a checked zero-copy crop.
    #[inline]
    pub fn crop_any(&self, rect: PixelRect) -> Result<Grid<AnyRef<'_>, L>, At<BufferError>> {
        let b = raw_crop(
            self.backing.raw(),
            self.size(),
            self.bytes_per_element(),
            rect,
        )?;
        Ok(Grid {
            backing: raw_any(b),
            width: rect.width as usize,
            height: (),
            layout: self.layout,
        })
    }
    /// Borrow a checked full-width row range.
    #[inline]
    pub fn sub_rows_any(&self, y: u32, h: u32) -> Result<Grid<AnyRef<'_>, L>, At<BufferError>> {
        self.crop_any(PixelRect::new(0, y, self.width(), h))
    }
    /// Active bytes of a checked row.
    #[inline]
    pub fn row_bytes_slice(&self, y: u32) -> &[u8] {
        // Slice backings encode height in their exact active byte extent. Owned
        // backings carry height separately and may retain trailing allocation bytes.
        if core::mem::size_of::<B::Height>() != 0 && y >= self.height() {
            grid_row_oob();
        }
        match self.backing.raw() {
            RawBackingRef::Slice { data, stride } => {
                contiguous_row(data, stride, self.row_bytes(), y)
            }
            banded => raw_row(banded, self.size(), self.bytes_per_element(), y),
        }
    }
    /// One-shot checked element borrowing.
    #[inline]
    pub fn row_as<P: TypedElement>(&self, y: u32) -> Result<&[P], At<BufferError>> {
        raw_typed(
            self.layout.sample_layout(),
            P::matches_layout_with_packing(
                self.layout.sample_layout(),
                if self.layout.plane_words() {
                    crate::BitPackingAccess::PassThrough
                } else {
                    crate::BitPackingAccess::Fail
                },
            ),
            core::mem::size_of::<P>(),
            core::mem::align_of::<P>(),
            false,
        )?;
        cast_row(raw_checked_row(
            self.backing.raw(),
            self.size(),
            self.bytes_per_element(),
            y,
        )?)
    }
    /// One-shot full-width scalar borrowing.
    #[inline]
    pub fn row_samples<S: StorageSample>(&self, y: u32) -> Result<&[S], At<BufferError>> {
        raw_sample(self.layout.sample_layout(), S::SAMPLE_TYPE, true)?;
        cast_row(raw_checked_row(
            self.backing.raw(),
            self.size(),
            self.bytes_per_element(),
            y,
        )?)
    }
    /// One-shot native storage word borrowing.
    #[inline]
    pub fn row_raw_words<S: StorageSample>(&self, y: u32) -> Result<&[S], At<BufferError>> {
        raw_sample(self.layout.sample_layout(), S::SAMPLE_TYPE, false)?;
        cast_row(raw_checked_row(
            self.backing.raw(),
            self.size(),
            self.bytes_per_element(),
            y,
        )?)
    }
    /// Active contiguous bytes, excluding backing capacity and trailing slop.
    #[inline]
    pub fn as_contiguous_bytes(&self) -> Option<&[u8]> {
        raw_contiguous(self.backing.raw(), self.size(), self.bytes_per_element())
    }
    /// Checked contiguous element slice.
    #[inline]
    pub fn as_contiguous_typed<P: TypedElement>(&self) -> Result<&[P], At<BufferError>> {
        raw_typed(
            self.layout.sample_layout(),
            P::matches_layout(self.layout.sample_layout()),
            core::mem::size_of::<P>(),
            core::mem::align_of::<P>(),
            false,
        )?;
        cast_row(
            self.as_contiguous_bytes()
                .ok_or_else(|| err_at(BufferError::IncompatibleLayout))?,
        )
    }
    /// Iterate resident contiguous band fragments without allocating.
    #[inline]
    pub fn band_views(&self) -> GridBands<'_, L> {
        GridBands {
            raw: self.backing.raw(),
            size: self.size(),
            layout: self.layout,
            next: 0,
        }
    }
}
fn cast_row<P: bytemuck::Pod>(row: &[u8]) -> Result<&[P], At<BufferError>> {
    bytemuck::try_cast_slice(row).map_err(|_| err_at(BufferError::AlignmentViolation))
}
macro_rules! immutable_rows {
    ($b:ident,$raw:expr) => {
        impl<'a, L: LayoutSpec> Grid<$b<'a>, L> {
            /// Row borrowing tied to the backing lifetime; prior layout checks make the cast infallible.
            #[inline]
            pub fn row(&self, y: u32) -> &'a [L::Elem] {
                bytemuck::cast_slice(match $raw(self.backing) {
                    RawBackingRef::Slice { data, stride } => {
                        contiguous_row(data, stride, self.row_bytes(), y)
                    }
                    banded => raw_row(banded, self.size(), self.bytes_per_element(), y),
                })
            }
        }
    };
}
immutable_rows!(Slice, |b: Slice<'a>| RawBackingRef::Slice {
    data: b.data,
    stride: b.stride_bytes
});
immutable_rows!(Banded, |b: Banded<'a>| RawBackingRef::Banded(b));
immutable_rows!(AnyRef, |b: AnyRef<'a>| match b {
    AnyRef::Slice(s) => RawBackingRef::Slice {
        data: s.data,
        stride: s.stride_bytes
    },
    AnyRef::Banded(b) => RawBackingRef::Banded(b),
});
impl<'a, L: LayoutSpec> Grid<Slice<'a>, L> {
    /// Validate a borrowed strided physical rectangle.
    #[inline]
    pub fn new(
        data: &'a [u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        layout: L,
    ) -> Result<Self, At<BufferError>> {
        raw_check_stride(stride_bytes, height, layout.stride_unit())?;
        raw_validate(
            data,
            width,
            height,
            stride_bytes,
            layout.bytes_per_element(),
            layout.alignment(),
        )?;
        Ok(Self {
            backing: Slice {
                data: &data[..required_bytes(
                    height,
                    stride_bytes,
                    raw_row_bytes(width, layout.bytes_per_element())?,
                )
                .map_err(err_at)?],
                stride_bytes,
            },
            width: width as usize,
            height: (),
            layout,
        })
    }
}
impl<'a, L: LayoutSpec> Grid<SliceMut<'a>, L> {
    /// Validate an exclusive strided rectangle.
    #[inline]
    pub fn new(
        data: &'a mut [u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        layout: L,
    ) -> Result<Self, At<BufferError>> {
        raw_check_stride(stride_bytes, height, layout.stride_unit())?;
        raw_validate(
            data,
            width,
            height,
            stride_bytes,
            layout.bytes_per_element(),
            layout.alignment(),
        )?;
        Ok(Self {
            backing: SliceMut {
                data: &mut data[..required_bytes(
                    height,
                    stride_bytes,
                    raw_row_bytes(width, layout.bytes_per_element())?,
                )
                .map_err(err_at)?],
                stride_bytes,
            },
            width: width as usize,
            height: (),
            layout,
        })
    }
    /// Read one row.
    #[inline]
    pub fn row(&self, y: u32) -> &[L::Elem] {
        bytemuck::cast_slice(self.row_bytes_slice(y))
    }
    /// Exclusive row borrowing without allocation.
    #[inline]
    pub fn row_mut(&mut self, y: u32) -> &mut [L::Elem] {
        let row_bytes = self.row_bytes();
        bytemuck::cast_slice_mut(contiguous_row_mut(
            self.backing.data,
            self.backing.stride_bytes,
            row_bytes,
            y,
        ))
    }
    /// Fallible-compatible exclusive row access.
    #[inline]
    pub fn try_row_mut(&mut self, y: u32) -> Result<&mut [L::Elem], At<BufferError>> {
        Ok(self.row_mut(y))
    }
}
impl<L: LayoutSpec> Grid<Owned, L> {
    /// Allocate zeroed tightly packed physical storage (without color/alpha interpretation).
    #[inline]
    pub fn new_zeroed(width: u32, height: u32, layout: L) -> Result<Self, At<BufferError>> {
        Self::new_aligned(width, height, layout, RowAlign::Tight)
    }
    /// Allocate physical storage with an explicit row alignment.
    #[inline]
    pub fn new_aligned(
        width: u32,
        height: u32,
        layout: L,
        align: RowAlign,
    ) -> Result<Self, At<BufferError>> {
        let backing = raw_new_owned(
            width,
            height,
            layout.sample_layout(),
            layout.bytes_per_element(),
            layout.alignment(),
            align,
        )?;
        raw_check_stride(backing.stride_bytes, height, layout.stride_unit())?;
        Ok(Self {
            backing,
            width: width as usize,
            height,
            layout,
        })
    }
    /// Adopt a strided slab without copying.
    #[inline]
    pub fn from_slab(
        slab: Slab,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        layout: L,
    ) -> Result<Self, At<BufferError>> {
        let backing = raw_from_slab(
            slab,
            byte_offset,
            width,
            height,
            stride_bytes,
            layout.bytes_per_element(),
            layout.alignment(),
        )?;
        raw_check_stride(backing.stride_bytes, height, layout.stride_unit())?;
        Ok(Self {
            backing,
            width: width as usize,
            height,
            layout,
        })
    }
    /// Read a row.
    #[inline]
    pub fn row(&self, y: u32) -> &[L::Elem] {
        bytemuck::cast_slice(self.row_bytes_slice(y))
    }
    /// Fallible exclusive row access, promoting immutable external storage.
    #[inline]
    pub fn try_row_mut(&mut self, y: u32) -> Result<&mut [L::Elem], At<BufferError>> {
        let size = self.size();
        let bpe = self.bytes_per_element();
        Ok(bytemuck::cast_slice_mut(raw_owned_row_mut(
            &mut self.backing,
            size,
            bpe,
            y,
        )?))
    }
    /// Fallibly clone the backing without duplicating geometry logic.
    #[inline]
    pub fn try_clone(&self) -> Result<Self, At<BufferError>> {
        Ok(Self {
            backing: raw_clone_owned(&self.backing)?,
            width: self.width,
            height: self.height,
            layout: self.layout,
        })
    }
    /// Consume into its exact storage allocation.
    #[inline]
    pub fn into_slab(self) -> Slab {
        self.backing.slab
    }
    /// Crop in place by updating offset and dimensions, without copying.
    #[inline]
    pub fn into_crop(mut self, rect: PixelRect) -> Result<Self, At<BufferError>> {
        let size = self.size();
        let bpe = self.bytes_per_element();
        raw_crop_owned(&mut self.backing, size, bpe, rect)?;
        self.width = rect.width as usize;
        self.height = rect.height;
        Ok(self)
    }
    /// Adopt typed storage, falling back to aligned active-byte copying only if needed.
    #[inline]
    pub fn from_vec<P: bytemuck::Pod + Send + Sync + 'static>(
        v: Vec<P>,
        width: u32,
        height: u32,
        layout: L,
    ) -> Result<Self, At<BufferError>> {
        let slab = raw_adopt_or_copy(v, layout.alignment())?;
        let stride = raw_row_bytes(width, layout.bytes_per_element())?;
        Self::from_slab(slab, 0, width, height, stride, layout)
    }
    /// Adopt native-endian bytes with checked fallback for sample alignment.
    #[inline]
    pub fn from_bytes(
        v: Vec<u8>,
        width: u32,
        height: u32,
        layout: L,
    ) -> Result<Self, At<BufferError>> {
        Self::from_vec(v, width, height, layout)
    }
    /// Recover the exact tight vector allocation or return the grid untouched.
    #[inline]
    pub fn into_vec_zero_copy<P: bytemuck::Pod + 'static>(self) -> Result<Vec<P>, Self> {
        raw_grid_into_vec(self)
    }
    /// Recover a tight vector, copying active rows fallibly when necessary.
    #[inline]
    pub fn into_vec<P: bytemuck::Pod + 'static>(self) -> Result<Vec<P>, At<BufferError>> {
        raw_grid_copy_vec(self)
    }
}
fn raw_adopt_or_copy<P: bytemuck::Pod + Send + Sync + 'static>(
    v: Vec<P>,
    align: usize,
) -> Result<Slab, At<BufferError>> {
    match Slab::adopt_vec(v, align) {
        Ok(s) => Ok(s),
        Err(v) => Slab::from_rows(
            align,
            core::mem::size_of_val(v.as_slice()),
            core::iter::once(bytemuck::cast_slice(&v)),
        )
        .map_err(|e| err_at(e.into())),
    }
}
#[inline]
fn raw_grid_into_vec<L: LayoutSpec, P: bytemuck::Pod + 'static>(
    mut g: Grid<Owned, L>,
) -> Result<Vec<P>, Grid<Owned, L>> {
    let (size, bpe) = (g.size(), g.bytes_per_element());
    let external = g.backing.slab.external_ref::<Vec<P>>().is_some();
    let count = match raw_prepare_vec_extract(
        &mut g.backing,
        size,
        bpe,
        core::mem::size_of::<P>(),
        core::mem::align_of::<P>(),
        external,
    ) {
        Some(n) => n,
        None => return Err(g),
    };
    match g.backing.slab.into_vec_zero_copy::<P>() {
        Ok(mut v) => {
            v.truncate(count);
            Ok(v)
        }
        Err(slab) => {
            g.backing.slab = slab;
            Err(g)
        }
    }
}
#[inline]
fn raw_grid_copy_vec<L: LayoutSpec, P: bytemuck::Pod + 'static>(
    g: Grid<Owned, L>,
) -> Result<Vec<P>, At<BufferError>> {
    let g = match raw_grid_into_vec(g) {
        Ok(v) => return Ok(v),
        Err(g) => g,
    };
    let (_, count) = raw_vector_shape(g.size(), g.bytes_per_element(), core::mem::size_of::<P>())
        .map_err(err_at)?;
    let mut v = bytemuck::allocation::try_zeroed_vec::<P>(count)
        .map_err(|()| err_at(BufferError::AllocationFailed))?;
    raw_copy_active(
        g.backing.raw(),
        g.size(),
        g.bytes_per_element(),
        bytemuck::cast_slice_mut(&mut v),
    );
    Ok(v)
}
#[inline(never)]
fn raw_vector_shape(
    size: (u32, u32),
    bpe: usize,
    element: usize,
) -> Result<(usize, usize), BufferError> {
    let bytes = (size.0 as usize)
        .checked_mul(bpe)
        .and_then(|n| n.checked_mul(size.1 as usize))
        .ok_or(BufferError::InvalidDimensions)?;
    if element == 0 || bytes % element != 0 {
        return Err(BufferError::IncompatibleLayout);
    }
    Ok((bytes, bytes / element))
}
#[inline(never)]
fn raw_prepare_vec_extract(
    b: &mut Owned,
    size: (u32, u32),
    bpe: usize,
    element: usize,
    align: usize,
    external: bool,
) -> Option<usize> {
    let (bytes, count) = raw_vector_shape(size, bpe, element).ok()?;
    if b.byte_offset != 0
        || size.1 > 1 && b.stride_bytes != (size.0 as usize) * bpe
        || !external && !b.slab.can_cast_vec_layout(bytes, element, align)
    {
        return None;
    }
    if !external {
        b.slab.truncate_bytes(bytes);
    }
    Some(count)
}
#[inline(never)]
fn raw_copy_active(raw: RawBackingRef<'_>, size: (u32, u32), bpe: usize, dst: &mut [u8]) {
    let rb = (size.0 as usize) * bpe;
    for (y, out) in dst.chunks_exact_mut(rb).enumerate() {
        out.copy_from_slice(raw_row(raw, size, bpe, y as u32));
    }
}

/// Allocation-free iterator over clipped contiguous fragments of a resident grid.
pub struct GridBands<'a, L> {
    raw: RawBackingRef<'a>,
    size: (u32, u32),
    layout: L,
    next: u32,
}
impl<'a, L: LayoutSpec> Iterator for GridBands<'a, L> {
    type Item = GridView<'a, L>;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        raw_next_band(self.raw, self.size, self.layout, &mut self.next)
    }
}
#[inline]
fn raw_next_band<'a, L: LayoutSpec>(
    raw: RawBackingRef<'a>,
    size: (u32, u32),
    layout: L,
    next: &mut u32,
) -> Option<GridView<'a, L>> {
    raw_next_band_fragment(raw, size, layout.bytes_per_element(), next).map(|backing| Grid {
        backing,
        width: size.0 as usize,
        height: (),
        layout,
    })
}
#[inline(never)]
fn raw_next_band_fragment<'a>(
    raw: RawBackingRef<'a>,
    size: (u32, u32),
    bpe: usize,
    next: &mut u32,
) -> Option<Slice<'a>> {
    if *next >= size.1 {
        return None;
    }
    let (data, stride, h) = raw_fragment(raw, size, bpe, *next);
    *next += h;
    let len = required_bytes(h, stride, (size.0 as usize) * bpe).expect("validated band extent");
    Some(Slice {
        data: &data[..len],
        stride_bytes: stride,
    })
}

#[inline(never)]
pub(crate) fn raw_validate(
    data: &[u8],
    w: u32,
    h: u32,
    stride: usize,
    bpe: usize,
    align: usize,
) -> Result<(), At<BufferError>> {
    if w == 0 || h == 0 || bpe == 0 || align == 0 {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    let rb = raw_row_bytes(w, bpe)?;
    if stride < rb {
        return Err(err_at(BufferError::StrideTooSmall));
    }
    if stride % align != 0 || (data.as_ptr() as usize) % align != 0 {
        return Err(err_at(BufferError::AlignmentViolation));
    }
    if data.len() < required_bytes(h, stride, rb).map_err(err_at)? {
        return Err(err_at(BufferError::InsufficientData));
    }
    Ok(())
}
#[inline(never)]
pub(crate) fn raw_row_bytes(w: u32, bpe: usize) -> Result<usize, At<BufferError>> {
    (w as usize)
        .checked_mul(bpe)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))
}
#[inline(never)]
pub(crate) fn raw_check_crop(size: (u32, u32), r: PixelRect) -> Result<(), At<BufferError>> {
    if r.width == 0 || r.height == 0 {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    if r.x.checked_add(r.width).is_none_or(|n| n > size.0)
        || r.y.checked_add(r.height).is_none_or(|n| n > size.1)
    {
        return Err(err_at(BufferError::OutOfBounds));
    }
    Ok(())
}
#[inline(never)]
fn raw_typed(
    layout: SampleLayout,
    matches: bool,
    size: usize,
    align: usize,
    pixel: bool,
) -> Result<(), At<BufferError>> {
    if !matches || align != layout.min_alignment() || (pixel && size != layout.bytes_per_pixel()) {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    Ok(())
}
#[inline(never)]
fn raw_sample(layout: SampleLayout, sample: SampleType, full: bool) -> Result<(), At<BufferError>> {
    if layout.sample() != sample || (full && !layout.packing().is_full()) {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    Ok(())
}
#[inline(never)]
fn raw_any(raw: RawBackingRef<'_>) -> AnyRef<'_> {
    match raw {
        RawBackingRef::Slice { data, stride } => AnyRef::Slice(Slice {
            data,
            stride_bytes: stride,
        }),
        RawBackingRef::Banded(b) => AnyRef::Banded(b),
    }
}
#[inline(never)]
fn raw_crop(
    raw: RawBackingRef<'_>,
    size: (u32, u32),
    bpe: usize,
    r: PixelRect,
) -> Result<RawBackingRef<'_>, At<BufferError>> {
    raw_check_crop(size, r)?;
    Ok(match raw {
        RawBackingRef::Slice { data, stride } => {
            let start = raw_offset(stride, r.x, r.y, bpe)?;
            let len =
                required_bytes(r.height, stride, raw_row_bytes(r.width, bpe)?).map_err(err_at)?;
            RawBackingRef::Slice {
                data: &data[start..start + len],
                stride,
            }
        }
        RawBackingRef::Banded(mut b) => {
            b.rect = PixelRect::new(
                b.rect
                    .x
                    .checked_add(r.x)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
                b.rect
                    .y
                    .checked_add(r.y)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
                r.width,
                r.height,
            );
            RawBackingRef::Banded(b)
        }
    })
}
#[inline(never)]
fn raw_offset(stride: usize, x: u32, y: u32, bpe: usize) -> Result<usize, At<BufferError>> {
    (y as usize)
        .checked_mul(stride)
        .and_then(|n| (x as usize).checked_mul(bpe).and_then(|x| n.checked_add(x)))
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))
}
#[inline(never)]
fn raw_row(raw: RawBackingRef<'_>, size: (u32, u32), bpe: usize, y: u32) -> &[u8] {
    assert!(y < size.1, "grid row out of bounds");
    match raw {
        RawBackingRef::Slice { data, stride } => {
            let start = (y as usize) * stride;
            &data[start..start + (size.0 as usize) * bpe]
        }
        RawBackingRef::Banded(b) => {
            debug_assert_eq!(b.bpe, bpe);
            let gy = b.rect.y + y;
            let band = &b.bands[(gy / b.band_rows) as usize];
            let start = band.storage.byte_offset
                + ((gy % b.band_rows) as usize) * band.storage.stride_bytes
                + (b.rect.x as usize) * bpe;
            &band.storage.slab.as_bytes()[start..start + (size.0 as usize) * bpe]
        }
    }
}
#[inline(never)]
fn raw_fragment(
    raw: RawBackingRef<'_>,
    size: (u32, u32),
    bpe: usize,
    y: u32,
) -> (&[u8], usize, u32) {
    match raw {
        RawBackingRef::Slice { data, stride } => {
            (&data[(y as usize) * stride..], stride, size.1 - y)
        }
        RawBackingRef::Banded(b) => {
            debug_assert_eq!(b.bpe, bpe);
            let gy = b.rect.y + y;
            let band = &b.bands[(gy / b.band_rows) as usize];
            let ly = gy % b.band_rows;
            let start = band.storage.byte_offset
                + (ly as usize) * band.storage.stride_bytes
                + (b.rect.x as usize) * bpe;
            (
                &band.storage.slab.as_bytes()[start..],
                band.storage.stride_bytes,
                (size.1 - y).min(band.height - ly),
            )
        }
    }
}
#[inline(never)]
fn raw_contiguous(raw: RawBackingRef<'_>, size: (u32, u32), bpe: usize) -> Option<&[u8]> {
    let (data, stride, h) = raw_fragment(raw, size, bpe, 0);
    let rb = (size.0 as usize) * bpe;
    if h != size.1 || (size.1 > 1 && stride != rb) {
        return None;
    }
    Some(&data[..rb * (size.1 as usize)])
}
#[inline(never)]
fn raw_new_owned(
    w: u32,
    h: u32,
    layout: SampleLayout,
    bpe: usize,
    align: usize,
    row_align: RowAlign,
) -> Result<Owned, At<BufferError>> {
    if w == 0 || h == 0 {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    let stride = layout
        .aligned_stride(w, row_align)
        .map_err(|e| err_at(e.into()))?;
    let total = required_bytes(h, stride, raw_row_bytes(w, bpe)?).map_err(err_at)?;
    let slab = Slab::zeroed_aligned(
        if matches!(row_align, RowAlign::Cache64 | RowAlign::PixelCache64) {
            64
        } else {
            align
        },
        total,
    )
    .map_err(|e| err_at(e.into()))?;
    Ok(Owned {
        slab,
        byte_offset: 0,
        stride_bytes: stride,
    })
}
#[inline(never)]
fn raw_from_slab(
    slab: Slab,
    byte_offset: usize,
    w: u32,
    h: u32,
    stride: usize,
    bpe: usize,
    align: usize,
) -> Result<Owned, At<BufferError>> {
    raw_validate(
        slab.as_bytes()
            .get(byte_offset..)
            .ok_or_else(|| err_at(BufferError::InsufficientData))?,
        w,
        h,
        stride,
        bpe,
        align,
    )?;
    Ok(Owned {
        slab,
        byte_offset,
        stride_bytes: stride,
    })
}
#[cold]
#[inline(never)]
pub(crate) fn grid_row_oob() -> ! {
    panic!("grid row out of bounds")
}
#[inline]
fn contiguous_row_range(stride: usize, row_bytes: usize, y: u32) -> core::ops::Range<usize> {
    let Some(start) = (y as usize).checked_mul(stride) else {
        grid_row_oob();
    };
    let Some(end) = start.checked_add(row_bytes) else {
        grid_row_oob();
    };
    start..end
}
#[inline]
fn contiguous_row(data: &[u8], stride: usize, row_bytes: usize, y: u32) -> &[u8] {
    data.get(contiguous_row_range(stride, row_bytes, y))
        .unwrap_or_else(|| grid_row_oob())
}
#[inline]
fn contiguous_row_mut(data: &mut [u8], stride: usize, row_bytes: usize, y: u32) -> &mut [u8] {
    data.get_mut(contiguous_row_range(stride, row_bytes, y))
        .unwrap_or_else(|| grid_row_oob())
}
#[inline]
fn raw_owned_row_mut(
    b: &mut Owned,
    size: (u32, u32),
    bpe: usize,
    y: u32,
) -> Result<&mut [u8], At<BufferError>> {
    if y >= size.1 {
        return Err(err_at(BufferError::OutOfBounds));
    }
    raw_make_owned_mut(b, size, bpe)?;
    let bytes = crate::ByteStorageMut::as_bytes_mut(&mut b.slab);
    Ok(contiguous_row_mut(
        &mut bytes[b.byte_offset..],
        b.stride_bytes,
        (size.0 as usize) * bpe,
        y,
    ))
}
#[inline(never)]
fn raw_crop_owned(
    b: &mut Owned,
    size: (u32, u32),
    bpe: usize,
    r: PixelRect,
) -> Result<(), At<BufferError>> {
    raw_check_crop(size, r)?;
    b.byte_offset = b
        .byte_offset
        .checked_add(raw_offset(b.stride_bytes, r.x, r.y, bpe)?)
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    Ok(())
}
#[inline(never)]
fn raw_clone_owned(b: &Owned) -> Result<Owned, At<BufferError>> {
    let mut slab = b.slab.try_clone().map_err(|e| err_at(e.into()))?;
    let mut byte_offset = b.byte_offset;
    if slab.as_bytes().as_ptr() as usize % 64 != b.slab.as_bytes().as_ptr() as usize % 64 {
        let prefix = b.slab.as_bytes().as_ptr() as usize % 64;
        let len = b
            .slab
            .byte_len()
            .checked_add(prefix)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let mut aligned = crate::AlignedSamples::zeroed_bytes(len).map_err(|e| err_at(e.into()))?;
        aligned.as_bytes_mut()[prefix..].copy_from_slice(b.slab.as_bytes());
        slab = Slab::Align64(aligned);
        byte_offset = byte_offset
            .checked_add(prefix)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    }
    Ok(Owned {
        slab,
        byte_offset,
        stride_bytes: b.stride_bytes,
    })
}
#[inline(never)]
fn raw_clone_banded(b: &BandedOwned) -> Result<BandedOwned, At<BufferError>> {
    let mut bands = Vec::new();
    bands
        .try_reserve_exact(b.bands.len())
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    for c in &b.bands {
        bands.push(BandChunk {
            storage: raw_clone_owned(&c.storage)?,
            height: c.height,
            claims: c.claims,
        });
    }
    Ok(BandedOwned {
        bands,
        band_rows: b.band_rows,
        rect: b.rect,
        bpe: b.bpe,
    })
}

macro_rules! borrowed_views {
    ($t:ident,$convert:ident) => {
        impl<'a, L: LayoutSpec> Grid<$t<'a>, L> {
            /// Reborrow resident storage without changing its topology.
            #[inline]
            pub fn as_view(&self) -> Self {
                Self {
                    backing: self.backing,
                    width: self.width,
                    height: (),
                    layout: self.layout,
                }
            }
            /// Zero-copy crop retaining the original sample lifetime.
            #[inline]
            pub fn crop(&self, r: PixelRect) -> Result<Self, At<BufferError>> {
                let raw = raw_crop(
                    self.raw_borrowed(),
                    self.size(),
                    self.bytes_per_element(),
                    r,
                )?;
                Ok(Self {
                    backing: $convert(raw),
                    width: r.width as usize,
                    height: (),
                    layout: self.layout,
                })
            }
            /// Full-width strip retaining the original sample lifetime.
            #[inline]
            pub fn sub_rows(&self, y: u32, h: u32) -> Result<Self, At<BufferError>> {
                self.crop(PixelRect::new(0, y, self.width(), h))
            }
        }
    };
}
fn raw_slice(raw: RawBackingRef<'_>) -> Slice<'_> {
    match raw {
        RawBackingRef::Slice { data, stride } => Slice {
            data,
            stride_bytes: stride,
        },
        _ => unreachable!("known contiguous topology"),
    }
}
fn raw_banded(raw: RawBackingRef<'_>) -> Banded<'_> {
    match raw {
        RawBackingRef::Banded(b) => b,
        _ => unreachable!("known banded topology"),
    }
}
impl<'a, L: LayoutSpec> Grid<Slice<'a>, L> {
    #[inline]
    fn raw_borrowed(&self) -> RawBackingRef<'a> {
        RawBackingRef::Slice {
            data: self.backing.data,
            stride: self.backing.stride_bytes,
        }
    }
}
impl<'a, L: LayoutSpec> Grid<Banded<'a>, L> {
    #[inline]
    fn raw_borrowed(&self) -> RawBackingRef<'a> {
        RawBackingRef::Banded(self.backing)
    }
}
impl<'a, L: LayoutSpec> Grid<AnyRef<'a>, L> {
    #[inline]
    fn raw_borrowed(&self) -> RawBackingRef<'a> {
        match self.backing {
            AnyRef::Slice(s) => RawBackingRef::Slice {
                data: s.data,
                stride: s.stride_bytes,
            },
            AnyRef::Banded(b) => RawBackingRef::Banded(b),
        }
    }
}
borrowed_views!(Slice, raw_slice);
borrowed_views!(Banded, raw_banded);
borrowed_views!(AnyRef, raw_any);
macro_rules! owned_views {
    ($t:ident,$r:ident,$convert:ident) => {
        impl<L: LayoutSpec> Grid<$t, L> {
            /// Borrow resident storage without cloning metadata or reference counts.
            #[inline]
            pub fn as_view(&self) -> Grid<$r<'_>, L> {
                self.crop(PixelRect::new(0, 0, self.width(), self.height()))
                    .expect("validated resident extent")
            }
            /// Borrow a zero-copy crop.
            #[inline]
            pub fn crop(&self, r: PixelRect) -> Result<Grid<$r<'_>, L>, At<BufferError>> {
                let raw = raw_crop(self.backing.raw(), self.size(), self.bytes_per_element(), r)?;
                Ok(Grid {
                    backing: $convert(raw),
                    width: r.width as usize,
                    height: (),
                    layout: self.layout,
                })
            }
            /// Borrow consecutive rows.
            #[inline]
            pub fn sub_rows(&self, y: u32, h: u32) -> Result<Grid<$r<'_>, L>, At<BufferError>> {
                self.crop(PixelRect::new(0, y, self.width(), h))
            }
        }
    };
}
owned_views!(Owned, Slice, raw_slice);
owned_views!(BandedOwned, Banded, raw_banded);
owned_views!(AnyOwned, AnyRef, raw_any);
macro_rules! ref_upcast {
    ($b:ident,$variant:ident) => {
        impl<'a, L: LayoutSpec> From<Grid<$b<'a>, L>> for Grid<AnyRef<'a>, L> {
            #[inline]
            fn from(g: Grid<$b<'a>, L>) -> Self {
                Self {
                    backing: AnyRef::$variant(g.backing),
                    width: g.width,
                    height: (),
                    layout: g.layout,
                }
            }
        }
    };
}
ref_upcast!(Slice, Slice);
ref_upcast!(Banded, Banded);
macro_rules! owned_upcast {
    ($b:ident,$variant:ident) => {
        impl<L: LayoutSpec> From<Grid<$b, L>> for Grid<AnyOwned, L> {
            #[inline]
            fn from(g: Grid<$b, L>) -> Self {
                Self {
                    backing: AnyOwned::$variant(g.backing),
                    width: g.width,
                    height: g.height,
                    layout: g.layout,
                }
            }
        }
    };
}
owned_upcast!(Owned, Contig);
owned_upcast!(BandedOwned, Banded);
impl<L: LayoutSpec> Grid<BandedOwned, L> {
    /// Allocate zero-filled horizontal bands.
    #[inline]
    pub fn new_zeroed(
        w: u32,
        h: u32,
        layout: L,
        sizing: BandSizing,
    ) -> Result<Self, At<BufferError>> {
        Self::new_aligned(w, h, layout, sizing, RowAlign::Tight)
    }
    /// Allocate horizontal bands with explicit row alignment.
    #[inline]
    pub fn new_aligned(
        w: u32,
        h: u32,
        layout: L,
        sizing: BandSizing,
        align: RowAlign,
    ) -> Result<Self, At<BufferError>> {
        let backing = raw_new_banded(
            w,
            h,
            layout.sample_layout(),
            layout.bytes_per_element(),
            layout.alignment(),
            sizing,
            align,
            None,
        )?;
        raw_check_element_stride(backing.raw(), h, layout.stride_unit())?;
        Ok(Self {
            backing,
            width: w as usize,
            height: h,
            layout,
        })
    }
    /// Copy only active resident rows into band allocations.
    #[inline]
    pub fn from_view<B: Backing>(
        view: &Grid<B, L>,
        sizing: BandSizing,
    ) -> Result<Self, At<BufferError>> {
        let (w, h) = view.size();
        let backing = raw_new_banded(
            w,
            h,
            view.layout.sample_layout(),
            view.bytes_per_element(),
            view.layout.alignment(),
            sizing,
            RowAlign::Tight,
            Some(view.backing.raw()),
        )?;
        Ok(Self {
            backing,
            width: w as usize,
            height: h,
            layout: view.layout,
        })
    }
    /// Read a native row.
    #[inline]
    pub fn row(&self, y: u32) -> &[L::Elem] {
        bytemuck::cast_slice(self.row_bytes_slice(y))
    }
    /// Mutate one band row, invalidating its sample evidence.
    #[inline]
    pub fn try_row_mut(&mut self, y: u32) -> Result<&mut [L::Elem], At<BufferError>> {
        let size = self.size();
        let bpe = self.bytes_per_element();
        Ok(bytemuck::cast_slice_mut(raw_banded_row_mut(
            &mut self.backing,
            size,
            bpe,
            y,
        )?))
    }
    /// Fallibly clone every band.
    #[inline]
    pub fn try_clone(&self) -> Result<Self, At<BufferError>> {
        Ok(Self {
            backing: raw_clone_banded(&self.backing)?,
            width: self.width,
            height: self.height,
            layout: self.layout,
        })
    }
    /// Number of physical bands, including those outside an owned crop.
    #[inline]
    pub fn band_count(&self) -> usize {
        self.backing.bands.len()
    }
    /// Nominal row count of physical bands.
    #[inline]
    pub fn rows_per_band(&self) -> u32 {
        self.backing.band_rows.get()
    }
    /// Locate a local row in physical backing.
    #[inline]
    pub fn locate_row(&self, y: u32) -> Option<BandRowLocation> {
        raw_locate_band(self.backing.rect, self.backing.band_rows, y)
    }
}
impl<L: LayoutSpec> Grid<AnyOwned, L> {
    /// Read a native row from either topology.
    #[inline]
    pub fn row(&self, y: u32) -> &[L::Elem] {
        bytemuck::cast_slice(self.row_bytes_slice(y))
    }
    /// Mutate a native row through the concrete physical engine.
    #[inline]
    pub fn try_row_mut(&mut self, y: u32) -> Result<&mut [L::Elem], At<BufferError>> {
        let size = self.size();
        let bpe = self.bytes_per_element();
        Ok(bytemuck::cast_slice_mut(raw_any_row_mut(
            &mut self.backing,
            size,
            bpe,
            y,
        )?))
    }
}
#[inline(never)]
fn raw_any_row_mut(
    b: &mut AnyOwned,
    size: (u32, u32),
    bpe: usize,
    y: u32,
) -> Result<&mut [u8], At<BufferError>> {
    match b {
        AnyOwned::Contig(b) => raw_owned_row_mut(b, size, bpe, y),
        AnyOwned::Banded(b) => raw_banded_row_mut(b, size, bpe, y),
    }
}
#[inline(never)]
fn raw_locate_band(rect: PixelRect, band_rows: NonZeroU32, y: u32) -> Option<BandRowLocation> {
    if y >= rect.height {
        return None;
    }
    let y = rect.y + y;
    Some(BandRowLocation {
        band_index: (y / band_rows) as usize,
        local_y: y % band_rows,
    })
}
#[inline(never)]
fn raw_banded_row_mut(
    b: &mut BandedOwned,
    size: (u32, u32),
    bpe: usize,
    y: u32,
) -> Result<&mut [u8], At<BufferError>> {
    let loc =
        raw_locate_band(b.rect, b.band_rows, y).ok_or_else(|| err_at(BufferError::OutOfBounds))?;
    let band = &mut b.bands[loc.band_index];
    band.claims = SampleClaims::NONE;
    let row = raw_owned_row_mut(
        &mut band.storage,
        ((b.rect.x + size.0), band.height),
        bpe,
        loc.local_y,
    )?;
    Ok(&mut row[(b.rect.x as usize) * bpe..])
}
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn raw_new_banded(
    w: u32,
    h: u32,
    layout: SampleLayout,
    bpe: usize,
    align: usize,
    sizing: BandSizing,
    row_align: RowAlign,
    source: Option<RawBackingRef<'_>>,
) -> Result<BandedOwned, At<BufferError>> {
    let stride = layout
        .aligned_stride(w, row_align)
        .map_err(|e| err_at(e.into()))?;
    let rows = raw_resolve_rows(sizing, stride, h)?;
    let mut bands = Vec::new();
    bands
        .try_reserve_exact(h.div_ceil(rows) as usize)
        .map_err(|_| err_at(BufferError::AllocationFailed))?;
    let mut y = 0;
    while y < h {
        let height = (h - y).min(rows);
        let mut storage = raw_new_owned(w, height, layout, bpe, align, row_align)?;
        if let Some(src) = source {
            for local in 0..height {
                raw_owned_row_mut(&mut storage, (w, height), bpe, local)?.copy_from_slice(raw_row(
                    src,
                    (w, h),
                    bpe,
                    y + local,
                ));
            }
        }
        bands.push(BandChunk {
            storage,
            height,
            claims: SampleClaims::NONE,
        });
        y += height;
    }
    Ok(BandedOwned {
        bands,
        band_rows: NonZeroU32::new(rows).expect("positive band rows"),
        rect: PixelRect::new(0, 0, w, h),
        bpe: u32::try_from(bpe).map_err(|_| err_at(BufferError::InvalidDimensions))?,
    })
}
#[inline(never)]
pub(crate) fn raw_resolve_rows(
    sizing: BandSizing,
    stride: usize,
    height: u32,
) -> Result<u32, At<BufferError>> {
    if height == 0 || stride == 0 {
        return Err(err_at(BufferError::InvalidDimensions));
    }
    match sizing {
        BandSizing::RowsPerBand(0) | BandSizing::MaxBandBytes(0) => {
            Err(err_at(BufferError::InvalidDimensions))
        }
        BandSizing::RowsPerBand(n) => Ok(n.min(height)),
        BandSizing::MaxBandBytes(n) => Ok((n / stride).max(1).min(height as usize) as u32),
    }
}

#[inline(never)]
fn raw_checked_row(
    raw: RawBackingRef<'_>,
    size: (u32, u32),
    bpe: usize,
    y: u32,
) -> Result<&[u8], At<BufferError>> {
    if y >= size.1 {
        return Err(err_at(BufferError::OutOfBounds));
    }
    Ok(raw_row(raw, size, bpe, y))
}
impl<B: Backing, L: LayoutSpec> Grid<B, L> {
    /// Borrow native integer codes when the complete grid fits a single contiguous fragment.
    #[inline]
    pub fn code_plane(
        &self,
        component: usize,
    ) -> Result<crate::CodePlane<'_>, crate::CodePlaneError> {
        raw_code_plane(
            self.backing.raw(),
            self.size(),
            self.layout.sample_layout(),
            component,
        )
    }
}
impl<L: LayoutSpec> Grid<SliceMut<'_>, L> {
    /// Exclusively borrow native integer codes without allocating.
    #[inline]
    pub fn code_plane_mut(
        &mut self,
        component: usize,
    ) -> Result<crate::CodePlaneMut<'_>, crate::CodePlaneError> {
        let size = self.size();
        raw_code_plane_mut(
            self.backing.data,
            self.backing.stride_bytes,
            size,
            self.layout.sample_layout(),
            component,
        )
    }
    /// Reborrow the physical mutable view without changing layout.
    #[inline]
    pub fn as_view(&self) -> Grid<Slice<'_>, L> {
        Grid {
            backing: Slice {
                data: self.backing.data,
                stride_bytes: self.backing.stride_bytes,
            },
            width: self.width,
            height: (),
            layout: self.layout,
        }
    }
}
impl<L: LayoutSpec> Grid<Owned, L> {
    /// Fallibly promote immutable storage and borrow native integer codes.
    #[inline]
    pub fn code_plane_mut(
        &mut self,
        component: usize,
    ) -> Result<crate::CodePlaneMut<'_>, At<BufferError>> {
        let size = self.size();
        raw_owned_code_plane_mut(
            &mut self.backing,
            size,
            self.layout.sample_layout(),
            component,
        )
    }
}
#[inline(never)]
fn raw_code_layout(
    size: (u32, u32),
    stride: usize,
    layout: SampleLayout,
    component: usize,
) -> Result<(crate::InterleavedCodeLayout, crate::SampleEncoding), crate::CodePlaneError> {
    use crate::CodePlaneError;
    let word = layout.sample().byte_size();
    if layout.packing().is_packed_word()
        || !matches!(layout.sample(), SampleType::U8 | SampleType::U16)
        || stride % word != 0
    {
        return Err(CodePlaneError::StorageMismatch);
    }
    let enc = PlaneFormat::new(crate::PlaneRole::Y, layout.sample())
        .try_with_packing(layout.packing())
        .ok()
        .and_then(|p| p.sample_encoding())
        .ok_or(CodePlaneError::StorageMismatch)?;
    let count = layout.order().channels();
    let width_words = (size.0 as usize)
        .checked_mul(count)
        .ok_or(CodePlaneError::Geometry)?;
    Ok((
        crate::InterleavedCodeLayout {
            width_words,
            height: size.1 as usize,
            stride_words: stride / word,
            component_count: count,
            component_index: component,
        },
        enc,
    ))
}
#[inline(never)]
fn raw_code_plane(
    raw: RawBackingRef<'_>,
    size: (u32, u32),
    layout: SampleLayout,
    component: usize,
) -> Result<crate::CodePlane<'_>, crate::CodePlaneError> {
    let (data, stride, h) = raw_fragment(raw, size, layout.bytes_per_pixel(), 0);
    if h != size.1 {
        return Err(crate::CodePlaneError::Geometry);
    }
    let len = required_bytes(
        size.1,
        stride,
        raw_row_bytes(size.0, layout.bytes_per_pixel())
            .map_err(|_| crate::CodePlaneError::Geometry)?,
    )
    .map_err(|_| crate::CodePlaneError::Geometry)?;
    let data = &data[..len];
    let geom = raw_code_layout(size, stride, layout, component)?;
    match layout.sample() {
        SampleType::U8 => crate::CodePlane::component_from_u8(data, geom.0, geom.1),
        SampleType::U16 => crate::CodePlane::component_from_u16(
            bytemuck::try_cast_slice(data).map_err(|_| crate::CodePlaneError::Geometry)?,
            geom.0,
            geom.1,
        ),
        _ => Err(crate::CodePlaneError::StorageMismatch),
    }
}
#[inline(never)]
fn raw_code_plane_mut(
    data: &mut [u8],
    stride: usize,
    size: (u32, u32),
    layout: SampleLayout,
    component: usize,
) -> Result<crate::CodePlaneMut<'_>, crate::CodePlaneError> {
    let len = required_bytes(
        size.1,
        stride,
        raw_row_bytes(size.0, layout.bytes_per_pixel())
            .map_err(|_| crate::CodePlaneError::Geometry)?,
    )
    .map_err(|_| crate::CodePlaneError::Geometry)?;
    let data = data.get_mut(..len).ok_or(crate::CodePlaneError::Geometry)?;
    let geom = raw_code_layout(size, stride, layout, component)?;
    match layout.sample() {
        SampleType::U8 => crate::CodePlaneMut::component_from_u8_mut(data, geom.0, geom.1),
        SampleType::U16 => crate::CodePlaneMut::component_from_u16_mut(
            bytemuck::try_cast_slice_mut(data).map_err(|_| crate::CodePlaneError::Geometry)?,
            geom.0,
            geom.1,
        ),
        _ => Err(crate::CodePlaneError::StorageMismatch),
    }
}
#[inline(never)]
pub(crate) fn raw_make_owned_mut(
    b: &mut Owned,
    size: (u32, u32),
    bpe: usize,
) -> Result<(), At<BufferError>> {
    if !matches!(b.slab, Slab::External(_)) {
        return Ok(());
    }
    let rb = raw_row_bytes(size.0, bpe)?;
    if b.byte_offset == 0 {
        let len = required_bytes(size.1, b.stride_bytes, rb).map_err(err_at)?;
        let mut data = crate::AlignedSamples::zeroed_bytes(len).map_err(|e| err_at(e.into()))?;
        data.as_bytes_mut()
            .copy_from_slice(&b.slab.as_bytes()[..len]);
        b.slab = Slab::Align64(data);
    } else {
        let len = rb
            .checked_mul(size.1 as usize)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let mut data = crate::AlignedSamples::zeroed_bytes(len).map_err(|e| err_at(e.into()))?;
        for (y, row) in data.as_bytes_mut().chunks_exact_mut(rb).enumerate() {
            let start = b.byte_offset + y * b.stride_bytes;
            row.copy_from_slice(&b.slab.as_bytes()[start..start + rb]);
        }
        b.slab = Slab::Align64(data);
        b.byte_offset = 0;
        b.stride_bytes = rb;
    }
    Ok(())
}
impl<'a, L: LayoutSpec> Grid<SliceMut<'a>, L> {
    /// Borrow an immutable physical crop.
    #[inline]
    pub fn crop(&self, r: PixelRect) -> Result<Grid<Slice<'_>, L>, At<BufferError>> {
        self.as_view().crop(r)
    }
    /// Borrow immutable consecutive rows.
    #[inline]
    pub fn sub_rows(&self, y: u32, h: u32) -> Result<Grid<Slice<'_>, L>, At<BufferError>> {
        self.crop(PixelRect::new(0, y, self.width(), h))
    }
    /// Consume into a shared view retaining the original allocation lifetime.
    #[inline]
    pub fn into_view(self) -> Grid<Slice<'a>, L> {
        Grid {
            backing: Slice {
                data: self.backing.data,
                stride_bytes: self.backing.stride_bytes,
            },
            width: self.width,
            height: (),
            layout: self.layout,
        }
    }
    /// Consume into a checked exclusive crop.
    #[inline]
    pub fn into_crop(self, r: PixelRect) -> Result<Self, At<BufferError>> {
        let size = self.size();
        let backing = raw_slice_mut_crop(self.backing, size, self.layout.bytes_per_element(), r)?;
        Ok(Grid {
            backing,
            width: r.width as usize,
            height: (),
            layout: self.layout,
        })
    }
    /// Borrow an exclusive crop without allocating.
    #[inline]
    pub fn crop_mut(&mut self, r: PixelRect) -> Result<Grid<SliceMut<'_>, L>, At<BufferError>> {
        let size = self.size();
        let backing = raw_slice_mut_crop(
            SliceMut {
                data: self.backing.data,
                stride_bytes: self.backing.stride_bytes,
            },
            size,
            self.layout.bytes_per_element(),
            r,
        )?;
        Ok(Grid {
            backing,
            width: r.width as usize,
            height: (),
            layout: self.layout,
        })
    }
    /// Borrow exclusive consecutive rows.
    #[inline]
    pub fn sub_rows_mut(
        &mut self,
        y: u32,
        h: u32,
    ) -> Result<Grid<SliceMut<'_>, L>, At<BufferError>> {
        self.crop_mut(PixelRect::new(0, y, self.width(), h))
    }
    /// Consume into exclusive consecutive rows.
    #[inline]
    pub fn into_sub_rows(self, y: u32, h: u32) -> Result<Self, At<BufferError>> {
        let width = self.width();
        self.into_crop(PixelRect::new(0, y, width, h))
    }
}
#[inline(never)]
fn raw_slice_mut_crop(
    b: SliceMut<'_>,
    size: (u32, u32),
    bpe: usize,
    r: PixelRect,
) -> Result<SliceMut<'_>, At<BufferError>> {
    raw_check_crop(size, r)?;
    let start = raw_offset(b.stride_bytes, r.x, r.y, bpe)?;
    let len =
        required_bytes(r.height, b.stride_bytes, raw_row_bytes(r.width, bpe)?).map_err(err_at)?;
    Ok(SliceMut {
        data: &mut b.data[start..start + len],
        stride_bytes: b.stride_bytes,
    })
}
impl<L: LayoutSpec> Grid<BandedOwned, L> {
    /// Consume into a crop of resident parent bands without copying pixels.
    #[inline]
    pub fn into_crop(mut self, r: PixelRect) -> Result<Self, At<BufferError>> {
        let size = self.size();
        raw_crop_banded_owned(&mut self.backing, size, r)?;
        self.width = r.width as usize;
        self.height = r.height;
        Ok(self)
    }
}
#[inline(never)]
fn raw_crop_banded_owned(
    b: &mut BandedOwned,
    size: (u32, u32),
    r: PixelRect,
) -> Result<(), At<BufferError>> {
    raw_check_crop(size, r)?;
    b.rect = PixelRect::new(
        b.rect
            .x
            .checked_add(r.x)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
        b.rect
            .y
            .checked_add(r.y)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
        r.width,
        r.height,
    );
    Ok(())
}
impl<L: LayoutSpec> Grid<AnyOwned, L> {
    /// Fallibly clone physical topology and per-band evidence.
    #[inline]
    pub fn try_clone(&self) -> Result<Self, At<BufferError>> {
        Ok(Grid {
            backing: raw_clone_any_owned(&self.backing)?,
            width: self.width,
            height: self.height,
            layout: self.layout,
        })
    }
    /// Consume into a resident crop without copying pixels.
    #[inline]
    pub fn into_crop(mut self, r: PixelRect) -> Result<Self, At<BufferError>> {
        let size = self.size();
        let bpe = self.bytes_per_element();
        raw_crop_any_owned(&mut self.backing, size, bpe, r)?;
        self.width = r.width as usize;
        self.height = r.height;
        Ok(self)
    }
}
#[inline(never)]
fn raw_clone_any_owned(b: &AnyOwned) -> Result<AnyOwned, At<BufferError>> {
    Ok(match b {
        AnyOwned::Contig(b) => AnyOwned::Contig(raw_clone_owned(b)?),
        AnyOwned::Banded(b) => AnyOwned::Banded(raw_clone_banded(b)?),
    })
}
#[inline(never)]
fn raw_crop_any_owned(
    b: &mut AnyOwned,
    size: (u32, u32),
    bpe: usize,
    r: PixelRect,
) -> Result<(), At<BufferError>> {
    match b {
        AnyOwned::Contig(b) => raw_crop_owned(b, size, bpe, r),
        AnyOwned::Banded(b) => raw_crop_banded_owned(b, size, r),
    }
}

#[inline(never)]
fn raw_owned_code_plane_mut(
    b: &mut Owned,
    size: (u32, u32),
    layout: SampleLayout,
    component: usize,
) -> Result<crate::CodePlaneMut<'_>, At<BufferError>> {
    raw_make_owned_mut(b, size, layout.bytes_per_pixel())?;
    raw_code_plane_mut(
        &mut crate::ByteStorageMut::as_bytes_mut(&mut b.slab)[b.byte_offset..],
        b.stride_bytes,
        size,
        layout,
        component,
    )
    .map_err(|_| err_at(BufferError::IncompatibleLayout))
}

impl<'a> Grid<AnyRef<'a>, SampleLayout> {
    /// Narrow one contiguous physical fragment to a typed grid, including raw data.
    /// Cross-band rectangles refuse; use resident strips for those inputs.
    #[inline]
    pub fn try_typed_grid<P: PixelElement>(&self) -> Result<TypedGridView<'a, P>, At<BufferError>> {
        let (data, stride, rows) = raw_fragment(
            self.raw_borrowed(),
            self.size(),
            self.bytes_per_element(),
            0,
        );
        if rows != self.height() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        Grid::<Slice<'a>, SampleLayout>::new(
            data,
            self.width(),
            self.height(),
            stride,
            self.layout,
        )?
        .try_typed()
    }
}

#[inline(never)]
fn raw_check_stride(stride: usize, height: u32, unit: usize) -> Result<(), At<BufferError>> {
    if height > 1 && (unit == 0 || stride % unit != 0) {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    Ok(())
}
#[inline(never)]
fn raw_check_element_stride(
    raw: RawBackingRef<'_>,
    height: u32,
    unit: usize,
) -> Result<(), At<BufferError>> {
    match raw {
        RawBackingRef::Slice { stride, .. } => raw_check_stride(stride, height, unit),
        RawBackingRef::Banded(b) => {
            for band in b.bands {
                raw_check_stride(band.storage.stride_bytes, height, unit)?;
            }
            Ok(())
        }
    }
}
#[cfg(feature = "imgref")]
impl<'a, P: PixelElement> Grid<Slice<'a>, Typed<P>> {
    /// Borrow typed imgref pixels without attaching color metadata.
    #[inline]
    pub fn from_imgref(img: imgref::ImgRef<'a, P>) -> Result<Self, At<BufferError>> {
        let (w, h, stride) = raw_imgref_grid_geometry(
            img.width(),
            img.height(),
            img.stride(),
            core::mem::size_of::<P>(),
        )?;
        Self::new(
            bytemuck::cast_slice(img.buf()),
            w,
            h,
            stride,
            Typed(PhantomData),
        )
    }
    /// Export the proven whole-pixel stride without conversion or allocation.
    #[inline]
    pub fn as_imgref(&self) -> imgref::ImgRef<'a, P> {
        let stride = if self.backing.stride_bytes % core::mem::size_of::<P>() == 0 {
            self.backing.stride_bytes / core::mem::size_of::<P>()
        } else {
            self.width // Only one-row grids may have a non-pixel byte pitch.
        };
        imgref::ImgRef::new_stride(
            bytemuck::cast_slice(self.backing.data),
            self.width,
            self.height() as usize,
            stride,
        )
    }
}
#[cfg(feature = "imgref")]
impl<'a, P: PixelElement> Grid<SliceMut<'a>, Typed<P>> {
    /// Borrow mutable imgref pixels with an explicit physical typed proof.
    #[inline]
    pub fn from_imgref_mut(img: imgref::ImgRefMut<'a, P>) -> Result<Self, At<BufferError>> {
        let (w, h, stride) = raw_imgref_grid_geometry(
            img.width(),
            img.height(),
            img.stride(),
            core::mem::size_of::<P>(),
        )?;
        Self::new(
            bytemuck::cast_slice_mut(img.into_buf()),
            w,
            h,
            stride,
            Typed(PhantomData),
        )
    }
    /// Export the proven whole-pixel stride with an exclusive borrow.
    #[inline]
    pub fn as_imgref_mut(&mut self) -> imgref::ImgRefMut<'_, P> {
        let w = self.width;
        let h = self.height() as usize;
        let stride = if self.backing.stride_bytes % core::mem::size_of::<P>() == 0 {
            self.backing.stride_bytes / core::mem::size_of::<P>()
        } else {
            w // Only one-row grids may have a non-pixel byte pitch.
        };
        imgref::ImgRefMut::new_stride(bytemuck::cast_slice_mut(self.backing.data), w, h, stride)
    }
}
#[cfg(feature = "imgref")]
impl<P: PixelElement> Grid<Owned, Typed<P>> {
    /// Adopt imgref storage, preserving stride, spare capacity and sample allocation.
    #[inline]
    pub fn from_imgvec(img: imgref::ImgVec<P>) -> Result<Self, At<BufferError>> {
        let (w, h, stride) = raw_imgref_grid_geometry(
            img.width(),
            img.height(),
            img.stride(),
            core::mem::size_of::<P>(),
        )?;
        let slab = Slab::adopt_vec(img.into_buf(), core::mem::align_of::<P>())
            .map_err(|_| err_at(BufferError::IncompatibleLayout))?;
        Self::from_slab(slab, 0, w, h, stride, Typed(PhantomData))
    }
}
#[cfg(feature = "imgref")]
#[inline(never)]
fn raw_imgref_grid_geometry(
    w: usize,
    h: usize,
    stride: usize,
    bpp: usize,
) -> Result<(u32, u32, usize), At<BufferError>> {
    let w = u32::try_from(w).map_err(|_| err_at(BufferError::InvalidDimensions))?;
    let h = u32::try_from(h).map_err(|_| err_at(BufferError::InvalidDimensions))?;
    let stride = stride
        .checked_mul(bpp)
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    Ok((w, h, stride))
}
