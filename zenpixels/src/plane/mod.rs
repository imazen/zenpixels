//! Concrete, covariant single-plane carriers (`PlaneBuf`, `PlaneView<'a>`, `PlaneViewMut<'a>`),
//! infallible band views (`PlaneBandView<'a>`, `PlaneBandViewMut<'a>`), and unified 32-byte
//! typed kernel grids ([`TypedGridView<'a, T>`], [`TypedGridViewMut<'a, T>`], [`TypedGridBuf<T>`]).
//!
//! Unifies physical 2D grids and component planes (Y, Cb, Cr, CbCr, R, G, B, A, Depth, Matte)
//! with intrinsic band support, scanline-first `.rows()` / `.rows_mut()`, `.bands()` / `.bands_mut()`,
//! and symmetric 4-arg tight `from_samples(samples, width, height, format)` constructors.

mod typed;

pub use typed::{
    PixelElement, TypedGridBuf, TypedGridView, TypedGridViewMut, TypedRows, TypedRowsMut,
};

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::iter::FusedIterator;
use core::num::NonZeroU32;
use whereat::At;

use crate::bands::{BandSizing, BufBacking, OwnedBand, Rows, RowsMut, ViewBacking, ViewMutBacking};
use crate::layout::{BitPacking, PixelRect, PlaneFormat, RowAlign, SampleStride};
use crate::pixel_ops::{
    BufferError, carve_aligned_bytes, err_at, required_bytes, validate_strided_geometry,
};
use crate::sample::{CodePlane, CodePlaneError, CodePlaneMut, SampleEncoding};
use crate::storage::{
    BufferPool, ByteStorage, ByteStorageMut, PixelStorage, SharedAlignedSlab, StorageSample,
};

/// Compute `width * format.bytes_per_element()` safely.
#[inline]
pub(crate) fn plane_row_bytes(width: u32, format: PlaneFormat) -> Result<usize, At<BufferError>> {
    (width as usize)
        .checked_mul(format.bytes_per_element())
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))
}

/// Compute aligned row stride for a plane.
pub(crate) fn plane_aligned_stride(
    width: u32,
    format: PlaneFormat,
    align: RowAlign,
) -> Result<(usize, usize), At<BufferError>> {
    let bpe = format.bytes_per_element();
    let sample_bytes = format.sample().byte_size();
    let min_align = format.sample().min_alignment();
    let row_bytes = plane_row_bytes(width, format)?;
    match align {
        RowAlign::Tight => Ok((row_bytes, min_align)),
        RowAlign::Cache64 => {
            let step = sample_bytes.max(64);
            let mut s = row_bytes
                .checked_next_multiple_of(step)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            if s % 4096 == 0 {
                s = s
                    .checked_add(step)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            }
            Ok((s, 64))
        }
        RowAlign::PixelCache64 => {
            let step = lcm(bpe.max(1), 64);
            let mut s = row_bytes
                .checked_next_multiple_of(step)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            if s % 4096 == 0 {
                s = s
                    .checked_add(step)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            }
            Ok((s, 64))
        }
        RowAlign::Samples(n) => {
            let step = usize::from(n)
                .max(1)
                .checked_mul(sample_bytes)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            let s = row_bytes
                .checked_next_multiple_of(step)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            Ok((s, min_align))
        }
    }
}

/// Validate plane dimensions & format and compute `(stride_bytes, alloc_align, total_bytes)`.
pub(crate) fn plane_carve_layout(
    width: u32,
    height: u32,
    align: RowAlign,
    format: PlaneFormat,
) -> Result<(usize, usize, usize), At<BufferError>> {
    format.validate().map_err(|e| err_at(e.into()))?;
    let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
        return Err(err_at(BufferError::InvalidDimensions));
    };
    let (stride, alloc_align) = plane_aligned_stride(w.get(), format, align)?;
    let row_bytes = plane_row_bytes(w.get(), format)?;
    let total = match align {
        RowAlign::Cache64 | RowAlign::PixelCache64 => stride
            .checked_mul(h.get() as usize)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
        _ => required_bytes(h.get(), stride, row_bytes).map_err(err_at)?,
    };
    Ok((stride, alloc_align, total))
}

pub(crate) const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

pub(crate) const fn lcm(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        0
    } else {
        (a / gcd(a, b)) * b
    }
}

/// Guaranteed single contiguous strided band of a [`PlaneBuf`] / [`PlaneView<'a>`].
///
/// Always single-slab: [`Self::as_bytes`] and [`Self::stride_bytes`] are infallible.
#[derive(Clone, Copy, Debug)]
pub struct PlaneBandView<'a> {
    data: &'a [u8],
    stride_bytes: usize,
    start_y: u32,
    width: u32,
    height: u32,
    format: PlaneFormat,
}

impl<'a> PlaneBandView<'a> {
    /// Global starting row within the parent plane.
    #[inline]
    #[must_use]
    pub const fn start_y(self) -> u32 {
        self.start_y
    }

    /// Active plane width in elements.
    #[inline]
    #[must_use]
    pub const fn width(self) -> u32 {
        self.width
    }

    /// Row count of this band.
    #[inline]
    #[must_use]
    pub const fn height(self) -> u32 {
        self.height
    }

    /// `(width, height)`.
    #[inline]
    #[must_use]
    pub const fn size(self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Plane physical format.
    #[inline]
    #[must_use]
    pub const fn format(self) -> PlaneFormat {
        self.format
    }

    /// Active bytes in one row.
    #[inline]
    #[must_use]
    pub const fn row_bytes(self) -> usize {
        (self.width as usize) * self.format.bytes_per_element()
    }

    /// Infallible byte distance between consecutive rows of this slab.
    #[inline]
    #[must_use]
    pub const fn stride_bytes(self) -> usize {
        self.stride_bytes
    }

    /// Infallible trimmed contiguous strided bytes of this slab.
    #[inline]
    #[must_use]
    pub const fn as_bytes(self) -> &'a [u8] {
        self.data
    }

    /// Alias for [`Self::as_bytes`].
    #[inline]
    #[must_use]
    pub const fn data(self) -> &'a [u8] {
        self.data
    }

    /// Immutable active bytes of row `y` (0-based within this band).
    #[inline]
    #[must_use]
    pub fn row(self, y: u32) -> &'a [u8] {
        assert!(y < self.height, "row index {y} out of bounds");
        let start = (y as usize) * self.stride_bytes;
        &self.data[start..start + self.row_bytes()]
    }

    /// Iterate active `&'a [u8]` rows of this band (trailing stride padding stripped).
    #[inline]
    #[must_use]
    pub fn rows(self) -> Rows<'a> {
        Rows::new(
            ViewBacking::Single {
                data: self.data,
                stride_bytes: self.stride_bytes,
            },
            self.height,
            self.row_bytes(),
        )
    }

    /// View this single-slab band as a [`PlaneView<'a>`].
    #[inline]
    #[must_use]
    pub const fn as_plane_view(self) -> PlaneView<'a> {
        PlaneView {
            backing: ViewBacking::Single {
                data: self.data,
                stride_bytes: self.stride_bytes,
            },
            width: self.width,
            height: self.height,
            format: self.format,
        }
    }

    /// Narrow to a 32-byte `Copy` [`TypedGridView<'a, S>`] for full-width scalar samples.
    pub fn try_sample_grid<S: StorageSample>(
        self,
    ) -> Result<TypedGridView<'a, S>, At<BufferError>> {
        if self.format.sample() != S::SAMPLE_TYPE || !self.format.packing().is_full() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let width_elems = self
            .width
            .checked_mul(u32::from(self.format.components()))
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        TypedGridView::from_checked_bytes(self.data, width_elems, self.height, self.stride_bytes)
    }

    /// Narrow to a 32-byte `Copy` [`TypedGridView<'a, S>`] exposing raw native storage words
    /// (including `U10_LSB`, `U12_LSB`, and `P010`).
    pub fn try_raw_word_grid<S: StorageSample>(
        self,
    ) -> Result<TypedGridView<'a, S>, At<BufferError>> {
        if self.format.sample() != S::SAMPLE_TYPE || self.format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let width_elems = self
            .width
            .checked_mul(u32::from(self.format.components()))
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        TypedGridView::from_checked_bytes(self.data, width_elems, self.height, self.stride_bytes)
    }
}

/// Guaranteed single contiguous mutable strided band of a [`PlaneBuf`] / [`PlaneViewMut<'a>`].
#[derive(Debug)]
pub struct PlaneBandViewMut<'a> {
    data: &'a mut [u8],
    stride_bytes: usize,
    start_y: u32,
    width: u32,
    height: u32,
    format: PlaneFormat,
}

impl<'a> PlaneBandViewMut<'a> {
    /// Global starting row within the parent plane.
    #[inline]
    #[must_use]
    pub const fn start_y(&self) -> u32 {
        self.start_y
    }

    /// Active plane width.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Band row count.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Plane physical format.
    #[inline]
    #[must_use]
    pub const fn format(&self) -> PlaneFormat {
        self.format
    }

    /// Active bytes per row.
    #[inline]
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        (self.width as usize) * self.format.bytes_per_element()
    }

    /// Infallible byte stride of this slab.
    #[inline]
    #[must_use]
    pub const fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    /// Immutable trimmed bytes of this slab.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.data
    }

    /// Mutable trimmed bytes of this slab.
    #[inline]
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.data
    }

    /// Borrow as an immutable [`PlaneBandView<'_>`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> PlaneBandView<'_> {
        PlaneBandView {
            data: self.data,
            stride_bytes: self.stride_bytes,
            start_y: self.start_y,
            width: self.width,
            height: self.height,
            format: self.format,
        }
    }

    /// Mutable active bytes of row `y` (0-based within this band).
    #[inline]
    #[must_use]
    pub fn row_mut(&mut self, y: u32) -> &mut [u8] {
        assert!(y < self.height, "row index {y} out of bounds");
        let start = (y as usize) * self.stride_bytes;
        let rb = self.row_bytes();
        &mut self.data[start..start + rb]
    }

    /// Iterate disjoint mutable `&mut [u8]` rows of this band.
    #[inline]
    pub fn rows_mut(&mut self) -> RowsMut<'_> {
        let rb = self.row_bytes();
        RowsMut::new(
            ViewMutBacking::Single {
                data: self.data,
                stride_bytes: self.stride_bytes,
            },
            self.height,
            rb,
        )
    }
}

/// Iterator over [`PlaneBandView<'a>`] slabs of a [`PlaneView<'a>`] or [`PlaneBuf`].
#[derive(Clone, Debug)]
pub struct PlaneBands<'a> {
    backing: ViewBacking<'a>,
    width: u32,
    height: u32,
    format: PlaneFormat,
    next_idx: usize,
    end_idx: usize,
}

impl<'a> Iterator for PlaneBands<'a> {
    type Item = PlaneBandView<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let rb = (self.width as usize) * self.format.bytes_per_element();
        while self.next_idx < self.end_idx {
            let idx = self.next_idx;
            self.next_idx += 1;
            if let Some((start_y, bh, data, stride_bytes)) =
                self.backing.band_slice(idx, self.height, rb)
            {
                return Some(PlaneBandView {
                    data,
                    stride_bytes,
                    start_y,
                    width: self.width,
                    height: bh,
                    format: self.format,
                });
            }
        }
        None
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.end_idx.saturating_sub(self.next_idx);
        (n, Some(n))
    }
}

impl ExactSizeIterator for PlaneBands<'_> {}
impl FusedIterator for PlaneBands<'_> {}

/// Iterator over mutable [`PlaneBandViewMut<'a>`] slabs of a [`PlaneViewMut<'a>`] or [`PlaneBuf`].
#[derive(Debug)]
pub struct PlaneBandsMut<'a> {
    single: Option<(&'a mut [u8], usize)>,
    bands: &'a mut [OwnedBand],
    crop_x_bytes: usize,
    base_y: u32,
    end_y: u32,
    width: u32,
    height: u32,
    format: PlaneFormat,
}

impl<'a> Iterator for PlaneBandsMut<'a> {
    type Item = PlaneBandViewMut<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some((data, stride_bytes)) = self.single.take() {
            return Some(PlaneBandViewMut {
                data,
                stride_bytes,
                start_y: 0,
                width: self.width,
                height: self.height,
                format: self.format,
            });
        }
        let rb = (self.width as usize) * self.format.bytes_per_element();
        loop {
            let slice = core::mem::take(&mut self.bands);
            let (first, tail) = slice.split_first_mut()?;
            self.bands = tail;
            let b_start = first.start_y.max(self.base_y);
            let b_end = (first.start_y + first.height).min(self.end_y);
            if b_end <= b_start {
                continue;
            }
            let local_y = b_start - first.start_y;
            let rows = b_end - b_start;
            let stride = first.stride_bytes;
            let data = first.slice_mut_for_crop(self.crop_x_bytes, local_y, rows, rb);
            return Some(PlaneBandViewMut {
                data,
                stride_bytes: stride,
                start_y: b_start - self.base_y,
                width: self.width,
                height: rows,
                format: self.format,
            });
        }
    }
}

impl FusedIterator for PlaneBandsMut<'_> {}

/// Concrete, `Copy`, covariant borrowed view of a single 2D component or numerical plane
/// (single-slab or intrinsically banded).
#[derive(Clone, Copy, Debug)]
pub struct PlaneView<'a> {
    backing: ViewBacking<'a>,
    width: u32,
    height: u32,
    format: PlaneFormat,
}

impl<'a> PlaneView<'a> {
    /// Borrow strided bytes as a validated single-slab [`PlaneView<'a>`].
    pub fn new(
        data: &'a [u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        let (w, h, _, req) = validate_strided_geometry(
            data.len(),
            data.as_ptr(),
            width,
            height,
            stride_bytes,
            format.bytes_per_element(),
            format.sample().min_alignment(),
        )?;
        Ok(Self {
            backing: ViewBacking::Single {
                data: &data[..req],
                stride_bytes,
            },
            width: w.get(),
            height: h.get(),
            format,
        })
    }

    /// Borrow tightly packed bytes (`stride = width * format.bytes_per_element()`).
    #[inline]
    pub fn from_bytes(
        data: &'a [u8],
        width: u32,
        height: u32,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        let stride = plane_row_bytes(width, format)?;
        Self::new(data, width, height, stride, format)
    }

    /// Borrow tightly packed scalar samples (`stride_samples = width * format.components()`).
    ///
    /// Prevents 2× pitch bugs on interleaved chroma (`CbCr` / `CrCb` / `P010`) by deriving
    /// tight pitch directly from `format.components()`.
    #[inline]
    pub fn from_samples<S: StorageSample>(
        samples: &'a [S],
        width: u32,
        height: u32,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        if format.sample() != S::SAMPLE_TYPE || format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let tight_samples = (width as usize)
            .checked_mul(usize::from(format.components()))
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::from_samples_strided(samples, width, height, SampleStride(tight_samples), format)
    }

    /// Borrow strided scalar samples with explicit [`SampleStride`] (measured in scalar elements).
    pub fn from_samples_strided<S: StorageSample>(
        samples: &'a [S],
        width: u32,
        height: u32,
        stride: SampleStride,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        if format.sample() != S::SAMPLE_TYPE || format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let stride_bytes = stride
            .0
            .checked_mul(core::mem::size_of::<S>())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::new(
            bytemuck::cast_slice(samples),
            width,
            height,
            stride_bytes,
            format,
        )
    }

    /// Active width in plane elements (`const fn`).
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Active height in rows (`const fn`).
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

    /// Plane physical format (`const fn`).
    #[inline]
    #[must_use]
    pub const fn format(&self) -> PlaneFormat {
        self.format
    }

    /// Active bytes per row.
    #[inline]
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        (self.width as usize) * self.format.bytes_per_element()
    }

    /// Number of contiguous horizontal bands backing this view (`1` for single-slab planes).
    #[inline]
    #[must_use]
    pub const fn band_count(&self) -> usize {
        self.backing.band_count()
    }

    /// Whether this view spans more than one horizontal band slab.
    #[inline]
    #[must_use]
    pub const fn is_banded(&self) -> bool {
        self.backing.band_count() > 1
    }

    /// Tight (unpadded) active byte footprint (`row_bytes() * height()`).
    #[inline]
    #[must_use]
    pub const fn tight_byte_len(&self) -> usize {
        self.row_bytes() * (self.height as usize)
    }

    /// Borrow `(data, stride_bytes)` when backed by a single contiguous slab (`band_count() == 1`).
    #[inline]
    #[must_use]
    pub fn as_strided(&self) -> Option<(&'a [u8], usize)> {
        self.backing.as_strided()
    }

    /// Borrow contiguous bytes zero-copy if tightly packed single-slab, or fallibly gather active
    /// rows into a tight `Vec<u8>`.
    pub fn to_contiguous_bytes(&self) -> Result<Cow<'a, [u8]>, At<BufferError>> {
        let rb = self.row_bytes();
        if let Some((bytes, stride)) = self.as_strided() {
            if stride == rb {
                return Ok(Cow::Borrowed(bytes));
            }
        }
        let total = (self.height as usize)
            .checked_mul(rb)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let mut out = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|_| err_at(BufferError::AllocationFailed))?;
        for row in self.rows() {
            out.extend_from_slice(row);
        }
        Ok(Cow::Owned(out))
    }

    /// Borrow `(bytes, stride_bytes)` zero-copy when single-slab (`as_strided()`), or fallibly pack
    /// active rows into a tight `Vec<u8>` with `stride_bytes = row_bytes()`.
    pub fn to_strided_bytes(&self) -> Result<(Cow<'a, [u8]>, usize), At<BufferError>> {
        if let Some((bytes, stride)) = self.as_strided() {
            return Ok((Cow::Borrowed(bytes), stride));
        }
        let packed = self.to_contiguous_bytes()?;
        Ok((packed, self.row_bytes()))
    }

    /// Borrow `(samples, stride_samples)` zero-copy when single-slab, pointer-aligned to
    /// `align_of::<S>()`, and `stride_bytes % size_of::<S>() == 0`.
    ///
    /// Returns `Err(BufferError::IncompatibleLayout)` when `self.format().sample() != S::SAMPLE_TYPE`
    /// or `self.format().packing().is_packed_word()`. Returns `Ok(None)` when banded, unaligned, or
    /// odd-byte-strided.
    pub fn as_strided_samples<S: StorageSample>(
        &self,
    ) -> Result<Option<(&'a [S], usize)>, At<BufferError>> {
        if self.format.sample() != S::SAMPLE_TYPE || self.format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let elem_bytes = core::mem::size_of::<S>();
        if let Some((bytes, stride_bytes)) = self.as_strided() {
            if stride_bytes % elem_bytes == 0 {
                if let Ok(samples) = bytemuck::try_cast_slice::<u8, S>(bytes) {
                    return Ok(Some((samples, stride_bytes / elem_bytes)));
                }
            }
        }
        Ok(None)
    }

    /// Borrow `(samples, stride_samples)` zero-copy via [`Self::as_strided_samples`], or fallibly
    /// pack active rows into a tightly packed `Vec<S>` with `stride_samples = width * components`.
    ///
    /// Returns `Err(BufferError::IncompatibleLayout)` when `self.format().sample() != S::SAMPLE_TYPE`
    /// or `self.format().packing().is_packed_word()`.
    pub fn to_strided_samples<S: StorageSample>(
        &self,
    ) -> Result<(Cow<'a, [S]>, usize), At<BufferError>> {
        if let Some(borrowed) = self.as_strided_samples::<S>()? {
            return Ok((Cow::Borrowed(borrowed.0), borrowed.1));
        }
        let row_samples = (self.width as usize)
            .checked_mul(self.format.components() as usize)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let total_samples = row_samples
            .checked_mul(self.height as usize)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let mut out = Vec::new();
        out.try_reserve_exact(total_samples)
            .map_err(|_| err_at(BufferError::AllocationFailed))?;
        out.resize(total_samples, S::zeroed());
        let rb = self.row_bytes();
        let out_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
        for (y, row) in self.rows().enumerate() {
            let off = y * rb;
            out_bytes[off..off + rb].copy_from_slice(row);
        }
        Ok((Cow::Owned(out), row_samples))
    }

    /// Compare active plane bytes across strides and bands (never inspects stride padding).
    ///
    /// Returns `true` iff `self` and `other` have identical dimensions, [`PlaneFormat`], and
    /// active row bytes (`0..row_bytes()`).
    #[must_use]
    pub fn plane_eq(&self, other: &PlaneView<'_>) -> bool {
        if self.width != other.width || self.height != other.height || self.format != other.format {
            return false;
        }
        let rb = self.row_bytes();
        if let Some((a, sa)) = self.as_strided() {
            if sa == rb {
                if let Some((b, sb)) = other.as_strided() {
                    if sb == rb {
                        return a == b;
                    }
                }
            }
        }
        for (a, b) in self.rows().zip(other.rows()) {
            if a != b {
                return false;
            }
        }
        true
    }

    /// Compare active plane bytes row-by-row against a tightly packed `expected` byte slice
    /// (never inspects stride padding).
    #[must_use]
    pub fn tight_bytes_eq(&self, expected: &[u8]) -> bool {
        if expected.len() != self.tight_byte_len() {
            return false;
        }
        let rb = self.row_bytes();
        if let Some((bytes, stride)) = self.as_strided() {
            if stride == rb {
                return bytes == expected;
            }
        }
        for (y, row) in self.rows().enumerate() {
            let off = y * rb;
            if row != &expected[off..off + rb] {
                return false;
            }
        }
        true
    }

    /// Iterate contiguous [`PlaneBandView<'a>`] slabs (`1` item for single-slab, `N` for banded).
    #[inline]
    #[must_use]
    pub fn bands(&self) -> PlaneBands<'a> {
        PlaneBands {
            backing: self.backing,
            width: self.width,
            height: self.height,
            format: self.format,
            next_idx: 0,
            end_idx: self.backing.band_count(),
        }
    }

    /// Iterate active `&'a [u8]` scanlines across all bands (trailing stride padding stripped).
    #[inline]
    #[must_use]
    pub fn rows(&self) -> Rows<'a> {
        Rows::new(self.backing, self.height, self.row_bytes())
    }

    /// Active bytes of row `y` with `'a` lifetime.
    #[inline]
    #[must_use]
    pub fn row(&self, y: u32) -> &'a [u8] {
        self.backing.row(y, self.height, self.row_bytes())
    }

    /// Checked typed sample slice for row `y` with `'a` lifetime (accepts full-range and
    /// word-aligned sub-byte-depth planes such as `U10_LSB`, `U12_LSB`, `P010`; rejects packed words).
    pub fn row_as<S: StorageSample>(&self, y: u32) -> Result<&'a [S], At<BufferError>> {
        if self.format.sample() != S::SAMPLE_TYPE || self.format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        bytemuck::try_cast_slice(self.row(y)).map_err(|_| err_at(BufferError::AlignmentViolation))
    }

    /// Checked native raw storage words for row `y` (including `U10_LSB`, `U12_LSB`, `P010`).
    pub fn row_raw_words<S: StorageSample>(&self, y: u32) -> Result<&'a [S], At<BufferError>> {
        if self.format.sample() != S::SAMPLE_TYPE || self.format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        bytemuck::try_cast_slice(self.row(y)).map_err(|_| err_at(BufferError::AlignmentViolation))
    }

    /// Zero-copy rectangular crop (0 heap allocations on single-slab and banded views).
    pub fn crop(&self, rect: PixelRect) -> Result<PlaneView<'a>, At<BufferError>> {
        if rect.width == 0 || rect.height == 0 {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        let end_x = rect
            .x
            .checked_add(rect.width)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
        let end_y = rect
            .y
            .checked_add(rect.height)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
        if end_x > self.width || end_y > self.height {
            return Err(err_at(BufferError::OutOfBounds));
        }
        let bpe = self.format.bytes_per_element();
        let x_bytes = (rect.x as usize) * bpe;
        let new_rb = (rect.width as usize) * bpe;
        Ok(PlaneView {
            backing: self.backing.crop(x_bytes, rect.y, rect.height, new_rb),
            width: rect.width,
            height: rect.height,
            format: self.format,
        })
    }

    /// Zero-copy horizontal strip slice (`start_y..start_y + row_count`).
    #[inline]
    pub fn sub_rows(&self, start_y: u32, row_count: u32) -> Result<PlaneView<'a>, At<BufferError>> {
        self.crop(PixelRect::new(0, start_y, self.width, row_count))
    }

    /// Narrow single-slab plane to a 32-byte `Copy` [`TypedGridView<'a, S>`] for full-width scalars.
    pub fn try_sample_grid<S: StorageSample>(
        &self,
    ) -> Result<TypedGridView<'a, S>, At<BufferError>> {
        let Some((data, stride)) = self.as_strided() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        PlaneBandView {
            data,
            stride_bytes: stride,
            start_y: 0,
            width: self.width,
            height: self.height,
            format: self.format,
        }
        .try_sample_grid()
    }

    /// Narrow single-slab plane to a 32-byte `Copy` [`TypedGridView<'a, S>`] for raw storage words.
    pub fn try_raw_word_grid<S: StorageSample>(
        &self,
    ) -> Result<TypedGridView<'a, S>, At<BufferError>> {
        let Some((data, stride)) = self.as_strided() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        PlaneBandView {
            data,
            stride_bytes: stride,
            start_y: 0,
            width: self.width,
            height: self.height,
            format: self.format,
        }
        .try_raw_word_grid()
    }

    /// Narrow single-slab plane to a 32-byte `Copy` [`TypedGridView<'a, P>`] for a pixel element `P`.
    pub fn try_typed_grid<P: PixelElement>(&self) -> Result<TypedGridView<'a, P>, At<BufferError>> {
        let Some((data, stride)) = self.as_strided() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        if !self.format.packing().is_full()
            || core::mem::size_of::<P>() != self.format.bytes_per_element()
        {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        TypedGridView::from_checked_bytes(data, self.width, self.height, stride)
    }

    /// Borrow one component as an integer [`CodePlane<'a>`] using `encoding`.
    #[inline]
    pub fn as_code_plane_with(
        self,
        component_index: usize,
        encoding: SampleEncoding,
    ) -> Result<CodePlane<'a>, CodePlaneError> {
        CodePlane::from_plane_view(self, component_index, encoding)
    }

    /// Borrow single-component integer [`CodePlane<'a>`] inferring [`SampleEncoding`] from `format`.
    pub fn as_code_plane(self, component_index: usize) -> Result<CodePlane<'a>, CodePlaneError> {
        let sample = self.format.sample();
        let storage_bits = sample.bits();
        let (code_bits, bit_shift) = match self.format.packing() {
            BitPacking::Full => (storage_bits, 0),
            BitPacking::Lsb { bits } => (bits.get(), 0),
            BitPacking::Msb { bits } => (bits.get(), storage_bits.saturating_sub(bits.get())),
            BitPacking::Shifted { bits, shift } => (bits.get(), shift.get()),
            _ => return Err(CodePlaneError::StorageMismatch),
        };
        let enc = SampleEncoding::new(sample, code_bits, bit_shift)
            .map_err(|_| CodePlaneError::StorageMismatch)?;
        CodePlane::from_plane_view(self, component_index, enc)
    }

    /// Copy into a newly allocated tightly packed [`PlaneBuf`].
    pub fn to_tight_buf(&self) -> Result<PlaneBuf, At<BufferError>> {
        let rb = self.row_bytes();
        let total = (self.height as usize)
            .checked_mul(rb)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let slab =
            PixelStorage::from_rows(self.format.sample().min_alignment(), total, self.rows())
                .map_err(|e| err_at(e.into()))?;
        Ok(PlaneBuf {
            backing: BufBacking::Single {
                slab,
                byte_offset: 0,
                stride_bytes: rb,
            },
            width: self.width,
            height: self.height,
            format: self.format,
        })
    }
}

/// Exclusive mutable borrowed view of a single 2D component or numerical plane.
#[derive(Debug)]
pub struct PlaneViewMut<'a> {
    backing: ViewMutBacking<'a>,
    width: u32,
    height: u32,
    format: PlaneFormat,
}

impl<'a> PlaneViewMut<'a> {
    /// Borrow mutable strided bytes as a validated single-slab [`PlaneViewMut<'a>`].
    pub fn new(
        data: &'a mut [u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        let (w, h, _, req) = validate_strided_geometry(
            data.len(),
            data.as_ptr(),
            width,
            height,
            stride_bytes,
            format.bytes_per_element(),
            format.sample().min_alignment(),
        )?;
        Ok(Self {
            backing: ViewMutBacking::Single {
                data: &mut data[..req],
                stride_bytes,
            },
            width: w.get(),
            height: h.get(),
            format,
        })
    }

    /// Borrow tightly packed mutable bytes.
    #[inline]
    pub fn from_bytes(
        data: &'a mut [u8],
        width: u32,
        height: u32,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        let stride = plane_row_bytes(width, format)?;
        Self::new(data, width, height, stride, format)
    }

    /// Bump-carve an aligned [`PlaneViewMut<'a>`] out of a reusable scratch byte slice,
    /// returning `(view, remaining_tail)` with zero heap allocations.
    pub fn carve_from_bytes(
        scratch: &'a mut [u8],
        width: u32,
        height: u32,
        align: RowAlign,
        format: PlaneFormat,
    ) -> Result<(Self, &'a mut [u8]), At<BufferError>> {
        let (stride, alloc_align, total) = plane_carve_layout(width, height, align, format)?;
        let (used, tail) = carve_aligned_bytes(scratch, alloc_align, total)?;
        let view = Self::new(used, width, height, stride, format)?;
        Ok((view, tail))
    }

    /// Allocate a zeroed [`PlaneViewMut<'a>`] directly inside a Rust 1.100+ bump/frame arena
    /// (`&'a A`, including `!Send`, `!Sync`, non-`'static` arenas such as `bumpalo::Bump`).
    ///
    /// Backing bytes are leaked for lifetime `'a` so the arena reclaims memory in bulk when `'a`
    /// ends. Do not pass a global heap allocator (`&Global`) unless process-lifetime retention is
    /// intentional.
    #[cfg(feature = "allocator-api")]
    #[allow(clippy::incompatible_msrv)] // feature `allocator-api` explicitly requires Rust 1.100+
    pub fn new_leaked_in<A: core::alloc::Allocator>(
        width: u32,
        height: u32,
        align: RowAlign,
        format: PlaneFormat,
        arena: &'a A,
    ) -> Result<Self, At<BufferError>> {
        let (stride, alloc_align, total) = plane_carve_layout(width, height, align, format)?;
        let used = crate::storage::leak_zeroed_bytes_in(total, alloc_align, arena)
            .map_err(|e| err_at(e.into()))?;
        Self::new(used, width, height, stride, format)
    }

    /// Borrow tightly packed mutable scalar samples (`stride = width * format.components()`).
    #[inline]
    pub fn from_samples<S: StorageSample>(
        samples: &'a mut [S],
        width: u32,
        height: u32,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        if format.sample() != S::SAMPLE_TYPE || format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let tight_samples = (width as usize)
            .checked_mul(usize::from(format.components()))
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::from_samples_strided(samples, width, height, SampleStride(tight_samples), format)
    }

    /// Borrow strided mutable scalar samples with explicit [`SampleStride`].
    pub fn from_samples_strided<S: StorageSample>(
        samples: &'a mut [S],
        width: u32,
        height: u32,
        stride: SampleStride,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        if format.sample() != S::SAMPLE_TYPE || format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let stride_bytes = stride
            .0
            .checked_mul(core::mem::size_of::<S>())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::new(
            bytemuck::cast_slice_mut(samples),
            width,
            height,
            stride_bytes,
            format,
        )
    }

    /// Active width.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Active height.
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

    /// Plane format.
    #[inline]
    #[must_use]
    pub const fn format(&self) -> PlaneFormat {
        self.format
    }

    /// Active bytes per row.
    #[inline]
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        (self.width as usize) * self.format.bytes_per_element()
    }

    /// Tight (unpadded) active byte footprint (`row_bytes() * height()`).
    #[inline]
    #[must_use]
    pub const fn tight_byte_len(&self) -> usize {
        self.row_bytes() * (self.height as usize)
    }

    /// Copy active plane bytes from `src` into `self` across strides and bands (zero allocations).
    ///
    /// Requires matching `(width, height)` and [`PlaneFormat`]. Uses a single `copy_from_slice`
    /// when both planes are tightly packed single slabs.
    pub fn copy_from(&mut self, src: PlaneView<'_>) -> Result<(), At<BufferError>> {
        if self.width != src.width() || self.height != src.height() {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        if self.format != src.format() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let rb = self.row_bytes();
        if let Some((src_bytes, src_stride)) = src.as_strided() {
            if src_stride == rb {
                if let Some((dst_bytes, dst_stride)) = self.as_strided_mut() {
                    if dst_stride == rb {
                        dst_bytes.copy_from_slice(src_bytes);
                        return Ok(());
                    }
                }
            }
        }
        for (dst_row, src_row) in self.rows_mut().zip(src.rows()) {
            dst_row.copy_from_slice(src_row);
        }
        Ok(())
    }

    /// Number of horizontal bands.
    #[inline]
    #[must_use]
    pub fn band_count(&self) -> usize {
        self.backing.band_count()
    }

    /// Borrow as an immutable [`PlaneView<'_>`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> PlaneView<'_> {
        PlaneView {
            backing: self.backing.as_view_backing(),
            width: self.width,
            height: self.height,
            format: self.format,
        }
    }

    /// Borrow `(data, stride_bytes)` immutably when single-slab (`band_count() == 1`).
    #[inline]
    #[must_use]
    pub fn as_strided(&self) -> Option<(&[u8], usize)> {
        self.as_view().as_strided()
    }

    /// Borrow `(data, stride_bytes)` mutably when single-slab.
    #[inline]
    pub fn as_strided_mut(&mut self) -> Option<(&mut [u8], usize)> {
        self.backing.as_strided_mut()
    }

    /// Consume and return `(&'a mut [u8], stride_bytes)` when single-slab.
    #[inline]
    pub fn into_strided_mut(self) -> Option<(&'a mut [u8], usize)> {
        self.backing.into_strided_mut()
    }

    /// Immutable active row `y`.
    #[inline]
    #[must_use]
    pub fn row(&self, y: u32) -> &[u8] {
        self.as_view().row(y)
    }

    /// Mutable active row `y`.
    #[inline]
    #[must_use]
    pub fn row_mut(&mut self, y: u32) -> &mut [u8] {
        let rb = self.row_bytes();
        self.backing.row_mut(y, self.height, rb)
    }

    /// Mutable full-width scalar samples of row `y`.
    pub fn row_as_mut<S: StorageSample>(&mut self, y: u32) -> Result<&mut [S], At<BufferError>> {
        if self.format.sample() != S::SAMPLE_TYPE || self.format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        bytemuck::try_cast_slice_mut(self.row_mut(y))
            .map_err(|_| err_at(BufferError::AlignmentViolation))
    }

    /// Mutable raw storage words of row `y` (including `U10_LSB`, `U12_LSB`, `P010`).
    pub fn row_raw_words_mut<S: StorageSample>(
        &mut self,
        y: u32,
    ) -> Result<&mut [S], At<BufferError>> {
        if self.format.sample() != S::SAMPLE_TYPE || self.format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        bytemuck::try_cast_slice_mut(self.row_mut(y))
            .map_err(|_| err_at(BufferError::AlignmentViolation))
    }

    /// Iterate disjoint mutable `&mut [u8]` rows across all bands.
    #[inline]
    pub fn rows_mut(&mut self) -> RowsMut<'_> {
        let rb = self.row_bytes();
        let backing = match &mut self.backing {
            ViewMutBacking::Single { data, stride_bytes } => ViewMutBacking::Single {
                data,
                stride_bytes: *stride_bytes,
            },
            ViewMutBacking::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => ViewMutBacking::OwnedBands {
                bands,
                crop_x_bytes: *crop_x_bytes,
                crop_y: *crop_y,
            },
        };
        RowsMut::new(backing, self.height, rb)
    }

    /// Iterate mutable [`PlaneBandViewMut<'_>`] slabs.
    #[inline]
    pub fn bands_mut(&mut self) -> PlaneBandsMut<'_> {
        match &mut self.backing {
            ViewMutBacking::Single { data, stride_bytes } => PlaneBandsMut {
                single: Some((data, *stride_bytes)),
                bands: &mut [],
                crop_x_bytes: 0,
                base_y: 0,
                end_y: self.height,
                width: self.width,
                height: self.height,
                format: self.format,
            },
            ViewMutBacking::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let base_y = bands.first().map_or(0, |b| b.start_y + *crop_y);
                PlaneBandsMut {
                    single: None,
                    bands,
                    crop_x_bytes: *crop_x_bytes,
                    base_y,
                    end_y: base_y + self.height,
                    width: self.width,
                    height: self.height,
                    format: self.format,
                }
            }
        }
    }

    /// Zero-copy mutable crop (consumes `self` to retain `'a`).
    pub fn into_crop(self, rect: PixelRect) -> Result<PlaneViewMut<'a>, At<BufferError>> {
        if rect.width == 0 || rect.height == 0 {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        let end_x = rect
            .x
            .checked_add(rect.width)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
        let end_y = rect
            .y
            .checked_add(rect.height)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
        if end_x > self.width || end_y > self.height {
            return Err(err_at(BufferError::OutOfBounds));
        }
        let bpe = self.format.bytes_per_element();
        let x_bytes = (rect.x as usize) * bpe;
        let new_rb = (rect.width as usize) * bpe;
        Ok(PlaneViewMut {
            backing: self.backing.into_crop(x_bytes, rect.y, rect.height, new_rb),
            width: rect.width,
            height: rect.height,
            format: self.format,
        })
    }

    /// Zero-copy mutable horizontal strip slice borrowing `&mut self`.
    pub fn sub_rows_mut(
        &mut self,
        start_y: u32,
        row_count: u32,
    ) -> Result<PlaneViewMut<'_>, At<BufferError>> {
        let reborrowed = match &mut self.backing {
            ViewMutBacking::Single { data, stride_bytes } => ViewMutBacking::Single {
                data,
                stride_bytes: *stride_bytes,
            },
            ViewMutBacking::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => ViewMutBacking::OwnedBands {
                bands,
                crop_x_bytes: *crop_x_bytes,
                crop_y: *crop_y,
            },
        };
        PlaneViewMut {
            backing: reborrowed,
            width: self.width,
            height: self.height,
            format: self.format,
        }
        .into_crop(PixelRect::new(0, start_y, self.width, row_count))
    }

    /// Typed sample slice for row `y` (immutable borrow).
    #[inline]
    pub fn row_as<S: StorageSample>(&self, y: u32) -> Result<&[S], At<BufferError>> {
        self.as_view().row_as(y)
    }

    /// Zero-copy mutable crop borrowing `&mut self`.
    #[inline]
    pub fn crop_mut(&mut self, rect: PixelRect) -> Result<PlaneViewMut<'_>, At<BufferError>> {
        let reborrowed = match &mut self.backing {
            ViewMutBacking::Single { data, stride_bytes } => ViewMutBacking::Single {
                data,
                stride_bytes: *stride_bytes,
            },
            ViewMutBacking::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => ViewMutBacking::OwnedBands {
                bands,
                crop_x_bytes: *crop_x_bytes,
                crop_y: *crop_y,
            },
        };
        PlaneViewMut {
            backing: reborrowed,
            width: self.width,
            height: self.height,
            format: self.format,
        }
        .into_crop(rect)
    }

    /// Downgrade into an immutable [`PlaneView<'a>`] retaining `'a`.
    #[inline]
    #[must_use]
    pub fn into_view(self) -> PlaneView<'a> {
        let backing = match self.backing {
            ViewMutBacking::Single { data, stride_bytes } => {
                ViewBacking::Single { data, stride_bytes }
            }
            ViewMutBacking::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => ViewBacking::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            },
        };
        PlaneView {
            backing,
            width: self.width,
            height: self.height,
            format: self.format,
        }
    }

    /// Consume and slice horizontal rows `start_y..start_y + row_count`, retaining `'a`.
    #[inline]
    pub fn into_sub_rows(
        self,
        start_y: u32,
        row_count: u32,
    ) -> Result<PlaneViewMut<'a>, At<BufferError>> {
        let w = self.width;
        self.into_crop(PixelRect::new(0, start_y, w, row_count))
    }

    /// Consume into a mutable single-component integer [`CodePlaneMut<'a>`] inferring
    /// [`SampleEncoding`] from `format`.
    pub fn into_code_plane_mut(
        self,
        component_index: usize,
    ) -> Result<CodePlaneMut<'a>, CodePlaneError> {
        let sample = self.format.sample();
        let storage_bits = sample.bits();
        let (code_bits, bit_shift) = match self.format.packing() {
            BitPacking::Full => (storage_bits, 0),
            BitPacking::Lsb { bits } => (bits.get(), 0),
            BitPacking::Msb { bits } => (bits.get(), storage_bits.saturating_sub(bits.get())),
            BitPacking::Shifted { bits, shift } => (bits.get(), shift.get()),
            _ => return Err(CodePlaneError::StorageMismatch),
        };
        let enc = SampleEncoding::new(sample, code_bits, bit_shift)
            .map_err(|_| CodePlaneError::StorageMismatch)?;
        CodePlaneMut::from_plane_view_mut(self, component_index, enc)
    }

    /// Borrow one component mutably as [`CodePlaneMut<'a>`].
    #[inline]
    pub fn into_code_plane_mut_with(
        self,
        component_index: usize,
        encoding: SampleEncoding,
    ) -> Result<CodePlaneMut<'a>, CodePlaneError> {
        CodePlaneMut::from_plane_view_mut(self, component_index, encoding)
    }

    /// Narrow single-slab mutable plane to [`TypedGridViewMut<'_, S>`] for raw storage words.
    pub fn try_raw_word_grid_mut<S: StorageSample>(
        &mut self,
    ) -> Result<TypedGridViewMut<'_, S>, At<BufferError>> {
        if self.format.sample() != S::SAMPLE_TYPE || self.format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let width_elems = self
            .width
            .checked_mul(u32::from(self.format.components()))
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let height = self.height;
        let Some((data, stride)) = self.as_strided_mut() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        TypedGridViewMut::from_checked_bytes_mut(data, width_elems, height, stride)
    }
}

/// Concrete owned single 2D plane (component plane or color-free numerical plane) with
/// intrinsic horizontal band support, shared-slab video pooling, and in-place reconfiguration.
#[derive(Debug)]
pub struct PlaneBuf {
    pub(crate) backing: BufBacking,
    width: u32,
    height: u32,
    format: PlaneFormat,
}

impl Clone for PlaneBuf {
    fn clone(&self) -> Self {
        Self {
            backing: self
                .backing
                .try_clone()
                .expect("PlaneBuf clone allocation failed"),
            width: self.width,
            height: self.height,
            format: self.format,
        }
    }
}

impl PlaneBuf {
    /// Allocate a tightly packed zeroed plane.
    pub fn new(width: u32, height: u32, format: PlaneFormat) -> Result<Self, At<BufferError>> {
        Self::new_aligned(width, height, format, RowAlign::Tight)
    }

    /// Allocate a zeroed plane with explicit [`RowAlign`].
    pub fn new_aligned(
        width: u32,
        height: u32,
        format: PlaneFormat,
        align: RowAlign,
    ) -> Result<Self, At<BufferError>> {
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let (stride_bytes, alloc_align) = plane_aligned_stride(w.get(), format, align)?;
        let total = (h.get() as usize)
            .checked_mul(stride_bytes)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let slab =
            PixelStorage::zeroed_aligned(alloc_align, total).map_err(|e| err_at(e.into()))?;
        Ok(Self {
            backing: BufBacking::Single {
                slab,
                byte_offset: 0,
                stride_bytes,
            },
            width: w.get(),
            height: h.get(),
            format,
        })
    }

    /// Allocate a tightly packed zeroed plane using a custom Rust 1.100+
    /// [`core::alloc::Allocator`].
    #[cfg(feature = "allocator-api")]
    #[inline]
    pub fn new_in<A: core::alloc::Allocator + Send + Sync + 'static>(
        width: u32,
        height: u32,
        format: PlaneFormat,
        alloc: A,
    ) -> Result<Self, At<BufferError>> {
        Self::new_aligned_in(width, height, format, RowAlign::Tight, alloc)
    }

    /// Allocate a zeroed plane with explicit [`RowAlign`] using a custom Rust 1.100+
    /// [`core::alloc::Allocator`].
    #[cfg(feature = "allocator-api")]
    pub fn new_aligned_in<A: core::alloc::Allocator + Send + Sync + 'static>(
        width: u32,
        height: u32,
        format: PlaneFormat,
        align: RowAlign,
        alloc: A,
    ) -> Result<Self, At<BufferError>> {
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let (stride_bytes, alloc_align) = plane_aligned_stride(w.get(), format, align)?;
        let total = (h.get() as usize)
            .checked_mul(stride_bytes)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let slab = PixelStorage::zeroed_aligned_in(alloc_align, total, alloc)
            .map_err(|e| err_at(e.into()))?;
        Ok(Self {
            backing: BufBacking::Single {
                slab,
                byte_offset: 0,
                stride_bytes,
            },
            width: w.get(),
            height: h.get(),
            format,
        })
    }

    /// Allocate a horizontally banded plane capped by `sizing` (default 16 MiB per band).
    pub fn new_banded(
        width: u32,
        height: u32,
        format: PlaneFormat,
        sizing: BandSizing,
    ) -> Result<Self, At<BufferError>> {
        Self::new_banded_aligned(width, height, format, RowAlign::Tight, sizing)
    }

    /// Allocate a horizontally banded plane with explicit [`RowAlign`] and [`BandSizing`].
    pub fn new_banded_aligned(
        width: u32,
        height: u32,
        format: PlaneFormat,
        align: RowAlign,
        sizing: BandSizing,
    ) -> Result<Self, At<BufferError>> {
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let (stride_bytes, alloc_align) = plane_aligned_stride(w.get(), format, align)?;
        let backing =
            BufBacking::alloc_banded(h.get(), stride_bytes, alloc_align, sizing, 1, None)?;
        Ok(Self {
            backing,
            width: w.get(),
            height: h.get(),
            format,
        })
    }

    /// Check out a 64B-aligned plane directly from a [`BufferPool`] (0 `Box::new`).
    pub fn new_pooled(
        pool: &BufferPool,
        width: u32,
        height: u32,
        align: RowAlign,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let (stride_bytes, _) = plane_aligned_stride(w.get(), format, align)?;
        let total = (h.get() as usize)
            .checked_mul(stride_bytes)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let slab = pool.checkout_storage(total).map_err(|e| err_at(e.into()))?;
        Ok(Self {
            backing: BufBacking::Single {
                slab,
                byte_offset: 0,
                stride_bytes,
            },
            width: w.get(),
            height: h.get(),
            format,
        })
    }

    /// Wrap a sub-region of a [`SharedAlignedSlab`] zero-copy (for shared single-slab Y+U+V video frames).
    pub fn from_shared_slab(
        slab: SharedAlignedSlab,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        Self::from_storage_with_byte_offset(
            PixelStorage::from_shared_slab(slab),
            byte_offset,
            width,
            height,
            stride_bytes,
            format,
        )
    }

    /// Wrap owned [`PixelStorage`] with explicit `stride_bytes`.
    #[inline]
    pub fn from_storage(
        storage: PixelStorage,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        Self::from_storage_with_byte_offset(storage, 0, width, height, stride_bytes, format)
    }

    /// Wrap owned [`PixelStorage`] at `byte_offset` with explicit `stride_bytes`.
    pub fn from_storage_with_byte_offset(
        storage: PixelStorage,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        let slice = storage
            .as_bytes()
            .get(byte_offset..)
            .ok_or_else(|| err_at(BufferError::InsufficientData))?;
        let (w, h, _, _) = validate_strided_geometry(
            slice.len(),
            slice.as_ptr(),
            width,
            height,
            stride_bytes,
            format.bytes_per_element(),
            format.sample().min_alignment(),
        )?;
        Ok(Self {
            backing: BufBacking::Single {
                slab: storage,
                byte_offset,
                stride_bytes,
            },
            width: w.get(),
            height: h.get(),
            format,
        })
    }

    /// Adopt tightly packed `Vec<S>` zero-copy (`stride_samples = width * format.components()`).
    pub fn from_samples<S: StorageSample>(
        samples: Vec<S>,
        width: u32,
        height: u32,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        if format.sample() != S::SAMPLE_TYPE || format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let tight = (width as usize)
            .checked_mul(usize::from(format.components()))
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::from_samples_strided(samples, width, height, SampleStride(tight), format)
    }

    /// Adopt strided `Vec<S>` zero-copy with explicit [`SampleStride`].
    pub fn from_samples_strided<S: StorageSample>(
        samples: Vec<S>,
        width: u32,
        height: u32,
        stride: SampleStride,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        if format.sample() != S::SAMPLE_TYPE || format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let stride_bytes = stride
            .0
            .checked_mul(core::mem::size_of::<S>())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let storage = PixelStorage::adopt_vec(samples, format.sample().min_alignment())
            .map_err(|_| err_at(BufferError::AlignmentViolation))?;
        Self::from_storage(storage, width, height, stride_bytes, format)
    }

    /// Adopt tightly packed `Vec<S, A>` backed by a custom [`core::alloc::Allocator`] zero-copy
    /// (recoverable via [`Self::into_external_mut`]).
    #[cfg(feature = "allocator-api")]
    pub fn from_samples_in<S: StorageSample, A: core::alloc::Allocator + Send + Sync + 'static>(
        samples: Vec<S, A>,
        width: u32,
        height: u32,
        format: PlaneFormat,
    ) -> Result<Self, At<BufferError>> {
        if format.sample() != S::SAMPLE_TYPE || format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let stride_bytes = (width as usize)
            .checked_mul(usize::from(format.components()))
            .and_then(|s| s.checked_mul(core::mem::size_of::<S>()))
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let storage = PixelStorage::adopt_vec_in(samples, format.sample().min_alignment())
            .map_err(|_| err_at(BufferError::AlignmentViolation))?;
        Self::from_storage(storage, width, height, stride_bytes, format)
    }

    /// Adopt immutable external storage zero-copy.
    #[inline]
    pub fn from_external<S: ByteStorage + Send + Sync + 'static>(
        storage: S,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, (At<BufferError>, S)> {
        Self::from_external_with_byte_offset(storage, 0, width, height, stride_bytes, format)
    }

    /// Adopt immutable external storage at `byte_offset` zero-copy.
    pub fn from_external_with_byte_offset<S: ByteStorage + Send + Sync + 'static>(
        storage: S,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, (At<BufferError>, S)> {
        let Some(slice) = storage.as_bytes().get(byte_offset..) else {
            return Err((err_at(BufferError::InsufficientData), storage));
        };
        let check = validate_strided_geometry(
            slice.len(),
            slice.as_ptr(),
            width,
            height,
            stride_bytes,
            format.bytes_per_element(),
            format.sample().min_alignment(),
        );
        match check {
            Ok((w, h, _, _)) => Ok(Self {
                backing: BufBacking::Single {
                    slab: PixelStorage::from_external(storage),
                    byte_offset,
                    stride_bytes,
                },
                width: w.get(),
                height: h.get(),
                format,
            }),
            Err(e) => Err((e, storage)),
        }
    }

    /// Adopt mutable external storage zero-copy.
    #[inline]
    pub fn from_external_mut<S: ByteStorageMut + Send + Sync + 'static>(
        storage: S,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, (At<BufferError>, S)> {
        Self::from_external_mut_with_byte_offset(storage, 0, width, height, stride_bytes, format)
    }

    /// Adopt mutable external storage at `byte_offset` zero-copy.
    pub fn from_external_mut_with_byte_offset<S: ByteStorageMut + Send + Sync + 'static>(
        storage: S,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: PlaneFormat,
    ) -> Result<Self, (At<BufferError>, S)> {
        let Some(slice) = storage.as_bytes().get(byte_offset..) else {
            return Err((err_at(BufferError::InsufficientData), storage));
        };
        let check = validate_strided_geometry(
            slice.len(),
            slice.as_ptr(),
            width,
            height,
            stride_bytes,
            format.bytes_per_element(),
            format.sample().min_alignment(),
        );
        match check {
            Ok((w, h, _, _)) => Ok(Self {
                backing: BufBacking::Single {
                    slab: PixelStorage::from_external_mut(storage),
                    byte_offset,
                    stride_bytes,
                },
                width: w.get(),
                height: h.get(),
                format,
            }),
            Err(e) => Err((e, storage)),
        }
    }

    /// Attempt to reuse this single-slab buffer's allocated capacity in place for a new
    /// `(width, height, align, format)` without reallocating (ideal for tail strips).
    ///
    /// Returns `Ok(true)` if reused in place with zero heap allocation, or `Ok(false)` if
    /// capacity/alignment/mutability does not fit (leaving `self` unchanged).
    pub fn try_reconfigure(
        &mut self,
        width: u32,
        height: u32,
        align: RowAlign,
        format: PlaneFormat,
    ) -> Result<bool, At<BufferError>> {
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let (stride_bytes, alloc_align) = plane_aligned_stride(w.get(), format, align)?;
        let req = required_bytes(h.get(), stride_bytes, plane_row_bytes(w.get(), format)?)
            .map_err(err_at)?;
        let BufBacking::Single {
            slab,
            byte_offset,
            stride_bytes: cur_stride,
        } = &mut self.backing
        else {
            return Ok(false);
        };
        if !slab.try_reuse_capacity(req, alloc_align, true) {
            return Ok(false);
        }
        *byte_offset = 0;
        *cur_stride = stride_bytes;
        self.width = w.get();
        self.height = h.get();
        self.format = format;
        Ok(true)
    }

    /// Active width (`const fn`).
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Active height (`const fn`).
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

    /// Plane physical format (`const fn`).
    #[inline]
    #[must_use]
    pub const fn format(&self) -> PlaneFormat {
        self.format
    }

    /// Active bytes per row.
    #[inline]
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        (self.width as usize) * self.format.bytes_per_element()
    }

    /// Tight (unpadded) active byte footprint (`row_bytes() * height()`).
    #[inline]
    #[must_use]
    pub const fn tight_byte_len(&self) -> usize {
        self.row_bytes() * (self.height as usize)
    }

    /// Number of horizontal band slabs backing this plane (`1` for single-slab).
    #[inline]
    #[must_use]
    pub fn band_count(&self) -> usize {
        self.backing.band_count()
    }

    /// Whether this plane is split across multiple horizontal bands.
    #[inline]
    #[must_use]
    pub fn is_banded(&self) -> bool {
        self.backing.is_banded()
    }

    /// Byte offset inside the underlying single slab (or `0` when banded).
    #[inline]
    #[must_use]
    pub fn byte_offset(&self) -> usize {
        match &self.backing {
            BufBacking::Single { byte_offset, .. } => *byte_offset,
            BufBacking::Banded { .. } => 0,
        }
    }

    /// Borrow as an O(1), zero-allocation `Copy` [`PlaneView<'_>`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> PlaneView<'_> {
        PlaneView {
            backing: self.backing.as_view_backing(self.height, self.row_bytes()),
            width: self.width,
            height: self.height,
            format: self.format,
        }
    }

    /// Fallibly borrow as a mutable [`PlaneViewMut<'_>`] (promoting immutable/shared slabs via CoW).
    #[inline]
    pub fn try_as_view_mut(&mut self) -> Result<PlaneViewMut<'_>, At<BufferError>> {
        let rb = self.row_bytes();
        let backing = self.backing.try_as_view_mut_backing(self.height, rb)?;
        Ok(PlaneViewMut {
            backing,
            width: self.width,
            height: self.height,
            format: self.format,
        })
    }

    /// Borrow as a mutable [`PlaneViewMut<'_>`].
    #[inline]
    pub fn as_view_mut(&mut self) -> PlaneViewMut<'_> {
        self.try_as_view_mut()
            .expect("PlaneBuf CoW promotion failed")
    }

    /// Borrow `(data, stride_bytes)` when single-slab (`band_count() == 1`).
    #[inline]
    #[must_use]
    pub fn as_strided(&self) -> Option<(&[u8], usize)> {
        self.as_view().as_strided()
    }

    /// Borrow `(data, stride_bytes)` mutably when single-slab (`band_count() == 1`).
    #[inline]
    pub fn as_strided_mut(&mut self) -> Option<(&mut [u8], usize)> {
        if self.is_banded() {
            return None;
        }
        let rb = self.row_bytes();
        let req = match &self.backing {
            BufBacking::Single { stride_bytes, .. } => {
                required_bytes(self.height, *stride_bytes, rb).expect("validated PlaneBuf")
            }
            BufBacking::Banded { .. } => return None,
        };
        let BufBacking::Single {
            slab,
            byte_offset,
            stride_bytes,
        } = &mut self.backing
        else {
            return None;
        };
        let bytes = slab
            .try_cow_bytes_mut()
            .expect("PlaneBuf CoW promotion failed");
        Some((&mut bytes[*byte_offset..*byte_offset + req], *stride_bytes))
    }

    /// Iterate contiguous [`PlaneBandView<'_>`] slabs.
    #[inline]
    #[must_use]
    pub fn bands(&self) -> PlaneBands<'_> {
        self.as_view().bands()
    }

    /// Iterate mutable [`PlaneBandViewMut<'_>`] slabs.
    #[inline]
    pub fn bands_mut(&mut self) -> PlaneBandsMut<'_> {
        let rb = self.row_bytes();
        let height = self.height;
        self.backing
            .ensure_mutable(height, rb)
            .expect("PlaneBuf CoW promotion failed");
        let width = self.width;
        let format = self.format;
        match &mut self.backing {
            BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => {
                let req = required_bytes(height, *stride_bytes, rb).expect("validated PlaneBuf");
                let bytes = slab.try_cow_bytes_mut().expect("promoted above");
                PlaneBandsMut {
                    single: Some((&mut bytes[*byte_offset..*byte_offset + req], *stride_bytes)),
                    bands: &mut [],
                    crop_x_bytes: 0,
                    base_y: 0,
                    end_y: height,
                    width,
                    height,
                    format,
                }
            }
            BufBacking::Banded {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let base_y = bands.first().map_or(0, |b| b.start_y + *crop_y);
                PlaneBandsMut {
                    single: None,
                    bands,
                    crop_x_bytes: *crop_x_bytes,
                    base_y,
                    end_y: base_y + height,
                    width,
                    height,
                    format,
                }
            }
        }
    }

    /// Iterate active immutable `&[u8]` scanlines.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> Rows<'_> {
        self.as_view().rows()
    }

    /// Iterate disjoint mutable `&mut [u8]` scanlines.
    #[inline]
    pub fn rows_mut(&mut self) -> RowsMut<'_> {
        let rb = self.row_bytes();
        let h = self.height;
        let backing = self
            .backing
            .try_as_view_mut_backing(h, rb)
            .expect("PlaneBuf CoW promotion failed");
        RowsMut::new(backing, h, rb)
    }

    /// Active bytes of row `y`.
    #[inline]
    #[must_use]
    pub fn row(&self, y: u32) -> &[u8] {
        self.as_view().row(y)
    }

    /// Mutable active bytes of row `y`.
    #[inline]
    #[must_use]
    pub fn row_mut(&mut self, y: u32) -> &mut [u8] {
        let rb = self.row_bytes();
        let h = self.height;
        self.backing
            .ensure_mutable(h, rb)
            .expect("PlaneBuf CoW promotion failed");
        match &mut self.backing {
            BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => {
                assert!(y < h, "row index {y} out of bounds");
                let start = *byte_offset + (y as usize) * *stride_bytes;
                let bytes = slab.try_cow_bytes_mut().expect("promoted above");
                &mut bytes[start..start + rb]
            }
            BufBacking::Banded {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                assert!(y < h, "row index {y} out of bounds");
                let base_start = bands[0].start_y;
                let abs_y = base_start + *crop_y + y;
                let idx = bands.partition_point(|b| b.start_y + b.height <= abs_y);
                let b = &mut bands[idx];
                let local_y = abs_y - b.start_y;
                let start = b.byte_offset + (local_y as usize) * b.stride_bytes + *crop_x_bytes;
                let bytes = b.slab.try_cow_bytes_mut().expect("promoted above");
                &mut bytes[start..start + rb]
            }
        }
    }

    /// Zero-copy borrowed mutable crop (CoW-promotes external storage if needed).
    #[inline]
    pub fn crop_view_mut(&mut self, rect: PixelRect) -> Result<PlaneViewMut<'_>, At<BufferError>> {
        self.try_as_view_mut()?.into_crop(rect)
    }

    /// Typed sample slice for row `y`.
    #[inline]
    pub fn row_as<S: StorageSample>(&self, y: u32) -> Result<&[S], At<BufferError>> {
        self.as_view().row_as(y)
    }

    /// Recover the original external immutable storage owner `S` zero-copy.
    #[allow(clippy::result_large_err)]
    pub fn into_external<S: 'static>(self) -> Result<S, Self> {
        let Self {
            backing,
            width,
            height,
            format,
        } = self;
        match backing {
            BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => match slab.into_external::<S>() {
                Ok(inner) => Ok(inner),
                Err(slab) => Err(Self {
                    backing: BufBacking::Single {
                        slab,
                        byte_offset,
                        stride_bytes,
                    },
                    width,
                    height,
                    format,
                }),
            },
            other => Err(Self {
                backing: other,
                width,
                height,
                format,
            }),
        }
    }

    /// Recover the original external mutable storage owner `S` zero-copy.
    #[allow(clippy::result_large_err)]
    pub fn into_external_mut<S: 'static>(self) -> Result<S, Self> {
        let Self {
            backing,
            width,
            height,
            format,
        } = self;
        match backing {
            BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            } => match slab.into_external_mut::<S>() {
                Ok(inner) => Ok(inner),
                Err(slab) => Err(Self {
                    backing: BufBacking::Single {
                        slab,
                        byte_offset,
                        stride_bytes,
                    },
                    width,
                    height,
                    format,
                }),
            },
            other => Err(Self {
                backing: other,
                width,
                height,
                format,
            }),
        }
    }

    /// Zero-copy borrowed crop.
    #[inline]
    pub fn crop_view(&self, rect: PixelRect) -> Result<PlaneView<'_>, At<BufferError>> {
        self.as_view().crop(rect)
    }

    /// Zero-copy owned crop retaining existing backing storage.
    pub fn into_crop(mut self, rect: PixelRect) -> Result<Self, At<BufferError>> {
        if rect.width == 0 || rect.height == 0 {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        let end_x = rect
            .x
            .checked_add(rect.width)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
        let end_y = rect
            .y
            .checked_add(rect.height)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
        if end_x > self.width || end_y > self.height {
            return Err(err_at(BufferError::OutOfBounds));
        }
        let bpe = self.format.bytes_per_element();
        let x_bytes = (rect.x as usize) * bpe;
        match &mut self.backing {
            BufBacking::Single {
                byte_offset,
                stride_bytes,
                ..
            } => {
                *byte_offset += (rect.y as usize) * *stride_bytes + x_bytes;
            }
            BufBacking::Banded {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let base_start = bands[0].start_y;
                let abs_first = base_start + *crop_y + rect.y;
                let abs_last = abs_first + rect.height - 1;
                let first = bands.partition_point(|b| b.start_y + b.height <= abs_first);
                let last = bands.partition_point(|b| b.start_y + b.height <= abs_last);
                let new_crop_y = abs_first - bands[first].start_y;
                let new_crop_x = *crop_x_bytes + x_bytes;
                if first > 0 || last + 1 < bands.len() {
                    let mut kept = Vec::new();
                    kept.try_reserve_exact(last - first + 1)
                        .map_err(|_| err_at(BufferError::AllocationFailed))?;
                    let old = core::mem::replace(bands, Vec::new().into_boxed_slice()).into_vec();
                    for (i, b) in old.into_iter().enumerate() {
                        if i >= first && i <= last {
                            kept.push(b);
                        }
                    }
                    *bands = kept.into_boxed_slice();
                }
                *crop_x_bytes = new_crop_x;
                *crop_y = new_crop_y;
            }
        }
        self.width = rect.width;
        self.height = rect.height;
        Ok(self)
    }

    /// Compact into a tightly packed single-slab [`PlaneBuf`].
    pub fn into_tight_rows(self) -> Result<Self, At<BufferError>> {
        if let BufBacking::Single {
            byte_offset: 0,
            stride_bytes,
            ..
        } = &self.backing
        {
            if *stride_bytes == self.row_bytes() || self.height <= 1 {
                return Ok(self);
            }
        }
        self.as_view().to_tight_buf()
    }

    /// Access underlying single-slab [`PixelStorage`] when unbanded.
    #[inline]
    #[must_use]
    pub fn storage(&self) -> Option<&PixelStorage> {
        match &self.backing {
            BufBacking::Single { slab, .. } => Some(slab),
            BufBacking::Banded { .. } => None,
        }
    }

    /// Consume single-slab [`PlaneBuf`] into its underlying [`PixelStorage`].
    #[allow(clippy::result_large_err)]
    pub fn into_storage(self) -> Result<PixelStorage, Self> {
        match self.backing {
            BufBacking::Single { slab, .. } => Ok(slab),
            other => Err(Self {
                backing: other,
                width: self.width,
                height: self.height,
                format: self.format,
            }),
        }
    }

    /// Recover the underlying `Vec<S>` strictly zero-copy when tightly contiguous,
    /// uncropped, single-slab, and alignment-compatible with `S`.
    #[allow(clippy::result_large_err)]
    pub fn into_vec_zero_copy<S: StorageSample>(self) -> Result<Vec<S>, Self> {
        if self.format.sample() != S::SAMPLE_TYPE || self.format.packing().is_packed_word() {
            return Err(self);
        }
        let rb = self.row_bytes();
        let req = match &self.backing {
            BufBacking::Single {
                byte_offset: 0,
                stride_bytes,
                ..
            } if self.height <= 1 || *stride_bytes == rb => (self.height as usize) * rb,
            _ => return Err(self),
        };
        let Self {
            backing,
            width,
            height,
            format,
        } = self;
        let BufBacking::Single {
            mut slab,
            byte_offset,
            stride_bytes,
        } = backing
        else {
            unreachable!();
        };
        if slab.byte_len() < req || slab.byte_len() != req {
            // Only zero-copy cast when exact active bytes match or can truncate cleanly.
            if slab.byte_len() > req && slab.is_mutable_in_place() {
                slab.truncate_bytes(req);
            } else if slab.byte_len() != req {
                return Err(Self {
                    backing: BufBacking::Single {
                        slab,
                        byte_offset,
                        stride_bytes,
                    },
                    width,
                    height,
                    format,
                });
            }
        }
        slab.into_vec_zero_copy::<S>().map_err(|slab| Self {
            backing: BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            },
            width,
            height,
            format,
        })
    }

    /// Consume into a tightly packed `Vec<S>`, moving zero-copy when layout and alignment allow
    /// and copying active rows otherwise.
    pub fn into_vec<S: StorageSample>(self) -> Result<Vec<S>, At<BufferError>> {
        if self.format.sample() != S::SAMPLE_TYPE || self.format.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        match self.into_vec_zero_copy::<S>() {
            Ok(v) => Ok(v),
            Err(this) => {
                let total_samples = (this.width as usize)
                    .checked_mul(usize::from(this.format.components()))
                    .and_then(|r| r.checked_mul(this.height as usize))
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let mut out: Vec<S> = Vec::new();
                out.try_reserve_exact(total_samples)
                    .map_err(|_| err_at(BufferError::AllocationFailed))?;
                let view = this.as_view();
                for row in view.rows() {
                    out.extend_from_slice(bytemuck::cast_slice::<u8, S>(row));
                }
                Ok(out)
            }
        }
    }

    /// Recover the underlying `Vec<S, A>` strictly zero-copy when adopted via
    /// [`Self::from_samples_in`] and tightly contiguous.
    #[cfg(feature = "allocator-api")]
    #[allow(clippy::result_large_err)]
    pub fn into_vec_in_zero_copy<S: StorageSample, A: core::alloc::Allocator + 'static>(
        self,
    ) -> Result<Vec<S, A>, Self> {
        if self.format.sample() != S::SAMPLE_TYPE || self.format.packing().is_packed_word() {
            return Err(self);
        }
        let rb = self.row_bytes();
        match &self.backing {
            BufBacking::Single {
                byte_offset: 0,
                stride_bytes,
                ..
            } if self.height <= 1 || *stride_bytes == rb => {}
            _ => return Err(self),
        }
        let Self {
            backing,
            width,
            height,
            format,
        } = self;
        let BufBacking::Single {
            slab,
            byte_offset,
            stride_bytes,
        } = backing
        else {
            unreachable!();
        };
        slab.into_vec_in_zero_copy::<S, A>().map_err(|slab| Self {
            backing: BufBacking::Single {
                slab,
                byte_offset,
                stride_bytes,
            },
            width,
            height,
            format,
        })
    }

    /// Fallibly clone the plane buffer without aborting on OOM.
    #[inline]
    pub fn try_clone(&self) -> Result<Self, At<BufferError>> {
        Ok(Self {
            backing: self.backing.try_clone().map_err(|e| err_at(e.into()))?,
            width: self.width,
            height: self.height,
            format: self.format,
        })
    }
}
