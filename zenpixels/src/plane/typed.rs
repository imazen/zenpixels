//! Concrete, 32-byte `Copy`, covariant typed kernel views (`TypedGridView<'a, T>`)
//! and their mutable/owned counterparts (`TypedGridViewMut<'a, T>`, `TypedGridBuf<T>`).
//!
//! Unifies typed pixels (`[f32; 3]`, `Rgb<u16>`), full-width scalar samples (`f32`),
//! and non-`Full` raw container words (`u16` for P010 / U10_LSB) into ONE concrete type
//! whose validation checks `align_of::<T>()` (never rejecting `RowAlign::Simd64` 3-channel
//! RGB widths where `64 % 3 != 0`). Whole-element stride divisibility is checked exclusively
//! in [`TypedGridView::try_as_imgref`].

use alloc::vec::Vec;
use core::fmt;
use core::iter::FusedIterator;
use core::marker::PhantomData;
use core::num::NonZeroU32;
use whereat::At;

use super::lcm;

use crate::layout::{ChannelOrder, RowAlign, SampleLayout, SampleStride, SampleType};
use crate::pixel_ops::{
    BufferError, TypedElement, carve_aligned_bytes, err_at, required_bytes,
    validate_strided_geometry,
};
use crate::pixel_types::{F16Sample, GrayAlpha8, GrayAlpha16, GrayAlphaF16, GrayAlphaF32};
use crate::storage::{PixelStorage, StorageSample};

/// An exact pixel element; named pixels enforce their channel order.
pub trait PixelElement: TypedElement {
    /// Canonical full-width layout. Arrays permit other equal-arity channel orders.
    const LAYOUT: SampleLayout;
}

macro_rules! pixels {
    ($($ty:ty => $layout:expr),* $(,)?) => {$(
        impl PixelElement for $ty {
            const LAYOUT: SampleLayout = $layout;
        }
    )*};
}

pixels! {
    u8 => SampleLayout::GRAY8,
    u16 => SampleLayout::GRAY16,
    F16Sample => SampleLayout::GRAYF16,
    f32 => SampleLayout::GRAYF32,
    i8 => SampleLayout::new(SampleType::I8, ChannelOrder::Gray),
    i16 => SampleLayout::new(SampleType::I16, ChannelOrder::Gray),
    i32 => SampleLayout::new(SampleType::I32, ChannelOrder::Gray),
    i64 => SampleLayout::new(SampleType::I64, ChannelOrder::Gray),
    u32 => SampleLayout::new(SampleType::U32, ChannelOrder::Gray),
    u64 => SampleLayout::new(SampleType::U64, ChannelOrder::Gray),
    f64 => SampleLayout::new(SampleType::F64, ChannelOrder::Gray),
    crate::Rgbx => SampleLayout::RGBX8,
    crate::Bgrx => SampleLayout::BGRX8,
    GrayAlpha8 => SampleLayout::GRAYA8,
    GrayAlpha16 => SampleLayout::GRAYA16,
    GrayAlphaF16 => SampleLayout::GRAYAF16,
    GrayAlphaF32 => SampleLayout::GRAYAF32,
}

macro_rules! array_pixels {
    ($($n:literal => $order:expr),* $(,)?) => {$(
        impl<S: StorageSample> PixelElement for [S; $n] {
            const LAYOUT: SampleLayout = SampleLayout::new(S::SAMPLE_TYPE, $order);
        }
    )*};
}

array_pixels! {
    1 => ChannelOrder::Gray,
    2 => ChannelOrder::GrayAlpha,
    3 => ChannelOrder::Rgb,
    4 => ChannelOrder::Rgba,
    5 => ChannelOrder::Generic(5),
}

#[cfg(feature = "rgb-08")]
macro_rules! impl_rgb_crate_pixels {
    ($rgb:ident; $($ty:ident => $order:ident),* $(,)?) => {
        const _: () = {
            $(
                impl<S: StorageSample> PixelElement for $rgb::$ty<S> {
                    const LAYOUT: SampleLayout =
                        SampleLayout::new(S::SAMPLE_TYPE, ChannelOrder::$order);
                }
            )*
        };
    };
}

#[cfg(feature = "rgb-08")]
impl_rgb_crate_pixels!(
    rgb_08;
    Gray => Gray,
    GrayAlpha => GrayAlpha,
    Rgb => Rgb,
    Rgba => Rgba,
    Bgr => Bgr,
    Bgra => Bgra,
);

/// Concrete, 32-byte (on 64-bit), `Copy`, covariant typed 2D grid view for SIMD & numerical kernels.
///
/// Carries no color metadata by design: validate [`crate::ColorSpace`] once at the boundary,
/// narrow via `try_typed_grid::<P>()`, `try_sample_grid::<S>()`, or `try_raw_word_grid::<S>()`,
/// and run infallible `.row(y)` / `.rows()` loops with zero division and zero per-row checks.
///
/// Alignment proof enforces `data_ptr % align_of::<T>() == 0` and
/// `(height <= 1 || stride_bytes % align_of::<T>() == 0)`, so `RowAlign::Simd64` 3-channel RGB
/// buffers succeed for **100%** of image widths. Whole-element stride divisibility
/// (`stride_bytes % size_of::<T>() == 0`) is checked only in `try_as_imgref`.
pub struct TypedGridView<'a, T> {
    data: &'a [u8],
    stride_bytes: usize,
    width_elems: u32,
    height: u32,
    _marker: PhantomData<&'a [T]>,
}

// Compile-time size assertion on 64-bit targets: strictly 32 bytes (4 machine words).
#[cfg(target_pointer_width = "64")]
const _: () = assert!(core::mem::size_of::<TypedGridView<'static, [f32; 4]>>() == 32);

impl<T> Clone for TypedGridView<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for TypedGridView<'_, T> {}

impl<T> fmt::Debug for TypedGridView<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedGridView")
            .field("width_elements", &self.width_elems)
            .field("height", &self.height)
            .field("stride_bytes", &self.stride_bytes)
            .field("elem", &core::any::type_name::<T>())
            .finish()
    }
}

impl<'a, T: bytemuck::Pod> TypedGridView<'a, T> {
    /// Internal validated constructor shared by `try_typed_grid`, `try_sample_grid`, and `try_raw_word_grid`.
    pub(crate) fn from_checked_bytes(
        data: &'a [u8],
        width_elems: u32,
        height: u32,
        stride_bytes: usize,
    ) -> Result<Self, At<BufferError>> {
        let elem_size = core::mem::size_of::<T>();
        let elem_align = core::mem::align_of::<T>();
        if elem_size == 0 {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let (Some(w), Some(h)) = (NonZeroU32::new(width_elems), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let row_bytes = (w.get() as usize)
            .checked_mul(elem_size)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        if stride_bytes < row_bytes {
            return Err(err_at(BufferError::StrideTooSmall));
        }
        if (data.as_ptr() as usize) % elem_align != 0
            || (h.get() > 1 && stride_bytes % elem_align != 0)
        {
            return Err(err_at(BufferError::AlignmentViolation));
        }
        let req = required_bytes(h.get(), stride_bytes, row_bytes).map_err(err_at)?;
        if data.len() < req {
            return Err(err_at(BufferError::InsufficientData));
        }
        Ok(Self {
            data: &data[..req],
            stride_bytes,
            width_elems: w.get(),
            height: h.get(),
            _marker: PhantomData,
        })
    }

    /// Borrow raw bytes with an arbitrary byte stride (`stride_bytes % align_of::<T>() == 0`).
    ///
    /// Succeeds for 100% of `RowAlign::Cache64` 3-channel RGB widths even when
    /// `stride_bytes % size_of::<T>() != 0`.
    #[inline]
    pub fn from_bytes_strided(
        data: &'a [u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
    ) -> Result<Self, At<BufferError>> {
        Self::from_checked_bytes(data, width, height, stride_bytes)
    }

    /// Borrow a zero-copy `imgref::ImgRef<'a, T>`.
    #[cfg(feature = "imgref-1")]
    #[inline]
    pub fn from_imgref<I: crate::interop::ImgRefInput<'a, Elem = T>>(
        img: I,
    ) -> Result<Self, At<BufferError>> {
        let (buf, width, height, stride) = img.into_parts();
        let w = u32::try_from(width).map_err(|_| err_at(BufferError::InvalidDimensions))?;
        let h = u32::try_from(height).map_err(|_| err_at(BufferError::InvalidDimensions))?;
        Self::from_slice_strided(buf, w, h, SampleStride(stride))
    }

    /// Borrow a tightly packed slice of `T` (`stride = width * size_of::<T>()`).
    #[inline]
    pub fn from_slice(data: &'a [T], width: u32, height: u32) -> Result<Self, At<BufferError>> {
        Self::from_slice_strided(data, width, height, SampleStride(width as usize))
    }

    /// Borrow a strided slice of `T` with explicit element stride.
    #[inline]
    pub fn from_slice_strided(
        data: &'a [T],
        width: u32,
        height: u32,
        stride: SampleStride,
    ) -> Result<Self, At<BufferError>> {
        let stride_bytes = stride
            .0
            .checked_mul(core::mem::size_of::<T>())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::from_checked_bytes(bytemuck::cast_slice(data), width, height, stride_bytes)
    }

    /// Active elements of `T` per row.
    #[inline]
    #[must_use]
    pub const fn width_elements(self) -> u32 {
        self.width_elems
    }

    /// Alias for [`Self::width_elements`].
    #[inline]
    #[must_use]
    pub const fn width(self) -> u32 {
        self.width_elems
    }

    /// Active row count (stored directly — zero division).
    #[inline]
    #[must_use]
    pub const fn height(self) -> u32 {
        self.height
    }

    /// `(width_elements, height)`.
    #[inline]
    #[must_use]
    pub const fn size(self) -> (u32, u32) {
        (self.width_elems, self.height)
    }

    /// Byte distance between consecutive row starts.
    #[inline]
    #[must_use]
    pub const fn stride_bytes(self) -> usize {
        self.stride_bytes
    }

    /// Active bytes in one row (`width_elements * size_of::<T>()`).
    #[inline]
    #[must_use]
    pub const fn row_bytes(self) -> usize {
        (self.width_elems as usize) * core::mem::size_of::<T>()
    }

    /// Underlying trimmed strided byte slice.
    #[inline]
    #[must_use]
    pub const fn as_bytes(self) -> &'a [u8] {
        self.data
    }

    /// Whether rows are tightly packed (`stride_bytes == row_bytes()` or `height == 1`).
    #[inline]
    #[must_use]
    pub const fn is_contiguous(self) -> bool {
        self.height <= 1 || self.stride_bytes == self.row_bytes()
    }

    /// Borrow all elements as one flat slice when tightly contiguous.
    #[inline]
    #[must_use]
    pub fn as_contiguous(self) -> Option<&'a [T]> {
        if self.is_contiguous() {
            Some(bytemuck::cast_slice(self.data))
        } else {
            None
        }
    }

    /// Infallible typed access to row `y` with `'a` lifetime.
    #[inline]
    #[must_use]
    pub fn row(self, y: u32) -> &'a [T] {
        assert!(
            y < self.height,
            "row index {y} out of bounds for height {}",
            self.height
        );
        let start = (y as usize) * self.stride_bytes;
        let rb = self.row_bytes();
        bytemuck::cast_slice(&self.data[start..start + rb])
    }

    /// Iterate over all active typed `&'a [T]` rows (`ExactSizeIterator + DoubleEndedIterator`).
    #[inline]
    #[must_use]
    pub fn rows(self) -> TypedRows<'a, T> {
        TypedRows {
            rem: self.data,
            rows_left: self.height as usize,
            stride_bytes: self.stride_bytes,
            row_bytes: self.row_bytes(),
            _marker: PhantomData,
        }
    }

    /// Zero-copy sub-rectangle crop in `(element_x, row_y, width_elements, height)` coordinates.
    pub fn crop_elements(
        self,
        x: u32,
        y: u32,
        width_elems: u32,
        height: u32,
    ) -> Result<Self, At<BufferError>> {
        if width_elems == 0 || height == 0 {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        let end_x = x
            .checked_add(width_elems)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
        let end_y = y
            .checked_add(height)
            .ok_or_else(|| err_at(BufferError::OutOfBounds))?;
        if end_x > self.width_elems || end_y > self.height {
            return Err(err_at(BufferError::OutOfBounds));
        }
        let start = (y as usize) * self.stride_bytes + (x as usize) * core::mem::size_of::<T>();
        let rb = (width_elems as usize) * core::mem::size_of::<T>();
        let len = required_bytes(height, self.stride_bytes, rb).map_err(err_at)?;
        Ok(Self {
            data: &self.data[start..start + len],
            stride_bytes: self.stride_bytes,
            width_elems,
            height,
            _marker: PhantomData,
        })
    }

    /// Bridge to zero-copy `imgref::ImgRef<'a, T>`.
    ///
    /// Returns `None` if `stride_bytes` is not a whole multiple of `size_of::<T>()`
    /// (for example 3-channel `RGB` with `RowAlign::Simd64` where `stride % 3 != 0`).
    #[cfg(feature = "imgref-1")]
    #[inline]
    #[must_use]
    pub fn try_as_imgref(self) -> Option<imgref_1::ImgRef<'a, T>> {
        let elem_size = core::mem::size_of::<T>();
        if self.stride_bytes % elem_size != 0 {
            return None;
        }
        let stride_elems = self.stride_bytes / elem_size;
        let slice = bytemuck::try_cast_slice::<u8, T>(self.data).ok()?;
        Some(imgref_1::ImgRef::new_stride(
            slice,
            self.width_elems as usize,
            self.height as usize,
            stride_elems,
        ))
    }
}

/// Iterator over immutable typed `&'a [T]` rows of a [`TypedGridView<'a, T>`].
#[derive(Clone, Debug)]
pub struct TypedRows<'a, T> {
    rem: &'a [u8],
    rows_left: usize,
    stride_bytes: usize,
    row_bytes: usize,
    _marker: PhantomData<&'a [T]>,
}

impl<'a, T: bytemuck::Pod> Iterator for TypedRows<'a, T> {
    type Item = &'a [T];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.rows_left == 0 {
            return None;
        }
        self.rows_left -= 1;
        let (row, rest) = self.rem.split_at(self.row_bytes);
        if self.rows_left > 0 {
            self.rem = &rest[self.stride_bytes - self.row_bytes..];
        } else {
            self.rem = &[];
        }
        Some(bytemuck::cast_slice(row))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.rows_left, Some(self.rows_left))
    }
}

impl<T: bytemuck::Pod> DoubleEndedIterator for TypedRows<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.rows_left == 0 {
            return None;
        }
        self.rows_left -= 1;
        let start = self.rows_left * self.stride_bytes;
        let row = &self.rem[start..start + self.row_bytes];
        if self.rows_left > 0 {
            let new_end = (self.rows_left - 1) * self.stride_bytes + self.row_bytes;
            self.rem = &self.rem[..new_end];
        } else {
            self.rem = &[];
        }
        Some(bytemuck::cast_slice(row))
    }
}

impl<T: bytemuck::Pod> ExactSizeIterator for TypedRows<'_, T> {}
impl<T: bytemuck::Pod> FusedIterator for TypedRows<'_, T> {}

/// Exclusive mutable 2D typed grid view for SIMD & numerical kernels.
pub struct TypedGridViewMut<'a, T> {
    data: &'a mut [u8],
    stride_bytes: usize,
    width_elems: u32,
    height: u32,
    _marker: PhantomData<&'a mut [T]>,
}

impl<T> fmt::Debug for TypedGridViewMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedGridViewMut")
            .field("width_elements", &self.width_elems)
            .field("height", &self.height)
            .field("stride_bytes", &self.stride_bytes)
            .field("elem", &core::any::type_name::<T>())
            .finish()
    }
}

impl<'a, T: bytemuck::Pod> TypedGridViewMut<'a, T> {
    pub(crate) fn from_checked_bytes_mut(
        data: &'a mut [u8],
        width_elems: u32,
        height: u32,
        stride_bytes: usize,
    ) -> Result<Self, At<BufferError>> {
        let elem_size = core::mem::size_of::<T>();
        let elem_align = core::mem::align_of::<T>();
        if elem_size == 0 {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let (Some(w), Some(h)) = (NonZeroU32::new(width_elems), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let row_bytes = (w.get() as usize)
            .checked_mul(elem_size)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        if stride_bytes < row_bytes {
            return Err(err_at(BufferError::StrideTooSmall));
        }
        if (data.as_ptr() as usize) % elem_align != 0
            || (h.get() > 1 && stride_bytes % elem_align != 0)
        {
            return Err(err_at(BufferError::AlignmentViolation));
        }
        let req = required_bytes(h.get(), stride_bytes, row_bytes).map_err(err_at)?;
        if data.len() < req {
            return Err(err_at(BufferError::InsufficientData));
        }
        Ok(Self {
            data: &mut data[..req],
            stride_bytes,
            width_elems: w.get(),
            height: h.get(),
            _marker: PhantomData,
        })
    }

    /// Borrow raw mutable bytes with an arbitrary byte stride (`stride_bytes % align_of::<T>() == 0`).
    #[inline]
    pub fn from_bytes_strided(
        data: &'a mut [u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
    ) -> Result<Self, At<BufferError>> {
        Self::from_checked_bytes_mut(data, width, height, stride_bytes)
    }

    /// Borrow a mutable zero-copy `imgref::ImgRefMut<'a, T>`.
    #[cfg(feature = "imgref-1")]
    #[inline]
    pub fn from_imgref_mut<I: crate::interop::ImgRefMutInput<'a, Elem = T>>(
        img: I,
    ) -> Result<Self, At<BufferError>> {
        let (buf, width, height, stride) = img.into_parts_mut();
        let w = u32::try_from(width).map_err(|_| err_at(BufferError::InvalidDimensions))?;
        let h = u32::try_from(height).map_err(|_| err_at(BufferError::InvalidDimensions))?;
        Self::from_slice_strided_mut(buf, w, h, SampleStride(stride))
    }

    /// Borrow a tightly packed mutable slice of `T`.
    #[inline]
    pub fn from_slice_mut(
        data: &'a mut [T],
        width: u32,
        height: u32,
    ) -> Result<Self, At<BufferError>> {
        Self::from_slice_strided_mut(data, width, height, SampleStride(width as usize))
    }

    /// Borrow a strided mutable slice of `T` with explicit element stride.
    #[inline]
    pub fn from_slice_strided_mut(
        data: &'a mut [T],
        width: u32,
        height: u32,
        stride: SampleStride,
    ) -> Result<Self, At<BufferError>> {
        let stride_bytes = stride
            .0
            .checked_mul(core::mem::size_of::<T>())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::from_checked_bytes_mut(bytemuck::cast_slice_mut(data), width, height, stride_bytes)
    }

    /// Bump-carve an aligned [`TypedGridViewMut<'a, T>`] out of a reusable scratch byte slice,
    /// returning `(view, remaining_tail)` with zero heap allocations.
    pub fn carve_from_bytes(
        scratch: &'a mut [u8],
        width: u32,
        height: u32,
        align: RowAlign,
    ) -> Result<(Self, &'a mut [u8]), At<BufferError>> {
        let (w, h, stride_bytes, alloc_align, total) =
            typed_grid_layout::<T>(width, height, align)?;
        let (used, tail) = carve_aligned_bytes(scratch, alloc_align, total)?;
        let view = Self::from_checked_bytes_mut(used, w.get(), h.get(), stride_bytes)?;
        Ok((view, tail))
    }

    /// Allocate a zeroed [`TypedGridViewMut<'a, T>`] directly inside a Rust 1.100+ bump/frame
    /// arena (`&'a A`, including `!Send`, `!Sync`, non-`'static` arenas such as `bumpalo::Bump`).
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
        arena: &'a A,
    ) -> Result<Self, At<BufferError>> {
        let (w, h, stride_bytes, alloc_align, total) =
            typed_grid_layout::<T>(width, height, align)?;
        let used = if alloc_align <= 64 {
            crate::storage::leak_zeroed_bytes_in(total, alloc_align, arena)
                .map_err(|e| err_at(e.into()))?
        } else if total % core::mem::size_of::<T>() == 0 {
            let v = crate::storage::zeroed_vec_in::<T, &'a A>(total, arena)
                .map_err(|e| err_at(e.into()))?;
            &mut bytemuck::cast_slice_mut(Vec::leak(v))[..total]
        } else {
            return Err(err_at(BufferError::AllocationFailed));
        };
        Self::from_checked_bytes_mut(used, w.get(), h.get(), stride_bytes)
    }

    /// Borrow as an immutable [`TypedGridView<'_, T>`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> TypedGridView<'_, T> {
        TypedGridView {
            data: self.data,
            stride_bytes: self.stride_bytes,
            width_elems: self.width_elems,
            height: self.height,
            _marker: PhantomData,
        }
    }

    /// Active elements of `T` per row.
    #[inline]
    #[must_use]
    pub const fn width_elements(&self) -> u32 {
        self.width_elems
    }

    /// Alias for [`Self::width_elements`].
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width_elems
    }

    /// Active row count.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// `(width_elements, height)`.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width_elems, self.height)
    }

    /// Byte distance between consecutive row starts.
    #[inline]
    #[must_use]
    pub const fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    /// Active bytes per row.
    #[inline]
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        (self.width_elems as usize) * core::mem::size_of::<T>()
    }

    /// Immutable access to row `y`.
    #[inline]
    #[must_use]
    pub fn row(&self, y: u32) -> &[T] {
        self.as_view().row(y)
    }

    /// Mutable access to row `y`.
    #[inline]
    #[must_use]
    pub fn row_mut(&mut self, y: u32) -> &mut [T] {
        assert!(
            y < self.height,
            "row index {y} out of bounds for height {}",
            self.height
        );
        let start = (y as usize) * self.stride_bytes;
        let rb = self.row_bytes();
        bytemuck::cast_slice_mut(&mut self.data[start..start + rb])
    }

    /// Iterate over disjoint mutable `&mut [T]` rows.
    #[inline]
    pub fn rows_mut(&mut self) -> TypedRowsMut<'_, T> {
        let rb = self.row_bytes();
        TypedRowsMut {
            rem: self.data,
            rows_left: self.height as usize,
            stride_bytes: self.stride_bytes,
            row_bytes: rb,
            _marker: PhantomData,
        }
    }

    /// Consume and iterate over disjoint mutable `&'a mut [T]` rows.
    #[inline]
    pub fn into_rows_mut(self) -> TypedRowsMut<'a, T> {
        let rb = self.row_bytes();
        TypedRowsMut {
            rem: self.data,
            rows_left: self.height as usize,
            stride_bytes: self.stride_bytes,
            row_bytes: rb,
            _marker: PhantomData,
        }
    }

    /// Bridge to zero-copy `imgref::ImgRefMut<'_, T>`.
    #[cfg(feature = "imgref-1")]
    #[inline]
    #[must_use]
    pub fn try_as_imgref_mut(&mut self) -> Option<imgref_1::ImgRefMut<'_, T>> {
        let elem_size = core::mem::size_of::<T>();
        if self.stride_bytes % elem_size != 0 {
            return None;
        }
        let stride_elems = self.stride_bytes / elem_size;
        let slice = bytemuck::try_cast_slice_mut::<u8, T>(self.data).ok()?;
        Some(imgref_1::ImgRefMut::new_stride(
            slice,
            self.width_elems as usize,
            self.height as usize,
            stride_elems,
        ))
    }
}

/// Iterator over disjoint mutable `&'a mut [T]` rows of a [`TypedGridViewMut<'a, T>`].
#[derive(Debug)]
pub struct TypedRowsMut<'a, T> {
    rem: &'a mut [u8],
    rows_left: usize,
    stride_bytes: usize,
    row_bytes: usize,
    _marker: PhantomData<&'a mut [T]>,
}

impl<'a, T: bytemuck::Pod> Iterator for TypedRowsMut<'a, T> {
    type Item = &'a mut [T];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.rows_left == 0 {
            return None;
        }
        self.rows_left -= 1;
        let mem = core::mem::take(&mut self.rem);
        let (row, rest) = mem.split_at_mut(self.row_bytes);
        if self.rows_left > 0 {
            self.rem = &mut rest[self.stride_bytes - self.row_bytes..];
        }
        Some(bytemuck::cast_slice_mut(row))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.rows_left, Some(self.rows_left))
    }
}

impl<T: bytemuck::Pod> DoubleEndedIterator for TypedRowsMut<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.rows_left == 0 {
            return None;
        }
        self.rows_left -= 1;
        let mem = core::mem::take(&mut self.rem);
        let start = self.rows_left * self.stride_bytes;
        if self.rows_left > 0 {
            let (head, tail) = mem.split_at_mut(start);
            let new_end = (self.rows_left - 1) * self.stride_bytes + self.row_bytes;
            self.rem = &mut head[..new_end];
            Some(bytemuck::cast_slice_mut(&mut tail[..self.row_bytes]))
        } else {
            Some(bytemuck::cast_slice_mut(&mut mem[..self.row_bytes]))
        }
    }
}

impl<T: bytemuck::Pod> ExactSizeIterator for TypedRowsMut<'_, T> {}
impl<T: bytemuck::Pod> FusedIterator for TypedRowsMut<'_, T> {}

/// Concrete color-agnostic owned 2D buffer of compile-time typed elements `T: Pod`
/// (e.g. `f32` error heatmaps, filter scratch, or numerical masks without fake `ColorSpace`).
pub struct TypedGridBuf<T> {
    storage: PixelStorage,
    byte_offset: usize,
    stride_bytes: usize,
    width_elems: u32,
    height: u32,
    _marker: PhantomData<T>,
}

impl<T> fmt::Debug for TypedGridBuf<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedGridBuf")
            .field("width_elements", &self.width_elems)
            .field("height", &self.height)
            .field("stride_bytes", &self.stride_bytes)
            .field("elem", &core::any::type_name::<T>())
            .finish()
    }
}

fn typed_grid_layout<T: bytemuck::Pod>(
    width: u32,
    height: u32,
    align: RowAlign,
) -> Result<(NonZeroU32, NonZeroU32, usize, usize, usize), At<BufferError>> {
    let elem_size = core::mem::size_of::<T>();
    let elem_align = core::mem::align_of::<T>();
    if elem_size == 0 {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
        return Err(err_at(BufferError::InvalidDimensions));
    };
    let row_bytes = (w.get() as usize)
        .checked_mul(elem_size)
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    let (stride_bytes, alloc_align) = match align {
        RowAlign::Tight => (row_bytes, elem_align),
        RowAlign::Cache64 | RowAlign::PixelCache64 => {
            let step = if matches!(align, RowAlign::PixelCache64) {
                lcm(elem_size, 64)
            } else {
                elem_align.max(64)
            };
            let mut s = row_bytes
                .checked_next_multiple_of(step)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            if s % 4096 == 0 {
                s = s
                    .checked_add(step)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            }
            (s, elem_align.max(64))
        }
        RowAlign::Samples(n) => {
            let step = (usize::from(n).max(1))
                .checked_mul(elem_size)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            let s = row_bytes
                .checked_next_multiple_of(step)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            (s, elem_align)
        }
    };
    let total = match align {
        RowAlign::Cache64 | RowAlign::PixelCache64 => (h.get() as usize)
            .checked_mul(stride_bytes)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
        _ => required_bytes(h.get(), stride_bytes, row_bytes).map_err(err_at)?,
    };
    Ok((w, h, stride_bytes, alloc_align, total))
}

impl<T: bytemuck::Pod + Send + Sync + 'static> TypedGridBuf<T> {
    /// Allocate a tightly packed zeroed typed 2D grid.
    pub fn new(width: u32, height: u32) -> Result<Self, At<BufferError>> {
        Self::new_aligned(width, height, RowAlign::Tight)
    }

    /// Allocate a zeroed typed 2D grid with explicit row alignment.
    pub fn new_aligned(width: u32, height: u32, align: RowAlign) -> Result<Self, At<BufferError>> {
        let (w, h, stride_bytes, alloc_align, total) =
            typed_grid_layout::<T>(width, height, align)?;
        let storage =
            PixelStorage::zeroed_aligned(alloc_align, total).map_err(|e| err_at(e.into()))?;
        Ok(Self {
            storage,
            byte_offset: 0,
            stride_bytes,
            width_elems: w.get(),
            height: h.get(),
            _marker: PhantomData,
        })
    }

    /// Allocate a tightly packed zeroed typed 2D grid using a custom Rust 1.100+
    /// [`core::alloc::Allocator`].
    #[cfg(feature = "allocator-api")]
    #[inline]
    pub fn new_in<A: core::alloc::Allocator + Send + Sync + 'static>(
        width: u32,
        height: u32,
        alloc: A,
    ) -> Result<Self, At<BufferError>> {
        Self::new_aligned_in(width, height, RowAlign::Tight, alloc)
    }

    /// Allocate a zeroed typed 2D grid with explicit [`RowAlign`] using a custom Rust 1.100+
    /// [`core::alloc::Allocator`].
    #[cfg(feature = "allocator-api")]
    pub fn new_aligned_in<A: core::alloc::Allocator + Send + Sync + 'static>(
        width: u32,
        height: u32,
        align: RowAlign,
        alloc: A,
    ) -> Result<Self, At<BufferError>> {
        let elem_size = core::mem::size_of::<T>();
        let elem_align = core::mem::align_of::<T>();
        if elem_size == 0 {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        let row_bytes = (w.get() as usize)
            .checked_mul(elem_size)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let (stride_bytes, alloc_align) = match align {
            RowAlign::Tight => (row_bytes, elem_align),
            RowAlign::Cache64 | RowAlign::PixelCache64 => {
                let step = if matches!(align, RowAlign::PixelCache64) {
                    lcm(elem_size, 64)
                } else {
                    elem_align.max(64)
                };
                let mut s = row_bytes
                    .checked_next_multiple_of(step)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                if s % 4096 == 0 {
                    s = s
                        .checked_add(step)
                        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                }
                (s, 64)
            }
            RowAlign::Samples(n) => {
                let step = (usize::from(n).max(1))
                    .checked_mul(elem_size)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let s = row_bytes
                    .checked_next_multiple_of(step)
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                (s, elem_align)
            }
        };
        let total = (h.get() as usize)
            .checked_mul(stride_bytes)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let storage = PixelStorage::zeroed_aligned_in(alloc_align, total, alloc)
            .map_err(|e| err_at(e.into()))?;
        Ok(Self {
            storage,
            byte_offset: 0,
            stride_bytes,
            width_elems: w.get(),
            height: h.get(),
            _marker: PhantomData,
        })
    }

    /// Adopt a tightly packed `Vec<T>` zero-copy.
    pub fn from_vec(data: Vec<T>, width: u32, height: u32) -> Result<Self, At<BufferError>> {
        Self::from_vec_strided(data, width, height, SampleStride(width as usize))
    }

    /// Adopt a tightly packed `Vec<T, A>` backed by a custom [`core::alloc::Allocator`] zero-copy
    /// (recoverable via [`Self::into_vec_in_zero_copy`]).
    #[cfg(feature = "allocator-api")]
    pub fn from_vec_in<A: core::alloc::Allocator + Send + Sync + 'static>(
        data: Vec<T, A>,
        width: u32,
        height: u32,
    ) -> Result<Self, At<BufferError>> {
        let elem_size = core::mem::size_of::<T>();
        let elem_align = core::mem::align_of::<T>();
        if elem_size == 0 {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let stride_bytes = (width as usize)
            .checked_mul(elem_size)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let raw: &[u8] = bytemuck::cast_slice(&data);
        let (w, h, _, _) = validate_strided_geometry(
            raw.len(),
            raw.as_ptr(),
            width,
            height,
            stride_bytes,
            elem_size,
            elem_align,
        )?;
        let storage = PixelStorage::adopt_vec_in(data, elem_align)
            .map_err(|_| err_at(BufferError::AlignmentViolation))?;
        Ok(Self {
            storage,
            byte_offset: 0,
            stride_bytes,
            width_elems: w.get(),
            height: h.get(),
            _marker: PhantomData,
        })
    }

    /// Adopt a strided `Vec<T>` zero-copy.
    pub fn from_vec_strided(
        data: Vec<T>,
        width: u32,
        height: u32,
        stride: SampleStride,
    ) -> Result<Self, At<BufferError>> {
        let elem_size = core::mem::size_of::<T>();
        let elem_align = core::mem::align_of::<T>();
        if elem_size == 0 {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let stride_bytes = stride
            .0
            .checked_mul(elem_size)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let raw: &[u8] = bytemuck::cast_slice(&data);
        let (w, h, _, _) = validate_strided_geometry(
            raw.len(),
            raw.as_ptr(),
            width,
            height,
            stride_bytes,
            elem_size,
            elem_align,
        )?;
        let storage = PixelStorage::adopt_vec(data, elem_align)
            .map_err(|_| err_at(BufferError::AlignmentViolation))?;
        Ok(Self {
            storage,
            byte_offset: 0,
            stride_bytes,
            width_elems: w.get(),
            height: h.get(),
            _marker: PhantomData,
        })
    }

    /// Copy from a strided slice `&[T]` into a freshly allocated tight `TypedGridBuf<T>`.
    pub fn from_slice_strided(
        data: &[T],
        width: u32,
        height: u32,
        stride: SampleStride,
    ) -> Result<Self, At<BufferError>> {
        let view = TypedGridView::from_slice_strided(data, width, height, stride)?;
        let mut out = Self::new(width, height)?;
        for (src, dst) in view.rows().zip(out.rows_mut()) {
            dst.copy_from_slice(src);
        }
        Ok(out)
    }

    /// Active elements per row.
    #[inline]
    #[must_use]
    pub const fn width_elements(&self) -> u32 {
        self.width_elems
    }

    /// Alias for [`Self::width_elements`].
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width_elems
    }

    /// Active row count.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// `(width_elements, height)`.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width_elems, self.height)
    }

    /// Byte distance between consecutive rows.
    #[inline]
    #[must_use]
    pub const fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    /// Active bytes per row.
    #[inline]
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        (self.width_elems as usize) * core::mem::size_of::<T>()
    }

    /// Borrow as a 32-byte `Copy` covariant [`TypedGridView<'_, T>`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> TypedGridView<'_, T> {
        let req = required_bytes(self.height, self.stride_bytes, self.row_bytes())
            .expect("validated TypedGridBuf");
        TypedGridView {
            data: &self.storage.as_bytes()[self.byte_offset..self.byte_offset + req],
            stride_bytes: self.stride_bytes,
            width_elems: self.width_elems,
            height: self.height,
            _marker: PhantomData,
        }
    }

    /// Borrow as an exclusive mutable [`TypedGridViewMut<'_, T>`].
    #[inline]
    pub fn as_view_mut(&mut self) -> TypedGridViewMut<'_, T> {
        let req = required_bytes(self.height, self.stride_bytes, self.row_bytes())
            .expect("validated TypedGridBuf");
        let bytes = self
            .storage
            .try_cow_bytes_mut()
            .expect("TypedGridBuf CoW allocation failed");
        TypedGridViewMut {
            data: &mut bytes[self.byte_offset..self.byte_offset + req],
            stride_bytes: self.stride_bytes,
            width_elems: self.width_elems,
            height: self.height,
            _marker: PhantomData,
        }
    }

    /// Immutable access to row `y`.
    #[inline]
    #[must_use]
    pub fn row(&self, y: u32) -> &[T] {
        self.as_view().row(y)
    }

    /// Mutable access to row `y`.
    #[inline]
    #[must_use]
    pub fn row_mut(&mut self, y: u32) -> &mut [T] {
        assert!(
            y < self.height,
            "row index {y} out of bounds for height {}",
            self.height
        );
        let rb = self.row_bytes();
        let start = self.byte_offset + (y as usize) * self.stride_bytes;
        let bytes = self
            .storage
            .try_cow_bytes_mut()
            .expect("TypedGridBuf CoW allocation failed");
        bytemuck::cast_slice_mut(&mut bytes[start..start + rb])
    }

    /// Iterate over immutable `&[T]` rows.
    #[inline]
    pub fn rows(&self) -> TypedRows<'_, T> {
        self.as_view().rows()
    }

    /// Iterate over disjoint mutable `&mut [T]` rows.
    #[inline]
    pub fn rows_mut(&mut self) -> TypedRowsMut<'_, T> {
        let req = required_bytes(self.height, self.stride_bytes, self.row_bytes())
            .expect("validated TypedGridBuf");
        let rb = self.row_bytes();
        let stride = self.stride_bytes;
        let h = self.height as usize;
        let off = self.byte_offset;
        let bytes = self
            .storage
            .try_cow_bytes_mut()
            .expect("TypedGridBuf CoW allocation failed");
        TypedRowsMut {
            rem: &mut bytes[off..off + req],
            rows_left: h,
            stride_bytes: stride,
            row_bytes: rb,
            _marker: PhantomData,
        }
    }

    /// Recover the underlying `Vec<T>` strictly zero-copy when tightly contiguous and alignment-compatible.
    #[allow(clippy::result_large_err)]
    pub fn into_vec_zero_copy(self) -> Result<Vec<T>, Self> {
        if self.byte_offset != 0 || (self.height > 1 && self.stride_bytes != self.row_bytes()) {
            return Err(self);
        }
        let Self {
            storage,
            byte_offset,
            stride_bytes,
            width_elems,
            height,
            _marker,
        } = self;
        storage.into_vec_zero_copy::<T>().map_err(|storage| Self {
            storage,
            byte_offset,
            stride_bytes,
            width_elems,
            height,
            _marker,
        })
    }

    /// Recover the underlying `Vec<T, A>` strictly zero-copy when adopted via [`Self::from_vec_in`].
    #[cfg(feature = "allocator-api")]
    #[allow(clippy::result_large_err)]
    pub fn into_vec_in_zero_copy<A: core::alloc::Allocator + 'static>(
        self,
    ) -> Result<Vec<T, A>, Self> {
        if self.byte_offset != 0 || (self.height > 1 && self.stride_bytes != self.row_bytes()) {
            return Err(self);
        }
        let Self {
            storage,
            byte_offset,
            stride_bytes,
            width_elems,
            height,
            _marker,
        } = self;
        storage
            .into_vec_in_zero_copy::<T, A>()
            .map_err(|storage| Self {
                storage,
                byte_offset,
                stride_bytes,
                width_elems,
                height,
                _marker,
            })
    }

    /// Internal constructor from an existing validated storage slab.
    #[inline]
    pub(crate) fn from_raw_parts(
        storage: PixelStorage,
        byte_offset: usize,
        stride_bytes: usize,
        width_elems: u32,
        height: u32,
    ) -> Self {
        Self {
            storage,
            byte_offset,
            stride_bytes,
            width_elems,
            height,
            _marker: PhantomData,
        }
    }
}

impl<T: bytemuck::Pod + Send + Sync + 'static> Clone for TypedGridBuf<T> {
    fn clone(&self) -> Self {
        Self {
            storage: self.storage.clone(),
            byte_offset: self.byte_offset,
            stride_bytes: self.stride_bytes,
            width_elems: self.width_elems,
            height: self.height,
            _marker: PhantomData,
        }
    }
}
