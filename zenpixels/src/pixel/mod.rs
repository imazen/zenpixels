//! Concrete, covariant interleaved color pixel carriers (`PixelBuf`, `PixelView<'a>`,
//! `PixelViewMut<'a>`, `BandView<'a>`, `BandViewMut<'a>`, `PixelCow<'a>`) with intrinsic
//! 16 MiB band support, scanline-first `.rows()` / `.rows_mut()`, `.bands()` / `.bands_mut()`,
//! `.with_format()`, and `.as_strided() -> Option<(&[u8], usize)>`.

mod buf;
mod traits;
mod view;

pub use buf::PixelBuf;
pub use traits::{PixelSink, PixelSource};
pub use view::{PixelView, PixelViewMut};

use alloc::sync::Arc;
use core::iter::FusedIterator;
use core::marker::PhantomData;
use whereat::At;

use crate::bands::{OwnedBand, Rows, RowsMut, ViewBacking, ViewMutBacking};
use crate::claims::SampleClaims;
use crate::color::{ColorOrigin, HdrMetadata, PixelFormat};
use crate::layout::PixelRect;
use crate::orientation::Orientation;
use crate::pixel_ops::{
    BitPackingAccess, BufferError, check_storage_sample, check_typed_element, err_at,
};
use crate::plane::{PixelElement, TypedGridView, TypedGridViewMut};
use crate::storage::{PixelStorage, StorageSample};

/// Private zero-alloc format slot inside borrowed views (never exposed publicly).
///
/// Borrowing from `PixelBuf::as_view()` uses `Borrowed(&self.format)` with **0 atomic refcount
/// ops** even for ICC/RgbCustom formats, while standalone views constructed with an owned
/// `PixelFormat` or `view.with_format(spec)` use `Owned(PixelFormat)` with **0 heap allocations**
/// and never entangle the view lifetime `'a` with a local format variable!
#[derive(Clone, Debug)]
pub(crate) enum FormatSlot<'a> {
    Borrowed(&'a PixelFormat),
    Owned(PixelFormat),
}

impl<'a> FormatSlot<'a> {
    #[inline]
    pub(crate) fn as_format(&self) -> &PixelFormat {
        match self {
            Self::Borrowed(f) => f,
            Self::Owned(f) => f,
        }
    }

    #[inline]
    pub(crate) fn from_cow(format: alloc::borrow::Cow<'a, PixelFormat>) -> Self {
        match format {
            alloc::borrow::Cow::Borrowed(f) => Self::Borrowed(f),
            alloc::borrow::Cow::Owned(f) => Self::Owned(f),
        }
    }

    #[inline]
    pub(crate) fn reborrow(&self) -> FormatSlot<'_> {
        FormatSlot::Borrowed(self.as_format())
    }
}

/// Private zero-alloc HDR metadata slot inside borrowed views.
#[derive(Clone, Debug, Default)]
pub(crate) enum HdrSlot<'a> {
    #[default]
    Empty,
    Borrowed(&'a HdrMetadata),
    Owned(Arc<HdrMetadata>),
}

impl<'a> HdrSlot<'a> {
    #[inline]
    pub(crate) fn from_owned(hdr: HdrMetadata) -> Self {
        if hdr.is_empty() {
            Self::Empty
        } else {
            Self::Owned(Arc::new(hdr))
        }
    }

    #[inline]
    pub(crate) fn from_option_ref(hdr: Option<&'a HdrMetadata>) -> Self {
        match hdr {
            Some(h) if !h.is_empty() => Self::Borrowed(h),
            _ => Self::Empty,
        }
    }

    #[inline]
    pub(crate) fn as_ref(&self) -> Option<&HdrMetadata> {
        match self {
            Self::Empty => None,
            Self::Borrowed(h) => Some(h),
            Self::Owned(h) => Some(h.as_ref()),
        }
    }

    #[inline]
    pub(crate) fn reborrow(&self) -> HdrSlot<'_> {
        match self {
            Self::Empty => HdrSlot::Empty,
            Self::Borrowed(h) => HdrSlot::Borrowed(h),
            Self::Owned(h) => HdrSlot::Borrowed(h.as_ref()),
        }
    }
}

/// Private zero-alloc container provenance slot inside borrowed views.
#[derive(Clone, Debug, Default)]
pub(crate) enum OriginSlot<'a> {
    #[default]
    Empty,
    Borrowed(&'a ColorOrigin),
    Owned(Arc<ColorOrigin>),
}

impl<'a> OriginSlot<'a> {
    #[inline]
    pub(crate) fn from_option_ref(origin: Option<&'a ColorOrigin>) -> Self {
        match origin {
            Some(o) => Self::Borrowed(o),
            None => Self::Empty,
        }
    }

    #[inline]
    pub(crate) fn as_ref(&self) -> Option<&ColorOrigin> {
        match self {
            Self::Empty => None,
            Self::Borrowed(o) => Some(o),
            Self::Owned(o) => Some(o),
        }
    }

    #[inline]
    pub(crate) fn reborrow(&self) -> OriginSlot<'_> {
        match self {
            Self::Empty => OriginSlot::Empty,
            Self::Borrowed(o) => OriginSlot::Borrowed(o),
            Self::Owned(o) => OriginSlot::Borrowed(o),
        }
    }
}

/// Current buffer geometry and metadata passed to the closure in [`PixelBuf::transform_in_place`].
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct InPlaceTransformInput<'a> {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in rows.
    pub height: u32,
    /// Current row stride in bytes.
    pub stride_bytes: usize,
    /// Current pixel format (layout + color space).
    pub format: &'a PixelFormat,
    /// Current container color provenance.
    pub origin: &'a ColorOrigin,
    /// Attached sample claims present before the in-place transform begins.
    pub claims: SampleClaims,
}

impl<'a> InPlaceTransformInput<'a> {
    /// Construct an [`InPlaceTransformInput`].
    #[inline]
    #[must_use]
    pub const fn new(
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: &'a PixelFormat,
        origin: &'a ColorOrigin,
        claims: SampleClaims,
    ) -> Self {
        Self {
            width,
            height,
            stride_bytes,
            format,
            origin,
            claims,
        }
    }
}

/// Replacement stride and metadata returned by the closure in [`PixelBuf::transform_in_place`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct InPlaceTransformOutput {
    /// New row stride in bytes (must fit within existing storage and satisfy alignment).
    pub stride_bytes: usize,
    /// New pixel format (layout + color space).
    pub format: PixelFormat,
    /// New container color provenance.
    pub origin: ColorOrigin,
    /// New sample claims for the transformed pixels.
    pub claims: SampleClaims,
}

impl InPlaceTransformOutput {
    /// Construct an [`InPlaceTransformOutput`].
    #[inline]
    #[must_use]
    pub const fn new(
        stride_bytes: usize,
        format: PixelFormat,
        origin: ColorOrigin,
        claims: SampleClaims,
    ) -> Self {
        Self {
            stride_bytes,
            format,
            origin,
            claims,
        }
    }
}

/// Outcome returned by the closure passed to [`PixelBuf::transform_in_place`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum InPlaceTransformDecision {
    /// Leave the buffer's format, stride, origin, and attached claims unchanged.
    Unchanged,
    /// Atomically validate and adopt the new stride, format, origin, and sample claims.
    Updated(InPlaceTransformOutput),
}

/// Decomposed parts returned by [`PixelBuf::into_parts`] (for single-slab buffers).
#[derive(Debug)]
#[non_exhaustive]
pub struct PixelBufParts {
    /// Underlying alignment-exact storage.
    pub storage: PixelStorage,
    /// Byte offset of `(0, 0)` within `storage.as_bytes()`.
    pub byte_offset: usize,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in rows.
    pub height: u32,
    /// Byte stride between rows.
    pub stride_bytes: usize,
    /// Pixel format (layout + color space).
    pub format: PixelFormat,
    /// Descriptive HDR metadata.
    pub hdr: HdrMetadata,
    /// Container provenance.
    pub origin: ColorOrigin,
    /// Pending EXIF display orientation.
    pub orientation: Orientation,
}

/// Borrowed-or-owned interleaved pixel carrier (covariant in `'a`).
#[derive(Clone, Debug)]
pub enum PixelCow<'a> {
    /// Zero-copy borrowed pixels.
    Borrowed(PixelView<'a>),
    /// Owned pixel buffer.
    Owned(PixelBuf),
}

impl<'a> PixelCow<'a> {
    /// Borrow uniformly as a [`PixelView<'_>`] with zero allocation.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> PixelView<'_> {
        match self {
            Self::Borrowed(v) => v.reborrow(),
            Self::Owned(b) => b.as_view(),
        }
    }

    /// Consume into an owned [`PixelBuf`], copying only if borrowed.
    #[inline]
    pub fn into_owned(self) -> Result<PixelBuf, At<BufferError>> {
        match self {
            Self::Borrowed(v) => v.to_tight_buf(),
            Self::Owned(b) => Ok(b),
        }
    }

    /// Width in pixels.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        match self {
            Self::Borrowed(v) => v.width(),
            Self::Owned(b) => b.width(),
        }
    }

    /// Height in rows.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        match self {
            Self::Borrowed(v) => v.height(),
            Self::Owned(b) => b.height(),
        }
    }

    /// Authoritative pixel format.
    #[inline]
    #[must_use]
    pub fn format(&self) -> &PixelFormat {
        match self {
            Self::Borrowed(v) => v.format(),
            Self::Owned(b) => b.format(),
        }
    }

    /// Whether this carrier borrows pixels without owning an allocation.
    #[inline]
    #[must_use]
    pub const fn is_borrowed(&self) -> bool {
        matches!(self, Self::Borrowed(_))
    }
}

impl<'a> From<PixelView<'a>> for PixelCow<'a> {
    #[inline]
    fn from(v: PixelView<'a>) -> Self {
        Self::Borrowed(v)
    }
}

impl<'a> From<&'a PixelBuf> for PixelCow<'a> {
    #[inline]
    fn from(b: &'a PixelBuf) -> Self {
        Self::Borrowed(b.as_view())
    }
}

impl From<PixelBuf> for PixelCow<'static> {
    #[inline]
    fn from(b: PixelBuf) -> Self {
        Self::Owned(b)
    }
}

/// Guaranteed single contiguous strided slab borrowed from a [`PixelBuf`] / [`PixelView<'a>`].
///
/// Always single-slab: [`Self::as_bytes`] and [`Self::stride_bytes`] are **infallible**.
/// Normal single-slab images yield 1 `BandView` covering `0..height`; gigapixel banded
/// images yield `N` `BandView`s with monotonically increasing `start_y()`.
#[derive(Clone, Debug)]
pub struct BandView<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) stride_bytes: usize,
    pub(crate) start_y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: FormatSlot<'a>,
    pub(crate) claims: SampleClaims,
    pub(crate) hdr: HdrSlot<'a>,
    pub(crate) origin: OriginSlot<'a>,
    pub(crate) orientation: Orientation,
}

impl<'a> BandView<'a> {
    /// Starting row index relative to the parent frame/view.
    #[inline]
    #[must_use]
    pub const fn start_y(&self) -> u32 {
        self.start_y
    }

    /// Active width in pixels.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Active row count in this band.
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

    /// Active pixel format.
    #[inline]
    #[must_use]
    pub fn format(&self) -> &PixelFormat {
        self.format.as_format()
    }

    /// Active bytes in one row (`width * bytes_per_pixel`).
    #[inline]
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        (self.width as usize) * self.format.as_format().layout().bytes_per_pixel()
    }

    /// Tight (unpadded) active byte footprint of this band (`row_bytes() * height()`).
    #[inline]
    #[must_use]
    pub fn tight_byte_len(&self) -> usize {
        self.row_bytes() * (self.height as usize)
    }

    /// Infallible byte distance between consecutive rows of this contiguous slab.
    #[inline]
    #[must_use]
    pub const fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    /// Infallible trimmed contiguous strided bytes of this slab.
    #[inline]
    #[must_use]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.data
    }

    /// Attached sample claims.
    #[inline]
    #[must_use]
    pub const fn attached_claims(&self) -> SampleClaims {
        self.claims
    }

    /// Descriptive HDR metadata.
    #[inline]
    #[must_use]
    pub fn hdr(&self) -> HdrMetadata {
        self.hdr.as_ref().cloned().unwrap_or_default()
    }

    /// Borrow HDR metadata if non-empty.
    #[inline]
    #[must_use]
    pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
        self.hdr.as_ref()
    }

    /// Borrow original container provenance if attached.
    #[inline]
    #[must_use]
    pub fn origin(&self) -> Option<&ColorOrigin> {
        self.origin.as_ref()
    }

    /// Pending orientation.
    #[inline]
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// Active bytes of row `y` (0-based within this band) with `'a` lifetime.
    #[inline]
    #[must_use]
    pub fn row(&self, y: u32) -> &'a [u8] {
        assert!(y < self.height, "row index {y} out of bounds");
        let start = (y as usize) * self.stride_bytes;
        &self.data[start..start + self.row_bytes()]
    }

    /// Iterate active `&'a [u8]` scanlines of this band (padding stripped).
    #[inline]
    #[must_use]
    pub fn rows(&self) -> Rows<'a> {
        Rows::new(
            ViewBacking::Single {
                data: self.data,
                stride_bytes: self.stride_bytes,
            },
            self.height,
            self.row_bytes(),
        )
    }

    /// Slice a contiguous horizontal sub-band without shortening `'a`.
    #[inline]
    pub(crate) fn sub_rows_owned(
        mut self,
        local_y: u32,
        row_count: u32,
        new_start_y: u32,
    ) -> BandView<'a> {
        let rb = self.row_bytes();
        let start = (local_y as usize) * self.stride_bytes;
        let len = if row_count == 0 {
            0
        } else {
            ((row_count - 1) as usize) * self.stride_bytes + rb
        };
        self.data = &self.data[start..start + len];
        self.start_y = new_start_y;
        self.height = row_count;
        self
    }

    /// Zero-copy rectangular crop of this contiguous band (`rect.y` is band-local).
    pub fn crop(&self, rect: PixelRect) -> Result<BandView<'a>, At<BufferError>> {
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
        let bpp = self.format.as_format().layout().bytes_per_pixel();
        let x_off = (rect.x as usize) * bpp;
        let new_rb = (rect.width as usize) * bpp;
        let start = (rect.y as usize) * self.stride_bytes + x_off;
        let len = ((rect.height - 1) as usize) * self.stride_bytes + new_rb;
        Ok(BandView {
            data: &self.data[start..start + len],
            stride_bytes: self.stride_bytes,
            start_y: self.start_y + rect.y,
            width: rect.width,
            height: rect.height,
            format: self.format.clone(),
            claims: self.claims,
            hdr: self.hdr.clone(),
            origin: self.origin.clone(),
            orientation: self.orientation,
        })
    }

    /// Zero-copy horizontal sub-band (`local_y..local_y + row_count`).
    #[inline]
    pub fn sub_rows(&self, local_y: u32, row_count: u32) -> Result<BandView<'a>, At<BufferError>> {
        self.crop(PixelRect::new(0, local_y, self.width, row_count))
    }

    /// View this single-slab band as a [`PixelView<'a>`].
    #[inline]
    #[must_use]
    pub fn into_pixel_view(self) -> PixelView<'a> {
        PixelView {
            backing: ViewBacking::Single {
                data: self.data,
                stride_bytes: self.stride_bytes,
            },
            width: self.width,
            height: self.height,
            format: self.format,
            claims: self.claims,
            hdr: self.hdr,
            origin: self.origin,
            orientation: self.orientation,
        }
    }

    /// Borrow this single-slab band as a [`PixelView<'_>`].
    #[inline]
    #[must_use]
    pub fn as_pixel_view(&self) -> PixelView<'_> {
        PixelView {
            backing: ViewBacking::Single {
                data: self.data,
                stride_bytes: self.stride_bytes,
            },
            width: self.width,
            height: self.height,
            format: self.format.reborrow(),
            claims: self.claims,
            hdr: self.hdr.reborrow(),
            origin: self.origin.reborrow(),
            orientation: self.orientation,
        }
    }

    /// Narrow to a 32-byte `Copy` covariant [`TypedGridView<'a, P>`].
    ///
    /// Checks `align_of::<P>()` (accepting 100% of `RowAlign::Cache64` 3-channel RGB widths!).
    pub fn try_typed_grid<P: PixelElement>(&self) -> Result<TypedGridView<'a, P>, At<BufferError>> {
        let layout = self.format.as_format().layout();
        check_typed_element::<P>(layout, BitPackingAccess::Fail)?;
        if core::mem::size_of::<P>() != layout.bytes_per_pixel() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        TypedGridView::from_checked_bytes(self.data, self.width, self.height, self.stride_bytes)
    }

    /// Narrow to a 32-byte `Copy` covariant [`TypedGridView<'a, S>`] for full-width scalar samples.
    pub fn try_sample_grid<S: StorageSample>(
        &self,
    ) -> Result<TypedGridView<'a, S>, At<BufferError>> {
        let layout = self.format.as_format().layout();
        check_storage_sample::<S>(layout, BitPackingAccess::Fail)?;
        let width_elems = self
            .width
            .checked_mul(layout.channels() as u32)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        TypedGridView::from_checked_bytes(self.data, width_elems, self.height, self.stride_bytes)
    }

    /// Narrow to a 32-byte `Copy` covariant [`TypedGridView<'a, S>`] for raw storage words.
    pub fn try_raw_word_grid<S: StorageSample>(
        &self,
    ) -> Result<TypedGridView<'a, S>, At<BufferError>> {
        let layout = self.format.as_format().layout();
        check_storage_sample::<S>(layout, BitPackingAccess::PassThrough)?;
        let elems_per_px = if layout.packing().is_packed_word() {
            1u32
        } else {
            layout.channels() as u32
        };
        let width_elems = self
            .width
            .checked_mul(elems_per_px)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        TypedGridView::from_checked_bytes(self.data, width_elems, self.height, self.stride_bytes)
    }
}

/// Guaranteed single contiguous mutable strided slab borrowed from a [`PixelBuf`] / [`PixelViewMut<'a>`].
#[derive(Debug)]
pub struct BandViewMut<'a> {
    pub(crate) data: &'a mut [u8],
    pub(crate) stride_bytes: usize,
    pub(crate) start_y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: FormatSlot<'a>,
}

impl<'a> BandViewMut<'a> {
    /// Starting row index relative to the parent frame/view.
    #[inline]
    #[must_use]
    pub const fn start_y(&self) -> u32 {
        self.start_y
    }

    /// Active width in pixels.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Active row count.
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

    /// Active pixel format.
    #[inline]
    #[must_use]
    pub fn format(&self) -> &PixelFormat {
        self.format.as_format()
    }

    /// Active bytes per row.
    #[inline]
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        (self.width as usize) * self.format.as_format().layout().bytes_per_pixel()
    }

    /// Tight (unpadded) active byte footprint of this band (`row_bytes() * height()`).
    #[inline]
    #[must_use]
    pub fn tight_byte_len(&self) -> usize {
        self.row_bytes() * (self.height as usize)
    }

    /// Infallible byte stride of this contiguous slab.
    #[inline]
    #[must_use]
    pub const fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    /// Infallible immutable trimmed strided bytes.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.data
    }

    /// Infallible mutable trimmed strided bytes.
    #[inline]
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.data
    }

    /// Borrow as an immutable [`BandView<'_>`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> BandView<'_> {
        BandView {
            data: self.data,
            stride_bytes: self.stride_bytes,
            start_y: self.start_y,
            width: self.width,
            height: self.height,
            format: self.format.reborrow(),
            claims: SampleClaims::NONE,
            hdr: HdrSlot::Empty,
            origin: OriginSlot::Empty,
            orientation: Orientation::Identity,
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

    /// Zero-copy mutable rectangular crop of this contiguous band (`rect.y` is band-local).
    pub fn crop_mut(&mut self, rect: PixelRect) -> Result<BandViewMut<'_>, At<BufferError>> {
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
        let bpp = self.format.as_format().layout().bytes_per_pixel();
        let x_off = (rect.x as usize) * bpp;
        let new_rb = (rect.width as usize) * bpp;
        let start = (rect.y as usize) * self.stride_bytes + x_off;
        let len = ((rect.height - 1) as usize) * self.stride_bytes + new_rb;
        Ok(BandViewMut {
            data: &mut self.data[start..start + len],
            stride_bytes: self.stride_bytes,
            start_y: self.start_y + rect.y,
            width: rect.width,
            height: rect.height,
            format: self.format.reborrow(),
        })
    }

    /// Zero-copy mutable horizontal sub-band (`local_y..local_y + row_count`).
    #[inline]
    pub fn sub_rows_mut(
        &mut self,
        local_y: u32,
        row_count: u32,
    ) -> Result<BandViewMut<'_>, At<BufferError>> {
        self.crop_mut(PixelRect::new(0, local_y, self.width, row_count))
    }

    /// Narrow to a mutable [`TypedGridViewMut<'_, P>`].
    pub fn try_typed_grid_mut<P: PixelElement>(
        &mut self,
    ) -> Result<TypedGridViewMut<'_, P>, At<BufferError>> {
        let layout = self.format.as_format().layout();
        check_typed_element::<P>(layout, BitPackingAccess::Fail)?;
        if core::mem::size_of::<P>() != layout.bytes_per_pixel() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        TypedGridViewMut::from_checked_bytes_mut(
            self.data,
            self.width,
            self.height,
            self.stride_bytes,
        )
    }
}

/// Iterator over contiguous [`BandView<'a>`] slabs of a [`PixelView<'a>`] or [`PixelBuf`].
#[derive(Clone, Debug)]
pub struct Bands<'a> {
    pub(crate) backing: ViewBacking<'a>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: FormatSlot<'a>,
    pub(crate) claims: SampleClaims,
    pub(crate) hdr: HdrSlot<'a>,
    pub(crate) origin: OriginSlot<'a>,
    pub(crate) orientation: Orientation,
    pub(crate) next_idx: usize,
    pub(crate) end_idx: usize,
}

impl<'a> Iterator for Bands<'a> {
    type Item = BandView<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let rb = (self.width as usize) * self.format.as_format().layout().bytes_per_pixel();
        while self.next_idx < self.end_idx {
            let idx = self.next_idx;
            self.next_idx += 1;
            if let Some((start_y, bh, data, stride_bytes)) =
                self.backing.band_slice(idx, self.height, rb)
            {
                return Some(BandView {
                    data,
                    stride_bytes,
                    start_y,
                    width: self.width,
                    height: bh,
                    format: self.format.clone(),
                    claims: self.claims,
                    hdr: self.hdr.clone(),
                    origin: self.origin.clone(),
                    orientation: self.orientation,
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

impl ExactSizeIterator for Bands<'_> {}
impl FusedIterator for Bands<'_> {}

/// Iterator over contiguous mutable [`BandViewMut<'a>`] slabs of a [`PixelViewMut<'a>`] or [`PixelBuf`].
#[derive(Debug)]
pub struct BandsMut<'a> {
    pub(crate) single: Option<(&'a mut [u8], usize)>,
    pub(crate) bands: &'a mut [OwnedBand],
    pub(crate) crop_x_bytes: usize,
    pub(crate) base_y: u32,
    pub(crate) end_y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: FormatSlot<'a>,
}

impl<'a> Iterator for BandsMut<'a> {
    type Item = BandViewMut<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some((data, stride_bytes)) = self.single.take() {
            return Some(BandViewMut {
                data,
                stride_bytes,
                start_y: 0,
                width: self.width,
                height: self.height,
                format: self.format.clone(),
            });
        }
        let rb = (self.width as usize) * self.format.as_format().layout().bytes_per_pixel();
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
            return Some(BandViewMut {
                data,
                stride_bytes: stride,
                start_y: b_start - self.base_y,
                width: self.width,
                height: rows,
                format: self.format.clone(),
            });
        }
    }
}

impl FusedIterator for BandsMut<'_> {}

/// Typed immutable scanline iterator yielding `&'a [P]` rows (element compatibility and alignment
/// checked once at iterator creation).
#[derive(Clone, Debug)]
pub struct RowsAs<'a, P> {
    pub(crate) inner: Rows<'a>,
    pub(crate) _marker: PhantomData<&'a [P]>,
}

impl<'a, P: bytemuck::Pod> Iterator for RowsAs<'a, P> {
    type Item = &'a [P];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(bytemuck::cast_slice)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<P: bytemuck::Pod> DoubleEndedIterator for RowsAs<'_, P> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(bytemuck::cast_slice)
    }
}

impl<P: bytemuck::Pod> ExactSizeIterator for RowsAs<'_, P> {}
impl<P: bytemuck::Pod> FusedIterator for RowsAs<'_, P> {}

/// Typed mutable scanline iterator yielding disjoint `&'a mut [P]` rows (checked once at creation).
#[derive(Debug)]
pub struct RowsAsMut<'a, P> {
    pub(crate) inner: RowsMut<'a>,
    pub(crate) _marker: PhantomData<&'a mut [P]>,
}

impl<'a, P: bytemuck::Pod> Iterator for RowsAsMut<'a, P> {
    type Item = &'a mut [P];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(bytemuck::cast_slice_mut)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<P: bytemuck::Pod> DoubleEndedIterator for RowsAsMut<'_, P> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(bytemuck::cast_slice_mut)
    }
}

impl<P: bytemuck::Pod> ExactSizeIterator for RowsAsMut<'_, P> {}
impl<P: bytemuck::Pod> FusedIterator for RowsAsMut<'_, P> {}
