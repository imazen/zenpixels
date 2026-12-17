//! Concrete, covariant borrowed interleaved pixel views (`PixelView<'a>`, `PixelViewMut<'a>`)
//! supporting both single-slab and intrinsically banded buffers with zero heap allocation.

use alloc::borrow::Cow;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::num::NonZeroU32;
use whereat::At;

use crate::bands::{Rows, RowsMut, ViewBacking, ViewMutBacking};
use crate::claims::{FloatClaims, SampleClaims};
use crate::color::{ColorOrigin, ColorSpace, HdrMetadata, PixelFormat};
use crate::layout::{PixelRect, RowAlign, SampleType};
use crate::orientation::Orientation;
use crate::pixel::{Bands, BandsMut, FormatSlot, HdrSlot, OriginSlot, PixelBuf, RowsAs, RowsAsMut};
use crate::pixel_ops::{
    BitPackingAccess, BitPackingRead, BitPackingTransform, BufferError, TypedElement,
    carve_aligned_bytes, cast_slice_err, check_storage_sample, check_typed_element, err_at,
    required_bytes, validate_geometry,
};
use crate::plane::{PixelElement, TypedGridView, TypedGridViewMut};
use crate::storage::StorageSample;

/// Concrete, covariant borrowed view over interleaved color pixels (single-slab or banded).
///
/// `'long` coerces automatically to `'short`. Prefer [`Self::rows`] for scanline loops,
/// [`Self::bands`] for streaming push codecs needing infallible `(as_bytes(), stride_bytes())`,
/// [`Self::as_strided`] when a single flat 2D slab is required, and [`Self::with_format`] to
/// reinterpret color metadata without touching pixels or stride.
#[derive(Clone, Debug)]
pub struct PixelView<'a> {
    pub(crate) backing: ViewBacking<'a>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: FormatSlot<'a>,
    pub(crate) claims: SampleClaims,
    pub(crate) hdr: HdrSlot<'a>,
    pub(crate) origin: OriginSlot<'a>,
    pub(crate) orientation: Orientation,
}

impl<'a> PixelView<'a> {
    /// Borrow strided bytes with checked dimensions, alignment, and length (**zero heap allocation**).
    ///
    /// Accepts either `&'a PixelFormat` (zero atomic refcount ops even for ICC formats) or an
    /// owned `PixelFormat` (`PixelFormat::RGB8_SRGB`).
    pub fn new(
        data: &'a [u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<Self, At<BufferError>> {
        let format = FormatSlot::from_cow(format.into());
        let (w, h, _, req) = validate_geometry(
            data.len(),
            data.as_ptr(),
            width,
            height,
            stride_bytes,
            format.as_format(),
        )?;
        Ok(Self {
            backing: ViewBacking::Single {
                data: &data[..req],
                stride_bytes,
            },
            width: w.get(),
            height: h.get(),
            format,
            claims: SampleClaims::NONE,
            hdr: HdrSlot::Empty,
            origin: OriginSlot::Empty,
            orientation: Orientation::Identity,
        })
    }

    /// Borrow tightly packed bytes (`stride = width * bytes_per_pixel`).
    #[inline]
    pub fn from_bytes(
        data: &'a [u8],
        width: u32,
        height: u32,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<Self, At<BufferError>> {
        let format: Cow<'a, PixelFormat> = format.into();
        let stride = (width as usize)
            .checked_mul(format.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::new(data, width, height, stride, format)
    }

    /// Borrow a tightly packed typed pixel or channel-array slice zero-copy.
    pub fn from_typed<P: TypedElement>(
        data: &'a [P],
        width: u32,
        height: u32,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<Self, At<BufferError>> {
        let format: Cow<'a, PixelFormat> = format.into();
        check_typed_element::<P>(format.layout(), BitPackingAccess::Fail)?;
        Self::from_bytes(bytemuck::cast_slice(data), width, height, format)
    }

    /// Borrow a tightly packed scalar sample slice zero-copy.
    pub fn from_samples<S: StorageSample>(
        data: &'a [S],
        width: u32,
        height: u32,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<Self, At<BufferError>> {
        let format: Cow<'a, PixelFormat> = format.into();
        check_storage_sample::<S>(format.layout(), BitPackingAccess::PassThrough)?;
        if format.layout().packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        Self::from_bytes(bytemuck::cast_slice(data), width, height, format)
    }

    /// Borrow a tightly packed typed pixel slice (`[u8; 3]`, `[f32; 4]`, `Rgbx`, `rgb::Rgb<u8>`, …)
    /// with explicit [`ColorSpace`].
    pub fn from_pixels_with_color<P: PixelElement>(
        data: &'a [P],
        width: u32,
        height: u32,
        color: ColorSpace,
    ) -> Result<Self, At<BufferError>> {
        let format = PixelFormat::new(P::LAYOUT, color)
            .map_err(|e| err_at(BufferError::InvalidFormat(*e.error())))?;
        Self::from_bytes(bytemuck::cast_slice(data), width, height, format)
    }

    /// Borrow any tightly packed POD slice zero-copy (explicit raw POD opt-in).
    pub fn from_pod_bytes<P: bytemuck::Pod + Send + Sync + 'static>(
        data: &'a [P],
        width: u32,
        height: u32,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<Self, At<BufferError>> {
        Self::from_bytes(bytemuck::cast_slice(data), width, height, format)
    }

    /// Re-borrow this view with zero atomic refcount ops.
    #[inline]
    #[must_use]
    pub fn reborrow(&self) -> PixelView<'_> {
        PixelView {
            backing: self.backing,
            width: self.width,
            height: self.height,
            format: self.format.reborrow(),
            claims: self.claims,
            hdr: self.hdr.reborrow(),
            origin: self.origin.reborrow(),
            orientation: self.orientation,
        }
    }

    /// Active width in pixels (`const fn`).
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

    /// `(width, height)` (`const fn`).
    #[inline]
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Authoritative pixel format.
    #[inline]
    #[must_use]
    pub fn format(&self) -> &PixelFormat {
        self.format.as_format()
    }

    /// Active bytes per row (`width * bytes_per_pixel`).
    #[inline]
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        (self.width as usize) * self.format().layout().bytes_per_pixel()
    }

    /// Tight (unpadded) active byte footprint (`row_bytes() * height()`).
    #[inline]
    #[must_use]
    pub fn tight_byte_len(&self) -> usize {
        self.row_bytes() * (self.height as usize)
    }

    /// Number of contiguous horizontal bands backing this view (`1` for single-slab).
    #[inline]
    #[must_use]
    pub const fn band_count(&self) -> usize {
        self.backing.band_count()
    }

    /// Whether this view spans multiple horizontal bands.
    #[inline]
    #[must_use]
    pub const fn is_banded(&self) -> bool {
        self.backing.band_count() > 1
    }

    /// Borrow `(data, stride_bytes)` when backed by a single contiguous slab (`band_count() == 1`).
    ///
    /// Couples the flat byte slice and row pitch in the type system so multi-band buffers cannot
    /// be accidentally indexed as a single flat 2D slab. For streaming codecs, iterate
    /// [`Self::bands`] instead (which gives infallible `as_bytes()` + `stride_bytes()` for 1..N bands).
    #[inline]
    #[must_use]
    pub fn as_strided(&self) -> Option<(&'a [u8], usize)> {
        self.backing.as_strided()
    }

    /// Relabel color on the existing layout without converting samples.
    /// Rejects incompatible models and alpha slots. Review retained HDR metadata
    /// when correcting a label, since the underlying samples have not changed.
    pub fn relabel_color(self, color: ColorSpace) -> Result<Self, At<BufferError>> {
        let format = PixelFormat::new(self.format().layout(), color)
            .map_err(|e| err_at(BufferError::InvalidFormat(*e.error())))?;
        self.relabel_format(format)
    }

    /// Alias for [`Self::relabel_format`]. Does not convert or reorder bytes.
    #[inline]
    pub fn with_format(
        self,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<Self, At<BufferError>> {
        self.relabel_format(format)
    }

    /// Reinterpret bytes with the same sample type, packing and pixel size.
    /// RGB to BGR changes what the bytes mean. Use a converter to swizzle.
    /// A color change clears color origin. HDR metadata stays attached.
    /// Layout, range, color model or alpha changes clear sample claims.
    pub fn relabel_format(
        mut self,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<Self, At<BufferError>> {
        let new_slot = FormatSlot::from_cow(format.into());
        let new_fmt = new_slot.as_format();
        let old = self.format();
        if old.layout().sample() != new_fmt.layout().sample()
            || old.layout().packing() != new_fmt.layout().packing()
            || old.layout().bytes_per_pixel() != new_fmt.layout().bytes_per_pixel()
        {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let color_changed = old.color() != new_fmt.color();
        let same_claims_domain = old.layout() == new_fmt.layout()
            && old.color().range() == new_fmt.color().range()
            && old.color().alpha() == new_fmt.color().alpha()
            && core::mem::discriminant(old.color()) == core::mem::discriminant(new_fmt.color());
        if !same_claims_domain {
            self.claims = SampleClaims::NONE;
        }
        if color_changed {
            self.origin = OriginSlot::Empty;
        }
        self.format = new_slot;
        Ok(self)
    }

    /// Attached sample claims.
    #[inline]
    #[must_use]
    pub const fn attached_claims(&self) -> SampleClaims {
        self.claims
    }

    /// Descriptive HDR metadata by value.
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

    /// Borrow container color provenance if attached.
    #[inline]
    #[must_use]
    pub fn origin(&self) -> Option<&ColorOrigin> {
        self.origin.as_ref()
    }

    /// Pending EXIF display orientation.
    #[inline]
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// Display dimensions after pending [`Orientation`].
    #[inline]
    #[must_use]
    pub const fn display_dimensions(&self) -> (u32, u32) {
        self.orientation.output_dimensions(self.width, self.height)
    }

    /// Attach caller-assumed [`SampleClaims`].
    #[inline]
    #[must_use]
    pub const fn with_assumed_claims(mut self, claims: SampleClaims) -> Self {
        self.claims = claims;
        self
    }

    /// Attach descriptive [`HdrMetadata`].
    #[inline]
    #[must_use]
    pub fn with_hdr(mut self, hdr: HdrMetadata) -> Self {
        self.hdr = HdrSlot::from_owned(hdr);
        self
    }

    /// Borrow descriptive [`HdrMetadata`].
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

    /// Borrow container [`ColorOrigin`].
    #[inline]
    #[must_use]
    pub fn with_origin(mut self, origin: &'a ColorOrigin) -> Self {
        self.origin = OriginSlot::Borrowed(origin);
        self
    }

    /// Attach owned container [`ColorOrigin`].
    #[inline]
    #[must_use]
    pub fn with_origin_owned(mut self, origin: ColorOrigin) -> Self {
        self.origin = OriginSlot::Owned(Arc::new(origin));
        self
    }

    /// Set pending [`Orientation`].
    #[inline]
    #[must_use]
    pub const fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Compose pending [`Orientation`].
    #[inline]
    #[must_use]
    pub const fn compose_orientation(mut self, delta: Orientation) -> Self {
        self.orientation = self.orientation.then(delta);
        self
    }

    /// Iterate active `&'a [u8]` scanlines across all bands (`ExactSizeIterator + DoubleEndedIterator`).
    ///
    /// Trailing stride padding is stripped automatically, unpadded final rows never panic,
    /// and band transitions happen once per band with zero per-row division.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> Rows<'a> {
        Rows::new(self.backing, self.height, self.row_bytes())
    }

    /// Iterate typed `&'a [P]` scanlines across all bands (layout & alignment checked once upfront).
    pub fn rows_as<P: TypedElement>(&self) -> Result<RowsAs<'a, P>, At<BufferError>> {
        let layout = self.format().layout();
        check_typed_element::<P>(layout, BitPackingAccess::Fail)?;
        let elem_align = core::mem::align_of::<P>();
        let elem_size = core::mem::size_of::<P>();
        if elem_size == 0 || self.row_bytes() % elem_size != 0 {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        for band in self.bands() {
            if (band.as_bytes().as_ptr() as usize) % elem_align != 0
                || (band.height() > 1 && band.stride_bytes() % elem_align != 0)
            {
                return Err(err_at(BufferError::AlignmentViolation));
            }
        }
        Ok(RowsAs {
            inner: self.rows(),
            _marker: PhantomData,
        })
    }

    /// Iterate contiguous [`crate::BandView<'a>`] slabs (`1` for single-slab, `N` for banded).
    #[inline]
    #[must_use]
    pub fn bands(&self) -> Bands<'a> {
        Bands {
            backing: self.backing,
            width: self.width,
            height: self.height,
            format: self.format.clone(),
            claims: self.claims,
            hdr: self.hdr.clone(),
            origin: self.origin.clone(),
            orientation: self.orientation,
            next_idx: 0,
            end_idx: self.backing.band_count(),
        }
    }

    /// Active bytes of row `y` with `'a` lifetime.
    #[inline]
    #[must_use]
    pub fn row(&self, y: u32) -> &'a [u8] {
        self.backing.row(y, self.height, self.row_bytes())
    }

    /// Checked typed pixel/array slice for row `y` under default `BitPackingAccess::Fail`.
    #[inline]
    pub fn row_as<P: TypedElement>(&self, y: u32) -> Result<&'a [P], At<BufferError>> {
        self.row_as_with(y, BitPackingAccess::Fail)
    }

    /// Checked typed pixel/array slice for row `y` under explicit [`BitPackingAccess`].
    pub fn row_as_with<P: TypedElement>(
        &self,
        y: u32,
        access: BitPackingAccess,
    ) -> Result<&'a [P], At<BufferError>> {
        check_typed_element::<P>(self.format().layout(), access)?;
        let row = self.row(y);
        bytemuck::try_cast_slice(row).map_err(|e| cast_slice_err::<P>(e, row.len(), "row"))
    }

    /// Checked scalar sample slice for row `y`.
    #[inline]
    pub fn row_samples<S: StorageSample>(&self, y: u32) -> Result<&'a [S], At<BufferError>> {
        self.row_samples_with(y, BitPackingAccess::Fail)
    }

    /// Checked scalar sample slice for row `y` under explicit [`BitPackingAccess`].
    pub fn row_samples_with<S: StorageSample>(
        &self,
        y: u32,
        access: BitPackingAccess,
    ) -> Result<&'a [S], At<BufferError>> {
        check_storage_sample::<S>(self.format().layout(), access)?;
        let row = self.row(y);
        bytemuck::try_cast_slice(row).map_err(|e| cast_slice_err::<S>(e, row.len(), "row"))
    }

    /// Explicit raw-POD row cast (`P` need not implement `TypedElement`).
    pub fn row_transmute<P: bytemuck::Pod + Send + Sync + 'static>(
        &self,
        y: u32,
    ) -> Result<&'a [P], At<BufferError>> {
        let row = self.row(y);
        bytemuck::try_cast_slice(row).map_err(|e| cast_slice_err::<P>(e, row.len(), "row"))
    }

    /// Visit every row as scalar samples `&[S]` with explicit [`BitPackingRead`] handling.
    pub fn visit_rows_with_packing<S, Norm, F>(
        &self,
        policy: BitPackingRead<Norm>,
        mut f: F,
    ) -> Result<(), At<BufferError>>
    where
        S: StorageSample,
        Norm: FnMut(crate::BitPacking, &mut [S]),
        F: FnMut(u32, &[S]) -> Result<(), At<BufferError>>,
    {
        let layout = self.format().layout();
        if layout.sample() != S::SAMPLE_TYPE || layout.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let packing = layout.packing();
        if packing.is_full() {
            for (y, row) in self.rows().enumerate() {
                let s: &[S] = bytemuck::try_cast_slice(row)
                    .map_err(|e| cast_slice_err::<S>(e, row.len(), "row"))?;
                f(y as u32, s)?;
            }
            return Ok(());
        }
        match policy {
            BitPackingRead::Fail => Err(err_at(BufferError::IncompatibleLayout)),
            BitPackingRead::PassThrough => {
                for (y, row) in self.rows().enumerate() {
                    let s: &[S] = bytemuck::try_cast_slice(row)
                        .map_err(|e| cast_slice_err::<S>(e, row.len(), "row"))?;
                    f(y as u32, s)?;
                }
                Ok(())
            }
            BitPackingRead::Norm(mut norm) => {
                let row_samples = (self.width as usize)
                    .checked_mul(layout.channels())
                    .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
                let mut scratch = bytemuck::allocation::try_zeroed_vec::<S>(row_samples)
                    .map_err(|()| err_at(BufferError::AllocationFailed))?;
                for (y, row) in self.rows().enumerate() {
                    let src: &[S] = bytemuck::try_cast_slice(row)
                        .map_err(|e| cast_slice_err::<S>(e, row.len(), "row"))?;
                    scratch.copy_from_slice(src);
                    norm(packing, &mut scratch);
                    f(y as u32, &scratch)?;
                }
                Ok(())
            }
        }
    }

    /// Whether pixels occupy one tightly packed flat slice (`band_count() == 1` and tight stride).
    #[inline]
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        match self.as_strided() {
            Some((_, stride)) => self.height <= 1 || stride == self.row_bytes(),
            None => false,
        }
    }

    /// Borrow all active pixels as one flat byte slice when tightly contiguous.
    #[inline]
    #[must_use]
    pub fn as_contiguous_bytes(&self) -> Option<&'a [u8]> {
        let (data, stride) = self.as_strided()?;
        if self.height <= 1 || stride == self.row_bytes() {
            Some(data)
        } else {
            None
        }
    }

    /// Borrow contiguous typed elements when tightly packed.
    #[inline]
    pub fn as_contiguous_typed<P: TypedElement>(&self) -> Result<&'a [P], At<BufferError>> {
        self.as_contiguous_typed_with(BitPackingAccess::Fail)
    }

    /// Borrow contiguous typed elements under explicit [`BitPackingAccess`].
    pub fn as_contiguous_typed_with<P: TypedElement>(
        &self,
        access: BitPackingAccess,
    ) -> Result<&'a [P], At<BufferError>> {
        check_typed_element::<P>(self.format().layout(), access)?;
        let Some(bytes) = self.as_contiguous_bytes() else {
            return Err(err_at(if self.is_banded() {
                BufferError::IncompatibleLayout
            } else {
                BufferError::StrideNotPixelAligned
            }));
        };
        bytemuck::try_cast_slice(bytes).map_err(|e| cast_slice_err::<P>(e, bytes.len(), "buffer"))
    }

    /// Borrow contiguous scalar samples when tightly packed.
    #[inline]
    pub fn as_contiguous_samples<S: StorageSample>(&self) -> Result<&'a [S], At<BufferError>> {
        self.as_contiguous_samples_with(BitPackingAccess::Fail)
    }

    /// Borrow contiguous scalar samples under explicit [`BitPackingAccess`].
    pub fn as_contiguous_samples_with<S: StorageSample>(
        &self,
        access: BitPackingAccess,
    ) -> Result<&'a [S], At<BufferError>> {
        check_storage_sample::<S>(self.format().layout(), access)?;
        let Some(bytes) = self.as_contiguous_bytes() else {
            return Err(err_at(if self.is_banded() {
                BufferError::IncompatibleLayout
            } else {
                BufferError::StrideNotPixelAligned
            }));
        };
        bytemuck::try_cast_slice(bytes).map_err(|e| cast_slice_err::<S>(e, bytes.len(), "buffer"))
    }

    /// Explicit raw-POD flat cast when tightly contiguous.
    pub fn as_contiguous_transmute<P: bytemuck::Pod + Send + Sync + 'static>(
        &self,
    ) -> Result<&'a [P], At<BufferError>> {
        let Some(bytes) = self.as_contiguous_bytes() else {
            return Err(err_at(if self.is_banded() {
                BufferError::IncompatibleLayout
            } else {
                BufferError::StrideNotPixelAligned
            }));
        };
        bytemuck::try_cast_slice(bytes).map_err(|e| cast_slice_err::<P>(e, bytes.len(), "buffer"))
    }

    /// Borrow contiguous bytes zero-copy if tight, or fallibly gather all rows into a `Vec<u8>`.
    pub fn to_contiguous_bytes(&self) -> Result<Cow<'a, [u8]>, At<BufferError>> {
        if let Some(flat) = self.as_contiguous_bytes() {
            return Ok(Cow::Borrowed(flat));
        }
        let rb = self.row_bytes();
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

    /// Compare active pixel bytes across strides and bands (never inspects stride padding).
    ///
    /// Returns `true` iff `self` and `other` have identical dimensions, [`SampleLayout`](crate::SampleLayout), and
    /// active row bytes (`0..row_bytes()`).
    #[must_use]
    pub fn pixels_eq(&self, other: &PixelView<'_>) -> bool {
        if self.width != other.width
            || self.height != other.height
            || self.format().layout() != other.format().layout()
        {
            return false;
        }
        if let Some(a) = self.as_contiguous_bytes() {
            if let Some(b) = other.as_contiguous_bytes() {
                return a == b;
            }
        }
        for (a, b) in self.rows().zip(other.rows()) {
            if a != b {
                return false;
            }
        }
        true
    }

    /// Compare active pixel bytes row-by-row against a tightly packed `expected` byte slice
    /// (never inspects stride padding).
    #[must_use]
    pub fn tight_bytes_eq(&self, expected: &[u8]) -> bool {
        if expected.len() != self.tight_byte_len() {
            return false;
        }
        if let Some(flat) = self.as_contiguous_bytes() {
            return flat == expected;
        }
        let rb = self.row_bytes();
        for (y, row) in self.rows().enumerate() {
            let off = y * rb;
            if row != &expected[off..off + rb] {
                return false;
            }
        }
        true
    }

    /// Zero-copy rectangular crop (0 heap allocations on single-slab and banded views).
    pub fn crop(&self, rect: PixelRect) -> Result<PixelView<'a>, At<BufferError>> {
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
        let bpp = self.format().layout().bytes_per_pixel();
        let x_bytes = (rect.x as usize) * bpp;
        let new_rb = (rect.width as usize) * bpp;
        Ok(PixelView {
            backing: self.backing.crop(x_bytes, rect.y, rect.height, new_rb),
            width: rect.width,
            height: rect.height,
            format: self.format.clone(),
            claims: self.claims,
            hdr: self.hdr.clone(),
            origin: self.origin.clone(),
            orientation: self.orientation,
        })
    }

    /// Zero-copy horizontal strip slice (`start_y..start_y + row_count`).
    #[inline]
    pub fn sub_rows(&self, start_y: u32, row_count: u32) -> Result<PixelView<'a>, At<BufferError>> {
        self.crop(PixelRect::new(0, start_y, self.width, row_count))
    }

    /// Narrow single-slab view to a 32-byte `Copy` [`TypedGridView<'a, P>`].
    ///
    /// Succeeds for 100% of `RowAlign::Cache64` 3-channel RGB widths (`align_of::<P>()` check).
    /// Fails with [`BufferError::IncompatibleLayout`] if `band_count() > 1` (iterate `.bands()`).
    pub fn try_typed_grid<P: PixelElement>(&self) -> Result<TypedGridView<'a, P>, At<BufferError>> {
        let Some((data, stride)) = self.as_strided() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        let layout = self.format().layout();
        check_typed_element::<P>(layout, BitPackingAccess::Fail)?;
        if core::mem::size_of::<P>() != layout.bytes_per_pixel() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        TypedGridView::from_checked_bytes(data, self.width, self.height, stride)
    }

    /// Narrow single-slab view to a 32-byte `Copy` [`TypedGridView<'a, S>`] for full-width scalars.
    pub fn try_sample_grid<S: StorageSample>(
        &self,
    ) -> Result<TypedGridView<'a, S>, At<BufferError>> {
        let Some((data, stride)) = self.as_strided() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        let layout = self.format().layout();
        check_storage_sample::<S>(layout, BitPackingAccess::Fail)?;
        let width_elems = self
            .width
            .checked_mul(layout.channels() as u32)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        TypedGridView::from_checked_bytes(data, width_elems, self.height, stride)
    }

    /// Narrow single-slab view to a 32-byte `Copy` [`TypedGridView<'a, S>`] for raw storage words.
    pub fn try_raw_word_grid<S: StorageSample>(
        &self,
    ) -> Result<TypedGridView<'a, S>, At<BufferError>> {
        let Some((data, stride)) = self.as_strided() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        let layout = self.format().layout();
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
        TypedGridView::from_checked_bytes(data, width_elems, self.height, stride)
    }

    /// Copy active pixels into a newly allocated tightly packed [`PixelBuf`].
    pub fn to_tight_buf(&self) -> Result<PixelBuf, At<BufferError>> {
        PixelBuf::from_view_tight(self)
    }

    /// Scan all active floating-point samples to measure [`FloatClaims`].
    #[must_use]
    pub fn measure_float_claims(&self) -> FloatClaims {
        let layout = self.format().layout();
        let has_padding = layout.order().has_padding_slot();
        match layout.sample() {
            SampleType::F32 => {
                let mut acc = FloatClaims::NORMAL_UNIT_INTERVAL | FloatClaims::POSITIVE;
                for row in self.rows() {
                    let Ok(floats) = bytemuck::try_cast_slice::<u8, f32>(row) else {
                        return FloatClaims::NONE;
                    };
                    if has_padding {
                        for pixel in floats.chunks_exact(4) {
                            acc = acc & FloatClaims::measure_f32_slice(&pixel[..3]);
                        }
                    } else {
                        acc = acc & FloatClaims::measure_f32_slice(floats);
                    }
                }
                acc
            }
            SampleType::F16 => {
                let mut acc = FloatClaims::NORMAL_UNIT_INTERVAL | FloatClaims::POSITIVE;
                for row in self.rows() {
                    let Ok(halves) =
                        bytemuck::try_cast_slice::<u8, crate::pixel_types::F16Sample>(row)
                    else {
                        return FloatClaims::NONE;
                    };
                    if has_padding {
                        for pixel in halves.chunks_exact(4) {
                            acc = acc & FloatClaims::measure_f16_slice(&pixel[..3]);
                        }
                    } else {
                        acc = acc & FloatClaims::measure_f16_slice(halves);
                    }
                }
                acc
            }
            SampleType::F64 => {
                let mut acc = FloatClaims::NORMAL_UNIT_INTERVAL | FloatClaims::POSITIVE;
                for row in self.rows() {
                    let Ok(floats) = bytemuck::try_cast_slice::<u8, f64>(row) else {
                        return FloatClaims::NONE;
                    };
                    if has_padding {
                        for pixel in floats.chunks_exact(4) {
                            acc = acc & FloatClaims::measure_f64_slice(&pixel[..3]);
                        }
                    } else {
                        acc = acc & FloatClaims::measure_f64_slice(floats);
                    }
                }
                acc
            }
            _ => FloatClaims::NONE,
        }
    }
}

/// Exclusive mutable borrowed view over interleaved color pixels (single-slab or banded).
#[derive(Debug)]
pub struct PixelViewMut<'a> {
    pub(crate) backing: ViewMutBacking<'a>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: FormatSlot<'a>,
    pub(crate) hdr: HdrSlot<'a>,
    pub(crate) origin: OriginSlot<'a>,
    pub(crate) orientation: Orientation,
}

impl<'a> PixelViewMut<'a> {
    /// Borrow mutable strided bytes with checked dimensions, alignment, and length.
    pub fn new(
        data: &'a mut [u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<Self, At<BufferError>> {
        let format = FormatSlot::from_cow(format.into());
        let (w, h, _, req) = validate_geometry(
            data.len(),
            data.as_ptr(),
            width,
            height,
            stride_bytes,
            format.as_format(),
        )?;
        Ok(Self {
            backing: ViewMutBacking::Single {
                data: &mut data[..req],
                stride_bytes,
            },
            width: w.get(),
            height: h.get(),
            format,
            hdr: HdrSlot::Empty,
            origin: OriginSlot::Empty,
            orientation: Orientation::Identity,
        })
    }

    /// Borrow tightly packed mutable bytes.
    #[inline]
    pub fn from_bytes(
        data: &'a mut [u8],
        width: u32,
        height: u32,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<Self, At<BufferError>> {
        let format: Cow<'a, PixelFormat> = format.into();
        let stride = (width as usize)
            .checked_mul(format.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::new(data, width, height, stride, format)
    }

    /// Borrow tightly packed mutable typed pixels or channel arrays.
    pub fn from_typed<P: TypedElement>(
        data: &'a mut [P],
        width: u32,
        height: u32,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<Self, At<BufferError>> {
        let format: Cow<'a, PixelFormat> = format.into();
        check_typed_element::<P>(format.layout(), BitPackingAccess::Fail)?;
        Self::from_bytes(bytemuck::cast_slice_mut(data), width, height, format)
    }

    /// Borrow tightly packed mutable scalar samples.
    pub fn from_samples<S: StorageSample>(
        data: &'a mut [S],
        width: u32,
        height: u32,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<Self, At<BufferError>> {
        let format: Cow<'a, PixelFormat> = format.into();
        check_storage_sample::<S>(format.layout(), BitPackingAccess::PassThrough)?;
        if format.layout().packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        Self::from_bytes(bytemuck::cast_slice_mut(data), width, height, format)
    }

    /// Borrow a tightly packed mutable typed pixel slice (`[u8; 3]`, `[f32; 4]`, `Rgbx`, `rgb::Rgb<u8>`, …)
    /// with explicit [`ColorSpace`].
    pub fn from_pixels_with_color<P: PixelElement>(
        data: &'a mut [P],
        width: u32,
        height: u32,
        color: ColorSpace,
    ) -> Result<Self, At<BufferError>> {
        let format = PixelFormat::new(P::LAYOUT, color)
            .map_err(|e| err_at(BufferError::InvalidFormat(*e.error())))?;
        Self::from_bytes(bytemuck::cast_slice_mut(data), width, height, format)
    }

    /// Bump-carve an aligned [`PixelViewMut<'a>`] out of a reusable scratch byte slice,
    /// returning `(view, remaining_tail)` with zero heap allocations.
    ///
    /// Aligns forward inside `scratch` to satisfy `align` (`1/2/4/8/64` B) and does not zero
    /// existing bytes in `scratch`. Chain calls on `remaining_tail` to carve multiple strips or
    /// views out of one stack/arena slab.
    pub fn carve_from_bytes(
        scratch: &'a mut [u8],
        width: u32,
        height: u32,
        align: RowAlign,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<(Self, &'a mut [u8]), At<BufferError>> {
        let format: Cow<'a, PixelFormat> = format.into();
        let (stride, alloc_align, total) = pixel_carve_layout(width, height, align, &format)?;
        let (used, tail) = carve_aligned_bytes(scratch, alloc_align, total)?;
        let view = Self::new(used, width, height, stride, format)?;
        Ok((view, tail))
    }

    /// Allocate a zeroed [`PixelViewMut<'a>`] directly inside a Rust 1.100+ bump/frame arena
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
        format: impl Into<Cow<'a, PixelFormat>>,
        arena: &'a A,
    ) -> Result<Self, At<BufferError>> {
        let format: Cow<'a, PixelFormat> = format.into();
        let (stride, alloc_align, total) = pixel_carve_layout(width, height, align, &format)?;
        let used = crate::storage::leak_zeroed_bytes_in(total, alloc_align, arena)
            .map_err(|e| err_at(e.into()))?;
        Self::new(used, width, height, stride, format)
    }

    /// Active width in pixels.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Active height in rows.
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
        (self.width as usize) * self.format().layout().bytes_per_pixel()
    }

    /// Tight (unpadded) active byte footprint (`row_bytes() * height()`).
    #[inline]
    #[must_use]
    pub fn tight_byte_len(&self) -> usize {
        self.row_bytes() * (self.height as usize)
    }

    /// Copy active pixel bytes from `src` into `self` across strides and bands (zero allocations).
    ///
    /// Color interpretation is neither checked nor copied. No conversion occurs.
    /// Requires matching `(width, height)` and [`SampleLayout`](crate::SampleLayout). Uses a single `copy_from_slice`
    /// when both views are tightly packed single slabs.
    pub fn copy_from(&mut self, src: PixelView<'_>) -> Result<(), At<BufferError>> {
        if self.width != src.width() || self.height != src.height() {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        if self.format().layout() != src.format().layout() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        if let Some(src_flat) = src.as_contiguous_bytes() {
            if let Some(dst_flat) = self.as_contiguous_bytes_mut() {
                dst_flat.copy_from_slice(src_flat);
                return Ok(());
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

    /// Whether this view spans multiple horizontal bands.
    #[inline]
    #[must_use]
    pub fn is_banded(&self) -> bool {
        self.backing.band_count() > 1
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

    /// Attach HDR metadata.
    #[inline]
    #[must_use]
    pub fn with_hdr(mut self, hdr: HdrMetadata) -> Self {
        self.hdr = HdrSlot::from_owned(hdr);
        self
    }

    /// Borrow container color provenance.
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

    /// Set pending orientation in place.
    #[inline]
    pub fn set_orientation(&mut self, orientation: Orientation) {
        self.orientation = orientation;
    }

    /// Attach pending orientation.
    #[inline]
    #[must_use]
    pub const fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Relabel color on the existing layout without converting samples.
    /// Rejects incompatible models and alpha slots. Review retained HDR metadata
    /// when correcting a label, since the underlying samples have not changed.
    pub fn relabel_color(self, color: ColorSpace) -> Result<Self, At<BufferError>> {
        let format = PixelFormat::new(self.format().layout(), color)
            .map_err(|e| err_at(BufferError::InvalidFormat(*e.error())))?;
        self.relabel_format(format)
    }

    /// Alias for [`Self::relabel_format`]. Does not convert or reorder bytes.
    #[inline]
    pub fn with_format(
        self,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<Self, At<BufferError>> {
        self.relabel_format(format)
    }

    /// Reinterpret bytes with the same sample type, packing and pixel size.
    /// RGB to BGR changes what the bytes mean. Use a converter to swizzle.
    /// A color change clears color origin. HDR metadata stays attached.
    pub fn relabel_format(
        mut self,
        format: impl Into<Cow<'a, PixelFormat>>,
    ) -> Result<Self, At<BufferError>> {
        let new_slot = FormatSlot::from_cow(format.into());
        let new_fmt = new_slot.as_format();
        let old = self.format();
        if old.layout().sample() != new_fmt.layout().sample()
            || old.layout().packing() != new_fmt.layout().packing()
            || old.layout().bytes_per_pixel() != new_fmt.layout().bytes_per_pixel()
        {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        if old.color() != new_fmt.color() {
            self.origin = OriginSlot::Empty;
        }
        self.format = new_slot;
        Ok(self)
    }

    /// Borrow as an immutable [`PixelView<'_>`] (zero allocation).
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> PixelView<'_> {
        PixelView {
            backing: self.backing.as_view_backing(),
            width: self.width,
            height: self.height,
            format: self.format.reborrow(),
            claims: SampleClaims::NONE,
            hdr: self.hdr.reborrow(),
            origin: self.origin.reborrow(),
            orientation: self.orientation,
        }
    }

    /// Downgrade into an immutable [`PixelView<'a>`] retaining `'a`.
    #[inline]
    #[must_use]
    pub fn into_view(self) -> PixelView<'a> {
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
        PixelView {
            backing,
            width: self.width,
            height: self.height,
            format: self.format,
            claims: SampleClaims::NONE,
            hdr: self.hdr,
            origin: self.origin,
            orientation: self.orientation,
        }
    }

    /// Borrow `(data, stride_bytes)` immutably when single-slab (`band_count() == 1`).
    #[inline]
    #[must_use]
    pub fn as_strided(&self) -> Option<(&[u8], usize)> {
        self.as_view().as_strided()
    }

    /// Borrow `(data, stride_bytes)` mutably when single-slab (`band_count() == 1`).
    #[inline]
    pub fn as_strided_mut(&mut self) -> Option<(&mut [u8], usize)> {
        self.backing.as_strided_mut()
    }

    /// Consume into `(&'a mut [u8], stride_bytes)` when single-slab.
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

    /// Mutable typed pixel/array slice for row `y`.
    #[inline]
    pub fn row_as_mut<P: TypedElement>(&mut self, y: u32) -> Result<&mut [P], At<BufferError>> {
        self.row_as_mut_with(y, BitPackingAccess::Fail)
    }

    /// Mutable typed pixel/array slice for row `y` under explicit [`BitPackingAccess`].
    pub fn row_as_mut_with<P: TypedElement>(
        &mut self,
        y: u32,
        access: BitPackingAccess,
    ) -> Result<&mut [P], At<BufferError>> {
        check_typed_element::<P>(self.format().layout(), access)?;
        let row = self.row_mut(y);
        let len = row.len();
        bytemuck::try_cast_slice_mut(row).map_err(|e| cast_slice_err::<P>(e, len, "row"))
    }

    /// Mutable scalar sample slice for row `y`.
    #[inline]
    pub fn row_samples_mut<S: StorageSample>(
        &mut self,
        y: u32,
    ) -> Result<&mut [S], At<BufferError>> {
        self.row_samples_mut_with(y, BitPackingAccess::Fail)
    }

    /// Mutable scalar sample slice for row `y` under explicit [`BitPackingAccess`].
    pub fn row_samples_mut_with<S: StorageSample>(
        &mut self,
        y: u32,
        access: BitPackingAccess,
    ) -> Result<&mut [S], At<BufferError>> {
        check_storage_sample::<S>(self.format().layout(), access)?;
        let row = self.row_mut(y);
        let len = row.len();
        bytemuck::try_cast_slice_mut(row).map_err(|e| cast_slice_err::<S>(e, len, "row"))
    }

    /// Explicit raw-POD mutable row cast.
    pub fn row_transmute_mut<P: bytemuck::Pod + Send + Sync + 'static>(
        &mut self,
        y: u32,
    ) -> Result<&mut [P], At<BufferError>> {
        let row = self.row_mut(y);
        let len = row.len();
        bytemuck::try_cast_slice_mut(row).map_err(|e| cast_slice_err::<P>(e, len, "row"))
    }

    /// Iterate disjoint mutable `&mut [u8]` scanlines across all bands.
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

    /// Iterate disjoint mutable typed `&mut [P]` scanlines across all bands (checked once upfront).
    pub fn rows_as_mut<P: TypedElement>(&mut self) -> Result<RowsAsMut<'_, P>, At<BufferError>> {
        let layout = self.format().layout();
        check_typed_element::<P>(layout, BitPackingAccess::Fail)?;
        let elem_align = core::mem::align_of::<P>();
        let elem_size = core::mem::size_of::<P>();
        if elem_size == 0 || self.row_bytes() % elem_size != 0 {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        for band in self.as_view().bands() {
            if (band.as_bytes().as_ptr() as usize) % elem_align != 0
                || (band.height() > 1 && band.stride_bytes() % elem_align != 0)
            {
                return Err(err_at(BufferError::AlignmentViolation));
            }
        }
        Ok(RowsAsMut {
            inner: self.rows_mut(),
            _marker: PhantomData,
        })
    }

    /// Iterate contiguous mutable [`crate::BandViewMut<'_>`] slabs.
    #[inline]
    pub fn bands_mut(&mut self) -> BandsMut<'_> {
        let format = self.format.reborrow();
        match &mut self.backing {
            ViewMutBacking::Single { data, stride_bytes } => BandsMut {
                single: Some((data, *stride_bytes)),
                bands: &mut [],
                crop_x_bytes: 0,
                base_y: 0,
                end_y: self.height,
                width: self.width,
                height: self.height,
                format,
            },
            ViewMutBacking::OwnedBands {
                bands,
                crop_x_bytes,
                crop_y,
            } => {
                let base_y = bands.first().map_or(0, |b| b.start_y + *crop_y);
                BandsMut {
                    single: None,
                    bands,
                    crop_x_bytes: *crop_x_bytes,
                    base_y,
                    end_y: base_y + self.height,
                    width: self.width,
                    height: self.height,
                    format,
                }
            }
        }
    }

    /// Mutate every row as `&mut [S]` with explicit [`BitPackingTransform`] pre/post guard.
    pub fn mutate_rows_with_packing<S, Pre, Post, F>(
        &mut self,
        policy: BitPackingTransform<Pre, Post>,
        mut f: F,
    ) -> Result<(), At<BufferError>>
    where
        S: StorageSample,
        Pre: FnMut(crate::BitPacking, &mut [S]),
        Post: FnMut(crate::BitPacking, &mut [S]),
        F: FnMut(u32, &mut [S]) -> Result<(), At<BufferError>>,
    {
        let layout = self.format().layout();
        if layout.sample() != S::SAMPLE_TYPE || layout.packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let packing = layout.packing();
        if packing.is_full() {
            for (y, row) in self.rows_mut().enumerate() {
                let len = row.len();
                let s: &mut [S] = bytemuck::try_cast_slice_mut(row)
                    .map_err(|e| cast_slice_err::<S>(e, len, "row"))?;
                f(y as u32, s)?;
            }
            return Ok(());
        }
        match policy {
            BitPackingTransform::Fail => Err(err_at(BufferError::IncompatibleLayout)),
            BitPackingTransform::PassThrough => {
                for (y, row) in self.rows_mut().enumerate() {
                    let len = row.len();
                    let s: &mut [S] = bytemuck::try_cast_slice_mut(row)
                        .map_err(|e| cast_slice_err::<S>(e, len, "row"))?;
                    f(y as u32, s)?;
                }
                Ok(())
            }
            BitPackingTransform::PrePost {
                mut norm,
                mut denorm,
            } => {
                struct DenormGuard<'r, S, Post: FnMut(crate::BitPacking, &mut [S])> {
                    packing: crate::BitPacking,
                    row: &'r mut [S],
                    denorm: &'r mut Post,
                }
                impl<S, Post: FnMut(crate::BitPacking, &mut [S])> Drop for DenormGuard<'_, S, Post> {
                    fn drop(&mut self) {
                        (self.denorm)(self.packing, self.row);
                    }
                }
                for (y, row) in self.rows_mut().enumerate() {
                    let len = row.len();
                    let s: &mut [S] = bytemuck::try_cast_slice_mut(row)
                        .map_err(|e| cast_slice_err::<S>(e, len, "row"))?;
                    norm(packing, s);
                    let guard = DenormGuard {
                        packing,
                        row: s,
                        denorm: &mut denorm,
                    };
                    f(y as u32, guard.row)?;
                }
                Ok(())
            }
        }
    }

    /// Whether rows occupy one tightly packed flat slice.
    #[inline]
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.as_view().is_contiguous()
    }

    /// Borrow all active pixels mutably as one flat slice when tightly contiguous.
    #[inline]
    pub fn as_contiguous_bytes_mut(&mut self) -> Option<&mut [u8]> {
        let rb = self.row_bytes();
        let h = self.height;
        let (data, stride) = self.as_strided_mut()?;
        if h <= 1 || stride == rb {
            Some(data)
        } else {
            None
        }
    }

    /// Borrow contiguous typed mutable pixels when tightly packed.
    #[inline]
    pub fn as_contiguous_typed_mut<P: TypedElement>(
        &mut self,
    ) -> Result<&mut [P], At<BufferError>> {
        self.as_contiguous_typed_mut_with(BitPackingAccess::Fail)
    }

    /// Borrow contiguous typed mutable pixels under explicit [`BitPackingAccess`].
    pub fn as_contiguous_typed_mut_with<P: TypedElement>(
        &mut self,
        access: BitPackingAccess,
    ) -> Result<&mut [P], At<BufferError>> {
        check_typed_element::<P>(self.format().layout(), access)?;
        let banded = self.is_banded();
        let Some(bytes) = self.as_contiguous_bytes_mut() else {
            return Err(err_at(if banded {
                BufferError::IncompatibleLayout
            } else {
                BufferError::StrideNotPixelAligned
            }));
        };
        let len = bytes.len();
        bytemuck::try_cast_slice_mut(bytes).map_err(|e| cast_slice_err::<P>(e, len, "buffer"))
    }

    /// Borrow contiguous mutable scalar samples when tightly packed.
    #[inline]
    pub fn as_contiguous_samples_mut<S: StorageSample>(
        &mut self,
    ) -> Result<&mut [S], At<BufferError>> {
        self.as_contiguous_samples_mut_with(BitPackingAccess::Fail)
    }

    /// Borrow contiguous mutable scalar samples under explicit [`BitPackingAccess`].
    pub fn as_contiguous_samples_mut_with<S: StorageSample>(
        &mut self,
        access: BitPackingAccess,
    ) -> Result<&mut [S], At<BufferError>> {
        check_storage_sample::<S>(self.format().layout(), access)?;
        let banded = self.is_banded();
        let Some(bytes) = self.as_contiguous_bytes_mut() else {
            return Err(err_at(if banded {
                BufferError::IncompatibleLayout
            } else {
                BufferError::StrideNotPixelAligned
            }));
        };
        let len = bytes.len();
        bytemuck::try_cast_slice_mut(bytes).map_err(|e| cast_slice_err::<S>(e, len, "buffer"))
    }

    /// Explicit raw-POD mutable flat cast when tightly contiguous.
    pub fn as_contiguous_transmute_mut<P: bytemuck::Pod + Send + Sync + 'static>(
        &mut self,
    ) -> Result<&mut [P], At<BufferError>> {
        let banded = self.is_banded();
        let Some(bytes) = self.as_contiguous_bytes_mut() else {
            return Err(err_at(if banded {
                BufferError::IncompatibleLayout
            } else {
                BufferError::StrideNotPixelAligned
            }));
        };
        let len = bytes.len();
        bytemuck::try_cast_slice_mut(bytes).map_err(|e| cast_slice_err::<P>(e, len, "buffer"))
    }

    /// Narrow single-slab mutable view to [`TypedGridViewMut<'_, P>`].
    pub fn try_typed_grid_mut<P: PixelElement>(
        &mut self,
    ) -> Result<TypedGridViewMut<'_, P>, At<BufferError>> {
        let layout = self.format().layout();
        check_typed_element::<P>(layout, BitPackingAccess::Fail)?;
        if core::mem::size_of::<P>() != layout.bytes_per_pixel() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let (w, h) = (self.width, self.height);
        let Some((data, stride)) = self.as_strided_mut() else {
            return Err(err_at(BufferError::IncompatibleLayout));
        };
        TypedGridViewMut::from_checked_bytes_mut(data, w, h, stride)
    }

    /// Zero-copy mutable rectangular crop borrowing `&mut self`.
    pub fn crop_mut(&mut self, rect: PixelRect) -> Result<PixelViewMut<'_>, At<BufferError>> {
        let format = self.format.reborrow();
        let hdr = self.hdr.reborrow();
        let origin = self.origin.reborrow();
        let orientation = self.orientation;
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
        PixelViewMut {
            backing: reborrowed,
            width: self.width,
            height: self.height,
            format,
            hdr,
            origin,
            orientation,
        }
        .into_crop(rect)
    }

    /// Zero-copy mutable horizontal strip borrowing `&mut self`.
    #[inline]
    pub fn sub_rows_mut(
        &mut self,
        start_y: u32,
        row_count: u32,
    ) -> Result<PixelViewMut<'_>, At<BufferError>> {
        let w = self.width;
        self.crop_mut(PixelRect::new(0, start_y, w, row_count))
    }

    /// Zero-copy mutable rectangular crop consuming `self` to retain `'a`.
    pub fn into_crop(self, rect: PixelRect) -> Result<PixelViewMut<'a>, At<BufferError>> {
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
        let bpp = self.format().layout().bytes_per_pixel();
        let x_bytes = (rect.x as usize) * bpp;
        let new_rb = (rect.width as usize) * bpp;
        Ok(PixelViewMut {
            backing: self.backing.into_crop(x_bytes, rect.y, rect.height, new_rb),
            width: rect.width,
            height: rect.height,
            format: self.format,
            hdr: self.hdr,
            origin: self.origin,
            orientation: self.orientation,
        })
    }

    /// Zero-copy mutable horizontal strip consuming `self` to retain `'a`.
    #[inline]
    pub fn into_sub_rows(
        self,
        start_y: u32,
        row_count: u32,
    ) -> Result<PixelViewMut<'a>, At<BufferError>> {
        let w = self.width;
        self.into_crop(PixelRect::new(0, start_y, w, row_count))
    }
}

fn pixel_carve_layout(
    width: u32,
    height: u32,
    align: RowAlign,
    format: &PixelFormat,
) -> Result<(usize, usize, usize), At<BufferError>> {
    let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
        return Err(err_at(BufferError::InvalidDimensions));
    };
    let stride = format
        .layout()
        .aligned_stride(w.get(), align)
        .map_err(|e| err_at(e.into()))?;
    let row_bytes = (w.get() as usize)
        .checked_mul(format.layout().bytes_per_pixel())
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    let total = match align {
        RowAlign::Cache64 | RowAlign::PixelCache64 => stride
            .checked_mul(h.get() as usize)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
        _ => required_bytes(h.get(), stride, row_bytes).map_err(err_at)?,
    };
    let alloc_align = match align {
        RowAlign::Cache64 | RowAlign::PixelCache64 => 64,
        _ => format.layout().min_alignment(),
    };
    Ok((stride, alloc_align, total))
}
