//! Packed Raster compatibility operations, lowered to shared physical/numeric engines.
use crate::grid::{Grid, Owned, Slice, SliceMut};
use crate::pixel_ops::*;
use crate::raster::*;
use crate::{
    AlignedSamples, AlphaMode, At, BitPacking, ByteStorage, ByteStorageMut, ChannelOrder,
    ColorOrigin, FloatClaims, FormatCow, HdrMetadata, InteropTarget, Orientation, PixelFormat,
    PixelRect, PixelStorage, RowAlign, SampleClaims, SampleLayout, SampleType, StorageSample,
};
use alloc::{borrow::Cow, sync::Arc, vec::Vec};
use core::num::NonZeroU32;

struct PackedMeta<'a> {
    color: FormatCow<'a>,
    hdr: HdrCow<'a>,
}
impl<'a> PackedMeta<'a> {
    fn borrowed(color: &'a PixelFormat, hdr: Option<&'a HdrMetadata>) -> Self {
        Self {
            color: FormatCow::Borrowed(color),
            hdr: hdr.map_or(HdrCow::Empty, HdrCow::Borrowed),
        }
    }
    fn from_format_cow(color: FormatCow<'a>) -> Self {
        Self {
            color,
            hdr: HdrCow::Empty,
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn raw_owned_internal(
    storage: PixelStorage,
    offset: usize,
    width: NonZeroU32,
    height: NonZeroU32,
    stride: usize,
    spec: PixelFormat,
    claims: SampleClaims,
    hdr: Option<Arc<HdrMetadata>>,
    origin: Option<Arc<ColorOrigin>>,
    orientation: Orientation,
) -> PixelBuf {
    Raster {
        signal: InterleavedData {
            grid: Grid {
                backing: Owned {
                    slab: storage,
                    byte_offset: offset,
                    stride_bytes: stride,
                },
                width: width.get() as usize,
                height: height.get(),
                layout: spec.layout(),
            },
            color: spec,
        },
        metadata: OwnedMetadata {
            claims,
            hdr,
            origin,
            orientation,
        },
        groups: NoGroups,
    }
}
#[allow(clippy::too_many_arguments)]
fn raw_view_internal<'a>(
    data: &'a [u8],
    width: NonZeroU32,
    _height: NonZeroU32,
    stride_bytes: usize,
    meta: PackedMeta<'a>,
    claims: SampleClaims,
    origin: Option<&'a ColorOrigin>,
    orientation: Orientation,
) -> PixelView<'a> {
    Raster {
        signal: InterleavedData {
            grid: Grid {
                backing: Slice { data, stride_bytes },
                width: width.get() as usize,
                height: (),
                layout: meta.color.as_format().layout(),
            },
            color: meta.color,
        },
        metadata: BorrowedMetadata {
            claims,
            hdr: meta.hdr,
            origin,
            orientation,
        },
        groups: NoGroups,
    }
}
#[allow(clippy::too_many_arguments)]
fn raw_view_mut_internal<'a>(
    data: &'a mut [u8],
    width: NonZeroU32,
    _height: NonZeroU32,
    stride_bytes: usize,
    meta: PackedMeta<'a>,
    _claims: SampleClaims,
    origin: Option<&'a ColorOrigin>,
    orientation: Orientation,
) -> PixelViewMut<'a> {
    Raster {
        signal: InterleavedData {
            grid: Grid {
                backing: SliceMut { data, stride_bytes },
                width: width.get() as usize,
                height: (),
                layout: meta.color.as_format().layout(),
            },
            color: meta.color,
        },
        metadata: BorrowedMetadata {
            claims: SampleClaims::NONE,
            hdr: meta.hdr,
            origin,
            orientation,
        },
        groups: NoGroups,
    }
}
/// Current buffer geometry and metadata passed to the closure in [`PixelBuf::transform_in_place`].
#[derive(Clone, Copy, Debug)]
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

/// Replacement stride and metadata returned by the closure in [`PixelBuf::transform_in_place`].
#[derive(Clone, Debug)]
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

/// Outcome returned by the closure passed to [`PixelBuf::transform_in_place`].
#[derive(Clone, Debug)]
pub enum InPlaceTransformDecision {
    /// Leave the buffer's format, stride, origin, and attached claims unchanged.
    Unchanged,
    /// Atomically validate and adopt the new stride, format, origin, and sample claims.
    Updated(InPlaceTransformOutput),
}

/// Decomposed parts returned by [`PixelBuf::into_parts`].
///
/// Carries owned backing storage, geometry, and descriptive metadata without
/// attached [`SampleClaims`]. Reconstructing a [`PixelBuf`] via
/// [`PixelBuf::from_parts`] or [`PixelBuf::from_parts_recover`] starts with
/// [`SampleClaims::NONE`]; re-verify or re-attach claims explicitly if needed.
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

impl<'a> PixelView<'a> {
    /// Borrow strided bytes with checked dimensions, alignment, and length (**zero heap allocation**).
    ///
    /// Pass [`&formats::RGB8_SRGB`](crate::formats::RGB8_SRGB) (or any `crate::formats::*` preset) or a borrowed
    /// `&'a PixelFormat`. If a view genuinely needs to own a dynamically constructed [`PixelFormat`],
    /// use [`new_with_format_cow`](Self::new_with_format_cow) with [`FormatCow::from_owned`] or
    /// [`FormatCow::from_arc`].
    ///
    /// Trims any trailing bytes beyond the active `(height - 1) * stride_bytes + row_bytes`
    /// extent so zero-copy interop bridges (`as_imgref`) never touch trailing slop.
    pub fn new(
        data: &'a [u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: &'a PixelFormat,
    ) -> Result<Self, At<BufferError>> {
        Self::new_with_format_cow(
            data,
            width,
            height,
            stride_bytes,
            FormatCow::Borrowed(format),
        )
    }

    /// Borrow strided bytes with an explicit [`FormatCow<'a>`] (borrowed `&'a PixelFormat` or
    /// shared `Arc<PixelFormat>` via [`FormatCow::from_owned`] /
    /// [`FormatCow::from_arc`]).
    ///
    /// Trims any trailing bytes beyond the active `(height - 1) * stride_bytes + row_bytes` extent.
    pub fn new_with_format_cow(
        data: &'a [u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: FormatCow<'a>,
    ) -> Result<Self, At<BufferError>> {
        let (w, h, _rb, req) = validate_geometry(
            data.len(),
            data.as_ptr(),
            width,
            height,
            stride_bytes,
            format.as_format(),
        )?;
        Ok(raw_view_internal(
            &data[..req],
            w,
            h,
            stride_bytes,
            PackedMeta::from_format_cow(format),
            SampleClaims::NONE,
            None,
            Orientation::Identity,
        ))
    }

    /// Borrow tightly packed native-endian bytes (`stride_bytes == width * bytes_per_pixel`, **zero allocation**).
    pub fn from_bytes(
        data: &'a [u8],
        width: u32,
        height: u32,
        format: &'a PixelFormat,
    ) -> Result<Self, At<BufferError>> {
        let stride_bytes = (width as usize)
            .checked_mul(format.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::new(data, width, height, stride_bytes, format)
    }

    /// Borrow a tightly packed typed pixel or sample slice zero-copy via `bytemuck` (**zero allocation**).
    ///
    /// Validates that `P` is structurally compatible with `format.layout` (rejecting
    /// e.g. `&[i32]` as `RGBF32`). For intentional raw byte reinterpretation, use
    /// [`from_pod_bytes`](Self::from_pod_bytes).
    #[inline]
    pub fn from_typed<P: TypedElement>(
        pixels: &'a [P],
        width: u32,
        height: u32,
        format: &'a PixelFormat,
    ) -> Result<Self, At<BufferError>> {
        raw_constructor_match(
            P::matches_layout(format.layout()),
            core::any::type_name::<P>(),
            format.layout(),
        )?;
        Self::from_bytes(bytemuck::cast_slice(pixels), width, height, format)
    }

    /// Borrow a tightly packed scalar sample slice (`&[u8]`, `&[u16]`, `&[f32]`, etc.) zero-copy (**zero allocation**).
    #[inline]
    pub fn from_samples<S: StorageSample>(
        samples: &'a [S],
        width: u32,
        height: u32,
        format: &'a PixelFormat,
    ) -> Result<Self, At<BufferError>> {
        raw_constructor_sample(S::SAMPLE_TYPE, core::any::type_name::<S>(), format.layout())?;
        Self::from_bytes(bytemuck::cast_slice(samples), width, height, format)
    }

    /// Borrow a tightly packed `rgb` pixel slice (`&[rgb::Rgb<u8>]`, etc.) zero-copy with an
    /// explicit [`crate::ColorSpace`] (deriving [`SampleLayout`] from `P::LAYOUT`).
    ///
    /// Uses a zero-allocation `&'static PixelFormat` for all standard built-in presets, and
    /// allocates an `Arc<PixelFormat>` only for custom/ICC color spaces.
    #[cfg(feature = "rgb")]
    #[inline]
    pub fn from_pixels_with_color<P: crate::interop::PixelType>(
        pixels: &'a [P],
        width: u32,
        height: u32,
        color: crate::ColorSpace,
    ) -> Result<Self, At<BufferError>> {
        let stride_bytes = (width as usize)
            .checked_mul(P::LAYOUT.bytes_per_pixel())
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        Self::new_with_format_cow(
            bytemuck::cast_slice(pixels),
            width,
            height,
            stride_bytes,
            FormatCow::from_owned(
                PixelFormat::new(P::LAYOUT, color)
                    .map_err(|e| whereat::at!(BufferError::InvalidFormat(*e.error())))?,
            ),
        )
    }

    /// Explicitly reinterpret any tightly packed `bytemuck::Pod` slice in native endianness
    /// as raw pixel bytes matching `format` without checking element-to-layout compatibility
    /// (**zero allocation**).
    #[inline]
    pub fn from_pod_bytes<P: bytemuck::Pod + Send + Sync + 'static>(
        pixels: &'a [P],
        width: u32,
        height: u32,
        format: &'a PixelFormat,
    ) -> Result<Self, At<BufferError>> {
        Self::from_bytes(bytemuck::cast_slice(pixels), width, height, format)
    }

    /// Byte distance between consecutive row starts.
    #[inline]
    #[must_use]
    pub fn stride_bytes(&self) -> usize {
        self.signal.grid.backing.stride_bytes
    }

    /// Authoritative image specification (`layout` + `color`).
    #[inline]
    #[must_use]
    pub fn format(&self) -> &PixelFormat {
        self.signal.color.as_format()
    }

    /// Read the sample claims already attached to this view in constant time.
    #[inline]
    #[must_use]
    pub fn attached_claims(&self) -> SampleClaims {
        self.metadata.claims
    }

    /// Descriptive HDR container metadata attached to this view.
    #[inline]
    #[must_use]
    pub fn hdr(&self) -> HdrMetadata {
        self.metadata.hdr.as_ref().copied().unwrap_or_default()
    }

    /// Zero-copy reference to attached non-empty HDR metadata (`None` if empty/unset).
    #[inline]
    #[must_use]
    pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
        self.metadata.hdr.as_ref()
    }

    /// Original container color provenance borrowed from the owning image, if attached.
    #[inline]
    #[must_use]
    pub fn origin(&self) -> Option<&'a ColorOrigin> {
        self.metadata.origin
    }

    /// Pending EXIF display orientation attached to this view (defaults to [`Orientation::Identity`]).
    #[inline]
    #[must_use]
    pub fn orientation(&self) -> Orientation {
        self.metadata.orientation
    }

    /// Display-oriented `(width, height)` after applying [`orientation`](Self::orientation).
    #[inline]
    #[must_use]
    pub fn display_dimensions(&self) -> (u32, u32) {
        self.metadata
            .orientation
            .output_dimensions(self.signal.grid.width(), self.signal.grid.height())
    }

    /// Attach caller-asserted [`SampleClaims`] to this view (caller assumes responsibility for validity).
    #[inline]
    #[must_use]
    pub fn with_assumed_claims(mut self, claims: SampleClaims) -> Self {
        self.metadata.claims = claims;
        self
    }

    /// Attach descriptive HDR metadata to this view.
    #[inline]
    #[must_use]
    pub fn with_hdr(mut self, hdr: HdrMetadata) -> Self {
        self.metadata.hdr = HdrCow::from_owned(hdr);
        self
    }

    /// Borrow descriptive HDR metadata onto this view with **zero heap allocation and zero
    /// atomic refcount overhead** (ignores empty `HdrMetadata::default()`).
    #[inline]
    #[must_use]
    pub fn with_hdr_ref(mut self, hdr: &'a HdrMetadata) -> Self {
        self.metadata.hdr = HdrCow::from_borrowed(hdr);
        self
    }

    /// Attach borrowed container color provenance to this view.
    #[inline]
    #[must_use]
    pub fn with_origin(mut self, origin: &'a ColorOrigin) -> Self {
        self.metadata.origin = Some(origin);
        self
    }

    /// Replace the pending EXIF display orientation on this view.
    #[inline]
    #[must_use]
    pub fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.metadata.orientation = orientation;
        self
    }

    /// Compose an additional display transform (including reflections) onto this view's
    /// pending orientation (`self.metadata.orientation.then(delta)`) in O(1) without touching pixels.
    #[inline]
    #[must_use]
    pub fn compose_orientation(mut self, delta: Orientation) -> Self {
        self.metadata.orientation = self.metadata.orientation.then(delta);
        self
    }

    /// Active bytes of row `y` (excludes inter-row padding), tied to backing lifetime `'a`.
    ///
    /// # Panics
    ///
    /// Panics if `y >= NonZeroU32::new(self.signal.grid.height()).expect("validated height")()`.
    #[inline]
    #[must_use]
    pub fn row(&self, y: u32) -> &'a [u8] {
        let h = self.signal.grid.height();
        assert!(y < h, "row {y} out of bounds (height: {h})");
        let start = (y as usize) * self.signal.grid.backing.stride_bytes;
        &self.signal.grid.backing.data[start..start + self.row_bytes()]
    }

    /// Zero-copy layout-checked typed slice view of row `y`
    /// (e.g. `view.row_as::<rgb::Rgb<u16>>(y)`, `view.row_as::<[f32; 3]>(y)`, `view.row_as::<u16>(y)`).
    ///
    /// Semantically validates `P::matches_layout(self.format().layout)` — rejecting mismatched
    /// sample types, mismatched channel orders (e.g. `Rgba<u8>` on `BGRA8`), and non-`Full`
    /// [`BitPacking`] (e.g. `P010`, `U10_LSB`, `RGB10A2`).
    ///
    /// - For explicit handling of non-`Full` bit packing, use [`row_as_with`](Self::row_as_with)
    ///   or [`visit_rows_with_packing`](Self::visit_rows_with_packing).
    /// - For intentional raw-POD byte reinterpretation (e.g. viewing `f32` bits as `u32` or a
    ///   custom `#[repr(C)]` POD struct), use [`row_transmute`](Self::row_transmute).
    #[inline]
    pub fn row_as<P: TypedElement>(&self, y: u32) -> Result<&'a [P], At<BufferError>> {
        self.row_as_with(y, BitPackingAccess::Fail)
    }

    /// Zero-copy layout-checked typed slice view of row `y` with an explicit [`BitPackingAccess`]
    /// policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn row_as_with<P: TypedElement>(
        &self,
        y: u32,
        packing: BitPackingAccess,
    ) -> Result<&'a [P], At<BufferError>> {
        check_typed_element::<P>(self.signal.color.as_format().layout(), packing)?;
        self.row_transmute(y)
    }

    /// Zero-copy sample-checked native-endian slice view of row `y` (e.g. `&[u16]`, `&[f32]`).
    ///
    /// Rejects non-`Full` [`BitPacking`] and mismatched sample types with
    /// [`BufferError::IncompatibleLayout`]. Use [`row_samples_with`](Self::row_samples_with) for
    /// explicit [`BitPackingAccess::PassThrough`].
    #[inline]
    pub fn row_samples<S: StorageSample>(&self, y: u32) -> Result<&'a [S], At<BufferError>> {
        self.row_samples_with(y, BitPackingAccess::Fail)
    }

    /// Zero-copy sample-checked native-endian slice view of row `y` with an explicit
    /// [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn row_samples_with<S: StorageSample>(
        &self,
        y: u32,
        packing: BitPackingAccess,
    ) -> Result<&'a [S], At<BufferError>> {
        check_storage_sample::<S>(self.signal.color.as_format().layout(), packing)?;
        self.row_transmute(y)
    }

    /// Safe raw-POD byte reinterpretation of row `y` (`bytemuck::try_cast_slice`), checking only
    /// bounds, alignment, and byte divisibility without semantic layout/channel-order validation.
    ///
    /// Prefer [`row_as`](Self::row_as) or [`row_samples`](Self::row_samples) for normal pixel
    /// access; use `row_transmute` for raw bit inspection (e.g. `f32` bit patterns as `&[u32]`)
    /// or custom `#[repr(C)]` POD pixel structs.
    #[inline]
    pub fn row_transmute<P: bytemuck::Pod + Send + Sync + 'static>(
        &self,
        y: u32,
    ) -> Result<&'a [P], At<BufferError>> {
        if y >= self.signal.grid.height() {
            return Err(err_at(BufferError::OutOfBounds));
        }
        let bytes = self.row(y);
        bytemuck::try_cast_slice(bytes).map_err(|e| cast_slice_err::<P>(e, bytes.len(), "row"))
    }

    /// Visit every row as `&[S]` with an explicit [`BitPackingRead`] policy (`Fail`,
    /// `PassThrough`, or `Norm(lambda)`).
    ///
    /// When `layout.packing == BitPacking::Full` (or `PassThrough`), borrows each row zero-copy
    /// with **zero allocation**. When `BitPackingRead::Norm(norm)` runs on a non-`Full` layout,
    /// allocates a single reusable one-row scratch buffer, runs `norm(packing, &mut scratch)`,
    /// and passes `(y, &scratch)` to `f`.
    #[inline]
    pub fn visit_rows_with_packing<S, Norm, F>(
        &self,
        mode: BitPackingRead<Norm>,
        f: F,
    ) -> Result<(), At<BufferError>>
    where
        S: StorageSample,
        Norm: FnMut(BitPacking, &mut [S]),
        F: FnMut(u32, &[S]) -> Result<(), At<BufferError>>,
    {
        raw_visit_packed_rows(
            &self.signal.grid,
            self.format().layout(),
            S::SAMPLE_TYPE,
            &mut ReadBridge {
                mode,
                f,
                marker: core::marker::PhantomData,
            },
        )
    }

    /// Raw strided byte backing starting at `(0, 0)` (includes inter-row padding).
    #[inline]
    #[must_use]
    pub fn as_strided_bytes(&self) -> &'a [u8] {
        self.signal.grid.backing.data
    }

    /// Whether rows are tightly packed (`stride_bytes == row_bytes` or `height <= 1`).
    #[inline]
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.signal.grid.height() <= 1 || self.signal.grid.backing.stride_bytes == self.row_bytes()
    }

    /// Contiguous packed bytes across all rows, or `None` if padded.
    #[inline]
    #[must_use]
    pub fn as_contiguous_bytes(&self) -> Option<&'a [u8]> {
        if self.is_contiguous() {
            let total = self.row_bytes() * (self.signal.grid.height() as usize);
            Some(&self.signal.grid.backing.data[..total])
        } else {
            None
        }
    }

    /// Zero-copy layout-checked contiguous typed slice across all rows
    /// (e.g. `&[rgb::Rgba<f32>]`, `&[[u16; 3]]`, `&[u16]`).
    ///
    /// Semantically validates `P::matches_layout(self.format().layout)` (rejecting mismatched
    /// sample types, channel orders, and non-`Full` bit packing) and tight row packing.
    /// For intentional raw-POD reinterpretation, use
    /// [`as_contiguous_transmute`](Self::as_contiguous_transmute).
    #[inline]
    pub fn as_contiguous_typed<P: TypedElement>(&self) -> Result<&'a [P], At<BufferError>> {
        self.as_contiguous_typed_with(BitPackingAccess::Fail)
    }

    /// Zero-copy layout-checked contiguous typed slice across all rows with an explicit
    /// [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn as_contiguous_typed_with<P: TypedElement>(
        &self,
        packing: BitPackingAccess,
    ) -> Result<&'a [P], At<BufferError>> {
        check_typed_element::<P>(self.signal.color.as_format().layout(), packing)?;
        self.as_contiguous_transmute()
    }

    /// Zero-copy sample-checked native-endian contiguous slice across all rows (e.g. `&[u16]`).
    ///
    /// Rejects padded rows, non-`Full` bit packing, and mismatched sample types.
    #[inline]
    pub fn as_contiguous_samples<S: StorageSample>(&self) -> Result<&'a [S], At<BufferError>> {
        self.as_contiguous_samples_with(BitPackingAccess::Fail)
    }

    /// Zero-copy sample-checked native-endian contiguous slice across all rows with an explicit
    /// [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn as_contiguous_samples_with<S: StorageSample>(
        &self,
        packing: BitPackingAccess,
    ) -> Result<&'a [S], At<BufferError>> {
        check_storage_sample::<S>(self.signal.color.as_format().layout(), packing)?;
        self.as_contiguous_transmute()
    }

    /// Safe raw-POD byte reinterpretation across contiguous rows (`bytemuck::try_cast_slice`),
    /// checking tight row packing, alignment, and byte divisibility without semantic layout checks.
    #[inline]
    pub fn as_contiguous_transmute<P: bytemuck::Pod + Send + Sync + 'static>(
        &self,
    ) -> Result<&'a [P], At<BufferError>> {
        let bytes = self
            .as_contiguous_bytes()
            .ok_or_else(|| err_at(BufferError::StrideNotPixelAligned))?;
        bytemuck::try_cast_slice(bytes)
            .map_err(|e| cast_slice_err::<P>(e, bytes.len(), "contiguous"))
    }

    /// Borrow contiguous bytes if tightly packed, or fallibly copy active rows into a `Vec<u8>`.
    pub fn to_contiguous_bytes(&self) -> Result<Cow<'a, [u8]>, At<BufferError>> {
        if let Some(bytes) = self.as_contiguous_bytes() {
            return Ok(Cow::Borrowed(bytes));
        }
        let h = self.signal.grid.height();
        let rb = self.row_bytes();
        let total = rb
            .checked_mul(h as usize)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let mut out = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|_| err_at(BufferError::AllocationFailed))?;
        for y in 0..h {
            out.extend_from_slice(self.row(y));
        }
        Ok(Cow::Owned(out))
    }

    /// Zero-copy rectangular subimage view retaining parent stride and `'a` lifetime.
    pub fn crop(&self, rect: PixelRect) -> Result<PixelView<'a>, At<BufferError>> {
        let (Some(w), Some(h)) = (NonZeroU32::new(rect.width), NonZeroU32::new(rect.height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        if rect
            .x
            .checked_add(rect.width)
            .is_none_or(|e| e > self.signal.grid.width())
            || rect
                .y
                .checked_add(rect.height)
                .is_none_or(|e| e > self.signal.grid.height())
        {
            return Err(err_at(BufferError::OutOfBounds));
        }
        let bpp = self.signal.color.as_format().layout().bytes_per_pixel();
        let start =
            (rect.y as usize) * self.signal.grid.backing.stride_bytes + (rect.x as usize) * bpp;
        let end = (rect.y as usize + rect.height as usize - 1)
            * self.signal.grid.backing.stride_bytes
            + (rect.x as usize + rect.width as usize) * bpp;
        Ok(raw_view_internal(
            &self.signal.grid.backing.data[start..end],
            w,
            h,
            self.signal.grid.backing.stride_bytes,
            PackedMeta {
                color: self.signal.color.clone(),
                hdr: self.metadata.hdr.clone(),
            },
            self.metadata.claims,
            self.metadata.origin,
            self.metadata.orientation,
        ))
    }

    /// Zero-copy full-width horizontal strip view retaining `'a` lifetime.
    pub fn sub_rows(&self, start_y: u32, row_count: u32) -> Result<PixelView<'a>, At<BufferError>> {
        self.crop(PixelRect::new(
            0,
            start_y,
            self.signal.grid.width(),
            row_count,
        ))
    }

    /// Fallibly copy active pixels into a freshly allocated, tightly packed [`PixelBuf`].
    pub fn to_tight_buf(&self) -> Result<PixelBuf, At<BufferError>> {
        let h = self.signal.grid.height();
        let rb = self.row_bytes();
        let total = rb
            .checked_mul(h as usize)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
        let storage = PixelStorage::from_rows(
            self.signal.color.as_format().layout().min_alignment(),
            total,
            (0..h).map(|y| self.row(y)),
        )
        .map_err(|e| err_at(e.into()))?;
        Ok(raw_owned_internal(
            storage,
            0,
            NonZeroU32::new(self.signal.grid.width()).expect("validated width"),
            NonZeroU32::new(self.signal.grid.height()).expect("validated height"),
            rb,
            self.signal.color.as_format().clone(),
            self.metadata.claims,
            self.metadata.hdr.to_arc(),
            self.metadata.origin.cloned().and_then(box_origin),
            self.metadata.orientation,
        ))
    }

    /// Measure exact [`FloatClaims`] across all active floating-point samples.
    /// RGBX/BGRX padding is ignored. Integer sample types return [`FloatClaims::NONE`].
    #[must_use]
    pub fn measure_float_claims(&self) -> FloatClaims {
        let h = self.signal.grid.height();
        let layout = self.format().layout();
        let has_padding = layout.order().has_padding_slot();
        match layout.sample() {
            SampleType::F32 => {
                let mut acc = FloatClaims::NORMAL_UNIT_INTERVAL | FloatClaims::POSITIVE;
                for y in 0..h {
                    let row = self.row(y);
                    if let Ok(floats) = bytemuck::try_cast_slice::<u8, f32>(row) {
                        if has_padding {
                            for pixel in floats.chunks_exact(4) {
                                acc = acc & FloatClaims::measure_f32_slice(&pixel[..3]);
                            }
                        } else {
                            acc = acc & FloatClaims::measure_f32_slice(floats);
                        }
                    } else {
                        return FloatClaims::NONE;
                    }
                }
                acc
            }
            SampleType::F16 => {
                let mut acc = FloatClaims::NORMAL_UNIT_INTERVAL | FloatClaims::POSITIVE;
                for y in 0..h {
                    let row = self.row(y);
                    if let Ok(halves) =
                        bytemuck::try_cast_slice::<u8, crate::pixel_types::F16Sample>(row)
                    {
                        if has_padding {
                            for pixel in halves.chunks_exact(4) {
                                acc = acc & FloatClaims::measure_f16_slice(&pixel[..3]);
                            }
                        } else {
                            acc = acc & FloatClaims::measure_f16_slice(halves);
                        }
                    } else {
                        return FloatClaims::NONE;
                    }
                }
                acc
            }
            SampleType::F64 => {
                let mut acc = FloatClaims::NORMAL_UNIT_INTERVAL | FloatClaims::POSITIVE;
                for y in 0..h {
                    let Ok(floats) = bytemuck::try_cast_slice::<u8, f64>(self.row(y)) else {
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

impl<'a> PixelViewMut<'a> {
    /// Borrow mutable strided bytes with checked dimensions, alignment, and length (**zero heap allocation**).
    ///
    /// Pass [`&formats::RGB8_SRGB`](crate::formats::RGB8_SRGB) (or any `crate::formats::*` preset) or a borrowed
    /// `&'a PixelFormat`. If a view genuinely needs to own a dynamically constructed [`PixelFormat`],
    /// use [`new_with_format_cow`](Self::new_with_format_cow) with [`FormatCow::from_owned`] or
    /// [`FormatCow::from_arc`].
    pub fn new(
        data: &'a mut [u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: &'a PixelFormat,
    ) -> Result<Self, At<BufferError>> {
        Self::new_with_format_cow(
            data,
            width,
            height,
            stride_bytes,
            FormatCow::Borrowed(format),
        )
    }

    /// Borrow mutable strided bytes with an explicit [`FormatCow<'a>`].
    pub fn new_with_format_cow(
        data: &'a mut [u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: FormatCow<'a>,
    ) -> Result<Self, At<BufferError>> {
        let (w, h, _rb, req) = validate_geometry(
            data.len(),
            data.as_ptr(),
            width,
            height,
            stride_bytes,
            format.as_format(),
        )?;
        Ok(raw_view_mut_internal(
            &mut data[..req],
            w,
            h,
            stride_bytes,
            PackedMeta::from_format_cow(format),
            SampleClaims::NONE,
            None,
            Orientation::Identity,
        ))
    }

    /// Descriptive HDR container metadata attached to this mutable view.
    #[inline]
    #[must_use]
    pub fn hdr(&self) -> HdrMetadata {
        self.metadata.hdr.as_ref().copied().unwrap_or_default()
    }

    /// Zero-copy reference to attached non-empty HDR metadata (`None` if empty/unset).
    #[inline]
    #[must_use]
    pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
        self.metadata.hdr.as_ref()
    }

    /// Attach descriptive HDR metadata to this mutable view.
    #[inline]
    #[must_use]
    pub fn with_hdr(mut self, hdr: HdrMetadata) -> Self {
        self.metadata.hdr = HdrCow::from_owned(hdr);
        self
    }

    /// Borrow descriptive HDR metadata onto this mutable view with **zero heap allocation and
    /// zero atomic refcount overhead** (ignores empty `HdrMetadata::default()`).
    #[inline]
    #[must_use]
    pub fn with_hdr_ref(mut self, hdr: &'a HdrMetadata) -> Self {
        self.metadata.hdr = HdrCow::from_borrowed(hdr);
        self
    }

    /// Pending EXIF display orientation attached to this mutable view.
    #[inline]
    #[must_use]
    pub fn orientation(&self) -> Orientation {
        self.metadata.orientation
    }

    /// Display-oriented `(width, height)` after applying [`orientation`](Self::orientation).
    #[inline]
    #[must_use]
    pub fn display_dimensions(&self) -> (u32, u32) {
        self.metadata
            .orientation
            .output_dimensions(self.signal.grid.width(), self.signal.grid.height())
    }

    /// Replace the pending EXIF display orientation on this mutable view.
    #[inline]
    #[must_use]
    pub fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.metadata.orientation = orientation;
        self
    }

    /// Set the pending EXIF display orientation on this mutable view in place.
    #[inline]
    pub fn set_orientation(&mut self, orientation: Orientation) {
        self.metadata.orientation = orientation;
    }

    /// Compose an additional display transform (including reflections) onto this view's
    /// pending orientation (`self.metadata.orientation.then(delta)`) in O(1) without touching pixels.
    #[inline]
    #[must_use]
    pub fn compose_orientation(mut self, delta: Orientation) -> Self {
        self.metadata.orientation = self.metadata.orientation.then(delta);
        self
    }

    /// Row stride in bytes.
    #[inline]
    #[must_use]
    pub fn stride_bytes(&self) -> usize {
        self.signal.grid.backing.stride_bytes
    }

    /// Authoritative image specification.
    #[inline]
    #[must_use]
    pub fn format(&self) -> &PixelFormat {
        self.signal.color.as_format()
    }

    /// Mutable active bytes of row `y`.
    #[inline]
    pub fn row_mut(&mut self, y: u32) -> &mut [u8] {
        let h = self.signal.grid.height();
        assert!(y < h, "row {y} out of bounds (height: {h})");
        let start = (y as usize) * self.signal.grid.backing.stride_bytes;
        let rb = self.row_bytes();
        &mut self.signal.grid.backing.data[start..start + rb]
    }

    /// Zero-copy layout-checked mutable typed slice of row `y`
    /// (e.g. `&mut [rgb::Rgba<u8>]`, `&mut [[f32; 3]]`, `&mut [u16]`).
    ///
    /// Semantically validates `P::matches_layout(self.format().layout)` — rejecting mismatched
    /// sample types, mismatched channel orders, and non-`Full` [`BitPacking`].
    /// Use [`row_as_mut_with`](Self::row_as_mut_with) for explicit [`BitPackingAccess`], or
    /// [`row_transmute_mut`](Self::row_transmute_mut) for intentional raw-POD reinterpretation.
    #[inline]
    pub fn row_as_mut<P: TypedElement>(&mut self, y: u32) -> Result<&mut [P], At<BufferError>> {
        self.row_as_mut_with(y, BitPackingAccess::Fail)
    }

    /// Zero-copy layout-checked mutable typed slice of row `y` with an explicit
    /// [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn row_as_mut_with<P: TypedElement>(
        &mut self,
        y: u32,
        packing: BitPackingAccess,
    ) -> Result<&mut [P], At<BufferError>> {
        check_typed_element::<P>(self.signal.color.as_format().layout(), packing)?;
        self.row_transmute_mut(y)
    }

    /// Zero-copy sample-checked native-endian mutable slice of row `y` (e.g. `&mut [u16]`).
    ///
    /// Rejects non-`Full` [`BitPacking`] and mismatched sample types with
    /// [`BufferError::IncompatibleLayout`].
    #[inline]
    pub fn row_samples_mut<S: StorageSample>(
        &mut self,
        y: u32,
    ) -> Result<&mut [S], At<BufferError>> {
        self.row_samples_mut_with(y, BitPackingAccess::Fail)
    }

    /// Zero-copy sample-checked native-endian mutable slice of row `y` with an explicit
    /// [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn row_samples_mut_with<S: StorageSample>(
        &mut self,
        y: u32,
        packing: BitPackingAccess,
    ) -> Result<&mut [S], At<BufferError>> {
        check_storage_sample::<S>(self.signal.color.as_format().layout(), packing)?;
        self.row_transmute_mut(y)
    }

    /// Safe raw-POD mutable byte reinterpretation of row `y` (`bytemuck::try_cast_slice_mut`),
    /// checking bounds, alignment, and byte divisibility without semantic layout validation.
    #[inline]
    pub fn row_transmute_mut<P: bytemuck::Pod + Send + Sync + 'static>(
        &mut self,
        y: u32,
    ) -> Result<&mut [P], At<BufferError>> {
        if y >= self.signal.grid.height() {
            return Err(err_at(BufferError::OutOfBounds));
        }
        let bytes = self.row_mut(y);
        let len = bytes.len();
        bytemuck::try_cast_slice_mut(bytes).map_err(|e| cast_slice_err::<P>(e, len, "row"))
    }

    /// Mutate every row in place as `&mut [S]` with an explicit [`BitPackingTransform`] policy
    /// (`Fail`, `PassThrough`, or `PrePost { norm, denorm }`).
    ///
    /// When `layout.packing == BitPacking::Full`, runs `f(y, row)` directly with zero pre/post
    /// overhead. When `PrePost { norm, denorm }` runs on a non-`Full` layout, `norm(packing, row)`
    /// runs before `f(y, row)` and `denorm(packing, row)` is guaranteed to run afterwards (even on
    /// `Err` or unwind) so rows are never left in a half-normalized state.
    #[inline]
    pub fn mutate_rows_with_packing<S, Pre, Post, F>(
        &mut self,
        mode: BitPackingTransform<Pre, Post>,
        f: F,
    ) -> Result<(), At<BufferError>>
    where
        S: StorageSample,
        Pre: FnMut(BitPacking, &mut [S]),
        Post: FnMut(BitPacking, &mut [S]),
        F: FnMut(u32, &mut [S]) -> Result<(), At<BufferError>>,
    {
        raw_mutate_packed_rows(
            self,
            S::SAMPLE_TYPE,
            &mut WriteBridge {
                mode,
                f,
                marker: core::marker::PhantomData,
            },
        )
    }

    /// Mutable raw strided byte backing starting at `(0, 0)` (includes inter-row padding).
    #[inline]
    pub fn as_strided_bytes_mut(&mut self) -> &mut [u8] {
        self.signal.grid.backing.data
    }

    /// Whether rows are tightly packed (`stride_bytes == row_bytes` or `height <= 1`).
    #[inline]
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.signal.grid.height() <= 1 || self.signal.grid.backing.stride_bytes == self.row_bytes()
    }

    /// Mutable contiguous bytes if rows are tightly packed.
    #[inline]
    pub fn as_contiguous_bytes_mut(&mut self) -> Option<&mut [u8]> {
        if self.is_contiguous() {
            let total = self.row_bytes() * (self.signal.grid.height() as usize);
            Some(&mut self.signal.grid.backing.data[..total])
        } else {
            None
        }
    }

    /// Zero-copy layout-checked mutable contiguous typed slice across all rows
    /// (e.g. `&mut [rgb::Rgb<u16>]`, `&mut [[f32; 4]]`, `&mut [u16]`).
    ///
    /// Semantically validates `P::matches_layout(self.format().layout)` and tight row packing.
    /// For intentional raw-POD reinterpretation, use
    /// [`as_contiguous_transmute_mut`](Self::as_contiguous_transmute_mut).
    #[inline]
    pub fn as_contiguous_typed_mut<P: TypedElement>(
        &mut self,
    ) -> Result<&mut [P], At<BufferError>> {
        self.as_contiguous_typed_mut_with(BitPackingAccess::Fail)
    }

    /// Zero-copy layout-checked mutable contiguous typed slice across all rows with an explicit
    /// [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn as_contiguous_typed_mut_with<P: TypedElement>(
        &mut self,
        packing: BitPackingAccess,
    ) -> Result<&mut [P], At<BufferError>> {
        check_typed_element::<P>(self.signal.color.as_format().layout(), packing)?;
        self.as_contiguous_transmute_mut()
    }

    /// Zero-copy sample-checked native-endian mutable contiguous slice across all rows
    /// (e.g. `&mut [u16]`).
    ///
    /// Rejects padded rows, non-`Full` bit packing, and mismatched sample types.
    #[inline]
    pub fn as_contiguous_samples_mut<S: StorageSample>(
        &mut self,
    ) -> Result<&mut [S], At<BufferError>> {
        self.as_contiguous_samples_mut_with(BitPackingAccess::Fail)
    }

    /// Zero-copy sample-checked native-endian mutable contiguous slice across all rows with an
    /// explicit [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn as_contiguous_samples_mut_with<S: StorageSample>(
        &mut self,
        packing: BitPackingAccess,
    ) -> Result<&mut [S], At<BufferError>> {
        check_storage_sample::<S>(self.signal.color.as_format().layout(), packing)?;
        self.as_contiguous_transmute_mut()
    }

    /// Safe raw-POD mutable byte reinterpretation across contiguous rows
    /// (`bytemuck::try_cast_slice_mut`), checking tight row packing, alignment, and byte
    /// divisibility without semantic layout validation.
    #[inline]
    pub fn as_contiguous_transmute_mut<P: bytemuck::Pod + Send + Sync + 'static>(
        &mut self,
    ) -> Result<&mut [P], At<BufferError>> {
        let bytes = self
            .as_contiguous_bytes_mut()
            .ok_or_else(|| err_at(BufferError::StrideNotPixelAligned))?;
        let len = bytes.len();
        bytemuck::try_cast_slice_mut(bytes).map_err(|e| cast_slice_err::<P>(e, len, "contiguous"))
    }

    /// Borrow as an immutable [`PixelView`] (zero `Arc` refcount bump).
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> PixelView<'_> {
        raw_view_internal(
            self.signal.grid.backing.data,
            NonZeroU32::new(self.signal.grid.width()).expect("validated width"),
            NonZeroU32::new(self.signal.grid.height()).expect("validated height"),
            self.signal.grid.backing.stride_bytes,
            PackedMeta::borrowed(self.signal.color.as_format(), self.metadata.hdr.as_ref()),
            SampleClaims::NONE,
            None,
            self.metadata.orientation,
        )
    }

    /// Downgrade into an immutable [`PixelView<'a>`] keeping `'a`.
    #[inline]
    #[must_use]
    pub fn into_view(self) -> PixelView<'a> {
        raw_view_internal(
            self.signal.grid.backing.data,
            NonZeroU32::new(self.signal.grid.width()).expect("validated width"),
            NonZeroU32::new(self.signal.grid.height()).expect("validated height"),
            self.signal.grid.backing.stride_bytes,
            PackedMeta {
                color: self.signal.color,
                hdr: self.metadata.hdr,
            },
            SampleClaims::NONE,
            None,
            self.metadata.orientation,
        )
    }

    /// Consume this mutable view and return the underlying strided backing slice tied to `'a`.
    #[inline]
    #[must_use]
    pub fn into_strided_bytes_mut(self) -> &'a mut [u8] {
        self.signal.grid.backing.data
    }

    /// Mutable rectangular subimage view (zero `Arc` refcount bump).
    pub fn crop_mut(&mut self, rect: PixelRect) -> Result<PixelViewMut<'_>, At<BufferError>> {
        let (Some(w), Some(h)) = (NonZeroU32::new(rect.width), NonZeroU32::new(rect.height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        if rect
            .x
            .checked_add(rect.width)
            .is_none_or(|e| e > self.signal.grid.width())
            || rect
                .y
                .checked_add(rect.height)
                .is_none_or(|e| e > self.signal.grid.height())
        {
            return Err(err_at(BufferError::OutOfBounds));
        }
        let bpp = self.signal.color.as_format().layout().bytes_per_pixel();
        let start =
            (rect.y as usize) * self.signal.grid.backing.stride_bytes + (rect.x as usize) * bpp;
        let end = (rect.y as usize + rect.height as usize - 1)
            * self.signal.grid.backing.stride_bytes
            + (rect.x as usize + rect.width as usize) * bpp;
        Ok(raw_view_mut_internal(
            &mut self.signal.grid.backing.data[start..end],
            w,
            h,
            self.signal.grid.backing.stride_bytes,
            PackedMeta::borrowed(self.signal.color.as_format(), self.metadata.hdr.as_ref()),
            SampleClaims::NONE,
            None,
            self.metadata.orientation,
        ))
    }

    /// Mutable full-width strip view.
    pub fn sub_rows_mut(
        &mut self,
        start_y: u32,
        row_count: u32,
    ) -> Result<PixelViewMut<'_>, At<BufferError>> {
        self.crop_mut(PixelRect::new(
            0,
            start_y,
            self.signal.grid.width(),
            row_count,
        ))
    }

    /// Consume this mutable view and narrow it to a rectangular crop retaining `'a`.
    pub fn into_crop(self, rect: PixelRect) -> Result<PixelViewMut<'a>, At<BufferError>> {
        let (Some(w), Some(h)) = (NonZeroU32::new(rect.width), NonZeroU32::new(rect.height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        if rect
            .x
            .checked_add(rect.width)
            .is_none_or(|e| e > self.signal.grid.width())
            || rect
                .y
                .checked_add(rect.height)
                .is_none_or(|e| e > self.signal.grid.height())
        {
            return Err(err_at(BufferError::OutOfBounds));
        }
        let bpp = self.signal.color.as_format().layout().bytes_per_pixel();
        let start =
            (rect.y as usize) * self.signal.grid.backing.stride_bytes + (rect.x as usize) * bpp;
        let end = (rect.y as usize + rect.height as usize - 1)
            * self.signal.grid.backing.stride_bytes
            + (rect.x as usize + rect.width as usize) * bpp;
        Ok(raw_view_mut_internal(
            &mut self.signal.grid.backing.data[start..end],
            w,
            h,
            self.signal.grid.backing.stride_bytes,
            PackedMeta {
                color: self.signal.color,
                hdr: self.metadata.hdr,
            },
            SampleClaims::NONE,
            None,
            self.metadata.orientation,
        ))
    }

    /// Consume this mutable view and narrow it to a full-width strip retaining `'a`.
    pub fn into_sub_rows(
        self,
        start_y: u32,
        row_count: u32,
    ) -> Result<PixelViewMut<'a>, At<BufferError>> {
        let width = self.signal.grid.width();
        self.into_crop(PixelRect::new(0, start_y, width, row_count))
    }
}

impl PixelBuf {
    /// Fallibly clone this buffer, preserving alignment, metadata, claims, origin, and orientation.
    pub fn try_clone(&self) -> Result<Self, At<BufferError>> {
        let align = self.signal.color.layout().min_alignment();
        let cloned_storage = self
            .signal
            .grid
            .backing
            .slab
            .try_clone()
            .map_err(|e| err_at(e.into()))?;
        let (storage, offset, stride) = if align > 1
            && ((cloned_storage.as_bytes().as_ptr() as usize
                + self.signal.grid.backing.byte_offset)
                % align
                != 0
                || self.signal.grid.backing.stride_bytes % align != 0)
        {
            let h = self.signal.grid.height;
            let rb = self.row_bytes();
            let total = rb
                .checked_mul(h as usize)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
            let view = self.as_view();
            let native = PixelStorage::from_rows(
                self.signal.color.layout().min_alignment(),
                total,
                (0..h).map(|y| view.row(y)),
            )
            .map_err(|e| err_at(e.into()))?;
            (native, 0, rb)
        } else {
            (
                cloned_storage,
                self.signal.grid.backing.byte_offset,
                self.signal.grid.backing.stride_bytes,
            )
        };
        Ok(raw_owned_internal(
            storage,
            offset,
            NonZeroU32::new(self.signal.grid.width as u32).expect("validated width"),
            NonZeroU32::new(self.signal.grid.height).expect("validated height"),
            stride,
            self.signal.color.clone(),
            self.metadata.claims,
            self.metadata.hdr.clone(),
            self.metadata.origin.clone(),
            self.metadata.orientation,
        ))
    }

    /// Fallibly allocate a tightly packed black-filled buffer backed by native sample storage.
    ///
    /// When `spec.color.alpha() == AlphaMode::Opaque`, the alpha channel is initialized to
    /// canonical full opacity (`255`, `65535`, `1.0`, or packed max code) so stored pixels
    /// honor the [`AlphaMode::Opaque`] invariant immediately.
    ///
    /// For solid opaque signal-white initialization, use
    /// [`new_signal_white`](Self::new_signal_white) or
    /// [`new_with_fill`](Self::new_with_fill). To skip the alpha-fill pass when you will
    /// overwrite every pixel, allocate via [`new_raw_zeroed`](Self::new_raw_zeroed) with
    /// [`AlphaMode::Straight`], fill all pixels, and retag zero-copy with
    /// [`into_opaque_verified`](Self::into_opaque_verified) or [`assume_opaque`](Self::assume_opaque).
    pub fn new(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        Self::new_with_fill(width, height, format, RowAlign::Tight, BufFill::Black)
    }

    /// Fallibly allocate a tightly packed buffer filled with the format's nominal signal-white
    /// sample pattern and canonical maximum on any alpha slot.
    ///
    /// RGB and gray use the code for nominal signal white (`1.0` after range
    /// normalization). On PQ that code represents 10,000 cd/m². On
    /// display-rendered HLG it represents the selected display peak. Linear
    /// RGB uses `1.0` even when the format can store larger values.
    ///
    /// XYZ uses the format's white-point chromaticity at `Y = 1.0`. Oklab
    /// uses `[1, 0, 0]` and non-inverted CMYK uses zero ink. For a
    /// luminance-calibrated fill, convert from linear samples with an explicit
    /// [`DiffuseWhite`](crate::DiffuseWhite) anchor.
    pub fn new_signal_white(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        Self::new_with_fill(width, height, format, RowAlign::Tight, BufFill::SignalWhite)
    }

    /// Fallibly allocate a black-filled buffer with explicit row alignment
    /// (`Tight`, `Cache64`, `PixelCache64`, `Samples(n)`).
    ///
    /// For `Cache64` and `PixelCache64`, storage is allocated as 64-byte aligned
    /// [`AlignedSamples`] so both the first pixel and every
    /// row start land on a 64-byte boundary. When `format.color.alpha() == AlphaMode::Opaque`,
    /// alpha samples are initialized to full opacity.
    pub fn new_aligned(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
        align: RowAlign,
    ) -> Result<Self, At<BufferError>> {
        Self::new_with_fill(width, height, format, align, BufFill::Black)
    }

    /// Fallibly allocate a buffer with explicit row alignment and initial [`BufFill`]
    /// (`Black` or `SignalWhite`).
    pub fn new_with_fill(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
        align: RowAlign,
        fill: BufFill,
    ) -> Result<Self, At<BufferError>> {
        raw_pixel_new_with_fill(width, height, format.into(), align, fill)
    }

    /// Fallibly allocate raw zero-filled OS pages with **no alpha-fill pass** for maximum
    /// decoder/renderer write throughput.
    ///
    /// Refuses [`AlphaMode::Opaque`] on layouts with an alpha slot with
    /// [`BufferError::UnverifiedOpaqueAlpha`] so an opaque-tagged buffer can never silently
    /// contain zero alpha. Allocate with [`AlphaMode::Straight`], write every
    /// pixel including full alpha, then retag zero-copy via
    /// [`into_opaque_verified`](Self::into_opaque_verified),
    /// [`into_opaque_filled`](Self::into_opaque_filled), or [`assume_opaque`](Self::assume_opaque).
    #[doc(alias = "new_zeroed")]
    pub fn new_raw_zeroed(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        Self::new_raw_zeroed_aligned(width, height, format, RowAlign::Tight)
    }

    /// Fallibly allocate raw zero-filled aligned OS pages with **no alpha-fill pass**,
    /// refusing [`AlphaMode::Opaque`] on layouts with an alpha slot.
    #[doc(alias = "new_zeroed_aligned")]
    pub fn new_raw_zeroed_aligned(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
        align: RowAlign,
    ) -> Result<Self, At<BufferError>> {
        raw_pixel_new_raw_zeroed_aligned(width, height, format.into(), align)
    }

    /// Fallibly allocate tight native storage validated upfront for a zero-copy [`InteropTarget`].
    pub fn new_for_interop(
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
        target: InteropTarget,
    ) -> Result<Self, At<BufferError>> {
        let spec = format.into();
        if !spec.supports_interop(target) {
            return Err(err_at(BufferError::InteropUnsupported));
        }
        Self::new(width, height, spec)
    }

    /// Adopt tightly packed bytes (`Vec<u8>`), handling odd-address allocators safely.
    ///
    /// - For 1-byte sample formats (`U8`, `I8`), adopts `bytes` **zero-copy** at any address.
    /// - For wider samples (`U16`, `F16`, `F32`, `F64`), adopts zero-copy when the pointer
    ///   happens to be sample-aligned, and fallibly copies into properly aligned native
    ///   [`PixelStorage`] when the allocator returned a misaligned address (e.g. odd address).
    ///
    /// To recover `bytes` intact on error, use [`from_bytes_recover`](Self::from_bytes_recover).
    pub fn from_bytes(
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        Self::from_bytes_recover(bytes, width, height, format).map_err(|(e, _)| e)
    }

    /// Adopt tightly packed bytes (`Vec<u8>`), returning `Err((err, bytes))` with the original
    /// `Vec<u8>` untouched on validation or allocation failure.
    #[allow(clippy::result_large_err)]
    pub fn from_bytes_recover(
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, (At<BufferError>, Vec<u8>)> {
        raw_pixel_from_bytes_recover(bytes, width, height, format.into())
    }

    /// Adopt a tightly packed typed `Vec<P>` (pixels like `Vec<rgb::Rgb<u16>>`, arrays `[u8; 3]`,
    /// or raw samples like `Vec<f32>`).
    ///
    /// Validates that `P` is structurally compatible with `format.layout` (preventing silent
    /// reinterpretation such as `Vec<i32>` as `RGBF32`). Note that untyped integer literals
    /// (`vec![255, 0, 0]`) default to `Vec<i32>` in Rust and will be rejected for `U8` layouts;
    /// annotate the first element (e.g. `vec![255u8, 0, 0]`) or use [`from_bytes`](Self::from_bytes).
    /// For intentional raw byte reinterpretation, use [`from_pod_bytes`](Self::from_pod_bytes).
    ///
    /// **Zero-copy** whenever `align_of::<P>() == format.layout.min_alignment()` and
    /// `bytemuck::allocation::try_cast_vec` succeeds (preserving exact deallocation alignment!).
    /// Otherwise fallibly copies into native-aligned [`PixelStorage`].
    ///
    /// To recover `pixels` intact on error, use [`from_typed_recover`](Self::from_typed_recover).
    #[inline]
    pub fn from_typed<P: TypedElement>(
        pixels: Vec<P>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        Self::from_typed_recover(pixels, width, height, format).map_err(|(e, _)| e)
    }

    /// Adopt a tightly packed typed `Vec<P>`, returning `Err((err, pixels))` with the original
    /// `Vec<P>` untouched on validation or allocation failure.
    #[allow(clippy::result_large_err)]
    #[inline]
    pub fn from_typed_recover<P: TypedElement>(
        pixels: Vec<P>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, (At<BufferError>, Vec<P>)> {
        let spec = format.into();
        let proof = raw_validate_typed_input(
            bytemuck::cast_slice(&pixels),
            width,
            height,
            &spec,
            P::matches_layout(spec.layout()),
            core::any::type_name::<P>(),
        );
        raw_adopt_checked(pixels, proof, spec)
    }

    /// Adopt a tightly packed scalar sample `Vec<S>` (`Vec<u8>`, `Vec<u16>`, `Vec<f32>`, etc.).
    #[inline]
    pub fn from_samples<S: StorageSample>(
        samples: Vec<S>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        let spec = format.into();
        raw_constructor_sample(S::SAMPLE_TYPE, core::any::type_name::<S>(), spec.layout())?;
        Self::from_pod_bytes(samples, width, height, spec)
    }

    /// Adopt a tightly packed `rgb` pixel `Vec<P>` (`Vec<rgb::Rgb<u8>>`, etc.) with an explicit
    /// [`crate::ColorSpace`] (deriving [`SampleLayout`] from `P::LAYOUT`).
    #[cfg(feature = "rgb")]
    #[inline]
    pub fn from_pixels_with_color<P: crate::interop::PixelType>(
        pixels: Vec<P>,
        width: u32,
        height: u32,
        color: crate::ColorSpace,
    ) -> Result<Self, At<BufferError>> {
        Self::from_pod_bytes(
            pixels,
            width,
            height,
            PixelFormat::new(P::LAYOUT, color)
                .map_err(|e| whereat::at!(BufferError::InvalidFormat(*e.error())))?,
        )
    }

    /// Explicitly reinterpret any tightly packed `Vec<P: bytemuck::Pod + Send + Sync + 'static>` in native endianness
    /// as raw pixel bytes matching `format` without checking element-to-layout compatibility.
    #[inline]
    pub fn from_pod_bytes<P: bytemuck::Pod + Send + Sync + 'static>(
        pixels: Vec<P>,
        width: u32,
        height: u32,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        let spec = format.into();
        let proof = raw_validate_typed_input(
            bytemuck::cast_slice(&pixels),
            width,
            height,
            &spec,
            true,
            "",
        );
        raw_adopt_checked(pixels, proof, spec).map_err(|(e, _)| e)
    }

    /// Checked construction from owned [`PixelStorage`], byte offset, dimensions, byte stride, and
    /// format with fresh default metadata (`claims = NONE`, `hdr = empty`, `origin = assumed`,
    /// `orientation = Identity`).
    ///
    /// To restore descriptive metadata from [`PixelBuf::into_parts`], use
    /// [`from_parts`](Self::from_parts) or [`from_parts_recover`](Self::from_parts_recover).
    pub fn from_storage_parts(
        storage: PixelStorage,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        raw_pixel_from_storage_parts(
            storage,
            byte_offset,
            width,
            height,
            stride_bytes,
            format.into(),
        )
    }

    /// Checked reconstruction from a [`PixelBufParts`] struct (preserving `hdr`, `origin`,
    /// and `orientation`, starting with [`SampleClaims::NONE`]).
    ///
    /// Because detached storage can be mutated while outside [`PixelBuf`], reconstructed
    /// buffers never inherit pre-decomposition sample claims.
    ///
    /// On validation failure, `parts` is dropped; use
    /// [`from_parts_recover`](Self::from_parts_recover) to recover the allocation intact.
    pub fn from_parts(parts: PixelBufParts) -> Result<Self, At<BufferError>> {
        Self::from_parts_recover(parts).map_err(|(err, _)| err)
    }

    /// Checked reconstruction from [`PixelBufParts`], returning `Err((err, parts))` with the
    /// original allocation and metadata intact on validation failure.
    ///
    /// Starts with [`SampleClaims::NONE`] because detached storage may have been edited.
    #[allow(clippy::result_large_err)]
    pub fn from_parts_recover(
        parts: PixelBufParts,
    ) -> Result<Self, (At<BufferError>, PixelBufParts)> {
        let bytes = parts.storage.as_bytes();
        let Some(slice) = bytes.get(parts.byte_offset..) else {
            return Err((err_at(BufferError::InsufficientData), parts));
        };
        let (w, h, _rb, _req) = match validate_geometry(
            slice.len(),
            slice.as_ptr(),
            parts.width,
            parts.height,
            parts.stride_bytes,
            &parts.format,
        ) {
            Ok(dims) => dims,
            Err(e) => return Err((e, parts)),
        };
        Ok(raw_owned_internal(
            parts.storage,
            parts.byte_offset,
            w,
            h,
            parts.stride_bytes,
            parts.format,
            SampleClaims::NONE,
            box_hdr(parts.hdr),
            box_origin(parts.origin),
            parts.orientation,
        ))
    }

    /// Adopt an immutable external owned backing (`Arc<[u8]>`, `Arc<[u16]>`, `&'static [u8]`,
    /// memory-mapped file wrapper, shared buffer pool handle, etc.) **zero-copy**.
    ///
    /// Validates geometry and sample alignment BEFORE boxing `storage`; on error, returns
    /// `Err((err, storage))` with zero heap allocation and `storage` completely untouched.
    ///
    /// Read access (`as_view`, `row`, `PixelSource`) is strictly zero-copy. Requesting
    /// mutable access (`as_view_mut`, `try_cow_view_mut`, `make_mut`) transparently
    /// performs copy-on-write into owned aligned storage without mutating `storage`.
    /// Call [`into_external`](Self::into_external) to recover `S` zero-copy.
    #[allow(clippy::result_large_err)]
    #[inline]
    pub fn from_external<S: ByteStorage + Send + Sync + 'static>(
        storage: S,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, (At<BufferError>, S)> {
        Self::from_external_with_byte_offset(storage, 0, width, height, stride_bytes, format)
    }

    /// Adopt an immutable external owned backing starting at `byte_offset` bytes **zero-copy**.
    ///
    /// Returns `Err((err, storage))` untouched on validation failure with zero heap allocation.
    #[allow(clippy::result_large_err)]
    #[inline]
    pub fn from_external_with_byte_offset<S: ByteStorage + Send + Sync + 'static>(
        storage: S,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, (At<BufferError>, S)> {
        let spec = format.into();
        let check = raw_external_geometry(
            storage.as_bytes(),
            byte_offset,
            width,
            height,
            stride_bytes,
            &spec,
        );
        let (w, h, _rb, _req) = match check {
            Ok(dims) => dims,
            Err(e) => return Err((e, storage)),
        };
        Ok(raw_owned_internal(
            PixelStorage::from_external(storage),
            byte_offset,
            w,
            h,
            stride_bytes,
            spec,
            SampleClaims::NONE,
            None,
            None,
            Orientation::Identity,
        ))
    }

    /// Adopt a mutable external owned backing (`Box<[T]>`, custom-allocator wrapper, mutable
    /// pool lease, FFI writable buffer, etc.) **zero-copy** for both reads and in-place writes.
    ///
    /// Validates geometry and sample alignment BEFORE boxing `storage`; on error, returns
    /// `Err((err, storage))` with zero heap allocation and `storage` completely untouched.
    /// Call [`into_external_mut`](Self::into_external_mut) to recover `S` zero-copy.
    #[allow(clippy::result_large_err)]
    #[inline]
    pub fn from_external_mut<S: ByteStorageMut + Send + Sync + 'static>(
        storage: S,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, (At<BufferError>, S)> {
        Self::from_external_mut_with_byte_offset(storage, 0, width, height, stride_bytes, format)
    }

    /// Adopt a mutable external owned backing starting at `byte_offset` bytes **zero-copy**.
    ///
    /// Returns `Err((err, storage))` untouched on validation failure with zero heap allocation.
    #[allow(clippy::result_large_err)]
    #[inline]
    pub fn from_external_mut_with_byte_offset<S: ByteStorageMut + Send + Sync + 'static>(
        storage: S,
        byte_offset: usize,
        width: u32,
        height: u32,
        stride_bytes: usize,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, (At<BufferError>, S)> {
        let spec = format.into();
        let check = raw_external_geometry(
            storage.as_bytes(),
            byte_offset,
            width,
            height,
            stride_bytes,
            &spec,
        );
        let (w, h, _rb, _req) = match check {
            Ok(dims) => dims,
            Err(e) => return Err((e, storage)),
        };
        Ok(raw_owned_internal(
            PixelStorage::from_external_mut(storage),
            byte_offset,
            w,
            h,
            stride_bytes,
            spec,
            SampleClaims::NONE,
            None,
            None,
            Orientation::Identity,
        ))
    }

    /// Whether this buffer is backed by an external owner (`from_external` or `from_external_mut`).
    #[inline]
    #[must_use]
    pub fn is_external(&self) -> bool {
        self.signal.grid.backing.slab.is_external()
    }

    /// Whether mutable access modifies the current backing in place without copy-on-write.
    #[inline]
    #[must_use]
    pub fn is_mutable_in_place(&self) -> bool {
        self.signal.grid.backing.slab.is_mutable_in_place()
    }

    /// Borrow the external owner if backed by an external owner of concrete type `S`.
    #[inline]
    #[must_use]
    pub fn external_ref<S: 'static>(&self) -> Option<&S> {
        self.signal.grid.backing.slab.external_ref::<S>()
    }

    /// Recover an immutable external owner `S` zero-copy; returns `Err(self)` untouched otherwise.
    #[allow(clippy::result_large_err)]
    #[inline]
    pub fn into_external<S: 'static>(mut self) -> Result<S, Self> {
        match self.signal.grid.backing.slab.into_external::<S>() {
            Ok(owner) => Ok(owner),
            Err(storage) => {
                self.signal.grid.backing.slab = storage;
                Err(self)
            }
        }
    }

    /// Recover a mutable external owner `S` zero-copy; returns `Err(self)` untouched otherwise.
    #[allow(clippy::result_large_err)]
    #[inline]
    pub fn into_external_mut<S: 'static>(mut self) -> Result<S, Self> {
        match self.signal.grid.backing.slab.into_external_mut::<S>() {
            Ok(owner) => Ok(owner),
            Err(storage) => {
                self.signal.grid.backing.slab = storage;
                Err(self)
            }
        }
    }

    /// Ensure backing storage is mutable in place, fallibly promoting immutable external
    /// storage ([`PixelStorage::External`]) via copy-on-write into properly aligned owned storage.
    ///
    /// No-op (zero copy, zero allocation) for native `Vec`, `Aligned64`, and `ExternalMut` buffers.
    #[doc(alias = "cow")]
    #[doc(alias = "copy_on_write")]
    pub fn make_mut(&mut self) -> Result<(), At<BufferError>> {
        let size = (self.width(), self.height());
        let bpe = self.format().layout().bytes_per_pixel();
        crate::grid::raw_make_owned_mut(&mut self.signal.grid.backing, size, bpe)
    }

    /// Stride in bytes.
    #[inline]
    #[must_use]
    pub fn stride_bytes(&self) -> usize {
        self.signal.grid.backing.stride_bytes
    }

    /// Leading byte offset inside backing storage.
    #[inline]
    #[must_use]
    pub fn byte_offset(&self) -> usize {
        self.signal.grid.backing.byte_offset
    }

    /// Authoritative image specification.
    #[inline]
    #[must_use]
    pub fn format(&self) -> &PixelFormat {
        &self.signal.color
    }

    /// Relabel specification metadata without modifying pixel bytes, preserving numeric sample
    /// type, bit packing, and `bytes_per_pixel` (e.g. relabeling color space or channel order).
    ///
    /// Rejects changes to `sample` type or `packing` (use
    /// [`reinterpret_bytes`](Self::reinterpret_bytes) for deliberate raw-byte reinterpretation
    /// across sample types). Clears cached [`SampleClaims`] and resets [`ColorOrigin`] to
    /// [`ColorOrigin::assumed`] whenever `format.color` changes.
    pub fn relabel_format(self, format: impl Into<PixelFormat>) -> Result<Self, At<BufferError>> {
        raw_pixel_relabel_format(self, format.into())
    }

    /// Relabel only the color space metadata without modifying pixel bytes, keeping the exact
    /// [`SampleLayout`].
    ///
    /// Does **not** convert pixel values (use `zenpixels-convert` to convert colors). Resets
    /// [`ColorOrigin`] to [`ColorOrigin::assumed`] when `color` changes and clears cached
    /// [`SampleClaims`] when signal range, alpha mode, or color model changes.
    pub fn relabel_color(mut self, color: crate::ColorSpace) -> Result<Self, At<BufferError>> {
        let new_spec = PixelFormat::new(self.signal.color.layout(), color)
            .map_err(|e| whereat::at!(BufferError::InvalidFormat(*e.error())))?;
        let color_changed = new_spec.color() != self.signal.color.color();
        let same_claims_domain = new_spec.color().range() == self.signal.color.color().range()
            && new_spec.color().alpha() == self.signal.color.color().alpha()
            && core::mem::discriminant(new_spec.color())
                == core::mem::discriminant(self.signal.color.color());
        self.signal.grid.layout = new_spec.layout();
        self.signal.color = new_spec;
        if !same_claims_domain {
            self.metadata.claims = SampleClaims::NONE;
        }
        if color_changed {
            self.metadata.origin = None;
        }
        Ok(self)
    }

    /// Deliberately reinterpret the raw pixel bytes under a new [`PixelFormat`] with identical
    /// `bytes_per_pixel` and satisfied sample alignment (permits changing `sample` type and
    /// `packing`, e.g. `U8` ↔ `I8` or `U16` ↔ `F16`).
    ///
    /// Does **not** convert pixel values. Always clears cached [`SampleClaims`], [`ColorOrigin`],
    /// and [`HdrMetadata`].
    pub fn reinterpret_bytes(
        self,
        format: impl Into<PixelFormat>,
    ) -> Result<Self, At<BufferError>> {
        raw_pixel_reinterpret_bytes(self, format.into())
    }

    /// Scan every active pixel to verify its alpha slot equals its canonical maximum value, then
    /// retag this buffer as [`AlphaMode::Opaque`] with `claims.all_opaque = true` (zero copy).
    ///
    /// Performs the full-pixel scan itself — no prior [`assume_claims`](Self::assume_claims) call is
    /// required. Returns [`BufferError::IncompatibleLayout`] if the layout has no alpha slot, or
    /// [`BufferError::UnverifiedOpaqueAlpha`] if any alpha sample is not at channel maximum.
    #[doc(alias = "verify_opaque")]
    #[doc(alias = "mark_opaque")]
    pub fn into_opaque_verified(mut self) -> Result<Self, At<BufferError>> {
        if !self.signal.color.layout().order().has_alpha_slot() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let new_spec = self
            .signal
            .color
            .clone()
            .with_alpha(AlphaMode::Opaque)
            .map_err(|e| whereat::at!(BufferError::InvalidFormat(*e.error())))?;
        let bytes =
            &self.signal.grid.backing.slab.as_bytes()[self.signal.grid.backing.byte_offset..];
        if !check_alpha_all_max(
            bytes,
            self.signal.grid.width as u32,
            self.signal.grid.height,
            self.signal.grid.backing.stride_bytes,
            self.signal.color.layout(),
        ) {
            return Err(err_at(BufferError::UnverifiedOpaqueAlpha));
        }
        self.signal.grid.layout = new_spec.layout();
        self.signal.color = new_spec;
        self.metadata.claims.all_opaque = true;
        self.metadata.claims.binary_alpha = true;
        Ok(self)
    }

    /// Fill every active pixel's alpha slot to its canonical maximum value and retag this buffer
    /// as [`AlphaMode::Opaque`] with `claims.all_opaque = true` (in place, promoting immutable
    /// external storage via copy-on-write if needed).
    pub fn into_opaque_filled(mut self) -> Result<Self, At<BufferError>> {
        if !self.signal.color.layout().order().has_alpha_slot() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let new_spec = self
            .signal
            .color
            .clone()
            .with_alpha(AlphaMode::Opaque)
            .map_err(|e| whereat::at!(BufferError::InvalidFormat(*e.error())))?;
        self.make_mut()?;
        let layout = self.signal.color.layout();
        let off = self.signal.grid.backing.byte_offset;
        let w = self.signal.grid.width as u32;
        let h = self.signal.grid.height;
        let stride = self.signal.grid.backing.stride_bytes;
        fill_alpha_max_unconditional(
            &mut self.signal.grid.backing.slab.as_bytes_mut()[off..],
            w,
            h,
            stride,
            layout,
        );
        self.signal.grid.layout = new_spec.layout();
        self.signal.color = new_spec;
        self.metadata.claims.all_opaque = true;
        self.metadata.claims.binary_alpha = true;
        Ok(self)
    }

    /// Retag this buffer as [`AlphaMode::Opaque`] in O(1) without scanning pixels, asserting
    /// that the caller already filled every active alpha sample to channel maximum.
    ///
    /// Pairs with [`new_raw_zeroed`](Self::new_raw_zeroed) for maximum-speed decoder/renderer fill loops:
    /// allocate zeroed with [`AlphaMode::Straight`], write every pixel including `A = max`,
    /// then call `assume_opaque()`.
    pub fn assume_opaque(mut self) -> Result<Self, At<BufferError>> {
        if !self.signal.color.layout().order().has_alpha_slot() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let new_spec = self
            .signal
            .color
            .clone()
            .with_alpha(AlphaMode::Opaque)
            .map_err(|e| whereat::at!(BufferError::InvalidFormat(*e.error())))?;
        self.signal.grid.layout = new_spec.layout();
        self.signal.color = new_spec;
        self.metadata.claims.all_opaque = true;
        self.metadata.claims.binary_alpha = true;
        Ok(self)
    }

    /// Read the sample claims attached to the buffer in constant time.
    #[inline]
    #[must_use]
    pub fn attached_claims(&self) -> SampleClaims {
        self.metadata.claims
    }

    /// Attach caller-asserted [`SampleClaims`] (caller assumes responsibility for validity;
    /// cleared on next mutable pixel access).
    #[inline]
    pub fn assume_claims(&mut self, claims: SampleClaims) {
        self.metadata.claims = claims;
    }

    /// Descriptive HDR container metadata.
    #[inline]
    #[must_use]
    pub fn hdr(&self) -> HdrMetadata {
        unbox_hdr(&self.metadata.hdr)
    }

    /// Zero-copy reference to attached non-empty HDR metadata (`None` if empty/unset).
    #[inline]
    #[must_use]
    pub fn hdr_ref(&self) -> Option<&HdrMetadata> {
        self.metadata.hdr.as_deref()
    }

    /// Attach descriptive HDR container metadata.
    #[inline]
    #[must_use]
    pub fn with_hdr(mut self, hdr: HdrMetadata) -> Self {
        self.metadata.hdr = box_hdr(hdr);
        self
    }

    /// Original container color provenance.
    #[inline]
    #[must_use]
    pub fn origin(&self) -> &ColorOrigin {
        origin_ref(&self.metadata.origin)
    }

    /// Attach container color provenance.
    #[inline]
    #[must_use]
    pub fn with_origin(mut self, origin: ColorOrigin) -> Self {
        self.metadata.origin = box_origin(origin);
        self
    }

    /// Pending EXIF display orientation attached to this buffer (defaults to [`Orientation::Identity`]).
    #[inline]
    #[must_use]
    pub fn orientation(&self) -> Orientation {
        self.metadata.orientation
    }

    /// Display-oriented `(width, height)` after applying [`orientation`](Self::orientation).
    #[inline]
    #[must_use]
    pub fn display_dimensions(&self) -> (u32, u32) {
        self.metadata
            .orientation
            .output_dimensions(self.signal.grid.width as u32, self.signal.grid.height)
    }

    /// Replace the pending EXIF display orientation on this buffer.
    #[inline]
    #[must_use]
    pub fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.metadata.orientation = orientation;
        self
    }

    /// Set the pending EXIF display orientation on this buffer in place.
    #[inline]
    pub fn set_orientation(&mut self, orientation: Orientation) {
        self.metadata.orientation = orientation;
    }

    /// Compose an additional display transform (including reflections) onto this buffer's
    /// pending orientation (`self.metadata.orientation.then(delta)`) in O(1) without touching or copying pixels.
    #[inline]
    #[must_use]
    pub fn compose_orientation(mut self, delta: Orientation) -> Self {
        self.metadata.orientation = self.metadata.orientation.then(delta);
        self
    }

    /// Borrow active pixel bytes for row `y` (`len == row_bytes()`).
    ///
    /// # Panics
    ///
    /// Panics if `y >= NonZeroU32::new(self.signal.grid.height).expect("validated height")()`.
    #[inline]
    #[must_use]
    pub fn row(&self, y: u32) -> &[u8] {
        let h = self.signal.grid.height;
        assert!(y < h, "row index {y} out of bounds ({h})");
        let start = self.signal.grid.backing.byte_offset
            + (y as usize) * self.signal.grid.backing.stride_bytes;
        &self.signal.grid.backing.slab.as_bytes()[start..start + self.row_bytes()]
    }

    /// Whether rows are tightly packed (`stride_bytes() == row_bytes()` or `height() <= 1`).
    #[inline]
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.signal.grid.height <= 1 || self.signal.grid.backing.stride_bytes == self.row_bytes()
    }

    /// Borrow contiguous packed pixel bytes across all rows, or `None` if padded.
    #[inline]
    #[must_use]
    pub fn as_contiguous_bytes(&self) -> Option<&[u8]> {
        if self.is_contiguous() {
            let total = self.row_bytes() * (self.signal.grid.height as usize);
            Some(
                &self.signal.grid.backing.slab.as_bytes()[self.signal.grid.backing.byte_offset
                    ..self.signal.grid.backing.byte_offset + total],
            )
        } else {
            None
        }
    }

    /// Zero-copy layout-checked typed slice view of row `y`
    /// (e.g. `buf.row_as::<rgb::Rgb<u16>>(y)`, `buf.row_as::<[f32; 3]>(y)`, `buf.row_as::<u16>(y)`).
    ///
    /// Semantically validates `P::matches_layout(self.format().layout)` — rejecting mismatched
    /// sample types, mismatched channel orders (e.g. `Rgba<u8>` on `BGRA8`), and non-`Full`
    /// [`BitPacking`]. Use [`row_as_with`](Self::row_as_with) for explicit [`BitPackingAccess`],
    /// or [`row_transmute`](Self::row_transmute) for intentional raw-POD byte reinterpretation.
    #[inline]
    pub fn row_as<P: TypedElement>(&self, y: u32) -> Result<&[P], At<BufferError>> {
        self.row_as_with(y, BitPackingAccess::Fail)
    }

    /// Zero-copy layout-checked typed slice view of row `y` with an explicit [`BitPackingAccess`]
    /// policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn row_as_with<P: TypedElement>(
        &self,
        y: u32,
        packing: BitPackingAccess,
    ) -> Result<&[P], At<BufferError>> {
        check_typed_element::<P>(self.signal.color.layout(), packing)?;
        self.row_transmute(y)
    }

    /// Zero-copy sample-checked native-endian slice view of row `y` (e.g. `&[u16]`, `&[f32]`).
    ///
    /// Rejects non-`Full` [`BitPacking`] and mismatched sample types with
    /// [`BufferError::IncompatibleLayout`].
    #[inline]
    pub fn row_samples<S: StorageSample>(&self, y: u32) -> Result<&[S], At<BufferError>> {
        self.row_samples_with(y, BitPackingAccess::Fail)
    }

    /// Zero-copy sample-checked native-endian slice view of row `y` with an explicit
    /// [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn row_samples_with<S: StorageSample>(
        &self,
        y: u32,
        packing: BitPackingAccess,
    ) -> Result<&[S], At<BufferError>> {
        check_storage_sample::<S>(self.signal.color.layout(), packing)?;
        self.row_transmute(y)
    }

    /// Safe raw-POD byte reinterpretation of row `y` (`bytemuck::try_cast_slice`), checking only
    /// bounds, alignment, and byte divisibility without semantic layout validation.
    #[inline]
    pub fn row_transmute<P: bytemuck::Pod + Send + Sync + 'static>(
        &self,
        y: u32,
    ) -> Result<&[P], At<BufferError>> {
        if y >= self.signal.grid.height {
            return Err(err_at(BufferError::OutOfBounds));
        }
        let bytes = self.row(y);
        bytemuck::try_cast_slice(bytes).map_err(|e| cast_slice_err::<P>(e, bytes.len(), "row"))
    }

    /// Visit every row as `&[S]` with an explicit [`BitPackingRead`] policy (`Fail`,
    /// `PassThrough`, or `Norm(lambda)`).
    #[inline]
    pub fn visit_rows_with_packing<S, Norm, F>(
        &self,
        mode: BitPackingRead<Norm>,
        f: F,
    ) -> Result<(), At<BufferError>>
    where
        S: StorageSample,
        Norm: FnMut(BitPacking, &mut [S]),
        F: FnMut(u32, &[S]) -> Result<(), At<BufferError>>,
    {
        self.as_view().visit_rows_with_packing(mode, f)
    }

    /// Zero-copy layout-checked contiguous typed slice across all rows
    /// (e.g. `&[rgb::Rgb<u16>]`, `&[[f32; 3]]`, `&[u16]`).
    ///
    /// Semantically validates `P::matches_layout(self.format().layout)` and tight row packing.
    /// For intentional raw-POD reinterpretation, use
    /// [`as_contiguous_transmute`](Self::as_contiguous_transmute).
    #[inline]
    pub fn as_contiguous_typed<P: TypedElement>(&self) -> Result<&[P], At<BufferError>> {
        self.as_contiguous_typed_with(BitPackingAccess::Fail)
    }

    /// Zero-copy layout-checked contiguous typed slice across all rows with an explicit
    /// [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn as_contiguous_typed_with<P: TypedElement>(
        &self,
        packing: BitPackingAccess,
    ) -> Result<&[P], At<BufferError>> {
        check_typed_element::<P>(self.signal.color.layout(), packing)?;
        self.as_contiguous_transmute()
    }

    /// Zero-copy sample-checked native-endian contiguous slice across all rows (e.g. `&[u16]`).
    ///
    /// Rejects padded rows, non-`Full` bit packing, and mismatched sample types.
    #[inline]
    pub fn as_contiguous_samples<S: StorageSample>(&self) -> Result<&[S], At<BufferError>> {
        self.as_contiguous_samples_with(BitPackingAccess::Fail)
    }

    /// Zero-copy sample-checked native-endian contiguous slice across all rows with an explicit
    /// [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn as_contiguous_samples_with<S: StorageSample>(
        &self,
        packing: BitPackingAccess,
    ) -> Result<&[S], At<BufferError>> {
        check_storage_sample::<S>(self.signal.color.layout(), packing)?;
        self.as_contiguous_transmute()
    }

    /// Safe raw-POD byte reinterpretation across contiguous rows (`bytemuck::try_cast_slice`),
    /// checking tight row packing, alignment, and byte divisibility without semantic layout checks.
    #[inline]
    pub fn as_contiguous_transmute<P: bytemuck::Pod + Send + Sync + 'static>(
        &self,
    ) -> Result<&[P], At<BufferError>> {
        let bytes = self
            .as_contiguous_bytes()
            .ok_or_else(|| err_at(BufferError::StrideNotPixelAligned))?;
        bytemuck::try_cast_slice(bytes)
            .map_err(|e| cast_slice_err::<P>(e, bytes.len(), "contiguous"))
    }

    /// Fallibly borrow a layout-checked mutable typed slice of row `y`
    /// (e.g. `&mut [rgb::Rgb<u16>]`, `&mut [[f32; 3]]`, `&mut [u16]`).
    ///
    /// Rejects mismatched layouts and non-`Full` [`BitPacking`] before triggering CoW promotion
    /// or clearing [`SampleClaims`].
    #[inline]
    pub fn try_cow_row_as_mut<P: TypedElement>(
        &mut self,
        y: u32,
    ) -> Result<&mut [P], At<BufferError>> {
        self.try_cow_row_as_mut_with(y, BitPackingAccess::Fail)
    }

    /// Fallibly borrow a layout-checked mutable typed slice of row `y` with an explicit
    /// [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn try_cow_row_as_mut_with<P: TypedElement>(
        &mut self,
        y: u32,
        packing: BitPackingAccess,
    ) -> Result<&mut [P], At<BufferError>> {
        check_typed_element::<P>(self.signal.color.layout(), packing)?;
        self.try_cow_row_transmute_mut(y)
    }

    /// Fallibly borrow a sample-checked native-endian mutable slice of row `y` (e.g. `&mut [u16]`).
    ///
    /// Rejects non-`Full` [`BitPacking`] and mismatched sample types before triggering CoW
    /// promotion or clearing [`SampleClaims`].
    #[inline]
    pub fn try_cow_row_samples_mut<S: StorageSample>(
        &mut self,
        y: u32,
    ) -> Result<&mut [S], At<BufferError>> {
        self.try_cow_row_samples_mut_with(y, BitPackingAccess::Fail)
    }

    /// Fallibly borrow a sample-checked native-endian mutable slice of row `y` with an explicit
    /// [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn try_cow_row_samples_mut_with<S: StorageSample>(
        &mut self,
        y: u32,
        packing: BitPackingAccess,
    ) -> Result<&mut [S], At<BufferError>> {
        check_storage_sample::<S>(self.signal.color.layout(), packing)?;
        self.try_cow_row_transmute_mut(y)
    }

    /// Fallibly borrow a safe raw-POD mutable reinterpretation of row `y`, copy-on-write promoting
    /// immutable external storage and clearing cached [`SampleClaims`] only once bounds,
    /// divisibility, and alignment checks pass.
    #[inline]
    pub fn try_cow_row_transmute_mut<P: bytemuck::Pod + Send + Sync + 'static>(
        &mut self,
        y: u32,
    ) -> Result<&mut [P], At<BufferError>> {
        let bytes = raw_owned_cast_bytes(
            self,
            Some(y),
            core::mem::size_of::<P>(),
            core::mem::align_of::<P>(),
            core::any::type_name::<P>(),
        )?;
        Ok(bytemuck::cast_slice_mut(bytes))
    }

    /// Fallibly borrow a layout-checked mutable contiguous typed slice across all rows
    /// (e.g. `&mut [rgb::Rgba<f32>]`, `&mut [[u16; 3]]`, `&mut [u16]`).
    ///
    /// Rejects padded rows, mismatched layouts, and non-`Full` [`BitPacking`] before triggering
    /// CoW promotion or clearing [`SampleClaims`].
    #[inline]
    pub fn try_cow_contiguous_typed_mut<P: TypedElement>(
        &mut self,
    ) -> Result<&mut [P], At<BufferError>> {
        self.try_cow_contiguous_typed_mut_with(BitPackingAccess::Fail)
    }

    /// Fallibly borrow a layout-checked mutable contiguous typed slice across all rows with an
    /// explicit [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn try_cow_contiguous_typed_mut_with<P: TypedElement>(
        &mut self,
        packing: BitPackingAccess,
    ) -> Result<&mut [P], At<BufferError>> {
        check_typed_element::<P>(self.signal.color.layout(), packing)?;
        self.try_cow_contiguous_transmute_mut()
    }

    /// Fallibly borrow a sample-checked native-endian mutable contiguous slice across all rows
    /// (e.g. `&mut [u16]`).
    ///
    /// Rejects padded rows, non-`Full` [`BitPacking`], and mismatched sample types before
    /// triggering CoW promotion or clearing [`SampleClaims`].
    #[inline]
    pub fn try_cow_contiguous_samples_mut<S: StorageSample>(
        &mut self,
    ) -> Result<&mut [S], At<BufferError>> {
        self.try_cow_contiguous_samples_mut_with(BitPackingAccess::Fail)
    }

    /// Fallibly borrow a sample-checked native-endian mutable contiguous slice across all rows
    /// with an explicit [`BitPackingAccess`] policy (`Fail` or `PassThrough`).
    #[inline]
    pub fn try_cow_contiguous_samples_mut_with<S: StorageSample>(
        &mut self,
        packing: BitPackingAccess,
    ) -> Result<&mut [S], At<BufferError>> {
        check_storage_sample::<S>(self.signal.color.layout(), packing)?;
        self.try_cow_contiguous_transmute_mut()
    }

    /// Fallibly borrow a safe raw-POD mutable reinterpretation across contiguous rows,
    /// copy-on-write promoting immutable external storage and clearing cached [`SampleClaims`]
    /// only once contiguity, divisibility, and alignment checks pass.
    #[inline]
    pub fn try_cow_contiguous_transmute_mut<P: bytemuck::Pod + Send + Sync + 'static>(
        &mut self,
    ) -> Result<&mut [P], At<BufferError>> {
        let bytes = raw_owned_cast_bytes(
            self,
            None,
            core::mem::size_of::<P>(),
            core::mem::align_of::<P>(),
            core::any::type_name::<P>(),
        )?;
        Ok(bytemuck::cast_slice_mut(bytes))
    }

    /// Mutate every row in place as `&mut [S]` with an explicit [`BitPackingTransform`] policy
    /// (`Fail`, `PassThrough`, or `PrePost { norm, denorm }`).
    ///
    /// Validates `S::SAMPLE_TYPE` and `Fail` packing **before** copy-on-write promotion or
    /// clearing [`SampleClaims`]. For `PrePost`, `denorm(packing, row)` is guaranteed to run on
    /// every normalized row even if `f` returns `Err` or unwinds.
    #[inline]
    pub fn mutate_rows_with_packing<S, Pre, Post, F>(
        &mut self,
        mode: BitPackingTransform<Pre, Post>,
        f: F,
    ) -> Result<(), At<BufferError>>
    where
        S: StorageSample,
        Pre: FnMut(BitPacking, &mut [S]),
        Post: FnMut(BitPacking, &mut [S]),
        F: FnMut(u32, &mut [S]) -> Result<(), At<BufferError>>,
    {
        raw_mutate_owned_rows(
            self,
            S::SAMPLE_TYPE,
            &mut WriteBridge {
                mode,
                f,
                marker: core::marker::PhantomData,
            },
        )
    }

    /// Mutably borrow active pixel bytes for row `y` (`len == row_bytes()`), clearing cached
    /// [`SampleClaims`] and copy-on-write promoting immutable external storage if needed.
    ///
    /// For fallible external-storage CoW without panicking on OOM, use
    /// `buf.try_cow_view_mut()?.row_mut(y)`.
    ///
    /// # Panics
    ///
    /// Panics if `y >= NonZeroU32::new(self.signal.grid.height).expect("validated height")()`, or if copy-on-write promotion of immutable external storage
    /// fails to allocate.
    #[inline]
    #[must_use]
    pub fn row_mut(&mut self, y: u32) -> &mut [u8] {
        <Self as PixelSink>::sink_row_mut(self, y)
            .expect("copy-on-write promotion of external PixelBuf failed")
    }

    /// Borrow an immutable [`PixelView`] of the whole image (zero `Arc` refcount bump).
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> PixelView<'_> {
        let bytes = self.signal.grid.backing.slab.as_bytes();
        let end = self.signal.grid.backing.byte_offset
            + required_bytes(
                self.signal.grid.height,
                self.signal.grid.backing.stride_bytes,
                self.row_bytes(),
            )
            .unwrap_or(0);
        raw_view_internal(
            &bytes[self.signal.grid.backing.byte_offset..end],
            NonZeroU32::new(self.signal.grid.width as u32).expect("validated width"),
            NonZeroU32::new(self.signal.grid.height).expect("validated height"),
            self.signal.grid.backing.stride_bytes,
            PackedMeta::borrowed(&self.signal.color, self.metadata.hdr.as_deref()),
            self.metadata.claims,
            Some(origin_ref(&self.metadata.origin)),
            self.metadata.orientation,
        )
    }

    /// Fallibly borrow a mutable [`PixelViewMut`], clearing cached [`SampleClaims`] and
    /// performing **copy-on-write** promotion of immutable external storage without panicking on OOM
    /// (zero `Arc` refcount bump).
    ///
    /// Never fails merely because storage is immutable `External`; returns
    /// `Err(BufferError::AllocationFailed)` only on OOM during copy-on-write promotion.
    #[inline]
    #[doc(alias = "try_as_view_mut")]
    #[doc(alias = "try_make_view_mut")]
    #[doc(alias = "cow")]
    #[doc(alias = "copy_on_write")]
    pub fn try_cow_view_mut(&mut self) -> Result<PixelViewMut<'_>, At<BufferError>> {
        self.make_mut()?;
        self.metadata.claims = SampleClaims::NONE;
        let rb = self.row_bytes();
        let end = self.signal.grid.backing.byte_offset
            + required_bytes(
                self.signal.grid.height,
                self.signal.grid.backing.stride_bytes,
                rb,
            )
            .unwrap_or(0);
        let bytes = self.signal.grid.backing.slab.as_bytes_mut();
        Ok(raw_view_mut_internal(
            &mut bytes[self.signal.grid.backing.byte_offset..end],
            NonZeroU32::new(self.signal.grid.width as u32).expect("validated width"),
            NonZeroU32::new(self.signal.grid.height).expect("validated height"),
            self.signal.grid.backing.stride_bytes,
            PackedMeta::borrowed(&self.signal.color, self.metadata.hdr.as_deref()),
            SampleClaims::NONE,
            None,
            self.metadata.orientation,
        ))
    }

    /// Borrow a mutable [`PixelViewMut`], automatically clearing cached [`SampleClaims`].
    ///
    /// If backed by immutable external storage (`from_external`), promotes via copy-on-write;
    /// use [`try_cow_view_mut`](Self::try_cow_view_mut) for fallible OOM handling.
    #[inline]
    #[must_use]
    pub fn as_view_mut(&mut self) -> PixelViewMut<'_> {
        self.try_cow_view_mut()
            .expect("copy-on-write promotion of external PixelBuf failed")
    }

    /// Borrow a full-width horizontal strip of `row_count` rows starting at `start_y` without copying pixels.
    #[inline]
    pub fn sub_rows(&self, start_y: u32, row_count: u32) -> Result<PixelView<'_>, At<BufferError>> {
        self.as_view().sub_rows(start_y, row_count)
    }

    /// Borrow a mutable full-width horizontal strip of `row_count` rows starting at `start_y`,
    /// automatically clearing cached [`SampleClaims`] and fallibly copy-on-write promoting
    /// immutable external storage if needed.
    #[inline]
    pub fn sub_rows_mut(
        &mut self,
        start_y: u32,
        row_count: u32,
    ) -> Result<PixelViewMut<'_>, At<BufferError>> {
        if row_count == 0 {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        if start_y
            .checked_add(row_count)
            .is_none_or(|e| e > self.signal.grid.height)
        {
            return Err(err_at(BufferError::OutOfBounds));
        }
        self.try_cow_view_mut()?.into_sub_rows(start_y, row_count)
    }

    /// Borrow a rectangular cropped subimage view without copying pixels.
    #[inline]
    pub fn crop_view(&self, rect: PixelRect) -> Result<PixelView<'_>, At<BufferError>> {
        self.as_view().crop(rect)
    }

    /// Borrow a mutable rectangular cropped subimage view without copying pixels,
    /// automatically clearing cached [`SampleClaims`] and fallibly copy-on-write promoting
    /// immutable external storage if needed.
    #[inline]
    pub fn crop_view_mut(&mut self, rect: PixelRect) -> Result<PixelViewMut<'_>, At<BufferError>> {
        if rect.width == 0 || rect.height == 0 {
            return Err(err_at(BufferError::InvalidDimensions));
        }
        if rect
            .x
            .checked_add(rect.width)
            .is_none_or(|e| e > (self.signal.grid.width as u32))
            || rect
                .y
                .checked_add(rect.height)
                .is_none_or(|e| e > self.signal.grid.height)
        {
            return Err(err_at(BufferError::OutOfBounds));
        }
        self.try_cow_view_mut()?.into_crop(rect)
    }

    /// Consume this buffer and narrow it to a rectangular crop in **O(1) with zero pixel copies**.
    ///
    /// Keeps the underlying [`PixelStorage`] and row `stride_bytes` intact while advancing the active
    /// byte offset and narrowing `(width, height)`. Preserves sample alignment, cached
    /// [`SampleClaims`], [`HdrMetadata`], [`ColorOrigin`], and [`Orientation`]. Chain
    /// [`into_tight_rows`](Self::into_tight_rows) afterwards to compact the cropped region into
    /// tightly packed rows if desired.
    #[inline]
    pub fn into_crop(mut self, rect: PixelRect) -> Result<Self, At<BufferError>> {
        let (Some(w), Some(h)) = (NonZeroU32::new(rect.width), NonZeroU32::new(rect.height)) else {
            return Err(err_at(BufferError::InvalidDimensions));
        };
        if rect
            .x
            .checked_add(rect.width)
            .is_none_or(|e| e > (self.signal.grid.width as u32))
            || rect
                .y
                .checked_add(rect.height)
                .is_none_or(|e| e > self.signal.grid.height)
        {
            return Err(err_at(BufferError::OutOfBounds));
        }
        let bpp = self.signal.color.layout().bytes_per_pixel();
        let delta =
            (rect.y as usize) * self.signal.grid.backing.stride_bytes + (rect.x as usize) * bpp;
        self.signal.grid.backing.byte_offset += delta;
        self.signal.grid.width = w.get() as usize;
        self.signal.grid.height = h.get();
        Ok(self)
    }

    /// Mutate pixels in place with access to the starting [`SampleClaims`], atomically committing
    /// the resulting [`SampleClaims`] returned by `f`.
    ///
    /// Unlike [`try_cow_view_mut`](Self::try_cow_view_mut) (which clears [`SampleClaims`] eagerly
    /// before returning `&mut`), this scoped helper hands `(PixelViewMut<'_>, old_claims)` to the
    /// closure so in-place algorithms can skip unnecessary work (e.g. skipping alpha normalization
    /// when `old_claims.all_opaque` is already `true`) and propagate output claims without
    /// rescanning.
    ///
    /// **Panic & error safety:** `self.metadata.claims` is cleared to [`SampleClaims::NONE`] before invoking
    /// `f`. If `f` returns `Err(_)` or panics, cached claims remain cleared rather than stale. If
    /// copy-on-write promotion fails (`BufferError::AllocationFailed`), pixels are untouched and
    /// existing claims remain intact.
    #[inline]
    pub fn mutate_with_claims<F>(&mut self, f: F) -> Result<(), At<BufferError>>
    where
        F: FnOnce(PixelViewMut<'_>, SampleClaims) -> Result<SampleClaims, At<BufferError>>,
    {
        let mut once = Some(f);
        raw_mutate_with_claims(self, &mut |a, b| {
            once.take().expect("one-shot callback")(a, b)
        })
    }

    /// Atomically transform this buffer's bytes and metadata in place with zero reallocation.
    ///
    /// The closure receives `(active_bytes, input)` where `active_bytes` starts at pixel `(0, 0)`
    /// and `input.claims` carries the buffer's starting [`SampleClaims`]. Return
    /// [`InPlaceTransformDecision::Updated`] to validate and atomically adopt the new
    /// stride/format/origin/claims against existing storage, or
    /// [`InPlaceTransformDecision::Unchanged`] (asserting pixel bytes were not modified) to keep
    /// existing metadata and claims intact.
    ///
    /// **Panic & error safety:** `self.metadata.claims` is cleared to [`SampleClaims::NONE`] before invoking
    /// `f` so a panic or post-transform metadata validation error never leaves stale claims behind.
    #[inline]
    pub fn transform_in_place<F>(&mut self, f: F) -> Result<(), At<BufferError>>
    where
        F: FnOnce(&mut [u8], InPlaceTransformInput<'_>) -> InPlaceTransformDecision,
    {
        let mut once = Some(f);
        raw_transform_in_place(self, &mut |a, b| {
            once.take().expect("one-shot callback")(a, b)
        })
    }

    /// Fallibly compact strided rows into tight row packing (`stride_bytes() == row_bytes()`).
    ///
    /// Compacts **in place** inside the existing allocation for owned mutable storage; promotes
    /// shared or immutable external storage via fallible copy-on-write
    /// (`BufferError::AllocationFailed` on OOM).
    ///
    /// Note: preserves `byte_offset() == 0` whenever the backing base pointer satisfies
    /// `format().layout.min_alignment()`, and otherwise retains the smallest aligned
    /// `byte_offset() < min_alignment()` (e.g. an odd-aligned `Vec<u8>` holding `U16` samples)
    /// so sample alignment is never violated without reallocating.
    #[doc(alias = "into_tight_buf")]
    pub fn into_tight_rows(mut self) -> Result<Self, At<BufferError>> {
        let rb = self.row_bytes();
        let h = self.signal.grid.height as usize;
        let align = self.signal.color.layout().min_alignment();
        let ptr_rem = (self.signal.grid.backing.slab.as_bytes().as_ptr() as usize) % align;
        let target_offset = if ptr_rem == 0 { 0 } else { align - ptr_rem };
        if self.signal.grid.backing.byte_offset == target_offset
            && (h <= 1 || self.signal.grid.backing.stride_bytes == rb)
        {
            self.signal.grid.backing.stride_bytes = rb;
            self.signal
                .grid
                .backing
                .slab
                .truncate_bytes(target_offset + rb * h);
            return Ok(self);
        }
        self.make_mut()?;
        let ptr_rem = (self.signal.grid.backing.slab.as_bytes().as_ptr() as usize) % align;
        let target_offset = if ptr_rem == 0 { 0 } else { align - ptr_rem };
        let bytes = self.signal.grid.backing.slab.as_bytes_mut();
        for y in 0..h {
            let src =
                self.signal.grid.backing.byte_offset + y * self.signal.grid.backing.stride_bytes;
            let dst = target_offset + y * rb;
            if src != dst {
                bytes.copy_within(src..src + rb, dst);
            }
        }
        self.signal.grid.backing.byte_offset = target_offset;
        self.signal.grid.backing.stride_bytes = rb;
        self.signal
            .grid
            .backing
            .slab
            .truncate_bytes(target_offset + rb * h);
        Ok(self)
    }

    /// Permute equal-width color channels in place (`Rgb ↔ Bgr`, `Rgba ↔ Bgra`, `Rgbx ↔ Bgrx`)
    /// without reallocating for owned mutable storage (copy-on-write promotes immutable external
    /// storage via `make_mut()`).
    ///
    /// Works for any unpacked sample type (`U8`, `U16`, `F16`, `F32`, etc.), preserving
    /// `stride_bytes()`, [`SampleClaims`], and [`crate::ColorSpace`].
    ///
    /// For lossless 4→3 padding or opaque-alpha lane drops (`Rgbx`/`Bgrx`/`Opaque Rgba`/`Opaque Bgra`
    /// → `Rgb`/`Bgr`), use [`drop_unused_lane_in_place`](Self::drop_unused_lane_in_place).
    /// Refuses channel-count changes, packed-word layouts, and unsupported channel orders with
    /// [`BufferError::IncompatibleLayout`].
    pub fn swizzle_in_place(&mut self, target_order: ChannelOrder) -> Result<(), At<BufferError>> {
        let src_order = self.signal.color.layout().order();
        if src_order == target_order {
            return Ok(());
        }
        if self.signal.color.layout().packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let sz = self.signal.color.layout().sample().byte_size();
        match (src_order, target_order) {
            (ChannelOrder::Rgb, ChannelOrder::Bgr)
            | (ChannelOrder::Bgr, ChannelOrder::Rgb)
            | (ChannelOrder::Rgba, ChannelOrder::Bgra)
            | (ChannelOrder::Bgra, ChannelOrder::Rgba)
            | (ChannelOrder::Rgbx, ChannelOrder::Bgrx)
            | (ChannelOrder::Bgrx, ChannelOrder::Rgbx) => {
                let new_layout =
                    SampleLayout::new(self.signal.color.layout().sample(), target_order)
                        .try_with_packing(self.signal.color.layout().packing())
                        .map_err(|e| {
                            whereat::at!(BufferError::InvalidFormat(crate::ColorError::Layout(e)))
                        })?;
                let new_spec = PixelFormat::new(new_layout, self.signal.color.color().clone())
                    .map_err(|e| whereat::at!(BufferError::InvalidFormat(*e.error())))?;
                self.make_mut()?;
                let bpp = new_layout.bytes_per_pixel();
                let rb = ((self.signal.grid.width as u32) as usize) * bpp;
                let off = self.signal.grid.backing.byte_offset;
                let stride = self.signal.grid.backing.stride_bytes;
                let bytes = self.signal.grid.backing.slab.as_bytes_mut();
                for y in 0..self.signal.grid.height as usize {
                    let row = &mut bytes[off + y * stride..off + y * stride + rb];
                    if sz == 1 {
                        for px in row.chunks_exact_mut(bpp) {
                            px.swap(0, 2);
                        }
                    } else {
                        let c2 = 2 * sz;
                        for px in row.chunks_exact_mut(bpp) {
                            let (first, rest) = px.split_at_mut(c2);
                            first[..sz].swap_with_slice(&mut rest[..sz]);
                        }
                    }
                }
                self.signal.grid.layout = new_spec.layout();
                self.signal.color = new_spec;
                Ok(())
            }
            _ => Err(err_at(BufferError::IncompatibleLayout)),
        }
    }

    /// Losslessly drop a redundant 4th lane (undefined padding in `Rgbx`/`Bgrx`, or
    /// [`AlphaMode::Opaque`] in `Rgba`/`Bgra`) in place to 3-channel `Rgb` or `Bgr`,
    /// compacting active pixels within each row (copy-on-write promoting immutable external
    /// storage via `make_mut()`).
    ///
    /// Keeps existing `stride_bytes()` unchanged (leaving trailing inter-row slack so multi-row
    /// buffers do not shift across rows; chain [`into_tight_rows`](Self::into_tight_rows) afterwards
    /// if tight `stride_bytes() == row_bytes()` packing is required), clears cached [`SampleClaims`],
    /// and updates `AlphaMode::Opaque` / `AlphaMode::Undefined` to `AlphaMode::None`.
    /// Refuses live alpha (`Straight`/`Premultiplied`), packed-word layouts, and unsupported
    /// source/target orders with [`BufferError::IncompatibleLayout`].
    pub fn drop_unused_lane_in_place(
        &mut self,
        target_order: ChannelOrder,
    ) -> Result<(), At<BufferError>> {
        let src_order = self.signal.color.layout().order();
        if self.signal.color.layout().packing().is_packed_word() {
            return Err(err_at(BufferError::IncompatibleLayout));
        }
        let sz = self.signal.color.layout().sample().byte_size();
        match (src_order, target_order) {
            (
                ChannelOrder::Rgbx | ChannelOrder::Bgrx | ChannelOrder::Rgba | ChannelOrder::Bgra,
                ChannelOrder::Rgb | ChannelOrder::Bgr,
            ) => {
                let is_alpha_src = matches!(src_order, ChannelOrder::Rgba | ChannelOrder::Bgra);
                if is_alpha_src && self.signal.color.color().alpha() != AlphaMode::Opaque {
                    return Err(err_at(BufferError::IncompatibleLayout));
                }
                let new_color = self
                    .signal
                    .color
                    .color()
                    .clone()
                    .with_alpha(AlphaMode::None);
                let new_layout =
                    SampleLayout::new(self.signal.color.layout().sample(), target_order)
                        .try_with_packing(self.signal.color.layout().packing())
                        .map_err(|e| {
                            whereat::at!(BufferError::InvalidFormat(crate::ColorError::Layout(e)))
                        })?;
                let new_spec = PixelFormat::new(new_layout, new_color)
                    .map_err(|e| whereat::at!(BufferError::InvalidFormat(*e.error())))?;
                self.make_mut()?;
                let swap_rb = matches!(
                    (src_order, target_order),
                    (ChannelOrder::Rgbx | ChannelOrder::Rgba, ChannelOrder::Bgr)
                        | (ChannelOrder::Bgrx | ChannelOrder::Bgra, ChannelOrder::Rgb)
                );
                let src_bpp = 4 * sz;
                let dst_bpp = 3 * sz;
                let w = (self.signal.grid.width as u32) as usize;
                let off = self.signal.grid.backing.byte_offset;
                let stride = self.signal.grid.backing.stride_bytes;
                let bytes = self.signal.grid.backing.slab.as_bytes_mut();
                let mut tmp = [0u8; 24];
                for y in 0..self.signal.grid.height as usize {
                    let row_start = off + y * stride;
                    let row = &mut bytes[row_start..row_start + w * src_bpp];
                    for i in 0..w {
                        let s = i * src_bpp;
                        let d = i * dst_bpp;
                        if swap_rb {
                            tmp[..sz].copy_from_slice(&row[s + 2 * sz..s + 3 * sz]);
                            tmp[sz..2 * sz].copy_from_slice(&row[s + sz..s + 2 * sz]);
                            tmp[2 * sz..3 * sz].copy_from_slice(&row[s..s + sz]);
                            row[d..d + dst_bpp].copy_from_slice(&tmp[..dst_bpp]);
                        } else if s != d {
                            row.copy_within(s..s + dst_bpp, d);
                        }
                    }
                }
                self.signal.grid.layout = new_spec.layout();
                self.signal.color = new_spec;
                self.metadata.claims = SampleClaims::NONE;
                Ok(())
            }
            _ => Err(err_at(BufferError::IncompatibleLayout)),
        }
    }

    /// Move the backing allocation into a tightly packed `Vec<P>` **strictly zero-copy**.
    ///
    /// Succeeds only when `offset == 0`, rows are contiguous, active byte length
    /// matches the backing storage length, `align_of::<P>()` equals the backing
    /// allocation's exact alignment, and capacity in bytes is a multiple of
    /// `size_of::<P>()`. Returns `Err(self)` untouched otherwise.
    #[allow(clippy::result_large_err)]
    #[inline]
    pub fn into_vec_zero_copy<P: bytemuck::Pod + Send + Sync + 'static>(
        self,
    ) -> Result<Vec<P>, Self> {
        let Raster {
            signal,
            metadata,
            groups,
        } = self;
        match signal.grid.into_vec_zero_copy() {
            Ok(v) => Ok(v),
            Err(grid) => Err(Raster {
                signal: InterleavedData {
                    grid,
                    color: signal.color,
                },
                metadata,
                groups,
            }),
        }
    }

    /// Extract tightly packed pixels into `Vec<P>`, moving **zero-copy** when
    /// allocation alignment & capacity match, or fallibly copying active rows otherwise.
    ///
    /// Never violates deallocation alignment, never drops row tails on cross-row elements,
    /// and never panics on OOM.
    #[inline]
    pub fn into_vec<P: bytemuck::Pod + Send + Sync + 'static>(
        self,
    ) -> Result<Vec<P>, At<BufferError>> {
        self.signal.grid.into_vec()
    }

    /// Decompose into owned backing storage and descriptive metadata (drops attached [`SampleClaims`]).
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> PixelBufParts {
        PixelBufParts {
            storage: self.signal.grid.backing.slab,
            byte_offset: self.signal.grid.backing.byte_offset,
            width: (self.signal.grid.width as u32),
            height: self.signal.grid.height,
            stride_bytes: self.signal.grid.backing.stride_bytes,
            format: self.signal.color,
            hdr: unbox_hdr(&self.metadata.hdr),
            origin: unbox_origin(self.metadata.origin),
            orientation: self.metadata.orientation,
        }
    }

    /// Access underlying storage reference (for diagnostics and interop checks).
    #[inline]
    #[must_use]
    pub fn storage(&self) -> &PixelStorage {
        &self.signal.grid.backing.slab
    }
}
pub trait PixelSource {
    /// Frame width in pixels.
    fn source_width(&self) -> u32;
    /// Frame height in rows.
    fn source_height(&self) -> u32;
    /// Authoritative image specification.
    fn source_format(&self) -> &PixelFormat;
    /// Attached sample claims.
    fn source_claims(&self) -> SampleClaims;
    /// Descriptive HDR metadata.
    fn source_hdr(&self) -> HdrMetadata;
    /// Original container color provenance, if attached.
    fn source_origin(&self) -> Option<&ColorOrigin> {
        None
    }
    /// Pending EXIF display orientation (defaults to [`Orientation::Identity`]).
    fn source_orientation(&self) -> Orientation {
        Orientation::Identity
    }
    /// Active bytes of row `y`.
    fn source_row(&self, y: u32) -> &[u8];
}

/// Uniform write interface across [`PixelViewMut`], [`PixelBuf`], and [`BandedBuf`].
pub trait PixelSink {
    /// Frame width in pixels.
    fn sink_width(&self) -> u32;
    /// Frame height in rows.
    fn sink_height(&self) -> u32;
    /// Authoritative destination specification.
    fn sink_format(&self) -> &PixelFormat;
    /// Fallibly borrow mutable active bytes of row `y`.
    ///
    /// Owned sinks backed by immutable external storage perform copy-on-write
    /// promotion fallibly, returning [`BufferError::AllocationFailed`] on OOM
    /// without mutating backing storage or metadata.
    ///
    /// # Panics
    ///
    /// Out-of-range row indices (`y >= self.sink_height()`) remain a caller-contract panic;
    /// `Err` is reserved for runtime write or copy-on-write failures such as
    /// [`BufferError::AllocationFailed`].
    fn sink_row_mut(&mut self, y: u32) -> Result<&mut [u8], At<BufferError>>;
    /// Propagate output claims & HDR metadata on owned sinks (no-op on borrowed views).
    fn sink_finish(&mut self, _claims: SampleClaims, _hdr: HdrMetadata) {}
    /// Propagate original container color provenance onto owned sinks (no-op on borrowed views).
    fn sink_set_origin(&mut self, _origin: ColorOrigin) {}
    /// Propagate pending EXIF display orientation onto sinks.
    fn sink_set_orientation(&mut self, _orientation: Orientation) {}
}

impl PixelSource for PixelView<'_> {
    fn source_width(&self) -> u32 {
        self.width()
    }
    fn source_height(&self) -> u32 {
        self.height()
    }
    fn source_format(&self) -> &PixelFormat {
        self.format()
    }
    fn source_claims(&self) -> SampleClaims {
        self.attached_claims()
    }
    fn source_hdr(&self) -> HdrMetadata {
        self.hdr()
    }
    fn source_origin(&self) -> Option<&ColorOrigin> {
        self.origin()
    }
    fn source_orientation(&self) -> Orientation {
        self.orientation()
    }
    fn source_row(&self, y: u32) -> &[u8] {
        self.row(y)
    }
}
impl PixelSource for PixelBuf {
    fn source_width(&self) -> u32 {
        self.width()
    }
    fn source_height(&self) -> u32 {
        self.height()
    }
    fn source_format(&self) -> &PixelFormat {
        self.format()
    }
    fn source_claims(&self) -> SampleClaims {
        self.attached_claims()
    }
    fn source_hdr(&self) -> HdrMetadata {
        self.hdr()
    }
    fn source_origin(&self) -> Option<&ColorOrigin> {
        Some(self.origin())
    }
    fn source_orientation(&self) -> Orientation {
        self.orientation()
    }
    fn source_row(&self, y: u32) -> &[u8] {
        self.row(y)
    }
}
impl PixelSink for PixelViewMut<'_> {
    fn sink_width(&self) -> u32 {
        self.width()
    }
    fn sink_height(&self) -> u32 {
        self.height()
    }
    fn sink_format(&self) -> &PixelFormat {
        self.format()
    }
    fn sink_row_mut(&mut self, y: u32) -> Result<&mut [u8], At<BufferError>> {
        assert!(y < self.height(), "sink row out of bounds");
        Ok(self.row_mut(y))
    }
    fn sink_set_orientation(&mut self, o: Orientation) {
        self.set_orientation(o);
    }
}
impl PixelSink for PixelBuf {
    fn sink_width(&self) -> u32 {
        self.width()
    }
    fn sink_height(&self) -> u32 {
        self.height()
    }
    fn sink_format(&self) -> &PixelFormat {
        self.format()
    }
    fn sink_row_mut(&mut self, y: u32) -> Result<&mut [u8], At<BufferError>> {
        raw_pixel_sink_row(self, y)
    }
    fn sink_finish(&mut self, claims: SampleClaims, hdr: HdrMetadata) {
        self.metadata.claims = claims;
        self.metadata.hdr = box_hdr(hdr);
    }
    fn sink_set_origin(&mut self, o: ColorOrigin) {
        self.metadata.origin = box_origin(o);
    }
    fn sink_set_orientation(&mut self, o: Orientation) {
        self.set_orientation(o);
    }
}
#[inline(never)]
fn raw_pixel_sink_row(this: &mut PixelBuf, y: u32) -> Result<&mut [u8], At<BufferError>> {
    assert!(y < this.height(), "sink row out of bounds");
    this.make_mut()?;
    this.metadata.claims = SampleClaims::NONE;
    this.signal.grid.try_row_mut(y)
}
impl<'a> PixelView<'a> {
    /// Reborrow the grid and semantic metadata without allocating or bumping reference counts.
    #[inline]
    pub fn as_view(&self) -> PixelView<'_> {
        Raster {
            signal: InterleavedData {
                grid: Grid {
                    backing: Slice {
                        data: self.signal.grid.backing.data,
                        stride_bytes: self.stride_bytes(),
                    },
                    width: self.signal.grid.width,
                    height: (),
                    layout: self.signal.grid.layout,
                },
                color: FormatCow::Borrowed(self.format()),
            },
            metadata: BorrowedMetadata {
                claims: self.metadata.claims,
                hdr: self.hdr_ref().map_or(HdrCow::Empty, HdrCow::Borrowed),
                origin: self.origin(),
                orientation: self.orientation(),
            },
            groups: NoGroups,
        }
    }
}

#[inline(never)]
fn raw_mutate_with_claims(
    this: &mut PixelBuf,
    f: &mut RawClaimsMutation<'_>,
) -> Result<(), At<BufferError>> {
    this.make_mut()?;
    let old_claims = core::mem::replace(&mut this.metadata.claims, SampleClaims::NONE);
    let rb = this.row_bytes();
    let end = this.signal.grid.backing.byte_offset
        + required_bytes(
            this.signal.grid.height,
            this.signal.grid.backing.stride_bytes,
            rb,
        )
        .unwrap_or(0);
    let view = raw_view_mut_internal(
        &mut this.signal.grid.backing.slab.as_bytes_mut()
            [this.signal.grid.backing.byte_offset..end],
        NonZeroU32::new(this.signal.grid.width as u32).expect("validated width"),
        NonZeroU32::new(this.signal.grid.height).expect("validated height"),
        this.signal.grid.backing.stride_bytes,
        PackedMeta::borrowed(&this.signal.color, this.metadata.hdr.as_deref()),
        SampleClaims::NONE,
        None,
        this.metadata.orientation,
    );
    let new_claims = f(view, old_claims)?;
    this.metadata.claims = new_claims;
    Ok(())
}

#[inline(never)]
fn raw_transform_in_place(
    this: &mut PixelBuf,
    f: &mut dyn for<'a> FnMut(&mut [u8], InPlaceTransformInput<'a>) -> InPlaceTransformDecision,
) -> Result<(), At<BufferError>> {
    this.make_mut()?;
    let old_claims = core::mem::replace(&mut this.metadata.claims, SampleClaims::NONE);
    let active =
        &mut this.signal.grid.backing.slab.as_bytes_mut()[this.signal.grid.backing.byte_offset..];
    let input = InPlaceTransformInput {
        width: (this.signal.grid.width as u32),
        height: this.signal.grid.height,
        stride_bytes: this.signal.grid.backing.stride_bytes,
        format: &this.signal.color,
        origin: origin_ref(&this.metadata.origin),
        claims: old_claims,
    };
    let output = match f(active, input) {
        InPlaceTransformDecision::Unchanged => {
            this.metadata.claims = old_claims;
            return Ok(());
        }
        InPlaceTransformDecision::Updated(out) => out,
    };
    let InPlaceTransformOutput {
        stride_bytes: new_stride,
        format: new_spec,
        origin: new_origin,
        claims: new_claims,
    } = output;
    let active_slice =
        &this.signal.grid.backing.slab.as_bytes()[this.signal.grid.backing.byte_offset..];
    validate_geometry(
        active_slice.len(),
        active_slice.as_ptr(),
        this.signal.grid.width as u32,
        this.signal.grid.height,
        new_stride,
        &new_spec,
    )?;
    this.signal.grid.backing.stride_bytes = new_stride;
    this.signal.grid.layout = new_spec.layout();
    this.signal.color = new_spec;
    this.metadata.origin = box_origin(new_origin);
    this.metadata.claims = new_claims;
    Ok(())
}
trait RawReadVisitor {
    fn access(&self) -> BitPackingAccess;
    fn normalize(&self) -> bool;
    fn pre(&mut self, p: BitPacking, row: &mut [u8]);
    fn visit(&mut self, y: u32, row: &[u8]) -> Result<(), At<BufferError>>;
}
struct ReadBridge<S, N, F> {
    mode: BitPackingRead<N>,
    f: F,
    marker: core::marker::PhantomData<S>,
}
impl<
    S: StorageSample,
    N: FnMut(BitPacking, &mut [S]),
    F: FnMut(u32, &[S]) -> Result<(), At<BufferError>>,
> RawReadVisitor for ReadBridge<S, N, F>
{
    #[inline]
    fn access(&self) -> BitPackingAccess {
        if matches!(self.mode, BitPackingRead::Fail) {
            BitPackingAccess::Fail
        } else {
            BitPackingAccess::PassThrough
        }
    }
    #[inline]
    fn normalize(&self) -> bool {
        matches!(self.mode, BitPackingRead::Norm(_))
    }
    #[inline]
    fn pre(&mut self, p: BitPacking, row: &mut [u8]) {
        if let BitPackingRead::Norm(n) = &mut self.mode {
            n(p, bytemuck::cast_slice_mut(row));
        }
    }
    #[inline]
    fn visit(&mut self, y: u32, row: &[u8]) -> Result<(), At<BufferError>> {
        (self.f)(y, bytemuck::cast_slice(row))
    }
}
trait RawWriteVisitor {
    fn access(&self) -> BitPackingAccess;
    fn normalize(&self) -> bool;
    fn pre(&mut self, p: BitPacking, row: &mut [u8]);
    fn post(&mut self, p: BitPacking, row: &mut [u8]);
    fn visit(&mut self, y: u32, row: &mut [u8]) -> Result<(), At<BufferError>>;
}
struct WriteBridge<S, Pre, Post, F> {
    mode: BitPackingTransform<Pre, Post>,
    f: F,
    marker: core::marker::PhantomData<S>,
}
impl<
    S: StorageSample,
    Pre: FnMut(BitPacking, &mut [S]),
    Post: FnMut(BitPacking, &mut [S]),
    F: FnMut(u32, &mut [S]) -> Result<(), At<BufferError>>,
> RawWriteVisitor for WriteBridge<S, Pre, Post, F>
{
    #[inline]
    fn access(&self) -> BitPackingAccess {
        if matches!(self.mode, BitPackingTransform::Fail) {
            BitPackingAccess::Fail
        } else {
            BitPackingAccess::PassThrough
        }
    }
    #[inline]
    fn normalize(&self) -> bool {
        matches!(self.mode, BitPackingTransform::PrePost { .. })
    }
    #[inline]
    fn pre(&mut self, p: BitPacking, row: &mut [u8]) {
        if let BitPackingTransform::PrePost { norm, .. } = &mut self.mode {
            norm(p, bytemuck::cast_slice_mut(row));
        }
    }
    #[inline]
    fn post(&mut self, p: BitPacking, row: &mut [u8]) {
        if let BitPackingTransform::PrePost { denorm, .. } = &mut self.mode {
            denorm(p, bytemuck::cast_slice_mut(row));
        }
    }
    #[inline]
    fn visit(&mut self, y: u32, row: &mut [u8]) -> Result<(), At<BufferError>> {
        (self.f)(y, bytemuck::cast_slice_mut(row))
    }
}
#[inline(never)]
fn raw_sample_access(
    layout: SampleLayout,
    sample: SampleType,
    access: BitPackingAccess,
) -> Result<(), At<BufferError>> {
    if layout.sample() != sample || !layout.packing().is_full() && access == BitPackingAccess::Fail
    {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    Ok(())
}
#[inline(never)]
fn raw_visit_packed_rows(
    grid: &Grid<Slice<'_>>,
    layout: SampleLayout,
    sample: SampleType,
    v: &mut dyn RawReadVisitor,
) -> Result<(), At<BufferError>> {
    raw_sample_access(layout, sample, v.access())?;
    let normalize = v.normalize() && !layout.packing().is_full();
    let mut scratch = if normalize {
        Some(AlignedSamples::zeroed_bytes(grid.row_bytes()).map_err(|e| err_at(e.into()))?)
    } else {
        None
    };
    for y in 0..grid.height() {
        if let Some(s) = &mut scratch {
            s.as_bytes_mut().copy_from_slice(grid.row(y));
            v.pre(layout.packing(), s.as_bytes_mut());
            v.visit(y, s.as_bytes())?;
        } else {
            v.visit(y, grid.row(y))?;
        }
    }
    Ok(())
}
struct RawPostGuard<'a> {
    row: &'a mut [u8],
    packing: BitPacking,
    visitor: &'a mut dyn RawWriteVisitor,
}
impl Drop for RawPostGuard<'_> {
    fn drop(&mut self) {
        self.visitor.post(self.packing, self.row);
    }
}
#[inline(never)]
fn raw_mutate_packed_rows(
    view: &mut PixelViewMut<'_>,
    sample: SampleType,
    v: &mut dyn RawWriteVisitor,
) -> Result<(), At<BufferError>> {
    let layout = view.format().layout();
    raw_sample_access(layout, sample, v.access())?;
    let normalize = v.normalize() && !layout.packing().is_full();
    for y in 0..view.height() {
        let row = view.row_mut(y);
        if normalize {
            v.pre(layout.packing(), row);
            let guard = RawPostGuard {
                row,
                packing: layout.packing(),
                visitor: v,
            };
            guard.visitor.visit(y, guard.row)?;
        } else {
            v.visit(y, row)?;
        }
    }
    Ok(())
}
#[inline(never)]
fn raw_mutate_owned_rows(
    p: &mut PixelBuf,
    sample: SampleType,
    v: &mut dyn RawWriteVisitor,
) -> Result<(), At<BufferError>> {
    raw_sample_access(p.format().layout(), sample, v.access())?;
    raw_mutate_packed_rows(&mut p.try_cow_view_mut()?, sample, v)
}

#[inline(never)]
fn raw_pixel_reinterpret_bytes(
    mut this: PixelBuf,
    format: PixelFormat,
) -> Result<PixelBuf, At<BufferError>> {
    let spec = format;
    if spec.layout().bytes_per_pixel() != this.signal.color.layout().bytes_per_pixel() {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    let bytes = &this.signal.grid.backing.slab.as_bytes()[this.signal.grid.backing.byte_offset..];
    validate_geometry(
        bytes.len(),
        bytes.as_ptr(),
        this.signal.grid.width as u32,
        this.signal.grid.height,
        this.signal.grid.backing.stride_bytes,
        &spec,
    )?;
    this.signal.grid.layout = spec.layout();
    this.signal.color = spec;
    this.metadata.claims = SampleClaims::NONE;
    this.metadata.origin = None;
    this.metadata.hdr = None;
    Ok(this)
}
#[inline(never)]
fn raw_pixel_relabel_format(
    mut this: PixelBuf,
    format: PixelFormat,
) -> Result<PixelBuf, At<BufferError>> {
    let spec = format;
    if spec.layout().sample() != this.signal.color.layout().sample()
        || spec.layout().packing() != this.signal.color.layout().packing()
        || spec.layout().bytes_per_pixel() != this.signal.color.layout().bytes_per_pixel()
    {
        return Err(err_at(BufferError::IncompatibleLayout));
    }
    let bytes = &this.signal.grid.backing.slab.as_bytes()[this.signal.grid.backing.byte_offset..];
    validate_geometry(
        bytes.len(),
        bytes.as_ptr(),
        this.signal.grid.width as u32,
        this.signal.grid.height,
        this.signal.grid.backing.stride_bytes,
        &spec,
    )?;
    let color_changed = spec.color() != this.signal.color.color();
    this.signal.grid.layout = spec.layout();
    this.signal.color = spec;
    this.metadata.claims = SampleClaims::NONE;
    if color_changed {
        this.metadata.origin = None;
    }
    Ok(this)
}
#[inline(never)]
fn raw_pixel_from_storage_parts(
    storage: PixelStorage,
    byte_offset: usize,
    width: u32,
    height: u32,
    stride_bytes: usize,
    format: PixelFormat,
) -> Result<PixelBuf, At<BufferError>> {
    let spec = format;
    let bytes = storage.as_bytes();
    let slice = bytes
        .get(byte_offset..)
        .ok_or_else(|| err_at(BufferError::InsufficientData))?;
    let (w, h, _rb, _req) = validate_geometry(
        slice.len(),
        slice.as_ptr(),
        width,
        height,
        stride_bytes,
        &spec,
    )?;
    Ok(raw_owned_internal(
        storage,
        byte_offset,
        w,
        h,
        stride_bytes,
        spec,
        SampleClaims::NONE,
        None,
        None,
        Orientation::Identity,
    ))
}
#[inline(never)]
fn raw_pixel_from_bytes_recover(
    bytes: Vec<u8>,
    width: u32,
    height: u32,
    format: PixelFormat,
) -> Result<PixelBuf, (At<BufferError>, Vec<u8>)> {
    let spec = format;
    let (Some(width_nz), Some(height_nz)) = (NonZeroU32::new(width), NonZeroU32::new(height))
    else {
        return Err((err_at(BufferError::InvalidDimensions), bytes));
    };
    let bpp = spec.layout().bytes_per_pixel();
    let Some(row_bytes) = (width as usize).checked_mul(bpp) else {
        return Err((err_at(BufferError::InvalidDimensions), bytes));
    };
    let req = match required_bytes(height, row_bytes, row_bytes) {
        Ok(r) => r,
        Err(e) => return Err((err_at(e), bytes)),
    };
    if bytes.len() < req {
        return Err((err_at(BufferError::InsufficientData), bytes));
    }
    let align = spec.layout().min_alignment();
    let storage = if (bytes.as_ptr() as usize) % align == 0 {
        PixelStorage::W1(bytes)
    } else {
        // Odd-allocator-safe fallible copy into natively aligned storage (first byte = first pixel).
        match PixelStorage::from_rows(
            spec.layout().min_alignment(),
            req,
            core::iter::once(&bytes[..req]),
        ) {
            Ok(s) => s,
            Err(e) => return Err((err_at(e.into()), bytes)),
        }
    };
    Ok(raw_owned_internal(
        storage,
        0,
        width_nz,
        height_nz,
        row_bytes,
        spec,
        SampleClaims::NONE,
        None,
        None,
        Orientation::Identity,
    ))
}
#[inline(never)]
fn raw_pixel_new_raw_zeroed_aligned(
    width: u32,
    height: u32,
    format: PixelFormat,
    align: RowAlign,
) -> Result<PixelBuf, At<BufferError>> {
    let spec = format;
    let (Some(width_nz), Some(height_nz)) = (NonZeroU32::new(width), NonZeroU32::new(height))
    else {
        return Err(err_at(BufferError::InvalidDimensions));
    };
    if spec.color().alpha() == AlphaMode::Opaque && spec.layout().order().has_alpha_slot() {
        return Err(err_at(BufferError::UnverifiedOpaqueAlpha));
    }
    let stride = spec
        .layout()
        .aligned_stride(width, align)
        .map_err(|e| err_at(e.into()))?;
    let row_bytes = (width as usize)
        .checked_mul(spec.layout().bytes_per_pixel())
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    let total = match align {
        RowAlign::Cache64 | RowAlign::PixelCache64 => stride
            .checked_mul(height as usize)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
        _ => required_bytes(height, stride, row_bytes).map_err(err_at)?,
    };
    let storage = match align {
        RowAlign::Cache64 | RowAlign::PixelCache64 => PixelStorage::zeroed_aligned64_bytes(total),
        _ => PixelStorage::zeroed_bytes(spec.layout().sample(), total),
    }
    .map_err(|e| err_at(e.into()))?;
    let claims = SampleClaims::for_black_format(&spec);
    Ok(raw_owned_internal(
        storage,
        0,
        width_nz,
        height_nz,
        stride,
        spec,
        claims,
        None,
        None,
        Orientation::Identity,
    ))
}
#[inline(never)]
fn raw_pixel_new_with_fill(
    width: u32,
    height: u32,
    format: PixelFormat,
    align: RowAlign,
    fill: BufFill,
) -> Result<PixelBuf, At<BufferError>> {
    let spec = format;
    let (Some(width_nz), Some(height_nz)) = (NonZeroU32::new(width), NonZeroU32::new(height))
    else {
        return Err(err_at(BufferError::InvalidDimensions));
    };
    let stride = spec
        .layout()
        .aligned_stride(width, align)
        .map_err(|e| err_at(e.into()))?;
    let row_bytes = (width as usize)
        .checked_mul(spec.layout().bytes_per_pixel())
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    let total = match align {
        RowAlign::Cache64 | RowAlign::PixelCache64 => stride
            .checked_mul(height as usize)
            .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
        _ => required_bytes(height, stride, row_bytes).map_err(err_at)?,
    };
    let mut storage = match align {
        RowAlign::Cache64 | RowAlign::PixelCache64 => PixelStorage::zeroed_aligned64_bytes(total),
        _ => PixelStorage::zeroed_bytes(spec.layout().sample(), total),
    }
    .map_err(|e| err_at(e.into()))?;
    let claims = match fill {
        BufFill::Black => {
            if spec.color().alpha() == AlphaMode::Opaque {
                fill_opaque_alpha(storage.as_bytes_mut(), width, height, stride, &spec);
            }
            SampleClaims::for_black_format(&spec)
        }
        BufFill::SignalWhite => {
            fill_white_pixels(storage.as_bytes_mut(), width, height, stride, &spec);
            SampleClaims::for_signal_white_format(&spec)
        }
    };
    Ok(raw_owned_internal(
        storage,
        0,
        width_nz,
        height_nz,
        stride,
        spec,
        claims,
        None,
        None,
        Orientation::Identity,
    ))
}
#[cold]
#[inline(never)]
fn raw_constructor_mismatch(name: &str, layout: SampleLayout) -> At<BufferError> {
    err_at(BufferError::IncompatibleLayout).at_string(||alloc::format!("element `{name}` does not match {layout:?} layout (annotate integer literals e.g. `0u8`, or use `from_pod_bytes`)"))
}
#[inline(never)]
fn raw_constructor_match(
    matches: bool,
    name: &str,
    layout: SampleLayout,
) -> Result<(), At<BufferError>> {
    if !matches {
        Err(raw_constructor_mismatch(name, layout))
    } else {
        Ok(())
    }
}
#[inline(never)]
fn raw_constructor_sample(
    sample: SampleType,
    name: &str,
    layout: SampleLayout,
) -> Result<(), At<BufferError>> {
    raw_constructor_match(sample == layout.sample(), name, layout)
}
struct RawAdoption {
    width: NonZeroU32,
    height: NonZeroU32,
    row_bytes: usize,
    required: usize,
}
#[inline(never)]
fn raw_validate_typed_input(
    data: &[u8],
    w: u32,
    h: u32,
    spec: &PixelFormat,
    matches: bool,
    name: &str,
) -> Result<RawAdoption, At<BufferError>> {
    raw_constructor_match(matches, name, spec.layout())?;
    let width = NonZeroU32::new(w).ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    let height = NonZeroU32::new(h).ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    let row_bytes = crate::grid::raw_row_bytes(w, spec.layout().bytes_per_pixel())?;
    let required = required_bytes(h, row_bytes, row_bytes).map_err(err_at)?;
    if data.len() < required {
        return Err(err_at(BufferError::InsufficientData));
    }
    Ok(RawAdoption {
        width,
        height,
        row_bytes,
        required,
    })
}
#[inline]
fn raw_adopt_checked<P: bytemuck::Pod + Send + Sync + 'static>(
    pixels: Vec<P>,
    proof: Result<RawAdoption, At<BufferError>>,
    spec: PixelFormat,
) -> Result<PixelBuf, (At<BufferError>, Vec<P>)> {
    let p = match proof {
        Ok(p) => p,
        Err(e) => return Err((e, pixels)),
    };
    let storage = match PixelStorage::adopt_vec(pixels, spec.layout().min_alignment()) {
        Ok(s) => s,
        Err(pixels) => match raw_copy_pixel_input(
            bytemuck::cast_slice(&pixels),
            p.required,
            spec.layout().min_alignment(),
        ) {
            Ok(s) => s,
            Err(e) => return Err((e, pixels)),
        },
    };
    Ok(raw_owned_internal(
        storage,
        0,
        p.width,
        p.height,
        p.row_bytes,
        spec,
        SampleClaims::NONE,
        None,
        None,
        Orientation::Identity,
    ))
}
#[inline(never)]
fn raw_copy_pixel_input(
    bytes: &[u8],
    required: usize,
    align: usize,
) -> Result<PixelStorage, At<BufferError>> {
    PixelStorage::from_rows(align, required, core::iter::once(&bytes[..required]))
        .map_err(|e| err_at(e.into()))
}

type RawClaimsMutation<'f> =
    dyn for<'a> FnMut(PixelViewMut<'a>, SampleClaims) -> Result<SampleClaims, At<BufferError>> + 'f;

#[inline(never)]
fn raw_external_geometry(
    data: &[u8],
    offset: usize,
    w: u32,
    h: u32,
    stride: usize,
    spec: &PixelFormat,
) -> Result<(NonZeroU32, NonZeroU32, usize, usize), At<BufferError>> {
    let data = data
        .get(offset..)
        .ok_or_else(|| err_at(BufferError::InsufficientData))?;
    validate_geometry(data.len(), data.as_ptr(), w, h, stride, spec)
}
#[inline(never)]
fn raw_owned_cast_bytes<'p>(
    p: &'p mut PixelBuf,
    row: Option<u32>,
    size: usize,
    align: usize,
    name: &str,
) -> Result<&'p mut [u8], At<BufferError>> {
    let (kind, len) = if let Some(y) = row {
        if y >= p.height() {
            return Err(err_at(BufferError::OutOfBounds));
        }
        ("row", p.row_bytes())
    } else {
        if !p.is_contiguous() {
            return Err(err_at(BufferError::StrideNotPixelAligned));
        }
        (
            "contiguous",
            p.row_bytes()
                .checked_mul(p.height() as usize)
                .ok_or_else(|| err_at(BufferError::InvalidDimensions))?,
        )
    };
    if size == 0 || len % size != 0 {
        return Err(raw_cast_slice_err(
            bytemuck::PodCastError::OutputSliceWouldHaveSlop,
            len,
            kind,
            size,
            name,
        ));
    }
    p.make_mut()?;
    let start = p.signal.grid.backing.byte_offset
        + (row.unwrap_or(0) as usize) * p.signal.grid.backing.stride_bytes;
    if p.signal.grid.backing.slab.as_bytes()[start..].as_ptr() as usize % align != 0 {
        return Err(err_at(BufferError::AlignmentViolation));
    }
    p.metadata.claims = SampleClaims::NONE;
    Ok(&mut p.signal.grid.backing.slab.as_bytes_mut()[start..start + len])
}
