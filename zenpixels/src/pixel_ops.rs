//! Shared concrete pixel validation, sample proofs and native-endian fill kernels.

use alloc::sync::Arc;
use core::fmt;
use core::num::NonZeroU32;
use whereat::At;

use crate::color::{
    AlphaMode, ColorError, ColorOrigin, ColorSpace, HdrMetadata, PixelFormat, SignalRange,
};
use crate::layout::{BitPacking, LayoutError, SampleLayout, SampleType};
use crate::pixel_types::{F16Sample, GrayAlpha8, GrayAlpha16, GrayAlphaF16, GrayAlphaF32};
use crate::storage::{StorageError, StorageSample};

mod sealed {
    pub trait Sealed {}
}

/// Policy controlling how zero-copy typed slice borrowing handles non-[`BitPacking::Full`]
/// layouts (e.g. `U10_LSB`, `U12_LSB`, `P010`, `Shifted`, `RGB10A2`, `RGB565`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BitPackingAccess {
    /// Refuse any layout where `layout.packing != BitPacking::Full` with
    /// [`BufferError::IncompatibleLayout`] (default for `row_as`, `row_samples`, and
    /// `as_contiguous_*`).
    #[default]
    Fail,
    /// Pass raw container storage words through as-is (still enforcing `SampleType`,
    /// `ChannelOrder` for pixel structs, channel count for arrays, and alignment).
    PassThrough,
}

/// Policy controlling how read-only row visiting ([`crate::PixelView::visit_rows_with_packing`],
/// [`crate::PixelBuf::visit_rows_with_packing`]) handles non-[`BitPacking::Full`] layouts.
///
/// When `layout.packing == BitPacking::Full`, all variants borrow rows zero-copy with **zero
/// allocation and zero closure overhead**.
#[derive(Clone, Copy, Debug)]
pub enum BitPackingRead<Norm> {
    /// Refuse non-[`BitPacking::Full`] layouts with [`BufferError::IncompatibleLayout`].
    Fail,
    /// Hand zero-copy raw container words to the visitor as-is (still enforcing `S::SAMPLE_TYPE`).
    PassThrough,
    /// For non-[`BitPacking::Full`] layouts, copy each row into a reusable single-row scratch
    /// buffer, run `norm(packing, &mut scratch)`, and hand `&scratch` to the visitor.
    Norm(Norm),
}

impl<S: StorageSample> BitPackingRead<fn(BitPacking, &mut [S])> {
    /// Construct [`BitPackingRead::Fail`] without needing a closure type annotation.
    #[inline]
    #[must_use]
    pub const fn fail() -> Self {
        Self::Fail
    }

    /// Construct [`BitPackingRead::PassThrough`] without needing a closure type annotation.
    #[inline]
    #[must_use]
    pub const fn pass_through() -> Self {
        Self::PassThrough
    }
}

impl<Norm> BitPackingRead<Norm> {
    /// Construct [`BitPackingRead::Norm`] with an explicit normalization lambda.
    #[inline]
    #[must_use]
    pub const fn norm(norm: Norm) -> Self {
        Self::Norm(norm)
    }
}

/// Policy controlling how scoped in-place row mutation
/// ([`crate::PixelBuf::mutate_rows_with_packing`], [`crate::PixelViewMut::mutate_rows_with_packing`]) handles
/// non-[`BitPacking::Full`] layouts.
///
/// When `layout.packing == BitPacking::Full`, all variants execute directly in place with **zero
/// pre/post overhead**.
#[derive(Clone, Copy, Debug)]
pub enum BitPackingTransform<Pre, Post> {
    /// Refuse non-[`BitPacking::Full`] layouts with [`BufferError::IncompatibleLayout`] before
    /// copy-on-write promotion or clearing [`crate::SampleClaims`].
    Fail,
    /// Hand raw container words to the mutator as-is (still enforcing `S::SAMPLE_TYPE`).
    PassThrough,
    /// For non-[`BitPacking::Full`] layouts, run `norm(packing, row)` on each row before the
    /// user closure and unconditionally run `denorm(packing, row)` afterwards (including on `Err`
    /// or unwind so rows are never left in an intermediate normalized state).
    PrePost {
        /// Pre-processing normalization lambda (e.g. unpack `P010` / `U10_LSB` to full-scale `u16`).
        norm: Pre,
        /// Post-processing denormalization lambda (e.g. repack full-scale `u16` to `P010` / `U10_LSB`).
        denorm: Post,
    },
}

impl<S: StorageSample> BitPackingTransform<fn(BitPacking, &mut [S]), fn(BitPacking, &mut [S])> {
    /// Construct [`BitPackingTransform::Fail`] without needing closure type annotations.
    #[inline]
    #[must_use]
    pub const fn fail() -> Self {
        Self::Fail
    }

    /// Construct [`BitPackingTransform::PassThrough`] without needing closure type annotations.
    #[inline]
    #[must_use]
    pub const fn pass_through() -> Self {
        Self::PassThrough
    }
}

impl<Pre, Post> BitPackingTransform<Pre, Post> {
    /// Construct [`BitPackingTransform::PrePost`] with explicit `norm` and `denorm` lambdas.
    #[inline]
    #[must_use]
    pub const fn pre_post(norm: Pre, denorm: Post) -> Self {
        Self::PrePost { norm, denorm }
    }
}

/// Sealed marker trait for Rust scalar, channel-array, or pixel types that carry a
/// known [`SampleLayout`] compatibility contract.
///
/// Enforced by [`crate::PixelBuf::from_typed`], [`crate::PixelView::from_typed`], [`crate::PixelView::row_as`],
/// [`crate::PixelViewMut::row_as_mut`], [`crate::PixelBuf::row_as`], and `as_contiguous_typed*` to prevent
/// silent reinterpretation across mismatched sample types, channel orders, or non-`Full` bit
/// packing (e.g. `Rgba<u8>` on `BGRA8`, `u16` on `RGBF16`, or `u16` on `P010`).
///
/// For intentional raw-POD byte reinterpretation (such as viewing `f32` bits as `u32` or custom
/// `#[repr(C)]` POD pixel structs), use the explicit `*_transmute*` methods.
pub trait TypedElement: bytemuck::Pod + Send + Sync + 'static + sealed::Sealed {
    /// Whether this element type is semantically compatible with `layout` under default
    /// [`BitPackingAccess::Fail`] (requiring [`BitPacking::Full`]).
    #[inline]
    fn matches_layout(layout: SampleLayout) -> bool {
        Self::matches_layout_with_packing(layout, BitPackingAccess::Fail)
    }

    /// Whether this element type is semantically compatible with `layout` under an explicit
    /// [`BitPackingAccess`] policy.
    fn matches_layout_with_packing(layout: SampleLayout, access: BitPackingAccess) -> bool;
}

macro_rules! impl_typed_scalar {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}
            impl TypedElement for $ty {
                #[inline]
                fn matches_layout_with_packing(
                    layout: SampleLayout,
                    access: BitPackingAccess,
                ) -> bool {
                    layout.sample() == <$ty as StorageSample>::SAMPLE_TYPE
                        && (layout.packing().is_full() || access == BitPackingAccess::PassThrough)
                }
            }
        )+
    };
}

impl_typed_scalar!(u8, u16, u32, u64, i8, i16, i32, i64, F16Sample, f32, f64);

macro_rules! impl_typed_array {
    ($($n:literal),+ $(,)?) => {
        $(
            impl<S: StorageSample> sealed::Sealed for [S; $n] {}
            impl<S: StorageSample> TypedElement for [S; $n] {
                #[inline]
                fn matches_layout_with_packing(
                    layout: SampleLayout,
                    access: BitPackingAccess,
                ) -> bool {
                    let packing_ok = match access {
                        BitPackingAccess::Fail => layout.packing().is_full(),
                        BitPackingAccess::PassThrough => !layout.packing().is_packed_word(),
                    };
                    layout.sample() == S::SAMPLE_TYPE && packing_ok && layout.order().channels() == $n
                }
            }
        )+
    };
}

impl_typed_array!(1, 2, 3, 4, 5);

macro_rules! impl_typed_exact_layout {
    ($($ty:ty => $layout:expr),+ $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}
            impl TypedElement for $ty {
                #[inline]
                fn matches_layout_with_packing(
                    layout: SampleLayout,
                    access: BitPackingAccess,
                ) -> bool {
                    let expected: SampleLayout = $layout;
                    let packing_ok = match access {
                        BitPackingAccess::Fail => layout.packing().is_full(),
                        BitPackingAccess::PassThrough => !layout.packing().is_packed_word(),
                    };
                    layout.sample() == expected.sample()
                        && layout.order() == expected.order()
                        && packing_ok
                }
            }
        )+
    };
}

impl_typed_exact_layout!(
    Rgbx => SampleLayout::RGBX8,
    Bgrx => SampleLayout::BGRX8,
    GrayAlpha8 => SampleLayout::GRAYA8,
    GrayAlpha16 => SampleLayout::GRAYA16,
    GrayAlphaF16 => SampleLayout::GRAYAF16,
    GrayAlphaF32 => SampleLayout::GRAYAF32,
);

#[cfg(feature = "rgb")]
mod rgb_typed_impls {
    use super::{BitPackingAccess, SampleLayout, StorageSample, TypedElement, sealed};
    use crate::layout::ChannelOrder;
    use rgb::{Bgr, Bgra, Gray, GrayAlpha, Rgb, Rgba};

    macro_rules! impl_rgb_typed_generic {
        ($($ty:ident => $order:ident),+ $(,)?) => {
            $(
                impl<S: StorageSample> sealed::Sealed for $ty<S> {}
                impl<S: StorageSample> TypedElement for $ty<S> {
                    #[inline]
                    fn matches_layout_with_packing(
                        layout: SampleLayout,
                        access: BitPackingAccess,
                    ) -> bool {
                        let packing_ok = match access {
                            BitPackingAccess::Fail => layout.packing().is_full(),
                            BitPackingAccess::PassThrough => !layout.packing().is_packed_word(),
                        };
                        layout.sample() == S::SAMPLE_TYPE
                            && layout.order() == ChannelOrder::$order
                            && packing_ok
                    }
                }
            )+
        };
    }

    // Note: `rgb::GrayA` is intentionally omitted on rgb 0.8.53 because `rgb`'s default
    // `as-bytes` feature disables `bytemuck_impl` and omits `Pod` for `GrayA` (non-additive
    // feature bug; see docs/rgb-interop.md). Use `rgb::GrayAlpha` or `zenpixels::GrayAlpha*`.
    impl_rgb_typed_generic!(
        Gray => Gray,
        GrayAlpha => GrayAlpha,
        Rgb => Rgb,
        Rgba => Rgba,
        Bgr => Bgr,
        Bgra => Bgra,
    );
}

#[inline]
pub(crate) fn cast_slice_err<P>(
    e: bytemuck::PodCastError,
    len: usize,
    kind: &str,
) -> At<BufferError> {
    raw_cast_slice_err(
        e,
        len,
        kind,
        core::mem::size_of::<P>(),
        core::any::type_name::<P>(),
    )
}
#[cold]
#[inline(never)]
pub(crate) fn raw_cast_slice_err(
    e: bytemuck::PodCastError,
    len: usize,
    kind: &str,
    size: usize,
    name: &str,
) -> At<BufferError> {
    match e {
        bytemuck::PodCastError::TargetAlignmentGreaterAndInputNotAligned => {
            err_at(BufferError::AlignmentViolation)
        }
        _ => err_at(BufferError::IncompatibleLayout).at_string(|| {
            alloc::format!(
                "{kind} byte length {len} is not compatible with element `{name}` (size {size})"
            )
        }),
    }
}
#[inline]
pub(crate) fn check_typed_element<P: TypedElement>(
    layout: SampleLayout,
    access: BitPackingAccess,
) -> Result<(), At<BufferError>> {
    raw_check_typed(
        P::matches_layout_with_packing(layout, access),
        layout,
        access,
        core::any::type_name::<P>(),
    )
}
#[cold]
#[inline(never)]
fn raw_check_typed(
    matches: bool,
    layout: SampleLayout,
    access: BitPackingAccess,
    name: &str,
) -> Result<(), At<BufferError>> {
    if matches {
        Ok(())
    } else {
        Err(err_at(BufferError::IncompatibleLayout).at_string(|| {
            alloc::format!(
                "element `{name}` does not match {layout:?} layout (packing policy: {access:?})"
            )
        }))
    }
}
#[inline]
pub(crate) fn check_storage_sample<S: StorageSample>(
    layout: SampleLayout,
    access: BitPackingAccess,
) -> Result<(), At<BufferError>> {
    raw_check_sample(S::SAMPLE_TYPE, layout, access)
}
#[inline(never)]
fn raw_check_sample(
    sample: SampleType,
    layout: SampleLayout,
    access: BitPackingAccess,
) -> Result<(), At<BufferError>> {
    if layout.sample() == sample
        && (layout.packing().is_full() || access == BitPackingAccess::PassThrough)
    {
        Ok(())
    } else {
        Err(err_at(BufferError::IncompatibleLayout))
    }
}

/// 4-byte RGB + unused padding pixel (`#[repr(C)]`, `align = 1`).
#[derive(bytemuck::Zeroable, bytemuck::Pod, Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct Rgbx {
    /// Red channel.
    pub r: u8,
    /// Green channel.
    pub g: u8,
    /// Blue channel.
    pub b: u8,
    /// Unspecified padding byte.
    pub x: u8,
}

/// 4-byte BGR + unused padding pixel (`#[repr(C)]`, `align = 1`).
#[derive(bytemuck::Zeroable, bytemuck::Pod, Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct Bgrx {
    /// Blue channel.
    pub b: u8,
    /// Green channel.
    pub g: u8,
    /// Red channel.
    pub r: u8,
    /// Unspecified padding byte.
    pub x: u8,
}

/// Initial pixel fill color for freshly allocated [`crate::PixelBuf`]s
/// ([`crate::PixelBuf::new_with_fill`], [`crate::PixelBuf::new_signal_white`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BufFill {
    /// Zeroed black pixels (alpha slot filled to channel maximum when `AlphaMode::Opaque`).
    #[default]
    Black,
    /// Opaque signal-white fill in the format's sample encoding. RGB and gray use
    /// nominal signal white (`MAX` / `1.0` for full range, `235 << shift` for narrow
    /// integer range). See [`crate::PixelBuf::new_signal_white`] for its HDR meaning.
    SignalWhite,
}

/// Errors returned by pixel buffer, view, band, and plane operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BufferError {
    /// Image specification failed validation.
    InvalidFormat(ColorError),
    /// Layout or stride calculation error.
    InvalidLayout(LayoutError),
    /// Base pointer or row stride does not satisfy the sample or pixel alignment.
    AlignmentViolation,
    /// Provided byte or pixel slice is shorter than required for `(width, height, stride)`.
    InsufficientData,
    /// Row stride is smaller than `width * bytes_per_pixel`.
    StrideTooSmall,
    /// Stride is not a whole multiple of `size_of::<P>()` for a pixel-strided API (e.g. `imgref`).
    StrideNotPixelAligned,
    /// Zero dimension or arithmetic overflow.
    InvalidDimensions,
    /// Requested crop, band, or plane index is out of bounds.
    OutOfBounds,
    /// Typed element size does not divide the active row or buffer extent cleanly.
    IncompatibleLayout,
    /// Spec does not satisfy the requested [`crate::InteropTarget`]'s zero-copy contract.
    InteropUnsupported,
    /// Heap allocation failed (OOM or allocation layout overflow).
    AllocationFailed,
    /// ISO 21496-1 gain-map metadata failed invariant validation (`gamma == 0`, `min > max`,
    /// equal headrooms, or contradictory `backward_direction`).
    InvalidGainMapMetadata,
    /// Buffer declares or requested [`AlphaMode::Opaque`] without verified channel-maximum alpha
    /// (for example `PixelBuf::new_raw_zeroed` with `AlphaMode::Opaque`, or `into_opaque_verified`
    /// encountering a non-maximum alpha sample).
    UnverifiedOpaqueAlpha,
}

impl From<ColorError> for BufferError {
    fn from(e: ColorError) -> Self {
        Self::InvalidFormat(e)
    }
}

impl From<LayoutError> for BufferError {
    fn from(e: LayoutError) -> Self {
        Self::InvalidLayout(e)
    }
}

impl From<StorageError> for BufferError {
    fn from(_: StorageError) -> Self {
        Self::AllocationFailed
    }
}

impl fmt::Display for BufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFormat(e) => e.fmt(f),
            Self::InvalidLayout(e) => e.fmt(f),
            Self::AlignmentViolation => f.write_str("pointer or stride violates sample alignment"),
            Self::InsufficientData => f.write_str("buffer is smaller than required image extent"),
            Self::StrideTooSmall => f.write_str("stride is smaller than active row bytes"),
            Self::StrideNotPixelAligned => {
                f.write_str("stride is not a whole multiple of bytes_per_pixel")
            }
            Self::InvalidDimensions => f.write_str("width or height is zero or overflows"),
            Self::OutOfBounds => f.write_str("crop, row range, or plane index is out of bounds"),
            Self::IncompatibleLayout => {
                f.write_str("typed element layout is incompatible with pixel buffer")
            }
            Self::InteropUnsupported => {
                f.write_str("image spec does not satisfy requested zero-copy interop contract")
            }
            Self::AllocationFailed => f.write_str("pixel buffer allocation failed"),
            Self::InvalidGainMapMetadata => {
                f.write_str("ISO 21496-1 gain-map metadata failed invariant validation")
            }
            Self::UnverifiedOpaqueAlpha => f.write_str(
                "AlphaMode::Opaque requires black/white fill, verification, or explicit assume_opaque",
            ),
        }
    }
}

impl core::error::Error for BufferError {}

#[cold]
#[inline(never)]
#[track_caller]
pub(crate) fn err_at(e: BufferError) -> At<BufferError> {
    whereat::at!(e)
}

/// Minimum bytes needed for `(rows - 1) * stride + row_bytes` (last row needs no trailing padding).
pub(crate) fn required_bytes(
    rows: u32,
    stride: usize,
    row_bytes: usize,
) -> Result<usize, BufferError> {
    if rows == 0 || row_bytes == 0 {
        return Ok(0);
    }
    let extent = u64::from(rows - 1)
        .checked_mul(stride as u64)
        .and_then(|v| v.checked_add(row_bytes as u64))
        .filter(|&b| b <= isize::MAX as u64)
        .ok_or(BufferError::InvalidDimensions)?;
    Ok(extent as usize)
}

/// Unified strided geometry & alignment validator shared across `PixelBuf`, `PixelView`,
/// `PixelViewMut`, `PlaneBuf`, `PlaneView`, `PlaneViewMut`, and `BandChunk`.
///
/// Enforces:
/// - `width > 0 && rows > 0` (returned as `NonZeroU32`)
/// - `stride >= width * bytes_per_element`
/// - `stride % align == 0 && (data_ptr as usize) % align == 0` (unconditionally, even for `rows == 1`)
/// - `data_len >= (rows - 1) * stride + row_bytes`
pub(crate) fn validate_strided_geometry(
    data_len: usize,
    data_ptr: *const u8,
    width: u32,
    rows: u32,
    stride: usize,
    bytes_per_element: usize,
    align: usize,
) -> Result<(NonZeroU32, NonZeroU32, usize, usize), At<BufferError>> {
    let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(rows)) else {
        return Err(err_at(BufferError::InvalidDimensions));
    };
    let row_bytes = (width as usize)
        .checked_mul(bytes_per_element)
        .ok_or_else(|| err_at(BufferError::InvalidDimensions))?;
    if stride < row_bytes {
        return Err(err_at(BufferError::StrideTooSmall));
    }
    if stride % align != 0 || (data_ptr as usize) % align != 0 {
        return Err(err_at(BufferError::AlignmentViolation));
    }
    let req = required_bytes(rows, stride, row_bytes).map_err(err_at)?;
    if data_len < req {
        return Err(err_at(BufferError::InsufficientData));
    }
    Ok((w, h, row_bytes, req))
}

pub(crate) fn validate_geometry(
    data_len: usize,
    data_ptr: *const u8,
    width: u32,
    rows: u32,
    stride: usize,
    spec: &PixelFormat,
) -> Result<(NonZeroU32, NonZeroU32, usize, usize), At<BufferError>> {
    validate_strided_geometry(
        data_len,
        data_ptr,
        width,
        rows,
        stride,
        spec.layout().bytes_per_pixel(),
        spec.layout().min_alignment(),
    )
}

/// Fill the alpha channel of every active pixel to its canonical maximum value
/// when `spec.color.alpha() == AlphaMode::Opaque`.
pub(crate) fn fill_opaque_alpha(
    bytes: &mut [u8],
    width: u32,
    height: u32,
    stride: usize,
    spec: &PixelFormat,
) {
    if spec.color().alpha() != AlphaMode::Opaque || !spec.layout().order().has_alpha_slot() {
        return;
    }
    fill_alpha_max_unconditional(bytes, width, height, stride, spec.layout());
}

/// Fill the alpha lane of every active pixel to its canonical maximum.
pub(crate) fn fill_alpha_max_unconditional(
    bytes: &mut [u8],
    width: u32,
    height: u32,
    stride: usize,
    layout: SampleLayout,
) {
    if !layout.order().has_alpha_slot() {
        return;
    }
    let bpp = layout.bytes_per_pixel();
    let alpha_idx = layout.channels() - 1;
    let sample = layout.sample();
    let packing = layout.packing();

    if packing.is_packed_word() {
        let word_bytes = sample.byte_size();
        let alpha_bits = packing.pack_code(sample, alpha_idx, packing.max_code(sample, alpha_idx));
        for y in 0..height as usize {
            let row = &mut bytes[y * stride..y * stride + (width as usize) * bpp];
            for px in row.chunks_exact_mut(word_bytes) {
                let w = read_sample_u32(sample, px) | alpha_bits;
                match sample {
                    SampleType::U8 => px[0] = w as u8,
                    SampleType::U16 => px.copy_from_slice(&(w as u16).to_ne_bytes()),
                    SampleType::U32 => px.copy_from_slice(&w.to_ne_bytes()),
                    _ => {}
                }
            }
        }
        return;
    }

    let sz = sample.byte_size();
    let alpha_off = alpha_idx * sz;
    let max_bytes: [u8; 8] = match (sample, packing) {
        (SampleType::U8, BitPacking::Full) => [255, 0, 0, 0, 0, 0, 0, 0],
        (SampleType::U16, BitPacking::Full) => {
            let b = u16::MAX.to_ne_bytes();
            [b[0], b[1], 0, 0, 0, 0, 0, 0]
        }
        (SampleType::U32, BitPacking::Full) => {
            let b = u32::MAX.to_ne_bytes();
            [b[0], b[1], b[2], b[3], 0, 0, 0, 0]
        }
        (SampleType::U64, BitPacking::Full) => u64::MAX.to_ne_bytes(),
        (SampleType::I8, BitPacking::Full) => [i8::MAX as u8, 0, 0, 0, 0, 0, 0, 0],
        (SampleType::I16, BitPacking::Full) => {
            let b = i16::MAX.to_ne_bytes();
            [b[0], b[1], 0, 0, 0, 0, 0, 0]
        }
        (SampleType::I32, BitPacking::Full) => {
            let b = i32::MAX.to_ne_bytes();
            [b[0], b[1], b[2], b[3], 0, 0, 0, 0]
        }
        (SampleType::I64, BitPacking::Full) => i64::MAX.to_ne_bytes(),
        (SampleType::F16, BitPacking::Full) => {
            let b = 0x3C00u16.to_ne_bytes();
            [b[0], b[1], 0, 0, 0, 0, 0, 0]
        }
        (SampleType::F32, BitPacking::Full) => {
            let b = 1.0f32.to_ne_bytes();
            [b[0], b[1], b[2], b[3], 0, 0, 0, 0]
        }
        (SampleType::F64, BitPacking::Full) => 1.0f64.to_ne_bytes(),
        (
            SampleType::U8 | SampleType::U16 | SampleType::U32,
            BitPacking::Lsb { .. } | BitPacking::Msb { .. } | BitPacking::Shifted { .. },
        ) => {
            let max_code = packing.max_code(sample, alpha_idx);
            let packed = packing.pack_code(sample, alpha_idx, max_code);
            let b = packed_word_bytes(sample, packed);
            [b[0], b[1], b[2], b[3], 0, 0, 0, 0]
        }
        _ => return,
    };

    for y in 0..height as usize {
        let row = &mut bytes[y * stride..y * stride + (width as usize) * bpp];
        for px in row.chunks_exact_mut(bpp) {
            px[alpha_off..alpha_off + sz].copy_from_slice(&max_bytes[..sz]);
        }
    }
}

/// Return `true` iff every active pixel's alpha channel equals its canonical maximum value.
pub(crate) fn check_alpha_all_max(
    bytes: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    layout: SampleLayout,
) -> bool {
    if !layout.order().has_alpha_slot() {
        return true;
    }
    let bpp = layout.bytes_per_pixel();
    let channels = layout.order().channels();
    let alpha_idx = channels - 1;
    let sample = layout.sample();
    let packing = layout.packing();

    if packing.is_packed_word() {
        let word_bytes = sample.byte_size();
        let want = packing.max_code(sample, alpha_idx);
        for y in 0..height as usize {
            let row = &bytes[y * stride..y * stride + (width as usize) * bpp];
            for px in row.chunks_exact(word_bytes) {
                let w = read_sample_u32(sample, px);
                if packing.extract_code(sample, alpha_idx, w) != want {
                    return false;
                }
            }
        }
        return true;
    }

    let sz = sample.byte_size();
    let alpha_off = alpha_idx * sz;
    if !packing.is_full() {
        let want = packing.max_code(sample, alpha_idx);
        for y in 0..height as usize {
            let row = &bytes[y * stride..y * stride + (width as usize) * bpp];
            for px in row.chunks_exact(bpp) {
                let w = read_sample_u32(sample, &px[alpha_off..alpha_off + sz]);
                if packing.extract_code(sample, alpha_idx, w) != want {
                    return false;
                }
            }
        }
        return true;
    }

    for y in 0..height as usize {
        let row = &bytes[y * stride..y * stride + (width as usize) * bpp];
        for px in row.chunks_exact(bpp) {
            let a = &px[alpha_off..alpha_off + sz];
            let ok = match sample {
                SampleType::U8 => a[0] == u8::MAX,
                SampleType::U16 => u16::from_ne_bytes([a[0], a[1]]) == u16::MAX,
                SampleType::U32 => u32::from_ne_bytes([a[0], a[1], a[2], a[3]]) == u32::MAX,
                SampleType::U64 => {
                    u64::from_ne_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]) == u64::MAX
                }
                SampleType::I8 => (a[0] as i8) == i8::MAX,
                SampleType::I16 => i16::from_ne_bytes([a[0], a[1]]) == i16::MAX,
                SampleType::I32 => i32::from_ne_bytes([a[0], a[1], a[2], a[3]]) == i32::MAX,
                SampleType::I64 => {
                    i64::from_ne_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]) == i64::MAX
                }
                SampleType::F16 => u16::from_ne_bytes([a[0], a[1]]) == 0x3C00,
                SampleType::F32 => f32::from_ne_bytes([a[0], a[1], a[2], a[3]]) == 1.0,
                SampleType::F64 => {
                    f64::from_ne_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]) == 1.0
                }
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

/// Encode a packed word in its native carrier width at the start of the array.
pub(crate) fn packed_word_bytes(sample: SampleType, word: u32) -> [u8; 4] {
    match sample {
        SampleType::U8 => [word as u8, 0, 0, 0],
        SampleType::U16 => {
            let [a, b] = (word as u16).to_ne_bytes();
            [a, b, 0, 0]
        }
        SampleType::U32 => word.to_ne_bytes(),
        _ => unreachable!("validated packed integer sample"),
    }
}

/// Fill every active pixel with the format's white sample and maximum alpha.
pub(crate) fn fill_white_pixels(
    bytes: &mut [u8],
    width: u32,
    height: u32,
    stride: usize,
    spec: &PixelFormat,
) {
    let layout = spec.layout();
    let bpp = layout.bytes_per_pixel();
    let channels = layout.order().channels();
    let sample = layout.sample();
    let packing = layout.packing();
    let has_alpha = layout.order().has_alpha_slot();
    let has_padding = layout.order().has_padding_slot();
    let color_ch = channels - usize::from(has_alpha || has_padding);

    if packing.is_packed_word() {
        let word_bytes = sample.byte_size();
        let mut word = 0u32;
        for c in 0..channels {
            let max_c = packing.max_code(sample, c);
            let code = if c < color_ch && spec.color().range() == Some(SignalRange::Narrow) {
                let bits = (32 - max_c.leading_zeros()).max(8);
                (235u32 << (bits - 8)).min(max_c)
            } else {
                max_c
            };
            word |= packing.pack_code(sample, c, code);
        }
        let wb = packed_word_bytes(sample, word);
        for y in 0..height as usize {
            let row = &mut bytes[y * stride..y * stride + (width as usize) * bpp];
            for px in row.chunks_exact_mut(word_bytes) {
                px.copy_from_slice(&wb[..word_bytes]);
            }
        }
        return;
    }

    let sz = sample.byte_size();
    let mut white_px = [0u8; 128]; // max 16 channels × 8 B = 128 B
    let is_narrow = spec.color().range() == Some(SignalRange::Narrow);

    let encode_sample = |dst: &mut [u8], ch_idx: usize, is_alpha: bool| {
        if !packing.is_full() {
            let max_c = packing.max_code(sample, ch_idx);
            let code = if !is_alpha && is_narrow {
                let bits = (32 - max_c.leading_zeros()).max(8);
                (235u32 << (bits - 8)).min(max_c)
            } else {
                max_c
            };
            let packed = packing.pack_code(sample, ch_idx, code);
            dst.copy_from_slice(&packed_word_bytes(sample, packed)[..sz]);
            return;
        }
        match sample {
            SampleType::U8 => dst[0] = if !is_alpha && is_narrow { 235 } else { u8::MAX },
            SampleType::U16 => {
                let v: u16 = if !is_alpha && is_narrow {
                    235u16 << 8
                } else {
                    u16::MAX
                };
                dst.copy_from_slice(&v.to_ne_bytes());
            }
            SampleType::U32 => {
                let v: u32 = if !is_alpha && is_narrow {
                    235u32 << 24
                } else {
                    u32::MAX
                };
                dst.copy_from_slice(&v.to_ne_bytes());
            }
            SampleType::U64 => dst.copy_from_slice(&u64::MAX.to_ne_bytes()),
            SampleType::I8 => dst[0] = i8::MAX as u8,
            SampleType::I16 => dst.copy_from_slice(&i16::MAX.to_ne_bytes()),
            SampleType::I32 => dst.copy_from_slice(&i32::MAX.to_ne_bytes()),
            SampleType::I64 => dst.copy_from_slice(&i64::MAX.to_ne_bytes()),
            SampleType::F16 => dst.copy_from_slice(&0x3C00u16.to_ne_bytes()),
            SampleType::F32 => dst.copy_from_slice(&1.0f32.to_ne_bytes()),
            SampleType::F64 => dst.copy_from_slice(&1.0f64.to_ne_bytes()),
        }
    };

    match spec.color() {
        ColorSpace::Oklab { .. } => {
            // Oklab white: L = 1.0, a = 0.0, b = 0.0 (+ alpha = MAX).
            encode_sample(&mut white_px[0..sz], 0, false);
            if has_alpha {
                encode_sample(
                    &mut white_px[(channels - 1) * sz..channels * sz],
                    channels - 1,
                    true,
                );
            }
        }
        ColorSpace::Xyz { white_point, .. } => {
            let (wx, wy) = white_point.xy();
            let xyz = [wx / wy, 1.0_f32, (1.0 - wx - wy) / wy];
            for (c, &v) in xyz.iter().enumerate() {
                match sample {
                    SampleType::F32 => {
                        white_px[c * 4..(c + 1) * 4].copy_from_slice(&v.to_ne_bytes());
                    }
                    SampleType::F16 => {
                        let h = crate::pixel_types::F16Sample::from_f32(v).to_bits();
                        white_px[c * 2..(c + 1) * 2].copy_from_slice(&h.to_ne_bytes());
                    }
                    SampleType::F64 => {
                        white_px[c * 8..(c + 1) * 8].copy_from_slice(&f64::from(v).to_ne_bytes());
                    }
                    _ => encode_sample(&mut white_px[c * sz..(c + 1) * sz], c, false),
                }
            }
            if has_alpha {
                encode_sample(&mut white_px[3 * sz..4 * sz], 3, true);
            }
        }
        ColorSpace::Cmyk {
            inverted: false, ..
        } => {
            // Non-inverted CMYK: 0 = no ink = white paper! Only alpha is MAX.
            if has_alpha {
                encode_sample(
                    &mut white_px[(channels - 1) * sz..channels * sz],
                    channels - 1,
                    true,
                );
            }
        }
        _ => {
            for c in 0..color_ch {
                encode_sample(&mut white_px[c * sz..(c + 1) * sz], c, false);
            }
            if has_alpha {
                encode_sample(
                    &mut white_px[(channels - 1) * sz..channels * sz],
                    channels - 1,
                    true,
                );
            }
        }
    }

    let pat = &white_px[..bpp];
    for y in 0..height as usize {
        let row = &mut bytes[y * stride..y * stride + (width as usize) * bpp];
        for px in row.chunks_exact_mut(bpp) {
            px.copy_from_slice(pat);
        }
    }
}

// ---------------------------------------------------------------------------
// PixelView (borrowed, immutable, true `'a` lifetimes)
// ---------------------------------------------------------------------------

pub(crate) static ASSUMED_ORIGIN: ColorOrigin = ColorOrigin::assumed();

#[inline]
pub(crate) fn box_hdr(hdr: HdrMetadata) -> Option<Arc<HdrMetadata>> {
    if hdr.is_empty() {
        None
    } else {
        Some(Arc::new(hdr))
    }
}

#[inline]
pub(crate) fn unbox_hdr(hdr: &Option<Arc<HdrMetadata>>) -> HdrMetadata {
    match hdr {
        Some(h) => **h,
        None => HdrMetadata::default(),
    }
}

#[inline]
pub(crate) fn box_origin(origin: ColorOrigin) -> Option<Arc<ColorOrigin>> {
    if origin.is_assumed() {
        None
    } else {
        Some(Arc::new(origin))
    }
}

#[inline]
pub(crate) fn origin_ref(origin: &Option<Arc<ColorOrigin>>) -> &ColorOrigin {
    match origin {
        Some(o) => o,
        None => &ASSUMED_ORIGIN,
    }
}

#[inline]
pub(crate) fn unbox_origin(origin: Option<Arc<ColorOrigin>>) -> ColorOrigin {
    match origin {
        Some(o) => Arc::unwrap_or_clone(o),
        None => ColorOrigin::assumed(),
    }
}

pub(crate) fn read_sample_u32(sample: SampleType, b: &[u8]) -> u32 {
    match sample {
        SampleType::U8 => u32::from(b[0]),
        SampleType::U16 => u32::from(u16::from_ne_bytes([b[0], b[1]])),
        SampleType::U32 => u32::from_ne_bytes([b[0], b[1], b[2], b[3]]),
        _ => 0,
    }
}

// Shared format construction keeps ColorSpace validation/error mapping out of
// per-storage and per-layout Raster wrappers.
#[inline(never)]
pub(crate) fn raw_make_format(
    layout: SampleLayout,
    color: ColorSpace,
) -> Result<PixelFormat, At<crate::BufferError>> {
    PixelFormat::new(layout, color)
        .map_err(|e| err_at(crate::BufferError::InvalidFormat(*e.error())))
}
