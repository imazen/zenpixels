//! # zenpixels 0.6 — Pixel & Color Interchange Types
//!
//! Pure, `#![forbid(unsafe_code)]` interchange foundation for Rust image codecs,
//! video pipelines, and metrics. Supports `no_std + alloc` (disable default `std` feature).
//!
//! ## The 5 Concrete, Covariant Carrier Families
//!
//! 1. **Interleaved:** [`PixelBuf`] / [`PixelView<'a>`] / [`PixelViewMut<'a>`] + [`PixelCow<'a>`],
//!    with intrinsic 16 MiB band support ([`PixelBuf::new_banded`]) and scanline-first zero-cost
//!    iterators ([`.rows()`](PixelView::rows), [`.bands()`](PixelView::bands) → [`BandView<'a>`]
//!    with infallible `.as_bytes()` & `.stride_bytes()`).
//! 2. **Single Plane:** [`PlaneBuf`] / [`PlaneView<'a>`] (`Copy`) / [`PlaneViewMut<'a>`] +
//!    [`PlaneBandView<'a>`], unifying single-plane codecs and subsampled chroma/alpha/depth planes
//!    with tight 4-arg `from_samples(samples, width, height, format)`.
//! 3. **Multi-Plane:** [`PlanarBuf`] / [`PlanarView<'a>`] (`1..=3` stack-inline planes, 0 alloc;
//!    `4..=255` heap-spilled with [`PlaneRole::Generic`]) / [`PlanarViewMut<'a>`] +
//!    [`PlanarBandView<'a>`], with intrinsic co-bands, bump-carving (`carve_from_bytes`),
//!    and single-slab pooled video frames ([`BufferPool::checkout_planar_with`]).
//! 4. **Groups & Multi-Layer:** [`ImageSignal`] / [`ImageSignalView<'a>`],
//!    [`ImageBuf`] / [`ImageView<'a>`] (O(1) infallible zero-alloc `.as_view()`),
//!    [`PlaneGroupBuf`] / [`PlaneGroupView<'a>`], and static zero-`Vec` [`GainMapImage`] /
//!    [`GainMapView<'a>`].
//! 5. **Typed SIMD Kernel Grid:** Concrete 32-byte `Copy` [`TypedGridView<'a, T>`] /
//!    [`TypedGridViewMut<'a, T>`] / [`TypedGridBuf<T>`] checking `align_of::<T>()` so
//!    `RowAlign::Cache64` 3-channel RGB views succeed for 100% of widths.
//!
//! ## Quick Example
//!
//! ```rust
//! use zenpixels::{PixelFormat, PixelBuf, PixelRect, PixelView, formats};
//!
//! let buf = PixelBuf::from_typed(vec![255u8, 0, 0, 0, 255, 0], 2, 1, PixelFormat::RGB8_SRGB)?;
//! let right = buf.crop_view(PixelRect::new(1, 0, 1, 1))?;
//! assert_eq!(right.row(0), &[0, 255, 0]);
//!
//! let raw = [10u8, 20, 30];
//! let view = PixelView::from_bytes(&raw, 1, 1, &formats::RGB8_SRGB)?;
//! assert_eq!(view.row(0), &[10, 20, 30]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

whereat::define_at_crate_info!(path = "zenpixels/");

mod bands;
pub mod cicp;
pub mod claims;
pub mod color;
pub mod groups;
#[cfg(feature = "hash")]
pub mod hashing;
pub mod hdr;
#[cfg(feature = "icc")]
pub mod icc;
#[path = "interop.rs"]
mod interop_impl;
/// Sealed traits for multi-version `imgref` and `image` crate interoperability.
#[cfg(any(feature = "imgref-1", feature = "image-025"))]
pub mod interop {
    #[cfg(feature = "image-025")]
    pub use crate::interop_impl::{
        DynamicImageInterop, ImageBufferMut, ImageBufferOwned, ImageBufferPixel, ImageBufferRef,
        Rgb8ImageOwned, Rgba8ImageOwned,
    };
    #[cfg(feature = "imgref-1")]
    pub use crate::interop_impl::{ImgRefInput, ImgRefMutInput, ImgVecInput};
}
pub mod layout;
pub mod orientation;
pub mod pixel;
mod pixel_ops;
pub mod pixel_types;
pub mod planar;
pub mod plane;
pub mod sample;
mod spot;
pub use spot::{ColorContribution, ColorCoordinates, ColorSample, SpotColor, SpotInterpretation};
pub mod storage;
pub mod stream;

// Clean, flat re-exports of the locked 0.6 interchange surface.
pub use bands::{BandSizing, Rows, RowsMut};
pub use cicp::{
    Cicp, CicpError, CicpProjectionError, CicpTag, MatrixCoefficients, color_primaries_name,
    matrix_coefficients_name, transfer_characteristics_name,
};
pub use claims::{ExactDepth, FloatClaims, SampleClaims};
pub use color::{
    AlphaMode, Chromaticity, Color, ColorError, ColorOrigin, ColorSpace, CustomPrimaries,
    GainMapChannels, GainMapColorSpace, GainMapComponent, GainMapDirection, GainMapMetadata, Gamma,
    HdrMetadata, HlgMode, IccColorSpace, IccValidationError, OriginKind, PerceptualSpace,
    PixelFormat, Primaries, RenderingIntent, SignalRange, SignedFraction, Transfer,
    UnsignedFraction, WhitePoint, formats, validate_icc_structure,
};
pub use groups::{
    ChannelKind, DepthKind, GainMapImage, GainMapView, GridRegistration, GroupRole, GroupViews,
    ImageBuf, ImageSignal, ImageSignalView, ImageView, MatteKind, PlaneGroupBuf, PlaneGroupView,
};
#[cfg(feature = "hash")]
pub use hashing::HashInclusions;
pub use hdr::{
    ClliCodes, ContentLightLevel, DiffuseWhite, HlgRendering, HlgRenderingParams, MasteringDisplay,
    Nits, PeakSource, St2086Codes,
};
#[cfg(feature = "icc")]
pub use icc::{IccFingerprint, IccMatchTolerance};
pub use layout::{
    BitPacking, ChannelOrder, InteropTarget, LayoutError, PixelRect, PlanarLayout, PlaneComponents,
    PlaneFormat, PlaneRole, RowAlign, SampleLayout, SampleStride, SampleType,
};
pub use orientation::Orientation;
pub use pixel::{
    BandView, BandViewMut, Bands, BandsMut, InPlaceTransformDecision, InPlaceTransformInput,
    InPlaceTransformOutput, PixelBuf, PixelBufParts, PixelCow, PixelSink, PixelSource, PixelView,
    PixelViewMut, RowsAs, RowsAsMut,
};
pub use pixel_ops::{
    Bgrx, BitPackingAccess, BitPackingRead, BitPackingTransform, BufFill, BufferError, Rgbx,
    TypedElement,
};
pub use pixel_types::{F16Sample, GrayAlpha8, GrayAlpha16, GrayAlphaF16, GrayAlphaF32};
pub use planar::{PlanarBandView, PlanarBands, PlanarBuf, PlanarView, PlanarViewMut};
pub use plane::{
    PixelElement, PlaneBandView, PlaneBandViewMut, PlaneBands, PlaneBandsMut, PlaneBuf, PlaneView,
    PlaneViewMut, TypedGridBuf, TypedGridView, TypedGridViewMut, TypedRows, TypedRowsMut,
};
pub use sample::{
    ChromaSiting, ChromaSubsampling, CodePlane, CodePlaneError, CodePlaneMut, ExactDepthError,
    InterleavedCodeLayout, SampleEncoding, SampleEncodingError, full_range_grid_nests,
    narrow_range_grid_nests,
};
pub use storage::{
    AlignedSamples, BufferPool, ByteStorage, ByteStorageMut, PixelStorage, SharedAlignedSlab,
    StorageError, StorageSample,
};
pub use stream::{
    FrameInfo, IntoStripSource, MapErr, PlanarInfo, ResidentStrips, RewindStripSource, SignalInfo,
    StreamError, StreamScratch, Strip, StripEntry, StripSource, Windowed, WindowedConfig,
    WindowedStrip, Windows,
};
pub use whereat::At;
