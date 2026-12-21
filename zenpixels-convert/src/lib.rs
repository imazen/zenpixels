//! # zenpixels-convert 0.6 — Pixel Conversion Engine
//!
//! Composable, `no_std + alloc` (disable default `std` feature), `#![forbid(unsafe_code)]`
//! pixel conversion, HDR tone mapping, gamut compression, ICC/CMS routing, gain-map
//! reconstruction, EXIF orientation, planar YCbCr/RGB/monochrome reconstruction & capture,
//! and codec format negotiation for [`zenpixels`].
//!
//! Re-exports the curated 0.6 [`zenpixels`] core surface at the crate root so
//! future `zenpixels` additions cannot collide with conversion items.
//!
//! ## Which Type & Entry Point Should I Use?
//!
//! | Caller task | Carrier and entry point |
//! |---|---|
//! | Ordinary packed color pixels (1-band or N-band) | `PixelBuf` / `PixelView` → `ConvertExt` / `PixelPlan` |
//! | Typed SIMD numerical kernel | `TypedGridView<T>`; `try_typed_grid` once at the boundary, then `row(y)` / `try_as_imgref` |
//! | Polymorphic packed-or-planar signal | `ImageSignal` / `ImageSignalView` → `ConvertExt` / `ConvertPlan::convert_signal` |
//! | Subsampled YCbCr or planar RGB | `PlanarView` / `PlanarBuf` → `ConvertExt` / `PlanarConvertExt` |
//! | Forward packed-to-planar capture | `PlanarCapturePlan` (`capture_to_buf` / `execute`) |
//! | Multi-layer / GainMap images | `ImageBuf` / `ImageView` / `GainMapImage` / `GainMapView` → `ConvertExt` / `ConvertPlan::convert_image*` |
//!
//! ## Unified Conversion & Bounded Streaming
//!
//! [`ConvertExt`] (an alias of [`PixelConvertExt`]) provides `.convert_to`, `.convert_into`,
//! `.convert_to_layout`, and HDR-safe `.to_rgba8` / `.to_bgra8` / `.to_rgb8_if_opaque` /
//! `.to_gray8_if_opaque` uniformly across packed, planar, `ImageSignal`, and `Image` carriers.
//! Under the hood, planar and gain-map conversions use a 1-pass SIMD fast path when bit-exact or
//! bounded 16-row streaming with zero full-frame intermediate buffer.
//!
//! [`ConvertPolicy::default()`] equals [`ConvertPolicy::lossless()`], a strict permission
//! preset that forbids lossy depth, gamut, range, and alpha changes. Opt in explicitly to
//! [`ConvertPolicy::permissive()`], [`ConvertPolicy::working_linear()`], or
//! [`ConvertPolicy::display_sdr`] when lossy conversion is desired.
//!
//! ## Quick Example
//!
//! ```rust
//! use zenpixels_convert::{ConvertPolicy, PixelBuf, PixelConvertExt, PixelFormat, formats};
//!
//! let src = PixelBuf::from_typed(vec![255u8, 0, 0, 0, 255, 0], 2, 1, PixelFormat::RGB8_SRGB)?;
//! let linear = src.convert_to(&formats::RGBF32_LINEAR, &ConvertPolicy::lossless())?;
//! assert_eq!(linear.format(), &formats::RGBF32_LINEAR);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

whereat::define_at_crate_info!(path = "zenpixels-convert/");

/// Curated re-export of the 0.6 [`zenpixels`] core surface (prevents future `zenpixels` additions
/// from colliding with `zenpixels-convert` items under glob imports).
pub use zenpixels;
#[cfg(feature = "imgref-1")]
pub use zenpixels::interop;
pub use zenpixels::{
    AlignedSamples, AlphaMode, At, BandSizing, BandView, BandViewMut, Bands, BandsMut, Bgrx,
    BitPacking, BitPackingAccess, BitPackingRead, BitPackingTransform, BufFill, BufferError,
    BufferPool, ByteStorage, ByteStorageMut, ChannelOrder, ChromaSiting, ChromaSubsampling,
    Chromaticity, Cicp, CicpError, CicpProjectionError, CicpTag, ClliCodes, CodePlane,
    CodePlaneError, CodePlaneMut, Color, ColorError, ColorOrigin, ColorSpace, ContentLightLevel,
    CustomPrimaries, DepthKind, DiffuseWhite, ExactDepth, ExactDepthError, F16Sample, FloatClaims,
    FrameInfo, GainMapChannels, GainMapColorSpace, GainMapComponent, GainMapDirection,
    GainMapImage, GainMapMetadata, GainMapView, Gamma, GrayAlpha8, GrayAlpha16, GrayAlphaF16,
    GrayAlphaF32, GridRegistration, GroupRole, GroupViews, HdrMetadata, HlgMode, HlgRendering,
    HlgRenderingParams, IccColorSpace, IccFingerprint, IccMatchTolerance, IccValidationError,
    ImageBuf, ImageSignal, ImageSignalView, ImageView, InPlaceTransformDecision,
    InPlaceTransformInput, InPlaceTransformOutput, InterleavedCodeLayout, InteropTarget,
    IntoStripSource, LayoutError, MapErr, MasteringDisplay, MatrixCoefficients, MatteKind, Nits,
    Orientation, OriginKind, PeakSource, PerceptualSpace, PixelBuf, PixelBufParts, PixelCow,
    PixelElement, PixelFormat, PixelRect, PixelSink, PixelSource, PixelStorage, PixelView,
    PixelViewMut, PlanarBandView, PlanarBands, PlanarBuf, PlanarInfo, PlanarLayout, PlanarView,
    PlanarViewMut, PlaneBandView, PlaneBandViewMut, PlaneBands, PlaneBandsMut, PlaneBuf,
    PlaneComponents, PlaneFormat, PlaneGroupBuf, PlaneGroupView, PlaneRole, PlaneView,
    PlaneViewMut, Primaries, RenderingIntent, ResidentStrips, RewindStripSource, Rgbx, RowAlign,
    Rows, RowsAs, RowsAsMut, RowsMut, SampleClaims, SampleEncoding, SampleEncodingError,
    SampleLayout, SampleStride, SampleType, SharedAlignedSlab, SignalInfo, SignalRange,
    SignedFraction, St2086Codes, StorageError, StorageSample, StreamError, StreamScratch, Strip,
    StripEntry, StripSource, Transfer, TypedElement, TypedGridBuf, TypedGridView, TypedGridViewMut,
    TypedRows, TypedRowsMut, UnsignedFraction, WhitePoint, Windowed, WindowedConfig, WindowedStrip,
    Windows, cicp, claims, color, color_primaries_name, formats, full_range_grid_nests, groups,
    hdr, icc, layout, matrix_coefficients_name, narrow_range_grid_nests, orientation, pixel,
    pixel_types, plane, sample, storage, stream, transfer_characteristics_name,
    validate_icc_structure,
};

pub mod accelerators;
pub mod cms;
pub mod codes;
pub mod compact;
pub mod convert_plan;
pub mod error;
pub(crate) mod f16_scalar;
#[cfg(feature = "gainmap")]
pub mod gainmap;
#[cfg(feature = "gainmap")]
pub(crate) mod gainmap_simd;
pub mod gamut;
#[cfg(feature = "hdr-transfers")]
pub(crate) mod hlg_render;
pub mod icc_profiles;
pub(crate) mod lazy;
pub mod matte;
pub mod measure;
pub use convert_plan::ConvertPlan;
pub mod negotiate;
#[cfg(feature = "oklab")]
pub mod oklab;
pub mod orient;
pub mod output;
#[cfg(feature = "perceptual")]
pub mod perceptual;
pub mod plan;
pub mod planar;
pub mod planar_capture;
pub(crate) mod planar_simd;
pub mod policy;
pub(crate) mod pulse;
#[cfg(feature = "gainmap")]
pub(crate) mod raster_rows;
pub mod scan;
pub(crate) mod strip;
pub(crate) mod strip_simd;
pub mod tonemap;
pub(crate) mod transfers;
pub mod ycbcr;

// Ergonomic top-level re-exports.
pub use accelerators::Accelerators;
#[cfg(feature = "cms-moxcms")]
pub use cms::MoxCms;
pub use cms::{CmsBackend, CmsBinding, CmsChoice, CmsQuote, CmsTransform, ColorServices};
#[cfg(feature = "cms-lcms")]
pub use cms::{Lcms, LcmsUnoptimized};
pub use codes::{CodeMap, CodeMapError, CodeRole, CodesError, unpack_code_planes_into};
pub use compact::{
    AlphaCompaction, CompactOutcome, CompactionReport, compact_in_place,
    compact_in_place_with_pulse, compact_to_buf, compact_to_buf_with_pulse,
};
pub use enough::{AsStopReason, Stop, StopReason, Unstoppable};
pub use error::ConvertError;
pub use gamut::GamutMatrix;
pub use how_far::{NoPulse, Pulse, StopOnly};
pub use matte::{
    color_from_srgb_u8, flatten_alpha_matte, flatten_alpha_matte_into,
    flatten_alpha_matte_into_with_pulse, flatten_alpha_matte_with_pulse, flattened_matte_format,
};
pub use measure::{
    LightLevelHistogram, LightLevelMethod, measure_content_light_level,
    measure_content_light_level_with_pulse, measure_histogram, measure_histogram_with_pulse,
    measure_max_smoothed, measure_max_smoothed_with_pulse, measure_peak, measure_peak_with_pulse,
};
pub use negotiate::{FormatCost, LossKind, Negotiate, NegotiatedFormat};
pub use orient::{
    apply_orientation, apply_orientation_into, apply_orientation_into_with_pulse,
    apply_orientation_owned, apply_orientation_owned_with_pulse, apply_orientation_with_pulse,
    bake_orientation, bake_orientation_owned,
};
pub use output::{EncodeReady, OutputPlan, OutputSignaling, ResolvedSignaling};
pub use plan::{PixelConvertExt, PixelConvertExt as ConvertExt, PixelPlan, RowPlan};
pub use planar::{
    ChromaUpsample, PlanarConvertExt, PlanarReconstructionOptions, reconstruct_planar_f32,
    reconstruct_planar_f32_with_pulse, reconstruct_planar_into, reconstruct_planar_into_with_pulse,
    reconstruct_planar_rows_into, reconstruct_planar_rows_into_with_pulse,
    reconstruct_planar_to_buf, reconstruct_planar_to_buf_with_pulse, reconstructed_planar_format,
};
pub use planar_capture::{
    CaptureScratch, ChromaDownsample, PlanarCaptureOptions, PlanarCapturePlan, PlanarCaptureSpec,
};
pub use policy::{
    AlphaPolicy, ConvertPolicy, DepthPolicy, GamutPolicy, LumaCoefficients, LumaDomain, RangePolicy,
};
pub use scan::{
    ClaimVerificationError, PixelCheckError, PixelScanExt, SampleBounds, SampleValidationError,
};
#[cfg(feature = "oklab")]
pub use tonemap::SoftCompress;
#[cfg(feature = "bt2446a")]
pub use tonemap::{Bt2446A, Bt2446APipelineManaged};
pub use tonemap::{PreparedMapper, Requirements, StripMapper, ToneMapContext, ToneMapper};
pub use ycbcr::YcbcrMatrix;
