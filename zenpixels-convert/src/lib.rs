//! # zenpixels-convert 0.5 — Pixel Conversion Engine
//!
//! Composable, `no_std + alloc` (disable default `std` feature), `#![forbid(unsafe_code)]`
//! pixel conversion, HDR tone mapping, gamut compression, ICC/CMS routing, gain-map
//! reconstruction, EXIF orientation, planar YCbCr/RGB/monochrome reconstruction, and codec
//! format negotiation for [`zenpixels`].
//!
//! Re-exports the entire [`zenpixels`] core surface (`pub use zenpixels::*;`) at
//! the crate root without shadowing a single module name.
//!
//! ## Which Entry Point Should I Use?
//!
//! - **Unified one-shot conversion (recommended):** [`ImagePlan::convert`],
//!   [`ImagePlan::convert_into`], [`ImagePlan::to_rgba8`], [`ImagePlan::to_rgb8_if_opaque`],
//!   [`ImagePlan::to_gray8_if_opaque`], [`ImagePlan::to_bgra8`] — or the matching method syntax
//!   via [`PixelConvertExt`] (`src.convert_to(...)`, `src.convert_into(&mut dst, ...)`,
//!   `src.to_rgba8()`, etc.). Works uniformly on [`PixelBuf`], [`PixelView`], and [`BandedBuf`]
//!   without `.as_view()` and with zero monomorphization bloat across carrier combinations.
//!   Defaults to [`PeakSource::Measured`] only when HDR tone mapping needs a peak; use
//!   `*_with_peak` for explicit [`PeakSource`].
//! - **Sample evidence:** [`PixelFactsExt::measure_facts`] scans a buffer or view. The
//!   carrier's `attached_facts()` accessor reads the evidence already attached to it.
//!   [`PixelFactsExt::measure_and_attach_facts`] refreshes that evidence in place.
//! - **Reusable image plan:** [`ImagePlan::build`] (accepts [`PeakSource`], works on
//!   [`PixelView`], [`PixelBuf`], and [`BandedBuf`]).
//! - **Streaming row loop (zero heap scratch):** [`RowPlan::build`] (accepts
//!   resolved `Option<Nits>` and executes rows via `convert_row` / `convert_row_at`).
//! - **Planar YCbCr / GBR / RGB / monochrome reconstruction:**
//!   [`PlanarConvertExt`] on [`PlanarView`].
//! - **ISO 21496-1 / UltraHDR gain maps (`gainmap` feature):**
//!   `gainmap::apply_gain_map_with`, `gainmap::extract_gain_map_only`,
//!   `gainmap::GainMapApplier`, `gainmap::GainMapRowExtractor`.
//! - **Content compaction:** [`CompactionReport::measure`], [`compact_to_buf`], [`compact_in_place`].
//! - **Encoder output + CICP/ICC signaling:** [`OutputPlan::adapt_for_encode`] or
//!   reusable [`OutputPlan::build`] with [`OutputSignaling`].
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
//!
//! ## Opt-in SIMD (`const` [`Accelerators`])
//!
//! Native pairs default to a compact scalar core with verified 0-bit parity
//! against SIMD kernels. Use [`Accelerators::install_global`] to install a bundle
//! process-wide, or [`ConvertPolicy::with_accelerators`] to set it per policy.

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

whereat::define_at_crate_info!(path = "zenpixels-convert/");

/// Full re-export of [`zenpixels`] core types (zero module name collisions!).
pub use zenpixels::*;

pub mod accelerators;
pub mod cms;
pub mod codes;
pub mod compact;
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
pub mod measure;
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
pub mod policy;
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
#[allow(deprecated)]
pub use compact::analyze_compaction;
pub use compact::{
    AlphaCompaction, CompactOutcome, CompactionReport, compact_in_place, compact_to_buf,
};
pub use enough::{Stop, StopReason, Unstoppable};
pub use error::ConvertError;
pub use gamut::GamutMatrix;
pub use measure::{
    LightLevelHistogram, LightLevelMethod, measure_content_light_level, measure_histogram,
    measure_max_smoothed, measure_peak,
};
pub use negotiate::{FormatCost, LossKind, Negotiate, NegotiatedFormat};
pub use orient::{
    apply_orientation, apply_orientation_banded, apply_orientation_banded_into,
    apply_orientation_into, apply_orientation_owned, bake_orientation, bake_orientation_banded,
    bake_orientation_owned,
};
#[allow(deprecated)]
pub use output::adapt_for_encode;
pub use output::{EncodeReady, OutputPlan, OutputSignaling, ResolvedSignaling};
pub use plan::{ImagePlan, PixelConvertExt, RowPlan};
#[allow(deprecated)]
pub use plan::{
    convert_into, convert_into_with_peak, convert_to_buf, convert_to_buf_with_peak, to_bgra8,
    to_gray8_if_opaque, to_rgb8_if_opaque, to_rgba8,
};
pub use planar::{
    ChromaUpsample, PlanarConvertExt, PlanarReconstructionOptions, reconstruct_planar_f32,
    reconstruct_planar_into, reconstruct_planar_to_buf,
};
pub use planar_capture::{
    CaptureScratch, ChromaDownsample, PlanarCaptureOptions, PlanarCapturePlan, PlanarCaptureSpec,
};
pub use policy::{
    AlphaPolicy, ConvertPolicy, DepthPolicy, GamutPolicy, LumaCoefficients, LumaDomain, RangePolicy,
};
#[allow(deprecated)]
pub use scan::scan_facts;
pub use scan::{
    FactVerificationError, PixelCheckError, PixelFactsExt, SampleBounds, SampleValidationError,
};
#[cfg(feature = "oklab")]
pub use tonemap::SoftCompress;
#[cfg(feature = "bt2446a")]
pub use tonemap::{Bt2446A, Bt2446APipelineManaged};
pub use tonemap::{PreparedMapper, Requirements, StripMapper, ToneMapContext, ToneMapper};
pub use ycbcr::YcbcrMatrix;
