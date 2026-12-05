//! # zenpixels-convert 0.6 — Pixel Conversion Engine
//!
//! Composable, `no_std + alloc` (disable default `std` feature), `#![forbid(unsafe_code)]`
//! pixel conversion, HDR tone mapping, gamut compression, ICC/CMS routing, gain-map
//! reconstruction, EXIF orientation, planar YCbCr/RGB/monochrome reconstruction, and codec
//! format negotiation for [`zenpixels`].
//!
//! Re-exports the entire [`zenpixels`] core surface (`pub use zenpixels::*;`) at
//! the crate root without shadowing a single module name.
//!
//! ## Which Type & Entry Point Should I Use?
//!
//! | Caller task | Carrier and entry point |
//! |---|---|
//! | Ordinary packed color pixels | `PixelBuf` / `PixelView` → `ImagePlan` / `PixelConvertExt` in zenpixels-convert |
//! | Typed numerical kernel, without color metadata | `TypedGridView<P>`; `try_typed_grid` once at the boundary, then `as_imgref` / `row(y)` |
//! | Mixed packed-or-planar primary carrier | `RasterBuf` / `RasterView`; narrow with `into_pixel_view`, or `lazy_reconstruct` before packed conversion |
//! | Subsampled YCbCr or planar RGB | `PlanarView` → `reconstruct_planar_*` / `PlanarConvertExt`, or `.strips(n).lazy_reconstruct(...)` |
//! | GainMap, Depth, Matte or Data groups | `ImageBuf` / `ImageView`; `view.lazy_hdr(...)` / `apply_gain_map_with` for gain maps, `view.groups()` + `try_typed_grid` for raw Depth/Data |
//!
//! `ImagePlan` accepts packed `PixelSource`, not a multi-group `ImageBuf` or an
//! arbitrary planar `RasterBuf`. Selecting `primary()` does not apply a gain map.
//! Borrow `ImageBuf` once outside loops: `as_view()` may allocate group descriptors;
//! `try_as_view()` reports descriptor allocation failure. Both borrow the pixels.
//!
//! ## Eager vs Lazy Contract
//!
//! `ImagePlan::convert` measures HDR peak automatically when the route needs it.
//! `lazy_convert(..., None)` means no resolved peak was supplied; it does not request
//! measurement. A one-pass source must supply the required resolved `Option<Nits>`.
//! `lazy_convert_with_peak` requires both `IntoStripSource` and `OpenStripSource`.
//! It opens a bounded 32-row cursor to inspect metadata, reads a measured pass only
//! when needed, then opens a fresh consuming cursor for output. Reopening starts at
//! the beginning, even after a resident cursor was partially consumed.
//!
//! `LazyConvert::pipe_into` fuses the final conversion into destination rows using
//! its conversion policy. `LazyReconstruct::pipe_into` and `LazyGainMap::pipe_into`
//! use `ConvertPolicy::lossless()`: the destination must match the emitted
//! `PixelFormat` and `HdrMetadata`. Chain `.lazy_convert(...)` to change channels or
//! metadata, or use `.collect_buf(None)` to allocate a matching output.
//!
//! | Stage | Pixel storage / copying |
//! |---|---|
//! | Packed identity `LazyConvert::next_strip` | Borrows original rows and pitch with finalized metadata |
//! | Nonidentity `LazyConvert::next_strip` | Reuses an output scratch strip |
//! | `LazyConvert::pipe_into` | Avoids that final output scratch; upstream scratch remains |
//! | One-pass `Windowed` / planar reconstruction / gain-map application | Owns retained input chunks / reuses bounded window or output scratch; no full-frame intermediate required |
//!
//! Planar reconstruction emits up to 16 core rows at once. Nearest-neighbor and
//! vertically full-resolution planes use no vertical halo; vertically subsampled
//! bilinear input retains clipped chroma context at real edges.
//!
//!
//! ## Which Entry Point Should I Use?
//!
//! - **Packed one-shot conversion (recommended):** [`ImagePlan::convert`],
//!   [`ImagePlan::convert_into`], [`ImagePlan::to_rgba8`], [`ImagePlan::to_rgb8_if_opaque`],
//!   [`ImagePlan::to_gray8_if_opaque`], [`ImagePlan::to_bgra8`] — or the matching method syntax
//!   via [`PixelConvertExt`] (`src.convert_to(...)`, `src.convert_into(&mut dst, ...)`,
//!   `src.to_rgba8()`, etc.). Works uniformly on [`PixelBuf`], [`PixelView`], and [`BandedBuf`]
//!   without `.as_view()`; numerical row execution is shared across carrier combinations.
//!   Defaults to [`PeakSource::Measured`] only when HDR tone mapping needs a peak; use
//!   `*_with_peak` for explicit [`PeakSource`].
//! - **Sample claims & checks:** [`PixelScanExt::measure_claims`] scans a buffer or view. The
//!   carrier's `attached_claims()` accessor reads the claims already attached to it.
//!   [`PixelScanExt::measure_and_attach_claims`] refreshes those claims in place;
//!   [`PixelScanExt::check_nominal_samples`] and [`PixelScanExt::check_samples`] locate
//!   out-of-bounds samples.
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
pub mod lazy;
pub mod measure;
pub use lazy::{IntoConvertError, LazyConvert, LazyConvertExt, LazyReconstruct};
#[cfg(feature = "gainmap")]
pub use lazy::{LazyGainMap, LazyImageExt};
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
pub use measure::{
    LightLevelHistogram, LightLevelMethod, measure_content_light_level,
    measure_content_light_level_with_pulse, measure_histogram, measure_histogram_with_pulse,
    measure_max_smoothed, measure_max_smoothed_with_pulse, measure_peak, measure_peak_with_pulse,
};
pub use negotiate::{FormatCost, LossKind, Negotiate, NegotiatedFormat};
pub use orient::{
    apply_orientation, apply_orientation_banded, apply_orientation_banded_into,
    apply_orientation_banded_into_with_pulse, apply_orientation_banded_with_pulse,
    apply_orientation_into, apply_orientation_into_with_pulse, apply_orientation_owned,
    apply_orientation_owned_with_pulse, apply_orientation_with_pulse, bake_orientation,
    bake_orientation_banded, bake_orientation_owned,
};
pub use output::{EncodeReady, OutputPlan, OutputSignaling, ResolvedSignaling};
pub use plan::{ImagePlan, PixelConvertExt, RowPlan};
pub use planar::{
    ChromaUpsample, PlanarConvertExt, PlanarReconstructionOptions, reconstruct_planar_f32,
    reconstruct_planar_f32_with_pulse, reconstruct_planar_into, reconstruct_planar_into_with_pulse,
    reconstruct_planar_to_buf, reconstruct_planar_to_buf_with_pulse,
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
