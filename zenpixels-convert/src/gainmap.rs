//! ISO 21496-1 / UltraHDR dual-layer gain-map reconstruction, resampling, orientation,
//! and extraction.
//!
//! Subsumes pure ISO 21496-1 pixel math in `no_std + alloc`, `#![forbid(unsafe_code)]`
//! with **0-bit `Accelerators::ALL == Accelerators::SCALAR` parity** and
//! O(width) streaming memory:
//!
//! - **Direction-complete ISO 21496-1:** exact `i128` rational headroom ordering supports
//!   both **Forward** (SDR base → HDR alternate, `H_alt > H_base`) and **Reverse** (HDR base →
//!   SDR alternate, `H_base > H_alt`) with signed weight, exact [`GainMapTarget::AlternateRendition`]
//!   / [`GainMapTarget::BaseRendition`] endpoints, and zero-weight identity bypass.
//! - **Multiple orientation models:**
//!   - O(1) EXIF passthrough metadata compose via [`ImageBuf::compose_orientation`] /
//!     [`ImageView::compose_orientation`] (zero pixel rebake, both layers kept aligned).
//!   - Whole-image apply policy [`GainMapOrientation`] (`Bake` to upright display pixels,
//!     `Passthrough` returning `(PixelBuf, Orientation)` with zero transpose via
//!     [`apply_gain_map_oriented`], or `RequireIdentity`).
//!   - Coordinated pixel-level dual-layer baking via [`bake_image_orientation`]
//!     and [`bake_image_orientation_after`] keeping `base` and `gain_map` strictly registered.
//! - **Separable resampling (`zenresize` center-sited math):** [`GainMapResample::Bilinear`],
//!   [`GainMapResample::Bicubic`], [`GainMapResample::Mitchell`], and [`GainMapResample::Nearest`],
//!   with cached horizontally-upsampled gain rows and 8-element padded scratch rows so SIMD
//!   kernels execute **pure SIMD-only loops** with zero scalar tails.
//!   The Shepard option provides the corner-registered sampling used by
//!   the libultrahdr CPU renderer. Bilinear remains the default.
//! - **Streaming row workers & extraction:** [`GainMapApplier`] for pull/streaming decode
//!   with fallible row providers, [`GainMapRowExtractor`] for fused row-level encode, and
//!   [`extract_gain_map_only`] supporting `Box` / `Bilinear` / `Point` downsampling,
//!   2-pass `content_fit`, 1-ch/3-ch, U8/U16/10-bit/12-bit maps, and optional [`how_far::Pulse`].

use alloc::{boxed::Box, vec::Vec};
use core::num::NonZeroU32;
use how_far::{Complete, PhaseSpec, Pulse, Stages, Total};
use whereat::At;
use zenpixels::{
    AlignedSamples, AlphaMode, BitPacking, ChannelOrder, ColorSpace, DiffuseWhite, GainMapChannels,
    GainMapColorSpace, GainMapComponent, GainMapDirection, GainMapMetadata, GainMapView,
    GridRegistration, HdrMetadata, ImageBuf, ImageSignalView, ImageView, Orientation, PixelBuf,
    PixelFormat, PixelSink, PixelSource, PixelView, Primaries, SampleClaims, SampleLayout,
    SampleType, SignalRange, SignedFraction, Transfer, UnsignedFraction,
};

use crate::accelerators::{self, Accelerators};
use crate::error::{ConvertError, err_at};
use crate::gainmap_simd::{
    MAX_LOG2_GAIN, blend_rows_2_scalar, blend_rows_4_scalar, combine_linear_f32_scalar,
    decode_gain_1ch_scalar, exp2_gain_scalar,
};
use crate::orient;
use crate::plan::RowPlan;
use crate::policy::{AlphaPolicy, ConvertPolicy};
use crate::pulse::{check_pulse, is_stop_at, live_pulse, step_pulse};

mod shepard;
use shepard::Shepard;

/// Minimum log₂ span (`1/16` stop) enforced by content-fitted extraction grids so uniform
/// images never degenerate to a zero-width quantization range.
pub const CONTENT_FIT_MIN_SPAN_STOPS: f32 = 1.0 / 16.0;

/// Maximum resampling kernel taps allowed in [`GainMapApplier`] (covers unlimited upscaling
/// and up to 32× Bilinear / 16× Bicubic gain-map downscaling while preventing cache DoS).
const MAX_APPLY_RESAMPLE_TAPS: usize = 64;

/// Maximum resampling kernel taps allowed in [`extract_gain_map_only`] (`GainMapDownsample::Bilinear`,
/// covering every valid `scale_factor: u8` `1..=255`).
const MAX_EXTRACT_RESAMPLE_TAPS: usize = 512;

const INV_255: f32 = 1.0 / 255.0;

// ---------------------------------------------------------------------------
// Public math, target, orientation & boost helpers
// ---------------------------------------------------------------------------

/// Target display headroom or explicit rendition endpoint for ISO 21496-1 reconstruction.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum GainMapTarget {
    /// Target display HDR headroom in log₂ stops (`0.0` = SDR, `2.0` = 4× HDR, `2.32` ≈ 5×).
    HeadroomStops(f32),
    /// Exact full alternate rendition (`signed_weight = +1.0` for Forward, `-1.0` for Reverse),
    /// immune to floating-point rounding of `metadata.alternate_hdr_headroom()`.
    AlternateRendition,
    /// Exact base rendition (`signed_weight = 0.0` identity bypass, skipping gain-map sampling
    /// and additive offsets completely).
    BaseRendition,
}

impl GainMapTarget {
    /// Compute the signed application weight for this target.
    ///
    /// Exact rendition endpoints retain weights of zero (base) and ±1 (alternate).
    /// Returns `None` when the metadata does not establish a gain-map direction
    /// or the requested headroom is non-finite.
    #[inline]
    #[must_use]
    pub fn signed_weight(self, metadata: &GainMapMetadata) -> Option<f32> {
        match self {
            Self::HeadroomStops(stops) => signed_weight(metadata, stops),
            Self::BaseRendition => {
                metadata.direction()?;
                Some(0.0)
            }
            Self::AlternateRendition => Some(match metadata.direction()? {
                GainMapDirection::Forward => 1.0,
                GainMapDirection::Reverse => -1.0,
            }),
        }
    }
}

/// Policy controlling how pending EXIF [`Orientation`] on a [`ImageBuf`] /
/// [`ImageView`] is handled during whole-image gain-map reconstruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GainMapOrientation {
    /// Reconstruct in stored-frame coordinates (preserving exact subsampled gain-map alignment),
    /// then physically apply `dual.orientation()` so the returned pixels are display-oriented
    /// (`Orientation::Identity`). Default.
    #[default]
    Bake,
    /// Reconstruct in stored-frame coordinates with **zero pixel transpose cost**, returning
    /// the pending `dual.orientation()` alongside the buffer via [`apply_gain_map_oriented`]
    /// for EXIF passthrough or GPU UV orientation.
    Passthrough,
    /// Refuse inputs whose pending orientation is not [`Orientation::Identity`]
    /// (`ConvertError::UnsupportedRoute`).
    RequireIdentity,
}

/// Convert a linear display boost ratio (e.g. `1.0` = SDR, `4.0` = 4× HDR) into
/// ISO 21496-1 log₂ headroom stops (`0.0` for `<= 1.0` or non-finite).
#[inline]
#[must_use]
pub fn display_boost_to_headroom_stops(display_boost: f32) -> f32 {
    if !display_boost.is_finite() || display_boost <= 1.0 {
        0.0
    } else {
        libm::log2f(display_boost)
    }
}

/// Full-reconstruction display headroom in log₂ stops (`metadata.alternate_hdr_headroom()`).
///
/// Note: for guaranteed exact full alternate reconstruction (`|weight| == 1.0`) even when
/// `alternate_hdr_headroom` is not exactly representable in `f32`, prefer
/// [`GainMapApplyConfig::alternate_rendition`] / [`GainMapTarget::AlternateRendition`].
#[inline]
#[must_use]
pub fn full_reconstruction_headroom_stops(metadata: &GainMapMetadata) -> f32 {
    metadata.alternate_hdr_headroom().to_f32()
}

/// Compute the ISO 21496-1 signed application weight for `display_headroom_stops` using
/// exact `i128` rational cross-products (never divides by zero or yields `NaN` on close
/// valid rationals):
///
/// - Returns `None` if `display_headroom_stops` is non-finite or `H_base == H_alt`.
/// - Returns `0.0` at or beyond the base endpoint (`amount == 0.0`), signaling exact
///   base-rendition identity bypass.
/// - Returns `sign(H_alt - H_base) * clamp((H - H_base) / (H_alt - H_base), 0, 1)`
///   (`+amount` for Forward SDR→HDR, `-amount` for Reverse HDR→SDR).
#[inline]
#[must_use]
pub fn signed_weight(metadata: &GainMapMetadata, display_headroom_stops: f32) -> Option<f32> {
    if !display_headroom_stops.is_finite() {
        return None;
    }
    let direction = metadata.direction()?;
    let base = metadata.base_hdr_headroom();
    let alternate = metadata.alternate_hdr_headroom();
    let hb_n = i128::from(base.numerator);
    let hb_d = i128::from(base.denominator.get());
    let ha_n = i128::from(alternate.numerator);
    let ha_d = i128::from(alternate.denominator.get());

    // Exact non-zero numerator of (H_alt - H_base) * (hb_d * ha_d):
    //   (H - hb_n/hb_d) / (ha_n/ha_d - hb_n/hb_d)
    // = ((H * hb_d - hb_n) * ha_d) / (ha_n * hb_d - hb_n * ha_d)
    let span_num = ha_n * hb_d - hb_n * ha_d;
    if span_num == 0 {
        return None;
    }
    // Keep the distance when the unconstrained product would round to hb_n.
    let display = f64::from(display_headroom_stops);
    let denominator = hb_d as f64;
    let neg_numerator = -(hb_n as f64);
    // Reuse the platform's fused operation in std builds.
    #[cfg(feature = "std")]
    let distance = display.mul_add(denominator, neg_numerator);
    #[cfg(not(feature = "std"))]
    let distance = libm::fma(display, denominator, neg_numerator);
    let num = distance * ha_d as f64;
    let amount = (num / (span_num as f64)).clamp(0.0, 1.0) as f32;
    if amount == 0.0 {
        return Some(0.0);
    }
    Some(match direction {
        GainMapDirection::Forward => amount,
        GainMapDirection::Reverse => -amount,
    })
}

/// Compute a target's signed application weight. See [`GainMapTarget::signed_weight`].
#[inline]
#[must_use]
pub fn signed_weight_for_target(metadata: &GainMapMetadata, target: GainMapTarget) -> Option<f32> {
    target.signed_weight(metadata)
}

// ---------------------------------------------------------------------------
// Exact rational encoding helpers (dynamic denominator, zero silent clamp)
// ---------------------------------------------------------------------------

#[inline(never)]
fn signed_fraction_from_f32(v: f32) -> SignedFraction {
    let v = if v.is_finite() { v } else { 0.0 };
    if v == 0.0 {
        return SignedFraction::ZERO;
    }
    let vf = f64::from(v);
    for den in [1u32, 2, 4, 8, 16, 32, 64, 128, 256, 1024] {
        let scaled = vf * f64::from(den);
        let rounded = libm::round(scaled);
        if (scaled - rounded).abs() <= 1e-7
            && rounded >= f64::from(i32::MIN)
            && rounded <= f64::from(i32::MAX)
        {
            return SignedFraction::new(rounded as i32, NonZeroU32::new(den).unwrap());
        }
    }
    for den in [1_000_000u32, 100_000, 10_000, 1_000, 100, 10, 1] {
        let max_abs = (i32::MAX as f64) / f64::from(den);
        if vf.abs() <= max_abs || den == 1 {
            let clamped = vf.clamp(-max_abs, max_abs);
            return SignedFraction::new(
                libm::round(clamped * f64::from(den)) as i32,
                NonZeroU32::new(den).unwrap(),
            );
        }
    }
    SignedFraction::ZERO
}

#[inline(never)]
fn unsigned_fraction_from_f32(v: f32) -> UnsignedFraction {
    let v = if v.is_finite() && v > 0.0 { v } else { 0.0 };
    if v == 0.0 {
        return UnsignedFraction::ZERO;
    }
    let vf = f64::from(v);
    for den in [1u32, 2, 4, 8, 16, 32, 64, 128, 256, 1024] {
        let scaled = vf * f64::from(den);
        let rounded = libm::round(scaled);
        if (scaled - rounded).abs() <= 1e-7 && rounded >= 0.0 && rounded <= f64::from(u32::MAX) {
            return UnsignedFraction::new(rounded as u32, NonZeroU32::new(den).unwrap());
        }
    }
    for den in [1_000_000u32, 100_000, 10_000, 1_000, 100, 10, 1] {
        let max_val = (u32::MAX as f64) / f64::from(den);
        if vf <= max_val || den == 1 {
            let clamped = vf.clamp(0.0, max_val);
            return UnsignedFraction::new(
                libm::round(clamped * f64::from(den)) as u32,
                NonZeroU32::new(den).unwrap(),
            );
        }
    }
    UnsignedFraction::ZERO
}

#[inline(never)]
fn alloc_f32(n: usize) -> Result<Vec<f32>, At<ConvertError>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| err_at(ConvertError::AllocationFailed))?;
    v.resize(n, 0.0f32);
    Ok(v)
}

#[inline]
fn color_alpha_mode(color: &ColorSpace) -> AlphaMode {
    match *color {
        ColorSpace::Rgb { alpha, .. }
        | ColorSpace::RgbCustom { alpha, .. }
        | ColorSpace::Gray { alpha, .. }
        | ColorSpace::Icc { alpha, .. } => alpha,
        _ => AlphaMode::None,
    }
}

#[inline]
fn is_valid_gain_map_order(order: ChannelOrder) -> bool {
    matches!(
        order,
        ChannelOrder::Gray
            | ChannelOrder::Rgb
            | ChannelOrder::Generic(1)
            | ChannelOrder::Generic(3)
    )
}

// ---------------------------------------------------------------------------
// Separable 1D resampling weight table (zenresize pixel-center siting)
// ---------------------------------------------------------------------------

/// Resampling filter used when the gain map resolution differs from the base image.
///
/// Resampling is performed on **encoded gain-map samples `[0, 1]`** before applying
/// `gamma` and `exp2`. Bilinear remains the default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GainMapResample {
    /// Nearest-neighbor (1-tap box). Fastest; useful for preview/diagnostics or 1:1 maps.
    Nearest,
    /// Separable bilinear / triangle filter (2-tap upsample). ISO 21496-1 & Android Ultra HDR
    /// baseline; zero overshoot.
    #[default]
    Bilinear,
    /// Separable Catmull-Rom bicubic spline (`B=0, C=0.5`, 4-tap upsample, clamped to `[0, 1]`).
    /// Sharper transition edges on subsampled gain maps.
    Bicubic,
    /// Separable Mitchell-Netravali cubic (`B=1/3, C=1/3`, 4-tap upsample, clamped to `[0, 1]`).
    /// Balanced sharpness with minimal ringing (~1.3% negative lobe vs ~6.5% for Catmull-Rom).
    Mitchell,
    /// Four-neighbour inverse-distance filtering with corner registration, as used
    /// by the libultrahdr CPU decoder for matching-aspect maps. Each axis is scaled
    /// independently. Samples are blended before gain decoding.
    Shepard,
}

#[inline]
fn eval_cubic(x: f64, b: f64, c: f64) -> f64 {
    let ax = if x < 0.0 { -x } else { x };
    if ax < 1.0 {
        let p3 = (12.0 - 9.0 * b - 6.0 * c) / 6.0;
        let p2 = (-18.0 + 12.0 * b + 6.0 * c) / 6.0;
        let p0 = (6.0 - 2.0 * b) / 6.0;
        (p3 * ax + p2) * ax * ax + p0
    } else if ax < 2.0 {
        let q3 = (-b - 6.0 * c) / 6.0;
        let q2 = (6.0 * b + 30.0 * c) / 6.0;
        let q1 = (-12.0 * b - 48.0 * c) / 6.0;
        let q0 = (8.0 * b + 24.0 * c) / 6.0;
        ((q3 * ax + q2) * ax + q1) * ax + q0
    } else {
        0.0
    }
}

#[inline]
fn eval_resample_kernel(mode: GainMapResample, x: f64) -> f64 {
    match mode {
        GainMapResample::Shepard => unreachable!("Shepard uses a two-dimensional kernel"),
        GainMapResample::Nearest => {
            let ax = if x < 0.0 { -x } else { x };
            if ax <= 0.5 { 1.0 } else { 0.0 }
        }
        GainMapResample::Bilinear => {
            let ax = if x < 0.0 { -x } else { x };
            if ax < 1.0 { 1.0 - ax } else { 0.0 }
        }
        GainMapResample::Bicubic => eval_cubic(x, 0.0, 0.5),
        GainMapResample::Mitchell => eval_cubic(x, 1.0 / 3.0, 1.0 / 3.0),
    }
}

/// Precomputed 1D separable resampling weights using `zenresize` pixel-center siting:
/// `center = (out + 0.5) / scale - 0.5`, edge-clamped before kernel evaluation and
/// normalized to exact unit sum. Single flat `weights_flat` allocation (zero `Vec<Vec<_>>`).
#[derive(Clone, Debug)]
struct AxisWeights {
    left: Vec<u32>,
    tap_counts: Vec<u16>,
    weights_flat: Vec<f32>,
    weights_stride: usize,
    max_taps: usize,
}

/// Compute exact trimmed nonzero resampling taps for a single output coordinate `o` on stack
/// (`0` heap allocations). Only rejects with `UnsupportedRoute` if the **actual** trimmed nonzero
/// tap count exceeds `max_allowed_taps` (fixes B30: 128→4 bilinear has 64 actual taps and succeeds!).
#[inline]
fn compute_axis_taps_stack(
    in_size: u32,
    out_size: u32,
    mode: GainMapResample,
    o: u32,
    max_allowed_taps: usize,
    out_weights: &mut [f32; MAX_APPLY_RESAMPLE_TAPS],
) -> Result<(u32, usize), ConvertError> {
    const WEIGHT_EPS: f64 = 2e-8;
    if in_size == 0 || out_size == 0 {
        return Err(ConvertError::DimensionMismatch);
    }
    let max_in = i64::from(in_size - 1);
    if mode == GainMapResample::Nearest {
        let ratio = f64::from(in_size) / f64::from(out_size);
        let idx = (libm::floor((f64::from(o) + 0.5) * ratio) as i64).clamp(0, max_in) as u32;
        out_weights[0] = 1.0;
        return Ok((idx, 1));
    }

    let scale = f64::from(out_size) / f64::from(in_size);
    let downscale = scale.min(1.0);
    let base_win = match mode {
        GainMapResample::Bilinear => 1.0,
        GainMapResample::Bicubic | GainMapResample::Mitchell => 2.0,
        GainMapResample::Nearest => 0.5,
        GainMapResample::Shepard => return Err(ConvertError::UnsupportedRoute),
    };
    let eff_window = base_win / downscale;
    // Fast conservative reject only when even the strict interior support exceeds budget.
    if (2.0 * eff_window) > (max_allowed_taps as f64) + 2.0
        && u64::from(in_size) > max_allowed_taps as u64
    {
        return Err(ConvertError::UnsupportedRoute);
    }

    let center = (f64::from(o) + 0.5) / scale - 0.5;
    let lp = (libm::ceil(center - eff_window - 1e-4) as i64).max(0);
    let rp = (libm::floor(center + eff_window + 1e-4) as i64).min(max_in);

    // Collect nonzero weights on stack, trimming leading/trailing exact zeros before checking count.
    let mut tmp = [0.0f64; MAX_APPLY_RESAMPLE_TAPS + 6];
    let mut len = 0usize;
    let mut total = 0.0f64;
    let mut trimmed_left = lp.min(max_in) as u32;
    let mut seen_nonzero = false;

    if lp <= rp {
        let mut inp = lp;
        while inp <= rp {
            let x = downscale * ((inp as f64) - center);
            let mut w = eval_resample_kernel(mode, x);
            if w.abs() <= WEIGHT_EPS {
                w = 0.0;
            }
            if !seen_nonzero {
                if w == 0.0 {
                    trimmed_left += 1;
                    inp += 1;
                    continue;
                }
                seen_nonzero = true;
            }
            if len >= tmp.len() {
                return Err(ConvertError::UnsupportedRoute);
            }
            tmp[len] = w;
            len += 1;
            total += w;
            inp += 1;
        }
        while len > 0 && tmp[len - 1] == 0.0 {
            len -= 1;
        }
        if total != 0.0 && len > 0 {
            let inv = 1.0 / total;
            for w in &mut tmp[..len] {
                *w *= inv;
            }
        } else {
            len = 0;
        }
    }

    if len == 0 {
        let nearest = (libm::round(center) as i64).clamp(0, max_in) as u32;
        out_weights[0] = 1.0;
        return Ok((nearest, 1));
    }
    if len > max_allowed_taps {
        return Err(ConvertError::UnsupportedRoute);
    }
    let mut sum = 0.0f32;
    for j in 0..len {
        let wf = tmp[j] as f32;
        out_weights[j] = wf;
        sum += wf;
    }
    if sum != 0.0 {
        let inv = 1.0f32 / sum;
        for v in &mut out_weights[..len] {
            *v *= inv;
        }
    }
    Ok((trimmed_left, len))
}

/// Probe exact maximum vertical tap count across `0..out_size` in **O(1) stack memory**
/// (zero heap allocation, independent of image height — B30).
fn probe_max_axis_taps(
    in_size: u32,
    out_size: u32,
    mode: GainMapResample,
    max_allowed_taps: usize,
) -> Result<usize, ConvertError> {
    if in_size == 0 || out_size == 0 {
        return Err(ConvertError::DimensionMismatch);
    }
    if mode == GainMapResample::Nearest {
        return Ok(1);
    }
    let mut ws = [0.0f32; MAX_APPLY_RESAMPLE_TAPS];
    let mut max_taps = 1usize;
    for o in 0..out_size {
        let (_, count) =
            compute_axis_taps_stack(in_size, out_size, mode, o, max_allowed_taps, &mut ws)?;
        max_taps = max_taps.max(count);
    }
    Ok(max_taps)
}

impl AxisWeights {
    #[inline(never)]
    fn try_new(
        in_size: u32,
        out_size: u32,
        mode: GainMapResample,
        max_allowed_taps: usize,
    ) -> Result<Self, ConvertError> {
        if in_size == 0 || out_size == 0 {
            return Err(ConvertError::DimensionMismatch);
        }
        let out_n = out_size as usize;

        let mut left = Vec::new();
        left.try_reserve_exact(out_n)
            .map_err(|_| ConvertError::AllocationFailed)?;

        if mode == GainMapResample::Nearest {
            let ratio = f64::from(in_size) / f64::from(out_size);
            let max_in = i64::from(in_size - 1);
            for o in 0..out_size {
                let idx =
                    (libm::floor((f64::from(o) + 0.5) * ratio) as i64).clamp(0, max_in) as u32;
                left.push(idx);
            }
            return Ok(Self {
                left,
                tap_counts: Vec::new(),
                weights_flat: Vec::new(),
                weights_stride: 1,
                max_taps: 1,
            });
        }

        // First pass (zero heap alloc): measure exact max_taps and reject only if actual > max_allowed_taps!
        let max_taps = probe_max_axis_taps(in_size, out_size, mode, max_allowed_taps)?;
        let weights_stride = max_taps.max(1);

        let mut tap_counts = Vec::new();
        tap_counts
            .try_reserve_exact(out_n)
            .map_err(|_| ConvertError::AllocationFailed)?;
        let flat_len = out_n
            .checked_mul(weights_stride)
            .ok_or(ConvertError::AllocationFailed)?;
        let mut weights_flat = Vec::new();
        weights_flat
            .try_reserve_exact(flat_len)
            .map_err(|_| ConvertError::AllocationFailed)?;
        weights_flat.resize(flat_len, 0.0f32);

        let mut ws = [0.0f32; MAX_APPLY_RESAMPLE_TAPS];
        for o in 0..out_size {
            let (l, count) =
                compute_axis_taps_stack(in_size, out_size, mode, o, max_allowed_taps, &mut ws)?;
            left.push(l);
            tap_counts.push(count as u16);
            let off = (o as usize) * weights_stride;
            weights_flat[off..off + count].copy_from_slice(&ws[..count]);
        }

        Ok(Self {
            left,
            tap_counts,
            weights_flat,
            weights_stride,
            max_taps,
        })
    }

    #[inline(always)]
    fn taps(&self, out_idx: usize) -> (u32, &[f32]) {
        if self.tap_counts.is_empty() {
            static ONE: [f32; 1] = [1.0];
            return (self.left[out_idx], &ONE);
        }
        let count = usize::from(self.tap_counts[out_idx]);
        let off = out_idx * self.weights_stride;
        (self.left[out_idx], &self.weights_flat[off..off + count])
    }
}

// ---------------------------------------------------------------------------
// Apply configuration & streaming GainMapApplier
// ---------------------------------------------------------------------------

/// Configuration for ISO 21496-1 gain-map reconstruction via [`GainMapApplier`],
/// [`apply_gain_map_oriented`], or [`apply_gain_map_with`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GainMapApplyConfig {
    /// Target display HDR headroom in log₂ stops or explicit rendition endpoint.
    pub target: GainMapTarget,
    /// Resampling kernel used when gain-map dimensions differ from base dimensions.
    pub resample: GainMapResample,
    /// Pending EXIF orientation policy (`Bake`, `Passthrough`, or `RequireIdentity`).
    pub orientation: GainMapOrientation,
    /// Conversion policy controlling SIMD [`Accelerators`], `diffuse_white`, and CMS backends.
    ///
    /// Defaults to [`ConvertPolicy::working_linear`] (`accelerators: None`, respecting the
    /// process-wide `accel::enable*` registry or scalar fallback for dead-stripping); override
    /// via [`with_policy`](Self::with_policy) (e.g. `Accelerators::ALL.with_gainmap()` or
    /// `Accelerators::WEB_SDR.with_gainmap()`).
    pub policy: ConvertPolicy,
    /// Optional target output [`PixelFormat`].
    ///
    /// - `None`: outputs relative-linear `RGBF32` (or `RGBAF32` when base has alpha) in the
    ///   resolved gain-map application primaries.
    /// - `Some(spec)`: fuses conversion directly to `spec` (e.g. `RGBAF16`, `RGB16` PQ,
    ///   `RGB16` HLG, `RGBA8` sRGB, `DisplayP3`) in O(width) row memory with zero full-frame
    ///   intermediate buffer.
    pub destination_format: Option<PixelFormat>,
}

impl GainMapApplyConfig {
    /// Create a default configuration for `display_headroom_stops` (log₂ stops, e.g. `2.0` = 4× display boost).
    #[inline(always)]
    #[must_use]
    pub fn from_headroom_stops(display_headroom_stops: f32) -> Self {
        Self::with_target_default(GainMapTarget::HeadroomStops(display_headroom_stops))
    }

    /// Create a configuration from a **linear** display boost multiplier (e.g. `4.0` → `2.0` stops).
    #[inline(always)]
    #[must_use]
    pub fn from_display_boost_linear(display_boost: f32) -> Self {
        Self::from_headroom_stops(display_boost_to_headroom_stops(display_boost))
    }

    /// Create a configuration targeting exact full alternate reconstruction (`|weight| == 1.0`).
    #[inline(always)]
    #[must_use]
    pub fn alternate_rendition() -> Self {
        Self::with_target_default(GainMapTarget::AlternateRendition)
    }

    /// Create a configuration targeting exact base rendition bypass (`weight == 0.0`).
    #[inline(always)]
    #[must_use]
    pub fn base_rendition() -> Self {
        Self::with_target_default(GainMapTarget::BaseRendition)
    }

    #[inline(always)]
    fn with_target_default(target: GainMapTarget) -> Self {
        Self {
            target,
            resample: GainMapResample::Bilinear,
            orientation: GainMapOrientation::Bake,
            policy: ConvertPolicy::working_linear(),
            destination_format: None,
        }
    }

    /// Replace the target headroom / rendition endpoint.
    #[inline(always)]
    #[must_use]
    pub fn with_target(mut self, target: GainMapTarget) -> Self {
        self.target = target;
        self
    }

    /// Select the gain-map resampling filter (`Bilinear`, `Bicubic`, `Mitchell`, `Nearest`).
    #[inline(always)]
    #[must_use]
    pub fn with_resample(mut self, resample: GainMapResample) -> Self {
        self.resample = resample;
        self
    }

    /// Select how pending EXIF orientation on [`ImageBuf`] / [`ImageView`] is handled.
    #[inline(always)]
    #[must_use]
    pub fn with_orientation(mut self, orientation: GainMapOrientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Set the conversion policy (accelerators, `diffuse_white`, CMS backend, HLG rendering).
    #[inline(always)]
    #[must_use]
    pub fn with_policy(mut self, policy: ConvertPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Fuse row conversion straight into `destination_format` (e.g. `RGBAF16`, `RGB16` PQ, `RGBA8` sRGB).
    #[inline(always)]
    #[must_use]
    pub fn with_destination_format(mut self, destination_format: PixelFormat) -> Self {
        self.destination_format = Some(destination_format);
        self
    }
}

type GainRowProvider<'a, 'f> = dyn FnMut(u32) -> Result<&'a [u8], At<ConvertError>> + 'f;
type ResampleRow = for<'a, 'f> fn(
    &mut GainMapApplier,
    u32,
    &mut GainRowProvider<'a, 'f>,
) -> Result<(), At<ConvertError>>;

#[derive(Default)]
struct ResamplePlan {
    shepard: Option<Shepard>,
    horizontal: Option<AxisWeights>,
    cache_slots: usize,
}

type PrepareResample =
    fn([u32; 2], [u32; 2], GainMapResample, bool) -> Result<ResamplePlan, At<ConvertError>>;

fn prepare_shepard(
    [base_w, base_h]: [u32; 2],
    [gm_w, gm_h]: [u32; 2],
    _: GainMapResample,
    _: bool,
) -> Result<ResamplePlan, At<ConvertError>> {
    Ok(ResamplePlan {
        shepard: Some(Shepard::new(base_w, base_h, gm_w, gm_h)?),
        horizontal: None,
        cache_slots: 2,
    })
}

fn prepare_separable(
    [base_w, base_h]: [u32; 2],
    [gm_w, gm_h]: [u32; 2],
    mode: GainMapResample,
    use_u8_lut: bool,
) -> Result<ResamplePlan, At<ConvertError>> {
    let horizontal =
        AxisWeights::try_new(gm_w, base_w, mode, MAX_APPLY_RESAMPLE_TAPS).map_err(err_at)?;
    let cache_slots = if use_u8_lut {
        0
    } else {
        probe_max_axis_taps(gm_h, base_h, mode, MAX_APPLY_RESAMPLE_TAPS)
            .map_err(err_at)?
            .max(1)
    };
    Ok(ResamplePlan {
        shepard: None,
        horizontal: Some(horizontal),
        cache_slots,
    })
}

/// Reusable, O(width)-memory, row-streaming ISO 21496-1 gain-map reconstructor.
///
/// Operates in stored-frame coordinates (`base_w × base_h`) and exposes [`pending_orientation`](Self::pending_orientation)
/// so streaming callers can pass pending EXIF orientation through or bake it after decode.
/// All internal scratch rows are padded to a multiple of 8 (`w_pad`), allowing SIMD vertical
/// blend, `exp2` gain decode, and linear RGB(A) combine kernels to run **pure SIMD-only loops**.
#[derive(Clone, Debug)]
pub struct GainMapApplier {
    base_spec: PixelFormat,
    base_w: u32,
    base_h: u32,
    w_pad: usize,
    base_row_bytes: usize,
    gm_w: u32,
    gm_h: u32,
    gm_spec: PixelFormat,
    gm_row_bytes: usize,
    gm_ch: usize,
    gm_max: [f32; 3],
    has_alpha: bool,
    destination_format: PixelFormat,
    dst_row_bytes: usize,
    orientation: Orientation,
    accel: Accelerators,

    signed_weight: f32,
    is_zero_weight: bool,
    same_size: bool,
    resample: GainMapResample,
    resample_row: ResampleRow,
    shared_meta: bool,

    base_w_g: [f32; 3],
    slope_w_g: [f32; 3],
    inv_gamma: [f32; 3],
    k_base: [f32; 3],
    k_alt: [f32; 3],

    /// Exact 256-entry gain LUT used when gain map is full-packing U8 and 1:1 or `Nearest`.
    u8_gain_lut: Option<Box<[[f32; 256]; 3]>>,

    base_to_app: RowPlan,
    app_to_dst: Option<RowPlan>,
    zero_weight_direct: Option<RowPlan>,

    h_weights: Option<AxisWeights>,
    shepard: Option<Shepard>,
    /// Cached gain-map row index per slot (`u32::MAX` = empty/invalid).
    cache_gm_y: Vec<u32>,
    /// Flat cache storage: `[slot * gm_ch * w_pad + c * w_pad .. +w_pad]`, lanes `w..w_pad` zeroed.
    cache_planes: Vec<f32>,
    cache_cursor: usize,
    v_slot_indices: Vec<usize>,

    // Flat O(w_pad) row scratch buffers (all multiples of 8 elements)
    base_lin_row: Vec<f32>,
    out_lin_row: Vec<f32>,
    gm_decode_scratch: Vec<f32>,
    /// Flat vertically-blended gain samples: `[c * w_pad .. (c + 1) * w_pad]`.
    v_blend: Vec<f32>,
    /// Padded scratch for SIMD `gamma_pow` when `inv_gamma != 1.0` (`0` bytes when `gamma == 1.0`).
    gamma_tmp: Vec<f32>,
    /// Flat linear gain multipliers: `[c * w_pad .. (c + 1) * w_pad]`.
    gains: Vec<f32>,
}

#[inline(never)]
fn build_u8_gain_lut(
    base_w_g: [f32; 3],
    slope_w_g: [f32; 3],
    inv_gamma: [f32; 3],
) -> Result<Box<[[f32; 256]; 3]>, At<ConvertError>> {
    let mut lut = bytemuck::allocation::try_zeroed_box::<[[f32; 256]; 3]>()
        .map_err(|_| err_at(ConvertError::AllocationFailed))?;
    for c in 0..3 {
        let unit_gamma = (inv_gamma[c] - 1.0).abs() < 1e-7;
        for (i, slot) in lut[c].iter_mut().enumerate() {
            let s = f32::from(i as u8) * INV_255;
            let g = if unit_gamma || i == 0 || i == 255 {
                s
            } else {
                libm::powf(s, inv_gamma[c])
            };
            let lg = base_w_g[c] + slope_w_g[c] * g;
            *slot = exp2_gain_scalar(lg);
        }
    }
    Ok(lut)
}

#[cold]
#[inline(never)]
fn decode_gain_gamma_scalar(
    samples: &[f32],
    w: usize,
    inv_gamma: f32,
    base_w: f32,
    slope_w: f32,
    out_gains: &mut [f32],
) {
    for i in 0..w {
        let raw = samples[i];
        let s = if raw > 0.0 {
            if raw < 1.0 { raw } else { 1.0 }
        } else {
            0.0
        };
        let g = if s == 0.0 || s == 1.0 {
            s
        } else {
            libm::powf(s, inv_gamma)
        };
        out_gains[i] = exp2_gain_scalar(base_w + slope_w * g);
    }
}

#[cold]
#[inline(never)]
fn blend_rows_general(
    cache_planes: &[f32],
    slot_stride: usize,
    ch_off: usize,
    slots: &[usize],
    ws: &[f32],
    w: usize,
    dst: &mut [f32],
) {
    dst[..w].fill(0.0);
    for (t, &wt) in ws.iter().enumerate() {
        let base = slots[t] * slot_stride + ch_off;
        let sr = &cache_planes[base..base + w];
        for (o, &v) in dst[..w].iter_mut().zip(sr.iter()) {
            *o += v * wt;
        }
    }
    for o in &mut dst[..w] {
        *o = if *o > 0.0 {
            if *o < 1.0 { *o } else { 1.0 }
        } else {
            0.0
        };
    }
}

struct ApplierScratch {
    cache_gm_y: Vec<u32>,
    cache_planes: Vec<f32>,
    v_slot_indices: Vec<usize>,
    base_lin_row: Vec<f32>,
    out_lin_row: Vec<f32>,
    gm_decode_scratch: Vec<f32>,
    v_blend: Vec<f32>,
    gains: Vec<f32>,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn alloc_applier_scratch(
    w_pad: usize,
    ch: usize,
    gm_w: usize,
    gm_ch: usize,
    gains_ch: usize,
    cache_slots: usize,
    cache_width: usize,
    need_base_lin: bool,
    need_out_lin: bool,
    need_gm_decode: bool,
    need_v_blend: bool,
    need_gains: bool,
) -> Result<ApplierScratch, At<ConvertError>> {
    let row_floats_pad = w_pad
        .checked_mul(ch)
        .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
    let base_lin_row = if need_base_lin {
        alloc_f32(row_floats_pad)?
    } else {
        Vec::new()
    };
    let out_lin_row = if need_out_lin {
        alloc_f32(row_floats_pad)?
    } else {
        Vec::new()
    };
    let gm_decode_scratch = if need_gm_decode {
        let len = gm_w
            .checked_mul(gm_ch)
            .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
        alloc_f32(len)?
    } else {
        Vec::new()
    };

    let mut cache_gm_y = Vec::new();
    let mut cache_planes = Vec::new();
    let mut v_slot_indices = Vec::new();
    if cache_slots > 0 {
        let total = cache_slots
            .checked_mul(gm_ch)
            .and_then(|v| v.checked_mul(cache_width))
            .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
        cache_gm_y
            .try_reserve_exact(cache_slots)
            .map_err(|_| err_at(ConvertError::AllocationFailed))?;
        cache_gm_y.resize(cache_slots, u32::MAX);
        cache_planes = alloc_f32(total)?;
        v_slot_indices
            .try_reserve_exact(cache_slots)
            .map_err(|_| err_at(ConvertError::AllocationFailed))?;
        v_slot_indices.resize(cache_slots, 0);
    }

    let v_blend = if need_v_blend {
        let len = gm_ch
            .checked_mul(w_pad)
            .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
        alloc_f32(len)?
    } else {
        Vec::new()
    };
    let gains = if need_gains {
        let len = gains_ch
            .checked_mul(w_pad)
            .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
        alloc_f32(len)?
    } else {
        Vec::new()
    };

    Ok(ApplierScratch {
        cache_gm_y,
        cache_planes,
        v_slot_indices,
        base_lin_row,
        out_lin_row,
        gm_decode_scratch,
        v_blend,
        gains,
    })
}

/// Layer format and stored pixel dimensions passed to [`GainMapApplier::new`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct GainMapLayer {
    /// Pixel format of this layer (`layout` + `color`).
    pub format: PixelFormat,
    /// Layer width in pixels.
    pub width: u32,
    /// Layer height in rows.
    pub height: u32,
}

impl GainMapLayer {
    /// Construct a layer descriptor from `(format, width, height)`.
    #[inline]
    #[must_use]
    pub const fn new(format: PixelFormat, width: u32, height: u32) -> Self {
        Self {
            format,
            width,
            height,
        }
    }
}

impl GainMapApplier {
    /// Construct a streaming applier directly from a validated [`ImageView`].
    ///
    /// Rejects non-`Identity` orientation when `config.orientation == GainMapOrientation::RequireIdentity`.
    pub fn for_view(
        dual: &ImageView<'_>,
        config: &GainMapApplyConfig,
    ) -> Result<Self, At<ConvertError>> {
        if config.orientation == GainMapOrientation::RequireIdentity
            && dual.orientation() != Orientation::Identity
        {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let base = dual.primary();
        let (map, metadata, alt) = image_gain_map(dual)?;
        let mut applier = Self::new(
            GainMapLayer::new(
                crate::raster_rows::raster_format(&base)?,
                base.width(),
                base.height(),
            ),
            GainMapLayer::new(
                crate::raster_rows::raster_format(&map)?,
                map.width(),
                map.height(),
            ),
            metadata,
            alt.as_ref(),
            config,
        )?;
        applier.orientation = dual.orientation();
        Ok(applier)
    }

    /// Construct a streaming applier directly from a static zero-`Vec` [`GainMapView`].
    pub fn for_gain_map_view(
        dual: &GainMapView<'_>,
        config: &GainMapApplyConfig,
    ) -> Result<Self, At<ConvertError>> {
        if config.orientation == GainMapOrientation::RequireIdentity
            && dual.orientation() != Orientation::Identity
        {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let base = dual.base();
        let map = dual.gain_map();
        check_registration(base.size(), map.size(), dual.registration())?;
        let mut applier = Self::new(
            GainMapLayer::new(
                crate::raster_rows::raster_format(base)?,
                base.width(),
                base.height(),
            ),
            GainMapLayer::new(
                crate::raster_rows::raster_format(map)?,
                map.width(),
                map.height(),
            ),
            dual.metadata().clone(),
            dual.alternate_color(),
            config,
        )?;
        applier.orientation = dual.orientation();
        Ok(applier)
    }

    /// Construct a streaming applier from explicit base and gain-map layer descriptors and metadata.
    #[inline(always)]
    pub fn new(
        base: GainMapLayer,
        gain_map: GainMapLayer,
        metadata: GainMapMetadata,
        alternate_color_space: Option<&ColorSpace>,
        config: &GainMapApplyConfig,
    ) -> Result<Self, At<ConvertError>> {
        // Select the two operations here so an application with a fixed filter
        // can dead-strip the other filter's setup and row loops.
        let (prepare, resample): (PrepareResample, ResampleRow) = match config.resample {
            GainMapResample::Shepard => (prepare_shepard, Self::fill_shepard),
            _ => (prepare_separable, Self::fill_separable),
        };
        Self::build(
            base,
            gain_map,
            metadata,
            alternate_color_space,
            config,
            prepare,
            resample,
        )
    }

    #[cold]
    #[inline(never)]
    fn build(
        base: GainMapLayer,
        gain_map: GainMapLayer,
        metadata: GainMapMetadata,
        alternate_color_space: Option<&ColorSpace>,
        config: &GainMapApplyConfig,
        prepare: PrepareResample,
        resample_row: ResampleRow,
    ) -> Result<Self, At<ConvertError>> {
        let GainMapLayer {
            format: base_spec,
            width: base_w,
            height: base_h,
        } = base;
        let GainMapLayer {
            format: gm_spec,
            width: gm_w,
            height: gm_h,
        } = gain_map;
        // Phase 1: Pure validation & scalar math BEFORE allocating any `Vec` or `RowPlan`
        // (eliminates per-`?` drop-glue ladders for `RowPlan` & scratch vectors).
        if base_w == 0 || base_h == 0 || gm_w == 0 || gm_h == 0 {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        if !metadata.is_valid() {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let sw = config
            .target
            .signed_weight(&metadata)
            .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
        validate_gain_map_spec(&gm_spec)?;

        let base_color = resolve_linear_rgb_primaries(base_spec.color());
        let base_white = base_color
            .and_then(|(_, white)| white)
            .or(config.policy.diffuse_white)
            .unwrap_or(DiffuseWhite::BT2408);

        let application_color = if sw == 0.0 {
            base_color
        } else {
            match metadata.application_space() {
                GainMapColorSpace::Base => base_color,
                GainMapColorSpace::Alternate => {
                    alternate_color_space.and_then(resolve_linear_rgb_primaries)
                }
                _ => None,
            }
        };
        let (app_primaries, _) =
            application_color.ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;

        // A validated rational channel has positive gamma and bounded
        // integer numerators and denominators. These projections stay finite.
        let mut base_w_g = [0.0f32; 3];
        let mut slope_w_g = [0.0f32; 3];
        let mut inv_gamma = [1.0f32; 3];
        let mut k_base = [0.0f32; 3];
        let mut k_alt = [0.0f32; 3];
        for c in 0..3 {
            let comp = metadata.channel(c);
            let min_g = comp.min_gain_stops().to_f32();
            let span_g = comp.max_gain_stops().to_f32() - min_g;
            base_w_g[c] = min_g * sw;
            slope_w_g[c] = span_g * sw;
            inv_gamma[c] = 1.0 / comp.gamma().to_f32();
            k_base[c] = comp.base_offset().to_f32();
            k_alt[c] = comp.alternate_offset().to_f32();
        }

        let has_alpha = base_spec.layout().order().has_alpha_slot();
        let ch = if has_alpha { 4usize } else { 3usize };
        let w_usize = base_w as usize;
        let w_pad = w_usize
            .checked_next_multiple_of(8)
            .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
        let base_row_bytes = w_usize
            .checked_mul(base_spec.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
        let gm_row_bytes = (gm_w as usize)
            .checked_mul(gm_spec.layout().bytes_per_pixel())
            .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
        let dst_bpp = config
            .destination_format
            .as_ref()
            .map_or(ch * 4, |t| t.layout().bytes_per_pixel());
        let dst_row_bytes = w_usize
            .checked_mul(dst_bpp)
            .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;

        let gm_layout = gm_spec.layout();
        let gm_ch = gm_layout.channels();
        let gm_max = [
            gm_layout.packing().max_code(gm_layout.sample(), 0).max(1) as f32,
            gm_layout.packing().max_code(gm_layout.sample(), 1).max(1) as f32,
            gm_layout.packing().max_code(gm_layout.sample(), 2).max(1) as f32,
        ];
        let shared_meta = matches!(metadata.channels(), GainMapChannels::Shared(_));
        let same_size = base_w == gm_w && base_h == gm_h;
        let is_zero_weight = sw == 0.0;
        let use_u8_lut = !is_zero_weight
            && gm_layout.sample() == SampleType::U8
            && gm_layout.packing().is_full()
            && (same_size || config.resample == GainMapResample::Nearest);

        let resample_plan = if is_zero_weight || same_size {
            ResamplePlan::default()
        } else {
            prepare([base_w, base_h], [gm_w, gm_h], config.resample, use_u8_lut)?
        };

        // Phase 3: Build conversion row plans.
        let app_alpha = if !has_alpha {
            AlphaMode::None
        } else if color_alpha_mode(base_spec.color()) == AlphaMode::Opaque {
            AlphaMode::Opaque
        } else {
            AlphaMode::Straight
        };
        let app_spec = PixelFormat::new(
            if has_alpha {
                SampleLayout::RGBAF32
            } else {
                SampleLayout::RGBF32
            },
            app_primaries.to_color_space(
                Transfer::Linear,
                SignalRange::Full,
                app_alpha,
                Some(base_white),
            ),
        )
        .map_err(|e| err_at((*e.error()).into()))?;
        let mut row_pol = config.policy.clone();
        row_pol.diffuse_white = Some(base_white);
        let accel = accelerators::resolve(row_pol.accelerators);

        let base_to_app = RowPlan::build(&base_spec, &app_spec, &row_pol, None)?;
        let (destination_format, app_to_dst, zero_weight_direct) =
            if let Some(target) = &config.destination_format {
                let a2d = RowPlan::build(&app_spec, target, &row_pol, None)?;
                let direct = if is_zero_weight {
                    RowPlan::build(&base_spec, target, &row_pol, None).ok()
                } else {
                    None
                };
                (target.clone(), Some(a2d), direct)
            } else {
                (app_spec, None, None)
            };

        // Phase 4: Single out-of-line flat scratch allocation + optional U8 LUT.
        let gains_ch = if gm_ch == 3 || !shared_meta { 3 } else { 1 };
        let scratch = alloc_applier_scratch(
            w_pad,
            ch,
            gm_w as usize,
            gm_ch,
            gains_ch,
            resample_plan.cache_slots,
            if resample_plan.shepard.is_some() {
                gm_w as usize
            } else {
                w_pad
            },
            !(is_zero_weight && zero_weight_direct.is_some()),
            !is_zero_weight && (app_to_dst.is_some() || w_pad != w_usize),
            !is_zero_weight && !use_u8_lut,
            !is_zero_weight && !use_u8_lut,
            !is_zero_weight,
        )?;
        let need_gamma_tmp = !is_zero_weight
            && !use_u8_lut
            && inv_gamma
                .iter()
                .any(|&g| (g - 1.0).abs() >= 1e-7 && (0.25..=3.0).contains(&g));
        let gamma_tmp = if need_gamma_tmp {
            alloc_f32(w_pad)?
        } else {
            Vec::new()
        };
        let u8_gain_lut = if use_u8_lut {
            Some(build_u8_gain_lut(base_w_g, slope_w_g, inv_gamma)?)
        } else {
            None
        };

        Ok(Self {
            base_spec,
            base_w,
            base_h,
            w_pad,
            base_row_bytes,
            gm_w,
            gm_h,
            gm_spec,
            gm_row_bytes,
            gm_ch,
            gm_max,
            has_alpha,
            destination_format,
            dst_row_bytes,
            orientation: Orientation::Identity,
            accel,
            signed_weight: sw,
            is_zero_weight,
            same_size,
            resample: config.resample,
            resample_row,
            shared_meta,
            base_w_g,
            slope_w_g,
            inv_gamma,
            k_base,
            k_alt,
            u8_gain_lut,
            base_to_app,
            app_to_dst,
            zero_weight_direct,
            h_weights: resample_plan.horizontal,
            shepard: resample_plan.shepard,
            cache_gm_y: scratch.cache_gm_y,
            cache_planes: scratch.cache_planes,
            cache_cursor: 0,
            v_slot_indices: scratch.v_slot_indices,
            base_lin_row: scratch.base_lin_row,
            out_lin_row: scratch.out_lin_row,
            gm_decode_scratch: scratch.gm_decode_scratch,
            v_blend: scratch.v_blend,
            gamma_tmp,
            gains: scratch.gains,
        })
    }

    /// Output [`PixelFormat`] produced by this applier (in stored-frame coordinates).
    #[inline]
    #[must_use]
    pub fn destination_format(&self) -> &PixelFormat {
        &self.destination_format
    }

    /// Pending EXIF [`Orientation`] captured from [`ImageView`] (`Orientation::Identity`
    /// when constructed directly via [`GainMapApplier::new`]).
    #[inline]
    #[must_use]
    #[doc(alias = "orientation")]
    pub const fn pending_orientation(&self) -> Orientation {
        self.orientation
    }

    /// Signed ISO 21496-1 application weight (`0.0` = exact base bypass, `>0` = Forward, `<0` = Reverse).
    #[inline]
    #[must_use]
    pub const fn signed_weight(&self) -> f32 {
        self.signed_weight
    }

    /// Whether gain-map sampling and additive offsets are bypassed completely (`signed_weight == 0.0`).
    #[inline]
    #[must_use]
    pub const fn is_zero_weight(&self) -> bool {
        self.is_zero_weight
    }

    /// Clear cached horizontally-upsampled gain rows (call before reusing on a different gain map).
    pub fn reset_cache(&mut self) {
        self.cache_gm_y.fill(u32::MAX);
        self.cache_cursor = 0;
    }

    /// Reconstruct row `row_index` from `base_row` and a borrowed decoded `gain_map` view into `dst_row`.
    pub fn apply_row(
        &mut self,
        row_index: u32,
        base_row: &[u8],
        gain_map: &PixelView<'_>,
        dst_row: &mut [u8],
    ) -> Result<(), At<ConvertError>> {
        if gain_map.width() != self.gm_w
            || gain_map.height() != self.gm_h
            || gain_map.format() != &self.gm_spec
        {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        self.apply_row_dyn(row_index, base_row, &mut |gy| Ok(gain_map.row(gy)), dst_row)
    }

    /// Reconstruct row `row_index` while lazily pulling gain-map rows `gy` on demand via a fallible
    /// `fetch_gm_row` provider.
    ///
    /// On filtered resampled paths, gain rows
    /// are cached across consecutive `row_index` so `fetch_gm_row` is invoked at most once per unique
    /// gain-map row during sequential top-to-bottom decode. Short provider rows return
    /// `Err(ConvertError::DimensionMismatch)` rather than panicking.
    #[inline]
    pub fn apply_row_with_provider<'a, F>(
        &mut self,
        row_index: u32,
        base_row: &[u8],
        mut fetch_gm_row: F,
        dst_row: &mut [u8],
    ) -> Result<(), At<ConvertError>>
    where
        F: FnMut(u32) -> Result<&'a [u8], At<ConvertError>>,
    {
        self.apply_row_dyn(row_index, base_row, &mut fetch_gm_row, dst_row)
    }

    #[inline(never)]
    fn apply_row_dyn<'a>(
        &mut self,
        y: u32,
        base_row: &[u8],
        fetch_gm_row: &mut dyn FnMut(u32) -> Result<&'a [u8], At<ConvertError>>,
        dst_row: &mut [u8],
    ) -> Result<(), At<ConvertError>> {
        if y >= self.base_h
            || base_row.len() < self.base_row_bytes
            || dst_row.len() < self.dst_row_bytes
        {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        let w = self.base_w;
        let w_u = w as usize;
        let ch = if self.has_alpha { 4usize } else { 3usize };
        let active_lin_bytes = w_u * ch * 4;

        // Fast exact identity bypass at zero weight: no gain-map fetch, no offset drift!
        if self.is_zero_weight {
            if let Some(direct) = &self.zero_weight_direct {
                return direct.convert_row_at(y, base_row, dst_row, w);
            }
            if let Some(a2d) = &self.app_to_dst {
                let lin_bytes = &mut bytemuck::cast_slice_mut::<f32, u8>(&mut self.base_lin_row)
                    [..active_lin_bytes];
                self.base_to_app.convert_row_at(y, base_row, lin_bytes, w)?;
                return a2d.convert_row_at(
                    y,
                    &bytemuck::cast_slice(&self.base_lin_row)[..active_lin_bytes],
                    dst_row,
                    w,
                );
            }
            return self.base_to_app.convert_row_at(y, base_row, dst_row, w);
        }

        // 1. Decode base row into linear RGB(A) in application primaries (padding lanes stay 0.0).
        {
            let lin_bytes = &mut bytemuck::cast_slice_mut::<f32, u8>(&mut self.base_lin_row)
                [..active_lin_bytes];
            self.base_to_app.convert_row_at(y, base_row, lin_bytes, w)?;
        }

        // 2. Obtain linear gain multipliers into `self.gains` (padded to `w_pad`).
        if self.u8_gain_lut.is_some() {
            self.fill_gains_u8_lut(y, fetch_gm_row)?;
        } else {
            self.fill_samples_for_row(y, fetch_gm_row)?;
            self.decode_samples_to_gains();
        }

        // 3. Apply ISO 21496-1 gain formula `(base + k_base) * gain - k_alt` on padded `w_pad`.
        let w_pad = self.w_pad;
        let need_3 = self.gm_ch == 3 || !self.shared_meta;
        let gr = &self.gains[0..w_pad];
        let gg = if need_3 {
            &self.gains[w_pad..2 * w_pad]
        } else {
            gr
        };
        let gb = if need_3 {
            &self.gains[2 * w_pad..3 * w_pad]
        } else {
            gr
        };

        let combine_fn = self
            .accel
            .gainmap_combine
            .unwrap_or(combine_linear_f32_scalar);

        if let Some(a2d) = &self.app_to_dst {
            combine_fn(
                &self.base_lin_row,
                gr,
                gg,
                gb,
                self.k_base,
                self.k_alt,
                self.has_alpha,
                &mut self.out_lin_row,
            );
            a2d.convert_row_at(
                y,
                &bytemuck::cast_slice(&self.out_lin_row)[..active_lin_bytes],
                dst_row,
                w,
            )?;
        } else if w_u == w_pad
            && let Ok(dst_f32) =
                bytemuck::try_cast_slice_mut::<u8, f32>(&mut dst_row[..self.dst_row_bytes])
        {
            // Zero-copy aligned fast path (e.g. 4K UHD width 3840 % 8 == 0)!
            combine_fn(
                &self.base_lin_row,
                gr,
                gg,
                gb,
                self.k_base,
                self.k_alt,
                self.has_alpha,
                dst_f32,
            );
        } else {
            // Odd width (w != w_pad) or unaligned dst_row: combine into padded `out_lin_row`.
            if self.out_lin_row.len() < self.base_lin_row.len() {
                self.out_lin_row = alloc_f32(self.base_lin_row.len())?;
            }
            combine_fn(
                &self.base_lin_row,
                gr,
                gg,
                gb,
                self.k_base,
                self.k_alt,
                self.has_alpha,
                &mut self.out_lin_row,
            );
            dst_row[..self.dst_row_bytes]
                .copy_from_slice(&bytemuck::cast_slice(&self.out_lin_row)[..self.dst_row_bytes]);
        }

        Ok(())
    }

    /// Stream an entire image from any [`PixelSource`] + borrowed `gain_map` into any
    /// [`PixelSink`] (`PixelBuf`, `PixelViewMut`, `BandedBuf`) in stored-frame coordinates
    /// using O(width) scratch memory, observing optional cooperative cancellation and
    /// row progress via `pulse` (pass `None` when not needed).
    #[inline]
    pub fn apply_into<S: PixelSource + ?Sized, D: PixelSink + ?Sized>(
        &mut self,
        base: &S,
        gain_map: &PixelView<'_>,
        dst: &mut D,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        self.apply_into_dyn(
            &crate::plan::RefSource(base),
            gain_map,
            &mut crate::plan::RefSink(dst),
            pulse,
        )
    }

    #[inline(never)]
    fn apply_into_dyn(
        &mut self,
        base: &dyn PixelSource,
        gain_map: &PixelView<'_>,
        dst: &mut dyn PixelSink,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertError>> {
        let pulse = live_pulse(pulse);
        check_pulse(pulse)?;
        if base.source_width() != self.base_w
            || base.source_height() != self.base_h
            || base.source_format() != &self.base_spec
            || gain_map.width() != self.gm_w
            || gain_map.height() != self.gm_h
            || gain_map.format() != &self.gm_spec
            || dst.sink_width() != self.base_w
            || dst.sink_height() != self.base_h
            || dst.sink_format() != &self.destination_format
        {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        self.reset_cache();
        for y in 0..self.base_h {
            let dst_row = dst
                .sink_row_mut(y)
                .map_err(|e| err_at((*e.error()).into()))?;
            self.apply_row_dyn(
                y,
                base.source_row(y),
                &mut |gy| Ok(gain_map.row(gy)),
                dst_row,
            )?;
            step_pulse(pulse, 1)?;
        }
        dst.sink_finish(SampleClaims::NONE, HdrMetadata::default());
        Ok(())
    }

    #[inline(never)]
    fn fill_gains_u8_lut<'a>(
        &mut self,
        y: u32,
        fetch_gm_row: &mut dyn FnMut(u32) -> Result<&'a [u8], At<ConvertError>>,
    ) -> Result<(), At<ConvertError>> {
        let lut = self.u8_gain_lut.as_ref().unwrap();
        let gy = if self.same_size {
            y
        } else {
            let ratio = f64::from(self.gm_h) / f64::from(self.base_h);
            let max_in = i64::from(self.gm_h - 1);
            (libm::floor((f64::from(y) + 0.5) * ratio) as i64).clamp(0, max_in) as u32
        };
        let row = fetch_gm_row(gy)?;
        if row.len() < self.gm_row_bytes {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        let w = self.base_w as usize;
        let w_pad = self.w_pad;
        let need_3 = self.gm_ch == 3 || !self.shared_meta;

        if self.same_size && self.gm_ch == 1 && !need_3 {
            // Hot 1:1 1-channel shared UltraHDR LUT path (branch-free tight loop).
            for (out, &b) in self.gains[..w].iter_mut().zip(row[..w].iter()) {
                *out = lut[0][usize::from(b)];
            }
            return Ok(());
        }

        let hw_left = self.h_weights.as_ref().map(|hw| hw.left.as_slice());
        if self.gm_ch == 1 {
            for x in 0..w {
                let sx = hw_left.map_or(x, |l| l[x] as usize);
                let b = usize::from(row[sx]);
                self.gains[x] = lut[0][b];
                if need_3 {
                    self.gains[w_pad + x] = lut[1][b];
                    self.gains[2 * w_pad + x] = lut[2][b];
                }
            }
        } else {
            for x in 0..w {
                let o = hw_left.map_or(x, |l| l[x] as usize) * 3;
                self.gains[x] = lut[0][usize::from(row[o])];
                self.gains[w_pad + x] = lut[1][usize::from(row[o + 1])];
                self.gains[2 * w_pad + x] = lut[2][usize::from(row[o + 2])];
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn ensure_horiz_row<'a, const SHEPARD: bool>(
        &mut self,
        gm_y: u32,
        keep_start: u32,
        keep_end: u32,
        fetch_gm_row: &mut dyn FnMut(u32) -> Result<&'a [u8], At<ConvertError>>,
    ) -> Result<usize, At<ConvertError>> {
        if let Some(idx) = self.cache_gm_y.iter().position(|&gy| gy == gm_y) {
            return Ok(idx);
        }
        let n_slots = self.cache_gm_y.len();
        let mut slot_idx = self.cache_cursor;
        if let Some(empty) = self.cache_gm_y.iter().position(|&gy| gy == u32::MAX) {
            slot_idx = empty;
        } else {
            for step in 0..n_slots {
                let cand = (self.cache_cursor + step) % n_slots;
                let gy = self.cache_gm_y[cand];
                if gy < keep_start || gy >= keep_end {
                    slot_idx = cand;
                    break;
                }
            }
        }
        self.cache_cursor = (slot_idx + 1) % n_slots;

        let raw_row = fetch_gm_row(gm_y)?;
        if raw_row.len() < self.gm_row_bytes {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        decode_gm_row_planar(
            raw_row,
            self.gm_w as usize,
            self.gm_spec.layout(),
            self.gm_max,
            &mut self.gm_decode_scratch,
        );

        let w = self.base_w as usize;
        let w_pad = self.w_pad;
        let gm_w = self.gm_w as usize;
        let slot_stride = self.gm_ch * w_pad;
        if SHEPARD {
            let source_stride = self.gm_ch * gm_w;
            self.cache_planes[slot_idx * source_stride..(slot_idx + 1) * source_stride]
                .copy_from_slice(&self.gm_decode_scratch);
            self.cache_gm_y[slot_idx] = gm_y;
            return Ok(slot_idx);
        }
        let hw = self.h_weights.as_ref().unwrap();
        let dst_slot = &mut self.cache_planes[slot_idx * slot_stride..(slot_idx + 1) * slot_stride];

        for c in 0..self.gm_ch {
            let src_plane = &self.gm_decode_scratch[c * gm_w..(c + 1) * gm_w];
            let dst_plane = &mut dst_slot[c * w_pad..c * w_pad + w];
            if self.resample == GainMapResample::Nearest {
                for (x, out) in dst_plane.iter_mut().enumerate() {
                    *out = src_plane[hw.left[x] as usize];
                }
            } else if hw.max_taps == 2 {
                // Fast unrolled 2-tap horizontal bilinear loop (eliminates inner slice/loop overhead).
                let lefts = hw.left.as_slice();
                let counts = hw.tap_counts.as_slice();
                let wflat = hw.weights_flat.as_slice();
                for x in 0..w {
                    let l = lefts[x] as usize;
                    let off = x * 2;
                    dst_plane[x] = if counts[x] == 2 {
                        src_plane[l] * wflat[off] + src_plane[l + 1] * wflat[off + 1]
                    } else {
                        src_plane[l] * wflat[off]
                    };
                }
            } else {
                for (x, out) in dst_plane.iter_mut().enumerate() {
                    let (left, ws) = hw.taps(x);
                    let l = left as usize;
                    let mut sum = 0.0f32;
                    for (t, &wt) in ws.iter().enumerate() {
                        sum += src_plane[l + t] * wt;
                    }
                    *out = sum;
                }
            }
        }
        self.cache_gm_y[slot_idx] = gm_y;
        Ok(slot_idx)
    }

    fn fill_samples_for_row<'a>(
        &mut self,
        y: u32,
        fetch_gm_row: &mut GainRowProvider<'a, '_>,
    ) -> Result<(), At<ConvertError>> {
        if !self.same_size {
            return (self.resample_row)(self, y, fetch_gm_row);
        }

        let w = self.base_w as usize;
        let w_pad = self.w_pad;
        let raw = fetch_gm_row(y)?;
        if raw.len() < self.gm_row_bytes {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        decode_gm_row_planar(
            raw,
            w,
            self.gm_spec.layout(),
            self.gm_max,
            &mut self.gm_decode_scratch,
        );
        for c in 0..self.gm_ch {
            self.v_blend[c * w_pad..c * w_pad + w]
                .copy_from_slice(&self.gm_decode_scratch[c * w..(c + 1) * w]);
        }
        Ok(())
    }

    #[inline(never)]
    fn fill_shepard<'a>(
        &mut self,
        y: u32,
        fetch_gm_row: &mut GainRowProvider<'a, '_>,
    ) -> Result<(), At<ConvertError>> {
        let (top, bottom) = self.shepard.as_ref().unwrap().rows(y);
        let w = self.base_w as usize;
        let w_pad = self.w_pad;
        let top_slot = self.ensure_horiz_row::<true>(top, top, bottom + 1, fetch_gm_row)?;
        let bottom_slot = self.ensure_horiz_row::<true>(bottom, top, bottom + 1, fetch_gm_row)?;
        let shepard = self.shepard.as_ref().unwrap();
        let map_width = self.gm_w as usize;
        for channel in 0..self.gm_ch {
            let top_off = (top_slot * self.gm_ch + channel) * map_width;
            let bottom_off = (bottom_slot * self.gm_ch + channel) * map_width;
            shepard.blend(
                y,
                &self.cache_planes[top_off..top_off + map_width],
                &self.cache_planes[bottom_off..bottom_off + map_width],
                &mut self.v_blend[channel * w_pad..channel * w_pad + w],
            );
        }
        Ok(())
    }

    #[inline(never)]
    fn fill_separable<'a>(
        &mut self,
        y: u32,
        fetch_gm_row: &mut GainRowProvider<'a, '_>,
    ) -> Result<(), At<ConvertError>> {
        let w = self.base_w as usize;
        let w_pad = self.w_pad;
        let mut v_ws_buf = [0.0f32; MAX_APPLY_RESAMPLE_TAPS];
        let (v_left, v_count) = compute_axis_taps_stack(
            self.gm_h,
            self.base_h,
            self.resample,
            y,
            MAX_APPLY_RESAMPLE_TAPS,
            &mut v_ws_buf,
        )
        .map_err(err_at)?;
        let keep_end = v_left + v_count as u32;

        for t in 0..v_count {
            let idx =
                self.ensure_horiz_row::<false>(v_left + t as u32, v_left, keep_end, fetch_gm_row)?;
            self.v_slot_indices[t] = idx;
        }

        let ws = &v_ws_buf[..v_count];
        let blend2 = self.accel.gainmap_blend_2.unwrap_or(blend_rows_2_scalar);
        let blend4 = self.accel.gainmap_blend_4.unwrap_or(blend_rows_4_scalar);
        let slot_stride = self.gm_ch * w_pad;

        for c in 0..self.gm_ch {
            let co = c * w_pad;
            let dst = &mut self.v_blend[co..co + w_pad];
            match v_count {
                1 => {
                    let b0 = self.v_slot_indices[0] * slot_stride + co;
                    let s0 = &self.cache_planes[b0..b0 + w_pad];
                    blend2(s0, s0, 1.0, 0.0, dst);
                }
                2 => {
                    let b0 = self.v_slot_indices[0] * slot_stride + co;
                    let b1 = self.v_slot_indices[1] * slot_stride + co;
                    blend2(
                        &self.cache_planes[b0..b0 + w_pad],
                        &self.cache_planes[b1..b1 + w_pad],
                        ws[0],
                        ws[1],
                        dst,
                    );
                }
                4 => {
                    let b0 = self.v_slot_indices[0] * slot_stride + co;
                    let b1 = self.v_slot_indices[1] * slot_stride + co;
                    let b2 = self.v_slot_indices[2] * slot_stride + co;
                    let b3 = self.v_slot_indices[3] * slot_stride + co;
                    blend4(
                        &self.cache_planes[b0..b0 + w_pad],
                        &self.cache_planes[b1..b1 + w_pad],
                        &self.cache_planes[b2..b2 + w_pad],
                        &self.cache_planes[b3..b3 + w_pad],
                        [ws[0], ws[1], ws[2], ws[3]],
                        dst,
                    );
                }
                _ => {
                    blend_rows_general(
                        &self.cache_planes,
                        slot_stride,
                        co,
                        &self.v_slot_indices,
                        ws,
                        w,
                        dst,
                    );
                }
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn decode_samples_to_gains(&mut self) {
        let w = self.base_w as usize;
        let w_pad = self.w_pad;
        let decode_fn = self.accel.gainmap_decode.unwrap_or(decode_gain_1ch_scalar);
        let pow_fn = self
            .accel
            .gamma_pow
            .unwrap_or(crate::transfers::gamma_pow_scalar_slice);
        let channels = if self.gm_ch == 3 || !self.shared_meta {
            3usize
        } else {
            1usize
        };
        for c in 0..channels {
            let src_off = if self.gm_ch == 3 { c * w_pad } else { 0 };
            let samples = &self.v_blend[src_off..src_off + w_pad];
            let dst = &mut self.gains[c * w_pad..(c + 1) * w_pad];
            let inv_g = self.inv_gamma[c];
            if (inv_g - 1.0).abs() < 1e-7 {
                decode_fn(samples, self.base_w_g[c], self.slope_w_g[c], dst);
            } else if (0.25..=3.0).contains(&inv_g) && self.gamma_tmp.len() >= w_pad {
                // Vectorized zero-codegen-overhead `powf` reusing `transfers::TRANSFER_POW`
                // (`gamma_pow_simd_slice` / `gamma_pow_scalar_slice` with 0-bit parity!).
                let tmp = &mut self.gamma_tmp[..w_pad];
                for i in 0..w_pad {
                    let raw = samples[i];
                    tmp[i] = if raw > 0.0 {
                        if raw < 1.0 { raw } else { 1.0 }
                    } else {
                        0.0
                    };
                }
                pow_fn(tmp, inv_g, f64::from(inv_g));
                decode_fn(tmp, self.base_w_g[c], self.slope_w_g[c], dst);
            } else {
                decode_gain_gamma_scalar(
                    samples,
                    w,
                    inv_g,
                    self.base_w_g[c],
                    self.slope_w_g[c],
                    dst,
                );
            }
        }
    }
}

/// Decode one gain-map scanline (`U8` / `U16` / `F32`, full or `Lsb`/`Msb` bit-packed,
/// 1-ch or 3-ch) into planar `[0, 1]` f32 channels inside `dst_planar` (`ch * width`).
#[inline(never)]
fn decode_gm_row_planar(
    row: &[u8],
    width: usize,
    layout: SampleLayout,
    max_code: [f32; 3],
    dst_planar: &mut [f32],
) {
    let ch = layout.channels();
    let inv = [1.0 / max_code[0], 1.0 / max_code[1], 1.0 / max_code[2]];
    let full = layout.packing().is_full();

    // Fast path for the dominant UltraHDR 1-ch full-packing U8 gain map.
    if layout.sample() == SampleType::U8 && full && ch == 1 {
        let inv0 = inv[0];
        for (dst, &b) in dst_planar[..width].iter_mut().zip(row[..width].iter()) {
            *dst = f32::from(b) * inv0;
        }
        return;
    }

    // Compact unified decoder for 3-ch U8, bit-packed U8/U16 (10/12-bit), full U16, and F32.
    let bps = match layout.sample() {
        SampleType::U8 => 1usize,
        SampleType::U16 => 2usize,
        SampleType::F32 => 4usize,
        _ => return,
    };
    for x in 0..width {
        for c in 0..ch {
            let elem = x * ch + c;
            let o = elem * bps;
            let v = match layout.sample() {
                SampleType::U8 => {
                    let raw = u32::from(row[o]);
                    let code = if full {
                        raw
                    } else {
                        layout.packing().extract_code(SampleType::U8, c, raw)
                    };
                    (code as f32) * inv[c]
                }
                SampleType::U16 => {
                    let raw = u32::from(u16::from_ne_bytes([row[o], row[o + 1]]));
                    let code = if full {
                        raw
                    } else {
                        layout.packing().extract_code(SampleType::U16, c, raw)
                    };
                    (code as f32) * inv[c]
                }
                SampleType::F32 => {
                    let f = f32::from_ne_bytes([row[o], row[o + 1], row[o + 2], row[o + 3]]);
                    if f.is_finite() { f } else { 0.0 }
                }
                _ => 0.0,
            };
            dst_planar[c * width + x] = v;
        }
    }
}

fn validate_gain_map_spec(spec: &PixelFormat) -> Result<(), At<ConvertError>> {
    let ok_color = matches!(
        spec.color(),
        ColorSpace::Untagged {
            total_channels: 1 | 3,
            alpha: AlphaMode::None,
            ..
        }
    );
    let ok_sample = matches!(
        spec.layout().sample(),
        SampleType::U8 | SampleType::U16 | SampleType::F32
    );
    let ok_packing = matches!(
        spec.layout().packing(),
        BitPacking::Full | BitPacking::Lsb { .. } | BitPacking::Msb { .. }
    );
    let ok_order = is_valid_gain_map_order(spec.layout().order());
    let ok_ch = matches!(spec.layout().channels(), 1 | 3);
    if !ok_color || !ok_sample || !ok_packing || !ok_order || !ok_ch {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// High-level apply & dual-layer orientation functions
// ---------------------------------------------------------------------------

#[inline(never)]
fn apply_gain_map_stored(
    dual: &ImageView<'_>,
    config: &GainMapApplyConfig,
    pulse: Option<&dyn Pulse>,
) -> Result<PixelBuf, At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;
    let mut applier = GainMapApplier::for_view(dual, config)?;
    let base = dual.primary();
    let (map, _, _) = image_gain_map(dual)?;
    let mut out = PixelBuf::new(
        base.width(),
        base.height(),
        applier.destination_format().clone(),
    )
    .map_err(|e| err_at((*e.error()).into()))?;
    let base_format = crate::raster_rows::raster_format(&base)?;
    let row_bytes = base.width() as usize * base_format.layout().bytes_per_pixel();
    let mut row = AlignedSamples::zeroed_bytes(row_bytes)
        .map_err(|_| err_at(ConvertError::AllocationFailed))?;
    let mut provider = RasterGainRows::new(map)?;
    for y in 0..base.height() {
        check_pulse(pulse)?;
        crate::raster_rows::copy_raster_row(&base, y, &base_format, row.as_bytes_mut())?;
        provider.prepare(&applier, y)?;
        applier.apply_row_with_provider(
            y,
            row.as_bytes(),
            |gy| provider.row(gy),
            out.row_mut(y),
        )?;
        step_pulse(pulse, 1)?;
    }
    out.set_orientation(dual.orientation());
    Ok(out)
}

/// Reconstruct a [`PixelBuf`] and its resulting pending [`Orientation`] from a zero-copy
/// [`ImageView`] according to `config.orientation`, with optional cooperative
/// cancellation and progress via `pulse` (pass `None` when not needed):
///
/// - [`GainMapOrientation::Bake`] (default): reconstructs in stored coordinates, then
///   physically applies `dual.orientation()`, returning `(display_buf, Orientation::Identity)`
///   with `display_buf.orientation() == Orientation::Identity`.
/// - [`GainMapOrientation::Passthrough`]: reconstructs in stored coordinates with zero
///   transpose cost, returning `(stored_buf, dual.orientation())` with
///   `stored_buf.orientation() == dual.orientation()` for EXIF passthrough or GPU UV rotation.
/// - [`GainMapOrientation::RequireIdentity`]: returns `Err(ConvertError::UnsupportedRoute)`
///   if `dual.orientation() != Orientation::Identity`.
#[inline]
pub fn apply_gain_map_oriented(
    dual: &ImageView<'_>,
    config: &GainMapApplyConfig,
    pulse: Option<&dyn Pulse>,
) -> Result<(PixelBuf, Orientation), At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;
    let orient = dual.orientation();
    if config.orientation == GainMapOrientation::RequireIdentity && orient != Orientation::Identity
    {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    if config.orientation == GainMapOrientation::Bake && orient != Orientation::Identity {
        if let Some(p) = pulse {
            let rows = u64::from(dual.primary().height());
            return Stages::new(
                p,
                &[
                    PhaseSpec::new("gainmap-apply", 3, Total::Exact(rows)).units("rows"),
                    PhaseSpec::new("orient", 1, Total::Exact(rows)).units("rows"),
                ],
            )
            .complete_with_classified(is_stop_at, |stages| {
                let out = stages.run_classified(is_stop_at, |st| {
                    apply_gain_map_stored(dual, config, Some(st))
                })?;
                let baked = stages.run_classified(is_stop_at, |st| {
                    orient::apply_orientation_with_pulse(&out.as_view(), orient, Some(st))
                })?;
                Ok((baked, Orientation::Identity))
            });
        }
        let out = apply_gain_map_stored(dual, config, None)?;
        let baked = orient::apply_orientation(&out.as_view(), orient)?;
        Ok((baked, Orientation::Identity))
    } else {
        let out = apply_gain_map_stored(dual, config, pulse)?;
        Ok((out.with_orientation(orient), orient))
    }
}

/// Reconstruct a [`PixelBuf`] from a zero-copy [`ImageView`] with full control over
/// target headroom/rendition ([`GainMapApplyConfig::from_headroom_stops`] or
/// [`GainMapApplyConfig::from_display_boost_linear`]), resampling kernel, orientation policy,
/// conversion policy, optional target [`PixelFormat`], and optional cooperative [`Pulse`]
/// cancellation/progress (pass `None` when not needed).
///
/// Refuses [`GainMapOrientation::Passthrough`] when `dual.orientation() != Orientation::Identity`
/// so a pending rotation is never silently discarded (use [`apply_gain_map_oriented`] when you
/// want the stored-coordinate buffer paired with its pending [`Orientation`]).
#[inline]
pub fn apply_gain_map_with(
    dual: &ImageView<'_>,
    config: &GainMapApplyConfig,
    pulse: Option<&dyn Pulse>,
) -> Result<PixelBuf, At<ConvertError>> {
    if config.orientation == GainMapOrientation::Passthrough
        && dual.orientation() != Orientation::Identity
    {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    let (buf, _) = apply_gain_map_oriented(dual, config, pulse)?;
    Ok(buf)
}

/// Reconstruct a [`PixelBuf`] from a static zero-`Vec` [`GainMapView`] with full control over
/// target headroom/rendition, resampling kernel, orientation policy, conversion policy, and
/// optional cooperative [`Pulse`].
#[inline]
pub fn apply_gain_map_view_with(
    dual: &GainMapView<'_>,
    config: &GainMapApplyConfig,
    pulse: Option<&dyn Pulse>,
) -> Result<PixelBuf, At<ConvertError>> {
    if config.orientation == GainMapOrientation::Passthrough
        && dual.orientation() != Orientation::Identity
    {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    let (buf, _) = apply_gain_map_view_oriented(dual, config, pulse)?;
    Ok(buf)
}

/// Reconstruct a [`PixelBuf`] and its resulting pending [`Orientation`] from a static zero-`Vec`
/// [`GainMapView`] according to `config.orientation`.
#[inline]
pub fn apply_gain_map_view_oriented(
    dual: &GainMapView<'_>,
    config: &GainMapApplyConfig,
    pulse: Option<&dyn Pulse>,
) -> Result<(PixelBuf, Orientation), At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;
    let orient = dual.orientation();
    if config.orientation == GainMapOrientation::RequireIdentity && orient != Orientation::Identity
    {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    let run_stored = |p: Option<&dyn Pulse>| -> Result<PixelBuf, At<ConvertError>> {
        let mut applier = GainMapApplier::for_gain_map_view(dual, config)?;
        let base = dual.base();
        let map = dual.gain_map();
        let mut out = PixelBuf::new(
            base.width(),
            base.height(),
            applier.destination_format().clone(),
        )
        .map_err(|e| err_at((*e.error()).into()))?;
        let base_format = crate::raster_rows::raster_format(base)?;
        let row_bytes = base.width() as usize * base_format.layout().bytes_per_pixel();
        let mut row = AlignedSamples::zeroed_bytes(row_bytes)
            .map_err(|_| err_at(ConvertError::AllocationFailed))?;
        let mut provider = RasterGainRows::new(map.clone())?;
        for y in 0..base.height() {
            check_pulse(p)?;
            crate::raster_rows::copy_raster_row(base, y, &base_format, row.as_bytes_mut())?;
            provider.prepare(&applier, y)?;
            applier.apply_row_with_provider(
                y,
                row.as_bytes(),
                |gy| provider.row(gy),
                out.row_mut(y),
            )?;
            step_pulse(p, 1)?;
        }
        out.set_orientation(orient);
        Ok(out)
    };
    if config.orientation == GainMapOrientation::Bake && orient != Orientation::Identity {
        let out = run_stored(pulse)?;
        let baked = orient::apply_orientation_with_pulse(&out.as_view(), orient, pulse)?;
        Ok((baked, Orientation::Identity))
    } else {
        let out = run_stored(pulse)?;
        Ok((out.with_orientation(orient), orient))
    }
}

/// Physically bake `dual.orientation()` into both `base` and `gain_map`, returning an owned
/// aligned [`ImageBuf`] with [`Orientation::Identity`].
///
/// Both layers receive the exact same dihedral transform so their stored-frame coordinates
/// stay registered (including subsampled ¼-res gain maps under pixel-center siting).
/// For O(1) lossless EXIF passthrough without rebaking pixels, use
/// [`ImageBuf::compose_orientation`] instead.
#[inline(never)]
pub fn bake_image_orientation(dual: &ImageView<'_>) -> Result<ImageBuf, At<ConvertError>> {
    bake_image_orientation_after_with_pulse(dual, Orientation::Identity, None)
}

/// Physically bake `dual.orientation()` into both `base` and `gain_map` with optional
/// cooperative cancellation and progress via `pulse` (pass `None` when not needed).
#[inline(never)]
pub fn bake_image_orientation_with_pulse(
    dual: &ImageView<'_>,
    pulse: Option<&dyn Pulse>,
) -> Result<ImageBuf, At<ConvertError>> {
    bake_image_orientation_after_with_pulse(dual, Orientation::Identity, pulse)
}

/// Physically bake `dual.orientation().then(delta)` into both `base` and `gain_map`, keeping
/// both layers strictly registered and returning an owned [`ImageBuf`] with
/// [`Orientation::Identity`].
///
/// Preserves `metadata`, `alternate_color_space`, and per-layer `HdrMetadata` / `SampleClaims`.
/// For O(1) EXIF passthrough metadata composition without pixel rebake, use
/// [`ImageBuf::compose_orientation`] / [`ImageView::compose_orientation`].
#[inline(never)]
pub fn bake_image_orientation_after(
    dual: &ImageView<'_>,
    delta: Orientation,
) -> Result<ImageBuf, At<ConvertError>> {
    bake_image_orientation_after_with_pulse(dual, delta, None)
}

/// Physically bake `dual.orientation().then(delta)` into both `base` and `gain_map` with
/// optional cooperative cancellation and progress via `pulse` (pass `None` when not needed).
#[inline(never)]
pub fn bake_image_orientation_after_with_pulse(
    dual: &ImageView<'_>,
    delta: Orientation,
    pulse: Option<&dyn Pulse>,
) -> Result<ImageBuf, At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;
    let total = dual.orientation().then(delta);
    if let Some(p) = pulse {
        let mut specs = alloc::vec::Vec::new();
        specs
            .try_reserve_exact(dual.group_count() + 1)
            .map_err(|_| err_at(ConvertError::AllocationFailed))?;
        specs.push(
            PhaseSpec::new(
                "orient-base",
                1,
                Total::Exact(u64::from(dual.primary().height())),
            )
            .units("rows"),
        );
        for group in dual.groups_iter() {
            specs.push(
                PhaseSpec::new(
                    "orient-group",
                    1,
                    Total::Exact(u64::from(group.signal().height())),
                )
                .units("rows"),
            );
        }
        Stages::new(p, &specs).complete_with_classified(is_stop_at, |stages| {
            bake_image_signals(dual, total, &mut |raster| {
                stages.run_classified(is_stop_at, |st| bake_raster(raster, total, Some(st)))
            })
        })
    } else {
        bake_image_signals(dual, total, &mut |raster| bake_raster(raster, total, None))
    }
}

// ---------------------------------------------------------------------------
// Extraction: downsampling modes, configuration, streaming row extractor
// ---------------------------------------------------------------------------

/// Downsampling filter used during gain-map extraction when `scale_factor > 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GainMapDownsample {
    /// Area-averaging box filter over each `scale × scale` block in linear light (default).
    /// Prevents aliasing and single-pixel highlight sparkle on subsampled gain maps.
    #[default]
    Box,
    /// Separable center-sited triangle/bilinear filter in linear light.
    Bilinear,
    /// Center-pixel point sampling `(gx * scale + scale / 2).min(w - 1)`, matching legacy
    /// `ultrahdr-core` / `zenjpeg` subsampling.
    Point,
}

/// Configuration for ISO 21496-1 gain-map extraction ([`extract_gain_map_only`],
/// [`GainMapRowExtractor`]).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GainMapExtractConfig {
    /// Subsampling divisor for the output gain map (`1` = full resolution, `4` = ¼-res
    /// UltraHDR standard; output dimensions are `div_ceil(scale_factor)`).
    pub scale_factor: u8,
    /// Downsampling filter applied when `scale_factor > 1`.
    pub downsample: GainMapDownsample,
    /// `false` = 1-channel luminance gain map (`GainMapChannels::Shared`);
    /// `true` = 3-channel RGB gain map (`GainMapChannels::PerChannel`).
    pub multi_channel: bool,
    /// Sample storage type (`U8` default, or `U16` for 10/12/16-bit AVIF/JXL maps).
    pub sample_type: SampleType,
    /// Bit packing for integer gain-map samples (`BitPacking::Full` default; e.g.
    /// `BitPacking::Lsb { bits: 10 }` for 10-bit AVIF/JXL maps).
    pub packing: BitPacking,
    /// Minimum encoded log₂ gain stop (code `0`).
    pub min_gain_stops: f32,
    /// Maximum encoded log₂ gain stop (code `max_code`).
    pub max_gain_stops: f32,
    /// Gain-map gamma (`> 0.0`, default `1.0`).
    pub gamma: f32,
    /// Linear base offset (`k_base`, default `1/64`).
    pub base_offset: f32,
    /// Linear alternate offset (`k_alt`, default `1/64`).
    pub alternate_offset: f32,
    /// Base rendition HDR headroom in log₂ stops (`0.0` = SDR base).
    pub base_hdr_headroom_stops: f32,
    /// Alternate rendition HDR headroom in log₂ stops (`> base` = Forward, `< base` = Reverse).
    pub alternate_hdr_headroom_stops: f32,
    /// Primaries in which channelwise gain is computed (`Base` or `Alternate`).
    pub application_space: GainMapColorSpace,
    /// When `true`, performs a 2-pass content-fit scan that narrows the quantization grid
    /// to the content's observed gain range within `[min_gain_stops, max_gain_stops]`
    /// (minimum span [`CONTENT_FIT_MIN_SPAN_STOPS`]).
    pub content_fit: bool,
    /// Conversion policy used to linearize base and alternate inputs.
    pub policy: ConvertPolicy,
}

impl Default for GainMapExtractConfig {
    fn default() -> Self {
        Self {
            scale_factor: 1,
            downsample: GainMapDownsample::Box,
            multi_channel: false,
            sample_type: SampleType::U8,
            packing: BitPacking::Full,
            min_gain_stops: 0.0,
            max_gain_stops: 2.5,
            gamma: 1.0,
            base_offset: 1.0 / 64.0,
            alternate_offset: 1.0 / 64.0,
            base_hdr_headroom_stops: 0.0,
            alternate_hdr_headroom_stops: 2.5,
            application_space: GainMapColorSpace::Base,
            content_fit: false,
            policy: ConvertPolicy::working_linear(),
        }
    }
}

impl GainMapExtractConfig {
    /// Standard UltraHDR preset (¼-res `scale_factor = 4`, 1-ch U8, `[0, ~2.58]` stops =
    /// `1×..=6×` linear boost, `1/64` offsets, `Box` area downsampling).
    #[must_use]
    pub fn ultrahdr() -> Self {
        Self::default()
            .with_scale_factor(4)
            .with_boost_range_linear(1.0, 6.0)
            .with_headroom_boost_linear(1.0, 6.0)
    }

    /// Set gain-map subsampling divisor (`>= 1`).
    #[inline]
    #[must_use]
    pub fn with_scale_factor(mut self, scale_factor: u8) -> Self {
        self.scale_factor = scale_factor.max(1);
        self
    }

    /// Set downsampling filter when `scale_factor > 1`.
    #[inline]
    #[must_use]
    pub fn with_downsample(mut self, downsample: GainMapDownsample) -> Self {
        self.downsample = downsample;
        self
    }

    /// Select 1-channel (`false`) vs 3-channel RGB (`true`) gain map.
    #[inline]
    #[must_use]
    pub fn with_multi_channel(mut self, multi_channel: bool) -> Self {
        self.multi_channel = multi_channel;
        self
    }

    /// Select integer storage type & packing (e.g. `(SampleType::U16, BitPacking::Lsb { bits: 10 })`).
    #[inline]
    #[must_use]
    pub fn with_sample_storage(mut self, sample_type: SampleType, packing: BitPacking) -> Self {
        self.sample_type = sample_type;
        self.packing = packing;
        self
    }

    /// Set quantization grid in log₂ stops.
    #[inline]
    #[must_use]
    pub fn with_gain_range_stops(mut self, min_stops: f32, max_stops: f32) -> Self {
        self.min_gain_stops = min_stops;
        self.max_gain_stops = max_stops;
        self
    }

    /// Set quantization grid from positive linear boost ratios (e.g. `1.0`, `6.0`).
    #[inline]
    #[must_use]
    pub fn with_boost_range_linear(mut self, min_boost: f32, max_boost: f32) -> Self {
        self.min_gain_stops = libm::log2f(min_boost.max(1e-6));
        self.max_gain_stops = libm::log2f(max_boost.max(1e-6));
        self
    }

    /// Set gain-map encoding gamma (`> 0.0`).
    #[inline]
    #[must_use]
    pub fn with_gamma(mut self, gamma: f32) -> Self {
        self.gamma = gamma;
        self
    }

    /// Set linear base & alternate offsets.
    #[inline]
    #[must_use]
    pub fn with_offsets(mut self, base_offset: f32, alternate_offset: f32) -> Self {
        self.base_offset = base_offset;
        self.alternate_offset = alternate_offset;
        self
    }

    /// Set base and alternate HDR headrooms in log₂ stops.
    #[inline]
    #[must_use]
    pub fn with_headroom_stops(mut self, base_stops: f32, alternate_stops: f32) -> Self {
        self.base_hdr_headroom_stops = base_stops;
        self.alternate_hdr_headroom_stops = alternate_stops;
        self
    }

    /// Set base and alternate HDR headrooms from linear boost ratios (`1.0` → `0.0` stops).
    #[inline]
    #[must_use]
    pub fn with_headroom_boost_linear(mut self, base_boost: f32, alternate_boost: f32) -> Self {
        self.base_hdr_headroom_stops = display_boost_to_headroom_stops(base_boost);
        self.alternate_hdr_headroom_stops = display_boost_to_headroom_stops(alternate_boost);
        self
    }

    /// Choose whether gain is computed in `Base` or `Alternate` linear primaries.
    #[inline]
    #[must_use]
    pub fn with_application_space(mut self, space: GainMapColorSpace) -> Self {
        self.application_space = space;
        self
    }

    /// Enable 2-pass content-fit grid narrowing to the observed content gain range.
    #[inline]
    #[must_use]
    pub fn with_content_fit(mut self, content_fit: bool) -> Self {
        self.content_fit = content_fit;
        self
    }

    /// Set conversion policy used to linearize base and alternate images.
    #[inline]
    #[must_use]
    pub fn with_policy(mut self, policy: ConvertPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Build the exact [`GainMapMetadata`] matching this configuration's quantization grid.
    #[inline(never)]
    pub fn to_metadata(&self) -> Result<GainMapMetadata, At<ConvertError>> {
        if !self.min_gain_stops.is_finite()
            || !self.max_gain_stops.is_finite()
            || self.max_gain_stops < self.min_gain_stops
            || !self.gamma.is_finite()
            || self.gamma <= 0.0
            || !self.base_offset.is_finite()
            || !self.alternate_offset.is_finite()
            || !self.base_hdr_headroom_stops.is_finite()
            || !self.alternate_hdr_headroom_stops.is_finite()
            || self.base_hdr_headroom_stops < 0.0
            || self.alternate_hdr_headroom_stops < 0.0
        {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let comp = GainMapComponent::new(
            signed_fraction_from_f32(self.min_gain_stops),
            signed_fraction_from_f32(self.max_gain_stops),
            unsigned_fraction_from_f32(self.gamma),
            signed_fraction_from_f32(self.base_offset),
            signed_fraction_from_f32(self.alternate_offset),
        )
        .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
        let channels = if self.multi_channel {
            GainMapChannels::PerChannel([comp; 3])
        } else {
            GainMapChannels::Shared(comp)
        };
        let h_base = unsigned_fraction_from_f32(self.base_hdr_headroom_stops);
        let h_alt = unsigned_fraction_from_f32(self.alternate_hdr_headroom_stops);
        GainMapMetadata::new(channels, h_base, h_alt, self.application_space)
            .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))
    }

    fn gain_map_spec(&self) -> Result<PixelFormat, At<ConvertError>> {
        let layout = match (self.sample_type, self.multi_channel) {
            (SampleType::U8, false) => SampleLayout::GRAY8,
            (SampleType::U8, true) => SampleLayout::RGB8,
            (SampleType::U16, false) => SampleLayout::GRAY16,
            (SampleType::U16, true) => SampleLayout::RGB16,
            _ => return Err(err_at(ConvertError::UnsupportedRoute)),
        }
        .try_with_packing(self.packing)
        .map_err(|e| err_at(zenpixels::ColorError::Layout(e).into()))?;
        let spec = PixelFormat::new(
            layout,
            ColorSpace::untagged(if self.multi_channel { 3 } else { 1 }, AlphaMode::None),
        )
        .map_err(|e| err_at((*e.error()).into()))?;
        validate_gain_map_spec(&spec)?;
        Ok(spec)
    }
}

/// Interleaved channel layout for linear `f32` row buffers passed to
/// [`GainMapRowExtractor::encode_row_linear_f32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LinearInputChannels {
    /// 3-channel packed linear RGB (`[R, G, B, ...]`).
    Rgb = 3,
    /// 4-channel packed linear RGBA (`[R, G, B, A, ...]`; alpha lane is ignored).
    Rgba = 4,
}

impl LinearInputChannels {
    /// Number of `f32` elements per pixel (`3` or `4`).
    #[inline]
    #[must_use]
    pub const fn stride(self) -> usize {
        self as usize
    }
}

/// Row-streaming linear-f32 ISO 21496-1 gain-map encoder.
#[derive(Clone, Debug)]
pub struct GainMapRowExtractor {
    metadata: GainMapMetadata,
    multichannel: bool,
    sign: f32,
    luma: [f32; 3],
    min_g: [f32; 3],
    span_g: [f32; 3],
    gamma: [f32; 3],
    k_base: [f32; 3],
    k_alt: [f32; 3],
    observed_min_stops: f32,
    observed_max_stops: f32,
}

impl GainMapRowExtractor {
    /// Construct a row extractor using exact [`GainMapMetadata`] and custom primaries.
    #[inline(never)]
    pub fn new_custom(
        metadata: GainMapMetadata,
        app_primaries: zenpixels::CustomPrimaries,
    ) -> Result<Self, At<ConvertError>> {
        Self::new_with_luma(metadata, app_primaries.luma_weights())
    }

    /// Construct a row extractor using exact [`GainMapMetadata`] and application primaries.
    #[inline(never)]
    pub fn new(
        metadata: GainMapMetadata,
        app_primaries: Primaries,
    ) -> Result<Self, At<ConvertError>> {
        Self::new_with_luma(metadata, app_primaries.luma_weights())
    }

    fn new_with_luma(metadata: GainMapMetadata, luma: [f32; 3]) -> Result<Self, At<ConvertError>> {
        if !metadata.is_valid() {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        let direction = metadata
            .direction()
            .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
        let sign = match direction {
            GainMapDirection::Forward => 1.0_f32,
            GainMapDirection::Reverse => -1.0_f32,
        };
        let mut min_g = [0.0f32; 3];
        let mut span_g = [0.0f32; 3];
        let mut gamma = [1.0f32; 3];
        let mut k_base = [0.0f32; 3];
        let mut k_alt = [0.0f32; 3];
        for c in 0..3 {
            let comp = metadata.channel(c);
            min_g[c] = comp.min_gain_stops().to_f32();
            span_g[c] = comp.max_gain_stops().to_f32() - min_g[c];
            gamma[c] = comp.gamma().to_f32();
            k_base[c] = comp.base_offset().to_f32();
            k_alt[c] = comp.alternate_offset().to_f32();
        }
        Ok(Self {
            multichannel: metadata.channels().is_multichannel(),
            metadata,
            sign,
            luma,
            min_g,
            span_g,
            gamma,
            k_base,
            k_alt,
            observed_min_stops: f32::INFINITY,
            observed_max_stops: f32::NEG_INFINITY,
        })
    }

    /// Construct a row extractor from a [`GainMapExtractConfig`] and application primaries.
    pub fn from_config(
        config: &GainMapExtractConfig,
        app_primaries: Primaries,
    ) -> Result<Self, At<ConvertError>> {
        Self::new(config.to_metadata()?, app_primaries)
    }

    /// Quantize one row of paired linear RGB(A) `f32` pixels (`input_channels`:
    /// [`LinearInputChannels::Rgb`] or [`LinearInputChannels::Rgba`])
    /// into packed gain-map sample bytes matching `gain_map_layout` (`U8` or `U16`,
    /// `Full`/`Lsb`/`Msb`, `Gray`/`Rgb`/`Generic(1|3)`).
    ///
    /// Computes exact `f64` signed-offset ratios `(alt + k_alt) / (base + k_base)` without
    /// near-black floor clamping.
    #[inline(never)]
    pub fn encode_row_linear_f32(
        &mut self,
        base_linear: &[f32],
        alt_linear: &[f32],
        input_channels: LinearInputChannels,
        gain_map_layout: SampleLayout,
        dst_row: &mut [u8],
    ) -> Result<(), At<ConvertError>> {
        let channels = input_channels.stride();
        let gm_layout = gain_map_layout;
        #[allow(clippy::manual_is_multiple_of)]
        if base_linear.len() != alt_linear.len() || base_linear.len() % channels != 0 {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        let gm_ch = gm_layout.channels();
        if !matches!(gm_layout.sample(), SampleType::U8 | SampleType::U16)
            || !matches!(
                gm_layout.packing(),
                BitPacking::Full | BitPacking::Lsb { .. } | BitPacking::Msb { .. }
            )
            || !is_valid_gain_map_order(gm_layout.order())
            || !matches!(gm_ch, 1 | 3)
        {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        // Per-channel ISO 21496-1 metadata requires a 3-channel gain map; shared 1-record
        // metadata is valid for BOTH 1-channel and 3-channel gain maps!
        if self.multichannel && gm_ch != 3 {
            return Err(err_at(ConvertError::UnsupportedRoute));
        }
        PixelFormat::new(
            gm_layout,
            ColorSpace::untagged(gm_ch as u8, AlphaMode::None),
        )
        .map_err(|e| err_at((*e.error()).into()))?;

        let pixels = base_linear.len() / channels;
        let need_bytes = pixels
            .checked_mul(gm_layout.bytes_per_pixel())
            .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
        if dst_row.len() < need_bytes {
            return Err(err_at(ConvertError::DimensionMismatch));
        }

        self.process_row(
            base_linear,
            alt_linear,
            channels,
            gm_layout,
            RowGainOutput::Encode(dst_row),
        );
        Ok(())
    }

    fn process_row(
        &mut self,
        base: &[f32],
        alternate: &[f32],
        channels: usize,
        layout: SampleLayout,
        mut output: RowGainOutput<'_>,
    ) {
        let gm_channels = layout.channels();
        let max_code = layout.packing().max_code(layout.sample(), 0).max(1);
        let mut observed_min = self.observed_min_stops;
        let mut observed_max = self.observed_max_stops;
        let mut emit = |index: usize, channel: usize, log: f32| {
            let lo = self.min_g[channel];
            let span = self.span_g[channel];
            let bounded = gain_for_grid(log, lo, lo + span);
            observed_min = observed_min.min(bounded);
            observed_max = observed_max.max(bounded);
            match &mut output {
                RowGainOutput::Encode(dst) => {
                    let code = quantize_log2_gain(
                        bounded,
                        lo,
                        span,
                        self.gamma[channel],
                        max_code,
                        max_code as f32,
                    );
                    write_gm_code(layout, dst, index, channel, code);
                }
                RowGainOutput::Measure(Some(cache)) => cache[index] = log,
                RowGainOutput::Measure(None) => {}
            }
        };
        for (x, (base, alt)) in base
            .chunks_exact(channels)
            .zip(alternate.chunks_exact(channels))
            .enumerate()
        {
            if gm_channels == 3 {
                for c in 0..3 {
                    emit(
                        x * 3 + c,
                        c,
                        compute_log2_ratio(
                            self.sign,
                            base[c],
                            alt[c],
                            self.k_base[c],
                            self.k_alt[c],
                        ),
                    );
                }
            } else {
                let [r, g, b] = self.luma;
                let lb = r * base[0] + g * base[1] + b * base[2];
                let la = r * alt[0] + g * alt[1] + b * alt[2];
                emit(
                    x,
                    0,
                    compute_log2_ratio(self.sign, lb, la, self.k_base[0], self.k_alt[0]),
                );
            }
        }
        self.observed_min_stops = observed_min;
        self.observed_max_stops = observed_max;
    }

    fn encode_measured_row(&self, logs: &[f32], layout: SampleLayout, dst: &mut [u8]) {
        let channels = layout.channels();
        let max_code = layout.packing().max_code(layout.sample(), 0).max(1);
        for (x, logs) in logs.chunks_exact(channels).enumerate() {
            for (c, &log) in logs.iter().enumerate() {
                let min = self.min_g[c];
                let span = self.span_g[c];
                let log = gain_for_grid(log, min, min + span);
                let code =
                    quantize_log2_gain(log, min, span, self.gamma[c], max_code, max_code as f32);
                write_gm_code(layout, dst, x * channels + c, c, code);
            }
        }
    }

    /// Observe the `(min_log2_stops, max_log2_stops)` gain range accumulated across all
    /// rows encoded so far (`None` if zero pixels were processed).
    #[inline]
    #[must_use]
    pub fn observed_gain_stops(&self) -> Option<(f32, f32)> {
        if self.observed_min_stops.is_finite() && self.observed_max_stops.is_finite() {
            Some((self.observed_min_stops, self.observed_max_stops))
        } else {
            None
        }
    }

    /// Return the exact [`GainMapMetadata`] matching the encoded bytes.
    #[inline]
    #[must_use]
    pub fn metadata(&self) -> GainMapMetadata {
        self.metadata.clone()
    }

    /// Build [`GainMapMetadata`] for the encoded bytes, optionally widening
    /// `alternate_hdr_headroom` (in Forward mode) if observed content gain exceeded the
    /// configured alternate headroom (matching `ultrahdr-core`'s contract `#33`).
    #[must_use]
    pub fn build_metadata_widening_headroom(&self) -> GainMapMetadata {
        let mut out = self.metadata.clone();
        if self.sign > 0.0
            && self.observed_max_stops.is_finite()
            && self.observed_max_stops > out.alternate_hdr_headroom().to_f32()
        {
            let grid_lo = self.min_g[0].min(self.min_g[1]).min(self.min_g[2]);
            let grid_hi = (self.min_g[0] + self.span_g[0])
                .max(self.min_g[1] + self.span_g[1])
                .max(self.min_g[2] + self.span_g[2]);
            let clamped = self.observed_max_stops.clamp(grid_lo, grid_hi);
            if clamped > out.alternate_hdr_headroom().to_f32() {
                let candidate = unsigned_fraction_from_f32(clamped);
                let base_h = out.base_hdr_headroom();
                if let Some(updated) = out.clone().with_headrooms(base_h, candidate) {
                    out = updated;
                }
            }
        }
        out
    }
}

enum RowGainOutput<'a> {
    Measure(Option<&'a mut [f32]>),
    Encode(&'a mut [u8]),
}

/// A degenerate ratio uses the corresponding endpoint of the *encoding*
/// grid. Store an infinity marker so a measured row can use the final grid.
#[inline]
fn gain_for_grid(log: f32, min: f32, max: f32) -> f32 {
    if log == f32::NEG_INFINITY {
        min
    } else if log == f32::INFINITY {
        max
    } else {
        log
    }
}

#[inline]
fn compute_log2_ratio(sign: f32, base: f32, alternate: f32, k_base: f32, k_alt: f32) -> f32 {
    let num = f64::from(alternate) + f64::from(k_alt);
    let den = f64::from(base) + f64::from(k_base);
    if !num.is_finite() || !den.is_finite() {
        return 0.0;
    }
    if num == den {
        return if num == 0.0 { 0.0 } else { 0.0 * sign };
    }
    if (num > 0.0 && den > 0.0) || (num < 0.0 && den < 0.0) {
        return ((f64::from(sign) * libm::log2(num / den)) as f32)
            .clamp(-MAX_LOG2_GAIN, MAX_LOG2_GAIN);
    }
    if (num > den) == (sign > 0.0) {
        f32::INFINITY
    } else {
        f32::NEG_INFINITY
    }
}

#[inline(always)]
fn quantize_log2_gain(
    log2_r: f32,
    min_g: f32,
    span_g: f32,
    gamma: f32,
    max_code: u32,
    max_f: f32,
) -> u32 {
    let norm = if span_g.abs() < 1e-12 {
        0.0
    } else {
        ((log2_r - min_g) / span_g).clamp(0.0, 1.0)
    };
    let encoded = if (gamma - 1.0).abs() < 1e-7 {
        norm
    } else {
        libm::powf(norm, gamma)
    };
    ((encoded * max_f + 0.5) as u32).min(max_code)
}

#[inline(always)]
fn write_gm_code(layout: SampleLayout, dst: &mut [u8], elem_idx: usize, comp: usize, code: u32) {
    let packed = layout.packing().pack_code(layout.sample(), comp, code);
    match layout.sample() {
        SampleType::U8 => dst[elem_idx] = packed as u8,
        SampleType::U16 => {
            let o = elem_idx * 2;
            dst[o..o + 2].copy_from_slice(&(packed as u16).to_ne_bytes());
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Whole-image extraction (zero base copy + subsampling + 2-pass content-fit)
// ---------------------------------------------------------------------------

/// Extract only the numeric gain-map [`PixelBuf`] and exact [`GainMapMetadata`] from
/// borrowed `base_src` and `alternate_src` views without duplicating the base raster,
/// observing optional cooperative cancellation and progress via `pulse` (pass `None`
/// when not needed).
pub fn extract_gain_map_only(
    base_src: &PixelView<'_>,
    alternate_src: &PixelView<'_>,
    config: &GainMapExtractConfig,
    pulse: Option<&dyn Pulse>,
) -> Result<(PixelBuf, GainMapMetadata), At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;
    let scale = config.scale_factor.max(1);
    if config.content_fit {
        let initial_meta = config.to_metadata()?;
        let gm_spec = config.gain_map_spec()?;
        if let Some(p) = pulse {
            let out_rows = u64::from(base_src.height().div_ceil(u32::from(scale)));
            return Stages::new(
                p,
                &[
                    PhaseSpec::new("gainmap-measure", 1, Total::Exact(out_rows)).units("rows"),
                    PhaseSpec::new("gainmap-encode", 1, Total::Exact(out_rows)).units("rows"),
                ],
            )
            .complete_with_classified(is_stop_at, |stages| {
                let (_, observed) = stages.run_classified(is_stop_at, |st| {
                    extract_gain_map_internal(
                        base_src,
                        alternate_src,
                        &initial_meta,
                        scale,
                        config.downsample,
                        gm_spec.clone(),
                        &config.policy,
                        Some(st),
                        true,
                        None,
                    )
                })?;
                let fitted = content_fit_config(config, observed);
                let fitted_meta = fitted.to_metadata()?;
                let fitted_spec = fitted.gain_map_spec()?;
                let (buf, _) = stages.run_classified(is_stop_at, |st| {
                    extract_gain_map_internal(
                        base_src,
                        alternate_src,
                        &fitted_meta,
                        fitted.scale_factor.max(1),
                        fitted.downsample,
                        fitted_spec,
                        &fitted.policy,
                        Some(st),
                        false,
                        None,
                    )
                })?;
                Ok((buf, fitted_meta))
            });
        }
        let mut measured = if config.downsample == GainMapDownsample::Box && scale >= 4 {
            MeasuredGainRows::try_new(base_src, scale, gm_spec.layout().channels())
        } else {
            None
        };
        let (_, observed) = extract_gain_map_internal(
            base_src,
            alternate_src,
            &initial_meta,
            scale,
            config.downsample,
            gm_spec,
            &config.policy,
            None,
            true,
            measured.as_mut(),
        )?;
        let fitted = content_fit_config(config, observed);
        let fitted_meta = fitted.to_metadata()?;
        if let Some(measured) = measured {
            let buf = measured.encode(
                &fitted_meta,
                fitted.gain_map_spec()?,
                base_src.orientation(),
            )?;
            return Ok((buf, fitted_meta));
        }
        let (buf, _) = extract_gain_map_internal(
            base_src,
            alternate_src,
            &fitted_meta,
            fitted.scale_factor.max(1),
            fitted.downsample,
            fitted.gain_map_spec()?,
            &fitted.policy,
            None,
            false,
            None,
        )?;
        return Ok((buf, fitted_meta));
    }

    let meta = config.to_metadata()?;
    let (buf, _) = extract_gain_map_internal(
        base_src,
        alternate_src,
        &meta,
        scale,
        config.downsample,
        config.gain_map_spec()?,
        &config.policy,
        pulse,
        false,
        None,
    )?;
    Ok((buf, meta))
}

fn content_fit_config(
    config: &GainMapExtractConfig,
    observed: Option<(f32, f32)>,
) -> GainMapExtractConfig {
    let mut out = config.clone();
    let Some((obs_min, obs_max)) = observed else {
        return out;
    };
    if !obs_min.is_finite() || !obs_max.is_finite() {
        return out;
    }
    let hi_bound = config.max_gain_stops;
    let lo_bound = config.min_gain_stops;
    let top = obs_max.clamp(lo_bound, hi_bound);
    let bottom = obs_min.clamp(lo_bound, top);
    let (bottom, top) = if top - bottom < CONTENT_FIT_MIN_SPAN_STOPS {
        let widened_top = (bottom + CONTENT_FIT_MIN_SPAN_STOPS).min(hi_bound);
        if widened_top - bottom >= CONTENT_FIT_MIN_SPAN_STOPS - 1e-6 {
            (bottom, widened_top)
        } else {
            (
                (widened_top - CONTENT_FIT_MIN_SPAN_STOPS).max(lo_bound),
                widened_top,
            )
        }
    } else {
        (bottom, top)
    };
    out.min_gain_stops = bottom;
    out.max_gain_stops = top;
    out
}

/// Extract an ISO 21496-1 [`ImageBuf`] at 1:1 resolution from `base_src` and
/// `alternate_src` using exact caller-supplied `metadata` verbatim.
///
/// For subsampled maps, content-fit grids, 10/12-bit maps, or avoiding a base buffer copy,
/// use [`extract_gain_map_only`].
pub fn extract_gain_map(
    base_src: &PixelView<'_>,
    alternate_src: &PixelView<'_>,
    metadata: GainMapMetadata,
) -> Result<ImageBuf, At<ConvertError>> {
    extract_gain_map_with_pulse(base_src, alternate_src, metadata, None)
}

/// Extract an ISO 21496-1 [`ImageBuf`] at 1:1 resolution with optional cooperative
/// cancellation and progress via `pulse` (pass `None` when not needed).
pub fn extract_gain_map_with_pulse(
    base_src: &PixelView<'_>,
    alternate_src: &PixelView<'_>,
    metadata: GainMapMetadata,
    pulse: Option<&dyn Pulse>,
) -> Result<ImageBuf, At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;
    let gm_spec = if metadata.channels().is_multichannel() {
        PixelFormat::new(SampleLayout::RGB8, ColorSpace::untagged(3, AlphaMode::None))
            .map_err(|e| err_at((*e.error()).into()))?
    } else {
        PixelFormat::new(
            SampleLayout::GRAY8,
            ColorSpace::untagged(1, AlphaMode::None),
        )
        .map_err(|e| err_at((*e.error()).into()))?
    };
    let (mut gain_buf, _) = extract_gain_map_internal(
        base_src,
        alternate_src,
        &metadata,
        1,
        GainMapDownsample::Point,
        gm_spec,
        &ConvertPolicy::working_linear(),
        pulse,
        false,
        None,
    )?;

    let base_owned = base_src
        .to_tight_buf()
        .map_err(|e| err_at((*e.error()).into()))?;
    gain_buf.set_orientation(base_src.orientation());
    let alt_color = if metadata.application_space() == GainMapColorSpace::Alternate
        || alternate_src.format().color() != base_src.format().color()
    {
        Some(alternate_src.format().color().clone())
    } else {
        None
    };
    ImageBuf::with_gain_map(base_owned, gain_buf, metadata, alt_color)
        .map_err(|e| err_at((*e.error()).into()))
}

// Reuse measured gains between the two passes when the reduced grid fits
// in a bounded cache. Large maps and cancellable streaming keep the
// original two-pass row pipeline and its O(width) working memory.
struct MeasuredGainRows {
    rows: Vec<f32>,
    width: u32,
    height: u32,
}

impl MeasuredGainRows {
    fn try_new(base: &PixelView<'_>, scale: u8, channels: usize) -> Option<Self> {
        const MAX_CACHE_BYTES: usize = 16 * 1024 * 1024;
        let width = base.width().div_ceil(u32::from(scale));
        let height = base.height().div_ceil(u32::from(scale));
        let samples = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(channels)?;
        if samples > MAX_CACHE_BYTES / size_of::<f32>() {
            return None;
        }
        Some(Self {
            rows: alloc_f32(samples).ok()?,
            width,
            height,
        })
    }

    #[inline(never)]
    fn encode(
        self,
        metadata: &GainMapMetadata,
        format: PixelFormat,
        orientation: Orientation,
    ) -> Result<PixelBuf, At<ConvertError>> {
        let layout = format.layout();
        let mut output = PixelBuf::new(self.width, self.height, format)
            .map_err(|e| err_at((*e.error()).into()))?
            .with_orientation(orientation);
        let extractor = GainMapRowExtractor::new_with_luma(metadata.clone(), [0.0; 3])?;
        for (y, row) in self
            .rows
            .chunks_exact(self.width as usize * layout.channels())
            .enumerate()
        {
            extractor.encode_measured_row(row, layout, output.row_mut(y as u32));
        }
        Ok(output)
    }
}

type ObservedGainRange = Option<(f32, f32)>;

#[inline(never)]
fn extraction_row_plan(
    source: &PixelFormat,
    linear_rgb: &PixelFormat,
    app_primaries: crate::plan::RgbPrimaries,
    base_white: DiffuseWhite,
    policy: &ConvertPolicy,
    pulse: Option<&dyn Pulse>,
) -> Result<(RowPlan, bool), At<ConvertError>> {
    // Keep straight alpha through the conversion to use the existing packed
    // sRGB and F16 row kernels. Discard it when collecting RGB for gain math.
    let keep_alpha = source.layout().order() == ChannelOrder::Rgba
        && color_alpha_mode(source.color()) == AlphaMode::Straight
        && matches!(source.layout().sample(), SampleType::U8 | SampleType::F16);
    let linear_rgba;
    let destination = if keep_alpha {
        linear_rgba = PixelFormat::new(
            SampleLayout::RGBAF32,
            app_primaries.to_color_space(
                Transfer::Linear,
                SignalRange::Full,
                AlphaMode::Straight,
                Some(base_white),
            ),
        )
        .map_err(|e| err_at((*e.error()).into()))?;
        &linear_rgba
    } else {
        linear_rgb
    };
    Ok((
        RowPlan::build_with_pulse(source, destination, policy, None, pulse)?,
        keep_alpha,
    ))
}

#[inline(never)]
fn convert_extraction_row(
    (plan, keep_alpha): &(RowPlan, bool),
    y: u32,
    src: &PixelView<'_>,
    rgb: &mut [f32],
    rgba: &mut [f32],
) -> Result<(), At<ConvertError>> {
    let destination = if *keep_alpha { &mut *rgba } else { &mut *rgb };
    plan.convert_row_at(
        y,
        src.row(y),
        bytemuck::cast_slice_mut(destination),
        src.width(),
    )?;
    if *keep_alpha {
        for (out, input) in rgb
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(rgba.as_chunks::<4>().0)
        {
            *out = [input[0], input[1], input[2]];
        }
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn extract_gain_map_internal(
    base_src: &PixelView<'_>,
    alternate_src: &PixelView<'_>,
    metadata: &GainMapMetadata,
    scale_factor: u8,
    downsample: GainMapDownsample,
    gm_spec: PixelFormat,
    base_policy: &ConvertPolicy,
    pulse: Option<&dyn Pulse>,
    measure_only: bool,
    mut measured_box_rows: Option<&mut MeasuredGainRows>,
) -> Result<(PixelBuf, ObservedGainRange), At<ConvertError>> {
    let pulse = live_pulse(pulse);
    check_pulse(pulse)?;
    let w = base_src.width();
    let h = base_src.height();
    if w == 0 || h == 0 || alternate_src.width() != w || alternate_src.height() != h {
        return Err(err_at(ConvertError::DimensionMismatch));
    }
    if base_src.orientation() != alternate_src.orientation() {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    if !metadata.is_valid() {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    let _ = metadata
        .direction()
        .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;

    let (base_primaries, base_white_opt) = resolve_linear_rgb_primaries(base_src.format().color())
        .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
    let base_white = base_white_opt
        .or(base_policy.diffuse_white)
        .unwrap_or(DiffuseWhite::BT2408);

    let app_primaries = match metadata.application_space() {
        GainMapColorSpace::Base => base_primaries,
        GainMapColorSpace::Alternate => {
            resolve_linear_rgb_primaries(alternate_src.format().color())
                .map(|(p, _)| p)
                .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?
        }
        _ => return Err(err_at(ConvertError::UnsupportedRoute)),
    };

    let linear_rgb = PixelFormat::new(
        SampleLayout::RGBF32,
        app_primaries.to_color_space(
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::None,
            Some(base_white),
        ),
    )
    .map_err(|e| err_at((*e.error()).into()))?;
    let policy = base_policy
        .clone()
        .with_diffuse_white(base_white)
        .with_alpha(AlphaPolicy::DiscardUnchecked);
    let base_plan = extraction_row_plan(
        base_src.format(),
        &linear_rgb,
        app_primaries,
        base_white,
        &policy,
        pulse,
    )?;
    let alt_plan = extraction_row_plan(
        alternate_src.format(),
        &linear_rgb,
        app_primaries,
        base_white,
        &policy,
        pulse,
    )?;
    let mut rgba = if base_plan.1 || alt_plan.1 {
        alloc_f32(
            (w as usize)
                .checked_mul(4)
                .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?,
        )?
    } else {
        Vec::new()
    };

    let scale = u32::from(scale_factor.max(1));
    let gm_w = w.div_ceil(scale);
    let gm_h = h.div_ceil(scale);

    let mut extractor =
        GainMapRowExtractor::new_with_luma(metadata.clone(), app_primaries.luma_weights())?;
    let mut gain_buf = if measure_only {
        PixelBuf::new(1, 1, gm_spec.clone()).map_err(|e| err_at((*e.error()).into()))?
    } else {
        PixelBuf::new(gm_w, gm_h, gm_spec.clone())
            .map_err(|e| err_at((*e.error()).into()))?
            .with_orientation(base_src.orientation())
    };

    let row_floats = (w as usize)
        .checked_mul(3)
        .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
    let gm_floats = (gm_w as usize)
        .checked_mul(3)
        .ok_or_else(|| err_at(ConvertError::DimensionMismatch))?;
    let mut base_row = alloc_f32(row_floats)?;
    let mut alt_row = alloc_f32(row_floats)?;

    if scale == 1 {
        let mut gm_v = gain_buf.as_view_mut();
        for y in 0..h {
            convert_extraction_row(&base_plan, y, base_src, &mut base_row, &mut rgba)?;
            convert_extraction_row(&alt_plan, y, alternate_src, &mut alt_row, &mut rgba)?;
            let output = if measure_only {
                RowGainOutput::Measure(None)
            } else {
                RowGainOutput::Encode(gm_v.row_mut(y))
            };
            extractor.process_row(&base_row, &alt_row, 3, gm_spec.layout(), output);
            step_pulse(pulse, 1)?;
        }
        return Ok((gain_buf, extractor.observed_gain_stops()));
    }

    // Subsampled extraction (scale > 1)
    let mut gm_base_row = alloc_f32(gm_floats)?;
    let mut gm_alt_row = alloc_f32(gm_floats)?;
    let mut gm_v = gain_buf.as_view_mut();

    match downsample {
        GainMapDownsample::Point => {
            for gy in 0..gm_h {
                let y = (gy * scale + scale / 2).min(h - 1);
                convert_extraction_row(&base_plan, y, base_src, &mut base_row, &mut rgba)?;
                convert_extraction_row(&alt_plan, y, alternate_src, &mut alt_row, &mut rgba)?;
                for gx in 0..gm_w as usize {
                    let sx = ((gx as u32 * scale + scale / 2).min(w - 1)) as usize * 3;
                    let dx = gx * 3;
                    gm_base_row[dx..dx + 3].copy_from_slice(&base_row[sx..sx + 3]);
                    gm_alt_row[dx..dx + 3].copy_from_slice(&alt_row[sx..sx + 3]);
                }
                let output = if measure_only {
                    RowGainOutput::Measure(None)
                } else {
                    RowGainOutput::Encode(gm_v.row_mut(gy))
                };
                extractor.process_row(&gm_base_row, &gm_alt_row, 3, gm_spec.layout(), output);
                step_pulse(pulse, 1)?;
            }
        }
        GainMapDownsample::Box => {
            for gy in 0..gm_h {
                let y0 = gy * scale;
                let y1 = (y0 + scale).min(h);
                let rows_in_box = (y1 - y0).max(1) as f32;
                gm_base_row.fill(0.0);
                gm_alt_row.fill(0.0);
                for y in y0..y1 {
                    convert_extraction_row(&base_plan, y, base_src, &mut base_row, &mut rgba)?;
                    convert_extraction_row(&alt_plan, y, alternate_src, &mut alt_row, &mut rgba)?;
                    accumulate_box_row(&base_row, scale as usize, &mut gm_base_row);
                    accumulate_box_row(&alt_row, scale as usize, &mut gm_alt_row);
                }
                let inv_y = 1.0 / rows_in_box;
                for v in &mut gm_base_row {
                    *v *= inv_y;
                }
                for v in &mut gm_alt_row {
                    *v *= inv_y;
                }
                let output = if measure_only {
                    let cache = measured_box_rows.as_deref_mut().map(|measured| {
                        let row_len = gm_w as usize * gm_spec.layout().channels();
                        &mut measured.rows[gy as usize * row_len..(gy as usize + 1) * row_len]
                    });
                    RowGainOutput::Measure(cache)
                } else {
                    RowGainOutput::Encode(gm_v.row_mut(gy))
                };
                extractor.process_row(&gm_base_row, &gm_alt_row, 3, gm_spec.layout(), output);
                step_pulse(pulse, 1)?;
            }
        }
        GainMapDownsample::Bilinear => {
            let hw = AxisWeights::try_new(
                w,
                gm_w,
                GainMapResample::Bilinear,
                MAX_EXTRACT_RESAMPLE_TAPS,
            )
            .map_err(err_at)?;
            let vw = AxisWeights::try_new(
                h,
                gm_h,
                GainMapResample::Bilinear,
                MAX_EXTRACT_RESAMPLE_TAPS,
            )
            .map_err(err_at)?;
            for gy in 0..gm_h {
                let (y_left, y_ws) = vw.taps(gy as usize);
                gm_base_row.fill(0.0);
                gm_alt_row.fill(0.0);
                for (yt, &wy) in y_ws.iter().enumerate() {
                    let y = y_left + yt as u32;
                    convert_extraction_row(&base_plan, y, base_src, &mut base_row, &mut rgba)?;
                    convert_extraction_row(&alt_plan, y, alternate_src, &mut alt_row, &mut rgba)?;
                    for gx in 0..gm_w as usize {
                        let (x_left, x_ws) = hw.taps(gx);
                        let xl = x_left as usize;
                        let mut br = 0.0f32;
                        let mut bg = 0.0f32;
                        let mut bb = 0.0f32;
                        let mut ar = 0.0f32;
                        let mut ag = 0.0f32;
                        let mut ab = 0.0f32;
                        for (xt, &wx) in x_ws.iter().enumerate() {
                            let o = (xl + xt) * 3;
                            br += base_row[o] * wx;
                            bg += base_row[o + 1] * wx;
                            bb += base_row[o + 2] * wx;
                            ar += alt_row[o] * wx;
                            ag += alt_row[o + 1] * wx;
                            ab += alt_row[o + 2] * wx;
                        }
                        let d = gx * 3;
                        gm_base_row[d] += br * wy;
                        gm_base_row[d + 1] += bg * wy;
                        gm_base_row[d + 2] += bb * wy;
                        gm_alt_row[d] += ar * wy;
                        gm_alt_row[d + 1] += ag * wy;
                        gm_alt_row[d + 2] += ab * wy;
                    }
                }
                let output = if measure_only {
                    RowGainOutput::Measure(None)
                } else {
                    RowGainOutput::Encode(gm_v.row_mut(gy))
                };
                extractor.process_row(&gm_base_row, &gm_alt_row, 3, gm_spec.layout(), output);
                step_pulse(pulse, 1)?;
            }
        }
    }

    Ok((gain_buf, extractor.observed_gain_stops()))
}

// Average each horizontal tile before accumulating it vertically. Keeping
// this order preserves byte parity with the row extractor at grid boundaries.
#[inline(never)]
fn accumulate_box_row(src: &[f32], scale: usize, dst: &mut [f32]) {
    for (out, tile) in dst
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<3>().0.chunks(scale))
    {
        let mut sum = [0.0f32; 3];
        for &[r, g, b] in tile {
            sum[0] += r;
            sum[1] += g;
            sum[2] += b;
        }
        let inv_len = 1.0 / tile.len() as f32;
        for c in 0..3 {
            out[c] += sum[c] * inv_len;
        }
    }
}

fn resolve_linear_rgb_primaries(
    color: &ColorSpace,
) -> Option<(crate::plan::RgbPrimaries, Option<DiffuseWhite>)> {
    use crate::plan::RgbPrimaries;
    match color {
        ColorSpace::Rgb {
            primaries,
            diffuse_white,
            ..
        } if *primaries != Primaries::Unknown => {
            Some((RgbPrimaries::Standard(*primaries), *diffuse_white))
        }
        ColorSpace::RgbCustom {
            primaries,
            diffuse_white,
            ..
        } => Some((RgbPrimaries::Custom(**primaries), *diffuse_white)),
        ColorSpace::Gray { diffuse_white, .. } => Some((RgbPrimaries::BT709, *diffuse_white)),
        ColorSpace::Icc { profile, .. } => {
            if let Some(id) = zenpixels::icc::IccIdentification::from_icc(profile)
                && id.primaries() != Primaries::Unknown
            {
                return Some((RgbPrimaries::Standard(id.primaries()), None));
            }
            let tag = zenpixels::CicpTag::from_icc(profile)?;
            if let Some(cp) = tag.custom_primaries() {
                return Some((RgbPrimaries::Custom(cp), None));
            }
            let primaries = tag.primaries()?;
            (primaries != Primaries::Unknown).then_some((RgbPrimaries::Standard(primaries), None))
        }
        _ => None,
    }
}

// Older zenpixels versions also admit generic groups with inconsistent
// registration. Never infer a sampling transform for an unregistered map.
fn check_registration(
    base: (u32, u32),
    map: (u32, u32),
    registration: GridRegistration,
) -> Result<(), At<ConvertError>> {
    let expected = if base == map {
        GridRegistration::CoSited
    } else {
        GridRegistration::Proportional
    };
    if registration != expected {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    Ok(())
}

/// Locate the gain-map signal and its interpretation without cloning pixel buffers.
pub(crate) fn image_gain_map<'a>(
    image: &ImageView<'a>,
) -> Result<(ImageSignalView<'a>, GainMapMetadata, Option<ColorSpace>), At<ConvertError>> {
    let dual = image
        .gain_map()
        .ok_or_else(|| err_at(ConvertError::UnsupportedRoute))?;
    check_registration(image.size(), dual.gain_map().size(), dual.registration())?;
    Ok((
        dual.gain_map().clone(),
        dual.metadata().clone(),
        dual.alternate_color().cloned(),
    ))
}

fn bake_raster(
    src: &ImageSignalView<'_>,
    orientation: Orientation,
    pulse: Option<&dyn Pulse>,
) -> Result<PixelBuf, At<ConvertError>> {
    if let Some(packed) = src.as_packed() {
        return orient::apply_orientation_with_pulse(packed, orientation, pulse);
    }
    let format = crate::raster_rows::raster_format(src)?;
    let mut packed = PixelBuf::new(src.width(), src.height(), format.clone())
        .map_err(|e| e.map_error(ConvertError::from))?;
    for y in 0..src.height() {
        check_pulse(pulse)?;
        crate::raster_rows::copy_raster_row(src, y, &format, packed.row_mut(y))?;
    }
    orient::apply_orientation_with_pulse(&packed.as_view(), orientation, pulse)
}

/// Bounded resident gain-map row cache used by both eager and lazy application.
pub(crate) struct RasterGainRows<'s> {
    map: ImageSignalView<'s>,
    format: PixelFormat,
    scratch: AlignedSamples,
    first: u32,
    count: usize,
    row_bytes: usize,
}
impl<'s> RasterGainRows<'s> {
    pub(crate) fn new(map: ImageSignalView<'s>) -> Result<Self, At<ConvertError>> {
        let format = crate::raster_rows::raster_format(&map)?;
        Ok(Self {
            map,
            format,
            scratch: AlignedSamples::zeroed_bytes(0)
                .map_err(|_| err_at(ConvertError::AllocationFailed))?,
            first: 0,
            count: 0,
            row_bytes: 0,
        })
    }
    pub(crate) fn prepare(
        &mut self,
        applier: &GainMapApplier,
        y: u32,
    ) -> Result<(), At<ConvertError>> {
        let (first, count) = if applier.same_size {
            (y, 1)
        } else if let Some(shepard) = &applier.shepard {
            let (first, last) = shepard.rows(y);
            (first, (last - first + 1) as usize)
        } else if applier.is_zero_weight {
            (0, 0)
        } else {
            let mut weights = [0.0; MAX_APPLY_RESAMPLE_TAPS];
            compute_axis_taps_stack(
                applier.gm_h,
                applier.base_h,
                applier.resample,
                y,
                MAX_APPLY_RESAMPLE_TAPS,
                &mut weights,
            )
            .map_err(err_at)?
        };
        self.first = first;
        self.count = count;
        self.row_bytes = self.map.width() as usize * self.format.layout().bytes_per_pixel();
        let len = self
            .row_bytes
            .checked_mul(count)
            .ok_or_else(|| err_at(ConvertError::AllocationFailed))?;
        if self.scratch.len() < len {
            self.scratch = AlignedSamples::zeroed_bytes(len)
                .map_err(|_| err_at(ConvertError::AllocationFailed))?;
        }
        for i in 0..count {
            crate::raster_rows::copy_raster_row(
                &self.map,
                first + i as u32,
                &self.format,
                &mut self.scratch.as_bytes_mut()[i * self.row_bytes..(i + 1) * self.row_bytes],
            )?;
        }
        Ok(())
    }
    pub(crate) fn row(&self, y: u32) -> Result<&[u8], At<ConvertError>> {
        let i = y
            .checked_sub(self.first)
            .ok_or_else(|| err_at(ConvertError::DimensionMismatch))? as usize;
        if i >= self.count {
            return Err(err_at(ConvertError::DimensionMismatch));
        }
        Ok(&self.scratch.as_bytes()[i * self.row_bytes..(i + 1) * self.row_bytes])
    }
}

fn bake_image_signals(
    dual: &ImageView<'_>,
    total: Orientation,
    bake: &mut dyn FnMut(&ImageSignalView<'_>) -> Result<PixelBuf, At<ConvertError>>,
) -> Result<ImageBuf, At<ConvertError>> {
    if total != Orientation::Identity
        && dual
            .groups_iter()
            .any(|g| g.registration() == GridRegistration::Unregistered)
    {
        return Err(err_at(ConvertError::UnsupportedRoute));
    }
    let mut image = ImageBuf::from_primary(bake(&dual.primary())?);
    for group in dual.groups_iter() {
        image
            .add_group(
                group.role().clone(),
                group.registration(),
                bake(group.signal())?,
            )
            .map_err(|e| e.map_error(ConvertError::from))?;
    }
    Ok(image)
}

#[test]
fn reject_missing_or_unregistered_map_before_resampling() {
    let base = PixelBuf::new(8, 6, PixelFormat::RGB8_SRGB).unwrap();
    let image = ImageView::from_primary(base.as_view());
    assert!(matches!(
        image_gain_map(&image).unwrap_err().error(),
        ConvertError::UnsupportedRoute
    ));
    // Older core releases can pass an unregistered group to the converter.
    for registration in [GridRegistration::Unregistered, GridRegistration::CoSited] {
        assert!(matches!(
            check_registration(image.size(), (4, 3), registration)
                .unwrap_err()
                .error(),
            ConvertError::UnsupportedRoute
        ));
    }
}
