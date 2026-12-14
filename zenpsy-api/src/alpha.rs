//! Deterministic linear-light matte alpha normalization for IQA.
//!
//! Quality metrics in `zenpsy-api` reject alpha-bearing inputs rather than
//! silently flattening them onto an arbitrary color. Flattening onto
//! `Color::BLACK` hides dark/shadow alpha corruption because dark pixels
//! composite to near-black regardless of alpha.
//!
//! [`normalize`] passes alpha-free frames through zero-copy
//! ([`NormalizedFrame::is_composited`] is `false`) and converts alpha-bearing
//! SDR frames (both [`AlphaMode::Straight`] and [`AlphaMode::Premultiplied`],
//! packed and planar) row-by-row via `zenpixels-convert` into linear BT.709
//! `RGBF32_LINEAR` composited onto a [`MattePattern`].

use alloc::vec::Vec;
use archmage::{attune, attuned};
use whereat::At;
use zenpixels::{
    AlphaMode, ChromaSiting, ColorSpace, PixelBuf, PixelFormat, PixelViewMut, PlaneRole, Primaries,
    SampleLayout, SampleType, Transfer, formats,
};
use zenpixels_convert::{
    ConvertError, ConvertPolicy, PlanarReconstructionOptions, RowPlan,
    reconstruct_planar_rows_into, reconstructed_planar_format,
};

use crate::frame::admit_orientation;
use crate::{ErrorKind, EvalOpts, FrameView, MetricError, MetricResult, fail};

/// Precomputed 4,096-entry (16 KiB) deterministic linear-light gray noise
/// table in `[0.2, 0.8]`, bit-identical to `zensim`'s alpha background.
const ALPHA_BG_TABLE: [f32; 4096] = {
    let mut table = [0.0f32; 4096];
    let mut i = 0u32;
    while i < 4096 {
        let mut h = i.wrapping_mul(2654435761);
        h ^= h >> 16;
        h = h.wrapping_mul(0x45d9f3b);
        h ^= h >> 16;
        table[i as usize] = 0.2 + (h & 0xFFFF) as f32 * (0.6 / 65535.0);
        i += 1;
    }
    table
};

/// 2,048-entry (8 KiB) `0.15 * sin(2π * i / 2048)` table (`< 0.01 ULP` f32, `no_std`).
const SIN_015_TABLE: [f32; 2048] = {
    let (mut t, mut i) = ([0.0f32; 2048], 0usize);
    while i < 2048 {
        let (q, sign) = match i {
            0..=512 => (i, 1.0),
            513..=1024 => (1024 - i, 1.0),
            1025..=1536 => (i - 1024, -1.0),
            _ => (2048 - i, -1.0),
        };
        let x = (q as f64) * (core::f64::consts::FRAC_PI_2 / 512.0);
        let (x2, mut term, mut sum, mut n) = (x * x, x, x, 1.0);
        while n < 7.0 {
            term *= -x2 / ((2.0 * n) * (2.0 * n + 1.0));
            sum += term;
            n += 1.0;
        }
        t[i] = (0.15 * sign * sum) as f32;
        i += 1;
    }
    t
};

// Exact phase steps (`2^32 = 2π`, nearest-bin `>> 21` -> 0..2048): λ₁ = 64 px @ 22°, λ₂ = 64/1.07 px @ 114°.
const WAVE_K1_X: u32 = 62_222_255;
const WAVE_K1_Y: u32 = 25_139_423;
const WAVE_K2_X: u32 = (-29_206_328i32) as u32;
const WAVE_K2_Y: u32 = 65_598_488;
const WAVE_HALF_BIN: u32 = 1 << 20;
const WAVE_COS_PHASE: u32 = 0x4000_0000 + WAVE_HALF_BIN;

#[inline(always)]
const fn wave_at_phase(p1: u32, p2: u32) -> f32 {
    0.5 + SIN_015_TABLE[(p1 >> 21) as usize] + SIN_015_TABLE[(p2 >> 21) as usize]
}

/// Deterministic linear-light compositing background pattern for
/// alpha-preserving IQA.
///
/// Pass a [`MattePattern`] to [`normalize`] so transparent and
/// semi-transparent frames composite against a reproducible, non-periodic
/// linear-light matte that exposes alpha corruption across both dark shadows
/// and bright highlights.
///
/// Marked `#[non_exhaustive]` so future perceptually calibrated patterns can
/// be added without a breaking change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MattePattern {
    /// Non-separable tilted mesoscale smooth wave in `[0.2, 0.8]` (mean `0.5`,
    /// `λ₁ = 64 px` at `22°` + `λ₂ = 64/1.07 px` at `114°`). Recommended
    /// default: avoids high-frequency contrast-masking collapse in Butteraugli
    /// and improves rank correlation across SSIMULACRA2, Butteraugli, Zensim,
    /// and CVVDP.
    #[default]
    SmoothWave02To08,
    /// Uncorrelated deterministic linear-light gray noise in `[0.2, 0.8]`
    /// (4,096-entry L1 table, bit-identical to `zensim`'s alpha background).
    LinearNoise02To08,
}

impl MattePattern {
    /// Sample this pattern's linear-light gray intensity at full-frame
    /// pixel coordinate `(x, y)`.
    #[inline]
    pub const fn sample_linear(self, x: u32, y: u32) -> f32 {
        match self {
            Self::SmoothWave02To08 => wave_at_phase(
                x.wrapping_mul(WAVE_K1_X)
                    .wrapping_add(y.wrapping_mul(WAVE_K1_Y))
                    .wrapping_add(WAVE_HALF_BIN),
                x.wrapping_mul(WAVE_K2_X)
                    .wrapping_add(y.wrapping_mul(WAVE_K2_Y))
                    .wrapping_add(WAVE_COS_PHASE),
            ),
            Self::LinearNoise02To08 => {
                ALPHA_BG_TABLE[(x ^ y.wrapping_mul(2654435761)) as usize & 0xFFF]
            }
        }
    }
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
enum Inner<'a> {
    Borrowed(FrameView<'a>),
    Owned(PixelBuf),
}

/// Output of [`normalize`]: either a zero-copy borrow of an alpha-free input
/// or an owned linear BT.709 `RGBF32_LINEAR` [`PixelBuf`] composited onto a
/// [`MattePattern`].
#[derive(Clone, Debug)]
pub struct NormalizedFrame<'a>(Inner<'a>);

impl<'a> NormalizedFrame<'a> {
    /// Borrow the normalized frame as a [`FrameView`] for scoring.
    #[inline]
    pub fn as_view(&self) -> FrameView<'_> {
        match &self.0 {
            Inner::Borrowed(v) => v.clone(),
            Inner::Owned(buf) => FrameView::from(buf.as_view()),
        }
    }

    /// `true` if the frame carried alpha and was composited; `false` if passed through zero-copy.
    #[inline]
    pub const fn is_composited(&self) -> bool {
        matches!(self.0, Inner::Owned(_))
    }

    /// Extract the owned composited [`PixelBuf`], or `None` if passed through zero-copy.
    #[inline]
    pub fn into_owned(self) -> Option<PixelBuf> {
        match self.0 {
            Inner::Borrowed(_) => None,
            Inner::Owned(buf) => Some(buf),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlendMode {
    Opaque,
    Straight,
    Premultiplied,
}

#[track_caller]
fn map_convert_err(err: At<ConvertError>) -> At<MetricError> {
    let kind = match err.error() {
        ConvertError::AllocationFailed => ErrorKind::Resource,
        ConvertError::Cancelled(r) => ErrorKind::Stopped(*r),
        ConvertError::DimensionMismatch | ConvertError::Buffer(_) => ErrorKind::InvalidInput,
        _ => ErrorKind::UnsupportedInput,
    };
    MetricError::from_located(kind, err)
}

#[track_caller]
fn validate_color(color: &ColorSpace, has_hdr: bool) -> MetricResult<()> {
    let ok = match color {
        ColorSpace::Rgb {
            primaries,
            transfer,
            ..
        } => {
            *primaries != Primaries::Unknown
                && *transfer != Transfer::Unknown
                && !transfer.is_hdr()
                && (!has_hdr || transfer.is_linear())
        }
        ColorSpace::RgbCustom { transfer, .. } | ColorSpace::Gray { transfer, .. } => {
            *transfer != Transfer::Unknown
                && !transfer.is_hdr()
                && (!has_hdr || transfer.is_linear())
        }
        ColorSpace::Xyz { .. } => true,
        _ => false,
    };
    if !ok {
        return fail(
            MetricError::new(ErrorKind::UnsupportedInput)
                .with_message("unsupported color space or HDR transfer for alpha normalization"),
        );
    }
    Ok(())
}

const fn is_linear_transfer(color: &ColorSpace) -> bool {
    match color {
        ColorSpace::Rgb { transfer, .. }
        | ColorSpace::RgbCustom { transfer, .. }
        | ColorSpace::Gray { transfer, .. } => matches!(*transfer, Transfer::Linear),
        ColorSpace::Xyz { .. } => true,
        _ => false,
    }
}

fn alloc_zeroed<T: bytemuck::Zeroable>(n: usize) -> MetricResult<Vec<T>> {
    bytemuck::allocation::try_zeroed_vec(n)
        .map_err(|_| whereat::at(MetricError::new(ErrorKind::Resource)))
}

fn aligned_f32_row<'a>(
    bytes: &'a [u8],
    scratch: &'a mut Vec<f32>,
    floats: usize,
) -> MetricResult<&'a [f32]> {
    match bytemuck::try_cast_slice::<u8, f32>(bytes) {
        Ok(aligned) => Ok(aligned),
        Err(_) => {
            if scratch.is_empty() {
                *scratch = alloc_zeroed(floats)?;
            }
            bytemuck::cast_slice_mut::<f32, u8>(scratch).copy_from_slice(bytes);
            Ok(scratch.as_slice())
        }
    }
}

const MODE_OPAQUE: u8 = 0;
const MODE_STRAIGHT: u8 = 1;
const MODE_PREMUL: u8 = 2;

/// Fused 8-wide `f32x8` validate + composite row kernel specialized at compile time
/// for blend `MODE` (`0 = Opaque`, `1 = Straight`, `2 = Premultiplied`), pattern (`WAVE`),
/// and float validation (`VAL`). Uses standard IEEE-754 `*` and `+` (no FMA) so every
/// SIMD tier matches scalar bit-for-bit.
/// Returns bitmask: bit 0 = non-finite RGB, bit 1 = non-finite or out-of-range alpha.
#[attune(_v3_t, _neon_t, _wasm128_t, _scalar_t, define(f32x8, i32x8))]
fn blend_row_8x<const MODE: u8, const WAVE: bool, const VAL: bool>(
    token: Token,
    rgba: &[f32],
    out_rgb: &mut [f32],
    gx0: u32,
    gy: u32,
) -> u8 {
    let pixels = rgba.len() / 4;
    let (zero, one) = (f32x8::splat_t(token, 0.0), f32x8::splat_t(token, 1.0));
    let (exp_mask, i32_zero) = (i32x8::splat_t(token, 0x7f80_0000), i32x8::splat_t(token, 0));
    let (mut bad_rgb, mut bad_alpha, mut tail_flags) = (i32_zero, i32_zero, 0u8);
    let (yh, mut i) = (gy.wrapping_mul(2654435761), 0usize);
    let mut p1 = gx0
        .wrapping_mul(WAVE_K1_X)
        .wrapping_add(gy.wrapping_mul(WAVE_K1_Y))
        .wrapping_add(WAVE_HALF_BIN);
    let mut p2 = gx0
        .wrapping_mul(WAVE_K2_X)
        .wrapping_add(gy.wrapping_mul(WAVE_K2_Y))
        .wrapping_add(WAVE_COS_PHASE);

    while i + 8 <= pixels {
        let (si, di) = (i * 4, i * 3);
        let v0 = f32x8::load_t(token, (&rgba[si..si + 8]).try_into().unwrap());
        let v1 = f32x8::load_t(token, (&rgba[si + 8..si + 16]).try_into().unwrap());
        let v2 = f32x8::load_t(token, (&rgba[si + 16..si + 24]).try_into().unwrap());
        let v3 = f32x8::load_t(token, (&rgba[si + 24..si + 32]).try_into().unwrap());
        let [r, g, b, a] = f32x8::deinterleave_4ch([v0, v1, v2, v3]);
        if VAL {
            bad_rgb |= (r.bitcast_to_i32() & exp_mask).simd_eq(exp_mask)
                | (g.bitcast_to_i32() & exp_mask).simd_eq(exp_mask)
                | (b.bitcast_to_i32() & exp_mask).simd_eq(exp_mask);
            if MODE != MODE_OPAQUE {
                bad_alpha |= (a.simd_ge(zero) & a.simd_le(one))
                    .bitcast_to_i32()
                    .simd_eq(i32_zero);
            }
        }
        let [o0, o1, o2] = if MODE == MODE_OPAQUE {
            f32x8::interleave_3ch([r, g, b])
        } else {
            let bgs: [f32; 8] = if WAVE {
                core::array::from_fn(|_| {
                    let v = wave_at_phase(p1, p2);
                    p1 = p1.wrapping_add(WAVE_K1_X);
                    p2 = p2.wrapping_add(WAVE_K2_X);
                    v
                })
            } else {
                let x0 = gx0.wrapping_add(i as u32);
                core::array::from_fn(|k| {
                    ALPHA_BG_TABLE[(x0.wrapping_add(k as u32) ^ yh) as usize & 0xFFF]
                })
            };
            let bg_term = f32x8::load_t(token, &bgs) * (one - a);
            if MODE == MODE_PREMUL {
                f32x8::interleave_3ch([r + bg_term, g + bg_term, b + bg_term])
            } else {
                f32x8::interleave_3ch([r * a + bg_term, g * a + bg_term, b * a + bg_term])
            }
        };
        o0.store((&mut out_rgb[di..di + 8]).try_into().unwrap());
        o1.store((&mut out_rgb[di + 8..di + 16]).try_into().unwrap());
        o2.store((&mut out_rgb[di + 16..di + 24]).try_into().unwrap());
        i += 8;
    }

    while i < pixels {
        let (si, di) = (i * 4, i * 3);
        let (r, g, b, a) = (rgba[si], rgba[si + 1], rgba[si + 2], rgba[si + 3]);
        if VAL {
            tail_flags |= u8::from(!r.is_finite() || !g.is_finite() || !b.is_finite());
            if MODE != MODE_OPAQUE {
                tail_flags |= u8::from(!(0.0..=1.0).contains(&a)) << 1;
            }
        }
        let rgb = if MODE == MODE_OPAQUE {
            [r, g, b]
        } else {
            let bg = if WAVE {
                let v = wave_at_phase(p1, p2);
                p1 = p1.wrapping_add(WAVE_K1_X);
                p2 = p2.wrapping_add(WAVE_K2_X);
                v
            } else {
                ALPHA_BG_TABLE[(gx0.wrapping_add(i as u32) ^ yh) as usize & 0xFFF]
            };
            let bg_term = bg * (1.0 - a);
            if MODE == MODE_PREMUL {
                [r + bg_term, g + bg_term, b + bg_term]
            } else {
                [r * a + bg_term, g * a + bg_term, b * a + bg_term]
            }
        };
        out_rgb[di..di + 3].copy_from_slice(&rgb);
        i += 1;
    }

    tail_flags | u8::from(bad_rgb.any_true()) | (u8::from(bad_alpha.any_true()) << 1)
}

#[track_caller]
fn composite_row_into(
    rgba: &[f32],
    out_rgb: &mut [f32],
    pattern: MattePattern,
    gx0: u32,
    gy: u32,
    mode: BlendMode,
    validate: bool,
) -> MetricResult<()> {
    let wave = matches!(pattern, MattePattern::SmoothWave02To08);
    let flags = match (mode, wave, validate) {
        (BlendMode::Opaque, _, true) => attuned!(
            blend_row_8x::<MODE_OPAQUE, false, true>(rgba, out_rgb, gx0, gy),
            [_v3, _neon, _wasm128, _scalar]
        ),
        (BlendMode::Opaque, _, false) => attuned!(
            blend_row_8x::<MODE_OPAQUE, false, false>(rgba, out_rgb, gx0, gy),
            [_v3, _neon, _wasm128, _scalar]
        ),
        (BlendMode::Straight, true, true) => attuned!(
            blend_row_8x::<MODE_STRAIGHT, true, true>(rgba, out_rgb, gx0, gy),
            [_v3, _neon, _wasm128, _scalar]
        ),
        (BlendMode::Straight, true, false) => attuned!(
            blend_row_8x::<MODE_STRAIGHT, true, false>(rgba, out_rgb, gx0, gy),
            [_v3, _neon, _wasm128, _scalar]
        ),
        (BlendMode::Straight, false, true) => attuned!(
            blend_row_8x::<MODE_STRAIGHT, false, true>(rgba, out_rgb, gx0, gy),
            [_v3, _neon, _wasm128, _scalar]
        ),
        (BlendMode::Straight, false, false) => attuned!(
            blend_row_8x::<MODE_STRAIGHT, false, false>(rgba, out_rgb, gx0, gy),
            [_v3, _neon, _wasm128, _scalar]
        ),
        (BlendMode::Premultiplied, true, true) => attuned!(
            blend_row_8x::<MODE_PREMUL, true, true>(rgba, out_rgb, gx0, gy),
            [_v3, _neon, _wasm128, _scalar]
        ),
        (BlendMode::Premultiplied, true, false) => attuned!(
            blend_row_8x::<MODE_PREMUL, true, false>(rgba, out_rgb, gx0, gy),
            [_v3, _neon, _wasm128, _scalar]
        ),
        (BlendMode::Premultiplied, false, true) => attuned!(
            blend_row_8x::<MODE_PREMUL, false, true>(rgba, out_rgb, gx0, gy),
            [_v3, _neon, _wasm128, _scalar]
        ),
        (BlendMode::Premultiplied, false, false) => attuned!(
            blend_row_8x::<MODE_PREMUL, false, false>(rgba, out_rgb, gx0, gy),
            [_v3, _neon, _wasm128, _scalar]
        ),
    };
    if flags & 1 != 0 {
        return fail(
            MetricError::new(ErrorKind::InvalidInput).with_message("non-finite RGB sample"),
        );
    }
    if flags & 2 != 0 {
        return fail(
            MetricError::new(ErrorKind::InvalidInput)
                .with_message("non-finite alpha sample or alpha outside [0.0, 1.0]"),
        );
    }
    Ok(())
}

/// Normalize `frame` for alpha-preserving SDR IQA using `pattern`, anchored at
/// full-frame `origin`.
///
/// Alpha-free frames pass through zero-copy (`NormalizedFrame::is_composited() == false`).
/// Alpha-bearing SDR frames (both [`AlphaMode::Straight`] and
/// [`AlphaMode::Premultiplied`], packed RGBA/BGRA/GrayAlpha/RGBx/BGRx across
/// sRGB, linear, Display P3, BT.2020, Adobe RGB, BT.709, Gamma 2.2, and planar
/// RGBA/YCbCrA/GrayA) are converted row-by-row to linear BT.709 and composited
/// onto `pattern`. Already-linear premultiplied inputs composite directly via
/// Porter-Duff `rgb + bg * (1 - a)` without unpremultiplying. Pending
/// orientation, untagged/unknown spaces, ICC-only profiles, CMYK, and HDR
/// transfers fail with [`ErrorKind::UnsupportedInput`]; zero dimensions fail
/// with [`ErrorKind::TooSmall`]; `max_pixels` overflow fails with
/// [`ErrorKind::Resource`]; non-finite or out-of-range alpha fails with
/// [`ErrorKind::InvalidInput`].
#[track_caller]
pub fn normalize<'a>(
    frame: &FrameView<'a>,
    pattern: MattePattern,
    origin: (u32, u32),
    opts: EvalOpts<'_>,
) -> MetricResult<NormalizedFrame<'a>> {
    opts.checkpoint()?;
    match frame {
        FrameView::Packed(p) if p.format().color().alpha() == AlphaMode::None => {
            return Ok(NormalizedFrame(Inner::Borrowed(frame.clone())));
        }
        FrameView::Planar(p)
            if !p
                .planes()
                .iter()
                .any(|pl| pl.format().role() == PlaneRole::Alpha)
                && p.effective_alpha().is_none_or(|a| a == AlphaMode::None) =>
        {
            return Ok(NormalizedFrame(Inner::Borrowed(frame.clone())));
        }
        _ => {}
    }

    let (w, h) = frame.size();
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::TooSmall));
    }
    if opts
        .max_pixels()
        .is_some_and(|n| u64::from(w) * u64::from(h) > n)
    {
        return fail(MetricError::new(ErrorKind::Resource));
    }
    admit_orientation(frame)?;

    let (src_fmt, mode, needs_float_validation, recon_opts) = match frame {
        FrameView::Packed(p) => {
            let color = p.format().color();
            validate_color(color, !p.hdr().is_empty())?;
            let mode = match color.alpha() {
                AlphaMode::Opaque | AlphaMode::Undefined => BlendMode::Opaque,
                AlphaMode::Premultiplied if is_linear_transfer(color) => BlendMode::Premultiplied,
                _ => BlendMode::Straight,
            };
            let needs_val = !matches!(
                p.format().layout().sample(),
                SampleType::U8 | SampleType::U16
            );
            (p.format().clone(), mode, needs_val, None)
        }
        FrameView::Planar(p) => {
            let Some(color) = p.color() else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput));
            };
            validate_color(color, !p.hdr().is_empty())?;
            let Some(alpha @ (AlphaMode::Straight | AlphaMode::Premultiplied | AlphaMode::Opaque)) =
                p.effective_alpha()
            else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput));
            };
            let inter =
                reconstructed_planar_format(p, SampleLayout::RGBAF32).map_err(map_convert_err)?;
            let ro = if p.chroma_siting() != ChromaSiting::Unknown {
                PlanarReconstructionOptions::bilinear()
            } else {
                PlanarReconstructionOptions::nearest()
            };
            let mode = match alpha {
                AlphaMode::Opaque => BlendMode::Opaque,
                AlphaMode::Premultiplied if is_linear_transfer(color) => BlendMode::Premultiplied,
                _ => BlendMode::Straight,
            };
            let needs_val = !p
                .planes()
                .iter()
                .all(|pl| matches!(pl.format().sample(), SampleType::U8 | SampleType::U16));
            (inter, mode, needs_val, Some(ro))
        }
    };

    let src_dw = src_fmt.color().diffuse_white();
    let dst_alpha = if mode == BlendMode::Premultiplied {
        AlphaMode::Premultiplied
    } else {
        AlphaMode::Straight
    };
    let dst_color = ColorSpace::rgb(
        Primaries::Bt709,
        Transfer::Linear,
        zenpixels::SignalRange::Full,
        dst_alpha,
        src_dw,
    );
    let dst_fmt = PixelFormat::new(SampleLayout::RGBAF32, dst_color)
        .map_err(|e| MetricError::from_located(ErrorKind::Internal, e))?;

    let mut policy = ConvertPolicy::working_linear().with_icc_substitution(false);
    if let Some(dw) = src_dw {
        policy = policy.with_diffuse_white(dw);
    }
    let plan = RowPlan::build(&src_fmt, &dst_fmt, &policy, None).map_err(map_convert_err)?;
    let row_rgba_floats = (w as usize)
        .checked_mul(4)
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    let row_bytes = row_rgba_floats
        .checked_mul(4)
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    let row_samples = (w as usize)
        .checked_mul(3)
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    let sample_count = row_samples
        .checked_mul(h as usize)
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    let mut out = alloc_zeroed::<f32>(sample_count)?;
    let mut recon_row = if recon_opts.is_some() {
        alloc_zeroed::<u8>(row_bytes)?
    } else {
        Vec::new()
    };
    let mut linear_row = if plan.is_identity() {
        Vec::new()
    } else {
        alloc_zeroed::<f32>(row_rgba_floats)?
    };

    for y in 0..h {
        if y & 15 == 0 {
            opts.checkpoint()?;
        }
        let src_row: &[u8] = match (frame, recon_opts) {
            (FrameView::Packed(p), _) => p.row(y),
            (FrameView::Planar(p), Some(ro)) => {
                let mut dst = PixelViewMut::new(&mut recon_row, w, 1, row_bytes, &src_fmt)
                    .map_err(|e| MetricError::from_located(ErrorKind::Internal, e))?;
                reconstruct_planar_rows_into(p, y, &mut dst, &ro).map_err(map_convert_err)?;
                &recon_row
            }
            _ => unreachable!(),
        };
        let rgba_row: &[f32] = if plan.is_identity() {
            aligned_f32_row(&src_row[..row_bytes], &mut linear_row, row_rgba_floats)?
        } else {
            plan.convert_row_at(
                y,
                src_row,
                bytemuck::cast_slice_mut::<f32, u8>(&mut linear_row),
                w,
            )
            .map_err(map_convert_err)?;
            &linear_row
        };
        let row_start = (y as usize) * row_samples;
        composite_row_into(
            rgba_row,
            &mut out[row_start..row_start + row_samples],
            pattern,
            origin.0,
            origin.1.wrapping_add(y),
            mode,
            needs_float_validation,
        )?;
    }

    let out_fmt_owned;
    let out_fmt = if let Some(dw) = src_dw {
        out_fmt_owned = PixelFormat::new(
            SampleLayout::RGBF32,
            ColorSpace::rgb(
                Primaries::Bt709,
                Transfer::Linear,
                zenpixels::SignalRange::Full,
                AlphaMode::None,
                Some(dw),
            ),
        )
        .map_err(|e| MetricError::from_located(ErrorKind::Internal, e))?;
        &out_fmt_owned
    } else {
        &formats::RGBF32_LINEAR
    };
    let mut buf = PixelBuf::from_samples(out, w, h, out_fmt)
        .map_err(|e| MetricError::from_located(ErrorKind::Internal, e))?;
    let hdr = frame.hdr();
    if !hdr.is_empty() {
        buf.set_hdr(hdr);
    }
    Ok(NormalizedFrame(Inner::Owned(buf)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn composite_row_scalar(
        rgba: &[f32],
        out_rgb: &mut [f32],
        pattern: MattePattern,
        gx0: u32,
        gy: u32,
        mode: BlendMode,
        validate: bool,
    ) -> u8 {
        let t = archmage::ScalarToken;
        let w = matches!(pattern, MattePattern::SmoothWave02To08);
        match (mode, w, validate) {
            (BlendMode::Opaque, _, true) => {
                blend_row_8x_scalar_t::<MODE_OPAQUE, false, true>(t, rgba, out_rgb, gx0, gy)
            }
            (BlendMode::Opaque, _, false) => {
                blend_row_8x_scalar_t::<MODE_OPAQUE, false, false>(t, rgba, out_rgb, gx0, gy)
            }
            (BlendMode::Straight, true, true) => {
                blend_row_8x_scalar_t::<MODE_STRAIGHT, true, true>(t, rgba, out_rgb, gx0, gy)
            }
            (BlendMode::Straight, true, false) => {
                blend_row_8x_scalar_t::<MODE_STRAIGHT, true, false>(t, rgba, out_rgb, gx0, gy)
            }
            (BlendMode::Straight, false, true) => {
                blend_row_8x_scalar_t::<MODE_STRAIGHT, false, true>(t, rgba, out_rgb, gx0, gy)
            }
            (BlendMode::Straight, false, false) => {
                blend_row_8x_scalar_t::<MODE_STRAIGHT, false, false>(t, rgba, out_rgb, gx0, gy)
            }
            (BlendMode::Premultiplied, true, true) => {
                blend_row_8x_scalar_t::<MODE_PREMUL, true, true>(t, rgba, out_rgb, gx0, gy)
            }
            (BlendMode::Premultiplied, true, false) => {
                blend_row_8x_scalar_t::<MODE_PREMUL, true, false>(t, rgba, out_rgb, gx0, gy)
            }
            (BlendMode::Premultiplied, false, true) => {
                blend_row_8x_scalar_t::<MODE_PREMUL, false, true>(t, rgba, out_rgb, gx0, gy)
            }
            (BlendMode::Premultiplied, false, false) => {
                blend_row_8x_scalar_t::<MODE_PREMUL, false, false>(t, rgba, out_rgb, gx0, gy)
            }
        }
    }

    #[test]
    fn simd_composite_matches_scalar_zero_bit_diff() {
        for pat in [
            MattePattern::SmoothWave02To08,
            MattePattern::LinearNoise02To08,
        ] {
            for &width in &[1usize, 7, 8, 9, 15, 16, 63, 64, 257] {
                let mut rgba = Vec::with_capacity(width * 4);
                for i in 0..width {
                    let r = ((i * 37 + 11) % 256) as f32 / 255.0 - 0.1;
                    let g = ((i * 73 + 29) % 256) as f32 / 255.0;
                    let b = ((i * 131 + 53) % 256) as f32 / 255.0 * 1.2;
                    let a = match i & 3 {
                        0 => 0.0,
                        1 => 1.0,
                        2 => -0.0,
                        _ => ((i * 19 + 7) % 254 + 1) as f32 / 255.0,
                    };
                    rgba.extend_from_slice(&[r, g, b, a]);
                }
                for mode in [
                    BlendMode::Opaque,
                    BlendMode::Straight,
                    BlendMode::Premultiplied,
                ] {
                    for validate in [false, true] {
                        for &(gx0, gy) in &[(0u32, 0u32), (3, 7), (4093, 2049)] {
                            let mut simd_out = vec![0.0f32; width * 3];
                            let mut scalar_out = vec![0.0f32; width * 3];
                            composite_row_into(&rgba, &mut simd_out, pat, gx0, gy, mode, validate)
                                .unwrap();
                            let sf = composite_row_scalar(
                                &rgba,
                                &mut scalar_out,
                                pat,
                                gx0,
                                gy,
                                mode,
                                validate,
                            );
                            assert_eq!(sf, 0);
                            for (idx, (s, c)) in simd_out.iter().zip(&scalar_out).enumerate() {
                                assert_eq!(
                                    s.to_bits(),
                                    c.to_bits(),
                                    "pat={pat:?} width={width} mode={} val={validate} origin=({gx0},{gy}) idx={idx}: simd={s} vs scalar={c}",
                                    mode as u8
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn simd_validate_matches_scalar_zero_diff() {
        let pat = MattePattern::LinearNoise02To08;
        for &width in &[1usize, 2, 7, 8, 9, 15, 16, 63] {
            let valid: Vec<f32> = (0..width * 4)
                .map(|i| {
                    if i % 4 == 3 {
                        0.5
                    } else {
                        (i as f32) * 0.01 - 0.2
                    }
                })
                .collect();
            let mut out = vec![0.0f32; width * 3];
            for mode in [
                BlendMode::Opaque,
                BlendMode::Straight,
                BlendMode::Premultiplied,
            ] {
                assert!(composite_row_into(&valid, &mut out, pat, 3, 5, mode, true).is_ok());
            }
            let mut bad_rgb = valid.clone();
            bad_rgb[(width - 1) * 4] = f32::NAN;
            assert!(
                composite_row_into(&bad_rgb, &mut out, pat, 3, 5, BlendMode::Opaque, true).is_err()
            );
            assert!(
                composite_row_into(&bad_rgb, &mut out, pat, 3, 5, BlendMode::Straight, true)
                    .is_err()
            );
            let mut bad_a = valid.clone();
            bad_a[(width - 1) * 4 + 3] = 1.0001;
            assert!(
                composite_row_into(&bad_a, &mut out, pat, 3, 5, BlendMode::Opaque, true).is_ok()
            );
            assert!(
                composite_row_into(&bad_a, &mut out, pat, 3, 5, BlendMode::Straight, true).is_err()
            );
            assert!(
                composite_row_into(&bad_a, &mut out, pat, 3, 5, BlendMode::Premultiplied, true)
                    .is_err()
            );
            let mut neg_zero_a = valid;
            neg_zero_a[(width - 1) * 4 + 3] = -0.0;
            assert!(
                composite_row_into(&neg_zero_a, &mut out, pat, 3, 5, BlendMode::Straight, true)
                    .is_ok()
            );
        }
    }

    #[test]
    fn unaligned_f32_row_fallback_matches_aligned_bit_exact() {
        let src: [f32; 8] = [0.1, 0.2, 0.3, 0.5, 0.8, 0.4, 0.2, 1.0];
        let aligned_bytes = bytemuck::cast_slice::<f32, u8>(&src);
        let mut unaligned = vec![0xAAu8; aligned_bytes.len() + 1];
        unaligned[1..].copy_from_slice(aligned_bytes);

        let mut scratch_a = Vec::new();
        let got_a = aligned_f32_row(aligned_bytes, &mut scratch_a, src.len()).unwrap();
        assert_eq!(got_a, &src);
        assert!(scratch_a.is_empty(), "aligned slice must borrow zero-copy");

        let mut scratch_u = Vec::new();
        let got_u = aligned_f32_row(&unaligned[1..], &mut scratch_u, src.len()).unwrap();
        assert_eq!(got_u, &src);
        assert_eq!(scratch_u.len(), src.len());
    }
}
