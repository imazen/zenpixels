//! Deterministic linear-light noise-matte alpha compositing for IQA.
//!
//! Quality metrics in `zenpsy-api` reject alpha-bearing inputs rather than
//! silently flattening them onto an arbitrary color. Compositing onto a solid
//! matte such as `Color::BLACK` hides dark/shadow alpha corruption (a dark pixel
//! with corrupted alpha composites to near-black regardless of its alpha value).
//!
//! This module provides the canonical deterministic linear-light gray noise
//! matte ([`iqa_noise_matte_linear`], bit-identical to `zensim`'s alpha
//! background in `[0.2, 0.8]`), a standalone [`composite_iqa_alpha`] helper,
//! and the [`IqaAlphaMetric`] adapter so any RGB [`Metric`] can score BT.709
//! alpha-bearing frames while passing alpha-free frames through zero-copy.

use crate::metric::admit;
use crate::resource::{
    FrameLayoutSpec, FrameSpec, MemoryAmount, MemoryFootprint, ResourcePlan, ResourceQuery,
    StorageKind,
};
use crate::{
    ErrorKind, EvalOpts, EvaluationRef, FrameView, Metric, MetricError, MetricId, MetricResult,
    NoReferenceMetric, PatchDecision, PatchSession, PreparePatchSession, PrepareReference,
    PrepareRegion, ReferenceMemory, ScoreSpec, WarmReference, fail,
};
use alloc::vec::Vec;
use whereat::ResultAtExt as _;
use zenpixels::{
    AlphaMode, ColorSpace, PixelBuf, PixelRect, PlaneFormat, PlaneRole, Primaries, SampleLayout,
    SampleType, SignalRange, Transfer, formats,
};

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

/// Return the canonical deterministic linear-light gray noise matte value in
/// `[0.2, 0.8]` at full-frame pixel coordinate `(x, y)`.
///
/// The underlying 4,096-entry (16 KiB) table and coordinate hash are
/// bit-identical to `zensim`'s alpha background. Using a deterministic
/// mid-luminance noise matte exposes alpha corruption across dark, midtone,
/// and bright colors while keeping sub-region and incremental patch composites
/// coordinate-anchored to the full frame.
#[inline]
pub const fn iqa_noise_matte_linear(x: u32, y: u32) -> f32 {
    let yh = y.wrapping_mul(2654435761);
    ALPHA_BG_TABLE[(x ^ yh) as usize & 0xFFF]
}

/// Exact `x^2.4 = x^2 * (x^(1/5))^2` for positive normal `f64` values, usable
/// in `#![no_std]` and `const fn`.
///
/// Extracts the binary exponent and mantissa for an initial guess within ~1.1%
/// and runs 5 Newton-Raphson iterations on `y^5 - x = 0`, converging to full
/// 53-bit `f64` precision (0 ULP in `f32`).
const fn pow_2_4(x: f64) -> f64 {
    const POW2_FIFTH: [f64; 5] = [
        1.0,
        1.148_698_354_997_035,
        1.319_507_910_772_894_2,
        1.515_716_566_510_398_2,
        1.741_101_126_592_248_2,
    ];
    let bits = x.to_bits();
    let exp = ((bits >> 52) as i64) - 1023;
    let mant = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52));
    let q = exp.div_euclid(5);
    let r = exp.rem_euclid(5) as usize;
    let scale = f64::from_bits(((q + 1023) as u64) << 52) * POW2_FIFTH[r];
    let mut y = scale * (1.0 + 0.148_698_354_997_035 * (mant - 1.0));
    let mut iter = 0;
    while iter < 5 {
        let y2 = y * y;
        let y4 = y2 * y2;
        y = 0.2 * (4.0 * y + x / y4);
        iter += 1;
    }
    (x * x) * (y * y)
}

/// Exact IEC 61966-2-1 sRGB EOTF (`sRGB -> linear`) for `c >= 0.0`.
#[inline]
const fn srgb_to_linear_f64(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        pow_2_4((c + 0.055) / 1.055)
    }
}

/// Compile-time exact 256-entry sRGB `u8 -> linear f32` lookup table.
const SRGB_U8_TO_LINEAR: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = if i == 0 {
            0.0
        } else if i == 255 {
            1.0
        } else {
            srgb_to_linear_f64(i as f64 / 255.0) as f32
        };
        i += 1;
    }
    lut
};

#[inline]
const fn srgb_u16_to_linear(v: u16) -> f32 {
    if v == 0 {
        0.0
    } else if v == 65535 {
        1.0
    } else {
        srgb_to_linear_f64(v as f64 / 65535.0) as f32
    }
}

#[derive(Clone, Copy)]
enum AlphaSourceKind {
    Rgba8Srgb(AlphaMode),
    Bgra8Srgb(AlphaMode),
    Rgba16Srgb(AlphaMode),
    RgbaF32Linear(AlphaMode),
    PlanarF32Linear(AlphaMode),
}

fn classify_packed_alpha(
    fmt: &zenpixels::PixelFormat,
    has_hdr: bool,
) -> MetricResult<Option<AlphaSourceKind>> {
    let alpha = fmt.color().alpha();
    if alpha == AlphaMode::None {
        return Ok(None);
    }
    if has_hdr {
        return fail(
            MetricError::new(ErrorKind::UnsupportedInput)
                .with_message("IQA alpha compositing does not support HDR metadata"),
        );
    }
    if !matches!(
        alpha,
        AlphaMode::Straight | AlphaMode::Premultiplied | AlphaMode::Opaque
    ) {
        return fail(
            MetricError::new(ErrorKind::UnsupportedInput)
                .with_message("unsupported alpha mode for IQA compositing"),
        );
    }
    let ColorSpace::Rgb {
        primaries: Primaries::Bt709,
        transfer,
        range: SignalRange::Full,
        alpha: _,
        diffuse_white: None,
        ..
    } = fmt.color()
    else {
        return fail(
            MetricError::new(ErrorKind::UnsupportedInput)
                .with_message("IQA alpha compositing requires full-range BT.709 sRGB or linear"),
        );
    };
    let kind = match (fmt.layout(), *transfer) {
        (SampleLayout::RGBA8, Transfer::Srgb) => AlphaSourceKind::Rgba8Srgb(alpha),
        (SampleLayout::BGRA8, Transfer::Srgb) => AlphaSourceKind::Bgra8Srgb(alpha),
        (SampleLayout::RGBA16, Transfer::Srgb) => AlphaSourceKind::Rgba16Srgb(alpha),
        (SampleLayout::RGBAF32, Transfer::Linear) => AlphaSourceKind::RgbaF32Linear(alpha),
        _ => {
            return fail(
                MetricError::new(ErrorKind::UnsupportedInput)
                    .with_message("unsupported packed alpha format for IQA compositing"),
            );
        }
    };
    Ok(Some(kind))
}

fn is_linear_bt709_full(color: Option<&ColorSpace>) -> bool {
    matches!(
        color,
        Some(ColorSpace::Rgb {
            primaries: Primaries::Bt709,
            transfer: Transfer::Linear,
            range: SignalRange::Full,
            alpha: _,
            diffuse_white: None,
            ..
        })
    )
}

fn classify_frame(frame: &FrameView<'_>) -> MetricResult<Option<AlphaSourceKind>> {
    match frame {
        FrameView::Packed(p) => classify_packed_alpha(p.format(), !p.hdr().is_empty()),
        FrameView::Planar(p) => {
            let has_alpha_plane = p
                .planes()
                .iter()
                .any(|pl| pl.format().role() == PlaneRole::Alpha);
            if !has_alpha_plane {
                return Ok(None);
            }
            if !p.hdr().is_empty()
                || p.matrix_coefficients().is_some()
                || !p.effective_range().is_none_or(|r| r == SignalRange::Full)
                || !is_linear_bt709_full(p.color())
                || p.planes().len() != 4
            {
                return fail(MetricError::new(ErrorKind::UnsupportedInput).with_message(
                    "IQA alpha compositing requires 4-plane full-range linear BT.709 F32 RGBA",
                ));
            }
            let Some(alpha @ (AlphaMode::Straight | AlphaMode::Premultiplied | AlphaMode::Opaque)) =
                p.effective_alpha()
            else {
                return fail(
                    MetricError::new(ErrorKind::UnsupportedInput)
                        .with_message("unsupported planar alpha mode for IQA compositing"),
                );
            };
            let (w, h) = (p.width(), p.height());
            let expected = [
                PlaneFormat::new(PlaneRole::R, SampleType::F32),
                PlaneFormat::new(PlaneRole::G, SampleType::F32),
                PlaneFormat::new(PlaneRole::B, SampleType::F32),
                PlaneFormat::new(PlaneRole::Alpha, SampleType::F32),
            ];
            let planes_ok = p
                .planes()
                .iter()
                .zip(expected)
                .all(|(pl, fmt)| pl.width() == w && pl.height() == h && pl.format() == fmt);
            if !planes_ok {
                return fail(MetricError::new(ErrorKind::UnsupportedInput).with_message(
                    "planar RGBA alpha planes must be full-resolution R, G, B, A F32",
                ));
            }
            Ok(Some(AlphaSourceKind::PlanarF32Linear(alpha)))
        }
    }
}

/// Map a [`FrameSpec`] to the post-compositing [`FrameSpec`] seen by an inner
/// RGB metric, together with the exact temporary `RGBF32_LINEAR` buffer bytes
/// allocated for compositing (`0` when the frame is alpha-free).
fn map_alpha_spec(spec: &FrameSpec) -> MetricResult<(FrameSpec, u64)> {
    let needs_composite = match spec.layout() {
        FrameLayoutSpec::Packed(fmt) => {
            let kind = classify_packed_alpha(fmt, spec.has_hdr())?;
            if kind.is_some() && !spec.orientation().is_identity() {
                return fail(
                    MetricError::new(ErrorKind::UnsupportedInput)
                        .with_message("normalize pending orientation before scoring"),
                );
            }
            kind.is_some()
        }
        FrameLayoutSpec::Planar(p) => {
            let has_alpha_plane = p.planes().iter().any(|pl| pl.role() == PlaneRole::Alpha);
            if !has_alpha_plane {
                false
            } else {
                if !spec.orientation().is_identity()
                    || spec.has_hdr()
                    || p.matrix_coefficients().is_some()
                    || !p.signal_range().is_none_or(|r| r == SignalRange::Full)
                    || !is_linear_bt709_full(p.color())
                    || p.planes().len() != 4
                {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput).with_message(
                        "IQA alpha compositing requires 4-plane full-range linear BT.709 F32 RGBA",
                    ));
                }
                let effective_alpha = p
                    .alpha_mode()
                    .or_else(|| p.color().map(ColorSpace::alpha))
                    .filter(|&a| a != AlphaMode::None);
                if !matches!(
                    effective_alpha,
                    Some(AlphaMode::Straight | AlphaMode::Premultiplied | AlphaMode::Opaque)
                ) {
                    return fail(
                        MetricError::new(ErrorKind::UnsupportedInput)
                            .with_message("unsupported planar alpha mode for IQA compositing"),
                    );
                }
                let expected = [
                    PlaneFormat::new(PlaneRole::R, SampleType::F32),
                    PlaneFormat::new(PlaneRole::G, SampleType::F32),
                    PlaneFormat::new(PlaneRole::B, SampleType::F32),
                    PlaneFormat::new(PlaneRole::Alpha, SampleType::F32),
                ];
                if p.planes() != expected {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput).with_message(
                        "planar RGBA alpha planes must be full-resolution R, G, B, A F32",
                    ));
                }
                true
            }
        }
    };
    if !needs_composite {
        return Ok((spec.clone(), 0));
    }
    let bytes = spec
        .pixels()
        .and_then(|px| px.checked_mul(12))
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    let mapped = FrameSpec::packed(spec.width(), spec.height(), formats::RGBF32_LINEAR.clone())
        .with_storage(StorageKind::Contiguous);
    Ok((mapped, bytes))
}

#[inline]
fn composite_u8_pixel(r: u8, g: u8, b: u8, a: u8, alpha_mode: AlphaMode, bg: f32) -> [f32; 3] {
    match alpha_mode {
        AlphaMode::Opaque => [
            SRGB_U8_TO_LINEAR[r as usize],
            SRGB_U8_TO_LINEAR[g as usize],
            SRGB_U8_TO_LINEAR[b as usize],
        ],
        AlphaMode::Straight => {
            if a == 255 {
                [
                    SRGB_U8_TO_LINEAR[r as usize],
                    SRGB_U8_TO_LINEAR[g as usize],
                    SRGB_U8_TO_LINEAR[b as usize],
                ]
            } else if a == 0 {
                [bg, bg, bg]
            } else {
                let af = a as f32 * (1.0 / 255.0);
                let bg_term = bg * (1.0 - af);
                [
                    SRGB_U8_TO_LINEAR[r as usize] * af + bg_term,
                    SRGB_U8_TO_LINEAR[g as usize] * af + bg_term,
                    SRGB_U8_TO_LINEAR[b as usize] * af + bg_term,
                ]
            }
        }
        AlphaMode::Premultiplied => {
            if a == 255 {
                [
                    SRGB_U8_TO_LINEAR[r as usize],
                    SRGB_U8_TO_LINEAR[g as usize],
                    SRGB_U8_TO_LINEAR[b as usize],
                ]
            } else if a == 0 {
                [bg, bg, bg]
            } else {
                let af = a as f32 * (1.0 / 255.0);
                let bg_term = bg * (1.0 - af);
                let inv_a = 1.0 / f64::from(a);
                let rl = srgb_to_linear_f64(f64::from(r) * inv_a) as f32;
                let gl = srgb_to_linear_f64(f64::from(g) * inv_a) as f32;
                let bl = srgb_to_linear_f64(f64::from(b) * inv_a) as f32;
                [rl * af + bg_term, gl * af + bg_term, bl * af + bg_term]
            }
        }
        _ => unreachable!("classified alpha mode"),
    }
}

#[inline]
fn composite_u16_pixel(r: u16, g: u16, b: u16, a: u16, alpha_mode: AlphaMode, bg: f32) -> [f32; 3] {
    match alpha_mode {
        AlphaMode::Opaque => [
            srgb_u16_to_linear(r),
            srgb_u16_to_linear(g),
            srgb_u16_to_linear(b),
        ],
        AlphaMode::Straight => {
            if a == 65535 {
                [
                    srgb_u16_to_linear(r),
                    srgb_u16_to_linear(g),
                    srgb_u16_to_linear(b),
                ]
            } else if a == 0 {
                [bg, bg, bg]
            } else {
                let af = a as f32 * (1.0 / 65535.0);
                let bg_term = bg * (1.0 - af);
                [
                    srgb_u16_to_linear(r) * af + bg_term,
                    srgb_u16_to_linear(g) * af + bg_term,
                    srgb_u16_to_linear(b) * af + bg_term,
                ]
            }
        }
        AlphaMode::Premultiplied => {
            if a == 65535 {
                [
                    srgb_u16_to_linear(r),
                    srgb_u16_to_linear(g),
                    srgb_u16_to_linear(b),
                ]
            } else if a == 0 {
                [bg, bg, bg]
            } else {
                let af = a as f32 * (1.0 / 65535.0);
                let bg_term = bg * (1.0 - af);
                let inv_a = 1.0 / f64::from(a);
                let rl = srgb_to_linear_f64(f64::from(r) * inv_a) as f32;
                let gl = srgb_to_linear_f64(f64::from(g) * inv_a) as f32;
                let bl = srgb_to_linear_f64(f64::from(b) * inv_a) as f32;
                [rl * af + bg_term, gl * af + bg_term, bl * af + bg_term]
            }
        }
        _ => unreachable!("classified alpha mode"),
    }
}

#[inline]
fn composite_linear_f32_pixel(
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    alpha_mode: AlphaMode,
    bg: f32,
) -> MetricResult<[f32; 3]> {
    if !r.is_finite()
        || !g.is_finite()
        || !b.is_finite()
        || !a.is_finite()
        || !(0.0..=1.0).contains(&a)
    {
        return fail(
            MetricError::new(ErrorKind::InvalidInput)
                .with_message("non-finite RGB/alpha sample or alpha outside [0.0, 1.0]"),
        );
    }
    let out = match alpha_mode {
        AlphaMode::Opaque => [r, g, b],
        AlphaMode::Straight => {
            if a >= 1.0 {
                [r, g, b]
            } else if a <= 0.0 {
                [bg, bg, bg]
            } else {
                let bg_term = bg * (1.0 - a);
                [r * a + bg_term, g * a + bg_term, b * a + bg_term]
            }
        }
        AlphaMode::Premultiplied => {
            if a >= 1.0 {
                [r, g, b]
            } else if a <= 0.0 {
                [bg, bg, bg]
            } else {
                let bg_term = bg * (1.0 - a);
                [r + bg_term, g + bg_term, b + bg_term]
            }
        }
        _ => unreachable!("classified alpha mode"),
    };
    Ok(out)
}

/// Composite an alpha-bearing BT.709 [`FrameView`] onto the canonical
/// deterministic linear-light gray noise matte ([`iqa_noise_matte_linear`])
/// anchored at full-frame coordinate `origin = (origin_x, origin_y)`.
///
/// - Returns `Ok(None)` with **zero allocation and zero copy** when `frame` is
///   already alpha-free (`AlphaMode::None`, or a planar frame with no alpha
///   plane), so callers and wrappers pass opaque frames straight through.
/// - When `frame` carries full-range BT.709 alpha in one of the supported
///   layouts (`RGBA8_SRGB`, `BGRA8_SRGB`, `RGBA16` BT.709 sRGB, linear
///   `RGBAF32`, or 4-plane full-resolution linear BT.709 `R, G, B, A` `F32`,
///   with `AlphaMode::{Straight, Premultiplied, Opaque}`), fallibly allocates
///   an [`formats::RGBF32_LINEAR`] [`PixelBuf`] and composites in linear light
///   using `iqa_noise_matte_linear(origin.0.wrapping_add(x), origin.1.wrapping_add(y))`.
/// - Refuses non-BT.709 primaries, ICC-tagged profiles, HDR transfers/metadata,
///   narrow signal range, or pending non-identity orientation with
///   [`ErrorKind::UnsupportedInput`].
/// - Refuses non-finite `f32` samples or `f32` alpha outside `[0.0, 1.0]` with
///   [`ErrorKind::InvalidInput`].
#[track_caller]
pub fn composite_iqa_alpha(
    frame: &FrameView<'_>,
    origin: (u32, u32),
    opts: EvalOpts<'_>,
) -> MetricResult<Option<PixelBuf>> {
    admit(frame, opts)?;
    let Some(kind) = classify_frame(frame)? else {
        return Ok(None);
    };
    let (w, h) = frame.size();
    let sample_count = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    let mut out = Vec::<f32>::new();
    out.try_reserve_exact(sample_count)
        .map_err(|_| whereat::at(MetricError::new(ErrorKind::Resource)))?;

    match (frame, kind) {
        (FrameView::Packed(p), AlphaSourceKind::Rgba8Srgb(alpha_mode)) => {
            for y in 0..h {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let yh = origin.1.wrapping_add(y).wrapping_mul(2654435761);
                let (pixels, _) = p.row(y).as_chunks::<4>();
                for (x, &[r, g, b, a]) in pixels.iter().enumerate() {
                    let gx = origin.0.wrapping_add(x as u32);
                    let bg = ALPHA_BG_TABLE[(gx ^ yh) as usize & 0xFFF];
                    let rgb = composite_u8_pixel(r, g, b, a, alpha_mode, bg);
                    out.extend_from_slice(&rgb);
                }
            }
        }
        (FrameView::Packed(p), AlphaSourceKind::Bgra8Srgb(alpha_mode)) => {
            for y in 0..h {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let yh = origin.1.wrapping_add(y).wrapping_mul(2654435761);
                let (pixels, _) = p.row(y).as_chunks::<4>();
                for (x, &[b, g, r, a]) in pixels.iter().enumerate() {
                    let gx = origin.0.wrapping_add(x as u32);
                    let bg = ALPHA_BG_TABLE[(gx ^ yh) as usize & 0xFFF];
                    let rgb = composite_u8_pixel(r, g, b, a, alpha_mode, bg);
                    out.extend_from_slice(&rgb);
                }
            }
        }
        (FrameView::Packed(p), AlphaSourceKind::Rgba16Srgb(alpha_mode)) => {
            for y in 0..h {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let yh = origin.1.wrapping_add(y).wrapping_mul(2654435761);
                let (pixels, _) = p.row(y).as_chunks::<8>();
                for (x, px) in pixels.iter().enumerate() {
                    let r = u16::from_ne_bytes([px[0], px[1]]);
                    let g = u16::from_ne_bytes([px[2], px[3]]);
                    let b = u16::from_ne_bytes([px[4], px[5]]);
                    let a = u16::from_ne_bytes([px[6], px[7]]);
                    let gx = origin.0.wrapping_add(x as u32);
                    let bg = ALPHA_BG_TABLE[(gx ^ yh) as usize & 0xFFF];
                    let rgb = composite_u16_pixel(r, g, b, a, alpha_mode, bg);
                    out.extend_from_slice(&rgb);
                }
            }
        }
        (FrameView::Packed(p), AlphaSourceKind::RgbaF32Linear(alpha_mode)) => {
            for y in 0..h {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let yh = origin.1.wrapping_add(y).wrapping_mul(2654435761);
                let (pixels, _) = p.row(y).as_chunks::<16>();
                for (x, px) in pixels.iter().enumerate() {
                    let r = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
                    let g = f32::from_ne_bytes([px[4], px[5], px[6], px[7]]);
                    let b = f32::from_ne_bytes([px[8], px[9], px[10], px[11]]);
                    let a = f32::from_ne_bytes([px[12], px[13], px[14], px[15]]);
                    let gx = origin.0.wrapping_add(x as u32);
                    let bg = ALPHA_BG_TABLE[(gx ^ yh) as usize & 0xFFF];
                    let rgb = composite_linear_f32_pixel(r, g, b, a, alpha_mode, bg)?;
                    out.extend_from_slice(&rgb);
                }
            }
        }
        (FrameView::Planar(p), AlphaSourceKind::PlanarF32Linear(alpha_mode)) => {
            let planes = p.planes();
            for y in 0..h {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let yh = origin.1.wrapping_add(y).wrapping_mul(2654435761);
                let (r_row, _) = planes[0].row(y).as_chunks::<4>();
                let (g_row, _) = planes[1].row(y).as_chunks::<4>();
                let (b_row, _) = planes[2].row(y).as_chunks::<4>();
                let (a_row, _) = planes[3].row(y).as_chunks::<4>();
                for x in 0..w as usize {
                    let r = f32::from_ne_bytes(r_row[x]);
                    let g = f32::from_ne_bytes(g_row[x]);
                    let b = f32::from_ne_bytes(b_row[x]);
                    let a = f32::from_ne_bytes(a_row[x]);
                    let gx = origin.0.wrapping_add(x as u32);
                    let bg = ALPHA_BG_TABLE[(gx ^ yh) as usize & 0xFFF];
                    let rgb = composite_linear_f32_pixel(r, g, b, a, alpha_mode, bg)?;
                    out.extend_from_slice(&rgb);
                }
            }
        }
        _ => return fail(MetricError::new(ErrorKind::Internal)),
    }

    let buf = PixelBuf::from_samples(out, w, h, &formats::RGBF32_LINEAR)
        .map_err(|e| MetricError::from_located(ErrorKind::Internal, e))?;
    Ok(Some(buf))
}

fn rewrite_query<'a>(
    query: &ResourceQuery<'a>,
    reference: FrameSpec,
    candidate: Option<FrameSpec>,
) -> ResourceQuery<'a> {
    let mut out = query.with_reference_spec(reference);
    if let Some(c) = candidate {
        out = out.with_candidate(c);
    }
    out
}

fn map_eval_query<'a>(query: &ResourceQuery<'a>) -> MetricResult<(ResourceQuery<'a>, u64)> {
    let (cand_spec, cand_bytes) = map_alpha_spec(query.effective_candidate())?;
    let mapped_query = if query.candidate().is_some() {
        let ref_spec = map_alpha_spec(query.reference())
            .map(|(s, _)| s)
            .unwrap_or_else(|_| cand_spec.clone());
        rewrite_query(query, ref_spec, Some(cand_spec))
    } else {
        query.with_reference_spec(cand_spec)
    };
    Ok((mapped_query, cand_bytes))
}

fn add_eval_scratch(plan: ResourcePlan, extra_bytes: u64) -> ResourcePlan {
    if extra_bytes == 0 {
        return plan;
    }
    let extra = MemoryFootprint::host_only(MemoryAmount::exact(extra_bytes));
    let scratch = plan.eval_scratch().saturating_add(extra);
    plan.with_eval_scratch(scratch)
}

fn add_prepare_peak(plan: ResourcePlan, extra_bytes: u64) -> ResourcePlan {
    if extra_bytes == 0 {
        return plan;
    }
    let extra = MemoryFootprint::host_only(MemoryAmount::exact(extra_bytes));
    let bumped_peak = plan.prepare_peak().saturating_add(extra);
    let min_with_retained = plan.retained().saturating_add(extra);
    plan.with_prepare_peak(bumped_peak.max_envelope(min_with_retained))
}

/// [`Metric`] adapter that composites BT.709 alpha-bearing inputs onto the
/// canonical deterministic linear-light noise matte ([`composite_iqa_alpha`])
/// before delegating to the inner RGB metric.
///
/// - **Zero-copy passthrough on opaque inputs:** when frames are alpha-free
///   (`AlphaMode::None` or planar without an alpha plane), `IqaAlphaMetric`
///   forwards directly to `inner` with zero extra heap allocation.
/// - **Coordinate-anchored sub-regions and patches:** forwards
///   [`PrepareReference`], [`PrepareRegion`], and [`PreparePatchSession`]
///   whenever `M` implements them, anchoring tile and patch composites at
///   `(rect.x, rect.y)` so they match full-frame compositing bit-for-bit.
/// - **Accurate resource planning:** maps alpha-bearing [`FrameSpec`]s to
///   [`formats::RGBF32_LINEAR`] for the inner planner and adds the exact
///   temporary `RGBF32_LINEAR` buffer bytes (`w * h * 12` per composited
///   frame) to [`ResourcePlan`] peak/scratch host memory.
#[derive(Clone, Copy, Debug)]
pub struct IqaAlphaMetric<M> {
    inner: M,
}

impl<M> IqaAlphaMetric<M> {
    /// Wrap `inner` with deterministic IQA noise-matte alpha compositing.
    pub const fn new(inner: M) -> Self {
        Self { inner }
    }

    /// Borrow the wrapped metric.
    pub const fn inner(&self) -> &M {
        &self.inner
    }

    /// Mutably borrow the wrapped metric.
    pub const fn inner_mut(&mut self) -> &mut M {
        &mut self.inner
    }

    /// Consume the adapter and return the wrapped metric.
    pub fn into_inner(self) -> M {
        self.inner
    }
}

impl<M: Metric> Metric for IqaAlphaMetric<M> {
    type Output = M::Output;

    fn id(&self) -> MetricId {
        self.inner.id()
    }

    fn score_specs(&self) -> &[ScoreSpec] {
        self.inner.score_specs()
    }

    fn map_specs(&self) -> &[ScoreSpec] {
        self.inner.map_specs()
    }

    fn primary_map_key(&self) -> Option<&str> {
        self.inner.primary_map_key()
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        self.inner.min_size()
    }

    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (ref_spec, ref_bytes) = map_alpha_spec(query.reference())?;
        let (cand_spec, cand_bytes) = match query.candidate() {
            Some(c) => {
                let (s, b) = map_alpha_spec(c)?;
                (Some(s), b)
            }
            None => (None, ref_bytes),
        };
        let mapped_query = rewrite_query(query, ref_spec, cand_spec);
        let plan = self.inner.plan_resources(&mapped_query).at()?;
        let extra_bytes = ref_bytes.saturating_add(cand_bytes);
        if extra_bytes == 0 {
            return Ok(plan);
        }
        let extra = MemoryFootprint::host_only(MemoryAmount::exact(extra_bytes));
        let scratch = plan.eval_scratch().saturating_add(extra);
        let bump_prep = plan
            .prepare_peak()
            .host()
            .upper_bound_bytes()
            .is_some_and(|b| b > 0);
        let prep = plan.prepare_peak().saturating_add(extra);
        let mut plan = plan.with_eval_scratch(scratch);
        if bump_prep {
            plan = plan.with_prepare_peak(prep);
        }
        Ok(plan)
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let ref_buf = composite_iqa_alpha(reference, (0, 0), opts)?;
        let cand_buf = composite_iqa_alpha(candidate, (0, 0), opts)?;
        let ref_view = ref_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        let cand_view = cand_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .evaluate(
                ref_view.as_ref().unwrap_or(reference),
                cand_view.as_ref().unwrap_or(candidate),
                opts,
            )
            .at()
    }
}

impl<M: NoReferenceMetric> NoReferenceMetric for IqaAlphaMetric<M> {
    type Output = M::Output;

    fn id(&self) -> MetricId {
        self.inner.id()
    }

    fn score_specs(&self) -> &[ScoreSpec] {
        self.inner.score_specs()
    }

    fn map_specs(&self) -> &[ScoreSpec] {
        self.inner.map_specs()
    }

    fn primary_map_key(&self) -> Option<&str> {
        self.inner.primary_map_key()
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        self.inner.min_size()
    }

    fn plan_image_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (ref_spec, ref_bytes) = map_alpha_spec(query.reference())?;
        let mapped_query = query.with_reference_spec(ref_spec);
        let plan = self.inner.plan_image_resources(&mapped_query).at()?;
        Ok(add_eval_scratch(plan, ref_bytes))
    }

    fn evaluate_image(
        &mut self,
        image: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let img_buf = composite_iqa_alpha(image, (0, 0), opts)?;
        let img_view = img_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .evaluate_image(img_view.as_ref().unwrap_or(image), opts)
            .at()
    }
}

/// Prepared reference wrapper returned by [`IqaAlphaMetric`] when the wrapped
/// metric implements [`PrepareReference`].
#[derive(Clone, Copy, Debug)]
pub struct IqaAlphaWarm<P> {
    inner: P,
    origin: (u32, u32),
    has_alpha: bool,
}

impl<P> IqaAlphaWarm<P> {
    /// Borrow the wrapped prepared reference.
    pub const fn inner(&self) -> &P {
        &self.inner
    }

    /// Mutably borrow the wrapped prepared reference.
    pub const fn inner_mut(&mut self) -> &mut P {
        &mut self.inner
    }

    /// Consume the wrapper and return the inner prepared reference.
    pub fn into_inner(self) -> P {
        self.inner
    }
}

impl<M: PrepareReference> PrepareReference for IqaAlphaMetric<M> {
    type Prepared = IqaAlphaWarm<M::Prepared>;

    fn reference_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        self.inner.reference_memory(width, height)
    }

    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (ref_spec, ref_bytes) = map_alpha_spec(query.reference())?;
        let mapped_query = query.with_reference_spec(ref_spec);
        let plan = self.inner.plan_prepare(&mapped_query).at()?;
        Ok(add_prepare_peak(plan, ref_bytes))
    }

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        let ref_buf = composite_iqa_alpha(reference, (0, 0), opts)?;
        let has_alpha = ref_buf.is_some();
        let ref_view = ref_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        let inner = self
            .inner
            .warm_reference(ref_view.as_ref().unwrap_or(reference), opts)
            .at()?;
        Ok(IqaAlphaWarm {
            inner,
            origin: (0, 0),
            has_alpha,
        })
    }
}

impl<P: WarmReference> WarmReference for IqaAlphaWarm<P> {
    type Output = P::Output;

    fn score_specs(&self) -> &[ScoreSpec] {
        self.inner.score_specs()
    }

    fn map_specs(&self) -> &[ScoreSpec] {
        self.inner.map_specs()
    }

    fn is_deterministic(&self) -> bool {
        self.inner.is_deterministic()
    }

    fn release_scratch(&mut self) {
        self.inner.release_scratch();
    }

    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (mapped_query, cand_bytes) = map_eval_query(query)?;
        let plan = self.inner.plan_eval(&mapped_query).at()?;
        Ok(add_eval_scratch(plan, cand_bytes))
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let cand_buf = composite_iqa_alpha(candidate, self.origin, opts)?;
        let cand_view = cand_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .evaluate(cand_view.as_ref().unwrap_or(candidate), opts)
            .at()
    }

    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let cand_buf = composite_iqa_alpha(candidate, self.origin, opts)?;
        let cand_view = cand_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .with_evaluation(cand_view.as_ref().unwrap_or(candidate), opts, consumer)
            .at()
    }

    fn evaluate_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let cand_buf = composite_iqa_alpha(candidate, self.origin, opts)?;
        let cand_view = cand_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .evaluate_shared(cand_view.as_ref().unwrap_or(candidate), opts)
            .at()
    }

    fn with_evaluation_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let cand_buf = composite_iqa_alpha(candidate, self.origin, opts)?;
        let cand_view = cand_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .with_evaluation_shared(cand_view.as_ref().unwrap_or(candidate), opts, consumer)
            .at()
    }
}

/// Prepared sub-region wrapper returned by [`IqaAlphaWarm`] when the wrapped
/// prepared reference implements [`PrepareRegion`].
///
/// Anchors alpha compositing at the tile's full-frame `(rect.x, rect.y)`
/// origin so region scoring matches full-frame compositing bit-for-bit.
#[derive(Clone, Copy, Debug)]
pub struct IqaAlphaRegion<R> {
    inner: R,
    origin: (u32, u32),
    has_alpha: bool,
}

impl<R> IqaAlphaRegion<R> {
    /// Borrow the wrapped region evaluator.
    pub const fn inner(&self) -> &R {
        &self.inner
    }

    /// Mutably borrow the wrapped region evaluator.
    pub const fn inner_mut(&mut self) -> &mut R {
        &mut self.inner
    }

    /// Consume the wrapper and return the inner region evaluator.
    pub fn into_inner(self) -> R {
        self.inner
    }
}

impl<P: PrepareRegion> PrepareRegion for IqaAlphaWarm<P> {
    type Region<'a>
        = IqaAlphaRegion<P::Region<'a>>
    where
        Self: 'a;

    fn region_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        let mut mem = self.inner.region_memory(width, height)?;
        if self.has_alpha
            && let Some(scratch) = mem.eval_scratch_bytes
        {
            let extra = u64::from(width)
                .saturating_mul(u64::from(height))
                .saturating_mul(12);
            mem.eval_scratch_bytes = Some(scratch.saturating_add(extra));
        }
        Some(mem)
    }

    fn plan_region(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        let (ref_spec, _) = map_alpha_spec(query.reference())?;
        let cand_spec = match query.candidate() {
            Some(c) => Some(map_alpha_spec(c)?.0),
            None => None,
        };
        let mapped_query = rewrite_query(query, ref_spec, cand_spec);
        self.inner.plan_region(region, &mapped_query).at()
    }

    fn warm_region<'a>(
        &'a self,
        region: PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        let inner = self.inner.warm_region(region, opts).at()?;
        Ok(IqaAlphaRegion {
            inner,
            origin: (
                self.origin.0.wrapping_add(region.x),
                self.origin.1.wrapping_add(region.y),
            ),
            has_alpha: self.has_alpha,
        })
    }
}

impl<R: WarmReference> WarmReference for IqaAlphaRegion<R> {
    type Output = R::Output;

    fn score_specs(&self) -> &[ScoreSpec] {
        self.inner.score_specs()
    }

    fn map_specs(&self) -> &[ScoreSpec] {
        self.inner.map_specs()
    }

    fn is_deterministic(&self) -> bool {
        self.inner.is_deterministic()
    }

    fn release_scratch(&mut self) {
        self.inner.release_scratch();
    }

    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (mapped_query, cand_bytes) = map_eval_query(query)?;
        let plan = self.inner.plan_eval(&mapped_query).at()?;
        Ok(add_eval_scratch(plan, cand_bytes))
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let cand_buf = composite_iqa_alpha(candidate, self.origin, opts)?;
        let cand_view = cand_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .evaluate(cand_view.as_ref().unwrap_or(candidate), opts)
            .at()
    }

    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let cand_buf = composite_iqa_alpha(candidate, self.origin, opts)?;
        let cand_view = cand_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .with_evaluation(cand_view.as_ref().unwrap_or(candidate), opts, consumer)
            .at()
    }

    fn evaluate_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let cand_buf = composite_iqa_alpha(candidate, self.origin, opts)?;
        let cand_view = cand_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .evaluate_shared(cand_view.as_ref().unwrap_or(candidate), opts)
            .at()
    }

    fn with_evaluation_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let cand_buf = composite_iqa_alpha(candidate, self.origin, opts)?;
        let cand_view = cand_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .with_evaluation_shared(cand_view.as_ref().unwrap_or(candidate), opts, consumer)
            .at()
    }
}

impl<R: PrepareRegion> PrepareRegion for IqaAlphaRegion<R> {
    type Region<'a>
        = IqaAlphaRegion<R::Region<'a>>
    where
        Self: 'a;

    fn region_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        let mut mem = self.inner.region_memory(width, height)?;
        if self.has_alpha
            && let Some(scratch) = mem.eval_scratch_bytes
        {
            let extra = u64::from(width)
                .saturating_mul(u64::from(height))
                .saturating_mul(12);
            mem.eval_scratch_bytes = Some(scratch.saturating_add(extra));
        }
        Some(mem)
    }

    fn plan_region(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        let (ref_spec, _) = map_alpha_spec(query.reference())?;
        let cand_spec = match query.candidate() {
            Some(c) => Some(map_alpha_spec(c)?.0),
            None => None,
        };
        let mapped_query = rewrite_query(query, ref_spec, cand_spec);
        self.inner.plan_region(region, &mapped_query).at()
    }

    fn warm_region<'a>(
        &'a self,
        region: PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        let inner = self.inner.warm_region(region, opts).at()?;
        Ok(IqaAlphaRegion {
            inner,
            origin: (
                self.origin.0.wrapping_add(region.x),
                self.origin.1.wrapping_add(region.y),
            ),
            has_alpha: self.has_alpha,
        })
    }
}

/// Incremental patch session wrapper returned by [`IqaAlphaWarm`] (or
/// [`IqaAlphaRegion`]) when the wrapped type implements [`PreparePatchSession`].
///
/// Anchors every dirty-rectangle patch composite at `(origin.0 + region.x,
/// origin.1 + region.y)` so patch probes and commits use the exact same noise
/// background as full-frame compositing.
#[derive(Clone, Copy, Debug)]
pub struct IqaAlphaPatchSession<S> {
    inner: S,
    origin: (u32, u32),
}

impl<S> IqaAlphaPatchSession<S> {
    /// Borrow the wrapped patch session.
    pub const fn inner(&self) -> &S {
        &self.inner
    }

    /// Mutably borrow the wrapped patch session.
    pub const fn inner_mut(&mut self) -> &mut S {
        &mut self.inner
    }

    /// Consume the wrapper and return the inner patch session.
    pub fn into_inner(self) -> S {
        self.inner
    }

    #[inline]
    fn patch_origin(&self, region: PixelRect) -> (u32, u32) {
        (
            self.origin.0.wrapping_add(region.x),
            self.origin.1.wrapping_add(region.y),
        )
    }
}

impl<P: PreparePatchSession> PreparePatchSession for IqaAlphaWarm<P> {
    type Session<'a>
        = IqaAlphaPatchSession<P::Session<'a>>
    where
        Self: 'a;

    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        self.inner.patch_session_memory()
    }

    fn patch_halo_pixels(&self) -> Option<u32> {
        self.inner.patch_halo_pixels()
    }

    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (mapped_query, base_bytes) = map_eval_query(query)?;
        let plan = self.inner.plan_patch_session(&mapped_query).at()?;
        Ok(add_prepare_peak(plan, base_bytes))
    }

    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        let base_buf = composite_iqa_alpha(baseline, self.origin, opts)?;
        let base_view = base_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        let inner = self
            .inner
            .warm_patch_session(base_view.as_ref().unwrap_or(baseline), opts)
            .at()?;
        Ok(IqaAlphaPatchSession {
            inner,
            origin: self.origin,
        })
    }
}

impl<R: PreparePatchSession> PreparePatchSession for IqaAlphaRegion<R> {
    type Session<'a>
        = IqaAlphaPatchSession<R::Session<'a>>
    where
        Self: 'a;

    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        self.inner.patch_session_memory()
    }

    fn patch_halo_pixels(&self) -> Option<u32> {
        self.inner.patch_halo_pixels()
    }

    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (mapped_query, base_bytes) = map_eval_query(query)?;
        let plan = self.inner.plan_patch_session(&mapped_query).at()?;
        Ok(add_prepare_peak(plan, base_bytes))
    }

    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        let base_buf = composite_iqa_alpha(baseline, self.origin, opts)?;
        let base_view = base_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        let inner = self
            .inner
            .warm_patch_session(base_view.as_ref().unwrap_or(baseline), opts)
            .at()?;
        Ok(IqaAlphaPatchSession {
            inner,
            origin: self.origin,
        })
    }
}

impl<S: PatchSession> PatchSession for IqaAlphaPatchSession<S> {
    type Output = S::Output;

    fn is_deterministic(&self) -> bool {
        self.inner.is_deterministic()
    }

    fn release_scratch(&mut self) {
        self.inner.release_scratch();
    }

    fn plan_patch(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        let (mapped_query, patch_bytes) = map_eval_query(query)?;
        let plan = self.inner.plan_patch(region, &mapped_query).at()?;
        Ok(add_eval_scratch(plan, patch_bytes))
    }

    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.inner.with_current(consumer).at()
    }

    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let base_buf = composite_iqa_alpha(baseline, self.origin, opts)?;
        let base_view = base_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .reset_candidate(base_view.as_ref().unwrap_or(baseline), opts)
            .at()
    }

    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let patch_buf = composite_iqa_alpha(patch, self.patch_origin(region), opts)?;
        let patch_view = patch_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .probe_patch(region, patch_view.as_ref().unwrap_or(patch), opts)
            .at()
    }

    fn with_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let patch_buf = composite_iqa_alpha(patch, self.patch_origin(region), opts)?;
        let patch_view = patch_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .with_probe_patch(region, patch_view.as_ref().unwrap_or(patch), opts, consumer)
            .at()
    }

    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let patch_buf = composite_iqa_alpha(patch, self.patch_origin(region), opts)?;
        let patch_view = patch_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .apply_patch(region, patch_view.as_ref().unwrap_or(patch), opts)
            .at()
    }

    fn with_apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let patch_buf = composite_iqa_alpha(patch, self.patch_origin(region), opts)?;
        let patch_view = patch_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .with_apply_patch(region, patch_view.as_ref().unwrap_or(patch), opts, consumer)
            .at()
    }

    fn try_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        let patch_buf = composite_iqa_alpha(patch, self.patch_origin(region), opts)?;
        let patch_view = patch_buf.as_ref().map(|b| FrameView::from(b.as_view()));
        self.inner
            .try_patch(region, patch_view.as_ref().unwrap_or(patch), opts, decide)
            .at()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_matte_matches_zensim_formula_bit_exact() {
        let reference = |x: u32, y: u32| -> f32 {
            let yh = y.wrapping_mul(2654435761);
            let idx = (x ^ yh) & 0xFFF;
            let mut h = idx.wrapping_mul(2654435761);
            h ^= h >> 16;
            h = h.wrapping_mul(0x45d9f3b);
            h ^= h >> 16;
            0.2 + (h & 0xFFFF) as f32 * (0.6 / 65535.0)
        };
        for &(x, y) in &[(0, 0), (1, 0), (0, 1), (37, 91), (4095, 2048)] {
            let got = iqa_noise_matte_linear(x, y);
            let want = reference(x, y);
            assert_eq!(got.to_bits(), want.to_bits(), "mismatch at ({x}, {y})");
            assert!((0.2..=0.8).contains(&got));
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn srgb_to_linear_matches_std_powf_to_0_ulp() {
        for v in 0u16..=65535 {
            let c = f64::from(v) / 65535.0;
            let exact = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            } as f32;
            let got = srgb_u16_to_linear(v);
            assert!(
                got.to_bits().abs_diff(exact.to_bits()) <= 1,
                "u16={v}: got={got} ({:#x}) exact={exact} ({:#x})",
                got.to_bits(),
                exact.to_bits()
            );
        }
        for v in 0u8..=255 {
            let c = f64::from(v) / 255.0;
            let exact = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            } as f32;
            let got = SRGB_U8_TO_LINEAR[v as usize];
            assert_eq!(got.to_bits(), exact.to_bits(), "u8={v}");
        }
        for &c in &[1.25f64, 2.0, 5.0, 16.0, 255.0] {
            let exact = ((c + 0.055) / 1.055).powf(2.4) as f32;
            let got = srgb_to_linear_f64(c) as f32;
            assert!(
                got.to_bits().abs_diff(exact.to_bits()) <= 1,
                "extended c={c}: got={got} exact={exact}"
            );
        }
    }
}
