//! Paired `zenbench` benchmarks for `zenpsy_api::alpha::normalize`.
//!
//! Run:
//!   cargo bench -p zenpsy-api --features alpha --bench alpha

use std::sync::Arc;
use std::time::Duration;
use zenbench::prelude::*;
use zenpsy_api::alpha::{MattePattern, normalize};
use zenpsy_api::zenpixels::{
    AlphaMode, ColorSpace, PixelBuf, PixelFormat, PixelView, SampleLayout, formats,
};
use zenpsy_api::{EvalOpts, FrameView};

fn srgb_u8_to_linear_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let s = i as f64 / 255.0;
        let lin = if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        };
        *slot = lin as f32;
    }
    lut
}

/// Direct `zensim`-formula `RGBA8_SRGB -> RGBF32_LINEAR` reference baseline
/// producing an owned `PixelBuf` for apples-to-apples comparison against
/// `alpha::normalize`.
fn zensim_direct_rgba8_to_linear(rgba: &[u8], w: u32, h: u32, lut: &[f32; 256]) -> PixelBuf {
    let sample_count = (w as usize) * (h as usize) * 3;
    let mut out = vec![0.0f32; sample_count];
    let row_bytes = (w as usize) * 4;
    let out_row_samples = (w as usize) * 3;
    let pat = MattePattern::LinearNoise02To08;
    for y in 0..h {
        let src = &rgba[(y as usize) * row_bytes..(y as usize + 1) * row_bytes];
        let dst = &mut out[(y as usize) * out_row_samples..(y as usize + 1) * out_row_samples];
        let (src_px, _) = src.as_chunks::<4>();
        let (dst_px, _) = dst.as_chunks_mut::<3>();
        for (x, (&[r, g, b, a], out_px)) in src_px.iter().zip(dst_px.iter_mut()).enumerate() {
            if a == 255 {
                *out_px = [lut[r as usize], lut[g as usize], lut[b as usize]];
            } else if a == 0 {
                let bg = pat.sample_linear(x as u32, y);
                *out_px = [bg, bg, bg];
            } else {
                let alpha = a as f32 * (1.0 / 255.0);
                let inv = 1.0 - alpha;
                let bg = pat.sample_linear(x as u32, y);
                let bg_term = bg * inv;
                let rl = lut[r as usize];
                let gl = lut[g as usize];
                let bl = lut[b as usize];
                *out_px = [
                    rl.mul_add(alpha, bg_term),
                    gl.mul_add(alpha, bg_term),
                    bl.mul_add(alpha, bg_term),
                ];
            }
        }
    }
    PixelBuf::from_samples(out, w, h, &formats::RGBF32_LINEAR).unwrap()
}

/// Scalar `RGBAF32_LINEAR -> RGBF32_LINEAR` reference baseline (matching
/// `composite_row_tier_scalar_t` + validation) for paired A/B comparison against
/// `alpha::normalize`'s `archmage`/`magetypes` SIMD path.
fn scalar_rgbaf32_to_linear(rgba_bytes: &[u8], w: u32, h: u32, premul: bool) -> PixelBuf {
    let rgba: &[f32] = bytemuck::cast_slice(rgba_bytes);
    let sample_count = (w as usize) * (h as usize) * 3;
    let mut out = vec![0.0f32; sample_count];
    let pat = MattePattern::LinearNoise02To08;
    let row_in = (w as usize) * 4;
    let row_out = (w as usize) * 3;
    for y in 0..h {
        let src = &rgba[(y as usize) * row_in..(y as usize + 1) * row_in];
        let dst = &mut out[(y as usize) * row_out..(y as usize + 1) * row_out];
        let (src_px, _) = src.as_chunks::<4>();
        let (dst_px, _) = dst.as_chunks_mut::<3>();
        for (x, (&[r, g, b, a], out_px)) in src_px.iter().zip(dst_px.iter_mut()).enumerate() {
            assert!(r.is_finite() && g.is_finite() && b.is_finite() && (0.0..=1.0).contains(&a));
            let bg = pat.sample_linear(x as u32, y);
            let bg_term = bg * (1.0 - a);
            *out_px = if premul {
                [r + bg_term, g + bg_term, b + bg_term]
            } else {
                [r * a + bg_term, g * a + bg_term, b * a + bg_term]
            };
        }
    }
    PixelBuf::from_samples(out, w, h, &formats::RGBF32_LINEAR).unwrap()
}

fn make_rgb8(w: u32, h: u32) -> Vec<u8> {
    let n = (w as usize) * (h as usize);
    let mut out = Vec::with_capacity(n * 3);
    for i in 0..n {
        out.push(((i.wrapping_mul(37).wrapping_add(11)) & 0xFF) as u8);
        out.push(((i.wrapping_mul(73).wrapping_add(29)) & 0xFF) as u8);
        out.push(((i.wrapping_mul(131).wrapping_add(53)) & 0xFF) as u8);
    }
    out
}

/// Mixed straight RGBA8 with ~25% `a = 0`, ~25% `a = 255`, and ~50% semi-transparent `1..=254`.
fn make_rgba8_mixed(w: u32, h: u32) -> Vec<u8> {
    let n = (w as usize) * (h as usize);
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let r = ((i.wrapping_mul(37).wrapping_add(11)) & 0xFF) as u8;
        let g = ((i.wrapping_mul(73).wrapping_add(29)) & 0xFF) as u8;
        let b = ((i.wrapping_mul(131).wrapping_add(53)) & 0xFF) as u8;
        let a = match i & 3 {
            0 => 0,
            1 => 255,
            _ => (1 + ((i.wrapping_mul(19).wrapping_add(7)) % 254)) as u8,
        };
        out.extend_from_slice(&[r, g, b, a]);
    }
    out
}

fn make_rgba8_premul(straight: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(straight.len());
    let (pxs, _) = straight.as_chunks::<4>();
    for &[r, g, b, a] in pxs {
        let pr = ((u16::from(r) * u16::from(a) + 127) / 255) as u8;
        let pg = ((u16::from(g) * u16::from(a) + 127) / 255) as u8;
        let pb = ((u16::from(b) * u16::from(a) + 127) / 255) as u8;
        out.extend_from_slice(&[pr, pg, pb, a]);
    }
    out
}

fn make_rgba16_mixed(rgba8: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba8.len() * 2);
    for &b in rgba8 {
        let v = u16::from(b) * 257;
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn make_rgbaf32_mixed(rgba8: &[u8], lut: &[f32; 256]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba8.len() * 4);
    let (pxs, _) = rgba8.as_chunks::<4>();
    for &[r, g, b, a] in pxs {
        out.extend_from_slice(&lut[r as usize].to_ne_bytes());
        out.extend_from_slice(&lut[g as usize].to_ne_bytes());
        out.extend_from_slice(&lut[b as usize].to_ne_bytes());
        out.extend_from_slice(&(a as f32 * (1.0 / 255.0)).to_ne_bytes());
    }
    out
}

fn make_rgbaf32_premul(rgba8: &[u8], lut: &[f32; 256]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba8.len() * 4);
    let (pxs, _) = rgba8.as_chunks::<4>();
    for &[r, g, b, a] in pxs {
        let af = a as f32 * (1.0 / 255.0);
        out.extend_from_slice(&(lut[r as usize] * af).to_ne_bytes());
        out.extend_from_slice(&(lut[g as usize] * af).to_ne_bytes());
        out.extend_from_slice(&(lut[b as usize] * af).to_ne_bytes());
        out.extend_from_slice(&af.to_ne_bytes());
    }
    out
}

fn main() {
    let lut = Arc::new(srgb_u8_to_linear_lut());
    let premul_u8_fmt = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::SRGB.with_alpha(AlphaMode::Premultiplied),
    )
    .unwrap();
    let premul_f32_fmt = PixelFormat::new(
        SampleLayout::RGBAF32,
        ColorSpace::LINEAR_SRGB.with_alpha(AlphaMode::Premultiplied),
    )
    .unwrap();

    zenbench::run(|suite| {
        for &(label, w, h) in &[("512x512", 512u32, 512u32), ("1920x1080", 1920u32, 1080u32)] {
            let pixels = u64::from(w) * u64::from(h);
            let rgb8 = Arc::new(make_rgb8(w, h));
            let rgba8 = Arc::new(make_rgba8_mixed(w, h));
            let rgba8_premul = Arc::new(make_rgba8_premul(&rgba8));
            let rgba16 = Arc::new(make_rgba16_mixed(&rgba8));
            let rgbaf32 = Arc::new(make_rgbaf32_mixed(&rgba8, &lut));
            let rgbaf32_premul = Arc::new(make_rgbaf32_premul(&rgba8, &lut));

            // 1. Opaque RGB8_SRGB passthrough
            {
                let buf = Arc::clone(&rgb8);
                suite.group(format!("opaque_rgb8_passthrough/{label}"), move |g| {
                    g.throughput(Throughput::Elements(pixels));
                    g.config().max_time(Duration::from_millis(800));
                    g.bench("normalize", move |b| {
                        let view = PixelView::from_bytes(&buf, w, h, &formats::RGB8_SRGB).unwrap();
                        let frame = FrameView::from(view);
                        let opts = EvalOpts::new();
                        b.iter(|| {
                            let norm =
                                normalize(black_box(&frame), MattePattern::default(), (0, 0), opts)
                                    .unwrap();
                            black_box(norm.is_composited())
                        })
                    });
                });
            }

            // 2. RGBA8_SRGB straight: paired A/B against zensim-formula direct baseline
            {
                let buf_a = Arc::clone(&rgba8);
                let buf_b = Arc::clone(&rgba8);
                let lut_b = Arc::clone(&lut);
                suite.group(format!("rgba8_srgb_straight/{label}"), move |g| {
                    g.throughput(Throughput::Elements(pixels));
                    g.config().max_time(Duration::from_millis(1200));
                    g.bench("normalize", move |b| {
                        let view =
                            PixelView::from_bytes(&buf_a, w, h, &formats::RGBA8_SRGB).unwrap();
                        let frame = FrameView::from(view);
                        let opts = EvalOpts::new();
                        b.iter(|| {
                            let norm =
                                normalize(black_box(&frame), MattePattern::default(), (0, 0), opts)
                                    .unwrap();
                            let owned = norm.into_owned().unwrap();
                            black_box(owned.as_view().row(h - 1)[0])
                        })
                    });
                    g.bench("zensim_direct", move |b| {
                        b.iter(|| {
                            let owned =
                                zensim_direct_rgba8_to_linear(black_box(&buf_b), w, h, &lut_b);
                            black_box(owned.as_view().row(h - 1)[0])
                        })
                    });
                });
            }

            // 3. RGBA8_SRGB premultiplied
            {
                let buf = Arc::clone(&rgba8_premul);
                let fmt = premul_u8_fmt.clone();
                suite.group(format!("rgba8_srgb_premul/{label}"), move |g| {
                    g.throughput(Throughput::Elements(pixels));
                    g.config().max_time(Duration::from_millis(1000));
                    g.bench("normalize", move |b| {
                        let view = PixelView::from_bytes(&buf, w, h, &fmt).unwrap();
                        let frame = FrameView::from(view);
                        let opts = EvalOpts::new();
                        b.iter(|| {
                            let norm =
                                normalize(black_box(&frame), MattePattern::default(), (0, 0), opts)
                                    .unwrap();
                            let owned = norm.into_owned().unwrap();
                            black_box(owned.as_view().row(h - 1)[0])
                        })
                    });
                });
            }

            // 4. Display P3 RGBA8 straight
            {
                let buf = Arc::clone(&rgba8);
                suite.group(format!("display_p3_rgba8_straight/{label}"), move |g| {
                    g.throughput(Throughput::Elements(pixels));
                    g.config().max_time(Duration::from_millis(1000));
                    g.bench("normalize", move |b| {
                        let view =
                            PixelView::from_bytes(&buf, w, h, &formats::RGBA8_DISPLAY_P3).unwrap();
                        let frame = FrameView::from(view);
                        let opts = EvalOpts::new();
                        b.iter(|| {
                            let norm =
                                normalize(black_box(&frame), MattePattern::default(), (0, 0), opts)
                                    .unwrap();
                            let owned = norm.into_owned().unwrap();
                            black_box(owned.as_view().row(h - 1)[0])
                        })
                    });
                });
            }

            // 5. RGBA16 BT.709 sRGB straight
            {
                let buf = Arc::clone(&rgba16);
                suite.group(format!("rgba16_srgb_straight/{label}"), move |g| {
                    g.throughput(Throughput::Elements(pixels));
                    g.config().max_time(Duration::from_millis(1000));
                    g.bench("normalize", move |b| {
                        let view =
                            PixelView::from_bytes(&buf, w, h, &formats::RGBA16_SRGB).unwrap();
                        let frame = FrameView::from(view);
                        let opts = EvalOpts::new();
                        b.iter(|| {
                            let norm =
                                normalize(black_box(&frame), MattePattern::default(), (0, 0), opts)
                                    .unwrap();
                            let owned = norm.into_owned().unwrap();
                            black_box(owned.as_view().row(h - 1)[0])
                        })
                    });
                });
            }

            // 6. RGBAF32_LINEAR straight: paired A/B normalize (SIMD) vs scalar baseline
            {
                let buf_a = Arc::clone(&rgbaf32);
                let buf_b = Arc::clone(&rgbaf32);
                suite.group(format!("rgbaf32_linear_straight/{label}"), move |g| {
                    g.throughput(Throughput::Elements(pixels));
                    g.config().max_time(Duration::from_millis(1200));
                    g.bench("normalize", move |b| {
                        let view =
                            PixelView::from_bytes(&buf_a, w, h, &formats::RGBAF32_LINEAR).unwrap();
                        let frame = FrameView::from(view);
                        let opts = EvalOpts::new();
                        b.iter(|| {
                            let norm =
                                normalize(black_box(&frame), MattePattern::default(), (0, 0), opts)
                                    .unwrap();
                            let owned = norm.into_owned().unwrap();
                            black_box(owned.as_view().row(h - 1)[0])
                        })
                    });
                    g.bench("scalar_ref", move |b| {
                        b.iter(|| {
                            let owned = scalar_rgbaf32_to_linear(black_box(&buf_b), w, h, false);
                            black_box(owned.as_view().row(h - 1)[0])
                        })
                    });
                });
            }

            // 7. RGBAF32_LINEAR premultiplied: paired A/B normalize (SIMD) vs scalar baseline
            {
                let buf_a = Arc::clone(&rgbaf32_premul);
                let buf_b = Arc::clone(&rgbaf32_premul);
                let fmt = premul_f32_fmt.clone();
                suite.group(format!("rgbaf32_linear_premul/{label}"), move |g| {
                    g.throughput(Throughput::Elements(pixels));
                    g.config().max_time(Duration::from_millis(1200));
                    g.bench("normalize", move |b| {
                        let view = PixelView::from_bytes(&buf_a, w, h, &fmt).unwrap();
                        let frame = FrameView::from(view);
                        let opts = EvalOpts::new();
                        b.iter(|| {
                            let norm =
                                normalize(black_box(&frame), MattePattern::default(), (0, 0), opts)
                                    .unwrap();
                            let owned = norm.into_owned().unwrap();
                            black_box(owned.as_view().row(h - 1)[0])
                        })
                    });
                    g.bench("scalar_ref", move |b| {
                        b.iter(|| {
                            let owned = scalar_rgbaf32_to_linear(black_box(&buf_b), w, h, true);
                            black_box(owned.as_view().row(h - 1)[0])
                        })
                    });
                });
            }
        }
    });
}
