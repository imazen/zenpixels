//! 4K UHD (3840x2160) benchmark suite for `zenpixels-convert` 0.5 greenfield engine.
//!
//! Compares `Accelerators::ALL` (AVX2/SIMD) vs `Accelerators::SCALAR` across all
//! core pipeline families at full 4K UHD resolution (`8,294,400` px/frame), matching
//! the frame size and byte-throughput convention of `benchmarks/baseline_4k_2026-11-21.md`
//! for direct 0.5 vs 0.4 comparison.
//!
//! Run:
//!   cargo bench -p zenpixels-convert --all-features --bench bench_05_4k -- --no-busy-gate

use std::sync::{Arc, Mutex};
use std::time::Duration;
use zenbench::prelude::*;
use zenpixels_convert::gainmap::{
    GainMapApplier, GainMapApplyConfig, GainMapDownsample, GainMapExtractConfig, GainMapResample,
    extract_gain_map_only,
};
use zenpixels_convert::{
    Accelerators, AlphaMode, AlphaPolicy, BitPacking, ChannelOrder, Color, ColorSpace,
    ConvertPolicy, DepthPolicy, DiffuseWhite, DualLayerHdrView, GainMapMetadata, GamutPolicy,
    HlgMode, HlgRendering, LumaCoefficients, Nits, Orientation, PerceptualSpace, PixelBuf,
    PixelFormat, Primaries, RowPlan, SampleLayout, SampleType, SignalRange, Transfer,
    apply_orientation_into,
};

const W: u32 = 3840;
const H: u32 = 2160;
const PIXELS: usize = (W as usize) * (H as usize);

struct FrameScratch {
    src: Vec<u8>,
    dst: Vec<u8>,
}

impl FrameScratch {
    fn new() -> Self {
        Self {
            src: Vec::new(),
            dst: Vec::new(),
        }
    }

    fn prepare(
        &mut self,
        source_format: &PixelFormat,
        destination_format: &PixelFormat,
    ) -> (&[u8], &mut [u8]) {
        let sb = PIXELS * source_format.layout().bytes_per_pixel();
        let db = PIXELS * destination_format.layout().bytes_per_pixel();
        if self.src.len() < sb {
            self.src.resize(sb, 0);
        }
        if self.dst.len() < db {
            self.dst.resize(db, 0);
        }
        match source_format.layout().sample() {
            SampleType::U8 => {
                for (i, b) in self.src[..sb].iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(37).wrapping_add(11)) % 251) as u8;
                }
            }
            SampleType::U16 => {
                for (i, chunk) in self.src[..sb].as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let v = ((i.wrapping_mul(9973).wrapping_add(12345)) & 0xFFFF) as u16;
                    *chunk = v.to_ne_bytes();
                }
            }
            SampleType::F16 => {
                for (i, chunk) in self.src[..sb].as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let f = ((i % 257) as f32) / 256.0;
                    let h = half::f16::from_f32(f).to_bits();
                    *chunk = h.to_ne_bytes();
                }
            }
            SampleType::F32 => {
                for (i, chunk) in self.src[..sb].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let f = ((i.wrapping_mul(37).wrapping_add(13)) % 1009) as f32 / 1008.0;
                    *chunk = f.to_ne_bytes();
                }
            }
            _ => {}
        }
        (&self.src[..sb], &mut self.dst[..db])
    }
}

struct Case {
    name: &'static str,
    src: PixelFormat,
    dst: PixelFormat,
    policy: ConvertPolicy,
    hdr_peak: Option<Nits>,
}

fn rgb(
    layout: SampleLayout,
    primaries: Primaries,
    transfer: Transfer,
    alpha: AlphaMode,
) -> PixelFormat {
    PixelFormat::new(
        layout,
        ColorSpace::Rgb {
            primaries,
            transfer,
            range: SignalRange::Full,
            alpha,
            diffuse_white: None,
        },
    )
    .unwrap()
}

fn cases() -> Vec<Case> {
    let p_perm = ConvertPolicy::permissive();
    let p_trunc = ConvertPolicy::permissive().with_depth(DepthPolicy::Truncate);
    let p_dither = ConvertPolicy::permissive().with_depth(DepthPolicy::OrderedDither);
    let p_soft = ConvertPolicy::permissive().with_gamut(GamutPolicy::SoftCompress);
    let p_matte = ConvertPolicy::permissive().with_alpha(AlphaPolicy::CompositeOnto(Color::BLACK));
    let p_hdr_work = ConvertPolicy::working_linear();
    let p_hdr_sdr =
        ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive(100.0).unwrap());

    let rgbf32_srgb = rgb(
        SampleLayout::RGBF32,
        Primaries::Bt709,
        Transfer::Srgb,
        AlphaMode::None,
    );
    let rgbf32_bt709 = rgb(
        SampleLayout::RGBF32,
        Primaries::Bt709,
        Transfer::Bt709,
        AlphaMode::None,
    );
    let rgbf32_g22 = rgb(
        SampleLayout::RGBF32,
        Primaries::AdobeRgb,
        Transfer::Gamma22,
        AlphaMode::None,
    );
    let rgbf32_p3_srgb = rgb(
        SampleLayout::RGBF32,
        Primaries::DisplayP3,
        Transfer::Srgb,
        AlphaMode::None,
    );
    let rgbf32_p3_lin = rgb(
        SampleLayout::RGBF32,
        Primaries::DisplayP3,
        Transfer::Linear,
        AlphaMode::None,
    );
    let rgb8_p3 = rgb(
        SampleLayout::RGB8,
        Primaries::DisplayP3,
        Transfer::Srgb,
        AlphaMode::None,
    );
    let rgb16_p3 = rgb(
        SampleLayout::RGB16,
        Primaries::DisplayP3,
        Transfer::Srgb,
        AlphaMode::None,
    );
    let rgb16_pq = PixelFormat::RGB16_BT2100_PQ;
    let rgb16_hlg = PixelFormat::new(
        SampleLayout::RGB16,
        ColorSpace::Rgb {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Hlg(HlgMode::Display(HlgRendering::REFERENCE_1000_NIT)),
            range: SignalRange::Full,
            alpha: AlphaMode::None,
            diffuse_white: Some(DiffuseWhite::BT2408),
        },
    )
    .unwrap();
    let rgbf32_bt2020_lin = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::Rgb {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Linear,
            range: SignalRange::Full,
            alpha: AlphaMode::None,
            diffuse_white: Some(DiffuseWhite::BT2408),
        },
    )
    .unwrap();
    let rgba8_premul = rgb(
        SampleLayout::RGBA8,
        Primaries::Bt709,
        Transfer::Srgb,
        AlphaMode::Premultiplied,
    );
    let oklab_f32 = PixelFormat::OKLAB_F32;
    let jzazbz_f32 = PixelFormat::new(
        SampleLayout::new(SampleType::F32, ChannelOrder::Perceptual3),
        ColorSpace::Perceptual {
            space: PerceptualSpace::Jzazbz,
            alpha: AlphaMode::None,
        },
    )
    .unwrap();
    let rgb8_narrow = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::Rgb {
            primaries: Primaries::Bt709,
            transfer: Transfer::Srgb,
            range: SignalRange::Narrow,
            alpha: AlphaMode::None,
            diffuse_white: None,
        },
    )
    .unwrap();
    let rgb_p010 = PixelFormat::new(
        SampleLayout::RGB16
            .try_with_packing(BitPacking::P010)
            .unwrap(),
        ColorSpace::Rgb {
            primaries: Primaries::Bt709,
            transfer: Transfer::Srgb,
            range: SignalRange::Full,
            alpha: AlphaMode::None,
            diffuse_white: None,
        },
    )
    .unwrap();
    let rgb565 = PixelFormat::new(
        SampleLayout::RGB565,
        ColorSpace::Rgb {
            primaries: Primaries::Bt709,
            transfer: Transfer::Srgb,
            range: SignalRange::Full,
            alpha: AlphaMode::None,
            diffuse_white: None,
        },
    )
    .unwrap();

    vec![
        // Layout U8 & Wide
        Case {
            name: "layout/rgba8_to_rgb8",
            src: PixelFormat::RGBA8_SRGB,
            dst: PixelFormat::RGB8_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "layout/rgb8_to_bgra8",
            src: PixelFormat::RGB8_SRGB,
            dst: PixelFormat::BGRA8_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "layout/rgba8_to_bgra8",
            src: PixelFormat::RGBA8_SRGB,
            dst: PixelFormat::BGRA8_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "layout/rgb8_to_bgr8",
            src: PixelFormat::RGB8_SRGB,
            dst: PixelFormat::BGR8_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "layout/rgba16_to_rgb16",
            src: PixelFormat::RGBA16_SRGB,
            dst: PixelFormat::RGB16_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "layout/rgbaf32_to_rgbf32",
            src: PixelFormat::RGBAF32_LINEAR,
            dst: PixelFormat::RGBF32_LINEAR,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        // Depth & BitPacking
        Case {
            name: "depth/rgb8_to_rgb16",
            src: PixelFormat::RGB8_SRGB,
            dst: PixelFormat::RGB16_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "depth/rgb16_to_rgb8_round",
            src: PixelFormat::RGB16_SRGB,
            dst: PixelFormat::RGB8_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "depth/rgb16_to_rgb8_trunc",
            src: PixelFormat::RGB16_SRGB,
            dst: PixelFormat::RGB8_SRGB,
            policy: p_trunc,
            hdr_peak: None,
        },
        Case {
            name: "depth/rgb16_to_rgb8_dither",
            src: PixelFormat::RGB16_SRGB,
            dst: PixelFormat::RGB8_SRGB,
            policy: p_dither,
            hdr_peak: None,
        },
        Case {
            name: "depth/rgbf16_to_rgbf32",
            src: PixelFormat::RGBF16_LINEAR,
            dst: PixelFormat::RGBF32_LINEAR,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "depth/rgbf32_to_rgbf16",
            src: PixelFormat::RGBF32_LINEAR,
            dst: PixelFormat::RGBF16_LINEAR,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "depth/rgbf32_to_rgb8_round",
            src: rgbf32_srgb.clone(),
            dst: PixelFormat::RGB8_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "depth/rgb8_narrow_to_full",
            src: rgb8_narrow,
            dst: PixelFormat::RGB8_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "depth/p010_to_rgb16",
            src: rgb_p010,
            dst: PixelFormat::RGB16_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "depth/rgb565_to_rgb8",
            src: rgb565,
            dst: PixelFormat::RGB8_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        // Transfer SDR
        Case {
            name: "transfer_sdr/rgb8_srgb_to_rgbf32_lin",
            src: PixelFormat::RGB8_SRGB,
            dst: PixelFormat::RGBF32_LINEAR,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "transfer_sdr/rgbf32_lin_to_rgb8_srgb",
            src: PixelFormat::RGBF32_LINEAR,
            dst: PixelFormat::RGB8_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "transfer_sdr/rgbf32_srgb_to_lin",
            src: rgbf32_srgb.clone(),
            dst: PixelFormat::RGBF32_LINEAR,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "transfer_sdr/rgbf32_lin_to_srgb",
            src: PixelFormat::RGBF32_LINEAR,
            dst: rgbf32_srgb.clone(),
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "transfer_sdr/rgbf32_bt709_to_lin",
            src: rgbf32_bt709,
            dst: PixelFormat::RGBF32_LINEAR,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "transfer_sdr/rgbf32_gamma22_to_lin",
            src: rgbf32_g22,
            dst: PixelFormat::RGBF32_LINEAR,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        // Gamut
        Case {
            name: "gamut/p3_to_srgb_rgb8",
            src: rgb8_p3.clone(),
            dst: PixelFormat::RGB8_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "gamut/p3_to_srgb_rgb8_approx_q14",
            src: rgb8_p3,
            dst: PixelFormat::RGB8_SRGB,
            policy: p_perm.clone().with_approximate(true),
            hdr_peak: None,
        },
        Case {
            name: "gamut/p3_to_srgb_rgb16",
            src: rgb16_p3,
            dst: PixelFormat::RGB16_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "gamut/p3_to_srgb_lin_rgbf32",
            src: rgbf32_p3_lin,
            dst: PixelFormat::RGBF32_LINEAR,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "gamut/p3_to_srgb_srgb_rgbf32",
            src: rgbf32_p3_srgb.clone(),
            dst: rgbf32_srgb.clone(),
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "gamut/p3_to_srgb_soft_compress_f32",
            src: rgbf32_p3_srgb,
            dst: rgbf32_srgb.clone(),
            policy: p_soft,
            hdr_peak: None,
        },
        // HDR & Tone Mapping
        Case {
            name: "transfer_hdr/rgb16_pq_to_rgbf32_lin",
            src: rgb16_pq.clone(),
            dst: rgbf32_bt2020_lin.clone(),
            policy: p_hdr_work.clone(),
            hdr_peak: None,
        },
        Case {
            name: "transfer_hdr/rgbf32_lin_to_rgb16_pq",
            src: rgbf32_bt2020_lin.clone(),
            dst: rgb16_pq.clone(),
            policy: p_hdr_work.clone(),
            hdr_peak: None,
        },
        Case {
            name: "transfer_hdr/rgb16_hlg_1000nit_to_lin",
            src: rgb16_hlg,
            dst: rgbf32_bt2020_lin,
            policy: p_hdr_work,
            hdr_peak: None,
        },
        Case {
            name: "transfer_hdr/pq_u16_to_srgb_u8_bt2446a",
            src: rgb16_pq,
            dst: PixelFormat::RGB8_SRGB,
            policy: p_hdr_sdr,
            hdr_peak: Some(Nits::new_positive(1000.0).unwrap()),
        },
        // Gray, Premul, Matte
        Case {
            name: "gray_alpha/rgb8_to_gray8_bt709",
            src: PixelFormat::RGB8_SRGB,
            dst: PixelFormat::GRAY8_SRGB,
            policy: p_perm.clone().with_luma(LumaCoefficients::Bt709),
            hdr_peak: None,
        },
        Case {
            name: "gray_alpha/rgba8_straight_to_premul",
            src: PixelFormat::RGBA8_SRGB,
            dst: rgba8_premul.clone(),
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "gray_alpha/rgba8_premul_to_straight",
            src: rgba8_premul,
            dst: PixelFormat::RGBA8_SRGB,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "gray_alpha/rgba8_srgb_matte_black",
            src: PixelFormat::RGBA8_SRGB,
            dst: PixelFormat::RGB8_SRGB,
            policy: p_matte,
            hdr_peak: None,
        },
        // Oklab & Perceptual
        Case {
            name: "oklab/rgb_lin_to_oklab_f32",
            src: PixelFormat::RGBF32_LINEAR,
            dst: oklab_f32.clone(),
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "oklab/oklab_to_rgb_lin_f32",
            src: oklab_f32.clone(),
            dst: PixelFormat::RGBF32_LINEAR,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "oklab/rgb8_srgb_to_oklab_f32",
            src: PixelFormat::RGB8_SRGB,
            dst: oklab_f32,
            policy: p_perm.clone(),
            hdr_peak: None,
        },
        Case {
            name: "perceptual/lin_rgb_to_jzazbz_f32",
            src: PixelFormat::RGBF32_LINEAR,
            dst: jzazbz_f32,
            policy: p_perm,
            hdr_peak: None,
        },
    ]
}

fn main() {
    let shared = Arc::new(Mutex::new(FrameScratch::new()));

    zenbench::run(|suite| {
        for case in cases() {
            let src_stride = (W as usize) * case.src.layout().bytes_per_pixel();
            let dst_stride = (W as usize) * case.dst.layout().bytes_per_pixel();
            let total_bytes = ((src_stride + dst_stride) * (H as usize)) as u64;

            let plan_all = RowPlan::build(
                case.src.clone(),
                case.dst.clone(),
                &case.policy.clone().with_accelerators(Accelerators::ALL),
                case.hdr_peak,
            )
            .unwrap_or_else(|e| panic!("plan ALL failed for {}: {e:?}", case.name));

            let plan_scalar = RowPlan::build(
                case.src.clone(),
                case.dst.clone(),
                &case.policy.clone().with_accelerators(Accelerators::SCALAR),
                case.hdr_peak,
            )
            .unwrap_or_else(|e| panic!("plan SCALAR failed for {}: {e:?}", case.name));

            let shared = Arc::clone(&shared);
            let source_format = case.src;
            let destination_format = case.dst;
            suite.compare(case.name, move |g| {
                g.throughput(Throughput::Bytes(total_bytes));
                g.config()
                    .auto_rounds(false)
                    .min_rounds(6)
                    .max_rounds(6)
                    .max_time(Duration::from_millis(900));

                for (tier, plan) in [("ALL", plan_all), ("SCALAR", plan_scalar)] {
                    let shared = Arc::clone(&shared);
                    let source_format = source_format.clone();
                    let destination_format = destination_format.clone();
                    g.bench(tier, move |b| {
                        let mut scratch = shared.lock().unwrap();
                        let (src, dst) = scratch.prepare(&source_format, &destination_format);
                        // Warm up lazy tables once.
                        plan.convert_row(&src[..src_stride], &mut dst[..dst_stride], W)
                            .unwrap();
                        b.iter(|| {
                            for y in 0..H {
                                let so = y as usize * src_stride;
                                let do_ = y as usize * dst_stride;
                                plan.convert_row_at(
                                    y,
                                    &src[so..so + src_stride],
                                    &mut dst[do_..do_ + dst_stride],
                                    W,
                                )
                                .unwrap();
                            }
                            black_box(dst[dst.len() - 1])
                        })
                    });
                }
            });
        }

        // Orient 4K Rotate90 across pixel widths
        for (name, spec) in [
            ("orient_4k/rotate90_gray8_1bpp", PixelFormat::GRAY8_SRGB),
            ("orient_4k/rotate90_rgb8_3bpp", PixelFormat::RGB8_SRGB),
            ("orient_4k/rotate90_rgba8_4bpp", PixelFormat::RGBA8_SRGB),
            ("orient_4k/rotate90_rgba16_8bpp", PixelFormat::RGBA16_SRGB),
            (
                "orient_4k/rotate90_rgbf32_12bpp",
                PixelFormat::RGBF32_LINEAR,
            ),
        ] {
            let bytes = (PIXELS * spec.layout().bytes_per_pixel() * 2) as u64;
            suite.group(name, move |g| {
                g.throughput(Throughput::Bytes(bytes));
                g.config()
                    .auto_rounds(false)
                    .min_rounds(6)
                    .max_rounds(6)
                    .max_time(Duration::from_millis(900));
                let mut src = PixelBuf::new(W, H, spec.clone()).unwrap();
                {
                    let mut sv = src.as_view_mut();
                    for y in 0..H {
                        sv.row_mut(y).fill(0x5A);
                    }
                }
                let mut dst = PixelBuf::new(H, W, spec.clone()).unwrap();
                // Pre-fault all pages once so timing measures transpose, not Linux demand-zero faults.
                {
                    let mut dv = dst.as_view_mut();
                    for y in 0..W {
                        dv.row_mut(y).fill(0);
                    }
                }
                let src = Arc::new(src);
                let dst = Arc::new(Mutex::new(dst));
                g.bench("ALL", move |b| {
                    let src = Arc::clone(&src);
                    let mut dst = dst.lock().unwrap();
                    b.iter(|| {
                        apply_orientation_into(
                            &src.as_view(),
                            Orientation::Rotate90,
                            &mut dst.as_view_mut(),
                        )
                        .unwrap();
                        black_box(dst.as_view().row(0)[0])
                    })
                });
            });
        }

        // ISO 21496-1 / UltraHDR 4K UHD (3840x2160) Gain-Map Apply & Extract benchmarks
        {
            let gm_spec = PixelFormat::new(
                SampleLayout::GRAY8,
                ColorSpace::Untagged {
                    total_channels: 1,
                    alpha: AlphaMode::None,
                },
            )
            .unwrap();
            let mut base_rgb8 = PixelBuf::new(W, H, PixelFormat::RGB8_SRGB).unwrap();
            let mut base_rgba8 = PixelBuf::new(W, H, PixelFormat::RGBA8_SRGB).unwrap();
            for y in 0..H {
                for (i, b) in base_rgb8.as_view_mut().row_mut(y).iter_mut().enumerate() {
                    *b = ((y as usize * 37 + i * 19 + 11) % 251) as u8;
                }
                for (i, b) in base_rgba8.as_view_mut().row_mut(y).iter_mut().enumerate() {
                    *b = ((y as usize * 41 + i * 23 + 7) % 251) as u8;
                }
            }
            let mut gm_qres = PixelBuf::new(W / 4, H / 4, gm_spec.clone()).unwrap();
            for y in 0..H / 4 {
                for (i, b) in gm_qres.as_view_mut().row_mut(y).iter_mut().enumerate() {
                    *b = ((y as usize * 53 + i * 29 + 13) % 256) as u8;
                }
            }
            let mut gm_full = PixelBuf::new(W, H, gm_spec).unwrap();
            for y in 0..H {
                for (i, b) in gm_full.as_view_mut().row_mut(y).iter_mut().enumerate() {
                    *b = ((y as usize * 53 + i * 29 + 13) % 256) as u8;
                }
            }
            let meta = GainMapMetadata::sdr_to_hdr_stops(2.5).unwrap();
            let base_rgb8 = Arc::new(base_rgb8);
            let base_rgba8 = Arc::new(base_rgba8);
            let gm_qres = Arc::new(gm_qres);
            let gm_full = Arc::new(gm_full);

            for (name, use_rgba, use_full_gm, resample, destination_format) in [
                (
                    "gainmap_4k/apply_qres_bilinear_u8_to_rgbf32",
                    false,
                    false,
                    GainMapResample::Bilinear,
                    None,
                ),
                (
                    "gainmap_4k/apply_qres_bicubic_u8_to_rgbf32",
                    false,
                    false,
                    GainMapResample::Bicubic,
                    None,
                ),
                (
                    "gainmap_4k/apply_qres_bilinear_u8_to_rgbaf16",
                    true,
                    false,
                    GainMapResample::Bilinear,
                    Some(PixelFormat::RGBAF16_LINEAR),
                ),
                (
                    "gainmap_4k/apply_1to1_lut_u8_to_rgbf32",
                    false,
                    true,
                    GainMapResample::Bilinear,
                    None,
                ),
            ] {
                let base_ref = if use_rgba {
                    Arc::clone(&base_rgba8)
                } else {
                    Arc::clone(&base_rgb8)
                };
                let gm_ref = if use_full_gm {
                    Arc::clone(&gm_full)
                } else {
                    Arc::clone(&gm_qres)
                };
                let dst_bpp = destination_format
                    .as_ref()
                    .map(|s| s.layout().bytes_per_pixel())
                    .unwrap_or(if use_rgba { 16 } else { 12 });
                let total_bytes = (PIXELS
                    * (base_ref.format().layout().bytes_per_pixel() + dst_bpp)
                    + (gm_ref.width() as usize) * (gm_ref.height() as usize))
                    as u64;

                suite.compare(name, move |g| {
                    g.throughput(Throughput::Bytes(total_bytes));
                    g.config()
                        .auto_rounds(false)
                        .min_rounds(6)
                        .max_rounds(6)
                        .max_time(Duration::from_millis(900));
                    for (tier, acc) in [
                        ("ALL", Accelerators::ALL.with_gainmap()),
                        ("SCALAR", Accelerators::SCALAR),
                    ] {
                        let base_ref = Arc::clone(&base_ref);
                        let gm_ref = Arc::clone(&gm_ref);
                        let destination_format = destination_format.clone();
                        g.bench(tier, move |b| {
                            let dual = DualLayerHdrView::new(
                                base_ref.as_view(),
                                gm_ref.as_view(),
                                meta,
                                None,
                                Orientation::Identity,
                            )
                            .unwrap();
                            let mut cfg = GainMapApplyConfig::from_headroom_stops(2.0)
                                .with_resample(resample)
                                .with_policy(
                                    ConvertPolicy::working_linear().with_accelerators(acc),
                                );
                            if let Some(ds) = &destination_format {
                                cfg = cfg.with_destination_format(ds.clone());
                            }
                            let mut applier = GainMapApplier::for_view(&dual, &cfg).unwrap();
                            let mut out =
                                PixelBuf::new(W, H, applier.destination_format().clone()).unwrap();
                            // Pre-fault destination pages once
                            for y in 0..H {
                                out.as_view_mut().row_mut(y).fill(0);
                            }
                            b.iter(|| {
                                applier
                                    .apply_into(
                                        base_ref.as_ref(),
                                        &gm_ref.as_view(),
                                        &mut out,
                                        &enough::Unstoppable,
                                    )
                                    .unwrap();
                                black_box(out.as_view().row(H - 1)[0])
                            })
                        });
                    }
                });
            }

            // 4K ¼-res Gain-Map Extraction (Box & Point)
            let mut hdr_4k = PixelBuf::new(
                W,
                H,
                PixelFormat::RGBF32_LINEAR.with_diffuse_white(DiffuseWhite::BT2408),
            )
            .unwrap();
            {
                let mut hv = hdr_4k.as_view_mut();
                for y in 0..H {
                    let r = hv.row_as_mut::<f32>(y).unwrap();
                    for (i, v) in r.iter_mut().enumerate() {
                        *v = ((y as usize + i) % 100) as f32 * 0.04;
                    }
                }
            }
            let hdr_4k = Arc::new(hdr_4k);
            for (name, ds) in [
                ("gainmap_4k/extract_qres_box_u8", GainMapDownsample::Box),
                ("gainmap_4k/extract_qres_point_u8", GainMapDownsample::Point),
            ] {
                let base_ref = Arc::clone(&base_rgb8);
                let hdr_ref = Arc::clone(&hdr_4k);
                let total_bytes = (PIXELS * (3 + 12) + ((W / 4) * (H / 4)) as usize) as u64;
                suite.group(name, move |g| {
                    g.throughput(Throughput::Bytes(total_bytes));
                    g.config()
                        .auto_rounds(false)
                        .min_rounds(5)
                        .max_rounds(5)
                        .max_time(Duration::from_millis(1200));
                    g.bench("ALL", move |b| {
                        let cfg = GainMapExtractConfig::ultrahdr()
                            .with_downsample(ds)
                            .with_policy(
                                ConvertPolicy::working_linear()
                                    .with_accelerators(Accelerators::ALL),
                            );
                        b.iter(|| {
                            let (gm, _) = extract_gain_map_only(
                                &base_ref.as_view(),
                                &hdr_ref.as_view(),
                                &cfg,
                                &enough::Unstoppable,
                            )
                            .unwrap();
                            black_box(gm.as_view().row(0)[0])
                        })
                    });
                });
            }
        }
    });
}
