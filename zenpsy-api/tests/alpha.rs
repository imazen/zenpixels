#![cfg(feature = "alpha")]

extern crate alloc;

use alloc::sync::Arc;
use zenpsy_api::alpha::{MattePattern, normalize};
use zenpsy_api::how_far::StopOnly;
use zenpsy_api::zenpixels::{
    AlphaMode, ChromaSiting, ColorSpace, HdrMetadata, HlgMode, MasteringDisplay,
    MatrixCoefficients, Orientation, PixelBuf, PixelFormat, PixelRect, PixelView, PlanarView,
    PlaneFormat, PlaneRole, PlaneView, Primaries, RenderingIntent, SampleLayout, SampleType,
    SignalRange, Transfer, formats,
};
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, FrameView, Metric, MetricError, MetricId,
    MetricResult, Score, ScoreSpec, fail, implementation, score,
};

static MSE_SPEC: ScoreSpec = ScoreSpec::new("lin_mse", Direction::Lower).with_perfect(0.0);

struct ScalarEval(f64);

impl Evaluation for ScalarEval {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&MSE_SPEC, self.0))
    }
}

struct StrictRgbMse;

impl Metric for StrictRgbMse {
    type Output = ScalarEval;

    fn id(&self) -> MetricId {
        MetricId::new("strict_rgb_mse", implementation!(1))
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (FrameView::Packed(r), FrameView::Packed(c)) = (reference, candidate) else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        if r.format() != &formats::RGBF32_LINEAR || c.format() != &formats::RGBF32_LINEAR {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        }
        let (mut sum, mut n) = (0.0f64, 0u64);
        for y in 0..r.height() {
            for (rb, cb) in r
                .row(y)
                .as_chunks::<4>()
                .0
                .iter()
                .zip(c.row(y).as_chunks::<4>().0)
            {
                let d = f64::from(f32::from_ne_bytes(*rb)) - f64::from(f32::from_ne_bytes(*cb));
                sum += d * d;
                n += 1;
            }
        }
        Ok(ScalarEval(sum / n as f64))
    }
}

fn kind<T>(r: MetricResult<T>) -> ErrorKind {
    match r {
        Err(e) => e.error().kind(),
        Ok(_) => panic!("expected error, got Ok"),
    }
}

fn buf_to_f32_vec(buf: &PixelBuf) -> Vec<f32> {
    let view = buf.as_view();
    assert_eq!(view.format(), &formats::RGBF32_LINEAR);
    let mut out = Vec::with_capacity((view.width() * view.height() * 3) as usize);
    for y in 0..view.height() {
        for b in view.row(y).as_chunks::<4>().0 {
            out.push(f32::from_ne_bytes(*b));
        }
    }
    out
}

fn minimal_rgb_icc() -> Arc<[u8]> {
    let mut bytes = vec![0u8; 132];
    bytes[0..4].copy_from_slice(&132u32.to_be_bytes());
    bytes[12..16].copy_from_slice(b"mntr");
    bytes[16..20].copy_from_slice(b"RGB ");
    bytes[36..40].copy_from_slice(b"acsp");
    Arc::from(bytes)
}

#[test]
fn noise_matte_coordinates_match_zensim_bit_exact() {
    let expected = |x: u32, y: u32| -> f32 {
        let idx = (x ^ y.wrapping_mul(2654435761)) & 0xFFF;
        let mut h = idx.wrapping_mul(2654435761);
        h ^= h >> 16;
        h = h.wrapping_mul(0x45d9f3b);
        h ^= h >> 16;
        0.2 + (h & 0xFFFF) as f32 * (0.6 / 65535.0)
    };
    assert_eq!(MattePattern::default(), MattePattern::SmoothWave02To08);
    let pat = MattePattern::LinearNoise02To08;
    for &(x, y) in &[(0, 0), (1, 0), (0, 1), (37, 91), (4095, 2048)] {
        let got = pat.sample_linear(x, y);
        assert_eq!(got.to_bits(), expected(x, y).to_bits());
        assert!((0.2..=0.8).contains(&got));
    }
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for x in 0..4096 {
        let v = pat.sample_linear(x, 0);
        assert!((0.2..=0.8).contains(&v));
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    assert!(min_v < 0.21 && max_v > 0.79);
}

#[test]
fn smooth_wave_bounds_mean_nonseparable_and_trig_accuracy() {
    let pat = MattePattern::SmoothWave02To08;
    let (a1, a2) = (22.0f64.to_radians(), 114.0f64.to_radians());
    let (f1, f2) = (
        core::f64::consts::TAU / 64.0,
        core::f64::consts::TAU / (64.0 / 1.07),
    );
    let (mut sum, mut lo, mut hi, mut max_err) = (0.0f64, 1.0f32, 0.0f32, 0.0f64);
    for y in 0..256u32 {
        for x in 0..256u32 {
            let v = pat.sample_linear(x, y);
            assert!((0.2..=0.8).contains(&v));
            (lo, hi, sum) = (lo.min(v), hi.max(v), sum + f64::from(v));
            let ex = 0.5
                + 0.15 * (f1 * (f64::from(x) * a1.cos() + f64::from(y) * a1.sin())).sin()
                + 0.15 * (f2 * (f64::from(x) * a2.cos() + f64::from(y) * a2.sin())).cos();
            max_err = max_err.max((f64::from(v) - ex).abs());
        }
    }
    assert!(lo < 0.21 && hi > 0.79 && (sum / 65536.0 - 0.5).abs() < 0.01 && max_err < 6e-4);
    let d = (pat.sample_linear(0, 0) + pat.sample_linear(23, 31))
        - (pat.sample_linear(0, 31) + pat.sample_linear(23, 0));
    assert!(d.abs() > 0.02);
}

#[test]
fn opaque_frames_pass_through_with_zero_allocations() {
    let rgb8 = [10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    let f_rgb8 = FrameView::from(PixelView::from_bytes(&rgb8, 2, 2, &formats::RGB8_SRGB).unwrap());

    let rgbf = [
        0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 0.0, 0.5,
    ];
    let f_rgbf = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&rgbf), 2, 2, &formats::RGBF32_LINEAR).unwrap(),
    );

    let r_pl = [0.1f32; 4];
    let g_pl = [0.2f32; 4];
    let b_pl = [0.3f32; 4];
    let planes = [
        PlaneView::from_samples(&r_pl, 2, 2, PlaneFormat::new(PlaneRole::R, SampleType::F32))
            .unwrap(),
        PlaneView::from_samples(&g_pl, 2, 2, PlaneFormat::new(PlaneRole::G, SampleType::F32))
            .unwrap(),
        PlaneView::from_samples(&b_pl, 2, 2, PlaneFormat::new(PlaneRole::B, SampleType::F32))
            .unwrap(),
    ];
    let f_planar = FrameView::from(
        PlanarView::new(2, 2, &planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    );

    let opts = EvalOpts::new();
    for frame in [&f_rgb8, &f_rgbf, &f_planar] {
        let info = allocation_counter::measure(|| {
            let norm = normalize(frame, MattePattern::default(), (0, 0), opts).unwrap();
            assert!(!norm.is_composited());
            assert_eq!(norm.as_view().size(), (2, 2));
            assert!(norm.into_owned().is_none());
        });
        assert_eq!(
            info.count_total, 0,
            "alpha-free frame must not allocate (got {} allocs)",
            info.count_total
        );
    }
}

#[test]
fn black_shadow_alpha_corruption_is_clearly_detected() {
    let opts = EvalOpts::new();
    let a128 = [0u8, 0, 0, 128, 0, 0, 0, 128, 0, 0, 0, 128, 0, 0, 0, 128];
    let a0 = [0u8; 16];

    let pat = MattePattern::LinearNoise02To08;
    let r8 = FrameView::from(PixelView::from_bytes(&a128, 2, 2, &formats::RGBA8_SRGB).unwrap());
    let c8 = FrameView::from(PixelView::from_bytes(&a0, 2, 2, &formats::RGBA8_SRGB).unwrap());
    let nr8 = normalize(&r8, pat, (0, 0), opts).unwrap();
    let nc8 = normalize(&c8, pat, (0, 0), opts).unwrap();
    assert!(nr8.is_composited() && nc8.is_composited());
    let mse8 = score(&mut StrictRgbMse, &nr8.as_view(), &nc8.as_view(), opts)
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert!(mse8 > 0.01, "black-shadow diff must be clear (got {mse8})");

    // BGRA8 bit-exact match
    let r_bgra = FrameView::from(PixelView::from_bytes(&a128, 2, 2, &formats::BGRA8_SRGB).unwrap());
    let c_bgra = FrameView::from(PixelView::from_bytes(&a0, 2, 2, &formats::BGRA8_SRGB).unwrap());
    let mse_bgra = score(
        &mut StrictRgbMse,
        &normalize(&r_bgra, pat, (0, 0), opts).unwrap().as_view(),
        &normalize(&c_bgra, pat, (0, 0), opts).unwrap().as_view(),
        opts,
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    assert_eq!(mse8.to_bits(), mse_bgra.to_bits());

    // RGBAF32_LINEAR and 4-plane F32 R,G,B,A bit-exact match
    let f_half = [
        0.0f32, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5,
    ];
    let f_zero = [0.0f32; 16];
    let rf = FrameView::from(
        PixelView::from_bytes(
            bytemuck::cast_slice(&f_half),
            2,
            2,
            &formats::RGBAF32_LINEAR,
        )
        .unwrap(),
    );
    let cf = FrameView::from(
        PixelView::from_bytes(
            bytemuck::cast_slice(&f_zero),
            2,
            2,
            &formats::RGBAF32_LINEAR,
        )
        .unwrap(),
    );
    let mse_f32 = score(
        &mut StrictRgbMse,
        &normalize(&rf, pat, (0, 0), opts).unwrap().as_view(),
        &normalize(&cf, pat, (0, 0), opts).unwrap().as_view(),
        opts,
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    assert!(mse_f32 > 0.01);

    let zeros = [0.0f32; 4];
    let halfs = [0.5f32; 4];
    let rp_planes = [
        PlaneView::from_samples(
            &zeros,
            2,
            2,
            PlaneFormat::new(PlaneRole::R, SampleType::F32),
        )
        .unwrap(),
        PlaneView::from_samples(
            &zeros,
            2,
            2,
            PlaneFormat::new(PlaneRole::G, SampleType::F32),
        )
        .unwrap(),
        PlaneView::from_samples(
            &zeros,
            2,
            2,
            PlaneFormat::new(PlaneRole::B, SampleType::F32),
        )
        .unwrap(),
        PlaneView::from_samples(
            &halfs,
            2,
            2,
            PlaneFormat::new(PlaneRole::Alpha, SampleType::F32),
        )
        .unwrap(),
    ];
    let cp_planes = [
        PlaneView::from_samples(
            &zeros,
            2,
            2,
            PlaneFormat::new(PlaneRole::R, SampleType::F32),
        )
        .unwrap(),
        PlaneView::from_samples(
            &zeros,
            2,
            2,
            PlaneFormat::new(PlaneRole::G, SampleType::F32),
        )
        .unwrap(),
        PlaneView::from_samples(
            &zeros,
            2,
            2,
            PlaneFormat::new(PlaneRole::B, SampleType::F32),
        )
        .unwrap(),
        PlaneView::from_samples(
            &zeros,
            2,
            2,
            PlaneFormat::new(PlaneRole::Alpha, SampleType::F32),
        )
        .unwrap(),
    ];
    let rp = FrameView::from(
        PlanarView::new(2, 2, &rp_planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB_ALPHA),
    );
    let cp = FrameView::from(
        PlanarView::new(2, 2, &cp_planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB_ALPHA),
    );
    let mse_planar = score(
        &mut StrictRgbMse,
        &normalize(&rp, pat, (0, 0), opts).unwrap().as_view(),
        &normalize(&cp, pat, (0, 0), opts).unwrap().as_view(),
        opts,
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    assert_eq!(mse_f32.to_bits(), mse_planar.to_bits());
}

#[test]
fn zero_alpha_dirty_rgb_is_bit_exact_invariant() {
    let opts = EvalOpts::new();
    let pat = MattePattern::default();
    let dirty_a = [255u8, 0, 128, 0, 10, 200, 99, 0];
    let dirty_b = [0u8, 255, 42, 0, 250, 1, 2, 0];
    // For straight RGBA8 and encoded sRGB premultiplied RGBA8 (which unpremultiplies
    // zero-alpha pixels before EOTF), dirty RGB at a == 0 yields exact matte values.
    for mode in [AlphaMode::Straight, AlphaMode::Premultiplied] {
        let fmt = PixelFormat::new(SampleLayout::RGBA8, ColorSpace::SRGB.with_alpha(mode)).unwrap();
        let fa = FrameView::from(PixelView::from_bytes(&dirty_a, 2, 1, &fmt).unwrap());
        let fb = FrameView::from(PixelView::from_bytes(&dirty_b, 2, 1, &fmt).unwrap());
        let ba = buf_to_f32_vec(
            &normalize(&fa, pat, (0, 0), opts)
                .unwrap()
                .into_owned()
                .unwrap(),
        );
        let bb = buf_to_f32_vec(
            &normalize(&fb, pat, (0, 0), opts)
                .unwrap()
                .into_owned()
                .unwrap(),
        );
        assert_eq!(
            ba.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            bb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    // For straight RGBAF32_LINEAR, dirty finite RGB (positive or negative) at a == 0
    // or a == -0.0 must composite to exact +bg.
    let dirtyf_a = [100.0f32, -50.0, 0.75, 0.0, 1.0, -2.0, 0.25, -0.0];
    let dirtyf_b = [-10.0f32, 42.0, 999.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let fa = FrameView::from(
        PixelView::from_bytes(
            bytemuck::cast_slice(&dirtyf_a),
            2,
            1,
            &formats::RGBAF32_LINEAR,
        )
        .unwrap(),
    );
    let fb = FrameView::from(
        PixelView::from_bytes(
            bytemuck::cast_slice(&dirtyf_b),
            2,
            1,
            &formats::RGBAF32_LINEAR,
        )
        .unwrap(),
    );
    let ba = buf_to_f32_vec(
        &normalize(&fa, pat, (3, 7), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    let bb = buf_to_f32_vec(
        &normalize(&fb, pat, (3, 7), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    let bg0 = pat.sample_linear(3, 7);
    let bg1 = pat.sample_linear(4, 7);
    assert_eq!(
        ba.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [bg0, bg0, bg0, bg1, bg1, bg1]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        ba.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        bb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // For linear premultiplied RGBAF32, [0, 0, 0, 0] produces exact [bg, bg, bg],
    // while nonzero RGB with a == 0 (or r_premul > a) preserves additive glow
    // via Porter-Duff `r_premul + bg * (1 - a)` without lossy /a + *a round-trips!
    let fmt_lin_premul = PixelFormat::new(
        SampleLayout::RGBAF32,
        ColorSpace::LINEAR_SRGB.with_alpha(AlphaMode::Premultiplied),
    )
    .unwrap();
    let glow_px = [0.0f32, 0.0, 0.0, 0.0, 0.5, 0.25, 0.1, 0.0];
    let f_glow = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&glow_px), 2, 1, &fmt_lin_premul).unwrap(),
    );
    let out_glow = buf_to_f32_vec(
        &normalize(&f_glow, pat, (3, 7), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    assert_eq!(
        out_glow[0..3]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        [bg0, bg0, bg0]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(out_glow[3].to_bits(), (0.5 + bg1).to_bits());
    assert_eq!(out_glow[4].to_bits(), (0.25 + bg1).to_bits());
    assert_eq!(out_glow[5].to_bits(), (0.1 + bg1).to_bits());
}

#[test]
fn straight_premultiplied_bgra_rgba16_and_opaque_parity() {
    let opts = EvalOpts::new();
    let pat = MattePattern::default();

    // Linear RGBAF32 straight vs premultiplied
    let straight = [
        0.8f32, 0.4, 0.2, 0.5, 1.0, 0.0, 0.5, 1.0, 0.3, 0.7, 0.9, 0.25, 0.9, 0.1, 0.2, 0.0,
    ];
    let premul = [
        0.4f32, 0.2, 0.1, 0.5, 1.0, 0.0, 0.5, 1.0, 0.075, 0.175, 0.225, 0.25, 0.0, 0.0, 0.0, 0.0,
    ];
    let fmt_p = PixelFormat::new(
        SampleLayout::RGBAF32,
        ColorSpace::LINEAR_SRGB.with_alpha(AlphaMode::Premultiplied),
    )
    .unwrap();
    let fs = FrameView::from(
        PixelView::from_bytes(
            bytemuck::cast_slice(&straight),
            2,
            2,
            &formats::RGBAF32_LINEAR,
        )
        .unwrap(),
    );
    let fp = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&premul), 2, 2, &fmt_p).unwrap(),
    );
    let out_s = buf_to_f32_vec(
        &normalize(&fs, pat, (0, 0), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    let out_p = buf_to_f32_vec(
        &normalize(&fp, pat, (0, 0), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    for (i, (&a, &b)) in out_s.iter().zip(&out_p).enumerate() {
        assert!((a - b).abs() < 1e-6, "sample {i}: {a} vs {b}");
    }

    // 4-plane planar F32 straight vs premultiplied (plus linear additive glow)
    let r_s = [0.8f32, 1.0, 0.3, 0.9];
    let g_s = [0.4f32, 0.0, 0.7, 0.1];
    let b_s = [0.2f32, 0.5, 0.9, 0.2];
    let a_s = [0.5f32, 1.0, 0.25, 0.0];
    let r_p = [0.4f32, 1.0, 0.075, 0.0];
    let g_p = [0.2f32, 0.0, 0.175, 0.0];
    let b_p = [0.1f32, 0.5, 0.225, 0.0];
    fn mk_planes<'a>(
        r: &'a [f32; 4],
        g: &'a [f32; 4],
        b: &'a [f32; 4],
        a: &'a [f32; 4],
    ) -> [PlaneView<'a>; 4] {
        [
            PlaneView::from_samples(r, 2, 2, PlaneFormat::new(PlaneRole::R, SampleType::F32))
                .unwrap(),
            PlaneView::from_samples(g, 2, 2, PlaneFormat::new(PlaneRole::G, SampleType::F32))
                .unwrap(),
            PlaneView::from_samples(b, 2, 2, PlaneFormat::new(PlaneRole::B, SampleType::F32))
                .unwrap(),
            PlaneView::from_samples(a, 2, 2, PlaneFormat::new(PlaneRole::Alpha, SampleType::F32))
                .unwrap(),
        ]
    }
    let ps_planes = mk_planes(&r_s, &g_s, &b_s, &a_s);
    let pp_planes = mk_planes(&r_p, &g_p, &b_p, &a_s);
    let f_ps = FrameView::from(
        PlanarView::new(2, 2, &ps_planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB.with_alpha(AlphaMode::Straight)),
    );
    let f_pp = FrameView::from(
        PlanarView::new(2, 2, &pp_planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB.with_alpha(AlphaMode::Premultiplied)),
    );
    let out_ps = buf_to_f32_vec(
        &normalize(&f_ps, pat, (0, 0), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    let out_pp = buf_to_f32_vec(
        &normalize(&f_pp, pat, (0, 0), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    assert_eq!(
        out_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        out_ps.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        out_p.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        out_pp.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Encoded RGBA8_SRGB premultiplied vs straight parity
    let rgba8_s = [
        200u8, 100, 50, 255, 200, 100, 50, 128, 200, 100, 50, 0, 128, 64, 255, 255,
    ];
    let rgba8_p = [
        200u8, 100, 50, 255, 100, 50, 25, 128, 0, 0, 0, 0, 128, 64, 255, 255,
    ];
    let fmt_u8_p = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::SRGB.with_alpha(AlphaMode::Premultiplied),
    )
    .unwrap();
    let fu8_s =
        FrameView::from(PixelView::from_bytes(&rgba8_s, 2, 2, &formats::RGBA8_SRGB).unwrap());
    let fu8_p = FrameView::from(PixelView::from_bytes(&rgba8_p, 2, 2, &fmt_u8_p).unwrap());
    let out_u8_s = buf_to_f32_vec(
        &normalize(&fu8_s, pat, (5, 7), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    let out_u8_p = buf_to_f32_vec(
        &normalize(&fu8_p, pat, (5, 7), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    for (i, (&a, &b)) in out_u8_s.iter().zip(&out_u8_p).enumerate() {
        assert!(
            (a - b).abs() < 0.01,
            "RGBA8 sRGB premul sample {i}: {a} vs {b}"
        );
    }

    // Encoded RGBA16_SRGB premultiplied vs straight parity
    let rgba16_s: Vec<u16> = rgba8_s.iter().map(|&v| u16::from(v) * 257).collect();
    let rgba16_p: Vec<u16> = rgba8_p.iter().map(|&v| u16::from(v) * 257).collect();
    let fmt_u16_p = PixelFormat::new(
        SampleLayout::RGBA16,
        ColorSpace::SRGB.with_alpha(AlphaMode::Premultiplied),
    )
    .unwrap();
    let fu16_s = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&rgba16_s), 2, 2, &formats::RGBA16_SRGB)
            .unwrap(),
    );
    let fu16_p = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&rgba16_p), 2, 2, &fmt_u16_p).unwrap(),
    );
    let out_u16_s = buf_to_f32_vec(
        &normalize(&fu16_s, pat, (5, 7), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    let out_u16_p = buf_to_f32_vec(
        &normalize(&fu16_p, pat, (5, 7), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    for (i, (&a, &b)) in out_u16_s.iter().zip(&out_u16_p).enumerate() {
        assert!(
            (a - b).abs() < 0.01,
            "RGBA16 sRGB premul sample {i}: {a} vs {b}"
        );
    }

    // RGBA8 vs BGRA8 bit-exact parity
    let rgba = [
        10u8, 80, 200, 128, 255, 128, 64, 255, 0, 50, 100, 0, 30, 60, 90, 64,
    ];
    let bgra = [
        200u8, 80, 10, 128, 64, 128, 255, 255, 100, 50, 0, 0, 90, 60, 30, 64,
    ];
    let fr = FrameView::from(PixelView::from_bytes(&rgba, 2, 2, &formats::RGBA8_SRGB).unwrap());
    let fb = FrameView::from(PixelView::from_bytes(&bgra, 2, 2, &formats::BGRA8_SRGB).unwrap());
    let out_r = buf_to_f32_vec(
        &normalize(&fr, pat, (5, 7), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    let out_b = buf_to_f32_vec(
        &normalize(&fb, pat, (5, 7), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    assert_eq!(
        out_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        out_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // RGBA16 parity with RGBA8 (exact 257x u8 -> u16)
    let rgba16: Vec<u16> = rgba.iter().map(|&v| u16::from(v) * 257).collect();
    let f16 = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&rgba16), 2, 2, &formats::RGBA16_SRGB).unwrap(),
    );
    let out_16 = buf_to_f32_vec(
        &normalize(&f16, pat, (5, 7), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    for (i, (&a, &b)) in out_r.iter().zip(&out_16).enumerate() {
        assert!((a - b).abs() < 1e-5, "u8 vs u16 sample {i}: {a} vs {b}");
    }

    // AlphaMode::Opaque writes RGB directly without noise blend even if stored alpha is 0
    let opaque_px = [0.25f32, 0.5, 0.75, 0.0];
    let fmt_opaque = PixelFormat::new(
        SampleLayout::RGBAF32,
        ColorSpace::LINEAR_SRGB.with_alpha(AlphaMode::Opaque),
    )
    .unwrap();
    let fo = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&opaque_px), 1, 1, &fmt_opaque).unwrap(),
    );
    let out_o = buf_to_f32_vec(
        &normalize(&fo, pat, (10, 20), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    assert_eq!(out_o, [0.25, 0.5, 0.75]);
}

#[test]
fn wide_gamut_display_p3_gray_alpha_rgbaf16_and_ycbcra_work_seamlessly() {
    let opts = EvalOpts::new();
    let pat = MattePattern::default();

    // 1. Display P3 RGBA8: saturated P3 red [255, 0, 0, 255] converts to extended BT.709 (R > 1.0, G < 0.0)
    let p3_red = [255u8, 0, 0, 255, 255, 0, 0, 128];
    let fp3 =
        FrameView::from(PixelView::from_bytes(&p3_red, 2, 1, &formats::RGBA8_DISPLAY_P3).unwrap());
    let out_p3 = buf_to_f32_vec(
        &normalize(&fp3, pat, (0, 0), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    assert!(
        out_p3[0] > 1.15,
        "P3 red R in BT.709 should exceed 1.0 (got {})",
        out_p3[0]
    );
    assert!(
        out_p3[1] < -0.02,
        "P3 red G in BT.709 should be negative (got {})",
        out_p3[1]
    );
    // Semi-transparent P3 red blends toward noise matte
    let bg1 = pat.sample_linear(1, 0);
    let a1 = 128.0 / 255.0;
    assert!((out_p3[3] - (out_p3[0] * a1 + bg1 * (1.0 - a1))).abs() < 1e-5);

    // 2. GrayAlpha8_SRGB matches neutral RGBA8_SRGB bit-for-bit (or within 1e-6)
    let ga = [180u8, 128, 0, 0, 255, 255];
    let rgba_gray = [180u8, 180, 180, 128, 0, 0, 0, 0, 255, 255, 255, 255];
    let f_ga = FrameView::from(PixelView::from_bytes(&ga, 3, 1, &formats::GRAYA8_SRGB).unwrap());
    let f_rg =
        FrameView::from(PixelView::from_bytes(&rgba_gray, 3, 1, &formats::RGBA8_SRGB).unwrap());
    let out_ga = buf_to_f32_vec(
        &normalize(&f_ga, pat, (2, 3), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    let out_rg = buf_to_f32_vec(
        &normalize(&f_rg, pat, (2, 3), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    for (i, (&a, &b)) in out_ga.iter().zip(&out_rg).enumerate() {
        assert!((a - b).abs() < 1e-6, "GrayAlpha8 sample {i}: {a} vs {b}");
    }

    // 3. RGBAF16_LINEAR matches RGBAF32_LINEAR bit-exact on exact half values (straight + premul)
    // IEEE-754 binary16: 0.0 = 0x0000, 0.25 = 0x3400, 0.5 = 0x3800, 1.0 = 0x3C00
    let f16_px: [u16; 8] = [
        0x3400, 0x3800, 0x3C00, 0x3800, 0x0000, 0x3C00, 0x3400, 0x0000,
    ];
    let f32_px: [f32; 8] = [0.25, 0.5, 1.0, 0.5, 0.0, 1.0, 0.25, 0.0];
    for mode in [AlphaMode::Straight, AlphaMode::Premultiplied] {
        let fmt16 = PixelFormat::new(
            SampleLayout::RGBAF16,
            ColorSpace::LINEAR_SRGB.with_alpha(mode),
        )
        .unwrap();
        let fmt32 = PixelFormat::new(
            SampleLayout::RGBAF32,
            ColorSpace::LINEAR_SRGB.with_alpha(mode),
        )
        .unwrap();
        let ff16 = FrameView::from(
            PixelView::from_bytes(bytemuck::cast_slice(&f16_px), 2, 1, &fmt16).unwrap(),
        );
        let ff32 = FrameView::from(
            PixelView::from_bytes(bytemuck::cast_slice(&f32_px), 2, 1, &fmt32).unwrap(),
        );
        let out_f16 = buf_to_f32_vec(
            &normalize(&ff16, pat, (4, 9), opts)
                .unwrap()
                .into_owned()
                .unwrap(),
        );
        let out_f32 = buf_to_f32_vec(
            &normalize(&ff32, pat, (4, 9), opts)
                .unwrap()
                .into_owned()
                .unwrap(),
        );
        assert_eq!(
            out_f16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    // 4. Planar YCbCrA 4:4:4 U8 (neutral white Y=255, Cb=128, Cr=128, A=128)
    let y_pl = [255u8; 4];
    let c_pl = [128u8; 4];
    let a_pl = [128u8; 4];
    let yuva_planes = [
        PlaneView::from_samples(&y_pl, 2, 2, PlaneFormat::new(PlaneRole::Y, SampleType::U8))
            .unwrap(),
        PlaneView::from_samples(&c_pl, 2, 2, PlaneFormat::new(PlaneRole::Cb, SampleType::U8))
            .unwrap(),
        PlaneView::from_samples(&c_pl, 2, 2, PlaneFormat::new(PlaneRole::Cr, SampleType::U8))
            .unwrap(),
        PlaneView::from_samples(
            &a_pl,
            2,
            2,
            PlaneFormat::new(PlaneRole::Alpha, SampleType::U8),
        )
        .unwrap(),
    ];
    let f_yuva = FrameView::from(
        PlanarView::new(2, 2, &yuva_planes)
            .unwrap()
            .with_color(ColorSpace::SRGB_ALPHA)
            .with_matrix_coefficients(MatrixCoefficients::BT709)
            .with_range_override(SignalRange::Full)
            .with_chroma_siting(ChromaSiting::Center),
    );
    let out_yuva = buf_to_f32_vec(
        &normalize(&f_yuva, pat, (0, 0), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    let bg0 = pat.sample_linear(0, 0);
    let expected0 = 1.0 * (128.0 / 255.0) + bg0 * (1.0 - 128.0 / 255.0);
    assert!((out_yuva[0] - expected0).abs() < 1e-4);
}

#[test]
fn subregion_origin_strided_padding_max_pixels_and_cancel() {
    let (w, h) = (8u32, 6u32);
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            px.extend_from_slice(&[
                ((x * 29 + y * 17) & 0xFF) as u8,
                ((x * 11 + y * 43) & 0xFF) as u8,
                ((x * 53 + y * 7) & 0xFF) as u8,
                (((x + y) * 31) % 256) as u8,
            ]);
        }
    }
    let opts = EvalOpts::new();
    let pat = MattePattern::default();
    let full = FrameView::from(PixelView::from_bytes(&px, w, h, &formats::RGBA8_SRGB).unwrap());
    let rect = PixelRect::new(3, 2, 4, 3);
    let full_norm = normalize(&full, pat, (0, 0), opts)
        .unwrap()
        .into_owned()
        .unwrap();
    let full_crop = full_norm.as_view().crop(rect).unwrap();
    let tile_src = full.crop(rect).unwrap();
    let tile_norm = normalize(&tile_src, pat, (rect.x, rect.y), opts)
        .unwrap()
        .into_owned()
        .unwrap();
    for y in 0..rect.height {
        assert_eq!(full_crop.row(y), tile_norm.row(y), "row {y} mismatch");
    }

    // Strided buffer with padding bytes matches tight buffer bit-for-bit
    let strided = [
        10u8, 20, 30, 128, 40, 50, 60, 255, 0xDE, 0xAD, 0xBE, 70, 80, 90, 0, 100, 110, 120, 64,
        0xCA, 0xFE, 0xBA,
    ];
    let tight = [
        10u8, 20, 30, 128, 40, 50, 60, 255, 70, 80, 90, 0, 100, 110, 120, 64,
    ];
    let fs = FrameView::from(PixelView::new(&strided, 2, 2, 11, &formats::RGBA8_SRGB).unwrap());
    let ft = FrameView::from(PixelView::from_bytes(&tight, 2, 2, &formats::RGBA8_SRGB).unwrap());
    assert_eq!(
        buf_to_f32_vec(
            &normalize(&fs, pat, (0, 0), opts)
                .unwrap()
                .into_owned()
                .unwrap()
        )
        .iter()
        .map(|v| v.to_bits())
        .collect::<Vec<_>>(),
        buf_to_f32_vec(
            &normalize(&ft, pat, (0, 0), opts)
                .unwrap()
                .into_owned()
                .unwrap()
        )
        .iter()
        .map(|v| v.to_bits())
        .collect::<Vec<_>>()
    );

    // Strided RGBAF32_LINEAR with trailing padding matches tight buffer bit-for-bit
    let f32_tight: [f32; 16] = [
        0.1, 0.2, 0.3, 0.5, 0.8, 0.4, 0.2, 1.0, 0.9, 0.1, 0.5, 0.0, 0.3, 0.7, 0.6, 0.25,
    ];
    let f32_strided: [f32; 24] = [
        0.1,
        0.2,
        0.3,
        0.5,
        0.8,
        0.4,
        0.2,
        1.0,
        f32::NAN,
        f32::INFINITY,
        -99.0,
        42.0,
        0.9,
        0.1,
        0.5,
        0.0,
        0.3,
        0.7,
        0.6,
        0.25,
        f32::NAN,
        f32::NEG_INFINITY,
        7.0,
        -3.0,
    ];
    let f_tight = FrameView::from(
        PixelView::from_bytes(
            bytemuck::cast_slice(&f32_tight),
            2,
            2,
            &formats::RGBAF32_LINEAR,
        )
        .unwrap(),
    );
    let f_strided = FrameView::from(
        PixelView::new(
            bytemuck::cast_slice(&f32_strided),
            2,
            2,
            12 * 4,
            &formats::RGBAF32_LINEAR,
        )
        .unwrap(),
    );
    assert_eq!(
        buf_to_f32_vec(
            &normalize(&f_tight, pat, (3, 5), opts)
                .unwrap()
                .into_owned()
                .unwrap()
        )
        .iter()
        .map(|v| v.to_bits())
        .collect::<Vec<_>>(),
        buf_to_f32_vec(
            &normalize(&f_strided, pat, (3, 5), opts)
                .unwrap()
                .into_owned()
                .unwrap()
        )
        .iter()
        .map(|v| v.to_bits())
        .collect::<Vec<_>>()
    );

    // max_pixels cap
    assert_eq!(
        kind(normalize(
            &ft,
            pat,
            (0, 0),
            EvalOpts::new().with_max_pixels(3)
        )),
        ErrorKind::Resource
    );

    // Cancellation via StopOnly
    struct AlwaysCancelled;
    impl zenpsy_api::how_far::Stop for AlwaysCancelled {
        fn check(&self) -> Result<(), zenpsy_api::StopReason> {
            Err(zenpsy_api::StopReason::Cancelled)
        }
    }
    let pulse = StopOnly::new(AlwaysCancelled);
    let err = normalize(&ft, pat, (0, 0), EvalOpts::new().with_pulse(&pulse)).unwrap_err();
    assert!(zenpsy_api::is_stopped(&err));
}

#[test]
fn unsupported_inputs_and_invalid_f32_samples_are_refused() {
    let opts = EvalOpts::new();
    let pat = MattePattern::default();
    let bytes4 = [100u8, 120, 140, 200];
    let floats4 = [0.2f32, 0.3, 0.4, 0.5];

    // 1. ICC-only profile with alpha
    let icc_fmt = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::from_icc(
            minimal_rgb_icc(),
            AlphaMode::Straight,
            RenderingIntent::Perceptual,
        )
        .unwrap(),
    )
    .unwrap();
    let icc = FrameView::from(PixelView::from_bytes(&bytes4, 1, 1, &icc_fmt).unwrap());
    assert_eq!(
        kind(normalize(&icc, pat, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );

    // 2. HDR PQ and HLG transfers with alpha
    for tf in [Transfer::Pq, Transfer::Hlg(HlgMode::Scene)] {
        let fmt = PixelFormat::new(
            SampleLayout::RGBAF32,
            ColorSpace::rgb(
                Primaries::Bt709,
                tf,
                SignalRange::Full,
                AlphaMode::Straight,
                None,
            ),
        )
        .unwrap();
        let f = FrameView::from(
            PixelView::from_bytes(bytemuck::cast_slice(&floats4), 1, 1, &fmt).unwrap(),
        );
        assert_eq!(
            kind(normalize(&f, pat, (0, 0), opts)),
            ErrorKind::UnsupportedInput
        );
    }

    // 3. HDR metadata on non-linear SDR transfer is refused, while linear-light HDR
    //    RGBA preserves DiffuseWhite, HdrMetadata, and >1.0 highlights for linear-RGB metrics.
    let hdr_meta = HdrMetadata::new(
        None,
        Some(MasteringDisplay::new(
            [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
            [0.3127, 0.3290],
            1000.0,
            0.0001,
        )),
    );
    let srgb_hdr_view = FrameView::from(
        PixelView::from_bytes(&bytes4, 1, 1, &formats::RGBA8_SRGB)
            .unwrap()
            .with_hdr(hdr_meta.clone()),
    );
    assert_eq!(
        kind(normalize(&srgb_hdr_view, pat, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );
    let dw = zenpsy_api::zenpixels::DiffuseWhite::BT2408;
    let lin_hdr_fmt = PixelFormat::new(
        SampleLayout::RGBAF32,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::Straight,
            Some(dw),
        ),
    )
    .unwrap();
    let hdr_px: [f32; 4] = [4.0, 2.0, 1.0, 0.5];
    let lin_hdr_view = FrameView::from(
        PixelView::from_bytes(bytemuck::cast_slice(&hdr_px), 1, 1, &lin_hdr_fmt)
            .unwrap()
            .with_hdr(hdr_meta.clone()),
    );
    let norm_hdr = normalize(&lin_hdr_view, pat, (0, 0), opts).unwrap();
    assert!(norm_hdr.is_composited());
    let norm_v = norm_hdr.as_view();
    assert_eq!(norm_v.hdr(), hdr_meta);
    let FrameView::Packed(pv) = norm_v else {
        panic!("expected packed output");
    };
    assert_eq!(pv.format().color().diffuse_white(), Some(dw));
    let out_rgb: &[f32] = bytemuck::cast_slice(pv.row(0));
    assert!(out_rgb[0] > 1.5, "HDR highlight preserved: {out_rgb:?}");

    // 4. Unknown primaries / unknown transfer / untagged / CMYKA
    let unk_p = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::rgb(
            Primaries::Unknown,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let unk_t = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Unknown,
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let untagged = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::untagged(4, AlphaMode::Straight),
    )
    .unwrap();
    for fmt in [unk_p, unk_t, untagged] {
        let f = FrameView::from(PixelView::from_bytes(&bytes4, 1, 1, &fmt).unwrap());
        assert_eq!(
            kind(normalize(&f, pat, (0, 0), opts)),
            ErrorKind::UnsupportedInput
        );
    }

    // 5. Pending non-identity orientation
    let rot = FrameView::from(
        PixelView::from_bytes(&bytes4, 1, 1, &formats::RGBA8_SRGB)
            .unwrap()
            .with_orientation(Orientation::Rotate90),
    );
    assert_eq!(
        kind(normalize(&rot, pat, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );

    // 6. Untagged planar alpha
    let p_one = [0.5f32; 1];
    let planes = [
        PlaneView::from_samples(
            &p_one,
            1,
            1,
            PlaneFormat::new(PlaneRole::R, SampleType::F32),
        )
        .unwrap(),
        PlaneView::from_samples(
            &p_one,
            1,
            1,
            PlaneFormat::new(PlaneRole::G, SampleType::F32),
        )
        .unwrap(),
        PlaneView::from_samples(
            &p_one,
            1,
            1,
            PlaneFormat::new(PlaneRole::B, SampleType::F32),
        )
        .unwrap(),
        PlaneView::from_samples(
            &p_one,
            1,
            1,
            PlaneFormat::new(PlaneRole::Alpha, SampleType::F32),
        )
        .unwrap(),
    ];
    let untagged_planar = FrameView::from(
        PlanarView::new(1, 1, &planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    );
    assert_eq!(
        kind(normalize(&untagged_planar, pat, (0, 0), opts)),
        ErrorKind::UnsupportedInput
    );

    // 7. Non-finite RGB/alpha and out-of-range alpha -> InvalidInput (straight + premul)
    let bad_pixels: [[f32; 4]; 8] = [
        [f32::NAN, 0.5, 0.5, 0.5],
        [0.5, f32::INFINITY, 0.5, 0.5],
        [0.5, 0.5, f32::NEG_INFINITY, 0.5],
        [0.5, 0.5, 0.5, f32::NAN],
        [0.5, 0.5, 0.5, f32::INFINITY],
        [0.5, 0.5, 0.5, f32::NEG_INFINITY],
        [0.5, 0.5, 0.5, -0.01],
        [0.5, 0.5, 0.5, 1.01],
    ];
    let fmt_lin_premul = PixelFormat::new(
        SampleLayout::RGBAF32,
        ColorSpace::LINEAR_SRGB.with_alpha(AlphaMode::Premultiplied),
    )
    .unwrap();
    for fmt in [&formats::RGBAF32_LINEAR, &fmt_lin_premul] {
        for px in bad_pixels {
            let f = FrameView::from(
                PixelView::from_bytes(bytemuck::cast_slice(&px), 1, 1, fmt).unwrap(),
            );
            assert_eq!(
                kind(normalize(&f, pat, (0, 0), opts)),
                ErrorKind::InvalidInput,
                "pixel {px:?} ({fmt:?}) must fail with InvalidInput"
            );
        }
    }
}

#[test]
fn zensim_rgba8_formula_parity_across_simd_and_tail_widths() {
    let opts = EvalOpts::new();
    let pat = MattePattern::LinearNoise02To08;
    // Exact C0-continuous sRGB LUT (matching `linear-srgb`, which `zensim` uses).
    let mut ramp_rgba = Vec::with_capacity(256 * 4);
    for v in 0..=255u8 {
        ramp_rgba.extend_from_slice(&[v, v, v, 255]);
    }
    let ramp_view =
        FrameView::from(PixelView::from_bytes(&ramp_rgba, 256, 1, &formats::RGBA8_SRGB).unwrap());
    let ramp_lin = buf_to_f32_vec(
        &normalize(&ramp_view, pat, (0, 0), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    let srgb_lut: [f32; 256] = core::array::from_fn(|i| {
        let lin = ramp_lin[i * 3];
        let s = i as f64 / 255.0;
        let iec = if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        } as f32;
        assert!((lin - iec).abs() < 5e-6, "u8 {i}: lin={lin} iec={iec}");
        lin
    });
    let (w, h) = (19u32, 3u32); // 2 full 8-px SIMD vectors + 3-px tail
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            let r = ((i * 37 + 11) & 0xFF) as u8;
            let g = ((i * 73 + 29) & 0xFF) as u8;
            let b = ((i * 131 + 53) & 0xFF) as u8;
            let a = match i & 3 {
                0 => 0,
                1 => 255,
                _ => (1 + ((i * 19 + 7) % 254)) as u8,
            };
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }
    let frame = FrameView::from(PixelView::from_bytes(&rgba, w, h, &formats::RGBA8_SRGB).unwrap());
    let got = buf_to_f32_vec(
        &normalize(&frame, pat, (3, 7), opts)
            .unwrap()
            .into_owned()
            .unwrap(),
    );
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            let [r, g, b, a] = [
                rgba[i * 4],
                rgba[i * 4 + 1],
                rgba[i * 4 + 2],
                rgba[i * 4 + 3],
            ];
            let bg = pat.sample_linear(3 + x, 7 + y);
            let af = a as f32 * (1.0 / 255.0);
            let bg_term = bg * (1.0 - af);
            let exp = [
                srgb_lut[r as usize] * af + bg_term,
                srgb_lut[g as usize] * af + bg_term,
                srgb_lut[b as usize] * af + bg_term,
            ];
            if a == 0 {
                for c in 0..3 {
                    assert_eq!(got[i * 3 + c].to_bits(), bg.to_bits());
                }
            } else if a == 255 {
                let exact = [
                    srgb_lut[r as usize],
                    srgb_lut[g as usize],
                    srgb_lut[b as usize],
                ];
                for c in 0..3 {
                    assert_eq!(got[i * 3 + c].to_bits(), exact[c].to_bits());
                }
            } else {
                for c in 0..3 {
                    assert_eq!(
                        got[i * 3 + c].to_bits(),
                        exp[c].to_bits(),
                        "px ({x},{y}) ch {c}: got={} exp={}",
                        got[i * 3 + c],
                        exp[c]
                    );
                }
            }
        }
    }
}
