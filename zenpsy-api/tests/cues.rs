//! 6-family validation suite for `zenpsy_api::cues`, `PrecomputedCues`,
//! `DynCueModel`, `MapView::cue_weighted_mean_rect_density`, and `how_far::Pulse`
//! cancellation.

use std::sync::Arc;
use zenpsy_api::cues::{
    CueEvaluation, CueKind, CueModel, CueScale, CueSpec, CueView, DynCueModel, ErasedCueEvaluation,
    ErasedCueModel, PrecomputedCues, PrepareCueModel, RegionKind, SemanticRegion, analyze_cues,
};
use zenpsy_api::how_far::{Stop, StopOnly, StopReason};
use zenpsy_api::resource::{FrameSpec, MemoryAmount, OperationKind, ResourceQuery};
use zenpsy_api::zenpixels::{Orientation, PixelRect, PixelView, formats};
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, FrameView, MapGrid, MapNormalization, MapView, MetricError,
    MetricId, MetricResult, ScoreSpec, fail, implementation, is_stopped, stop_reason,
};

fn make_rgb8_buf(w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (w as usize) * (h as usize) * 3];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let i = (y * w as usize + x) * 3;
            out[i] = ((x * 5 + y * 3) & 0xff) as u8;
            out[i + 1] = ((x * 2 + y * 7) & 0xff) as u8;
            out[i + 2] = ((x * 11 + y) & 0xff) as u8;
        }
    }
    out
}

fn check_identity_orientation(frame: &FrameView<'_>) -> MetricResult<()> {
    let ok = match frame {
        FrameView::Packed(p) => p.orientation().is_identity(),
        FrameView::Planar(p) => p.orientation().is_identity(),
        _ => false,
    };
    if !ok {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    }
    Ok(())
}

// ============================================================================
// Family 1: zensally-micro shape
//   - 128x128 stretched Saliency (UnitInterval)
//   - 256x256 letterboxed PersonMatte (UnitInterval, negative origin_y, pad bars)
//   - Face SemanticRegion from_percent (0..=100) with eye/mouth core_bbox
// ============================================================================

static ZENSALLY_SPECS: [CueSpec; 2] = [
    CueSpec::new(CueKind::Saliency).with_scale(CueScale::UnitInterval),
    CueSpec::new(CueKind::PersonMatte).with_scale(CueScale::UnitInterval),
];

struct ZensallyMockOut {
    saliency: Vec<f32>,
    sal_grid: MapGrid,
    matte: Vec<f32>,
    matte_grid: MapGrid,
    regions: Vec<SemanticRegion>,
}

impl CueEvaluation for ZensallyMockOut {
    fn cues(&self) -> impl Iterator<Item = CueView<'_>> {
        [
            CueView::from_f32(&ZENSALLY_SPECS[0], &self.saliency, 128, 128, self.sal_grid).unwrap(),
            CueView::from_f32(&ZENSALLY_SPECS[1], &self.matte, 256, 256, self.matte_grid).unwrap(),
        ]
        .into_iter()
    }

    fn regions(&self) -> &[SemanticRegion] {
        &self.regions
    }
}

struct ZensallyMockModel;

impl CueModel for ZensallyMockModel {
    type Output = ZensallyMockOut;

    fn id(&self) -> MetricId {
        MetricId::new("zensally_mock", implementation!(1))
    }

    fn cue_specs(&self) -> &[CueSpec] {
        &ZENSALLY_SPECS
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        Some((16, 16))
    }

    fn analyze(&mut self, frame: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        check_identity_orientation(frame)?;
        let (w, h) = frame.size();
        // Expect 512x256 in this mock for clean integer cell steps (4x2 stretched, 2x2 letterboxed).
        let sal_cw = (w / 128).max(1);
        let sal_ch = (h / 128).max(1);
        let sal_grid = MapGrid::new(w, h)?.with_cells(0, 0, sal_cw, sal_ch)?;
        let mut saliency = vec![0.1f32; 128 * 128];
        // Bright face attention around [30%..50%, 20%..60%].
        for y in 26..77 {
            for x in 38..64 {
                saliency[y * 128 + x] = 0.92;
            }
        }

        // Letterboxed 256x256 matte for 2:1 aspect (512x256): active rows are 64..192,
        // so cell (0,0) sits at y = -128 in input pixels with cell step (2, 2).
        let matte_step = (w.max(h) / 256).max(1);
        let active_rows = (h / matte_step).min(256);
        let pad_top = (256 - active_rows) / 2;
        let matte_grid = MapGrid::new(w, h)?.with_cells(
            0,
            -i64::from(pad_top * matte_step),
            matte_step,
            matte_step,
        )?;
        // Poison letterbox pad bars with NaN to prove active pooling never reads pad bars!
        let mut matte = vec![f32::NAN; 256 * 256];
        for cy in pad_top..(pad_top + active_rows) {
            for cx in 0..256 {
                let in_person = (70..140).contains(&cx);
                matte[(cy * 256 + cx) as usize] = if in_person { 0.95 } else { 0.02 };
            }
        }

        let face = SemanticRegion::from_percent(RegionKind::Face, [30.0, 20.0, 50.0, 60.0], 0.96)
            .with_core_percent([35.0, 30.0, 45.0, 48.0]);

        Ok(ZensallyMockOut {
            saliency,
            sal_grid,
            matte,
            matte_grid,
            regions: vec![face],
        })
    }
}

#[test]
fn family_1_zensally_micro_stretched_letterboxed_and_face_core() {
    let (w, h) = (512, 256);
    let buf = make_rgb8_buf(w, h);
    let frame = FrameView::from(PixelView::from_bytes(&buf, w, h, &formats::RGB8_SRGB).unwrap());

    let out = analyze_cues(&mut ZensallyMockModel, &frame, EvalOpts::new()).unwrap();
    let sal = out.cue(CueKind::Saliency).expect("saliency cue");
    let matte = out
        .cue_by_key("cue.person_matte")
        .expect("person matte cue");
    assert_eq!(sal.width(), 128);
    assert_eq!(sal.height(), 128);
    assert_eq!(matte.width(), 256);
    assert_eq!(matte.height(), 256);
    assert_eq!(matte.grid().origin_y(), -128);

    assert_eq!(out.regions().len(), 1);
    let face = out.regions()[0];
    assert_eq!(face.kind(), RegionKind::Face);
    assert!((face.confidence() - 0.96).abs() < 1e-6);
    assert!(face.core_bbox().is_some());

    let face_rect = face.to_pixel_rect(w, h).expect("non-empty face rect");
    let bg_rect = PixelRect::new(0, 0, 64, 64);

    // Stretched 128x128 saliency pools cleanly onto face vs background.
    let sal_face = sal.mean_rect(face_rect).unwrap();
    let sal_bg = sal.mean_rect(bg_rect).unwrap();
    assert!(sal_face > 0.85, "sal_face={sal_face}");
    assert!(sal_bg < 0.15, "sal_bg={sal_bg}");

    // Letterboxed 256x256 matte ignores NaN pad bars completely and scores person high.
    let full = PixelRect::new(0, 0, w, h);
    let matte_full = matte.mean_rect(full).unwrap();
    let matte_face = matte.mean_rect(face_rect).unwrap();
    let matte_bg = matte.mean_rect(bg_rect).unwrap();
    assert!(matte_full.is_finite());
    assert!(matte_face > 0.90, "matte_face={matte_face}");
    assert!(matte_bg < 0.05, "matte_bg={matte_bg}");
}

// ============================================================================
// Family 2: DeepGaze IIE PyTorch shape
//   - Both CueScale::LogDensity and CueScale::ProbabilityMass (sum == 1.0)
//   - Tested at 64x64 AND 512x512 proving exact resolution invariance
// ============================================================================

static DEEPGAZE_SPECS: [CueSpec; 2] = [
    CueSpec::new(CueKind::Saliency).with_scale(CueScale::LogDensity),
    CueSpec::new(CueKind::Custom("cue.deepgaze.prob_mass")).with_scale(CueScale::ProbabilityMass),
];

struct DeepGazeMockOut {
    w: u32,
    h: u32,
    grid: MapGrid,
    log_density: Vec<f32>,
    prob_mass: Vec<f32>,
}

impl CueEvaluation for DeepGazeMockOut {
    fn cues(&self) -> impl Iterator<Item = CueView<'_>> {
        [
            CueView::from_f32(
                &DEEPGAZE_SPECS[0],
                &self.log_density,
                self.w,
                self.h,
                self.grid,
            )
            .unwrap(),
            CueView::from_f32(
                &DEEPGAZE_SPECS[1],
                &self.prob_mass,
                self.w,
                self.h,
                self.grid,
            )
            .unwrap(),
        ]
        .into_iter()
    }
}

struct DeepGazeMockModel {
    logit_shift: f64,
}

impl CueModel for DeepGazeMockModel {
    type Output = DeepGazeMockOut;

    fn id(&self) -> MetricId {
        MetricId::new("deepgaze_iie_mock", implementation!(1))
    }

    fn cue_specs(&self) -> &[CueSpec] {
        &DEEPGAZE_SPECS
    }

    fn analyze(&mut self, frame: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        check_identity_orientation(frame)?;
        let (w, h) = frame.size();
        let grid = MapGrid::new(w, h)?;
        let n = (w as usize) * (h as usize);
        let mut weights = vec![1.0f64; n];
        // Fixation peak occupies [w/4 .. w/2) x [h/4 .. h/2) with 10x relative density.
        for y in (h / 4)..(h / 2) {
            for x in (w / 4)..(w / 2) {
                weights[(y * w + x) as usize] = 10.0;
            }
        }
        let sum: f64 = weights.iter().sum();
        let mut prob_mass = Vec::with_capacity(n);
        let mut log_density = Vec::with_capacity(n);
        for &wt in &weights {
            let p = wt / sum;
            prob_mass.push(p as f32);
            log_density.push((p.ln() + self.logit_shift) as f32);
        }
        Ok(DeepGazeMockOut {
            w,
            h,
            grid,
            log_density,
            prob_mass,
        })
    }
}

#[test]
fn family_2_deepgaze_iie_log_density_and_probability_mass_resolution_invariance() {
    let mut results = Vec::new();
    for &(size, shift) in &[
        ((64u32, 64u32), 0.0),
        ((512u32, 512u32), 0.0),
        ((64u32, 64u32), -5_000.0),
        ((64u32, 64u32), 5_000.0),
    ] {
        let (w, h) = size;
        let buf = make_rgb8_buf(w, h);
        let frame =
            FrameView::from(PixelView::from_bytes(&buf, w, h, &formats::RGB8_SRGB).unwrap());
        let mut model = DeepGazeMockModel { logit_shift: shift };
        let out = analyze_cues(&mut model, &frame, EvalOpts::new()).unwrap();

        let log_cue = out.cue(CueKind::Saliency).expect("log density");
        let mass_cue = out.cue_by_key("cue.deepgaze.prob_mass").expect("prob mass");

        let full = PixelRect::new(0, 0, w, h);
        let peak = PixelRect::new(w / 4, h / 4, w / 4, h / 4);
        let bg = PixelRect::new(0, 0, w / 4, h / 4);

        let log_full = log_cue.mean_rect(full).unwrap();
        let log_peak = log_cue.mean_rect(peak).unwrap();
        let log_bg = log_cue.mean_rect(bg).unwrap();

        let mass_full = mass_cue.mean_rect(full).unwrap();
        let mass_peak = mass_cue.mean_rect(peak).unwrap();
        let mass_bg = mass_cue.mean_rect(bg).unwrap();

        // Exact analytical expectation: 1/16 area at 10x, 15/16 area at 1x -> mean weight = 25/16.
        // Relative importance: peak = 10 / (25/16) = 6.4, bg = 1 / (25/16) = 0.64, full = 1.0.
        assert!((log_full - 1.0).abs() < 1e-4, "log_full={log_full}");
        assert!((mass_full - 1.0).abs() < 1e-4, "mass_full={mass_full}");
        assert!((log_peak - 6.4).abs() < 2e-3, "log_peak={log_peak}");
        assert!((mass_peak - 6.4).abs() < 2e-3, "mass_peak={mass_peak}");
        assert!((log_bg - 0.64).abs() < 1e-3, "log_bg={log_bg}");
        assert!((mass_bg - 0.64).abs() < 1e-3, "mass_bg={mass_bg}");
        assert!(log_peak > 1.0 && log_bg < 1.0);
        results.push((log_peak, log_bg, mass_peak, mass_bg));
    }

    // 64x64 vs 512x512 and shifted logits agree tightly (resolution & shift invariance).
    for (lp, lb, mp, mb) in &results[1..] {
        assert!((lp - results[0].0).abs() < 2e-3);
        assert!((lb - results[0].1).abs() < 1e-3);
        assert!((mp - results[0].2).abs() < 2e-3);
        assert!((mb - results[0].3).abs() < 1e-3);
    }

    // Uniform LogDensity evaluates to exactly 1.0 everywhere.
    let spec = CueSpec::new(CueKind::Saliency).with_scale(CueScale::LogDensity);
    let grid = MapGrid::new(16, 16).unwrap();
    let uniform = vec![-42.5f32; 256];
    let cue = CueView::from_f32(&spec, &uniform, 16, 16, grid).unwrap();
    assert!((cue.mean_rect(PixelRect::new(0, 0, 16, 16)).unwrap() - 1.0).abs() < 1e-12);
    assert!((cue.max_rect(PixelRect::new(4, 4, 8, 8)).unwrap() - 1.0).abs() < 1e-12);
}

// ============================================================================
// Family 3: DINOv2 / AnyUp ViT patch-token shape
//   - MapGrid::with_cells(0, 0, 14, 14) on unaligned 285x200 input
//   - Pooled onto 8x8 and 16x16 codec tiles with exact partition conservation
// ============================================================================

#[test]
fn family_3_dinov2_anyup_vit_patch_tokens_on_unaligned_frame() {
    let (iw, ih) = (285u32, 200u32);
    let tw = iw.div_ceil(14); // 21
    let th = ih.div_ceil(14); // 15
    assert_eq!((tw, th), (21, 15));

    let grid = MapGrid::new(iw, ih)
        .unwrap()
        .with_cells(0, 0, 14, 14)
        .unwrap();
    let spec =
        CueSpec::new(CueKind::Custom("cue.dinov2_norm")).with_scale(CueScale::UnboundedEnergy);
    let mut tokens = Vec::with_capacity((tw * th) as usize);
    for ty in 0..th {
        for tx in 0..tw {
            // Unbounded deep feature norm in [0.5, 45.0].
            tokens.push(0.5 + (tx as f32) * 1.2 + (ty as f32) * 1.4);
        }
    }
    let cue = CueView::from_f32(&spec, &tokens, tw, th, grid).unwrap();
    let full = PixelRect::new(0, 0, iw, ih);
    let full_mean = cue.mean_rect(full).unwrap();
    let full_integral = full_mean * f64::from(iw * ih);

    // Partition conservation across both 8x8 and 16x16 codec tile grids (including partial edges).
    for tile_sz in [8u32, 16u32] {
        let mut tile_integral = 0.0f64;
        let mut covered_total = 0u64;
        let mut y = 0u32;
        while y < ih {
            let h = (ih - y).min(tile_sz);
            let mut x = 0u32;
            while x < iw {
                let w = (iw - x).min(tile_sz);
                let rect = PixelRect::new(x, y, w, h);
                let m = cue.mean_rect(rect).unwrap();
                let p = cue.max_rect(rect).unwrap();
                assert!(p >= m - 1e-12);
                tile_integral += m * f64::from(w * h);
                covered_total += u64::from(w * h);
                x += w;
            }
            y += h;
        }
        assert_eq!(covered_total, u64::from(iw * ih));
        assert!(
            (tile_integral - full_integral).abs() < 1e-6 * full_integral,
            "tile_sz={tile_sz}: {tile_integral} != {full_integral}"
        );
    }
}

// ============================================================================
// Family 4: Apple Vision shape
//   - 68x68 UnitInterval attention map + RegionKind::Subject boxes
// ============================================================================

#[test]
fn family_4_apple_vision_attention_and_subject_boxes() {
    let (iw, ih) = (272u32, 272u32);
    let grid = MapGrid::new(iw, ih)
        .unwrap()
        .with_cells(0, 0, 4, 4)
        .unwrap();
    let mut attention = vec![0.05f32; 68 * 68];
    for y in 17..51 {
        for x in 17..51 {
            attention[y * 68 + x] = 0.91;
        }
    }
    let subject = SemanticRegion::from_unit(RegionKind::Subject, [0.25, 0.25, 0.75, 0.75], 0.89);
    // Reversed / out-of-range coordinates canonicalize cleanly.
    let clamped = SemanticRegion::from_unit(RegionKind::Focus, [1.2, 0.8, -0.2, 0.2], 1.5);
    assert_eq!(clamped.bbox(), [0.0, 0.2, 1.0, 0.8]);
    assert_eq!(clamped.confidence(), 1.0);
    assert!(
        SemanticRegion::from_pixels(RegionKind::Subject, [0.0, 0.0, 10.0, 10.0], 0, 10, 0.5)
            .is_none()
    );
    assert!(
        SemanticRegion::from_pixels(
            RegionKind::Subject,
            [f32::NAN, 0.0, 10.0, 10.0],
            10,
            10,
            0.5
        )
        .is_none()
    );

    let carrier = PrecomputedCues::new(iw, ih)
        .with_cue_f32(
            CueSpec::new(CueKind::Saliency).with_scale(CueScale::UnitInterval),
            68,
            68,
            grid,
            attention,
        )
        .unwrap()
        .with_regions(vec![subject, clamped]);

    let buf = make_rgb8_buf(iw, ih);
    let frame = FrameView::from(PixelView::from_bytes(&buf, iw, ih, &formats::RGB8_SRGB).unwrap());
    let mut model = carrier.create_instance().unwrap();
    let eval = analyze_cues(&mut model, &frame, EvalOpts::new()).unwrap();
    let attn = eval.cue(CueKind::Saliency).unwrap();
    let subj_rect = eval.regions()[0].to_pixel_rect(iw, ih).unwrap();
    assert_eq!(subj_rect, PixelRect::new(68, 68, 136, 136));
    assert!((attn.mean_rect(subj_rect).unwrap() - 0.91).abs() < 1e-5);
    assert!((attn.mean_rect(PixelRect::new(0, 0, 32, 32)).unwrap() - 0.05).abs() < 1e-5);
}

// ============================================================================
// Family 5: DBNet / OCR text-protection shape
//   - CueKind::TextMask + RegionKind::Text boxes
// ============================================================================

#[test]
fn family_5_dbnet_ocr_text_protection() {
    let (iw, ih) = (160u32, 96u32);
    let grid = MapGrid::new(iw, ih).unwrap();
    let mut mask = vec![0.01f32; (iw * ih) as usize];
    let text_box =
        SemanticRegion::from_pixels(RegionKind::Text, [16.0, 32.0, 144.0, 56.0], iw, ih, 0.98)
            .unwrap();
    let text_rect = text_box.to_pixel_rect(iw, ih).unwrap();
    assert_eq!(text_rect, PixelRect::new(16, 32, 128, 24));
    for y in text_rect.y..(text_rect.y + text_rect.height) {
        for x in text_rect.x..(text_rect.x + text_rect.width) {
            mask[(y * iw + x) as usize] = 0.94;
        }
    }

    let carrier = PrecomputedCues::new(iw, ih)
        .with_cue_f32(
            CueSpec::new(CueKind::TextMask).with_scale(CueScale::UnitInterval),
            iw,
            ih,
            grid,
            mask,
        )
        .unwrap()
        .with_regions(vec![text_box]);

    let text_cue = carrier.cue(CueKind::TextMask).unwrap();
    assert!((text_cue.mean_rect(text_rect).unwrap() - 0.94).abs() < 1e-5);
    assert!((text_cue.max_rect(text_rect).unwrap() - 0.94).abs() < 1e-5);
    assert!(text_cue.mean_rect(PixelRect::new(0, 0, 160, 16)).unwrap() < 0.02);
}

// ============================================================================
// Family 6: PrecomputedCues handoff + DynCueModel + cue_weighted_mean_rect_density
//           + strided CueView + how_far::Pulse cancellation
// ============================================================================

struct AlwaysStop(StopReason);
impl Stop for AlwaysStop {
    fn check(&self) -> Result<(), StopReason> {
        Err(self.0)
    }
}

#[test]
fn family_6_precomputed_dyn_joint_weighting_and_pulse() {
    let (iw, ih) = (64u32, 64u32);
    let buf = make_rgb8_buf(iw, ih);
    let frame = FrameView::from(PixelView::from_bytes(&buf, iw, ih, &formats::RGB8_SRGB).unwrap());

    // 1. PrecomputedCues Send + Sync across threads & dimension mismatch refusal.
    let sal_grid = MapGrid::new(iw, ih).unwrap();
    let mut sal = vec![0.25f32; (iw * ih) as usize];
    for y in 0..32 {
        for x in 0..32 {
            sal[(y * iw + x) as usize] = 1.0;
        }
    }
    let pre = Arc::new(
        PrecomputedCues::new(iw, ih)
            .with_cue_f32(
                CueSpec::new(CueKind::Saliency).with_scale(CueScale::UnitInterval),
                iw,
                ih,
                sal_grid,
                sal.clone(),
            )
            .unwrap()
            .with_regions(vec![SemanticRegion::from_unit(
                RegionKind::Face,
                [0.0, 0.0, 0.5, 0.5],
                0.9,
            )]),
    );
    assert_eq!(pre.input_size(), (iw, ih));
    assert!(CueModel::workspace_bytes(&*pre, iw, ih).unwrap() >= (iw * ih * 4) as u64);

    let pre_thread = Arc::clone(&pre);
    let handle = std::thread::spawn(move || {
        let mut inst = pre_thread.create_instance().unwrap();
        let small_buf = make_rgb8_buf(32, 32);
        let small_frame = FrameView::from(
            PixelView::from_bytes(&small_buf, 32, 32, &formats::RGB8_SRGB).unwrap(),
        );
        assert_eq!(
            analyze_cues(&mut inst, &small_frame, EvalOpts::new())
                .unwrap_err()
                .error()
                .kind(),
            ErrorKind::TooSmall
        );
        let big_buf = make_rgb8_buf(80, 64);
        let big_frame =
            FrameView::from(PixelView::from_bytes(&big_buf, 80, 64, &formats::RGB8_SRGB).unwrap());
        assert_eq!(
            analyze_cues(&mut inst, &big_frame, EvalOpts::new())
                .unwrap_err()
                .error()
                .kind(),
            ErrorKind::DimensionMismatch
        );
    });
    handle.join().unwrap();

    // 2. Heterogeneous Vec<Box<DynCueModel<'_>>> + ErasedCueEvaluation downcasting.
    let mut models: Vec<Box<DynCueModel<'_>>> = vec![
        Box::new(ErasedCueModel::new((*pre).clone())),
        Box::new(ErasedCueModel::new(DeepGazeMockModel { logit_shift: 0.0 })),
    ];
    let eval0 = analyze_cues(&mut models[0], &frame, EvalOpts::new()).unwrap();
    let eval1 = analyze_cues(&mut models[1], &frame, EvalOpts::new()).unwrap();
    assert!(eval0.native::<PrecomputedCues>().is_some());
    assert!(eval0.native::<DeepGazeMockOut>().is_none());
    assert!(eval1.native::<DeepGazeMockOut>().is_some());
    assert!(eval0.cue(CueKind::Saliency).is_some());
    assert!(eval1.cue(CueKind::Saliency).is_some());
    // Double erasure preserves original downcast type.
    let re_erased = ErasedCueEvaluation::new(eval0);
    assert!(re_erased.native::<PrecomputedCues>().is_some());

    // 3. Joint IQA MapView × CueView weighting (matching AND mismatched grids).
    static DENS_SPEC: ScoreSpec = ScoreSpec::new("iqa.density", Direction::Lower)
        .with_perfect(0.0)
        .with_map_normalization(MapNormalization::Density);
    static SHARE_SPEC: ScoreSpec = ScoreSpec::new("iqa.share", Direction::Lower)
        .with_perfect(0.0)
        .with_map_normalization(MapNormalization::AdditiveShare);

    // Case A: distortion localized in top-left quadrant (high cue = 1.0) vs
    // Case B: identical total distortion localized in bottom-right quadrant (low cue = 0.25).
    let mut err_face = vec![0.0f32; (iw * ih) as usize];
    let mut err_bg = vec![0.0f32; (iw * ih) as usize];
    for y in 0..32 {
        for x in 0..32 {
            err_face[(y * iw + x) as usize] = 8.0;
            err_bg[((y + 32) * iw + (x + 32)) as usize] = 8.0;
        }
    }
    let map_face = MapView::from_f32(&DENS_SPEC, &err_face, iw, ih).unwrap();
    let map_bg = MapView::from_f32(&DENS_SPEC, &err_bg, iw, ih).unwrap();
    let cue = pre.cue(CueKind::Saliency).unwrap();
    let full = PixelRect::new(0, 0, iw, ih);

    // Unweighted mean density is identical (2.0) for both error maps.
    assert!((map_face.mean_rect_density(full).unwrap() - 2.0).abs() < 1e-6);
    assert!((map_bg.mean_rect_density(full).unwrap() - 2.0).abs() < 1e-6);

    // strength = 0.0 matches unweighted density; negative clamps to 0.0.
    assert!(
        (map_face
            .cue_weighted_mean_rect_density(&cue, full, 0.0)
            .unwrap()
            - 2.0)
            .abs()
            < 1e-6
    );
    assert!(
        (map_face
            .cue_weighted_mean_rect_density(&cue, full, -5.0)
            .unwrap()
            - 2.0)
            .abs()
            < 1e-6
    );

    // strength = 1.0: face distortion stays 2.0 (cue=1.0), background distortion drops to 0.5 (cue=0.25).
    let w_face = map_face
        .cue_weighted_mean_rect_density(&cue, full, 1.0)
        .unwrap();
    let w_bg = map_bg
        .cue_weighted_mean_rect_density(&cue, full, 1.0)
        .unwrap();
    assert!((w_face - 2.0).abs() < 1e-6, "w_face={w_face}");
    assert!((w_bg - 0.5).abs() < 1e-6, "w_bg={w_bg}");
    assert!(w_face > w_bg);

    // strength = 0.5 blends linearly: 0.5 * 2.0 + 0.5 * 0.5 = 1.25.
    let w_bg_half = map_bg
        .cue_weighted_mean_rect_density(&cue, full, 0.5)
        .unwrap();
    assert!((w_bg_half - 1.25).abs() < 1e-6, "w_bg_half={w_bg_half}");
    // strength > 1.0 clamps to 1.0.
    assert!(
        (map_bg
            .cue_weighted_mean_rect_density(&cue, full, 3.0)
            .unwrap()
            - 0.5)
            .abs()
            < 1e-6
    );

    // Mismatched grids: 1:1 AdditiveShare IQA map × 14x14 ViT cue grid (5x5 tokens).
    let share_vals: Vec<f32> = err_face
        .iter()
        .enumerate()
        .map(|(i, &v)| (v + (i % 7) as f32) / ((iw * ih) as f32))
        .collect();
    let share_map = MapView::from_f32(&SHARE_SPEC, &share_vals, iw, ih).unwrap();
    let vit_grid = MapGrid::new(iw, ih)
        .unwrap()
        .with_cells(0, 0, 14, 14)
        .unwrap();
    let vit_spec = CueSpec::new(CueKind::EdgeEnergy).with_scale(CueScale::UnboundedEnergy);
    let vit_vals: Vec<f32> = (0..25).map(|i| 0.5 + 0.3 * (i as f32)).collect();
    let vit_cue = CueView::from_f32(&vit_spec, &vit_vals, 5, 5, vit_grid).unwrap();

    let full_joint = share_map
        .cue_weighted_mean_rect_density(&vit_cue, full, 0.75)
        .unwrap();
    // Verify exact tile-partition conservation across 8x8 tiles on mismatched grids!
    let mut tile_sum = 0.0f64;
    for ty in (0..ih).step_by(8) {
        for tx in (0..iw).step_by(8) {
            let tile = PixelRect::new(tx, ty, 8, 8);
            tile_sum += share_map
                .cue_weighted_mean_rect_density(&vit_cue, tile, 0.75)
                .unwrap()
                * 64.0;
        }
    }
    assert!(
        (tile_sum / f64::from(iw * ih) - full_joint).abs() < 1e-5,
        "mismatched-grid partition drift: {} vs {full_joint}",
        tile_sum / f64::from(iw * ih)
    );

    // Error paths on cue_weighted_mean_rect_density.
    assert_eq!(
        map_face
            .cue_weighted_mean_rect_density(&cue, full, f64::NAN)
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::InvalidConfig
    );
    let wrong_cue_grid = MapGrid::new(32, 32).unwrap();
    let wrong_cue_vals = vec![1.0f32; 32 * 32];
    let wrong_cue = CueView::from_f32(&vit_spec, &wrong_cue_vals, 32, 32, wrong_cue_grid).unwrap();
    assert_eq!(
        map_face
            .cue_weighted_mean_rect_density(&wrong_cue, full, 0.5)
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::DimensionMismatch
    );

    // 4. Strided CueView with poisoned padding.
    let stride = 11usize;
    let mut strided = vec![f32::NAN; stride * 4];
    for y in 0..4 {
        for x in 0..8 {
            strided[y * stride + x] = 0.5;
        }
    }
    let sgrid = MapGrid::new(8, 4).unwrap();
    let scue = CueView::from_f32_strided(&vit_spec, &strided, 8, 4, stride, sgrid).unwrap();
    assert!((scue.mean_rect(PixelRect::new(0, 0, 8, 4)).unwrap() - 0.5).abs() < 1e-12);

    // 5. how_far::Pulse cancellation & orientation refusal.
    for reason in [StopReason::Cancelled, StopReason::TimedOut] {
        let pulse = StopOnly::new(AlwaysStop(reason));
        let err =
            analyze_cues(&mut models[0], &frame, EvalOpts::new().with_pulse(&pulse)).unwrap_err();
        assert!(is_stopped(&err));
        assert_eq!(stop_reason(&err), Some(reason));
        assert_eq!(err.error().kind(), ErrorKind::Stopped(reason));
    }
    let rotated = FrameView::from(
        PixelView::from_bytes(&buf, iw, ih, &formats::RGB8_SRGB)
            .unwrap()
            .with_orientation(Orientation::Rotate90),
    );
    assert_eq!(
        analyze_cues(&mut models[0], &rotated, EvalOpts::new())
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );
}

#[test]
fn cue_model_plan_cues_default_and_precomputed_resource_plans() {
    let (iw, ih) = (64u32, 64u32);
    let spec = FrameSpec::packed(iw, ih, formats::RGB8_SRGB.clone());
    let query = ResourceQuery::new(spec);

    // Default CueModel::plan_cues returns Unknown + AnalyzeCues.
    let dg = DeepGazeMockModel { logit_shift: 0.0 };
    let default_plan = dg.plan_cues(&query).unwrap();
    assert_eq!(default_plan.operation(), OperationKind::AnalyzeCues);
    assert_eq!(default_plan.retained().host(), MemoryAmount::Unknown);

    // PrecomputedCues overrides both CueModel::plan_cues and PrepareCueModel::plan_cues
    // with exact host retained and output bytes, and ErasedCueModel forwards it cleanly.
    let grid = MapGrid::new(iw, ih).unwrap();
    let pre = PrecomputedCues::new(iw, ih)
        .with_cue_f32(
            CueSpec::new(CueKind::Saliency).with_scale(CueScale::UnitInterval),
            iw,
            ih,
            grid,
            vec![0.5f32; (iw * ih) as usize],
        )
        .unwrap();
    let expected_bytes = u64::from(iw * ih) * 4;

    let plan_model = CueModel::plan_cues(&pre, &query).unwrap();
    assert_eq!(plan_model.operation(), OperationKind::AnalyzeCues);
    assert_eq!(
        plan_model.retained().host(),
        MemoryAmount::Exact(expected_bytes)
    );
    assert_eq!(
        plan_model.output().host(),
        MemoryAmount::Exact(expected_bytes)
    );

    let plan_prep = PrepareCueModel::plan_cues(&pre, &query).unwrap();
    assert_eq!(plan_prep.operation(), OperationKind::AnalyzeCues);
    assert_eq!(
        plan_prep.retained().host(),
        MemoryAmount::Exact(expected_bytes)
    );

    let erased = ErasedCueModel::new(pre);
    let plan_erased = CueModel::plan_cues(&erased, &query).unwrap();
    assert_eq!(plan_erased.operation(), OperationKind::AnalyzeCues);
    assert_eq!(
        plan_erased.retained().host(),
        MemoryAmount::Exact(expected_bytes)
    );
}
