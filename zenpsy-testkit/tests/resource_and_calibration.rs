use zenpsy_api::{
    Direction, EvalOpts, Evaluation, FrameView, MemoryAmount, MemoryFootprint, MemoryFormula,
    Metric, MetricCostProfile, MetricId, MetricResult, OperationKind, PrepareReference,
    PrepareRegion, ResourcePlan, ResourceQuery, ScaleLayout, Score, ScoreSpec, WarmReference,
    implementation,
};
use zenpsy_testkit::calibration::{
    ByteSample, CalibrationGrid, FitConfig, emit_rust_profile, fit_memory_formula,
    fit_worker_scaling,
};
use zenpsy_testkit::{
    MetricProfile, assert_conformance, check_erased_resource_plan, check_prepared_resource_plan,
    check_region_resource_plan,
};

#[test]
fn fitter_recovers_adaptive_multiscale_and_nonsymmetric_scales() {
    // Ground truth: adaptive 16-scale pyramid (like cvvdp_spatial), scale 0 = 88 B/px,
    // scales 1.. = 64 B/px, + 8 KiB fixed.
    let layout = ScaleLayout::new(16, 8, 0, 1);
    let truth = MemoryFormula::ZERO.with_fixed(8192).with_scales_q8([
        MemoryFormula::bpp(88),
        MemoryFormula::bpp(64),
        MemoryFormula::bpp(64),
        MemoryFormula::bpp(64),
    ]);
    let grid = CalibrationGrid::standard((8, 8), 1024);
    let samples: Vec<_> = grid
        .train
        .iter()
        .map(|&(w, h)| ByteSample {
            width: w,
            height: h,
            bytes: truth
                .eval_bytes(layout, u64::from(w), u64::from(h), 1)
                .unwrap(),
        })
        .collect();
    let fit = fit_memory_formula(&samples, layout, &FitConfig::default());
    assert!(
        fit.train.median_abs_rel_err < 0.005,
        "median err too high: {}",
        fit.train.median_abs_rel_err
    );
    // Verify 0 misses and < 1% error on unseen odd/extreme holdout grid!
    for &(w, h) in &grid.holdout {
        let obs = truth
            .eval_bytes(layout, u64::from(w), u64::from(h), 1)
            .unwrap();
        let pred = fit
            .formula
            .eval(layout, u64::from(w), u64::from(h), 1, 1)
            .unwrap();
        assert!(
            obs <= pred.upper_bound_bytes().unwrap(),
            "holdout miss at {w}x{h}"
        );
        let rel =
            (pred.estimate_bytes().unwrap() as f64 - obs as f64).abs() / (obs as f64).max(4096.0);
        assert!(rel < 0.01, "holdout rel err {rel} at {w}x{h}");
    }
}

#[test]
fn fitter_recovers_row_streamed_and_multiscale_strip_streamed_laws() {
    // 1. Row-streamed O(w) (like zensim_b warm eval)
    let layout_b = ScaleLayout::new(4, 0, 0, 16);
    let truth_b = MemoryFormula::ZERO.with_fixed(4096).with_linear(320, 0);
    let grid = CalibrationGrid::standard((8, 8), 1024);
    let samples_b: Vec<_> = grid
        .train
        .iter()
        .map(|&(w, h)| ByteSample {
            width: w,
            height: h,
            bytes: truth_b
                .eval_bytes(layout_b, u64::from(w), u64::from(h), 1)
                .unwrap(),
        })
        .collect();
    let fit_b = fit_memory_formula(&samples_b, layout_b, &FitConfig::default());
    assert_eq!(fit_b.formula.scale_bpp_q8, [0; 4]);
    assert!((fit_b.formula.per_col_bytes as i64 - 320).abs() <= 4);

    // 2. Dual-scale 168-row strip-streamed (like margarine eval)
    let layout_m = ScaleLayout::new(2, 15, 0, 16);
    let truth_m = MemoryFormula::ZERO.with_strip(168, 0, 0, MemoryFormula::bpp(140));
    let samples_m: Vec<_> = grid
        .train
        .iter()
        .map(|&(w, h)| ByteSample {
            width: w,
            height: h,
            bytes: truth_m
                .eval_bytes(layout_m, u64::from(w), u64::from(h), 1)
                .unwrap(),
        })
        .collect();
    let fit_m = fit_memory_formula(&samples_m, layout_m, &FitConfig::default());
    assert_eq!(fit_m.formula.strip_rows, 168);
    assert!(fit_m.train.median_abs_rel_err < 0.005);
    for &(w, h) in &grid.holdout {
        let obs = truth_m
            .eval_bytes(layout_m, u64::from(w), u64::from(h), 1)
            .unwrap();
        let pred = fit_m
            .formula
            .eval(layout_m, u64::from(w), u64::from(h), 1, 1)
            .unwrap();
        assert!(obs <= pred.upper_bound_bytes().unwrap());
    }
}

#[test]
fn fitter_recovers_parallel_worker_scaling_and_emits_rust_const() {
    let layout = ScaleLayout::new(2, 15, 0, 16);
    let serial = MemoryFormula::ZERO
        .with_all_scales_q8(MemoryFormula::bpp(80))
        .with_bound(12, 64 * 1024);
    let truth_par = serial.with_worker_scaling(0, 0, 0, MemoryFormula::bpp(20));
    let extras: Vec<_> = [(128, 96), (256, 192), (512, 384), (768, 512)]
        .into_iter()
        .map(|(w, h)| {
            let b1 = truth_par.eval_bytes(layout, w, h, 1).unwrap();
            let b4 = truth_par.eval_bytes(layout, w, h, 4).unwrap();
            (w as u32, h as u32, 4u16, b4 - b1)
        })
        .collect();
    let fitted = fit_worker_scaling(serial, layout, &extras);
    assert!((fitted.worker_px_bpp_q8 as i64 - MemoryFormula::bpp(20) as i64).abs() <= 16);

    let prof = MetricCostProfile::new(layout, (8, 8))
        .with_threading(6, true)
        .with_context_init(MemoryFootprint::host_only(MemoryAmount::bounded(
            65536, 131072,
        )))
        .with_host_formulas(serial, serial, fitted)
        .with_wall_ns_per_px(10, 20);
    let code = emit_rust_profile(&prof, "DEMO_PROFILE");
    assert!(code.contains("const DEMO_PROFILE: MetricCostProfile"));
    assert!(code.contains("with_worker_scaling"));
    assert!(code.contains("ScaleLayout::new(2, 15, 0, 16)"));
}

// End-to-end conformance test with a minimal MetricCostProfile-backed metric.
struct MiniMetric;
struct MiniPrepared((u32, u32));
struct MiniRegion((u32, u32));
struct MiniOut(f64);
static MINI_SCORE: ScoreSpec = ScoreSpec::new("mini", Direction::Lower).with_perfect(0.0);
const MINI_PROFILE: MetricCostProfile = MetricCostProfile::new(ScaleLayout::SINGLE, (8, 8))
    .with_host_formulas(
        MemoryFormula::ZERO
            .with_scale0_q8(MemoryFormula::bpp(16))
            .with_bound(12, 65536),
        MemoryFormula::ZERO
            .with_scale0_q8(MemoryFormula::bpp(12))
            .with_bound(12, 65536),
        MemoryFormula::ZERO
            .with_scale0_q8(MemoryFormula::bpp(8))
            .with_bound(12, 65536),
    )
    .with_layout_deltas(
        MemoryFormula::ZERO.with_scale0_q8(MemoryFormula::bpp(12)),
        MemoryFormula::ZERO.with_scale0_q8(MemoryFormula::bpp(12)),
        MemoryFormula::ZERO.with_scale0_q8(MemoryFormula::bpp(12)),
    );

impl Evaluation for MiniOut {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&MINI_SCORE, self.0))
    }
}
impl Metric for MiniMetric {
    type Output = MiniOut;
    fn id(&self) -> MetricId {
        MetricId::new("mini", implementation!(1))
    }
    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        MINI_PROFILE.plan_standard_rgb(OperationKind::Evaluate, query, &[], None, "mini")
    }
    fn evaluate(
        &mut self,
        _: &FrameView<'_>,
        _: &FrameView<'_>,
        _: EvalOpts<'_>,
    ) -> MetricResult<MiniOut> {
        Ok(MiniOut(0.0))
    }
}
impl PrepareReference for MiniMetric {
    type Prepared = MiniPrepared;
    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        MINI_PROFILE.plan_standard_rgb(OperationKind::PrepareReference, query, &[], None, "mini")
    }
    fn warm_reference(&self, r: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<MiniPrepared> {
        Ok(MiniPrepared(r.size()))
    }
}
impl WarmReference for MiniPrepared {
    type Output = MiniOut;
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        MINI_PROFILE.plan_standard_rgb(
            OperationKind::WarmEvaluate,
            query,
            &[],
            Some(self.0),
            "mini",
        )
    }
    fn evaluate(&mut self, _: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<MiniOut> {
        Ok(MiniOut(0.0))
    }
}
impl PrepareRegion for MiniPrepared {
    type Region<'a> = MiniRegion;
    fn plan_region(
        &self,
        region: zenpsy_api::zenpixels::PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        MINI_PROFILE.plan_standard_rgb(
            OperationKind::PrepareRegion { region },
            query,
            &[],
            Some(self.0),
            "mini",
        )
    }
    fn warm_region(
        &self,
        r: zenpsy_api::zenpixels::PixelRect,
        _: EvalOpts<'_>,
    ) -> MetricResult<MiniRegion> {
        Ok(MiniRegion((r.width, r.height)))
    }
}
impl WarmReference for MiniRegion {
    type Output = MiniOut;
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        MINI_PROFILE.plan_standard_rgb(
            OperationKind::WarmRegionEvaluate {
                region: zenpsy_api::zenpixels::PixelRect::new(0, 0, self.0.0, self.0.1),
            },
            query,
            &[],
            Some(self.0),
            "mini",
        )
    }
    fn evaluate(&mut self, _: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<MiniOut> {
        Ok(MiniOut(0.0))
    }
}

#[test]
fn conformance_suite_passes_on_profile_backed_metric() {
    let mp = MetricProfile::new().with_min_size((8, 8));
    assert_conformance(check_prepared_resource_plan(&MiniMetric, &mp));
    assert_conformance(check_region_resource_plan(&MiniMetric, &mp));
    let erased = zenpsy_api::Erased::new(MiniMetric);
    assert_conformance(check_erased_resource_plan(&erased, &mp));
}

#[test]
fn iqa_alpha_adapter_passes_resource_plan_conformance() {
    let mp = MetricProfile::new().with_min_size((8, 8));
    let wrapped = zenpsy_api::IqaAlphaMetric::new(MiniMetric);
    assert_conformance(check_prepared_resource_plan(&wrapped, &mp));
    assert_conformance(check_region_resource_plan(&wrapped, &mp));
    let erased = zenpsy_api::Erased::new(wrapped);
    assert_conformance(check_erased_resource_plan(&erased, &mp));
}
