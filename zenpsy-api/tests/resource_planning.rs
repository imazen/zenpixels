use core::num::NonZeroUsize;
use zenpsy_api::zenpixels::{
    ColorSpace, Orientation, PixelRect, PlaneFormat, PlaneRole, SampleType, formats,
};
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, FrameSpec, FrameView, MemoryAmount,
    MemoryFootprint, MemoryFormula, MetricCostProfile, MetricError, MetricId, MetricResult,
    NoReferenceMetric, OperationKind, OutputDelivery, PairedNoReference, ResourcePlan,
    ResourceQuery, ScaleLayout, Score, ScoreSpec, StorageKind, fail, implementation, plan_prepare,
    plan_score, plan_score_image,
};

fn planar_spec(w: u32, h: u32) -> FrameSpec {
    FrameSpec::planar(
        w,
        h,
        &[
            PlaneFormat::new(PlaneRole::R, SampleType::F32),
            PlaneFormat::new(PlaneRole::G, SampleType::F32),
            PlaneFormat::new(PlaneRole::B, SampleType::F32),
        ],
    )
    .with_color(ColorSpace::LINEAR_SRGB)
}

#[test]
fn adaptive_multiscale_and_nonsymmetric_scale_weights() {
    // Adaptive 2-scale layout like butteraugli/margarine (scale 1 active iff min(w,h) >= 15)
    let layout = ScaleLayout::new(2, 15, 0, 16);
    let g_small = layout.geometry(14, 14, 0, 0).unwrap();
    assert_eq!(g_small.active_scales, 1);
    assert_eq!(g_small.scale_px[0], 16 * 14);
    assert_eq!(g_small.scale_px[1], 0);

    let g_two = layout.geometry(15, 15, 0, 0).unwrap();
    assert_eq!(g_two.active_scales, 2);
    assert_eq!(g_two.scale_px[0], 16 * 15);
    assert_eq!(g_two.scale_px[1], 16 * 8);

    // Nonsymmetric per-scale byte rates (e.g. scale 0 = 88 B/px, scale 1.. = 64 B/px)
    let cvvdp_layout = ScaleLayout::new(16, 8, 0, 1);
    let f = MemoryFormula::ZERO.with_scales_q8([
        MemoryFormula::bpp(88),
        MemoryFormula::bpp(64),
        MemoryFormula::bpp(64),
        MemoryFormula::bpp(64),
    ]);
    let g = cvvdp_layout.geometry(1024, 768, 0, 0).unwrap();
    let expected = g.scale_px[0] * 88 + (g.scale_px[1] + g.scale_px[2] + g.scale_px[3]) * 64;
    assert_eq!(f.eval_bytes(cvvdp_layout, 1024, 768, 1), Some(expected));
}

#[test]
fn strip_and_tile_streaming_caps_by_scale_height() {
    // 2-scale 168-row strip layout (like margarine)
    let layout = ScaleLayout::new(2, 15, 0, 16);
    let f = MemoryFormula::ZERO.with_strip(168, 0, 0, MemoryFormula::bpp(140));
    // At h = 96: neither scale is capped (scale0 = 96, scale1 = 48)
    let b96 = f.eval_bytes(layout, 256, 96, 1).unwrap();
    assert_eq!(b96, (256 * 96 + 128 * 48) * 140);
    // At h = 384 vs h = 768: BOTH scales saturate at 168 rows => IDENTICAL bytes!
    let b384 = f.eval_bytes(layout, 512, 384, 1).unwrap();
    let b768 = f.eval_bytes(layout, 512, 768, 1).unwrap();
    assert_eq!(b384, b768);

    // 2D tile cap (tile_cols = 256) saturates across BOTH width and height!
    let tiled = MemoryFormula::ZERO.with_strip(128, 256, MemoryFormula::bpp(64), 0);
    let t1 = tiled.eval_bytes(ScaleLayout::SINGLE, 512, 512, 1).unwrap();
    let t2 = tiled
        .eval_bytes(ScaleLayout::SINGLE, 2048, 2048, 1)
        .unwrap();
    assert_eq!(t1, t2);
    assert_eq!(t1, 256 * 128 * 64);
}

#[test]
fn serial_vs_parallel_thread_scaling_and_concurrency() {
    const PROFILE: MetricCostProfile =
        MetricCostProfile::new(ScaleLayout::new(2, 15, 0, 16), (8, 8))
            .with_threading(6, true)
            .with_host_formulas(
                MemoryFormula::ZERO
                    .with_all_scales_q8(MemoryFormula::bpp(56))
                    .with_bound(15, 64 * 1024),
                MemoryFormula::ZERO
                    .with_all_scales_q8(MemoryFormula::bpp(48))
                    .with_bound(10, 16 * 1024),
                MemoryFormula::ZERO
                    .with_all_scales_q8(MemoryFormula::bpp(80))
                    .with_worker_scaling(0, 0, 0, MemoryFormula::bpp(16))
                    .with_bound(15, 64 * 1024),
            )
            .with_layout_deltas(
                MemoryFormula::ZERO.with_scale0_q8(MemoryFormula::bpp(15)),
                MemoryFormula::ZERO.with_scale0_q8(MemoryFormula::bpp(24)),
                MemoryFormula::ZERO.with_scale0_q8(MemoryFormula::bpp(24)),
            )
            .with_map_deltas(
                MemoryFormula::ZERO.with_scale0_q8(MemoryFormula::bpp(4)),
                MemoryFormula::ZERO,
                MemoryFormula::bpp(4),
            );

    let spec = planar_spec(256, 256);
    let q_serial = ResourceQuery::new(spec.clone()).with_max_threads(NonZeroUsize::new(1).unwrap());
    let q_par = ResourceQuery::new(spec.clone()).with_max_threads(NonZeroUsize::new(4).unwrap());
    let p_serial = PROFILE
        .plan_standard_rgb(
            OperationKind::WarmEvaluate,
            &q_serial,
            &["diffmap"],
            Some((256, 256)),
            "demo",
        )
        .unwrap();
    let p_par = PROFILE
        .plan_standard_rgb(
            OperationKind::WarmEvaluate,
            &q_par,
            &["diffmap"],
            Some((256, 256)),
            "demo",
        )
        .unwrap();
    assert!(
        p_par.eval_scratch().host().estimate_bytes().unwrap()
            > p_serial.eval_scratch().host().estimate_bytes().unwrap()
    );

    // Packed RGB8 pays unpack delta; planar F32 pays 0
    let rgb8 = FrameSpec::packed(256, 256, formats::RGB8_SRGB.clone());
    let p_rgb8 = PROFILE
        .plan_standard_rgb(
            OperationKind::WarmEvaluate,
            &ResourceQuery::new(rgb8).with_max_threads(NonZeroUsize::new(1).unwrap()),
            &["diffmap"],
            Some((256, 256)),
            "demo",
        )
        .unwrap();
    assert!(
        p_rgb8.eval_scratch().host().estimate_bytes().unwrap()
            > p_serial.eval_scratch().host().estimate_bytes().unwrap()
    );

    // Owned map allocates output; lending does not
    let p_own = PROFILE
        .plan_standard_rgb(
            OperationKind::WarmEvaluate,
            &ResourceQuery::new(spec.clone())
                .with_map("diffmap")
                .with_delivery(OutputDelivery::Owned),
            &["diffmap"],
            Some((256, 256)),
            "demo",
        )
        .unwrap();
    let p_lend = PROFILE
        .plan_standard_rgb(
            OperationKind::WarmEvaluate,
            &ResourceQuery::new(spec.clone())
                .with_map("diffmap")
                .with_delivery(OutputDelivery::Lending),
            &["diffmap"],
            Some((256, 256)),
            "demo",
        )
        .unwrap();
    assert_eq!(p_own.output().host().estimate_bytes(), Some(256 * 256 * 4));
    assert_eq!(p_lend.output().host().estimate_bytes(), Some(0));

    // Combined prepare + 4 concurrent warm evals charges retained once + 4 * scratch
    let prep = PROFILE
        .plan_standard_rgb(
            OperationKind::PrepareReference,
            &q_serial,
            &["diffmap"],
            None,
            "demo",
        )
        .unwrap();
    let c1 = ResourcePlan::combined_prepare_and_eval_host(&prep, &p_serial, 1)
        .upper_bound_bytes()
        .unwrap();
    let c4 = ResourcePlan::combined_prepare_and_eval_host(&prep, &p_serial, 4)
        .upper_bound_bytes()
        .unwrap();
    assert!(c4 > c1);

    // Zero-copy PrepareRegion returns 0 retained and 0 prepare_peak
    let reg = PixelRect::new(0, 0, 64, 64);
    let p_reg = PROFILE
        .plan_standard_rgb(
            OperationKind::PrepareRegion { region: reg },
            &q_serial,
            &["diffmap"],
            Some((256, 256)),
            "demo",
        )
        .unwrap();
    assert_eq!(p_reg.prepare_peak(), MemoryFootprint::ZERO);
    assert_eq!(p_reg.retained(), MemoryFootprint::ZERO);

    // Overflow & invalid orientation refused
    let huge = FrameSpec::packed(u32::MAX, u32::MAX, formats::RGB8_SRGB.clone());
    assert_eq!(
        PROFILE
            .plan_standard_rgb(
                OperationKind::Evaluate,
                &ResourceQuery::new(huge),
                &[],
                None,
                "demo"
            )
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::Resource
    );
    let rot = spec.with_orientation(Orientation::Rotate90);
    assert_eq!(
        PROFILE
            .plan_standard_rgb(
                OperationKind::Evaluate,
                &ResourceQuery::new(rot),
                &[],
                None,
                "demo"
            )
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );
}

#[derive(Clone)]
struct DummyNr;
struct DummyOut(f64);
static SPEC: ScoreSpec = ScoreSpec::new("nr", Direction::Higher).with_perfect(1.0);
impl Evaluation for DummyOut {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&SPEC, self.0))
    }
}
impl NoReferenceMetric for DummyNr {
    type Output = DummyOut;
    fn id(&self) -> MetricId {
        MetricId::new("nr", implementation!(1))
    }
    fn plan_image_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let px = query.reference().pixels().unwrap_or(0);
        Ok(ResourcePlan::modeled(OperationKind::Evaluate)
            .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(
                px * 12,
                px * 16,
            )))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(64))))
    }
    fn evaluate_image(&mut self, _: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<DummyOut> {
        fail(MetricError::new(ErrorKind::UnsupportedRequest))
    }
}

#[test]
fn paired_no_reference_and_free_plan_functions() {
    let spec =
        FrameSpec::packed(64, 64, formats::RGB8_SRGB.clone()).with_storage(StorageKind::Contiguous);
    let q = ResourceQuery::new(spec);
    let p_nr = plan_score_image(&DummyNr, &q).unwrap();
    assert_eq!(
        p_nr.eval_scratch().host().estimate_bytes(),
        Some(64 * 64 * 12)
    );

    let paired = PairedNoReference::new(DummyNr);
    let p_cold = plan_score(&paired, &q).unwrap();
    assert!(p_cold.eval_scratch().host().estimate_bytes().unwrap() >= 64 * 64 * 12);
    let p_prep = plan_prepare(&paired, &q).unwrap();
    assert_eq!(p_prep.retained().host().estimate_bytes(), Some(64));
}

#[test]
fn unknown_amount_never_pretends_to_be_zero() {
    assert_eq!(MemoryAmount::Unknown.estimate_bytes(), None);
    assert_eq!(MemoryAmount::Unknown.upper_bound_bytes(), None);
    assert!(
        MemoryAmount::Unknown
            .saturating_add(MemoryAmount::exact(10))
            .is_unknown()
    );
    assert_eq!(MemoryAmount::Unknown.saturating_mul(0), MemoryAmount::ZERO);
    let plan = ResourcePlan::unknown(OperationKind::Evaluate);
    assert!(plan.total_host_bytes_for_concurrency(1).is_unknown());
    assert!(plan.total_device_bytes_for_concurrency(1).is_unknown());
}

#[test]
fn worker_limits_and_dedicated_cold_eval_formula() {
    let layout = ScaleLayout::new(4, 0, 0, 16);
    // Parallel worker scaling activates only at >= 36_864 px (192x192) and caps at 256 KiB.
    let f = MemoryFormula::ZERO
        .with_linear(256, 0)
        .with_worker_scaling(0, 256, 0, 0)
        .with_worker_limits(36_864, 256 * 1024);

    // Below threshold (64x64 = 4096 px): 8 threads equals 1 thread.
    assert_eq!(
        f.eval_bytes(layout, 64, 64, 8),
        f.eval_bytes(layout, 64, 64, 1)
    );
    // Above threshold (256x256 = 65536 px): 4 threads adds 3 * 256 * 256 = 196_608 (< 256 KiB).
    let base_256 = f.eval_bytes(layout, 256, 256, 1).unwrap();
    let par4_256 = f.eval_bytes(layout, 256, 256, 4).unwrap();
    assert_eq!(par4_256 - base_256, 3 * 256 * 256);
    // Large thread count hits the 256 KiB worker cap cleanly.
    let par16_256 = f.eval_bytes(layout, 256, 256, 16).unwrap();
    assert_eq!(par16_256 - base_256, 256 * 1024);

    // Dedicated cold_eval formula overrides warm-combined estimate for score-only Evaluate,
    // while map requests fall back to the warm path.
    let prof = MetricCostProfile::new(layout, (8, 8))
        .with_host_formulas(
            MemoryFormula::ZERO.with_all_scales_q8(MemoryFormula::bpp(40)),
            MemoryFormula::ZERO.with_all_scales_q8(MemoryFormula::bpp(32)),
            MemoryFormula::ZERO.with_linear(512, 0),
        )
        .with_cold_eval(
            MemoryFormula::ZERO.with_linear(1024, 0),
            MemoryFormula::ZERO,
            10,
        )
        .with_map_deltas(
            MemoryFormula::ZERO.with_scale0_q8(MemoryFormula::bpp(4)),
            MemoryFormula::ZERO,
            MemoryFormula::bpp(4),
        );
    let spec = FrameSpec::packed(512, 512, formats::RGB8_SRGB.clone());
    let cold_score = prof
        .plan_standard_rgb(
            OperationKind::Evaluate,
            &ResourceQuery::new(spec.clone()),
            &["diffmap"],
            None,
            "demo",
        )
        .unwrap();
    let cold_map = prof
        .plan_standard_rgb(
            OperationKind::Evaluate,
            &ResourceQuery::new(spec).with_map("diffmap"),
            &["diffmap"],
            None,
            "demo",
        )
        .unwrap();
    assert_eq!(
        cold_score.eval_scratch().host().estimate_bytes(),
        Some(512 * 1024)
    );
    assert!(
        cold_map.eval_scratch().host().estimate_bytes().unwrap()
            > cold_score.eval_scratch().host().estimate_bytes().unwrap() * 10
    );
}
