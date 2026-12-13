use core::num::NonZeroUsize;
use zenpsy_api::zenpixels::{Orientation, PixelRect, PixelView, formats};
use zenpsy_api::*;

static SCORE_SPEC: ScoreSpec = ScoreSpec::new("demo", Direction::Lower).with_perfect(0.0);
static MAP_SPEC: ScoreSpec = ScoreSpec::new("diffmap", Direction::Lower).with_perfect(0.0);

#[derive(Clone, Default)]
struct MinimalLegacyMetric;

struct MinimalOut;
impl Evaluation for MinimalOut {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&SCORE_SPEC, 0.0))
    }
}

impl Metric for MinimalLegacyMetric {
    type Output = MinimalOut;
    fn id(&self) -> MetricId {
        MetricId::new("legacy", implementation!(1))
    }
    fn evaluate(
        &mut self,
        _r: &FrameView<'_>,
        _c: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        Ok(MinimalOut)
    }
}

#[derive(Clone, Default)]
struct PlannedMetric;

struct PlannedRef {
    width: u32,
    height: u32,
}

struct PlannedRegion {
    width: u32,
    height: u32,
}

struct PlannedSession {
    width: u32,
    height: u32,
}

fn px_bytes(w: u32, h: u32, bpp: u64) -> MetricResult<u64> {
    u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|n| n.checked_mul(bpp))
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))
}

fn check_map(query: &ResourceQuery<'_>) -> MetricResult<bool> {
    match query.map_request() {
        MapRequest::None => Ok(false),
        MapRequest::Native | MapRequest::Named("diffmap") => Ok(true),
        MapRequest::Named(_) => fail(MetricError::new(ErrorKind::NoMap)),
        _ => fail(MetricError::new(ErrorKind::UnsupportedRequest)),
    }
}

impl Metric for PlannedMetric {
    type Output = MinimalOut;
    fn id(&self) -> MetricId {
        MetricId::new("planned", implementation!(1))
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&SCORE_SPEC)
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&MAP_SPEC)
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        Some((8, 8))
    }
    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (w, h) = query.reference().size();
        if w < 8 || h < 8 {
            return fail(MetricError::new(ErrorKind::TooSmall));
        }
        let want_map = check_map(query)?;
        let unpack = if query.reference().is_linear_srgb_f32_planar()
            && query.reference().storage() != StorageKind::Banded
        {
            0
        } else {
            px_bytes(w, h, 12)?
        };
        let work = px_bytes(w, h, if want_map { 44 } else { 32 })?.saturating_add(unpack);
        let out = if want_map && query.delivery() == OutputDelivery::Owned {
            px_bytes(w, h, 4)?
        } else {
            0
        };
        Ok(ResourcePlan::cpu(OperationKind::Evaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(
                work,
                work.saturating_add(4096),
            )))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out)))
            .with_wall_ms(10)
            .with_cpu_ms(10)
            .with_threading(ThreadingInformation::parallel(4))
            .with_concurrency(query.concurrency().get().min(u32::MAX as usize) as u32))
    }
    fn evaluate(
        &mut self,
        _r: &FrameView<'_>,
        _c: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        Ok(MinimalOut)
    }
}

impl PrepareReference for PlannedMetric {
    type Prepared = PlannedRef;
    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (w, h) = query.reference().size();
        if w < 8 || h < 8 {
            return fail(MetricError::new(ErrorKind::TooSmall));
        }
        let retained = px_bytes(w, h, 24)?;
        let prep_peak = retained.saturating_add(px_bytes(w, h, 12)?);
        Ok(ResourcePlan::cpu(OperationKind::PrepareReference)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::bounded(
                prep_peak,
                prep_peak.saturating_add(4096),
            )))
            .with_retained(MemoryFootprint::host_only(MemoryAmount::bounded(
                retained,
                retained.saturating_add(1024),
            ))))
    }
    fn warm_reference(&self, r: &FrameView<'_>, _o: EvalOpts<'_>) -> MetricResult<Self::Prepared> {
        let (width, height) = r.size();
        Ok(PlannedRef { width, height })
    }
}

impl WarmReference for PlannedRef {
    type Output = MinimalOut;
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let want_map = check_map(query)?;
        let scratch = px_bytes(self.width, self.height, if want_map { 28 } else { 16 })?;
        let out = if want_map && query.delivery() == OutputDelivery::Owned {
            px_bytes(self.width, self.height, 4)?
        } else {
            0
        };
        Ok(ResourcePlan::cpu(OperationKind::WarmEvaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(
                scratch,
                scratch.saturating_add(4096),
            )))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out)))
            .with_concurrency(query.concurrency().get().min(u32::MAX as usize) as u32))
    }
    fn evaluate(&mut self, _c: &FrameView<'_>, _o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        Ok(MinimalOut)
    }
}

impl PrepareRegion for PlannedRef {
    type Region<'a> = PlannedRegion;
    fn plan_region(
        &self,
        region: PixelRect,
        _query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        if region.width < 8 || region.height < 8 {
            return fail(MetricError::new(ErrorKind::TooSmall));
        }
        // Borrowing parent zero-copy -> retained == 0!
        Ok(ResourcePlan::cpu(OperationKind::PrepareRegion { region })
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::zero())
            .with_retained(MemoryFootprint::zero()))
    }
    fn warm_region<'a>(&'a self, r: PixelRect, _o: EvalOpts<'_>) -> MetricResult<Self::Region<'a>> {
        Ok(PlannedRegion {
            width: r.width,
            height: r.height,
        })
    }
}

impl WarmReference for PlannedRegion {
    type Output = MinimalOut;
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let want_map = check_map(query)?;
        let scratch = px_bytes(self.width, self.height, if want_map { 28 } else { 16 })?;
        Ok(ResourcePlan::cpu(OperationKind::WarmEvaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::exact(scratch))))
    }
    fn evaluate(&mut self, _c: &FrameView<'_>, _o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        Ok(MinimalOut)
    }
}

impl PreparePatchSession for PlannedRef {
    type Session<'a> = PlannedSession;
    fn plan_patch_session(&self, _query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let ret = px_bytes(self.width, self.height, 24)?;
        Ok(ResourcePlan::cpu(OperationKind::PreparePatchSession)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::exact(ret + 4096)))
            .with_retained(MemoryFootprint::host_only(MemoryAmount::exact(ret))))
    }
    fn warm_patch_session<'a>(
        &'a self,
        _b: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        Ok(PlannedSession {
            width: self.width,
            height: self.height,
        })
    }
}

impl PatchSession for PlannedSession {
    type Output = MinimalOut;
    fn plan_patch(
        &self,
        region: PixelRect,
        _query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        let scratch = px_bytes(region.width, region.height, 32)?;
        Ok(ResourcePlan::cpu(OperationKind::PatchProbe { region })
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::exact(scratch))))
    }
    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        consumer(&EvaluationRef::new(&MinimalOut))
    }
    fn reset_candidate(
        &mut self,
        _baseline: &FrameView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        Ok(MinimalOut)
    }
    fn probe_patch(
        &mut self,
        _region: PixelRect,
        _patch: &FrameView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let _ = (self.width, self.height);
        Ok(MinimalOut)
    }
    fn apply_patch(
        &mut self,
        _region: PixelRect,
        _patch: &FrameView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        Ok(MinimalOut)
    }
}

#[test]
fn legacy_metric_defaults_to_unknown_without_breaking_0_1_contract() {
    let spec = FrameSpec::packed(32, 32, formats::RGB8_SRGB.clone());
    let plan = plan_score(&MinimalLegacyMetric, &ResourceQuery::new(spec)).unwrap();
    assert_eq!(plan.operation(), OperationKind::Evaluate);
    assert!(plan.operation_peak().is_unknown());
    assert_eq!(plan.bound_scope(), BoundScope::None);
    assert_eq!(plan.fits_host_budget(u64::MAX), BudgetCheck::Unknown);
}

#[test]
fn checked_planning_refuses_bad_geometry_orientation_and_limits_pre_alloc() {
    let bad_zero = ResourceQuery::new(FrameSpec::packed(0, 16, formats::RGB8_SRGB.clone()));
    assert_eq!(
        plan_score(&PlannedMetric, &bad_zero)
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::InvalidInput
    );

    let bad_orient = ResourceQuery::new(
        FrameSpec::packed(32, 32, formats::RGB8_SRGB.clone())
            .with_orientation(Orientation::Rotate90),
    );
    assert_eq!(
        plan_score(&PlannedMetric, &bad_orient)
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );

    let bad_dims = ResourceQuery::new(FrameSpec::packed(32, 32, formats::RGB8_SRGB.clone()))
        .with_candidate(FrameSpec::packed(16, 32, formats::RGB8_SRGB.clone()));
    assert_eq!(
        plan_score(&PlannedMetric, &bad_dims)
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::DimensionMismatch
    );

    let over_cap = ResourceQuery::new(FrameSpec::packed(32, 32, formats::RGB8_SRGB.clone()))
        .with_max_pixels(100);
    assert_eq!(
        plan_score(&PlannedMetric, &over_cap)
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::Resource
    );

    let bad_map =
        ResourceQuery::new(FrameSpec::packed(32, 32, formats::RGB8_SRGB.clone())).with_map("bogus");
    assert_eq!(
        plan_score(&PlannedMetric, &bad_map)
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::NoMap
    );
}

#[test]
fn typed_and_erased_planning_agree_across_prepare_warm_region_and_patch() {
    let buf = vec![0u8; 32 * 32 * 3];
    let frame = FrameView::Packed(PixelView::new(&buf, 32, 32, 96, &formats::RGB8_SRGB).unwrap());
    let spec = FrameSpec::from_frame(&frame);
    let q_score = ResourceQuery::new(spec.clone());
    let q_map_owned = ResourceQuery::new(spec.clone()).with_map("diffmap");
    let q_map_lend = ResourceQuery::new(spec.clone())
        .with_map("diffmap")
        .with_lending();
    let q_conc = ResourceQuery::new(spec.clone()).with_concurrency(NonZeroUsize::new(4).unwrap());

    let typed_prep = plan_prepare(&PlannedMetric, &q_score).unwrap();
    let typed_ref = prepare_reference(&PlannedMetric, &frame, EvalOpts::new()).unwrap();
    let typed_eval_owned = typed_ref.plan_score(&q_map_owned).unwrap();
    let typed_eval_lend = typed_ref.plan_score(&q_map_lend).unwrap();
    assert!(typed_eval_lend.output().host().is_exact_zero());
    assert_eq!(
        typed_eval_owned.output().host().estimate_bytes(),
        Some(32 * 32 * 4)
    );
    assert!(typed_eval_owned.retained().host().is_exact_zero());

    let rect = PixelRect::new(0, 0, 16, 16);
    let typed_reg_prep = typed_ref.plan_region(rect, &q_score).unwrap();
    let typed_reg = typed_ref.prepare_region(rect, EvalOpts::new()).unwrap();
    let typed_reg_eval = typed_reg
        .plan_score(&ResourceQuery::new(typed_reg.bound_frame_spec()))
        .unwrap();

    let typed_sess_prep = typed_ref.plan_patch_session(&q_score).unwrap();
    let typed_sess = typed_ref
        .prepare_patch_session(&frame, EvalOpts::new())
        .unwrap();
    let patch_q = ResourceQuery::new(FrameSpec::packed(16, 16, formats::RGB8_SRGB.clone()));
    let typed_patch = typed_sess.plan_patch(rect, &patch_q).unwrap();

    // Erased path behind Box<dyn DynPrepareReference>
    let erased: Box<dyn DynPrepareReference> = Box::new(
        Erased::new(PlannedMetric)
            .enable_sync()
            .enable_region()
            .enable_patch(),
    );
    assert_eq!(
        plan_score(&*erased, &q_conc).unwrap(),
        plan_score(&PlannedMetric, &q_conc).unwrap()
    );
    assert_eq!(erased.plan_prepare_erased(&q_score).unwrap(), typed_prep);

    let erased_ref = erased
        .warm_reference_erased(&frame, EvalOpts::new())
        .unwrap();
    assert_eq!(
        erased_ref.plan_eval(&q_map_owned).unwrap(),
        typed_eval_owned
    );
    assert_eq!(erased_ref.plan_eval(&q_map_lend).unwrap(), typed_eval_lend);
    assert_eq!(
        erased_ref
            .plan_region_erased(rect, &q_score)
            .unwrap()
            .unwrap(),
        typed_reg_prep
    );
    let erased_reg = erased_ref
        .warm_region_erased(rect, EvalOpts::new())
        .unwrap()
        .unwrap();
    assert_eq!(
        erased_reg
            .plan_eval(&ResourceQuery::new(typed_reg.bound_frame_spec()))
            .unwrap(),
        typed_reg_eval
    );
    assert_eq!(
        erased_ref
            .plan_patch_session_erased(&q_score)
            .unwrap()
            .unwrap(),
        typed_sess_prep
    );
    let erased_sess = erased_ref
        .warm_patch_session_erased(&frame, EvalOpts::new())
        .unwrap()
        .unwrap();
    assert_eq!(erased_sess.plan_patch(rect, &patch_q).unwrap(), typed_patch);

    // Combine helpers charge parent cache once
    let warm_c4 = ResourcePlan::combine_warm(&typed_prep, &typed_eval_lend, 4);
    assert_eq!(
        warm_c4.host().estimate_bytes(),
        Some(
            typed_prep.retained().host().estimate_bytes().unwrap()
                + 4 * typed_eval_lend
                    .eval_scratch()
                    .host()
                    .estimate_bytes()
                    .unwrap()
        )
    );
}
