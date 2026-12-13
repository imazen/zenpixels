//! Integration tests for `zenpsy_testkit::resource` and `zenpsy_testkit::calibration`.
//!
//! Covers:
//! - Full conformance checks on a modeled metric (`Metric`, `PrepareReference`,
//!   `WarmReference`, `PrepareRegion`, `PreparePatchSession`, `PatchSession`,
//!   `Erased`).
//! - Negative fault-injection fixtures verifying that double-counted caches,
//!   inverted `prepare_peak < retained`, CPU VRAM errors, and invalid queries
//!   are rejected.
//! - Conservative bound validation (including deliberate misses, unknown bounds,
//!   and probe-unavailable observations).
//! - Concurrent scratch scaling and `release_scratch` cleanup.
//! - Orchestrator admission boundaries (`run_all` eager input materialization
//!   and `BoxBudget`-style empty-box overflow exceptions).
//! - `zenpsy-cal-v1` JSONL replay, schema checks, `/proc/self/status` parsing,
//!   offline train/holdout model fitting, and `ExternalRunner` subprocess I/O.

use std::sync::atomic::{AtomicU64, Ordering};

use zenpixels::{Orientation, PixelRect, PlaneFormat, PlaneRole, PlaneView, SampleType, formats};
use zenpsy_api::{
    BoundScope, BudgetCheck, ComputeEnvironment, Direction, ErrorKind, EvalOpts, Evaluation,
    EvaluationRef, FrameSpec, FrameView, MapGrid, MapRequest, MapView, MemoryAmount,
    MemoryFootprint, Metric, MetricError, MetricId, MetricResult, OperationKind, OutputDelivery,
    PatchSession, PreparePatchSession, PrepareReference, PrepareRegion, ResourcePlan,
    ResourceQuery, Score, ScoreSpec, StorageKind, ThreadingInformation, WarmReference, fail,
    implementation,
};
use zenpsy_testkit::calibration::{
    CALIBRATION_SCHEMA_VERSION, CalibrationError, CalibrationPanel, CalibrationPhase,
    CalibrationSample, CaptureConfig, ExternalRunRequest, ExternalRunner, HardwareSnapshot,
    InputSnapshot, MemoryAxis, MemoryProbe, ObservationLimits, OperationSnapshot, PhaseMeasurement,
    PhaseObservations, ReportedPlanSnapshot, RetainedMeasurement, RunnerIdentity, SampleStatus,
    measure_cold_sample, measure_prepared_concurrent_sample, measure_prepared_sample,
    parse_proc_status_memory,
};
use zenpsy_testkit::resource::orchestrator::{
    AdmissionDecision, BoxAdmissionPolicy, EagerBatchAccounting, InFlightUsage,
};
use zenpsy_testkit::{
    MetricProfile, assert_conformance, check_erased_resource_plan, check_patch_resource_plan,
    check_prepared_resource_plan, check_region_resource_plan, check_resource_plan, fixtures,
};

static SCORE_SPEC: ScoreSpec = ScoreSpec::new("mad", Direction::Lower).with_perfect(0.0);
static MAP_SPEC: ScoreSpec = ScoreSpec::new("diffmap", Direction::Lower).with_perfect(0.0);

#[derive(Clone, Debug, Default)]
struct ModeledMetric {
    /// Deliberately break retained accounting on warm eval for negative test.
    bug_double_charge_retained: bool,
    /// Deliberately emit inverted prepare_peak < retained for negative test.
    bug_invert_prepare_peak: bool,
    /// Deliberately claim non-zero VRAM on CPU plan for negative test.
    bug_cpu_claims_vram: bool,
}

struct ModeledOutput {
    value: f64,
    map_w: u32,
    map_h: u32,
    map_values: Option<Vec<f32>>,
}

impl Evaluation for ModeledOutput {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&SCORE_SPEC, self.value))
    }

    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        self.map_values.iter().map(|vals| {
            let grid = MapGrid::new(self.map_w, self.map_h).expect("valid map grid");
            let plane = PlaneView::from_samples(
                vals,
                self.map_w,
                self.map_h,
                PlaneFormat::new(PlaneRole::Y, SampleType::F32),
            )
            .expect("valid map plane");
            MapView::new(&MAP_SPEC, plane, grid)
        })
    }
}

struct ModeledPrepared {
    spec: FrameSpec,
    retained_bytes: Vec<u8>,
    lazy_scratch: Vec<u8>,
    bug_double_charge_retained: bool,
}

struct ModeledRegion<'a> {
    parent: &'a ModeledPrepared,
    rect: PixelRect,
}

struct ModeledPatchSession<'a> {
    parent: &'a ModeledPrepared,
    state: Vec<u8>,
}

fn validate_query(spec: &FrameSpec, q: &ResourceQuery<'_>) -> MetricResult<u64> {
    let (w, h) = spec.size();
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput));
    }
    if spec.orientation() != Orientation::Identity {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    }
    if let Some(cand) = q.candidate() {
        if cand.size() != spec.size() {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        if cand.orientation() != Orientation::Identity {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        }
    }
    let pixels = spec
        .pixels()
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource)))?;
    if let Some(cap) = q.max_pixels()
        && pixels > cap
    {
        return fail(MetricError::new(ErrorKind::Resource));
    }
    match q.map_request() {
        MapRequest::None | MapRequest::Native | MapRequest::Named("diffmap") => {}
        MapRequest::Named("") => return fail(MetricError::new(ErrorKind::InvalidConfig)),
        MapRequest::Named(_) => return fail(MetricError::new(ErrorKind::NoMap)),
        _ => return fail(MetricError::new(ErrorKind::UnsupportedRequest)),
    }
    if w > 65_536 || h > 65_536 {
        return fail(MetricError::new(ErrorKind::Resource));
    }
    Ok(pixels)
}

fn unpack_bytes(spec: &FrameSpec, pixels: u64) -> u64 {
    if spec.is_linear_srgb_f32_planar() && spec.storage() != StorageKind::Banded {
        0
    } else {
        pixels.saturating_mul(12)
    }
}

fn make_output_bytes(pixels: u64, q: &ResourceQuery<'_>) -> u64 {
    if q.diagnostics() && q.delivery() == OutputDelivery::Owned {
        pixels.saturating_mul(4)
    } else {
        0
    }
}

impl Metric for ModeledMetric {
    type Output = ModeledOutput;

    fn id(&self) -> MetricId {
        MetricId::new("modeled_test", implementation!(1))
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

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (w, h) = reference.size();
        if (w, h) != candidate.size() {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let pixels = u64::from(w) * u64::from(h);
        let want_map = match opts.map_request() {
            MapRequest::None => false,
            MapRequest::Native | MapRequest::Named("diffmap") => true,
            MapRequest::Named("") => return fail(MetricError::new(ErrorKind::InvalidConfig)),
            MapRequest::Named(_) => return fail(MetricError::new(ErrorKind::NoMap)),
            _ => return fail(MetricError::new(ErrorKind::UnsupportedRequest)),
        };
        Ok(ModeledOutput {
            value: 0.0,
            map_w: w,
            map_h: h,
            map_values: want_map.then(|| vec![0.0f32; pixels as usize]),
        })
    }

    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let pixels = validate_query(query.reference(), query)?;
        let unpack = unpack_bytes(query.reference(), pixels)
            .saturating_add(unpack_bytes(query.effective_candidate(), pixels));
        let map_scratch = if query.diagnostics() {
            pixels.saturating_mul(4)
        } else {
            0
        };
        let scratch = pixels
            .saturating_mul(24)
            .saturating_add(unpack)
            .saturating_add(map_scratch);
        let out = make_output_bytes(pixels, query);
        let mut plan = ResourcePlan::cpu(OperationKind::Evaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(
                scratch,
                scratch.saturating_add(4096),
            )))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out)))
            .with_wall_ms((pixels / 50_000).max(1))
            .with_cpu_ms((pixels / 50_000).max(1))
            .with_threading(ThreadingInformation::parallel(4))
            .with_concurrency(query.concurrency().get().min(u32::MAX as usize) as u32);
        if self.bug_cpu_claims_vram {
            plan =
                plan.with_eval_scratch(plan.eval_scratch().with_device(MemoryAmount::exact(1024)));
        }
        Ok(plan)
    }
}

impl PrepareReference for ModeledMetric {
    type Prepared = ModeledPrepared;

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        let spec = FrameSpec::from_frame(reference);
        let pixels = spec.pixels().unwrap_or(0);
        Ok(ModeledPrepared {
            spec,
            retained_bytes: vec![0u8; (pixels * 16) as usize],
            lazy_scratch: Vec::new(),
            bug_double_charge_retained: self.bug_double_charge_retained,
        })
    }

    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let pixels = validate_query(query.reference(), query)?;
        let retained = pixels.saturating_mul(16);
        let prep_peak = retained
            .saturating_add(pixels.saturating_mul(8))
            .saturating_add(unpack_bytes(query.reference(), pixels));
        let (pp, ret) = if self.bug_invert_prepare_peak {
            (retained.saturating_sub(1), retained)
        } else {
            (prep_peak, retained)
        };
        Ok(ResourcePlan::cpu(OperationKind::PrepareReference)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::bounded(
                pp,
                pp.saturating_add(4096),
            )))
            .with_retained(MemoryFootprint::host_only(MemoryAmount::bounded(
                ret,
                ret.saturating_add(1024),
            )))
            .with_wall_ms((pixels / 80_000).max(1))
            .with_cpu_ms((pixels / 80_000).max(1))
            .with_threading(ThreadingInformation::SERIAL))
    }
}

impl WarmReference for ModeledPrepared {
    type Output = ModeledOutput;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn evaluate_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (w, h) = self.spec.size();
        if candidate.size() != (w, h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let pixels = u64::from(w) * u64::from(h);
        let want_map = match opts.map_request() {
            MapRequest::None => false,
            MapRequest::Native | MapRequest::Named("diffmap") => true,
            MapRequest::Named("") => return fail(MetricError::new(ErrorKind::InvalidConfig)),
            MapRequest::Named(_) => return fail(MetricError::new(ErrorKind::NoMap)),
            _ => return fail(MetricError::new(ErrorKind::UnsupportedRequest)),
        };
        let _scratch = vec![0u8; (pixels * 12) as usize];
        Ok(ModeledOutput {
            value: 0.25,
            map_w: w,
            map_h: h,
            map_values: want_map.then(|| vec![0.0f32; pixels as usize]),
        })
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let pixels = self.spec.pixels().unwrap_or(0) as usize;
        self.lazy_scratch.resize(pixels * 4, 0);
        self.evaluate_shared(candidate, opts)
    }

    fn release_scratch(&mut self) {
        self.lazy_scratch = Vec::new();
    }

    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let pixels = validate_query(&self.spec, query)?;
        let map_scratch = if query.diagnostics() {
            pixels.saturating_mul(4)
        } else {
            0
        };
        let scratch = pixels
            .saturating_mul(16)
            .saturating_add(unpack_bytes(query.effective_candidate(), pixels))
            .saturating_add(map_scratch);
        let out = make_output_bytes(pixels, query);
        let (prep_peak, retained) = if self.bug_double_charge_retained {
            let r =
                MemoryFootprint::host_only(MemoryAmount::exact(self.retained_bytes.len() as u64));
            (r, r)
        } else {
            (MemoryFootprint::zero(), MemoryFootprint::zero())
        };
        Ok(ResourcePlan::cpu(OperationKind::WarmEvaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(prep_peak)
            .with_retained(retained)
            .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(
                scratch,
                scratch.saturating_add(4096),
            )))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out)))
            .with_wall_ms((pixels / 100_000).max(1))
            .with_cpu_ms((pixels / 100_000).max(1))
            .with_threading(ThreadingInformation::parallel(4))
            .with_concurrency(query.concurrency().get().min(u32::MAX as usize) as u32))
    }
}

impl PrepareRegion for ModeledPrepared {
    type Region<'a>
        = ModeledRegion<'a>
    where
        Self: 'a;

    fn warm_region<'a>(
        &'a self,
        region: PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        opts.checkpoint()?;
        let (w, h) = self.spec.size();
        if region.width == 0
            || region.height == 0
            || region.x.saturating_add(region.width) > w
            || region.y.saturating_add(region.height) > h
        {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        Ok(ModeledRegion {
            parent: self,
            rect: region,
        })
    }

    fn plan_region(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        let (w, h) = self.spec.size();
        if region.width == 0
            || region.height == 0
            || region.x.saturating_add(region.width) > w
            || region.y.saturating_add(region.height) > h
        {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let _ = validate_query(
            &self.spec.clone().with_size(region.width, region.height),
            query,
        )?;
        // Zero-copy region borrowing parent reference reports retained == 0.
        Ok(ResourcePlan::cpu(OperationKind::PrepareRegion { region })
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::zero())
            .with_retained(MemoryFootprint::zero())
            .with_threading(ThreadingInformation::SERIAL))
    }
}

impl WarmReference for ModeledRegion<'_> {
    type Output = ModeledOutput;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        if candidate.size() != (self.rect.width, self.rect.height) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        Ok(ModeledOutput {
            value: 0.25,
            map_w: self.rect.width,
            map_h: self.rect.height,
            map_values: None,
        })
    }

    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let reg_spec = self
            .parent
            .spec
            .clone()
            .with_size(self.rect.width, self.rect.height);
        let pixels = validate_query(&reg_spec, query)?;
        let scratch = pixels.saturating_mul(16);
        Ok(
            ResourcePlan::cpu(OperationKind::WarmRegionEvaluate { region: self.rect })
                .with_bound_scope(BoundScope::MetricOwned)
                .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(
                    scratch,
                    scratch.saturating_add(2048),
                )))
                .with_output(MemoryFootprint::host_only(MemoryAmount::exact(
                    make_output_bytes(pixels, query),
                )))
                .with_threading(ThreadingInformation::SERIAL),
        )
    }
}

impl PreparePatchSession for ModeledPrepared {
    type Session<'a>
        = ModeledPatchSession<'a>
    where
        Self: 'a;

    fn warm_patch_session<'a>(
        &'a self,
        initial: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        opts.checkpoint()?;
        if initial.size() != self.spec.size() {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let pixels = self.spec.pixels().unwrap_or(0) as usize;
        Ok(ModeledPatchSession {
            parent: self,
            state: vec![0u8; pixels * 16],
        })
    }

    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let pixels = validate_query(&self.spec, query)?;
        let retained = pixels.saturating_mul(16);
        Ok(ResourcePlan::cpu(OperationKind::PreparePatchSession)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::bounded(
                retained.saturating_add(pixels.saturating_mul(4)),
                retained
                    .saturating_add(pixels.saturating_mul(4))
                    .saturating_add(4096),
            )))
            .with_retained(MemoryFootprint::host_only(MemoryAmount::bounded(
                retained,
                retained.saturating_add(1024),
            )))
            .with_threading(ThreadingInformation::SERIAL))
    }
}

impl PatchSession for ModeledPatchSession<'_> {
    type Output = ModeledOutput;

    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let (w, h) = self.parent.spec.size();
        let out = ModeledOutput {
            value: 0.1,
            map_w: w,
            map_h: h,
            map_values: None,
        };
        consumer(&EvaluationRef::new(&out))
    }

    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (w, h) = self.parent.spec.size();
        if baseline.size() != (w, h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        Ok(ModeledOutput {
            value: 0.1,
            map_w: w,
            map_h: h,
            map_values: None,
        })
    }

    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        if patch.size() != (region.width, region.height) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let _ = self.state.len();
        let (w, h) = self.parent.spec.size();
        Ok(ModeledOutput {
            value: 0.1,
            map_w: w,
            map_h: h,
            map_values: None,
        })
    }

    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.probe_patch(region, patch, opts)
    }

    fn plan_patch(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        let (w, h) = self.parent.spec.size();
        if region.width == 0
            || region.height == 0
            || region.x.saturating_add(region.width) > w
            || region.y.saturating_add(region.height) > h
        {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        if query.reference().size() != (region.width, region.height) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let patch_pixels = u64::from(region.width) * u64::from(region.height);
        let scratch = patch_pixels.saturating_mul(12);
        Ok(ResourcePlan::cpu(OperationKind::PatchProbe { region })
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(
                scratch,
                scratch.saturating_add(2048),
            )))
            .with_output(MemoryFootprint::zero())
            .with_threading(ThreadingInformation::SERIAL))
    }
}

fn modeled_profile() -> MetricProfile {
    MetricProfile::new()
        .with_min_size((8, 8))
        .with_sample_size((32, 24))
        .with_primary_map(Some("diffmap"))
        .with_scalar_keys(&["mad"])
        .with_max_threads(Some(true))
}

#[test]
fn conformance_suite_passes_modeled_metric() {
    let metric = ModeledMetric::default();
    let profile = modeled_profile();
    assert_conformance(check_resource_plan(&metric, &profile));
    assert_conformance(check_prepared_resource_plan(&metric, &profile));
    assert_conformance(check_region_resource_plan(&metric, &profile));
    assert_conformance(check_patch_resource_plan(&metric, &profile));
    assert_conformance(check_erased_resource_plan(metric, &profile));
}

#[test]
fn conformance_suite_catches_faulty_plans() {
    let profile = modeled_profile();

    // 1. Double-charged retained cache on warm eval must fail
    let m_dup = ModeledMetric {
        bug_double_charge_retained: true,
        ..Default::default()
    };
    let err = check_prepared_resource_plan(&m_dup, &profile).unwrap_err();
    assert!(
        err.detail.contains("re-charged retained"),
        "unexpected error: {err}"
    );

    // 2. Inverted prepare_peak < retained must fail
    let m_inv = ModeledMetric {
        bug_invert_prepare_peak: true,
        ..Default::default()
    };
    let err = check_prepared_resource_plan(&m_inv, &profile).unwrap_err();
    assert!(
        err.detail.contains("prepare_peak"),
        "unexpected error: {err}"
    );

    // 3. CPU plan reporting non-zero VRAM must fail
    let m_vram = ModeledMetric {
        bug_cpu_claims_vram: true,
        ..Default::default()
    };
    let err = check_resource_plan(&m_vram, &profile).unwrap_err();
    assert!(
        err.detail.contains("device memory"),
        "unexpected error: {err}"
    );
}

#[test]
fn orchestrator_eager_batch_and_empty_box_admission() {
    // Model `run_all` eagerly collecting 10 queued 64x64 RGB8 inputs alongside
    // 1 prepared reference + 4 concurrent warm evaluators.
    let spec = FrameSpec::packed(64, 64, formats::RGB8_SRGB.clone());
    let queued = vec![spec; 10];
    let prep = ResourcePlan::cpu(OperationKind::PrepareReference)
        .with_bound_scope(BoundScope::MetricOwned)
        .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::bounded(
            120_000, 150_000,
        )))
        .with_retained(MemoryFootprint::host_only(MemoryAmount::bounded(
            80_000, 90_000,
        )));
    let eval = ResourcePlan::cpu(OperationKind::WarmEvaluate)
        .with_bound_scope(BoundScope::MetricOwned)
        .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(
            40_000, 50_000,
        )))
        .with_output(MemoryFootprint::zero());

    let acct = EagerBatchAccounting::compute(&queued, &prep, &eval, 4).unwrap();
    // 10 * 64 * 64 * 3 = 122_880 queued input bytes
    assert_eq!(acct.queued_inputs_host_bytes, 122_880);
    // Metric peak (C=4): retained once (80k / 90k) + 4 * (40k / 50k) = 240k est / 290k bound
    assert_eq!(
        acct.metric_session_peak.host().estimate_bytes(),
        Some(240_000)
    );
    assert_eq!(
        acct.metric_session_peak.host().upper_bound_bytes(),
        Some(290_000)
    );
    // Combined adds queued inputs once: 362_880 est / 412_880 bound
    assert_eq!(acct.combined_peak.host().estimate_bytes(), Some(362_880));
    assert_eq!(acct.combined_peak.host().upper_bound_bytes(), Some(412_880));
    assert_eq!(acct.check_host_budget(500_000), BudgetCheck::FitsBound);
    assert_eq!(acct.check_host_budget(400_000), BudgetCheck::ExceedsBound);
    assert_eq!(
        acct.check_host_budget(300_000),
        BudgetCheck::ExceedsEstimate
    );

    // Empty-box admission policy (models BoxBudget::can_admit):
    let policy = BoxAdmissionPolicy {
        host_budget_bytes: 200_000,
        device_budget_bytes: None,
        cores: 4,
        allow_empty_box_overflow: true,
        require_conservative_bounds: true,
    };
    let big_job = ResourcePlan::cpu(OperationKind::Evaluate)
        .with_bound_scope(BoundScope::MetricOwned)
        .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(
            260_000, 300_000,
        )));

    // Empty box admits single oversized job so queues never deadlock:
    assert_eq!(
        policy.evaluate(InFlightUsage::default(), &big_job, 0, 2),
        AdmissionDecision::AdmitEmptyBoxOverflow
    );
    // Once that oversized job is running, a second small job MUST defer:
    let running = InFlightUsage {
        jobs: 1,
        host_bytes: 300_000,
        device_bytes: 0,
        threads: 2,
    };
    assert_eq!(
        policy.evaluate(running, &eval, 0, 1),
        AdmissionDecision::Defer
    );

    // With empty-box exception disabled, the oversized job is hard-refused:
    let strict = BoxAdmissionPolicy {
        allow_empty_box_overflow: false,
        ..policy
    };
    assert_eq!(
        strict.evaluate(InFlightUsage::default(), &big_job, 0, 1),
        AdmissionDecision::HardRefused
    );
    // Unknown plan under conservative-only + no empty-box is hard-refused:
    let unknown = ResourcePlan::unknown(OperationKind::Evaluate);
    assert_eq!(
        strict.evaluate(InFlightUsage::default(), &unknown, 0, 1),
        AdmissionDecision::HardRefused
    );
}

struct MockCountingProbe {
    live: AtomicU64,
    peak: AtomicU64,
}

impl MockCountingProbe {
    fn new(live: u64, peak: u64) -> Self {
        Self {
            live: AtomicU64::new(live),
            peak: AtomicU64::new(peak),
        }
    }
}

impl MemoryProbe for MockCountingProbe {
    fn limits(&self) -> ObservationLimits {
        ObservationLimits::tracking_allocator()
    }
    fn live_host_bytes(&self) -> Option<u64> {
        Some(self.live.load(Ordering::Relaxed))
    }
    fn begin_window(&mut self) {
        let cur = self.live.load(Ordering::Relaxed);
        self.peak.store(cur, Ordering::Relaxed);
    }
    fn window_peak_host_bytes(&self) -> Option<u64> {
        Some(self.peak.load(Ordering::Relaxed))
    }
}

#[test]
fn in_process_capture_and_jsonl_roundtrip() {
    let mut metric = ModeledMetric::default();
    let ref_frame = fixtures::linear_planar(32, 24, [0, 0, 0], false).unwrap();
    let cand_frame = fixtures::linear_planar(32, 24, [2, 4, 6], true).unwrap();
    let cfg = CaptureConfig {
        runner: RunnerIdentity {
            metric_id: "modeled_test".to_owned(),
            crate_version: "0.1.0".to_owned(),
            feature_flags: vec!["std".to_owned()],
            backend: "cpu".to_owned(),
            config_label: "default".to_owned(),
        },
        env: ComputeEnvironment::conservative().with_cores(4),
        format_label: "linear_rgb_f32_planar".to_owned(),
        map_key: None,
        delivery: OutputDelivery::Owned,
        split_group: Some("train".to_owned()),
    };

    let mut probe = MockCountingProbe::new(1024, 1024);
    let cold = measure_cold_sample(
        &mut metric,
        &ref_frame.view(),
        &cand_frame.view(),
        &cfg,
        &mut probe,
    )
    .unwrap();
    let warm1 = measure_prepared_sample(
        &metric,
        &ref_frame.view(),
        &cand_frame.view(),
        &cfg,
        &mut probe,
    )
    .unwrap();

    let mut panel = CalibrationPanel::new();
    panel.push(cold);
    panel.push(warm1);

    #[cfg(not(target_arch = "wasm32"))]
    {
        let warm4 = measure_prepared_concurrent_sample(
            &metric,
            &ref_frame.view(),
            &cand_frame.view(),
            4,
            &cfg,
            &mut probe,
        )
        .unwrap();
        assert_eq!(warm4.operation.concurrency, 4);
        assert_eq!(
            warm4.observations.warm_eval.as_ref().unwrap().concurrency,
            4
        );
        panel.push(warm4);
    }

    let jsonl = panel.to_jsonl().unwrap();
    let replayed = CalibrationPanel::from_jsonl(&jsonl).unwrap();
    assert_eq!(replayed.samples.len(), panel.samples.len());
    assert_eq!(
        replayed.samples[0].schema_version,
        CALIBRATION_SCHEMA_VERSION
    );

    // Schema mismatch must fail cleanly with line number
    let bad_jsonl = jsonl.replace(CALIBRATION_SCHEMA_VERSION, "zenpsy-cal-v999");
    let err = CalibrationPanel::from_jsonl(&bad_jsonl).unwrap_err();
    assert!(matches!(
        err,
        CalibrationError::SchemaMismatch { line: 1, .. }
    ));
}

#[test]
fn bound_validation_detects_misses_unknowns_and_unavailable_separately() {
    fn synth_sample(
        pixels: u64,
        reported_bound: Option<u64>,
        reported_est: Option<u64>,
        observed: Option<u64>,
        split: Option<&str>,
    ) -> CalibrationSample {
        let amount = match (reported_est, reported_bound) {
            (Some(e), Some(b)) => MemoryAmount::bounded(e, b),
            (Some(e), None) => MemoryAmount::estimate(e),
            (None, Some(b)) => MemoryAmount::upper_bound(b),
            (None, None) => MemoryAmount::unknown(),
        };
        let plan = ResourcePlan::cpu(OperationKind::PrepareReference)
            .with_bound_scope(if reported_bound.is_some() {
                BoundScope::MetricOwned
            } else {
                BoundScope::None
            })
            .with_prepare_peak(MemoryFootprint::host_only(amount))
            .with_retained(MemoryFootprint::host_only(amount));

        let side = (pixels as f64).sqrt().round().max(1.0) as u32;
        CalibrationSample {
            schema_version: CALIBRATION_SCHEMA_VERSION.to_owned(),
            runner: RunnerIdentity {
                metric_id: "synth".to_owned(),
                crate_version: "0.1.0".to_owned(),
                feature_flags: vec![],
                backend: "cpu".to_owned(),
                config_label: "default".to_owned(),
            },
            hardware: HardwareSnapshot::from_env(ComputeEnvironment::conservative()),
            input: InputSnapshot {
                width: side,
                height: (pixels / u64::from(side).max(1)) as u32,
                pixels,
                layout: "planar".to_owned(),
                storage: "contiguous".to_owned(),
                uncompressed_bytes: Some(pixels * 12),
                format_label: "linear_rgb_f32_planar".to_owned(),
            },
            operation: OperationSnapshot {
                kind: "prepare_reference".to_owned(),
                maps_requested: false,
                map_key: None,
                delivery: "owned".to_owned(),
                max_threads: None,
                concurrency: 1,
                split_group: split.map(str::to_owned),
            },
            reported_prepare: Some(ReportedPlanSnapshot::from(&plan)),
            reported_eval: None,
            observations: PhaseObservations {
                cold_eval: None,
                prepare: Some(PhaseMeasurement {
                    peak_host_bytes: observed,
                    ..Default::default()
                }),
                retained: Some(RetainedMeasurement {
                    live_host_bytes: observed,
                    ..Default::default()
                }),
                warm_eval: None,
            },
            limits: ObservationLimits::tracking_allocator(),
            status: if observed.is_some() {
                SampleStatus::Ok
            } else {
                SampleStatus::ProbeUnavailable
            },
        }
    }

    let mut panel = CalibrationPanel::new();
    // 0: Passing bound (observed 500k <= bound 600k)
    panel.push(synth_sample(
        10_000,
        Some(600_000),
        Some(480_000),
        Some(500_000),
        None,
    ));
    // 1: Missed bound (observed 700k > bound 600k)
    panel.push(synth_sample(
        10_000,
        Some(600_000),
        Some(480_000),
        Some(700_000),
        None,
    ));
    // 2: Unknown bound (estimate-only; must count as unknown_bounds, NOT pass/miss)
    panel.push(synth_sample(
        10_000,
        None,
        Some(500_000),
        Some(510_000),
        None,
    ));
    // 3: Probe unavailable (must count as unavailable_observations)
    panel.push(synth_sample(
        10_000,
        Some(600_000),
        Some(480_000),
        None,
        None,
    ));

    let report = panel.validate_bounds();
    assert!(!report.is_clean());
    // Sample 0 passes both prepare_peak and retained (2), sample 1 misses both (2).
    assert_eq!(report.checked_bounds, 4);
    assert_eq!(report.passed_bounds, 2);
    assert_eq!(report.misses.len(), 2);
    assert_eq!(report.misses[0].sample_index, 1);
    assert_eq!(report.misses[0].overflow_bytes, 100_000);
    assert_eq!(report.misses[0].axis, MemoryAxis::Host);
    // Sample 2 has no upper bound on both prepare_peak and retained
    assert_eq!(report.unknown_bounds, 2);
    // Sample 3 had ProbeUnavailable status
    assert_eq!(report.unavailable_observations, 1);

    // Offline holdout calibration test: linear law 32 KiB + 48 B/px + tiny jitter
    let mut fit_panel = CalibrationPanel::new();
    let sizes: [(u64, u64, Option<&str>); 9] = [
        (16_384, 32_768 + 16_384 * 48 + 512, Some("train")),
        (32_768, 32_768 + 32_768 * 48 + 256, Some("holdout")),
        (65_536, 32_768 + 65_536 * 48 + 1024, Some("train")),
        (131_072, 32_768 + 131_072 * 48 + 768, Some("train")),
        (196_608, 32_768 + 196_608 * 48 + 512, Some("holdout")),
        (262_144, 32_768 + 262_144 * 48 + 1024, Some("train")),
        (393_216, 32_768 + 393_216 * 48 + 2048, Some("train")),
        (524_288, 32_768 + 524_288 * 48 + 1024, Some("holdout")),
        (786_432, 32_768 + 786_432 * 48 + 4096, Some("train")),
    ];
    for (px, obs, split) in sizes {
        fit_panel.push(synth_sample(px, None, None, Some(obs), split));
    }
    let cal = fit_panel
        .fit_and_validate_holdout("synth", CalibrationPhase::PreparePeak, 3)
        .unwrap();
    assert_eq!(cal.train_count, 6);
    assert_eq!(cal.holdout_count, 3);
    assert!((cal.estimate_model.bytes_per_pixel - 48.0).abs() < 0.2);
    assert!(cal.holdout_estimate_accuracy.max_abs_rel_err < 0.02);
    assert!(
        cal.holdout_bound_misses.is_empty(),
        "expected 0 holdout bound misses, got {:?}",
        cal.holdout_bound_misses
    );
}

#[test]
fn proc_status_parser_reads_vm_rss_and_hwm() {
    let sample = "\
Name:\tcal_runner
VmPeak:\t  512000 kB
VmHWM:\t  131072 kB
VmRSS:\t   65536 kB
Threads:\t4
";
    let counters = parse_proc_status_memory(sample);
    assert_eq!(counters.vm_rss_bytes, Some(65_536 * 1024));
    assert_eq!(counters.vm_hwm_bytes, Some(131_072 * 1024));
}

#[cfg(unix)]
#[test]
fn external_runner_executes_and_parses_jsonl_stdout() {
    let sample = CalibrationSample {
        schema_version: CALIBRATION_SCHEMA_VERSION.to_owned(),
        runner: RunnerIdentity {
            metric_id: "external_mock".to_owned(),
            crate_version: "0.1.0".to_owned(),
            feature_flags: vec![],
            backend: "cpu".to_owned(),
            config_label: "mock".to_owned(),
        },
        hardware: HardwareSnapshot::from_env(ComputeEnvironment::conservative()),
        input: InputSnapshot {
            width: 64,
            height: 64,
            pixels: 4096,
            layout: "planar".to_owned(),
            storage: "contiguous".to_owned(),
            uncompressed_bytes: Some(4096 * 12),
            format_label: "linear_rgb_f32_planar".to_owned(),
        },
        operation: OperationSnapshot {
            kind: "evaluate".to_owned(),
            maps_requested: false,
            map_key: None,
            delivery: "owned".to_owned(),
            max_threads: None,
            concurrency: 1,
            split_group: Some("holdout".to_owned()),
        },
        reported_prepare: None,
        reported_eval: None,
        observations: PhaseObservations {
            cold_eval: Some(PhaseMeasurement {
                peak_host_bytes: Some(65_536),
                wall_ms: Some(1.25),
                ..Default::default()
            }),
            ..Default::default()
        },
        limits: ObservationLimits::tracking_allocator(),
        status: SampleStatus::Ok,
    };
    let expected_line = serde_json::to_string(&sample).unwrap();

    // Child reads JSON request from stdin, verifies it is non-empty, and writes
    // the JSONL sample line to stdout.
    let runner = ExternalRunner::new("/bin/sh")
        .arg("-c")
        .arg("cat >/dev/null && printf '%s\\n' \"$ZENPSY_MOCK_LINE\"")
        .env("ZENPSY_MOCK_LINE", expected_line);

    let req = ExternalRunRequest::new(vec![(64, 64)]);
    let panel = runner.run(&req).unwrap();
    assert_eq!(panel.samples.len(), 1);
    assert_eq!(panel.samples[0].runner.metric_id, "external_mock");
    assert_eq!(
        panel.samples[0]
            .observations
            .cold_eval
            .as_ref()
            .unwrap()
            .peak_host_bytes,
        Some(65_536)
    );
}
