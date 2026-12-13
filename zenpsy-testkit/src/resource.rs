//! Repeatable conformance checks for [`zenpsy_api::resource`] planning and
//! orchestrator admission boundaries.
//!
//! These checks verify structural invariants, pre-allocation admission parity,
//! cache-charged-once semantics, concurrent scratch scaling, option/storage
//! sensitivity, typed-vs-erased parity, cancellation/refusal cleanup, and
//! orchestrator boundary models (`run_all` eager batch materialization and
//! empty-box admission exceptions).

use core::num::NonZeroUsize;
use zenpixels::{Orientation, PixelRect, formats};
use zenpsy_api::{
    Backend, ComputeEnvironment, DynPrepareReference, ErrorKind, EvalOpts, Evaluation, FrameSpec,
    MemoryAmount, Metric, PreparePatchSession, PrepareReference, PrepareRegion, ResourcePlan,
    ResourceQuery, StopReason, StorageKind, WarmReference, plan_prepare, plan_score,
    prepare_reference, score,
};

use crate::{Conformance, MetricProfile, fail, fixtures, profile};

/// Pick the first supported [`FrameSpec`] for `profile` at `(w, h)`.
fn default_spec(p: &MetricProfile, w: u32, h: u32) -> FrameSpec {
    if p.supports_linear_planar {
        FrameSpec::planar_linear_rgb_f32(w, h)
    } else if p.supports_srgb_packed {
        FrameSpec::packed(w, h, formats::RGB8_SRGB.clone())
    } else {
        FrameSpec::packed(w, h, formats::RGBF32_LINEAR.clone())
    }
}

fn check_plan_invariants(label: &str, plan: &ResourcePlan) -> Conformance {
    plan.validate_invariants()
        .map_err(|msg| fail("resource_plan", format!("{label}: {msg}")))?;
    if plan.backend() == Some(Backend::Cpu) {
        for (slot, fp) in [
            ("prepare_peak", plan.prepare_peak()),
            ("retained", plan.retained()),
            ("eval_scratch", plan.eval_scratch()),
            ("output", plan.output()),
        ] {
            if !fp.device().is_unknown() && !fp.device().is_exact_zero() {
                return Err(fail(
                    "resource_plan",
                    format!("{label}: CPU plan reported non-zero device memory in {slot}"),
                ));
            }
        }
    }
    Ok(())
}

fn assert_ge_amount(label: &str, hi: MemoryAmount, lo: MemoryAmount) -> Conformance {
    if let (Some(h), Some(l)) = (hi.estimate_bytes(), lo.estimate_bytes())
        && h < l
    {
        return Err(fail(
            "resource_plan",
            format!("{label}: estimate decreased ({h} < {l})"),
        ));
    }
    if let (Some(h), Some(l)) = (hi.upper_bound_bytes(), lo.upper_bound_bytes())
        && h < l
    {
        return Err(fail(
            "resource_plan",
            format!("{label}: upper bound decreased ({h} < {l})"),
        ));
    }
    Ok(())
}

/// Validate one-shot [`Metric::plan_resources`] conformance against `profile`.
///
/// Covers:
/// - structural invariants (`prepare_peak >= retained`, `estimate <= upper_bound`,
///   CPU device VRAM == 0),
/// - pre-allocation refusal of zero size, non-identity orientation, mismatched
///   dimensions, over-`max_pixels`, empty/unknown map keys, and huge dimensions
///   without panicking or wrapping,
/// - maps-OFF default vs maps-ON and `Owned` vs `Lending` monotonicity,
/// - contiguous vs strided vs banded and packed vs planar queries,
/// - `max_threads` consistency and `at_cores` wall/CPU monotonicity.
pub fn check_resource_plan<M: Metric>(metric: &M, p: &MetricProfile) -> Conformance {
    profile(p)?;
    let (w, h) = p.sample_size;
    let spec = default_spec(p, w, h);

    // 1. Default score-only query
    let base_q = ResourceQuery::new(spec.clone());
    let base = plan_score(metric, &base_q)
        .map_err(|e| fail("resource_plan", format!("score-only plan failed: {e}")))?;
    check_plan_invariants("one-shot score-only", &base)?;
    if !base.retained().host().is_unknown() && !base.retained().host().is_exact_zero() {
        return Err(fail(
            "resource_plan",
            "one-shot Evaluate plan must not claim non-zero retained memory",
        ));
    }

    // 2. Pre-allocation refusal checks
    let zero_q = ResourceQuery::new(spec.clone().with_size(0, h));
    if plan_score(metric, &zero_q).err().map(|e| e.error().kind()) != Some(ErrorKind::InvalidInput)
    {
        return Err(fail(
            "resource_plan",
            "0-width query must refuse with InvalidInput",
        ));
    }
    let rot_q = ResourceQuery::new(spec.clone().with_orientation(Orientation::Rotate90));
    if plan_score(metric, &rot_q).err().map(|e| e.error().kind())
        != Some(ErrorKind::UnsupportedInput)
    {
        return Err(fail(
            "resource_plan",
            "non-identity orientation query must refuse with UnsupportedInput",
        ));
    }
    let mismatch_q =
        ResourceQuery::new(spec.clone()).with_candidate(spec.clone().with_size(w + 1, h));
    if plan_score(metric, &mismatch_q)
        .err()
        .map(|e| e.error().kind())
        != Some(ErrorKind::DimensionMismatch)
    {
        return Err(fail(
            "resource_plan",
            "dimension-mismatched query must refuse with DimensionMismatch",
        ));
    }
    let over_cap_q = ResourceQuery::new(spec.clone()).with_max_pixels(1);
    if plan_score(metric, &over_cap_q)
        .err()
        .map(|e| e.error().kind())
        != Some(ErrorKind::Resource)
    {
        return Err(fail(
            "resource_plan",
            "over-max_pixels query must refuse with Resource",
        ));
    }
    let empty_map_q = ResourceQuery::new(spec.clone()).with_map("");
    if plan_score(metric, &empty_map_q)
        .err()
        .map(|e| e.error().kind())
        != Some(ErrorKind::InvalidConfig)
    {
        return Err(fail(
            "resource_plan",
            "empty named map key must refuse with InvalidConfig",
        ));
    }

    // 3. Overflow safety on u32::MAX x u32::MAX (must return Err(Resource) or Ok(unknown), never panic/wrap)
    let huge_q = ResourceQuery::new(spec.clone().with_size(u32::MAX, u32::MAX));
    match plan_score(metric, &huge_q) {
        Ok(p_huge) => {
            check_plan_invariants("huge dimensions", &p_huge)?;
            if let Some(est) = p_huge.operation_peak().host().estimate_bytes()
                && let Some(base_est) = base.operation_peak().host().estimate_bytes()
                && est < base_est
            {
                return Err(fail(
                    "resource_plan",
                    format!("huge dimensions wrapped below sample size ({est} < {base_est})"),
                ));
            }
        }
        Err(e) => {
            if !matches!(
                e.error().kind(),
                ErrorKind::Resource | ErrorKind::InvalidInput | ErrorKind::UnsupportedInput
            ) {
                return Err(fail(
                    "resource_plan",
                    format!("unexpected error on huge dimensions: {e}"),
                ));
            }
        }
    }

    // 4. Maps OFF vs ON & Owned vs Lending option-dependent sensitivity
    if let Some(map_key) = p.expected_primary_map {
        let map_owned_q = ResourceQuery::new(spec.clone()).with_map(map_key);
        let map_owned = plan_score(metric, &map_owned_q)
            .map_err(|e| fail("resource_plan", format!("named map plan failed: {e}")))?;
        check_plan_invariants("one-shot map owned", &map_owned)?;
        assert_ge_amount(
            "one-shot map-on vs map-off host peak",
            map_owned.operation_peak().host(),
            base.operation_peak().host(),
        )?;

        let map_lend_q = ResourceQuery::new(spec.clone())
            .with_map(map_key)
            .with_lending();
        let map_lend = plan_score(metric, &map_lend_q)
            .map_err(|e| fail("resource_plan", format!("lending map plan failed: {e}")))?;
        check_plan_invariants("one-shot map lending", &map_lend)?;
        assert_ge_amount(
            "one-shot owned vs lending output",
            map_owned.output().host(),
            map_lend.output().host(),
        )?;

        // Unknown map key must refuse if the metric actively models plans.
        let bogus_q = ResourceQuery::new(spec.clone()).with_map("__zenpsy_nonexistent_map__");
        if let Ok(bogus_plan) = plan_score(metric, &bogus_q)
            && !bogus_plan.operation_peak().is_unknown()
        {
            return Err(fail(
                "resource_plan",
                "modeled metric accepted nonexistent map key in plan_resources",
            ));
        }
    }

    // 5. Storage variations (contiguous / strided / banded)
    for storage in [
        StorageKind::Contiguous,
        StorageKind::Strided,
        StorageKind::Banded,
    ] {
        let sq = ResourceQuery::new(spec.clone().with_storage(storage));
        let sp = plan_score(metric, &sq)
            .map_err(|e| fail("resource_plan", format!("storage={storage:?} failed: {e}")))?;
        check_plan_invariants("storage variant", &sp)?;
    }

    // 6. Core-scaling consistency
    let scaled_1 = base.at_cores(1);
    let scaled_8 = base.at_cores(8);
    if let (Some(w1), Some(w8)) = (scaled_1.wall_ms(), scaled_8.wall_ms())
        && w8 > w1
    {
        return Err(fail(
            "resource_plan",
            format!("at_cores(8) wall_ms ({w8}) > at_cores(1) ({w1})"),
        ));
    }
    if scaled_1.cpu_ms() != scaled_8.cpu_ms() {
        return Err(fail(
            "resource_plan",
            "at_cores must not alter total cpu_ms",
        ));
    }

    // 7. max_threads consistency when declared
    if let Some(supports) = p.supports_max_threads {
        let tq = ResourceQuery::new(spec.clone())
            .with_max_threads(NonZeroUsize::new(1).unwrap())
            .with_environment(ComputeEnvironment::conservative().with_cores(4));
        let res = plan_score(metric, &tq);
        if supports && res.is_err() {
            return Err(fail(
                "resource_plan",
                format!("supports_max_threads=true but plan refused max_threads=1: {res:?}"),
            ));
        }
        if !supports
            && let Ok(plan) = res
            && !plan.operation_peak().is_unknown()
        {
            return Err(fail(
                "resource_plan",
                "supports_max_threads=false but modeled plan accepted max_threads=1",
            ));
        }
    }

    Ok(())
}

/// Validate [`PrepareReference::plan_prepare`], [`WarmReference::plan_eval`],
/// cache-charged-once semantics, concurrent scratch scaling, and refusal /
/// cancellation cleanup on a real prepared reference.
pub fn check_prepared_resource_plan<M: PrepareReference>(
    metric: &M,
    p: &MetricProfile,
) -> Conformance {
    profile(p)?;
    let (w, h) = p.sample_size;
    let (ref_frame, cand_frame) = build_pair_frames(p, w, h)?;
    let ref_view = ref_frame.view();
    let cand_view = cand_frame.view();
    let spec = FrameSpec::from_frame(&ref_view);

    // 1. Plan preparation
    let prep_q = ResourceQuery::new(spec.clone());
    let prep_plan = plan_prepare(metric, &prep_q)
        .map_err(|e| fail("resource_plan", format!("plan_prepare failed: {e}")))?;
    check_plan_invariants("plan_prepare", &prep_plan)?;

    // 2. Prepare actual reference and plan warm evaluation (score-only & lending)
    let mut prepared = prepare_reference(metric, &ref_view, EvalOpts::new())
        .map_err(|e| fail("resource_plan", format!("prepare_reference failed: {e}")))?;
    let bound_spec = prepared.bound_frame_spec();
    let eval_q1 = ResourceQuery::new(bound_spec.clone());
    let eval_plan1 = prepared
        .plan_score(&eval_q1)
        .map_err(|e| fail("resource_plan", format!("warm plan_score failed: {e}")))?;
    check_plan_invariants("warm plan_score", &eval_plan1)?;

    // Cache charged ONCE: warm plan must not re-charge retained parent cache.
    if !eval_plan1.retained().host().is_unknown() && !eval_plan1.retained().host().is_exact_zero() {
        return Err(fail(
            "resource_plan",
            format!(
                "warm plan_eval re-charged retained host memory ({:?}); parent cache must be charged only in plan_prepare",
                eval_plan1.retained().host()
            ),
        ));
    }
    if !eval_plan1.retained().device().is_unknown()
        && !eval_plan1.retained().device().is_exact_zero()
    {
        return Err(fail(
            "resource_plan",
            "warm plan_eval re-charged retained device memory",
        ));
    }

    // Concurrent scratch scaling: combine_warm charges retained ONCE, scales scratch/output by C
    let comb1 = ResourcePlan::combine_warm(&prep_plan, &eval_plan1, 1);
    let comb4 = ResourcePlan::combine_warm(&prep_plan, &eval_plan1, 4);
    assert_ge_amount("combine_warm C=4 vs C=1 host", comb4.host(), comb1.host())?;
    if let (Some(ret), Some(scr), Some(out), Some(c4)) = (
        prep_plan.retained().host().estimate_bytes(),
        eval_plan1.eval_scratch().host().estimate_bytes(),
        eval_plan1.output().host().estimate_bytes(),
        comb4.host().estimate_bytes(),
    ) {
        let expected_active = ret.saturating_add((scr.saturating_add(out)).saturating_mul(4));
        let prep_est = prep_plan
            .prepare_peak()
            .host()
            .estimate_bytes()
            .unwrap_or(0);
        if c4 != expected_active.max(prep_est) {
            return Err(fail(
                "resource_plan",
                format!(
                    "combine_warm C=4 mismatch: got {c4}, expected {}",
                    expected_active.max(prep_est)
                ),
            ));
        }
    }

    // 3. Map ON vs OFF and Owned vs Lending on warm reference
    if let Some(map_key) = p.expected_primary_map {
        let map_owned = prepared
            .plan_score(&ResourceQuery::new(bound_spec.clone()).with_map(map_key))
            .map_err(|e| fail("resource_plan", format!("warm map owned plan failed: {e}")))?;
        let map_lend = prepared
            .plan_score(
                &ResourceQuery::new(bound_spec.clone())
                    .with_map(map_key)
                    .with_lending(),
            )
            .map_err(|e| {
                fail(
                    "resource_plan",
                    format!("warm map lending plan failed: {e}"),
                )
            })?;
        check_plan_invariants("warm map owned", &map_owned)?;
        check_plan_invariants("warm map lending", &map_lend)?;
        assert_ge_amount(
            "warm map-on vs map-off host peak",
            map_owned.operation_peak().host(),
            eval_plan1.operation_peak().host(),
        )?;
        assert_ge_amount(
            "warm owned vs lending map output",
            map_owned.output().host(),
            map_lend.output().host(),
        )?;
    }

    // 4. Refusal, cancellation, and release_scratch cleanup preserve valid prepared state
    let baseline = prepared
        .score(&cand_view, EvalOpts::new())
        .map_err(|e| fail("resource_plan", format!("baseline warm score failed: {e}")))?;
    let base_val = baseline
        .primary_score()
        .ok_or_else(|| fail("resource_plan", "missing primary score"))?
        .value;

    // Pre-cancelled stop must fail with Stopped(Cancelled) and leave reference intact
    struct AlwaysCancelled;
    impl zenpsy_api::how_far::Stop for AlwaysCancelled {
        fn check(&self) -> Result<(), StopReason> {
            Err(StopReason::Cancelled)
        }
    }
    let pulse = zenpsy_api::how_far::StopOnly::new(AlwaysCancelled);
    let cancel_err = prepared
        .score(&cand_view, EvalOpts::new().with_pulse(&pulse))
        .err()
        .map(|e| e.error().kind());
    if cancel_err != Some(ErrorKind::Stopped(StopReason::Cancelled)) {
        return Err(fail(
            "resource_plan",
            format!("pre-cancelled warm eval expected Stopped(Cancelled), got {cancel_err:?}"),
        ));
    }

    // Over-max_pixels refusal must fail with Resource and leave reference intact
    let cap_err = prepared
        .score(&cand_view, EvalOpts::new().with_max_pixels(1))
        .err()
        .map(|e| e.error().kind());
    if cap_err != Some(ErrorKind::Resource) {
        return Err(fail(
            "resource_plan",
            format!("over-max_pixels warm eval expected Resource, got {cap_err:?}"),
        ));
    }

    // release_scratch + re-evaluate must remain valid and deterministic
    prepared.release_scratch();
    let after = prepared.score(&cand_view, EvalOpts::new()).map_err(|e| {
        fail(
            "resource_plan",
            format!("post-cleanup warm score failed: {e}"),
        )
    })?;
    let after_val = after
        .primary_score()
        .ok_or_else(|| fail("resource_plan", "missing primary score after cleanup"))?
        .value;
    if p.is_deterministic && after_val.to_bits() != base_val.to_bits() {
        return Err(fail(
            "resource_plan",
            format!(
                "warm score drifted after cancel/refusal/release_scratch ({after_val} != {base_val})"
            ),
        ));
    }

    Ok(())
}

/// Validate [`PrepareRegion::plan_region`] and region `plan_eval`.
pub fn check_region_resource_plan<M>(metric: &M, p: &MetricProfile) -> Conformance
where
    M: PrepareReference,
    M::Prepared: PrepareRegion,
{
    profile(p)?;
    let (w, h) = p.sample_size;
    let (ref_frame, _) = build_pair_frames(p, w, h)?;
    let ref_view = ref_frame.view();
    let spec = FrameSpec::from_frame(&ref_view);

    let parent_prep = plan_prepare(metric, &ResourceQuery::new(spec.clone()))
        .map_err(|e| fail("resource_plan", format!("parent plan_prepare failed: {e}")))?;
    let prepared = prepare_reference(metric, &ref_view, EvalOpts::new())
        .map_err(|e| fail("resource_plan", format!("prepare_reference failed: {e}")))?;

    let rect = p
        .region_rects
        .first()
        .copied()
        .unwrap_or_else(|| PixelRect::new(0, 0, w, h));
    let reg_q = ResourceQuery::new(prepared.bound_frame_spec());
    let reg_prep = prepared
        .plan_region(rect, &reg_q)
        .map_err(|e| fail("resource_plan", format!("plan_region failed: {e}")))?;
    check_plan_invariants("plan_region", &reg_prep)?;

    // Out-of-bounds rect must refuse pre-allocation
    let oob = PixelRect::new(w, 0, p.min_size.0, p.min_size.1);
    if prepared
        .plan_region(oob, &reg_q)
        .err()
        .map(|e| e.error().kind())
        != Some(ErrorKind::DimensionMismatch)
    {
        return Err(fail(
            "resource_plan",
            "out-of-bounds plan_region must refuse with DimensionMismatch",
        ));
    }

    let region = prepared
        .prepare_region(rect, EvalOpts::new())
        .map_err(|e| fail("resource_plan", format!("prepare_region failed: {e}")))?;
    let reg_eval = region
        .plan_score(&ResourceQuery::new(region.bound_frame_spec()))
        .map_err(|e| fail("resource_plan", format!("region plan_score failed: {e}")))?;
    check_plan_invariants("region plan_score", &reg_eval)?;

    let comb1 = ResourcePlan::combine_region(&parent_prep, &reg_prep, &reg_eval, 1);
    let comb4 = ResourcePlan::combine_region(&parent_prep, &reg_prep, &reg_eval, 4);
    assert_ge_amount("combine_region C=4 vs C=1", comb4.host(), comb1.host())?;

    Ok(())
}

/// Validate [`PreparePatchSession::plan_patch_session`] and [`zenpsy_api::PatchSession::plan_patch`].
pub fn check_patch_resource_plan<M>(metric: &M, p: &MetricProfile) -> Conformance
where
    M: PrepareReference,
    M::Prepared: PreparePatchSession,
{
    profile(p)?;
    let (w, h) = p.sample_size;
    let (ref_frame, cand_frame) = build_pair_frames(p, w, h)?;
    let ref_view = ref_frame.view();
    let cand_view = cand_frame.view();
    let spec = FrameSpec::from_frame(&ref_view);

    let parent_prep = plan_prepare(metric, &ResourceQuery::new(spec.clone()))
        .map_err(|e| fail("resource_plan", format!("parent plan_prepare failed: {e}")))?;
    let prepared = prepare_reference(metric, &ref_view, EvalOpts::new())
        .map_err(|e| fail("resource_plan", format!("prepare_reference failed: {e}")))?;
    let sess_q = ResourceQuery::new(prepared.bound_frame_spec());
    let sess_prep = prepared
        .plan_patch_session(&sess_q)
        .map_err(|e| fail("resource_plan", format!("plan_patch_session failed: {e}")))?;
    check_plan_invariants("plan_patch_session", &sess_prep)?;

    let session = prepared
        .prepare_patch_session(&cand_view, EvalOpts::new())
        .map_err(|e| {
            fail(
                "resource_plan",
                format!("prepare_patch_session failed: {e}"),
            )
        })?;
    let rect = PixelRect::new(0, 0, w.clamp(1, 16), h.clamp(1, 16));
    let patch_spec = session
        .bound_frame_spec()
        .with_size(rect.width, rect.height);
    let patch_plan = session
        .plan_patch(rect, &ResourceQuery::new(patch_spec.clone()))
        .map_err(|e| fail("resource_plan", format!("plan_patch failed: {e}")))?;
    check_plan_invariants("plan_patch", &patch_plan)?;
    if !patch_plan.retained().host().is_unknown() && !patch_plan.retained().host().is_exact_zero() {
        return Err(fail(
            "resource_plan",
            "plan_patch must not re-charge retained session state",
        ));
    }

    // Mismatched patch dimensions must refuse pre-allocation
    let bad_patch = session
        .bound_frame_spec()
        .with_size(rect.width + 1, rect.height);
    if session
        .plan_patch(rect, &ResourceQuery::new(bad_patch))
        .err()
        .map(|e| e.error().kind())
        != Some(ErrorKind::DimensionMismatch)
    {
        return Err(fail(
            "resource_plan",
            "mismatched patch spec in plan_patch must refuse with DimensionMismatch",
        ));
    }

    let combined = ResourcePlan::combine_patch_session(&parent_prep, &sess_prep, &patch_plan);
    assert_ge_amount(
        "combine_patch_session >= parent_prep",
        combined.host(),
        parent_prep.prepare_peak().host(),
    )?;

    Ok(())
}

/// Validate that erased [`DynPrepareReference`] / [`zenpsy_api::DynWarmReference`]
/// planning returns plans identical to the typed traits.
pub fn check_erased_resource_plan<M>(metric: M, p: &MetricProfile) -> Conformance
where
    M: PrepareReference + Clone + 'static,
    M::Output: 'static,
{
    profile(p)?;
    let (w, h) = p.sample_size;
    let (ref_frame, _) = build_pair_frames(p, w, h)?;
    let ref_view = ref_frame.view();
    let spec = FrameSpec::from_frame(&ref_view);
    let q = ResourceQuery::new(spec.clone());

    let typed_one = plan_score(&metric, &q)
        .map_err(|e| fail("resource_plan", format!("typed plan_score failed: {e}")))?;
    let typed_prep = plan_prepare(&metric, &q)
        .map_err(|e| fail("resource_plan", format!("typed plan_prepare failed: {e}")))?;
    let typed_ref = prepare_reference(&metric, &ref_view, EvalOpts::new()).map_err(|e| {
        fail(
            "resource_plan",
            format!("typed prepare_reference failed: {e}"),
        )
    })?;
    let typed_eval = typed_ref
        .plan_score(&ResourceQuery::new(typed_ref.bound_frame_spec()))
        .map_err(|e| {
            fail(
                "resource_plan",
                format!("typed warm plan_score failed: {e}"),
            )
        })?;

    let erased: Box<dyn DynPrepareReference> = Box::new(zenpsy_api::Erased::new(metric));
    let dyn_one = plan_score(&*erased, &q)
        .map_err(|e| fail("resource_plan", format!("erased plan_score failed: {e}")))?;
    let dyn_prep = erased
        .plan_prepare_erased(&q)
        .map_err(|e| fail("resource_plan", format!("erased plan_prepare failed: {e}")))?;
    let dyn_ref = erased
        .warm_reference_erased(&ref_view, EvalOpts::new())
        .map_err(|e| {
            fail(
                "resource_plan",
                format!("erased warm_reference failed: {e}"),
            )
        })?;
    let dyn_eval = dyn_ref
        .plan_eval(&ResourceQuery::new(typed_ref.bound_frame_spec()))
        .map_err(|e| fail("resource_plan", format!("erased plan_eval failed: {e}")))?;

    if dyn_one != typed_one || dyn_prep != typed_prep || dyn_eval != typed_eval {
        return Err(fail(
            "resource_plan",
            "erased resource plan diverged from typed trait plan",
        ));
    }

    // Score a cold pair once to verify no side effects from planning
    let mut cold = erased;
    let _ = score(&mut *cold, &ref_view, &ref_view, EvalOpts::new()).map_err(|e| {
        fail(
            "resource_plan",
            format!("post-plan erased score failed: {e}"),
        )
    })?;

    Ok(())
}

/// Helper wrapper unifying owned fixture storage for resource checks.
enum FixturePair {
    Packed(fixtures::OwnedPackedFrame),
    Planar(fixtures::OwnedPlanarFrame),
}

impl FixturePair {
    fn view(&self) -> zenpsy_api::FrameView<'_> {
        match self {
            Self::Packed(p) => p.view(),
            Self::Planar(p) => p.view(),
        }
    }
}

fn build_pair_frames(
    p: &MetricProfile,
    w: u32,
    h: u32,
) -> Result<(FixturePair, FixturePair), crate::Failure> {
    if p.supports_linear_planar {
        let a = fixtures::linear_planar(w, h, [0, 0, 0], false)?;
        let b = fixtures::linear_planar(w, h, [3, 5, 7], true)?;
        Ok((FixturePair::Planar(a), FixturePair::Planar(b)))
    } else if p.supports_srgb_packed {
        let a = fixtures::rgb8(w, h, 0, false)?;
        let b = fixtures::rgb8(w, h, 9, true)?;
        Ok((FixturePair::Packed(a), FixturePair::Packed(b)))
    } else {
        let a = fixtures::linear_rgb(w, h, 0, false)?;
        let b = fixtures::linear_rgb(w, h, 4, true)?;
        Ok((FixturePair::Packed(a), FixturePair::Packed(b)))
    }
}

/// Orchestrator integration helpers modeling eager batch queues (`run_all`)
/// and box-level admission policies (including the empty-box admission exception).
pub mod orchestrator {
    use zenpsy_api::{BudgetCheck, FrameSpec, MemoryAmount, MemoryFootprint, ResourcePlan};

    /// Result of evaluating a candidate job against an orchestrator's
    /// box/process resource budget.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[non_exhaustive]
    pub enum AdmissionDecision {
        /// Fits strictly within remaining host, device, and thread headroom.
        AdmitWithinBudget,
        /// Exceeds total box ceiling, but `in_flight_jobs == 0` and the
        /// empty-box exception is enabled so the job runs alone instead of
        /// deadlocking the queue. Subsequent concurrent jobs must wait until
        /// this job completes.
        AdmitEmptyBoxOverflow,
        /// Cannot start alongside current in-flight jobs; wait for headroom.
        Defer,
        /// Rejected outright (strict ceiling without empty-box exception, or
        /// unknown plan under conservative-only admission).
        HardRefused,
    }

    /// Running resource reservation snapshot held by an orchestrator.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct InFlightUsage {
        /// Number of currently running jobs.
        pub jobs: usize,
        /// Reserved host RAM bytes across running jobs.
        pub host_bytes: u64,
        /// Reserved device VRAM bytes across running jobs.
        pub device_bytes: u64,
        /// Reserved worker threads across running jobs.
        pub threads: u32,
    }

    /// Box/process-level admission policy modeling the boundary between
    /// metric [`ResourcePlan`]s and an external orchestrator (such as
    /// `zenmetrics` / `BoxBudget::can_admit`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct BoxAdmissionPolicy {
        /// Total host RAM ceiling for concurrent jobs.
        pub host_budget_bytes: u64,
        /// Optional device VRAM ceiling (`None` on CPU-only boxes).
        pub device_budget_bytes: Option<u64>,
        /// Total CPU thread budget.
        pub cores: u32,
        /// Whether to admit a single oversized job when `running.jobs == 0`
        /// (matches `BoxBudget::can_admit`'s empty-box progress guarantee).
        pub allow_empty_box_overflow: bool,
        /// Require conservative upper bounds (`FitsBound`); if `false`, falls
        /// back to empirical estimates when upper bounds are absent.
        pub require_conservative_bounds: bool,
    }

    impl BoxAdmissionPolicy {
        /// Decide whether a job with `plan` (plus any orchestrator-owned
        /// `extra_host_bytes`, e.g., queued input buffers) and `job_threads`
        /// can start given `running`.
        #[must_use]
        pub fn evaluate(
            &self,
            running: InFlightUsage,
            plan: &ResourcePlan,
            extra_host_bytes: u64,
            job_threads: u32,
        ) -> AdmissionDecision {
            let peak = plan.operation_peak();
            let host_need = self.extract_bytes(peak.host());
            let dev_need = if self.device_budget_bytes.is_some() {
                self.extract_bytes(peak.device())
            } else {
                Some(0)
            };

            let (Some(h_need), Some(d_need)) = (host_need, dev_need) else {
                // Unknown plan under conservative-only policy refuses; otherwise
                // empty-box allows progress when idle.
                return if self.allow_empty_box_overflow && running.jobs == 0 {
                    AdmissionDecision::AdmitEmptyBoxOverflow
                } else {
                    AdmissionDecision::HardRefused
                };
            };

            let total_host_need = h_need.saturating_add(extra_host_bytes);
            let job_threads = job_threads.max(1);
            let fits_box_alone = total_host_need <= self.host_budget_bytes
                && self.device_budget_bytes.is_none_or(|b| d_need <= b)
                && job_threads <= self.cores.max(1);

            let fits_now = running.host_bytes.saturating_add(total_host_need)
                <= self.host_budget_bytes
                && self
                    .device_budget_bytes
                    .is_none_or(|b| running.device_bytes.saturating_add(d_need) <= b)
                && running.threads.saturating_add(job_threads) <= self.cores.max(1);

            if fits_now {
                return AdmissionDecision::AdmitWithinBudget;
            }
            if running.jobs == 0 {
                return if self.allow_empty_box_overflow {
                    AdmissionDecision::AdmitEmptyBoxOverflow
                } else {
                    AdmissionDecision::HardRefused
                };
            }
            if fits_box_alone || self.allow_empty_box_overflow {
                AdmissionDecision::Defer
            } else {
                AdmissionDecision::HardRefused
            }
        }

        fn extract_bytes(&self, amount: MemoryAmount) -> Option<u64> {
            if self.require_conservative_bounds {
                amount.upper_bound_bytes()
            } else {
                amount
                    .upper_bound_bytes()
                    .or_else(|| amount.estimate_bytes())
            }
        }
    }

    /// Account for an eager batch orchestrator (such as `Orchestrator::run_all`,
    /// which collects all queued `Task` input buffers into a `Vec<Task>` before
    /// sorting and dispatching) without double-counting inputs inside metric
    /// [`ResourcePlan`]s.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct EagerBatchAccounting {
        /// Total caller/orchestrator host RAM held by all eagerly materialized
        /// queued input frames (`sum` over queued tasks).
        pub queued_inputs_host_bytes: u64,
        /// Peak metric-owned footprint across `1 prepare + concurrency * eval`.
        pub metric_session_peak: MemoryFootprint,
        /// Combined process-level peak (queued inputs + metric peak on host;
        /// device peak unchanged).
        pub combined_peak: MemoryFootprint,
    }

    impl EagerBatchAccounting {
        /// Compute eager batch host+device peak for `queued_frames` held
        /// simultaneously in memory alongside `1 prepare + concurrency * eval`.
        #[must_use]
        pub fn compute(
            queued_frames: &[FrameSpec],
            prepare_plan: &ResourcePlan,
            eval_plan: &ResourcePlan,
            concurrency: u32,
        ) -> Option<Self> {
            let mut queued_bytes = 0u64;
            for spec in queued_frames {
                queued_bytes = queued_bytes.checked_add(spec.uncompressed_bytes()?)?;
            }
            let metric_peak = ResourcePlan::combine_warm(prepare_plan, eval_plan, concurrency);
            let combined_host = metric_peak
                .host()
                .saturating_add(MemoryAmount::exact(queued_bytes));
            let combined_peak = MemoryFootprint::new(combined_host, metric_peak.device());
            Some(Self {
                queued_inputs_host_bytes: queued_bytes,
                metric_session_peak: metric_peak,
                combined_peak,
            })
        }

        /// Check the combined host peak against `host_budget_bytes`.
        #[must_use]
        pub const fn check_host_budget(&self, host_budget_bytes: u64) -> BudgetCheck {
            self.combined_peak.host().fits(host_budget_bytes)
        }
    }
}
