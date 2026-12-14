//! Conformance checks for [`zenpsy_api`] pre-allocation resource planning.

use crate::{Conformance, MetricProfile, fail, fixtures};
use core::num::NonZeroUsize;
use zenpsy_api::zenpixels::{Orientation, PixelRect, formats};
use zenpsy_api::{
    DynPrepareReference, ErrorKind, EvalOpts, FrameSpec, MemoryFootprint, Metric, OperationKind,
    OutputDelivery, PreparePatchSession, PrepareReference, PrepareRegion, ResourcePlan,
    ResourceQuery, plan_prepare, plan_score, prepare_reference,
};

enum SampleFrame {
    Planar(fixtures::OwnedPlanarFrame),
    Packed(fixtures::OwnedPackedFrame),
}

impl SampleFrame {
    fn new(profile: &MetricProfile, check: &'static str) -> Result<Self, crate::Failure> {
        let (w, h) = profile.sample_size;
        if profile.supports_linear_planar {
            Ok(Self::Planar(
                fixtures::linear_planar(w, h, [0, 0, 0], false)
                    .map_err(|e| fail(check, format!("fixture: {e}")))?,
            ))
        } else {
            Ok(Self::Packed(
                fixtures::rgb8(w, h, 0, false).map_err(|e| fail(check, format!("fixture: {e}")))?,
            ))
        }
    }
    fn view(&self) -> zenpsy_api::FrameView<'_> {
        match self {
            Self::Planar(p) => p.view(),
            Self::Packed(p) => p.view(),
        }
    }
}

fn check_plan_invariants(check: &'static str, plan: &ResourcePlan) -> Conformance {
    let check_fp = |label: &str, fp: MemoryFootprint| -> Conformance {
        for (dom, amt) in [("host", fp.host()), ("device", fp.device())] {
            if let (Some(e), Some(u)) = (amt.estimate_bytes(), amt.upper_bound_bytes())
                && u < e
            {
                return Err(fail(check, format!("{label}.{dom}: upper {u} < est {e}")));
            }
        }
        Ok(())
    };
    check_fp("context_init", plan.context_init())?;
    check_fp("prepare_peak", plan.prepare_peak())?;
    check_fp("retained", plan.retained())?;
    check_fp("eval_scratch", plan.eval_scratch())?;
    check_fp("output", plan.output())?;
    if let (Some(pp), Some(ret)) = (
        plan.prepare_peak().host().upper_bound_bytes(),
        plan.retained().host().upper_bound_bytes(),
    ) && matches!(
        plan.operation(),
        OperationKind::PrepareReference | OperationKind::PreparePatchSession
    ) && pp < ret
    {
        return Err(fail(check, format!("prepare_peak {pp} < retained {ret}")));
    }
    if matches!(
        plan.operation(),
        OperationKind::WarmEvaluate
            | OperationKind::WarmRegionEvaluate { .. }
            | OperationKind::PatchProbe { .. }
    ) && plan.retained().host().upper_bound_bytes().unwrap_or(0) != 0
    {
        return Err(fail(check, "warm/patch plan must report retained == 0"));
    }
    if plan.concurrency() == 0 {
        return Err(fail(check, "concurrency must be >= 1"));
    }
    Ok(())
}

fn sample_spec(profile: &MetricProfile) -> FrameSpec {
    let (w, h) = profile.sample_size;
    if profile.supports_linear_planar {
        let f = fixtures::linear_planar(w, h, [0, 0, 0], false).expect("fixture");
        FrameSpec::from_frame(&f.view())
    } else if profile.supports_srgb_packed {
        FrameSpec::packed(w, h, formats::RGB8_SRGB.clone())
    } else {
        FrameSpec::packed(w, h, formats::RGBF32_LINEAR.clone())
    }
}

/// Check `Metric::plan_resources` contracts (determinism, geometry/map/pixel-cap
/// admission, orientation refusal, threading ceiling, and delivery semantics).
pub fn check_resource_plan<M: Metric>(metric: &M, profile: &MetricProfile) -> Conformance {
    crate::profile(profile)?;
    let spec = sample_spec(profile);
    let q = ResourceQuery::new(spec.clone());
    let p1 =
        plan_score(metric, &q).map_err(|e| fail("resource_plan", format!("score plan: {e}")))?;
    let p2 = plan_score(metric, &q).map_err(|e| fail("resource_plan", format!("repeat: {e}")))?;
    if p1 != p2 {
        return Err(fail("resource_plan", "non-deterministic plan_resources"));
    }
    check_plan_invariants("resource_plan", &p1)?;

    // Bad dimensions, orientation, max_pixels, and empty map key must be refused.
    let mismatch = ResourceQuery::new(spec.clone())
        .with_candidate(spec.clone().with_size(spec.width() + 8, spec.height()));
    if plan_score(metric, &mismatch).map_err(|e| e.error().kind())
        != Err(ErrorKind::DimensionMismatch)
    {
        return Err(fail("resource_plan", "expected DimensionMismatch"));
    }
    let rot = ResourceQuery::new(spec.clone().with_orientation(Orientation::Rotate90));
    if plan_score(metric, &rot).map_err(|e| e.error().kind()) != Err(ErrorKind::UnsupportedInput) {
        return Err(fail(
            "resource_plan",
            "expected UnsupportedInput for Rotate90",
        ));
    }
    let capped = ResourceQuery::new(spec.clone()).with_max_pixels(1);
    if plan_score(metric, &capped).map_err(|e| e.error().kind()) != Err(ErrorKind::Resource) {
        return Err(fail("resource_plan", "expected Resource for max_pixels=1"));
    }
    let empty_map = ResourceQuery::new(spec.clone()).with_map("");
    if plan_score(metric, &empty_map).map_err(|e| e.error().kind()) != Err(ErrorKind::InvalidConfig)
    {
        return Err(fail(
            "resource_plan",
            "expected InvalidConfig for empty map",
        ));
    }
    let unknown_map = ResourceQuery::new(spec.clone()).with_map("__zenpsy_unknown_map__");
    if plan_score(metric, &unknown_map).map_err(|e| e.error().kind()) != Err(ErrorKind::NoMap) {
        return Err(fail("resource_plan", "expected NoMap for unknown map key"));
    }
    if let Some(key) = profile.expected_primary_map {
        let p_own = plan_score(
            metric,
            &ResourceQuery::new(spec.clone())
                .with_map(key)
                .with_delivery(OutputDelivery::Owned),
        )
        .map_err(|e| fail("resource_plan", format!("owned map: {e}")))?;
        let p_lend = plan_score(
            metric,
            &ResourceQuery::new(spec.clone())
                .with_map(key)
                .with_delivery(OutputDelivery::Lending),
        )
        .map_err(|e| fail("resource_plan", format!("lending map: {e}")))?;
        check_plan_invariants("resource_plan", &p_own)?;
        check_plan_invariants("resource_plan", &p_lend)?;
        if let (Some(o), Some(l)) = (
            p_own.output().host().estimate_bytes(),
            p_lend.output().host().estimate_bytes(),
        ) && o < l
        {
            return Err(fail(
                "resource_plan",
                format!("owned output {o} < lending {l}"),
            ));
        }
    }
    if let Some(supported) = profile.supports_max_threads {
        let qt = ResourceQuery::new(spec).with_max_threads(NonZeroUsize::new(1).unwrap());
        let res = plan_score(metric, &qt);
        if supported {
            if let Err(e) = res {
                return Err(fail("resource_plan", format!("max_threads=1 failed: {e}")));
            }
        } else if res.map_err(|e| e.error().kind()) != Err(ErrorKind::UnsupportedRequest) {
            return Err(fail(
                "resource_plan",
                "expected UnsupportedRequest for max_threads",
            ));
        }
    }
    Ok(())
}

/// Check `PrepareReference::plan_prepare` and `PreparedReference::plan_score`.
pub fn check_prepared_resource_plan<M: PrepareReference>(
    metric: &M,
    profile: &MetricProfile,
) -> Conformance {
    check_resource_plan(metric, profile)?;
    let frame = SampleFrame::new(profile, "prepared_resource_plan")?;
    let spec = FrameSpec::from_frame(&frame.view());
    let prep_plan = plan_prepare(metric, &ResourceQuery::new(spec.clone()))
        .map_err(|e| fail("prepared_resource_plan", format!("plan_prepare: {e}")))?;
    check_plan_invariants("prepared_resource_plan", &prep_plan)?;

    let prepared = prepare_reference(metric, &frame.view(), EvalOpts::new())
        .map_err(|e| fail("prepared_resource_plan", format!("prepare: {e}")))?;
    let q1 = ResourceQuery::new(prepared.bound_frame_spec());
    let eval1 = prepared
        .plan_score(&q1)
        .map_err(|e| fail("prepared_resource_plan", format!("plan_score: {e}")))?;
    check_plan_invariants("prepared_resource_plan", &eval1)?;
    let eval4 = prepared
        .plan_score(&q1.clone().with_concurrency(NonZeroUsize::new(4).unwrap()))
        .map_err(|e| fail("prepared_resource_plan", format!("concurrency=4: {e}")))?;
    if eval4.concurrency() != 4 {
        return Err(fail(
            "prepared_resource_plan",
            "concurrency=4 not preserved",
        ));
    }
    if let (Some(c1), Some(c4)) = (
        ResourcePlan::combined_prepare_and_eval_host(&prep_plan, &eval1, 1).upper_bound_bytes(),
        ResourcePlan::combined_prepare_and_eval_host(&prep_plan, &eval4, 4).upper_bound_bytes(),
    ) && c4 < c1
    {
        return Err(fail(
            "prepared_resource_plan",
            "combined concurrency=4 < concurrency=1",
        ));
    }
    Ok(())
}

/// Check `PrepareRegion::plan_region` and region `plan_eval`.
pub fn check_region_resource_plan<M>(metric: &M, profile: &MetricProfile) -> Conformance
where
    M: PrepareReference,
    M::Prepared: PrepareRegion,
{
    let (w, h) = profile.sample_size;
    let frame = SampleFrame::new(profile, "region_resource_plan")?;
    let prepared = prepare_reference(metric, &frame.view(), EvalOpts::new())
        .map_err(|e| fail("region_resource_plan", format!("prepare: {e}")))?;
    let rect = profile
        .region_rects
        .first()
        .copied()
        .unwrap_or_else(|| PixelRect::new(0, 0, w, h));
    let q = ResourceQuery::new(prepared.bound_frame_spec());
    let rplan = prepared
        .plan_region(rect, &q)
        .map_err(|e| fail("region_resource_plan", format!("plan_region: {e}")))?;
    check_plan_invariants("region_resource_plan", &rplan)?;
    let region = prepared
        .prepare_region(rect, EvalOpts::new())
        .map_err(|e| fail("region_resource_plan", format!("prepare_region: {e}")))?;
    let eplan = region
        .plan_score(&ResourceQuery::new(region.bound_frame_spec()))
        .map_err(|e| fail("region_resource_plan", format!("region plan_score: {e}")))?;
    check_plan_invariants("region_resource_plan", &eplan)?;
    Ok(())
}

/// Check `PreparePatchSession::plan_patch_session` and `PatchSession::plan_patch`.
pub fn check_patch_resource_plan<M>(metric: &M, profile: &MetricProfile) -> Conformance
where
    M: PrepareReference,
    M::Prepared: PreparePatchSession,
{
    let (w, h) = profile.sample_size;
    let frame = SampleFrame::new(profile, "patch_resource_plan")?;
    let prepared = prepare_reference(metric, &frame.view(), EvalOpts::new())
        .map_err(|e| fail("patch_resource_plan", format!("prepare: {e}")))?;
    let q = ResourceQuery::new(prepared.bound_frame_spec());
    let splan = prepared
        .plan_patch_session(&q)
        .map_err(|e| fail("patch_resource_plan", format!("plan_patch_session: {e}")))?;
    check_plan_invariants("patch_resource_plan", &splan)?;
    let session = prepared
        .prepare_patch_session(&frame.view(), EvalOpts::new())
        .map_err(|e| fail("patch_resource_plan", format!("prepare_patch_session: {e}")))?;
    let rect = PixelRect::new(0, 0, w.min(16), h.min(16));
    let pspec = session
        .bound_frame_spec()
        .with_size(rect.width, rect.height);
    let pplan = session
        .plan_patch(rect, &ResourceQuery::new(pspec))
        .map_err(|e| fail("patch_resource_plan", format!("plan_patch: {e}")))?;
    check_plan_invariants("patch_resource_plan", &pplan)?;
    Ok(())
}

/// Check erased `DynPrepareReference::plan_prepare_erased` matches typed planning.
pub fn check_erased_resource_plan(
    erased: &dyn DynPrepareReference,
    profile: &MetricProfile,
) -> Conformance {
    let spec = sample_spec(profile);
    let plan = erased
        .plan_prepare_erased(&ResourceQuery::new(spec))
        .map_err(|e| fail("erased_resource_plan", format!("plan_prepare_erased: {e}")))?;
    check_plan_invariants("erased_resource_plan", &plan)
}
