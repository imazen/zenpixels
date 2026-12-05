use crate::checks::{expect_error, native, same, snapshot, snapshot_ref};
use crate::fixtures::domains;
use crate::{Conformance, MetricProfile, fail, profile};
use zenpixels::PixelRect;
use zenpsy_api::*;

/// Check owned source-poison resilience, native/wrapped warm parity, exactly-once
/// lending, original consumer errors/traces and scratch release. No Send, Sync or
/// Clone bound is imposed. [`check_prepared`] additionally compares one-shot scores.
pub fn check_prepared_reference<M: PrepareReference>(metric: &M, p: &MetricProfile) -> Conformance {
    profile(p)?;
    const C: &str = "prepared_reference";
    let (w, h) = p.sample_size;
    if metric
        .reference_memory(w, h)
        .is_some_and(|m| m.persistent_bytes == 0)
    {
        return Err(fail(C, "reported zero persistent reference bytes"));
    }
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, true, false)?;
        let d = domain.make(p.sample_size, true, true)?;
        let mut raw = native(metric.warm_reference(&r.view(), EvalOpts::new()), C)?;
        let baseline = native(raw.evaluate(&d.view(), EvalOpts::new()), C)?;
        let baseline = snapshot(&baseline, p, p.sample_size, C)?;
        if !baseline.maps.is_empty() {
            return Err(fail(C, "prepared score-only native hook leaked maps"));
        }
        let mut warm = native(prepare_reference(metric, &r.view(), EvalOpts::new()), C)?;
        if p.is_deterministic && !warm.is_deterministic() {
            return Err(fail(
                C,
                "prepared cache does not advertise declared determinism",
            ));
        }
        r.poison_and_drop();
        let out = native(warm.score(&d.view(), EvalOpts::new()), C)?;
        same(&baseline, &snapshot(&out, p, p.sample_size, C)?, p, C)?;
        let opts = if let Some(key) = p.expected_primary_map {
            EvalOpts::new().with_map(key)
        } else {
            EvalOpts::new()
        };
        let expected = native(warm.score(&d.view(), opts), C)?;
        let expected = snapshot(&expected, p, p.sample_size, C)?;
        let mut calls = 0;
        let mut lent = None;
        native(
            warm.with_evaluation(&d.view(), opts, &mut |view| {
                calls += 1;
                lent = Some(snapshot_ref(view, p, p.sample_size, C));
                Ok(())
            }),
            C,
        )?;
        if calls != 1 {
            return Err(fail(C, format!("lending invoked consumer {calls} times")));
        }
        let lent = lent.ok_or_else(|| fail(C, "missing lent assessment"))??;
        same(&expected, &lent, p, C)?;
        let mut sentinel = Some(whereat::at(
            MetricError::new(ErrorKind::UnsupportedRequest)
                .with_metric("testkit-consumer")
                .with_message("consumer sentinel"),
        ));
        let origin = sentinel
            .as_ref()
            .expect("sentinel")
            .frames()
            .filter_map(|f| f.location().map(|l| (l.file(), l.line())))
            .collect::<Vec<_>>();
        let mut calls = 0;
        let err = warm.with_evaluation(&d.view(), opts, &mut |_| {
            calls += 1;
            Err(sentinel.take().expect("first consumer invocation"))
        });
        match err {
            Err(e)
                if calls == 1
                    && e.error().kind() == ErrorKind::UnsupportedRequest
                    && e.error().metric() == Some("testkit-consumer")
                    && e.error().message() == Some("consumer sentinel") =>
            {
                let after = e
                    .frames()
                    .filter_map(|f| f.location().map(|l| (l.file(), l.line())))
                    .collect::<Vec<_>>();
                if !after.starts_with(&origin) {
                    return Err(fail(C, "consumer origin trace was replaced"));
                }
            }
            _ => {
                return Err(fail(
                    C,
                    "consumer failure was swallowed, replaced or repeated",
                ));
            }
        }
        warm.release_scratch();
        let after = native(warm.score(&d.view(), EvalOpts::new()), C)?;
        same(&baseline, &snapshot(&after, p, p.sample_size, C)?, p, C)?;
    }
    Ok(())
}
/// Run typed preparation checks and compare each prepared result with an actual
/// one-shot operation. A mutable borrow permits cold scoring without Clone/Send.
pub fn check_prepared<M: PrepareReference>(metric: &mut M, p: &MetricProfile) -> Conformance {
    check_prepared_reference(metric, p)?;
    const C: &str = "prepared_cold_parity";
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, false, false)?;
        let d = domain.make(p.sample_size, false, true)?;
        for opts in core::iter::once(EvalOpts::new()).chain(
            p.expected_primary_map
                .map(|key| EvalOpts::new().with_map(key)),
        ) {
            let cold = native(score(metric, &r.view(), &d.view(), opts), C)?;
            let mut warm = native(prepare_reference(metric, &r.view(), opts), C)?;
            let prepared = native(warm.score(&d.view(), opts), C)?;
            same(
                &snapshot(&cold, p, p.sample_size, C)?,
                &snapshot(&prepared, p, p.sample_size, C)?,
                p,
                C,
            )?;
        }
    }
    Ok(())
}
/// Check opt-in erased preparation, including actual sync output, without
/// requiring the factory itself to be Send/Sync. Select `.enable_sync()` first.
pub fn check_prepared_erased(metric: &dyn DynPrepareReference, p: &MetricProfile) -> Conformance {
    profile(p)?;
    const C: &str = "prepared_erased";
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, false, false)?;
        let d = domain.make(p.sample_size, false, true)?;
        let mut normal = native(metric.warm_reference_erased(&r.view(), EvalOpts::new()), C)?;
        let mut synced=native(metric.warm_reference_erased_sync(&r.view(),EvalOpts::new()).ok_or_else(||fail(C,"sync capability unavailable; select enable_sync on a Send+Sync native cache"))?,C)?;
        r.poison_and_drop();
        let normal = native(normal.evaluate(&d.view(), EvalOpts::new()), C)?;
        let synced = native(synced.evaluate(&d.view(), EvalOpts::new()), C)?;
        same(
            &snapshot(&normal, p, p.sample_size, C)?,
            &snapshot(&synced, p, p.sample_size, C)?,
            p,
            C,
        )?;
    }
    Ok(())
}
fn rects(p: &MetricProfile) -> Vec<PixelRect> {
    if !p.region_rects.is_empty() {
        return p.region_rects.clone();
    }
    let (w, h) = p.sample_size;
    let (mw, mh) = p.min_size;
    vec![
        PixelRect::new(0, 0, w, h),
        PixelRect::new(0, 0, mw, mh),
        PixelRect::new(w - mw, h - mh, mw, mh),
    ]
}
/// Check borrowed regions after source poison/drop, concurrent shared-parent
/// evaluation, edge rectangles, invalid bounds/overflow/subminimum requests,
/// native map grids and strictly smaller declared region-cache memory.
/// Region scores are not assumed equal to freshly recomputed crop scores.
pub fn check_prepare_region<M: PrepareReference>(metric: &M, p: &MetricProfile) -> Conformance
where
    M::Prepared: PrepareRegion + Sync,
{
    profile(p)?;
    const C: &str = "prepare_region";
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, true, false)?;
        let d = domain.make(p.sample_size, true, true)?;
        let parent = native(prepare_reference(metric, &r.view(), EvalOpts::new()), C)?;
        let rectangles = rects(p);
        let mut baselines = Vec::new();
        for rect in &rectangles {
            let crop = d.crop(*rect)?;
            let mut child = native(parent.prepare_region(*rect, EvalOpts::new()), C)?;
            let out = native(child.score(&crop, EvalOpts::new()), C)?;
            let base = snapshot(&out, p, (rect.width, rect.height), C)?;
            if !base.maps.is_empty() {
                return Err(fail(C, "region score-only leaked maps"));
            }
            baselines.push(base);
            if let (Some(a), Some(b)) = (
                metric.reference_memory(p.sample_size.0, p.sample_size.1),
                parent.region_memory(rect.width, rect.height),
            ) && b.persistent_bytes >= a.persistent_bytes
            {
                return Err(fail(
                    C,
                    "region memory estimate is not smaller than parent cache",
                ));
            }
            if let Some(key) = p.expected_primary_map {
                let out = native(child.score(&crop, EvalOpts::new().with_map(key)), C)?;
                let maps = snapshot(&out, p, (rect.width, rect.height), C)?;
                if !maps.maps.iter().any(|m| m.0.key() == key) {
                    return Err(fail(C, "region omitted requested map"));
                }
            }
        }
        r.poison_and_drop();
        let threaded = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..2 {
                let parent = &parent;
                let d = &d;
                let rectangles = &rectangles;
                let baselines = &baselines;
                handles.push(scope.spawn(move || -> Conformance {
                    for (rect, baseline) in rectangles.iter().zip(baselines) {
                        let mut region = native(parent.prepare_region(*rect, EvalOpts::new()), C)?;
                        let out = native(region.score(&d.crop(*rect)?, EvalOpts::new()), C)?;
                        same(
                            baseline,
                            &snapshot(&out, p, (rect.width, rect.height), C)?,
                            p,
                            C,
                        )?;
                    }
                    Ok(())
                }));
            }
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| fail(C, "region worker panicked"))??;
            }
            Ok(())
        });
        threaded?;
        let (w, h) = p.sample_size;
        for rect in [
            PixelRect::new(w, 0, 1, 1),
            PixelRect::new(0, h, 1, 1),
            PixelRect::new(u32::MAX, 0, 2, 1),
            PixelRect::new(0, u32::MAX, 1, 2),
        ] {
            expect_error(
                parent.prepare_region(rect, EvalOpts::new()),
                ErrorKind::DimensionMismatch,
                C,
                rect,
            )?;
        }
        for rect in [PixelRect::new(0, 0, 0, 1), PixelRect::new(0, 0, 1, 0)] {
            expect_error(
                parent.prepare_region(rect, EvalOpts::new()),
                ErrorKind::InvalidInput,
                C,
                rect,
            )?;
        }
        for (width, height) in [
            (p.min_size.0.saturating_sub(1), p.min_size.1),
            (p.min_size.0, p.min_size.1.saturating_sub(1)),
        ]
        .into_iter()
        .filter(|(w, h)| *w > 0 && *h > 0)
        {
            expect_error(
                parent.prepare_region(PixelRect::new(0, 0, width, height), EvalOpts::new()),
                ErrorKind::TooSmall,
                C,
                "subminimum region",
            )?;
        }
        for rect in &p.invalid_region_rects {
            match parent.prepare_region(*rect, EvalOpts::new()) {
                Err(e)
                    if matches!(
                        e.error().kind(),
                        ErrorKind::InvalidInput
                            | ErrorKind::DimensionMismatch
                            | ErrorKind::TooSmall
                            | ErrorKind::UnsupportedInput
                    ) => {}
                _ => {
                    return Err(fail(
                        C,
                        format!("extra invalid region was accepted or misclassified: {rect:?}"),
                    ));
                }
            }
        }
    }
    Ok(())
}
/// Convenience alias for the shared-parent region conformance suite.
pub fn check_regions<M: PrepareReference>(metric: &M, p: &MetricProfile) -> Conformance
where
    M::Prepared: PrepareRegion + Sync,
{
    check_prepare_region(metric, p)
}

/// Add one-shot parity to immutable factory checks using a caller's identically
/// configured cold operation. This avoids Clone/Send/Sync bounds or interior
/// mutation of `metric`; use [`check_prepared`] when a mutable factory is available.
pub fn check_prepared_reference_with_cold<M: PrepareReference>(
    metric: &M,
    p: &MetricProfile,
    mut cold: impl FnMut(&FrameView<'_>, &FrameView<'_>, EvalOpts<'_>) -> MetricResult<M::Output>,
) -> Conformance {
    check_prepared_reference(metric, p)?;
    const C: &str = "prepared_cold_oracle";
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, false, false)?;
        let d = domain.make(p.sample_size, false, true)?;
        for opts in core::iter::once(EvalOpts::new()).chain(
            p.expected_primary_map
                .map(|key| EvalOpts::new().with_map(key)),
        ) {
            let expected = native(cold(&r.view(), &d.view(), opts), C)?;
            let mut warm = native(prepare_reference(metric, &r.view(), opts), C)?;
            let out = native(warm.score(&d.view(), opts), C)?;
            same(
                &snapshot(&expected, p, p.sample_size, C)?,
                &snapshot(&out, p, p.sample_size, C)?,
                p,
                C,
            )?;
        }
    }
    Ok(())
}
