use crate::checks::{Snapshot, expect_error, native, same, snapshot, snapshot_ref};
use crate::fixtures::{OwnedFrame, domains};
use crate::{Conformance, Failure, MetricProfile, fail, profile};
use zenpixels::PixelRect;
use zenpsy_api::*;

/// Test a [`PrepareReference`] implementation without requiring `&mut self`:
/// verifies the prepared cache survives dropping the reference buffer, matches
/// direct warm scoring, invokes `with_evaluation` callbacks exactly once while
/// preserving callback errors, and works after `release_scratch`.
///
/// Use [`check_prepared`] instead if you have `&mut metric` and also want to
/// verify parity against one-shot [`zenpsy_api::score`].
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
/// Test a [`PrepareReference`] implementation and verify that prepared scoring
/// matches one-shot [`zenpsy_api::score`] on every supported input format.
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
/// Test a type-erased [`DynPrepareReference`] (wrapped with
/// `Erased::new(metric).enable_sync()`), verifying both regular and `Send + Sync`
/// prepared references survive dropping the reference buffer and agree.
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
/// Test a [`PrepareRegion`] implementation: concurrent tile scoring across
/// threads after dropping the reference buffer, edge/overflow/too-small region
/// rejections, map grids, and smaller region memory estimates.
///
/// Region scores are not required to match cropping both images and cold-scoring
/// them.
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

/// Test a [`PreparePatchSession`] / [`PatchSession`] implementation:
/// `with_current` matches the baseline, `probe_patch` leaves committed state
/// unchanged, `try_patch` rollback and callback errors preserve committed state,
/// `apply_patch` / commit matches full-frame scoring within `max_abs_delta`,
/// `reset_candidate` restores the baseline, and invalid patches fail cleanly.
pub fn check_patch_session<M>(metric: &M, p: &MetricProfile, max_abs_delta: f64) -> Conformance
where
    M: PrepareReference,
    M::Prepared: PreparePatchSession,
{
    profile(p)?;
    const C: &str = "patch_session";
    let (w, h) = p.sample_size;
    let pw = (w / 2).max(1);
    let ph = (h / 2).max(1);
    let rect = PixelRect::new(w / 4, h / 4, pw, ph);

    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, true, false)?;
        let d = domain.make(p.sample_size, true, true)?;
        let r_view = r.view();
        let d_view = d.view();
        let mut warm = native(prepare_reference(metric, &r_view, EvalOpts::new()), C)?;
        let mut oracle_warm = native(prepare_reference(metric, &r_view, EvalOpts::new()), C)?;
        let base_full = native(warm.score(&d_view, EvalOpts::new()), C)?;
        let base_snap = snapshot(&base_full, p, p.sample_size, C)?;
        let base_val = f64::from_bits(base_snap.scores[0].1);

        let mut sess = native(warm.prepare_patch_session(&d_view, EvalOpts::new()), C)?;
        if p.is_deterministic && !sess.is_deterministic() {
            return Err(fail(
                C,
                "patch session does not advertise declared determinism",
            ));
        }

        // Current matches baseline.
        let mut cur = None;
        native(
            sess.with_current(&mut |e| {
                cur = e.primary_score().map(|s| s.value);
                Ok(())
            }),
            C,
        )?;
        let cur_val = cur.ok_or_else(|| fail(C, "missing primary score from with_current"))?;
        if (cur_val - base_val).abs() > max_abs_delta {
            return Err(fail(
                C,
                format!("with_current {cur_val} != warm baseline {base_val} (tol {max_abs_delta})"),
            ));
        }

        // Build rect matrix clamped to `sample_size`:
        // {even interior, odd interior, right/bottom edge, 1x1 interior, full frame}.
        let clamp_rect = |x: u32, y: u32, rw: u32, rh: u32| -> PixelRect {
            let cx = x.min(w.saturating_sub(1));
            let cy = y.min(h.saturating_sub(1));
            let cw = rw.max(1).min(w - cx);
            let ch = rh.max(1).min(h - cy);
            PixelRect::new(cx, cy, cw, ch)
        };
        let rect_even = rect;
        let rect_odd = clamp_rect(7.min(w / 2), 5.min(h / 2), 13.min(w), 11.min(h));
        let rect_edge = clamp_rect(w.saturating_sub(9), h.saturating_sub(7), 9, 7);
        let rect_1x1 = clamp_rect(11.min(w - 1), 13.min(h - 1), 1, 1);
        let rect_full = PixelRect::new(0, 0, w, h);

        // Helper: verify incremental evaluation agrees with full-frame warm recompute
        // on the spliced candidate `expected_frame`.
        let check_oracle = |warm: &mut PreparedReference<M::Prepared>,
                            expected_frame: &OwnedFrame,
                            got_snap: &Snapshot,
                            label: &str|
         -> Result<f64, Failure> {
            let oracle_eval = native(warm.score(&expected_frame.view(), EvalOpts::new()), C)?;
            let oracle_snap = snapshot(&oracle_eval, p, p.sample_size, C)?;
            if got_snap.scores.len() != oracle_snap.scores.len()
                || got_snap
                    .scores
                    .iter()
                    .zip(&oracle_snap.scores)
                    .any(|((k1, _), (k2, _))| k1 != k2)
            {
                return Err(fail(
                    C,
                    format!("{label}: score keys differ from full-frame splice oracle"),
                ));
            }
            let got_primary = f64::from_bits(got_snap.scores[0].1);
            let oracle_primary = f64::from_bits(oracle_snap.scores[0].1);
            if (got_primary - oracle_primary).abs() > max_abs_delta {
                return Err(fail(
                    C,
                    format!(
                        "{label}: incremental {got_primary} != splice oracle {oracle_primary} (tol {max_abs_delta})"
                    ),
                ));
            }
            Ok(oracle_primary)
        };

        // Patch from reference over `rect_even` (also tested across the full rect matrix).
        let patch_ref = native(r_view.crop(rect_even), C)?;

        // Out-of-bounds patch refused before mutation.
        let oob = PixelRect::new(w, 0, 1, 1);
        expect_error(
            sess.probe_patch(oob, &patch_ref, EvalOpts::new()),
            ErrorKind::DimensionMismatch,
            C,
            "oob patch",
        )?;

        // Verify speculative `probe_patch` against full-frame splice oracle across all 5 geometries.
        let mut probed_even_val = 0.0;
        let probe_cases: [(&str, PixelRect, bool); 5] = [
            ("even interior", rect_even, true),
            ("odd interior", rect_odd, false),
            ("right/bottom edge", rect_edge, false),
            ("1x1 interior", rect_1x1, false),
            ("full frame", rect_full, true),
        ];
        for (label, case_rect, check_improves) in probe_cases {
            let case_patch = native(r_view.crop(case_rect), C)?;
            let mut spliced = d.clone();
            spliced.splice_rect(case_rect, &r)?;
            let probed = native(sess.probe_patch(case_rect, &case_patch, EvalOpts::new()), C)?;
            let probed_snap = snapshot(&probed, p, p.sample_size, C)?;
            let probed_val = f64::from_bits(probed_snap.scores[0].1);
            check_oracle(
                &mut oracle_warm,
                &spliced,
                &probed_snap,
                &format!("probe {label}"),
            )?;
            if check_improves {
                let improved = match base_snap.scores[0].0.direction() {
                    Direction::Higher => probed_val > base_val,
                    Direction::Lower => probed_val < base_val,
                    _ => true,
                };
                if !improved && (probed_val - base_val).abs() <= max_abs_delta {
                    return Err(fail(
                        C,
                        format!(
                            "probe {label} replacing candidate with reference did not improve score ({base_val} -> {probed_val})"
                        ),
                    ));
                }
            }
            if label == "even interior" {
                probed_even_val = probed_val;
            }
            let mut after_probe = None;
            native(
                sess.with_current(&mut |e| {
                    after_probe = e.primary_score().map(|s| s.value);
                    Ok(())
                }),
                C,
            )?;
            if after_probe.map(f64::to_bits) != Some(cur_val.to_bits()) {
                return Err(fail(
                    C,
                    format!("probe_patch ({label}) mutated committed session score"),
                ));
            }
        }
        let probed_val = probed_even_val;

        // Transactional rollback preserves committed state bit-for-bit.
        let mut tried_val = None;
        let dec = native(
            sess.try_patch(rect_even, &patch_ref, EvalOpts::new(), &mut |e| {
                tried_val = e.primary_score().map(|s| s.value);
                Ok(PatchDecision::Rollback)
            }),
            C,
        )?;
        if dec != PatchDecision::Rollback {
            return Err(fail(C, "try_patch did not return Rollback"));
        }
        let tried_val = tried_val.ok_or_else(|| fail(C, "missing try_patch primary score"))?;
        if (tried_val - probed_val).abs() > max_abs_delta {
            return Err(fail(
                C,
                format!("try_patch {tried_val} != probe_patch {probed_val}"),
            ));
        }
        let mut after_rb = None;
        native(
            sess.with_current(&mut |e| {
                after_rb = e.primary_score().map(|s| s.value);
                Ok(())
            }),
            C,
        )?;
        if after_rb.map(f64::to_bits) != Some(cur_val.to_bits()) {
            return Err(fail(C, "try_patch Rollback altered committed score"));
        }

        // Consumer error forces rollback and propagates original error.
        let err = sess.try_patch(rect_even, &patch_ref, EvalOpts::new(), &mut |_| {
            zenpsy_api::fail(
                MetricError::new(ErrorKind::UnsupportedRequest).with_message("patch-sentinel"),
            )
        });
        match err {
            Err(e)
                if e.error().kind() == ErrorKind::UnsupportedRequest
                    && e.error().message() == Some("patch-sentinel") => {}
            other => {
                return Err(fail(
                    C,
                    format!("try_patch consumer error mismatch: {other:?}"),
                ));
            }
        }
        let mut after_err = None;
        native(
            sess.with_current(&mut |e| {
                after_err = e.primary_score().map(|s| s.value);
                Ok(())
            }),
            C,
        )?;
        if after_err.map(f64::to_bits) != Some(cur_val.to_bits()) {
            return Err(fail(C, "try_patch error altered committed score"));
        }

        // 3 successive overlapping commits checked against cumulative splice oracle (no drift).
        let mut live_spliced = d.clone();
        let commit_rects = [
            ("commit 1 (even)", rect_even),
            ("commit 2 (odd overlap)", rect_odd),
            ("commit 3 (edge overlap)", rect_edge),
        ];
        for (i, (label, crect)) in commit_rects.into_iter().enumerate() {
            let cpatch = native(r_view.crop(crect), C)?;
            live_spliced.splice_rect(crect, &r)?;
            if i == 0 {
                let dec = native(
                    sess.try_patch(crect, &cpatch, EvalOpts::new(), &mut |_| {
                        Ok(PatchDecision::Commit)
                    }),
                    C,
                )?;
                if dec != PatchDecision::Commit {
                    return Err(fail(C, "try_patch did not return Commit"));
                }
                let mut committed_snap = None;
                native(
                    sess.with_current(&mut |e| {
                        committed_snap = Some(snapshot_ref(e, p, p.sample_size, C));
                        Ok(())
                    }),
                    C,
                )?;
                let committed_snap =
                    committed_snap.ok_or_else(|| fail(C, "missing committed snapshot"))??;
                let committed_val = f64::from_bits(committed_snap.scores[0].1);
                if (committed_val - probed_val).abs() > max_abs_delta {
                    return Err(fail(
                        C,
                        format!("committed {committed_val} != probed {probed_val}"),
                    ));
                }
                check_oracle(&mut oracle_warm, &live_spliced, &committed_snap, label)?;
            } else {
                let applied = native(sess.apply_patch(crect, &cpatch, EvalOpts::new()), C)?;
                let applied_snap = snapshot(&applied, p, p.sample_size, C)?;
                check_oracle(&mut oracle_warm, &live_spliced, &applied_snap, label)?;
            }
        }

        // Reset restores baseline score.
        let reset = native(sess.reset_candidate(&d_view, EvalOpts::new()), C)?;
        let reset_val = f64::from_bits(snapshot(&reset, p, p.sample_size, C)?.scores[0].1);
        if (reset_val - base_val).abs() > max_abs_delta {
            return Err(fail(
                C,
                format!("reset_candidate {reset_val} != baseline {base_val}"),
            ));
        }
        sess.release_scratch();
    }
    Ok(())
}
