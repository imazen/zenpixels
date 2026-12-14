use crate::fixtures::{self, domains};
use crate::{Conformance, Failure, MetricProfile, fail, profile};
use zenpsy_api::*;

pub(crate) type Scalars = Vec<(ScoreSpec, u64)>;
pub(crate) type Maps = Vec<(
    ScoreSpec,
    zenpixels::PlaneFormat,
    MapGrid,
    u32,
    u32,
    Vec<u8>,
)>;
#[derive(Debug, PartialEq)]
pub(crate) struct Snapshot {
    pub(crate) scores: Scalars,
    pub(crate) maps: Maps,
}
pub(crate) fn native<T>(r: MetricResult<T>, check: &'static str) -> Result<T, Failure> {
    r.map_err(|e| fail(check, format!("native failure: {e:?}")))
}
pub(crate) fn expect_error<T>(
    r: MetricResult<T>,
    kind: ErrorKind,
    check: &'static str,
    context: impl core::fmt::Debug,
) -> Conformance {
    match r {
        Err(e) if e.error().kind() == kind => Ok(()),
        Err(e) => Err(fail(
            check,
            format!("{context:?}: expected {kind:?}, got {e:?}"),
        )),
        Ok(_) => Err(fail(
            check,
            format!("{context:?}: expected {kind:?}, got success"),
        )),
    }
}
pub(crate) fn snapshot(
    e: &impl Evaluation,
    p: &MetricProfile,
    size: (u32, u32),
    check: &'static str,
) -> Result<Snapshot, Failure> {
    snapshot_ref(&EvaluationRef::new(e), p, size, check)
}
pub(crate) fn snapshot_ref(
    e: &EvaluationRef<'_>,
    p: &MetricProfile,
    size: (u32, u32),
    check: &'static str,
) -> Result<Snapshot, Failure> {
    let mut scores = Vec::new();
    let mut maps = Vec::new();
    let mut error = None;
    let mut bytes = 0usize;
    e.visit_scores(|s| {
        if error.is_some() {
            return;
        }
        if scores.len() >= 4096
            || s.spec.key().is_empty()
            || scores
                .iter()
                .any(|(spec, _): &(ScoreSpec, u64)| spec.key() == s.spec.key())
            || !(s.value.is_finite() || (s.value == f64::INFINITY && s.spec.positive_infinity()))
        {
            error = Some(fail(
                check,
                "empty/duplicate/nonfinite scalar or >4096 scalar budget",
            ));
            return;
        }
        scores.push((s.spec.clone(), s.value.to_bits()));
    });
    if let Some(e) = error {
        return Err(e);
    }
    if scores.is_empty() {
        return Err(fail(check, "empty native scalar set"));
    }
    if !p.expected_scalar_keys.is_empty()
        && scores.iter().map(|(s, _)| s.key()).collect::<Vec<_>>() != p.expected_scalar_keys
    {
        return Err(fail(check, format!("unexpected scalar keys: {scores:?}")));
    }
    e.visit_maps(|m| {
        if error.is_some() {
            return;
        }
        if maps.len() >= 1024
            || m.spec.key().is_empty()
            || maps
                .iter()
                .any(|v: &(ScoreSpec, _, _, _, _, _)| v.0.key() == m.spec.key())
            || m.width() == 0
            || m.height() == 0
            || (m.grid.input_width(), m.grid.input_height()) != size
            || m.grid.cell_width() == 0
            || m.grid.cell_height() == 0
        {
            error = Some(fail(
                check,
                "invalid/duplicate map key, geometry, or >1024 maps",
            ));
            return;
        }
        let len = m.values.row(0).len().checked_mul(m.height() as usize);
        let total = len.and_then(|n| bytes.checked_add(n));
        if total.is_none_or(|n| n > 64 * 1024 * 1024) {
            error = Some(fail(check, "map witness exceeds 64 MiB evidence budget"));
            return;
        }
        bytes = total.unwrap_or(bytes);
        let values = (0..m.height())
            .flat_map(|y| m.values.row(y).iter().copied())
            .collect();
        maps.push((
            m.spec.clone(),
            m.values.format(),
            m.grid,
            m.width(),
            m.height(),
            values,
        ));
    });
    if let Some(e) = error {
        return Err(e);
    }
    Ok(Snapshot { scores, maps })
}
pub(crate) fn same(
    a: &Snapshot,
    b: &Snapshot,
    p: &MetricProfile,
    check: &'static str,
) -> Conformance {
    if p.is_deterministic && a != b {
        return Err(fail(
            check,
            format!("native descriptors, scalar bits or active map bytes changed: {a:?} != {b:?}"),
        ));
    }
    Ok(())
}
/// Verify stable metric identity, valid unique score keys, declared perfect
/// values on identical image pairs, and bit-identical repeat results at normal,
/// odd, and minimum sizes. (Called automatically by [`check_metric`].)
pub fn check_identity_and_scores<M: Metric>(metric: &mut M, p: &MetricProfile) -> Conformance {
    profile(p)?;
    const C: &str = "identity_and_scores";
    let id = metric.id();
    if id.family().is_empty() || id.implementation().crate_name().is_empty() {
        return Err(fail(C, "empty metric identity"));
    }
    if let Some(min) = metric.min_size()
        && min != p.min_size
    {
        return Err(fail(
            C,
            format!(
                "declared min_size {min:?} disagrees with profile {:?}",
                p.min_size
            ),
        ));
    }
    let declared_scores = metric.score_specs().to_vec();
    for (i, spec) in declared_scores.iter().enumerate() {
        if spec.key().is_empty() || declared_scores[..i].iter().any(|s| s.key() == spec.key()) {
            return Err(fail(C, "empty or duplicate declared score_specs key"));
        }
    }
    for (domain, supported) in domains(p).filter(|(_, v)| *v) {
        let _ = supported;
        for size in [
            (64.max(p.min_size.0), 64.max(p.min_size.1)),
            (67.max(p.min_size.0), 53.max(p.min_size.1)),
            p.min_size,
            p.sample_size,
        ] {
            let r = domain.make(size, false, false)?;
            let d = domain.make(size, false, true)?;
            let out = native(score(metric, &r.view(), &d.view(), EvalOpts::new()), C)?;
            let a = snapshot(&out, p, size, C)?;
            if !declared_scores.is_empty() {
                let emitted: Vec<&ScoreSpec> = a.scores.iter().map(|(s, _)| s).collect();
                let expected: Vec<&ScoreSpec> = declared_scores.iter().collect();
                if emitted != expected {
                    return Err(fail(
                        C,
                        format!(
                            "emitted score specs {emitted:?} != declared score_specs {expected:?}"
                        ),
                    ));
                }
            }
            let b = native(score(metric, &r.view(), &d.view(), EvalOpts::new()), C)?;
            same(&a, &snapshot(&b, p, size, C)?, p, C)?;
            let identity = native(score(metric, &r.view(), &r.view(), EvalOpts::new()), C)?;
            for s in identity.scores() {
                if s.spec.perfect().is_some_and(|v| v != s.value) {
                    return Err(fail(
                        C,
                        format!(
                            "{}: identical pair {} != perfect {:?}",
                            s.spec.key(),
                            s.value,
                            s.spec.perfect()
                        ),
                    ));
                }
            }
            if metric.id() != id {
                return Err(fail(C, "metric identity changed during scoring"));
            }
        }
    }
    Ok(())
}
/// Verify supported formats succeed, unsupported formats fail with
/// `UnsupportedInput`, unapplied EXIF rotations and `NaN`/Inf pixels fail,
/// below-minimum sizes fail with `TooSmall`, and filling unused row stride
/// padding with junk (`0xA5` / `NaN`) does not change the score. (Called
/// automatically by [`check_metric`].)
pub fn check_input_admission<M: Metric>(metric: &mut M, p: &MetricProfile) -> Conformance {
    profile(p)?;
    const C: &str = "input_admission";
    for (domain, supported) in domains(p) {
        let r = domain.make(p.sample_size, false, false)?;
        let d = domain.make(p.sample_size, false, true)?;
        if !supported {
            expect_error(
                score(metric, &r.view(), &d.view(), EvalOpts::new()),
                ErrorKind::UnsupportedInput,
                C,
                domain,
            )?;
            continue;
        }
        let a = native(score(metric, &r.view(), &d.view(), EvalOpts::new()), C)?;
        let baseline = snapshot(&a, p, p.sample_size, C)?;
        for o in fixtures::NON_IDENTITY_ORIENTATIONS {
            let bad = domain.make(p.sample_size, false, false)?.oriented(o);
            // The checked facade itself rejects orientation; call the hook too
            // so it cannot mask a native admission bug.
            expect_error(
                metric.evaluate(&bad.view(), &d.view(), EvalOpts::new()),
                ErrorKind::UnsupportedInput,
                C,
                (domain, o, "reference"),
            )?;
            expect_error(
                metric.evaluate(&r.view(), &bad.view(), EvalOpts::new()),
                ErrorKind::UnsupportedInput,
                C,
                (domain, o, "candidate"),
            )?;
        }
        for tiny in [
            (p.min_size.0.saturating_sub(1), p.min_size.1),
            (p.min_size.0, p.min_size.1.saturating_sub(1)),
        ]
        .into_iter()
        .filter(|(w, h)| *w > 0 && *h > 0)
        {
            let a = domain.make(tiny, false, false)?;
            expect_error(
                score(metric, &a.view(), &a.view(), EvalOpts::new()),
                ErrorKind::TooSmall,
                C,
                (domain, tiny),
            )?;
        }
        let other = domain.make((p.sample_size.0 + 1, p.sample_size.1), false, true)?;
        expect_error(
            score(metric, &r.view(), &other.view(), EvalOpts::new()),
            ErrorKind::DimensionMismatch,
            C,
            domain,
        )?;
        let pixels = u64::from(p.sample_size.0) * u64::from(p.sample_size.1);
        expect_error(
            score(
                metric,
                &r.view(),
                &d.view(),
                EvalOpts::new().with_max_pixels(pixels - 1),
            ),
            ErrorKind::Resource,
            C,
            domain,
        )?;
        if let Some(support) = p.supports_max_threads {
            let out = score(
                metric,
                &r.view(),
                &d.view(),
                EvalOpts::new().with_max_threads(core::num::NonZeroUsize::MIN),
            );
            if support {
                let out = native(out, C)?;
                same(&baseline, &snapshot(&out, p, p.sample_size, C)?, p, C)?;
            } else {
                expect_error(out, ErrorKind::UnsupportedRequest, C, "max_threads=1")?;
            }
        }
        let rp = domain.make(p.sample_size, true, false)?;
        let dp = domain.make(p.sample_size, true, true)?;
        for (a, b) in [(&rp, &d), (&r, &dp), (&rp, &dp)] {
            let out = native(score(metric, &a.view(), &b.view(), EvalOpts::new()), C)?;
            same(&baseline, &snapshot(&out, p, p.sample_size, C)?, p, C)?;
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad = match domain {
                fixtures::Domain::Srgb => continue,
                fixtures::Domain::Linear => fixtures::OwnedFrame::Packed(
                    fixtures::nonfinite_packed(p.sample_size.0, p.sample_size.1, value)?,
                ),
                fixtures::Domain::Planar => fixtures::OwnedFrame::Planar(
                    fixtures::nonfinite_planar(p.sample_size.0, p.sample_size.1, value)?,
                ),
            };
            expect_error(
                score(metric, &bad.view(), &d.view(), EvalOpts::new()),
                ErrorKind::InvalidInput,
                C,
                (domain, "reference nonfinite"),
            )?;
            expect_error(
                score(metric, &r.view(), &bad.view(), EvalOpts::new()),
                ErrorKind::InvalidInput,
                C,
                (domain, "candidate nonfinite"),
            )?;
        }
    }
    Ok(())
}
/// Verify that score-only calls emit no heatmaps, requesting the declared
/// primary map returns it with valid geometry, requesting an unknown map fails
/// with `NoMap`, and `EvalOpts::with_native_map()` returns valid unique maps.
/// (Called automatically by [`check_metric`].)
pub fn check_maps_and_score_only<M: Metric>(metric: &mut M, p: &MetricProfile) -> Conformance {
    profile(p)?;
    const C: &str = "maps_and_score_only";
    if metric.primary_map_key() != p.expected_primary_map {
        return Err(fail(C, "headline map declaration disagrees with profile"));
    }
    let declared_maps = metric.map_specs().to_vec();
    for (i, spec) in declared_maps.iter().enumerate() {
        if spec.key().is_empty() || declared_maps[..i].iter().any(|s| s.key() == spec.key()) {
            return Err(fail(C, "empty or duplicate declared map_specs key"));
        }
    }
    if !declared_maps.is_empty() {
        let Some(primary) = metric.primary_map_key() else {
            return Err(fail(C, "non-empty map_specs without primary_map_key"));
        };
        if !declared_maps.iter().any(|s| s.key() == primary) {
            return Err(fail(C, "primary_map_key absent from declared map_specs"));
        }
    }
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, false, false)?;
        let d = domain.make(p.sample_size, false, true)?;
        let out = native(metric.evaluate(&r.view(), &d.view(), EvalOpts::new()), C)?;
        let a = snapshot(&out, p, p.sample_size, C)?;
        if !a.maps.is_empty() {
            return Err(fail(C, "score-only evaluation leaked common maps"));
        }
        expect_error(
            metric.evaluate(
                &r.view(),
                &d.view(),
                EvalOpts::new().with_map("__zenpsy_testkit_unknown_map__"),
            ),
            ErrorKind::NoMap,
            C,
            domain,
        )?;
        let all = metric.evaluate(&r.view(), &d.view(), EvalOpts::new().with_native_map());
        if let Some(key) = p.expected_primary_map {
            let all = native(all, C)?;
            let all = snapshot(&all, p, p.sample_size, C)?;
            let primary = all
                .maps
                .iter()
                .find(|m| m.0.key() == key)
                .ok_or_else(|| fail(C, "all-map output lacks the declared primary"))?;
            for spec in &declared_maps {
                if !all.maps.iter().any(|m| &m.0 == spec) {
                    return Err(fail(
                        C,
                        format!("all-map output lacks declared map spec {spec:?}"),
                    ));
                }
            }
            let named = native(
                metric.evaluate(&r.view(), &d.view(), EvalOpts::new().with_map(key)),
                C,
            )?;
            let named = snapshot(&named, p, p.sample_size, C)?;
            let selected = named
                .maps
                .iter()
                .find(|m| m.0.key() == key)
                .ok_or_else(|| fail(C, "named map was silently omitted"))?;
            if p.is_deterministic
                && (selected != primary || named.scores != a.scores || all.scores != a.scores)
            {
                return Err(fail(
                    C,
                    "diagnostic selection changed native score/map bits or grid",
                ));
            }
        } else {
            match all {
                Ok(out) => {
                    if !snapshot(&out, p, p.sample_size, C)?.maps.is_empty() {
                        return Err(fail(C, "undeclared map capability"));
                    }
                }
                Err(e)
                    if matches!(
                        e.error().kind(),
                        ErrorKind::NoMap | ErrorKind::UnsupportedRequest
                    ) => {}
                Err(e) => return Err(fail(C, format!("unexpected diagnostic refusal: {e:?}"))),
            }
        }
    }
    Ok(())
}
/// Verify declared spatial-map normalization and geometric partition conservation
/// on emitted [`MapView`]s:
/// - For every ordered finite-perfect map, partitioning the frame into disjoint
///   `8×8` (plus partial edge) tiles via [`MapView::mean_rect_density`] conserves
///   the full-frame area-weighted mean density within `1e-6` relative tolerance.
/// - When a map declares [`MapNormalization::AdditiveShare`] alongside a
///   [`ScoreScale::LinearEnergy`] scalar, the area-normalized full-frame mean
///   density matches that linear energy loss within `1e-3` relative tolerance
///   (confirming `Σ_cell loss(c) ≈ E`).
pub fn check_map_semantics<M: Metric>(metric: &mut M, p: &MetricProfile) -> Conformance {
    profile(p)?;
    const C: &str = "map_semantics";
    if p.expected_primary_map.is_none() {
        return Ok(());
    }
    let (w, h) = p.sample_size;
    let full = zenpixels::PixelRect {
        x: 0,
        y: 0,
        width: w,
        height: h,
    };
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, false, false)?;
        let d = domain.make(p.sample_size, false, true)?;
        let out = native(
            score(
                metric,
                &r.view(),
                &d.view(),
                EvalOpts::new().with_native_map(),
            ),
            C,
        )?;
        let energy_loss = out.linear_energy_score().and_then(|s| s.loss());
        let mut failure = None;
        out.visit_maps(&mut |map| {
            if failure.is_some() {
                return;
            }
            if map.spec.direction() == Direction::Unordered
                || !map.spec.perfect().is_some_and(f64::is_finite)
            {
                return;
            }
            let mut full_sum = 0.0f64;
            let full_covered = match map.visit_rect_densities(full, |area, dens| {
                full_sum += dens * (area as f64);
            }) {
                Ok(n) => n,
                Err(e) => {
                    failure = Some(fail(C, format!("full-frame density visit failed: {e:?}")));
                    return;
                }
            };
            if full_covered == 0 {
                return;
            }
            let full_mean = full_sum / (full_covered as f64);

            // Partition into disjoint 8x8 (+ partial edge) tiles and verify conservation.
            let mut tile_weighted = 0.0f64;
            let mut tile_covered_total = 0u64;
            let mut y = 0u32;
            while y < h {
                let th = (h - y).min(8);
                let mut x = 0u32;
                while x < w {
                    let tw = (w - x).min(8);
                    let rect = zenpixels::PixelRect {
                        x,
                        y,
                        width: tw,
                        height: th,
                    };
                    let mut tsum = 0.0f64;
                    let tcov = match map.visit_rect_densities(rect, |area, dens| {
                        tsum += dens * (area as f64);
                    }) {
                        Ok(n) => n,
                        Err(e) => {
                            failure = Some(fail(
                                C,
                                format!("tile ({x},{y},{tw},{th}) density visit failed: {e:?}"),
                            ));
                            return;
                        }
                    };
                    tile_weighted += tsum;
                    tile_covered_total += tcov;
                    x += tw;
                }
                y += th;
            }
            if tile_covered_total != full_covered {
                failure = Some(fail(
                    C,
                    format!(
                        "tile partition covered {tile_covered_total} px != full {full_covered} px"
                    ),
                ));
                return;
            }
            let tol = 1e-6 * full_sum.abs().max(1.0);
            if (tile_weighted - full_sum).abs() > tol {
                failure = Some(fail(
                    C,
                    format!(
                        "partition density conservation failed for {}: tiles={tile_weighted} vs full={full_sum}",
                        map.spec.key()
                    ),
                ));
                return;
            }

            if map.spec.map_normalization() == MapNormalization::AdditiveShare
                && let Some(e_loss) = energy_loss
            {
                let e_tol = 1e-3 * e_loss.abs().max(1e-6);
                if (full_mean - e_loss).abs() > e_tol {
                    failure = Some(fail(
                        C,
                        format!(
                            "AdditiveShare map {} mean density {full_mean} != LinearEnergy loss {e_loss}",
                            map.spec.key()
                        ),
                    ));
                }
            }
        });
        if let Some(err) = failure {
            return Err(err);
        }
    }
    Ok(())
}
/// Run the standard full-reference conformance suite on a [`Metric`]:
/// identity, scores, identical-pair perfection, input admission, rotations,
/// `NaN`/Inf handling, row padding, and heatmaps.
pub fn check_metric<M: Metric>(metric: &mut M, p: &MetricProfile) -> Conformance {
    check_identity_and_scores(metric, p)?;
    check_input_admission(metric, p)?;
    check_maps_and_score_only(metric, p)
}
struct OneImage<'a, M>(&'a mut M);
impl<M: NoReferenceMetric> Metric for OneImage<'_, M> {
    type Output = M::Output;
    fn id(&self) -> MetricId {
        self.0.id()
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        self.0.score_specs()
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        self.0.map_specs()
    }
    fn primary_map_key(&self) -> Option<&str> {
        self.0.primary_map_key()
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        self.0.min_size()
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        d: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.0.evaluate_image(r, o)?;
        self.0.evaluate_image(d, o)
    }
}
/// Run the standard conformance suite on a single-image [`NoReferenceMetric`]:
/// identity, scores, input admission, rotations, `NaN`/Inf handling, row
/// padding, and heatmaps.
pub fn check_no_reference<M: NoReferenceMetric>(metric: &mut M, p: &MetricProfile) -> Conformance {
    profile(p)?;
    const C: &str = "no_reference";
    let id = metric.id();
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let d = domain.make(p.sample_size, false, true)?;
        let a = native(score_image(metric, &d.view(), EvalOpts::new()), C)?;
        let b = native(score_image(metric, &d.view(), EvalOpts::new()), C)?;
        same(
            &snapshot(&a, p, p.sample_size, C)?,
            &snapshot(&b, p, p.sample_size, C)?,
            p,
            C,
        )?;
        if metric.id() != id {
            return Err(fail(C, "one-image identity changed"));
        }
    }
    let mut bridge = OneImage(metric);
    check_input_admission(&mut bridge, p)?;
    check_maps_and_score_only(&mut bridge, p)
}

struct AlwaysStop(how_far::StopReason);
impl how_far::Stop for AlwaysStop {
    fn check(&self) -> Result<(), how_far::StopReason> {
        Err(self.0)
    }
}

/// Run the conformance suite on a single-frame [`zenpsy_api::cues::CueModel`]:
/// verifies non-empty stable identity, valid unique cue descriptors, finite
/// active cue samples, valid [`MapGrid`] geometry, canonical `[0.0, 1.0]`
/// [`zenpsy_api::cues::SemanticRegion`] bounds, pending-orientation refusal,
/// pixel-cap and minimum-size admission, and `how_far::Pulse` stop handling.
pub fn check_cue_model<M: zenpsy_api::cues::CueModel>(model: &mut M) -> Conformance {
    use zenpsy_api::cues::{CueEvaluation as _, CueScale, analyze_cues};
    const C: &str = "cue_model";

    let id = model.id();
    if id.family().is_empty() || id.implementation().crate_name().is_empty() {
        return Err(fail(C, "empty cue model identity"));
    }

    let declared_specs = model.cue_specs().to_vec();
    for (i, spec) in declared_specs.iter().enumerate() {
        if spec.key().is_empty() || declared_specs[..i].iter().any(|s| s.key() == spec.key()) {
            return Err(fail(C, "empty or duplicate declared cue_specs key"));
        }
    }

    let min_size = model.min_size();
    if let Some((mw, mh)) = min_size
        && (mw == 0 || mh == 0)
    {
        return Err(fail(C, format!("invalid zero min_size {min_size:?}")));
    }

    let candidate_sizes: Vec<(u32, u32)> = match min_size {
        Some((mw, mh)) => {
            let big = (mw.max(64), mh.max(64));
            if big == (mw, mh) {
                vec![(mw, mh)]
            } else {
                vec![big, (mw, mh)]
            }
        }
        None => vec![(64, 64)],
    };

    struct Chosen<O> {
        domain: fixtures::Domain,
        size: (u32, u32),
        frame: fixtures::OwnedFrame,
        out: O,
    }
    let mut chosen: Option<Chosen<M::Output>> = None;
    for domain in [
        fixtures::Domain::Srgb,
        fixtures::Domain::Linear,
        fixtures::Domain::Planar,
    ] {
        for &size in &candidate_sizes {
            let frame = domain.make(size, false, false)?;
            match analyze_cues(model, &frame.view(), EvalOpts::new()) {
                Ok(out) => {
                    chosen = Some(Chosen {
                        domain,
                        size,
                        frame,
                        out,
                    });
                    break;
                }
                Err(e)
                    if matches!(
                        e.error().kind(),
                        ErrorKind::UnsupportedInput | ErrorKind::DimensionMismatch
                    ) => {}
                Err(e) => {
                    return Err(fail(
                        C,
                        format!("unexpected cue analysis failure on ({domain:?}, {size:?}): {e:?}"),
                    ));
                }
            }
        }
        if chosen.is_some() {
            break;
        }
    }

    let Some(Chosen {
        domain,
        size,
        frame,
        out,
    }) = chosen
    else {
        return Err(fail(
            C,
            "cue model rejected all standard RGB8/Linear/Planar test fixtures",
        ));
    };

    if model.id() != id {
        return Err(fail(C, "cue model identity changed during analysis"));
    }

    let full = zenpixels::PixelRect::new(0, 0, size.0, size.1);
    let mut seen_keys: Vec<String> = Vec::new();
    for cue in out.cues() {
        let key = cue.spec().key();
        if key.is_empty() || seen_keys.iter().any(|k| k == key) {
            return Err(fail(
                C,
                format!("empty or duplicate emitted cue key {key:?}"),
            ));
        }
        seen_keys.push(key.to_owned());

        let grid = cue.grid();
        if cue.width() == 0
            || cue.height() == 0
            || (grid.input_width(), grid.input_height()) != size
            || grid.cell_width() == 0
            || grid.cell_height() == 0
        {
            return Err(fail(
                C,
                format!(
                    "invalid cue grid for {key:?}: cells={}x{}, grid={grid:?}, frame={size:?}",
                    cue.width(),
                    cue.height()
                ),
            ));
        }

        let mut active_cells = 0u64;
        for cy in 0..cue.height() {
            for cx in 0..cue.width() {
                if grid.clipped_cell_area(cx, cy) == 0 {
                    continue;
                }
                active_cells += 1;
                let Some(v) = cue.raw_at(cx, cy) else {
                    return Err(fail(
                        C,
                        format!("cue {key:?} cell ({cx},{cy}) is not readable as f64"),
                    ));
                };
                if !v.is_finite() {
                    return Err(fail(
                        C,
                        format!("cue {key:?} cell ({cx},{cy}) is non-finite ({v})"),
                    ));
                }
                if cue.spec().scale() == CueScale::ProbabilityMass && v < 0.0 {
                    return Err(fail(
                        C,
                        format!("ProbabilityMass cue {key:?} cell ({cx},{cy}) is negative ({v})"),
                    ));
                }
            }
        }
        if active_cells > 0 {
            let mean = native(cue.mean_rect(full), C)?;
            let peak = native(cue.max_rect(full), C)?;
            if !mean.is_finite() || !peak.is_finite() {
                return Err(fail(
                    C,
                    format!(
                        "cue {key:?} produced non-finite rect summary (mean={mean}, peak={peak})"
                    ),
                ));
            }
        }
    }

    for (idx, region) in out.regions().iter().enumerate() {
        let valid_box = |b: [f32; 4]| {
            b.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
                && b[0] <= b[2]
                && b[1] <= b[3]
        };
        if !valid_box(region.bbox()) {
            return Err(fail(
                C,
                format!(
                    "region[{idx}] bbox out of [0, 1] or unordered: {:?}",
                    region.bbox()
                ),
            ));
        }
        if let Some(core) = region.core_bbox()
            && !valid_box(core)
        {
            return Err(fail(
                C,
                format!("region[{idx}] core_bbox out of [0, 1] or unordered: {core:?}"),
            ));
        }
        let conf = region.confidence();
        if !conf.is_finite() || !(0.0..=1.0).contains(&conf) {
            return Err(fail(
                C,
                format!("region[{idx}] confidence out of [0, 1]: {conf}"),
            ));
        }
    }

    // Orientation refusal (both checked entry point and native hook).
    for o in fixtures::NON_IDENTITY_ORIENTATIONS {
        let bad = domain.make(size, false, false)?.oriented(o);
        expect_error(
            analyze_cues(model, &bad.view(), EvalOpts::new()),
            ErrorKind::UnsupportedInput,
            C,
            (domain, o, "analyze_cues"),
        )?;
        expect_error(
            model.analyze(&bad.view(), EvalOpts::new()),
            ErrorKind::UnsupportedInput,
            C,
            (domain, o, "native_analyze"),
        )?;
    }

    // Cancellation via how_far::Pulse (checked entry point and native hook).
    for reason in [
        how_far::StopReason::Cancelled,
        how_far::StopReason::TimedOut,
    ] {
        let pulse = how_far::StopOnly::new(AlwaysStop(reason));
        let opts = EvalOpts::new().with_pulse(&pulse);
        expect_error(
            analyze_cues(model, &frame.view(), opts),
            ErrorKind::Stopped(reason),
            C,
            ("analyze_cues", reason),
        )?;
        expect_error(
            model.analyze(&frame.view(), opts),
            ErrorKind::Stopped(reason),
            C,
            ("native_analyze", reason),
        )?;
    }

    // Active-pixel cap enforcement.
    let pixels = u64::from(size.0) * u64::from(size.1);
    if pixels > 1 {
        expect_error(
            analyze_cues(
                model,
                &frame.view(),
                EvalOpts::new().with_max_pixels(pixels - 1),
            ),
            ErrorKind::Resource,
            C,
            "max_pixels",
        )?;
    }

    // Minimum-size enforcement when declared.
    if let Some((mw, mh)) = min_size {
        for tiny in [(mw.saturating_sub(1), mh), (mw, mh.saturating_sub(1))]
            .into_iter()
            .filter(|(w, h)| *w > 0 && *h > 0)
        {
            let small = domain.make(tiny, false, false)?;
            expect_error(
                analyze_cues(model, &small.view(), EvalOpts::new()),
                ErrorKind::TooSmall,
                C,
                ("min_size", tiny),
            )?;
        }
    }

    Ok(())
}
