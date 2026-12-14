#![forbid(unsafe_code)]
use how_far::{Complete, Paced, PhaseSpec, Pulse, Stages, Total};
use std::rc::Rc;
use zenpixels::*;
use zenpsy_api::*;
use zenpsy_testkit::{
    pulse::{self, Case, Limits},
    *,
};

struct Output {
    spec: ScoreSpec,
    value: f64,
    map: Option<PlaneBuf>,
    grid: MapGrid,
}
impl Evaluation for Output {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&self.spec, self.value))
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        static SPEC: ScoreSpec = ScoreSpec::new("error", Direction::Lower).with_perfect(0.0);
        self.map
            .iter()
            .map(|p| MapView::new(&SPEC, p.as_view(), self.grid))
    }
}
#[derive(Default)]
struct Mock {
    leak: bool,
    ignore_orientation: bool,
    local: Rc<()>,
}
fn operation<T>(
    o: EvalOpts<'_>,
    name: &'static str,
    total: u64,
    work: impl FnOnce(&dyn Pulse) -> MetricResult<T>,
) -> MetricResult<T> {
    let mut stages = Stages::new(o.pulse(), &[PhaseSpec::new(name, 1, Total::Exact(total))]);
    let result = stages.run_classified(is_stopped, work);
    stages.complete_classified(result, is_stopped)
}
fn stop(r: how_far::StopReason) -> whereat::At<MetricError> {
    whereat::at(MetricError::stopped(r))
}
fn admission(v: &FrameView<'_>, o: EvalOpts<'_>, ignore_orientation: bool) -> MetricResult<()> {
    o.checkpoint()?;
    if matches!(o.map_request(),MapRequest::Named(k) if k!="error") {
        return fail(MetricError::new(ErrorKind::NoMap));
    }
    let (w, h) = v.size();
    if w < 8 || h < 8 {
        return fail(MetricError::new(ErrorKind::TooSmall));
    }
    if o.max_pixels()
        .is_some_and(|cap| u64::from(w) * u64::from(h) > cap)
    {
        return fail(MetricError::new(ErrorKind::Resource));
    }
    let orientation = match v {
        FrameView::Packed(p) => p.orientation(),
        FrameView::Planar(p) => p.orientation(),
        _ => return fail(MetricError::new(ErrorKind::UnsupportedInput)),
    };
    if !ignore_orientation && !orientation.is_identity() {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    }
    Ok(())
}
fn row(v: &FrameView<'_>, y: u32) -> MetricResult<Vec<[f64; 3]>> {
    let w = v.size().0 as usize;
    let pixels = match v {
        FrameView::Packed(p) if p.format() == &formats::RGB8_SRGB => p
            .row(y)
            .as_chunks::<3>()
            .0
            .iter()
            .map(|v| v.map(|v| f64::from(v) / 255.0))
            .collect(),
        FrameView::Packed(p) if p.format() == &formats::RGBF32_LINEAR => p
            .row(y)
            .as_chunks::<12>()
            .0
            .iter()
            .map(|b| {
                core::array::from_fn(|c| {
                    let i = c * 4;
                    f64::from(f32::from_ne_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]))
                })
            })
            .collect(),
        FrameView::Planar(p)
            if p.color() == Some(&ColorSpace::LINEAR_SRGB) && p.planes().len() == 3 =>
        {
            let mut out = Vec::new();
            for x in 0..w {
                let mut pixel = [0.0; 3];
                for (c, value) in pixel.iter_mut().enumerate() {
                    let b = p.planes()[c].row(y);
                    let i = x * 4;
                    *value = f64::from(f32::from_ne_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]));
                }
                out.push(pixel);
            }
            out
        }
        _ => return fail(MetricError::new(ErrorKind::UnsupportedInput)),
    };
    let pixels: Vec<[f64; 3]> = pixels;
    if pixels.iter().flatten().any(|v| !v.is_finite()) {
        return fail(MetricError::new(ErrorKind::InvalidInput));
    }
    Ok(pixels)
}
struct Cache {
    pixels: Vec<[f64; 3]>,
    w: usize,
    h: usize,
    leak: bool,
    ignore_orientation: bool,
}
struct Region<'a> {
    pixels: &'a [[f64; 3]],
    w: usize,
    h: usize,
    stride: usize,
    leak: bool,
    ignore_orientation: bool,
}
impl Metric for Mock {
    type Output = Output;
    fn id(&self) -> MetricId {
        let _ = &self.local;
        MetricId::new("faithful-mock", implementation!(1))
    }
    fn primary_map_key(&self) -> Option<&str> {
        Some("error")
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        d: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Output> {
        if r.size() != d.size() {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let mut stages = Stages::new(
            o.pulse(),
            &[
                PhaseSpec::new("reference", 1, Total::Unknown),
                PhaseSpec::new("candidate", 1, Total::Unknown),
            ],
        );
        let prepared = stages.run_classified(is_stopped, |pulse| {
            self.warm_reference(r, o.with_pulse(pulse))
        });
        let result = match prepared {
            Ok(mut cache) => {
                stages.run_classified(is_stopped, |pulse| cache.evaluate(d, o.with_pulse(pulse)))
            }
            Err(e) => Err(e),
        };
        stages.complete_classified(result, is_stopped)
    }
}
impl PrepareReference for Mock {
    type Prepared = Cache;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(
            u64::from(w) * u64::from(h) * 24 + 64,
            Some(0),
        ))
    }
    fn warm_reference(&self, r: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Cache> {
        admission(r, o, self.ignore_orientation)?;
        operation(o, "copy reference rows", u64::from(r.size().1), |pulse| {
            let mut pace = Paced::new(pulse, 4);
            let mut pixels = Vec::new();
            for y in 0..r.size().1 {
                pixels.extend(row(r, y)?);
                pace.step(1).map_err(stop)?;
            }
            pace.finish().map_err(stop)?;
            Ok(Cache {
                pixels,
                w: r.size().0 as usize,
                h: r.size().1 as usize,
                leak: self.leak,
                ignore_orientation: self.ignore_orientation,
            })
        })
    }
}
fn evaluate(
    reference: &[[f64; 3]],
    geometry: (usize, usize, usize),
    d: &FrameView<'_>,
    o: EvalOpts<'_>,
    leak: bool,
    ignore: bool,
) -> MetricResult<Output> {
    let (w, h, stride) = geometry;
    admission(d, o, ignore)?;
    if d.size() != (w as u32, h as u32) {
        return fail(MetricError::new(ErrorKind::DimensionMismatch));
    }
    operation(o, "compare rows", h as u64, |pulse| {
        let mut pace = Paced::new(pulse, 4);
        let mut values = Vec::new();
        let mut total = 0.0;
        for y in 0..h {
            for (x, pixel) in row(d, y as u32)?.iter().enumerate() {
                let error = (0..3)
                    .map(|c| {
                        let d = reference[y * stride + x][c] - pixel[c];
                        d * d
                    })
                    .sum::<f64>()
                    / 3.0;
                total += error;
                values.push(error as f32);
            }
            pace.step(1).map_err(stop)?;
        }
        pace.finish().map_err(stop)?;
        let map = if o.diagnostics() || leak {
            Some(
                PlaneBuf::from_samples(
                    values,
                    w as u32,
                    h as u32,
                    PlaneFormat::new(PlaneRole::Y, SampleType::F32),
                )
                .map_err(|e| MetricError::from_located(ErrorKind::Internal, e))?,
            )
        } else {
            None
        };
        Ok(Output {
            spec: ScoreSpec::new("mse", Direction::Lower).with_perfect(0.0),
            value: total / (w * h) as f64,
            map,
            grid: MapGrid::new(w as u32, h as u32)?,
        })
    })
}
impl WarmReference for Cache {
    type Output = Output;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {}
    fn evaluate(&mut self, d: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Output> {
        evaluate(
            &self.pixels,
            (self.w, self.h, self.w),
            d,
            o,
            self.leak,
            self.ignore_orientation,
        )
    }
}
impl WarmReference for Region<'_> {
    type Output = Output;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn evaluate(&mut self, d: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Output> {
        evaluate(
            self.pixels,
            (self.w, self.h, self.stride),
            d,
            o,
            self.leak,
            self.ignore_orientation,
        )
    }
}
impl PrepareRegion for Cache {
    type Region<'a> = Region<'a>;
    fn region_memory(&self, _: u32, _: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(
            core::mem::size_of::<Region<'_>>() as u64,
            Some(0),
        ))
    }
    fn warm_region<'a>(&'a self, r: PixelRect, o: EvalOpts<'_>) -> MetricResult<Region<'a>> {
        if r.width < 8 || r.height < 8 {
            return fail(MetricError::new(ErrorKind::TooSmall));
        }
        operation(o, "slice cached reference", 1, |pulse| {
            let mut pace = Paced::new(pulse, 1);
            let start = r.y as usize * self.w + r.x as usize;
            let end = start + (r.height as usize - 1) * self.w + r.width as usize;
            let pixels = self
                .pixels
                .get(start..end)
                .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::DimensionMismatch)))?;
            pace.step(1).map_err(stop)?;
            pace.finish().map_err(stop)?;
            Ok(Region {
                pixels,
                w: r.width as usize,
                h: r.height as usize,
                stride: self.w,
                leak: self.leak,
                ignore_orientation: self.ignore_orientation,
            })
        })
    }
}
impl NoReferenceMetric for Mock {
    type Output = Output;
    fn id(&self) -> MetricId {
        Metric::id(self)
    }
    fn primary_map_key(&self) -> Option<&str> {
        Some("error")
    }
    fn evaluate_image(&mut self, d: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Output> {
        admission(d, o, self.ignore_orientation)?;
        operation(o, "one-image rows", d.size().1 as u64, |pulse| {
            let mut pace = Paced::new(pulse, 4);
            let mut values = Vec::new();
            let mut total = 0.0;
            for y in 0..d.size().1 {
                for pixel in row(d, y)? {
                    let mean = pixel.iter().sum::<f64>() / 3.0;
                    total += mean;
                    values.push(mean as f32);
                }
                pace.step(1).map_err(stop)?;
            }
            pace.finish().map_err(stop)?;
            let (w, h) = d.size();
            let map = if o.diagnostics() || self.leak {
                Some(
                    PlaneBuf::from_samples(
                        values,
                        w,
                        h,
                        PlaneFormat::new(PlaneRole::Y, SampleType::F32),
                    )
                    .map_err(|e| MetricError::from_located(ErrorKind::Internal, e))?,
                )
            } else {
                None
            };
            Ok(Output {
                spec: ScoreSpec::new("mse", Direction::Unordered),
                value: total / f64::from(w * h),
                map,
                grid: MapGrid::new(w, h)?,
            })
        })
    }
}
fn profile() -> MetricProfile {
    MetricProfile::new()
        .with_sample_size((16, 16))
        .with_primary_map(Some("error"))
        .with_scalar_keys(&["mse"])
        .with_max_threads(Some(true))
        .with_invalid_regions(vec![PixelRect::new(1, 1, 7, 8)])
}
#[test]
fn faithful_metric_passes_every_check_including_non_send_factory_preparation() {
    let p = profile();
    let mut m = Mock::default();
    assert_conformance(check_identity_and_scores(&mut m, &p));
    assert_conformance(check_input_admission(&mut m, &p));
    assert_conformance(check_maps_and_score_only(&mut m, &p));
    assert_conformance(check_metric(&mut m, &p));
    assert_conformance(check_prepared_reference(&m, &p));
    assert_conformance(check_prepared(&mut m, &p));
    let mut oracle = Mock::default();
    assert_conformance(check_prepared_reference_with_cold(&m, &p, |r, d, o| {
        Metric::evaluate(&mut oracle, r, d, o)
    }));
    assert_conformance(check_prepare_region(&m, &p));
    assert_conformance(check_regions(&m, &p));
    assert_conformance(check_no_reference(&mut m, &p));
    let erased = Erased::new(Mock::default()).enable_region().enable_sync();
    assert_conformance(check_prepared_erased(&erased, &p));
}
#[test]
fn faithful_metric_passes_all_three_pulse_wrappers() {
    let p = profile().with_sample_size((8, 8));
    let limits = Limits::default();
    assert_conformance(pulse::check_metric_pulse(Mock::default, &p, limits));
    assert_conformance(pulse::check_prepare_and_score_pulse(
        Mock::default,
        &p,
        limits,
    ));
    assert_conformance(pulse::check_region_pulse(Mock::default, &p, limits));
}
#[test]
fn score_only_map_leak_is_caught() {
    let mut m = Mock {
        leak: true,
        ..Mock::default()
    };
    let e = check_maps_and_score_only(&mut m, &profile()).unwrap_err();
    assert_eq!(e.check, "maps_and_score_only");
    assert!(e.detail.contains("leaked"));
}
#[test]
fn silently_accepted_orientation_is_caught_at_the_native_hook() {
    let mut m = Mock {
        ignore_orientation: true,
        ..Mock::default()
    };
    let e = check_input_admission(&mut m, &profile()).unwrap_err();
    assert_eq!(e.check, "input_admission");
    assert!(e.detail.contains("UnsupportedInput"));
}
#[test]
fn pulse_sweeps_every_observed_checkpoint_and_both_reasons() {
    let mut cases = Vec::new();
    assert_conformance(pulse::check_checkpoints(
        Limits::default(),
        |p| -> MetricResult<()> {
            p.check().map_err(stop)?;
            p.advance(1);
            p.check().map_err(stop)
        },
        stop_reason,
        |case, _| {
            cases.push(case);
            Ok(())
        },
    ));
    assert_eq!(
        cases,
        vec![
            Case::Uninterrupted,
            Case::StopAt {
                checkpoint: 0,
                reason: how_far::StopReason::Cancelled
            },
            Case::StopAt {
                checkpoint: 0,
                reason: how_far::StopReason::TimedOut
            },
            Case::StopAt {
                checkpoint: 1,
                reason: how_far::StopReason::Cancelled
            },
            Case::StopAt {
                checkpoint: 1,
                reason: how_far::StopReason::TimedOut
            }
        ]
    );
}
#[test]
fn swallowed_timeout_downgraded_to_cancelled_is_caught() {
    let result = pulse::check_checkpoints(
        Limits::default(),
        |p| -> MetricResult<()> {
            p.advance(1);
            p.check().map_err(|_| stop(how_far::StopReason::Cancelled))
        },
        stop_reason,
        |_, _| Ok(()),
    );
    let e = result.unwrap_err();
    assert!(e.detail.contains("TimedOut"));
}
#[test]
fn zero_progress_and_checkpoint_over_budget_are_caught() {
    let e = pulse::check_checkpoints(
        Limits::default(),
        |p| -> MetricResult<()> { p.check().map_err(stop) },
        stop_reason,
        |_, _| Ok(()),
    )
    .unwrap_err();
    assert!(e.detail.contains("zero completed"));
    let limits = Limits::new(1, 128);
    let e = pulse::check_checkpoints(
        limits,
        |p| -> MetricResult<()> {
            p.advance(1);
            p.check().map_err(stop)?;
            p.check().map_err(stop)
        },
        stop_reason,
        |_, _| Ok(()),
    )
    .unwrap_err();
    assert!(e.detail.contains("limit=1"));
}
fn diagnostic_foil(
    kind: how_far_really::diagnostics::Kind,
    mut run: impl FnMut(&dyn Pulse) -> MetricResult<()>,
) -> Failure {
    let mut observed = Vec::new();
    let result = pulse::check_checkpoints(
        Limits::default(),
        |p| run(p),
        stop_reason,
        |case, trace| {
            if case == Case::Uninterrupted {
                observed = trace
                    .diagnose(&how_far_really::diagnostics::Options::default())
                    .iter()
                    .map(|d| d.kind)
                    .collect();
            }
            Ok(())
        },
    );
    let failure = result.unwrap_err();
    assert!(
        observed.contains(&kind),
        "expected {kind:?}, got {observed:?}"
    );
    failure
}
#[test]
fn exact_total_count_mismatch_is_caught() {
    diagnostic_foil(how_far_really::diagnostics::Kind::CountMismatch, |p| {
        let mut stages = Stages::new(p, &[PhaseSpec::new("wrong count", 1, Total::Exact(2))]);
        let result = stages.run_classified(is_stopped, |child| {
            child.advance(1);
            child.check().map_err(stop)
        });
        stages.complete_classified(result, is_stopped)
    });
}
fn sibling_leaves(p: &dyn Pulse, abandon_second: bool) -> MetricResult<()> {
    let mut stages = Stages::new(
        p,
        &[
            PhaseSpec::new("completed sibling", 1, Total::Exact(1)),
            PhaseSpec::new("second sibling", 1, Total::Exact(1)),
        ],
    );
    let first = stages.run_classified(is_stopped, |child| {
        child.advance(1);
        child.check().map_err(stop)
    });
    if abandon_second {
        first?;
        // Positive completed leaf work rules out the zero-progress prerequisite.
        // Drop the plan with its second sibling pending, without completing it.
        return Ok(());
    }
    let result = match first {
        Ok(()) => stages.run_classified(is_stopped, |child| {
            child.advance(1);
            child.check().map_err(stop)
        }),
        Err(error) => Err(error),
    };
    stages.complete_classified(result, is_stopped)
}
#[test]
fn abandoned_phase_is_caught() {
    let failure = diagnostic_foil(how_far_really::diagnostics::Kind::AbandonedPhase, |p| {
        sibling_leaves(p, true)
    });
    assert!(failure.detail.contains("abandoned"), "{failure}");
    assert!(!failure.detail.contains("zero completed"), "{failure}");
}
#[test]
fn completed_sibling_phases_pass() {
    assert_conformance(pulse::check_checkpoints(
        Limits::default(),
        |p| sibling_leaves(p, false),
        stop_reason,
        |_, _| Ok(()),
    ));
}
#[test]
fn invalid_branch_report_is_caught() {
    diagnostic_foil(how_far_really::diagnostics::Kind::InvalidReport, |p| {
        let mut stages = Stages::new(p, &[PhaseSpec::new("child", 1, Total::Exact(1))]);
        p.advance(1);
        let result = stages.run_classified(is_stopped, |child| {
            child.advance(1);
            child.check().map_err(stop)
        });
        stages.complete_classified(result, is_stopped)
    });
}
#[test]
fn fixture_rows_padding_crops_and_optional_hdr_are_honest() {
    use fixtures::*;
    for (w, h) in STANDARD_SIZES {
        let (r, d) = rgb8_pair(w, h, 7).unwrap();
        let FrameView::Packed(rv) = r.view() else {
            unreachable!()
        };
        let FrameView::Packed(dv) = d.view() else {
            unreachable!()
        };
        assert_ne!(rv.row(0), dv.row(0));
        assert_eq!(rv.as_strided().unwrap().1, w as usize * 3 + 7);
        let r = linear_rgb(w, h, 5, false).unwrap();
        let FrameView::Packed(v) = r.view() else {
            unreachable!()
        };
        assert!(
            v.row(0)
                .as_chunks::<4>()
                .0
                .iter()
                .all(|b| f32::from_ne_bytes(*b).is_finite())
        );
        let p = linear_planar(w, h, [3, 5, 7], false).unwrap();
        let FrameView::Planar(v) = p.view() else {
            unreachable!()
        };
        assert_eq!(v.planes()[2].as_strided().unwrap().1, (w as usize + 7) * 4);
        let crop = p.crop(PixelRect::new(1, 1, w - 1, h - 1)).unwrap();
        assert_eq!(crop.size(), (w - 1, h - 1));
    }
    for color in [
        PlanarColor::Bt2020Linear,
        PlanarColor::Bt2020Pq,
        PlanarColor::Bt2020Hlg,
        PlanarColor::DisplayP3Linear,
    ] {
        let p = hdr_planar(8, 8, [1, 2, 3], false, color).unwrap();
        let FrameView::Planar(v) = p.view() else {
            unreachable!()
        };
        assert!(v.color().is_some());
    }
    assert!(rgb8(0, 8, 0, false).is_err());
    assert!(linear_rgb(u32::MAX, u32::MAX, usize::MAX, false).is_err());
}

struct Limited {
    inner: Mock,
    no_maps: bool,
}
impl Metric for Limited {
    type Output = Output;
    fn id(&self) -> MetricId {
        Metric::id(&self.inner)
    }
    fn primary_map_key(&self) -> Option<&str> {
        if self.no_maps { None } else { Some("error") }
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        d: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Output> {
        if o.max_threads().is_some() {
            return fail(MetricError::new(ErrorKind::UnsupportedRequest));
        }
        if !matches!(r,FrameView::Packed(p) if p.format()==&formats::RGB8_SRGB)
            || !matches!(d,FrameView::Packed(p) if p.format()==&formats::RGB8_SRGB)
        {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        }
        if self.no_maps && o.diagnostics() {
            return fail(MetricError::new(
                if matches!(o.map_request(), MapRequest::Named(_)) {
                    ErrorKind::NoMap
                } else {
                    ErrorKind::UnsupportedRequest
                },
            ));
        }
        Metric::evaluate(&mut self.inner, r, d, o)
    }
}
#[test]
fn explicit_unsupported_domains_threads_and_maps_pass_the_false_direction() {
    let p = profile()
        .with_inputs(true, false, false)
        .with_max_threads(Some(false));
    assert_conformance(check_metric(
        &mut Limited {
            inner: Mock::default(),
            no_maps: false,
        },
        &p,
    ));
    assert_conformance(check_metric(
        &mut Limited {
            inner: Mock::default(),
            no_maps: true,
        },
        &p.with_primary_map(None),
    ));
    assert!(
        check_input_admission(
            &mut Mock::default(),
            &profile().with_inputs(true, false, false)
        )
        .is_err()
    );
    assert!(
        check_input_admission(
            &mut Mock::default(),
            &profile().with_max_threads(Some(false))
        )
        .is_err()
    );
}
#[test]
fn invalid_profile_and_dropped_diagnostic_evidence_are_refused() {
    assert_eq!(
        check_metric(&mut Mock::default(), &profile().with_min_size((0, 8)))
            .unwrap_err()
            .check,
        "profile"
    );
    let e = pulse::check_checkpoints(
        Limits::new(512, 1),
        |p| -> MetricResult<()> {
            let mut stages = Stages::new(p, &[PhaseSpec::new("leaf", 1, Total::Exact(1))]);
            let result = stages.run_classified(is_stopped, |child| {
                child.advance(1);
                child.check().map_err(stop)
            });
            stages.complete_classified(result, is_stopped)
        },
        stop_reason,
        |_, _| Ok(()),
    )
    .unwrap_err();
    assert!(e.detail.contains("incomplete or invalid"));
}

struct PatchMock {
    ignore_patches: bool,
}
struct PatchCache {
    pixels: Vec<[f64; 3]>,
    w: usize,
    h: usize,
    ignore_patches: bool,
}
struct MockPatchSession<'a> {
    reference: &'a [[f64; 3]],
    w: usize,
    h: usize,
    live: Vec<[f64; 3]>,
    ignore_patches: bool,
}
impl MockPatchSession<'_> {
    fn score_buf(&self, buf: &[[f64; 3]]) -> MetricResult<Output> {
        let mut total = 0.0;
        for (r, d) in self.reference.iter().zip(buf.iter()) {
            total += (0..3).map(|c| (r[c] - d[c]).powi(2)).sum::<f64>() / 3.0;
        }
        Ok(Output {
            spec: ScoreSpec::new("mse", Direction::Lower).with_perfect(0.0),
            value: total / (self.w * self.h) as f64,
            map: None,
            grid: MapGrid::new(self.w as u32, self.h as u32)?,
        })
    }
    fn load_frame(f: &FrameView<'_>) -> MetricResult<Vec<[f64; 3]>> {
        let mut out = Vec::new();
        for y in 0..f.size().1 {
            out.extend(row(f, y)?);
        }
        Ok(out)
    }
    fn splice_into(
        buf: &mut [[f64; 3]],
        w: usize,
        r: PixelRect,
        patch: &FrameView<'_>,
    ) -> MetricResult<()> {
        for dy in 0..r.height {
            let p_row = row(patch, dy)?;
            let y = (r.y + dy) as usize;
            let x0 = r.x as usize;
            buf[y * w + x0..y * w + x0 + r.width as usize].copy_from_slice(&p_row);
        }
        Ok(())
    }
}
impl Metric for PatchMock {
    type Output = Output;
    fn id(&self) -> MetricId {
        MetricId::new("patch-mse", Implementation::new("mock", "0.1", 0))
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        d: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Output> {
        let mut c = self.warm_reference(r, o)?;
        c.evaluate(d, o)
    }
}
impl PrepareReference for PatchMock {
    type Prepared = PatchCache;
    fn warm_reference(&self, r: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<PatchCache> {
        admission(r, o, false)?;
        let pixels = MockPatchSession::load_frame(r)?;
        Ok(PatchCache {
            pixels,
            w: r.size().0 as usize,
            h: r.size().1 as usize,
            ignore_patches: self.ignore_patches,
        })
    }
}
impl WarmReference for PatchCache {
    type Output = Output;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn evaluate(&mut self, d: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Output> {
        evaluate(&self.pixels, (self.w, self.h, self.w), d, o, false, false)
    }
}
impl PreparePatchSession for PatchCache {
    type Session<'a>
        = MockPatchSession<'a>
    where
        Self: 'a;
    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        admission(baseline, o, false)?;
        Ok(MockPatchSession {
            reference: &self.pixels,
            w: self.w,
            h: self.h,
            live: MockPatchSession::load_frame(baseline)?,
            ignore_patches: self.ignore_patches,
        })
    }
}
impl PatchSession for MockPatchSession<'_> {
    type Output = Output;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let out = self.score_buf(&self.live)?;
        consumer(&EvaluationRef::new(&out))
    }
    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> MetricResult<Output> {
        self.live = Self::load_frame(baseline)?;
        self.score_buf(&self.live)
    }
    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> MetricResult<Output> {
        if self.ignore_patches {
            return self.score_buf(&self.live);
        }
        let mut tmp = self.live.clone();
        Self::splice_into(&mut tmp, self.w, region, patch)?;
        self.score_buf(&tmp)
    }
    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> MetricResult<Output> {
        if !self.ignore_patches {
            Self::splice_into(&mut self.live, self.w, region, patch)?;
        }
        self.score_buf(&self.live)
    }
}

#[test]
fn patch_session_splice_oracle_passes_faithful_and_catches_noop_session() {
    let p = profile().with_primary_map(None);
    assert_conformance(check_patch_session(
        &PatchMock {
            ignore_patches: false,
        },
        &p,
        1e-12,
    ));
    let err = check_patch_session(
        &PatchMock {
            ignore_patches: true,
        },
        &p,
        1e-12,
    )
    .expect_err("no-op patch session ignoring patches must fail splice oracle");
    assert_eq!(err.check, "patch_session");
    assert!(
        err.detail.contains("splice oracle"),
        "unexpected error detail: {}",
        err.detail
    );
}

struct ShareSemanticsMock {
    bad_share_scale: bool,
}
struct ShareSemanticsOut {
    headline: f64,
    energy: f64,
    map: Vec<f32>,
    w: u32,
    h: u32,
}
static SHARE_SEM_SPECS: [ScoreSpec; 2] = [
    ScoreSpec::new("sem.jod", Direction::Higher)
        .with_perfect(10.0)
        .with_scale(ScoreScale::Psychophysical),
    ScoreSpec::new("sem.energy", Direction::Lower)
        .with_perfect(0.0)
        .with_scale(ScoreScale::LinearEnergy),
];
static SHARE_SEM_MAP: ScoreSpec = ScoreSpec::new("diffmap", Direction::Lower)
    .with_perfect(0.0)
    .with_map_normalization(MapNormalization::AdditiveShare);

impl Evaluation for ShareSemanticsOut {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        [
            Score::new(&SHARE_SEM_SPECS[0], self.headline),
            Score::new(&SHARE_SEM_SPECS[1], self.energy),
        ]
        .into_iter()
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        (!self.map.is_empty())
            .then(|| MapView::from_f32(&SHARE_SEM_MAP, &self.map, self.w, self.h).unwrap())
            .into_iter()
    }
}
impl Metric for ShareSemanticsMock {
    type Output = ShareSemanticsOut;
    fn id(&self) -> MetricId {
        MetricId::new("share-sem", Implementation::new("mock", "0.1", 0))
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        &SHARE_SEM_SPECS
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&SHARE_SEM_MAP)
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        d: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<ShareSemanticsOut> {
        admission(r, o, false)?;
        admission(d, o, false)?;
        let (w, h) = r.size();
        let npix = (w as usize) * (h as usize);
        let mut map = Vec::with_capacity(if o.diagnostics() { npix } else { 0 });
        let mut energy = 0.0f64;
        let factor = if self.bad_share_scale {
            1.0
        } else {
            1.0 / (npix as f64)
        };
        for y in 0..h {
            let rr = row(r, y)?;
            let dr = row(d, y)?;
            for (rp, dp) in rr.iter().zip(dr.iter()) {
                let err = (0..3).map(|c| (rp[c] - dp[c]).abs()).sum::<f64>() / 3.0;
                energy += err / (npix as f64);
                if o.diagnostics() {
                    map.push((err * factor) as f32);
                }
            }
        }
        Ok(ShareSemanticsOut {
            headline: (10.0 - energy).max(0.0),
            energy,
            map,
            w,
            h,
        })
    }
}

#[test]
fn check_map_semantics_verifies_partition_conservation_and_additive_share() {
    let p = profile()
        .with_primary_map(Some("diffmap"))
        .with_scalar_keys(&["sem.jod", "sem.energy"]);
    assert_conformance(check_map_semantics(
        &mut ShareSemanticsMock {
            bad_share_scale: false,
        },
        &p,
    ));
    let err = check_map_semantics(
        &mut ShareSemanticsMock {
            bad_share_scale: true,
        },
        &p,
    )
    .expect_err("density values mislabeled as AdditiveShare must fail check_map_semantics");
    assert_eq!(err.check, "map_semantics");
    assert!(
        err.detail.contains("AdditiveShare"),
        "unexpected error detail: {}",
        err.detail
    );
}

#[derive(Default)]
struct CueModelMock {
    empty_id: bool,
    emit_nan: bool,
    ignore_orientation: bool,
    ignore_pulse: bool,
}

static CUE_MOCK_SPEC: zenpsy_api::cues::CueSpec =
    zenpsy_api::cues::CueSpec::new(zenpsy_api::cues::CueKind::Saliency)
        .with_scale(zenpsy_api::cues::CueScale::UnitInterval);

struct CueModelMockOut {
    w: u32,
    h: u32,
    grid: MapGrid,
    values: Vec<f32>,
    regions: Vec<zenpsy_api::cues::SemanticRegion>,
}

impl zenpsy_api::cues::CueEvaluation for CueModelMockOut {
    fn cues(&self) -> impl Iterator<Item = zenpsy_api::cues::CueView<'_>> {
        core::iter::once(
            zenpsy_api::cues::CueView::from_f32(
                &CUE_MOCK_SPEC,
                &self.values,
                self.w,
                self.h,
                self.grid,
            )
            .unwrap(),
        )
    }

    fn regions(&self) -> &[zenpsy_api::cues::SemanticRegion] {
        &self.regions
    }
}

impl zenpsy_api::cues::CueModel for CueModelMock {
    type Output = CueModelMockOut;

    fn id(&self) -> MetricId {
        if self.empty_id {
            MetricId::new("", Implementation::new("mock", "0.1", 0))
        } else {
            MetricId::new("cue_mock", Implementation::new("mock", "0.1", 0))
        }
    }

    fn cue_specs(&self) -> &[zenpsy_api::cues::CueSpec] {
        core::slice::from_ref(&CUE_MOCK_SPEC)
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        Some((8, 8))
    }

    fn analyze(&mut self, frame: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<Self::Output> {
        if !self.ignore_pulse {
            opts.checkpoint()?;
        }
        if !self.ignore_orientation {
            let ok = match frame {
                FrameView::Packed(p) => p.orientation().is_identity(),
                FrameView::Planar(p) => p.orientation().is_identity(),
                _ => false,
            };
            if !ok {
                return fail(MetricError::new(ErrorKind::UnsupportedInput));
            }
        }
        let (w, h) = frame.size();
        let grid = MapGrid::new(w, h)?;
        let mut values = vec![0.5f32; (w as usize) * (h as usize)];
        if self.emit_nan {
            values[0] = f32::NAN;
        }
        let region = zenpsy_api::cues::SemanticRegion::from_unit(
            zenpsy_api::cues::RegionKind::Subject,
            [0.2, 0.2, 0.8, 0.8],
            0.9,
        );
        Ok(CueModelMockOut {
            w,
            h,
            grid,
            values,
            regions: vec![region],
        })
    }
}

#[test]
fn check_cue_model_passes_valid_models_and_catches_defects() {
    assert_conformance(check_cue_model(&mut CueModelMock::default()));

    // PrecomputedCues passes check_cue_model out of the box too.
    let grid = MapGrid::new(32, 32).unwrap();
    let mut pre = zenpsy_api::cues::PrecomputedCues::new(32, 32)
        .with_cue_f32(CUE_MOCK_SPEC.clone(), 32, 32, grid, vec![0.4f32; 32 * 32])
        .unwrap();
    assert_conformance(check_cue_model(&mut pre));

    // Broken models are caught cleanly.
    assert_eq!(
        check_cue_model(&mut CueModelMock {
            empty_id: true,
            ..Default::default()
        })
        .unwrap_err()
        .check,
        "cue_model"
    );
    assert_eq!(
        check_cue_model(&mut CueModelMock {
            emit_nan: true,
            ..Default::default()
        })
        .unwrap_err()
        .check,
        "cue_model"
    );
    assert_eq!(
        check_cue_model(&mut CueModelMock {
            ignore_orientation: true,
            ..Default::default()
        })
        .unwrap_err()
        .check,
        "cue_model"
    );
    assert_eq!(
        check_cue_model(&mut CueModelMock {
            ignore_pulse: true,
            ..Default::default()
        })
        .unwrap_err()
        .check,
        "cue_model"
    );
}
