use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use zenpsy_api::{zenpixels::*, *};

fn rgb_planes(data: &[f32], stride_samples: usize) -> [PlaneView<'_>; 3] {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    let stride = stride_samples * 4;
    [
        PlaneView::new(
            bytes,
            2,
            2,
            stride,
            PlaneFormat::new(PlaneRole::R, SampleType::F32),
        )
        .unwrap(),
        PlaneView::new(
            bytes,
            2,
            2,
            stride,
            PlaneFormat::new(PlaneRole::G, SampleType::F32),
        )
        .unwrap(),
        PlaneView::new(
            bytes,
            2,
            2,
            stride,
            PlaneFormat::new(PlaneRole::B, SampleType::F32),
        )
        .unwrap(),
    ]
}

fn color() -> ColorSpace {
    ColorSpace::rgb(
        Primaries::Bt709,
        Transfer::Linear,
        SignalRange::Full,
        AlphaMode::None,
        None,
    )
}

struct Output {
    values: [f32; 4],
    sum: f64,
}
static SCORE: ScoreSpec = ScoreSpec::new("sum", Direction::Lower);
static MAP: ScoreSpec = ScoreSpec::new("error", Direction::Lower);
impl Evaluation for Output {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        std::iter::once(Score::new(&SCORE, self.sum))
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        std::iter::once(MapView::new(
            &MAP,
            PlaneView::new(
                bytemuck::cast_slice(&self.values),
                2,
                2,
                8,
                PlaneFormat::new(PlaneRole::Y, SampleType::F32),
            )
            .unwrap(),
            MapGrid::new(2, 2).unwrap(),
        ))
    }
}
struct MetricFactory {
    preparations: Arc<AtomicUsize>,
    behavior: usize,
}

impl Metric for MetricFactory {
    type Output = Output;
    fn id(&self) -> MetricId {
        MetricId::new("control", Implementation::new("planar-control", "1", 1))
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        d: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Output> {
        self.warm_reference(r, opts)?.evaluate(d, opts)
    }
}
struct Prepared {
    reference: f64,
    behavior: usize,
}
impl PrepareReference for MetricFactory {
    type Prepared = Prepared;
    fn warm_reference(&self, r: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<Prepared> {
        self.preparations.fetch_add(1, Ordering::SeqCst);
        Ok(Prepared {
            reference: sum(r),
            behavior: self.behavior,
        })
    }
}
fn sum(p: &FrameView<'_>) -> f64 {
    let red = planar(p).planes()[0];
    assert_eq!(red.format().sample(), SampleType::F32);
    (0..red.height())
        .flat_map(|y| bytemuck::cast_slice::<u8, f32>(red.row(y)).iter().copied())
        .map(f64::from)
        .sum()
}
impl WarmReference for Prepared {
    type Output = Output;
    fn evaluate(&mut self, p: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<Output> {
        opts.checkpoint()?;
        let sum = sum(p) - self.reference;
        Ok(Output {
            sum,
            values: [sum as f32; 4],
        })
    }
    fn with_evaluation(
        &mut self,
        p: &FrameView<'_>,
        opts: EvalOpts<'_>,
        visitor: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let output = self.evaluate(p, opts)?;
        if self.behavior != 1 {
            let _ = visitor(&EvaluationRef::new(&output));
        }
        if self.behavior == 2 {
            let _ = visitor(&EvaluationRef::new(&output));
        }
        Ok(())
    }
}
#[test]
fn owned_preparation_survives_factory_drop_and_erasure_lends_views() {
    let c = color();
    let data = [1.0, 2.0, f32::NAN, 3.0, 4.0];
    let planes = rgb_planes(&data, 3);
    let r = PlanarView::new(2, 2, &planes).unwrap().with_color(c);
    let preparations = Arc::new(AtomicUsize::new(0));
    let mut m = Erased::new(Erased::new(MetricFactory {
        preparations: preparations.clone(),
        behavior: 0,
    }));
    let cold = score_planar(&mut m, &r, &r, EvalOpts::new().with_map("error")).unwrap();
    let mut cold_scores = Vec::new();
    cold.visit_scores(&mut |s| cold_scores.push(s.value.to_bits()));
    let mut prepared = prepare_planar_reference(&m, &r, EvalOpts::default()).unwrap();
    drop(m);
    for _ in 0..2 {
        let result = prepared
            .with_evaluation(&r, EvalOpts::new().with_map("error"), |view| {
                let mut scores = Vec::new();
                view.visit_scores(|s| scores.push(s.value.to_bits()));
                assert_eq!(scores, cold_scores);
                let mut map_count = 0;
                view.visit_maps(|m| {
                    map_count += 1;
                    assert_eq!(m.spec.key(), "error");
                    assert_eq!(m.values.format().sample(), SampleType::F32);
                    assert_eq!(bytemuck::cast_slice::<u8, f32>(m.values.row(0)), [0.0, 0.0]);
                });
                assert_eq!(map_count, 1);
                Ok(scores)
            })
            .unwrap();
        assert_eq!(result, cold_scores);
    }
    assert_eq!(preparations.load(Ordering::SeqCst), 2);
    let other_color = ColorSpace::rgb(
        Primaries::Bt2020,
        Transfer::Linear,
        SignalRange::Full,
        AlphaMode::None,
        None,
    );
    let changed = PlanarView::new(2, 2, &planes)
        .unwrap()
        .with_color(other_color);
    assert_eq!(
        prepared
            .score(&changed, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );
    assert_eq!(
        prepared
            .score(&r, EvalOpts::new().with_max_pixels(3))
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::Resource
    );
    assert_eq!(
        prepared
            .with_evaluation::<()>(&r, EvalOpts::new().with_map("missing"), |_| panic!(
                "missing map must refuse before consumer"
            ))
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::NoMap
    );
}
#[test]
fn lending_callback_count_and_original_consumer_errors_are_checked() {
    let c = color();
    let data = [0.0; 5];
    let planes = rgb_planes(&data, 3);
    let p = PlanarView::new(2, 2, &planes).unwrap().with_color(c);
    for behavior in [1, 2] {
        let m = MetricFactory {
            preparations: Arc::default(),
            behavior,
        };
        let mut warm = prepare_planar_reference(&m, &p, EvalOpts::new()).unwrap();
        assert_eq!(
            warm.with_evaluation(&p, EvalOpts::new(), |_| Ok(()))
                .unwrap_err()
                .error()
                .kind(),
            ErrorKind::Internal
        );
    }
    let m = MetricFactory {
        preparations: Arc::default(),
        behavior: 0,
    };
    let mut warm = prepare_planar_reference(&m, &p, EvalOpts::new()).unwrap();
    let e = warm
        .with_evaluation(&p, EvalOpts::new(), |_| {
            fail::<()>(MetricError::new(ErrorKind::Degenerate).with_message("consumer"))
        })
        .unwrap_err();
    assert_eq!(e.error().message(), Some("consumer"));
}
#[test]
fn borrowed_picture_checks_geometry_without_inspecting_padding() {
    let c = color();
    let data = [0.0; 5];
    let planes = rgb_planes(&data, 3);
    assert!(PlanarView::new(3, 2, &planes).is_err());
    let p = PlanarView::new(2, 2, &planes).unwrap().with_color(c);
    let r = p.planes()[0];
    assert_eq!(
        r.as_strided().unwrap().0.as_ptr(),
        bytemuck::cast_slice::<f32, u8>(&data).as_ptr()
    );
}

#[test]
fn heterogeneous_planar_objects_retain_checked_lending() {
    let c = color();
    let data = [0.0; 5];
    let planes = rgb_planes(&data, 3);
    let p = PlanarView::new(2, 2, &planes).unwrap().with_color(c);
    let mut metrics: Vec<Box<dyn DynPrepareReference>> = vec![
        Box::new(Erased::new(MetricFactory {
            preparations: Arc::default(),
            behavior: 0,
        })),
        Box::new(Erased::new(Erased::new(MetricFactory {
            preparations: Arc::default(),
            behavior: 0,
        }))),
    ];
    for metric in &mut metrics {
        let mut prepared = PlanarFixture(
            metric
                .warm_reference_erased(&FrameView::Planar(p.clone()), EvalOpts::new())
                .unwrap(),
        );
        let mut n = 0;
        prepared
            .with_evaluation(&p, EvalOpts::new().with_map("error"), |view| {
                view.visit_maps(|m| {
                    n += 1;
                    assert_eq!(m.spec.key(), "error");
                });
                Ok(())
            })
            .unwrap();
        assert_eq!(n, 1);
        assert!(
            prepared
                .score(&p, EvalOpts::new())
                .unwrap()
                .native::<Output>()
                .is_some()
        );
    }
}

#[test]
fn prepared_interpretation_retains_authority_and_rejects_changes() {
    let icc: Arc<[u8]> = Arc::from([1, 2, 3, 4]);
    let c = ColorSpace::icc(
        icc.clone(),
        3,
        AlphaMode::None,
        RenderingIntent::RelativeColorimetric,
    );
    let data = [1.0, 2.0, f32::NAN, 3.0, 4.0];
    let p = rgb_planes(&data, 3);
    let image = PlanarView::new(2, 2, &p)
        .unwrap()
        .with_color(c.clone())
        .with_matrix_coefficients(MatrixCoefficients::BT709)
        .with_range_override(SignalRange::Narrow);
    let metric = Erased::new(Erased::new(MetricFactory {
        preparations: Arc::default(),
        behavior: 0,
    }));
    let mut prepared = prepare_planar_reference(&metric, &image, EvalOpts::new()).unwrap();
    let independently_padded = [1.0, 2.0, f32::NAN, f32::NAN, 3.0, 4.0];
    let q = rgb_planes(&independently_padded, 4);
    let candidate = PlanarView::new(2, 2, &q)
        .unwrap()
        .with_color(c.clone())
        .with_matrix_coefficients(MatrixCoefficients::BT709)
        .with_range_override(SignalRange::Narrow);
    let result = prepared.score(&candidate, EvalOpts::new()).unwrap();
    assert_eq!(
        result.scores().next().unwrap().value.to_bits(),
        0.0f64.to_bits()
    );
    let changed_candidates = [
        PlanarView::new(2, 2, &q)
            .unwrap()
            .with_color(ColorSpace::icc(
                Arc::from([4, 3, 2, 1]),
                3,
                AlphaMode::None,
                RenderingIntent::RelativeColorimetric,
            ))
            .with_matrix_coefficients(MatrixCoefficients::BT709)
            .with_range_override(SignalRange::Narrow),
        PlanarView::new(2, 2, &q)
            .unwrap()
            .with_color(c.clone())
            .with_matrix_coefficients(MatrixCoefficients::BT2020_NCL)
            .with_range_override(SignalRange::Narrow),
        PlanarView::new(2, 2, &q)
            .unwrap()
            .with_color(c.clone())
            .with_matrix_coefficients(MatrixCoefficients::BT709)
            .with_range_override(SignalRange::Full),
        PlanarView::new(2, 2, &q)
            .unwrap()
            .with_color(c)
            .with_matrix_coefficients(MatrixCoefficients::BT709)
            .with_range_override(SignalRange::Narrow)
            .with_chroma_siting(ChromaSiting::Left),
    ];
    for candidate in &changed_candidates {
        assert_eq!(
            prepared
                .score(candidate, EvalOpts::new())
                .err()
                .unwrap()
                .error()
                .kind(),
            ErrorKind::UnsupportedInput
        );
        assert_eq!(
            prepared
                .with_evaluation::<()>(candidate, EvalOpts::new(), |_| panic!(
                    "changed interpretation reached consumer"
                ))
                .unwrap_err()
                .error()
                .kind(),
            ErrorKind::UnsupportedInput
        );
    }
    prepared
        .with_evaluation(&image, EvalOpts::new(), |_| Ok(()))
        .unwrap();
}

#[test]
fn packed_and_planar_operation_admission_share_request_classification() {
    let c = color();
    let data = [0.0; 5];
    let p = rgb_planes(&data, 3);
    let planar = PlanarView::new(2, 2, &p).unwrap().with_color(c);
    let bytes = [0; 12];
    let packed = PixelView::new(&bytes, 2, 2, 6, &formats::RGB8_SRGB).unwrap();
    let mut metric = MetricFactory {
        preparations: Arc::default(),
        behavior: 0,
    };
    for (opts, expected) in [
        (EvalOpts::new().with_map(""), ErrorKind::InvalidConfig),
        (EvalOpts::new().with_max_pixels(3), ErrorKind::Resource),
    ] {
        assert_eq!(
            score(
                &mut metric,
                &FrameView::Packed(packed.clone()),
                &FrameView::Packed(packed.clone()),
                opts
            )
            .err()
            .unwrap()
            .error()
            .kind(),
            expected
        );
        assert_eq!(
            score_planar(&mut metric, &planar, &planar, opts)
                .err()
                .unwrap()
                .error()
                .kind(),
            expected
        );
        assert_eq!(
            prepare_planar_reference(&metric, &planar, opts)
                .err()
                .unwrap()
                .error()
                .kind(),
            expected
        );
    }
    assert_eq!(metric.preparations.load(Ordering::SeqCst), 0);
}

#[test]
fn prepared_planar_binds_plane_extent_and_subsampling_phase_while_allowing_strides_and_equivalent_origins()
 {
    struct U8Score(f64);
    impl Evaluation for U8Score {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            std::iter::once(Score::new(&SCORE, self.0))
        }
    }
    struct U8Prepared(f64);
    struct U8Metric;

    fn sum_u8_planes(p: &FrameView<'_>) -> f64 {
        planar(p)
            .planes()
            .iter()
            .flat_map(|pl| (0..pl.height()).flat_map(move |y| pl.row(y).iter().copied()))
            .map(f64::from)
            .sum()
    }

    impl Metric for U8Metric {
        type Output = U8Score;
        fn id(&self) -> MetricId {
            MetricId::new("u8-planar", Implementation::new("u8-planar-test", "1", 1))
        }
        fn evaluate(
            &mut self,
            r: &FrameView<'_>,
            c: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<U8Score> {
            self.warm_reference(r, opts)?.evaluate(c, opts)
        }
    }
    impl PrepareReference for U8Metric {
        type Prepared = U8Prepared;
        fn warm_reference(&self, r: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<U8Prepared> {
            Ok(U8Prepared(sum_u8_planes(r)))
        }
    }
    impl WarmReference for U8Prepared {
        type Output = U8Score;
        fn evaluate(&mut self, c: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<U8Score> {
            opts.checkpoint()?;
            Ok(U8Score(sum_u8_planes(c) - self.0))
        }
    }

    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
    let cb_fmt = PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2);
    let cr_fmt = PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2);

    // 6x4 4:2:0 parent frame (chroma 3x2) with stride 6/3, and an independently strided 6x4 frame (stride 8/4).
    let y_a = vec![10u8; 6 * 4];
    let cb_a = vec![128u8; 3 * 2];
    let cr_a = vec![128u8; 3 * 2];
    let planes_a = [
        PlaneView::new(&y_a, 6, 4, 6, y_fmt).unwrap(),
        PlaneView::new(&cb_a, 3, 2, 3, cb_fmt).unwrap(),
        PlaneView::new(&cr_a, 3, 2, 3, cr_fmt).unwrap(),
    ];
    let frame_a = PlanarView::new(6, 4, &planes_a)
        .unwrap()
        .with_chroma_siting(ChromaSiting::Left)
        .with_matrix_coefficients(MatrixCoefficients::BT709);

    let y_b = vec![10u8; 8 * 4];
    let cb_b = vec![128u8; 4 * 2];
    let cr_b = vec![128u8; 4 * 2];
    let planes_b = [
        PlaneView::new(&y_b, 6, 4, 8, y_fmt).unwrap(),
        PlaneView::new(&cb_b, 3, 2, 4, cb_fmt).unwrap(),
        PlaneView::new(&cr_b, 3, 2, 4, cr_fmt).unwrap(),
    ];
    let frame_b = PlanarView::new(6, 4, &planes_b)
        .unwrap()
        .with_chroma_siting(ChromaSiting::Left)
        .with_matrix_coefficients(MatrixCoefficients::BT709);

    // 1. 2x2 crops at (0,0) vs (1,0): chroma extent changes (1x1 vs 2x1) -> DimensionMismatch on BOTH entry points.
    let crop2_even = frame_a.crop(PixelRect::new(0, 0, 2, 2)).unwrap();
    let crop2_odd = frame_a.crop(PixelRect::new(1, 0, 2, 2)).unwrap();
    let crop2_equiv_strided = frame_b.crop(PixelRect::new(2, 0, 2, 2)).unwrap();
    assert_eq!(crop2_even.planes()[1].width(), 1);
    assert_eq!(crop2_odd.planes()[1].width(), 2);

    let m = U8Metric;
    let mut prep2 = prepare_planar_reference(&m, &crop2_even, EvalOpts::new()).unwrap();
    assert_eq!(
        prep2
            .score(&crop2_odd, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::DimensionMismatch
    );
    assert_eq!(
        prep2
            .with_evaluation::<()>(&crop2_odd, EvalOpts::new(), |_| {
                panic!("mismatched plane extent reached consumer")
            })
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::DimensionMismatch
    );
    // Phase-equivalent origin (2,0) with different stride succeeds on BOTH entry points!
    assert_eq!(
        prep2
            .score(&crop2_equiv_strided, EvalOpts::new())
            .unwrap()
            .0,
        0.0
    );
    let via_lend = prep2
        .with_evaluation(&crop2_equiv_strided, EvalOpts::new(), |v| {
            let mut sum = None;
            v.visit_scores(|s| sum = Some(s.value));
            Ok(sum.unwrap())
        })
        .unwrap();
    assert_eq!(via_lend, 0.0);

    // 2. 3x2 crops at (0,0) vs (1,0): SAME chroma extent (2x1), OPPOSITE phase ((0,0) vs (1,0)) -> UnsupportedInput!
    let crop3_even = frame_a.crop(PixelRect::new(0, 0, 3, 2)).unwrap();
    let crop3_odd = frame_a.crop(PixelRect::new(1, 0, 3, 2)).unwrap();
    let crop3_equiv_strided = frame_b.crop(PixelRect::new(2, 0, 3, 2)).unwrap();
    assert_eq!(crop3_even.planes()[1].width(), 2);
    assert_eq!(crop3_odd.planes()[1].width(), 2);
    assert_eq!(crop3_even.crop_origin(), (0, 0));
    assert_eq!(crop3_odd.crop_origin(), (1, 0));

    let mut prep3 = prepare_planar_reference(&m, &crop3_even, EvalOpts::new()).unwrap();
    assert_eq!(
        prep3
            .score(&crop3_odd, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );
    assert_eq!(
        prep3
            .with_evaluation::<()>(&crop3_odd, EvalOpts::new(), |_| {
                panic!("mismatched subsampling phase reached consumer")
            })
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );
    // Phase-equivalent origin (2,0) with different stride succeeds on BOTH entry points!
    assert_eq!(
        prep3
            .score(&crop3_equiv_strided, EvalOpts::new())
            .unwrap()
            .0,
        0.0
    );
    assert_eq!(
        prep3
            .with_evaluation(&crop3_equiv_strided, EvalOpts::new(), |v| {
                let mut sum = None;
                v.visit_scores(|s| sum = Some(s.value));
                Ok(sum.unwrap())
            })
            .unwrap(),
        0.0
    );

    // 3. Auxiliary planes no longer inhabit a primary PlanarView. Invalid
    // component geometry is rejected at construction, before metric admission.
    let y4 = vec![5u8; 16];
    let alpha2 = vec![7u8; 4];
    let invalid = [
        PlaneView::new(&y4, 4, 4, 4, y_fmt).unwrap(),
        PlaneView::new(
            &alpha2,
            2,
            2,
            2,
            PlaneFormat::new(PlaneRole::Alpha, SampleType::U8),
        )
        .unwrap(),
    ];
    assert!(PlanarView::new(4, 4, &invalid).is_err());
}

// Test-only constructors keep plane-oriented fixture setup concise; every call
// exercises the unified production FrameView and checked PreparedReference.
fn planar<'a, 'b>(f: &'b FrameView<'a>) -> &'b PlanarView<'a> {
    let FrameView::Planar(p) = f else {
        panic!("planar test fixture")
    };
    p
}
fn score_planar<M: Metric>(
    m: &mut M,
    r: &PlanarView<'_>,
    d: &PlanarView<'_>,
    o: EvalOpts<'_>,
) -> MetricResult<M::Output> {
    score(
        m,
        &FrameView::Planar(r.clone()),
        &FrameView::Planar(d.clone()),
        o,
    )
}
struct PlanarFixture<P>(P);
impl<P: WarmReference> PlanarFixture<P> {
    fn score(&mut self, p: &PlanarView<'_>, o: EvalOpts<'_>) -> MetricResult<P::Output> {
        self.0.evaluate(&FrameView::Planar(p.clone()), o)
    }
    fn with_evaluation<T>(
        &mut self,
        p: &PlanarView<'_>,
        o: EvalOpts<'_>,
        consume: impl FnOnce(EvaluationRef<'_>) -> MetricResult<T>,
    ) -> MetricResult<T> {
        let mut consume = Some(consume);
        let mut output = None;
        self.0
            .with_evaluation(&FrameView::Planar(p.clone()), o, &mut |view| {
                output = Some(consume.take().expect("checked exactly-once callback")(
                    *view,
                )?);
                Ok(())
            })?;
        output.ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Internal)))
    }
}
fn prepare_planar_reference<M: PrepareReference>(
    m: &M,
    r: &PlanarView<'_>,
    o: EvalOpts<'_>,
) -> MetricResult<PlanarFixture<PreparedReference<M::Prepared>>> {
    prepare_reference(m, &FrameView::Planar(r.clone()), o).map(PlanarFixture)
}

#[test]
fn bare_metric_error_is_zero_allocation_and_const_and_reexports_stop_reason() {
    const OOM: MetricError = MetricError::new(ErrorKind::Resource);
    const CANCEL: MetricError = MetricError::stopped(StopReason::Cancelled);
    assert_eq!(OOM.kind(), ErrorKind::Resource);
    assert_eq!(CANCEL.kind(), ErrorKind::Stopped(StopReason::Cancelled));
    assert!(OOM.metric().is_none());
    assert!(OOM.message().is_none());
    assert!(OOM.detail().is_none());

    let info = allocation_counter::measure(|| {
        let e1 = MetricError::new(ErrorKind::Resource);
        let e2 = MetricError::stopped(StopReason::TimedOut);
        assert_eq!(e1.kind(), ErrorKind::Resource);
        assert_eq!(e2.kind(), ErrorKind::Stopped(StopReason::TimedOut));
    });
    assert_eq!(
        info.count_total, 0,
        "bare MetricError::new / stopped must allocate 0 times"
    );
}

struct SharedOutput {
    sum: f64,
}
impl Evaluation for SharedOutput {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&SCORE, self.sum))
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        core::iter::empty()
    }
}
struct SharedMetric;
struct SharedCache {
    sum_ref: f64,
}
struct SharedPatchSession {
    sum_ref: f64,
}
impl Metric for SharedMetric {
    type Output = SharedOutput;
    fn id(&self) -> MetricId {
        MetricId::new("shared", Implementation::new("test", "0.1", 0))
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        d: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<SharedOutput> {
        let mut c = self.warm_reference(r, o)?;
        c.evaluate(d, o)
    }
}
impl PrepareReference for SharedMetric {
    type Prepared = SharedCache;
    fn warm_reference(&self, r: &FrameView<'_>, _o: EvalOpts<'_>) -> MetricResult<SharedCache> {
        let sum_ref = match r {
            FrameView::Packed(p) => p.row(0).iter().map(|&b| f64::from(b)).sum(),
            FrameView::Planar(p) => f64::from(p.planes()[0].row(0)[0]),
            _ => 0.0,
        };
        Ok(SharedCache { sum_ref })
    }
}
impl WarmReference for SharedCache {
    type Output = SharedOutput;
    fn evaluate(&mut self, d: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<SharedOutput> {
        self.evaluate_shared(d, o)
    }
    fn evaluate_shared(&self, d: &FrameView<'_>, _o: EvalOpts<'_>) -> MetricResult<SharedOutput> {
        let sum_cand: f64 = match d {
            FrameView::Packed(p) => p.row(0).iter().map(|&b| f64::from(b)).sum(),
            FrameView::Planar(p) => f64::from(p.planes()[0].row(0)[0]),
            _ => 0.0,
        };
        Ok(SharedOutput {
            sum: (self.sum_ref - sum_cand).abs(),
        })
    }
}
impl PreparePatchSession for SharedCache {
    type Session<'a>
        = SharedPatchSession
    where
        Self: 'a;
    fn warm_patch_session<'a>(
        &'a self,
        _baseline: &FrameView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        Ok(SharedPatchSession {
            sum_ref: self.sum_ref,
        })
    }
}
impl PatchSession for SharedPatchSession {
    type Output = SharedOutput;
    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let out = SharedOutput { sum: self.sum_ref };
        consumer(&EvaluationRef::new(&out))
    }
    fn reset_candidate(
        &mut self,
        _b: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> MetricResult<SharedOutput> {
        Ok(SharedOutput { sum: self.sum_ref })
    }
    fn probe_patch(
        &mut self,
        _r: PixelRect,
        _p: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> MetricResult<SharedOutput> {
        Ok(SharedOutput { sum: self.sum_ref })
    }
    fn apply_patch(
        &mut self,
        _r: PixelRect,
        _p: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> MetricResult<SharedOutput> {
        Ok(SharedOutput { sum: self.sum_ref })
    }
}

#[test]
fn score_shared_works_directly_and_through_dyn_warm_reference_across_threads() {
    let ref_bytes = [10u8; 12];
    let cand_bytes = [15u8; 12];
    let r = FrameView::Packed(PixelView::new(&ref_bytes, 2, 2, 6, &formats::RGB8_SRGB).unwrap());
    let c = FrameView::Packed(PixelView::new(&cand_bytes, 2, 2, 6, &formats::RGB8_SRGB).unwrap());

    let prepared = Arc::new(prepare_reference(&SharedMetric, &r, EvalOpts::new()).unwrap());
    let direct_out = prepared.score_shared(&c, EvalOpts::new()).unwrap();
    assert_eq!(direct_out.sum, 30.0);
    let mut direct_seen = None;
    prepared
        .with_evaluation_shared(&c, EvalOpts::new(), &mut |v| {
            direct_seen = v.primary_score().map(|sc| sc.value);
            Ok(())
        })
        .unwrap();
    assert_eq!(direct_seen, Some(30.0));

    #[cfg(not(target_arch = "wasm32"))]
    std::thread::scope(|s| {
        for _ in 0..4 {
            let p = Arc::clone(&prepared);
            let cv = c.clone();
            s.spawn(move || {
                let out = p.score_shared(&cv, EvalOpts::new()).unwrap();
                assert_eq!(out.sum, 30.0);
                let mut seen = None;
                p.with_evaluation_shared(&cv, EvalOpts::new(), &mut |v| {
                    seen = v.primary_score().map(|sc| sc.value);
                    Ok(())
                })
                .unwrap();
                assert_eq!(seen, Some(30.0));
            });
        }
    });

    // Also forwarded through `Erased` -> `Arc<dyn DynWarmReference + Send + Sync>`.
    let factory = Erased::new(SharedMetric).enable_sync();
    let dyn_ref: Arc<dyn DynWarmReference + Send + Sync> = Arc::from(
        factory
            .warm_reference_erased_sync(&r, EvalOpts::new())
            .unwrap()
            .unwrap(),
    );
    let erased_out = dyn_ref.evaluate_shared(&c, EvalOpts::new()).unwrap();
    assert_eq!(erased_out.native::<SharedOutput>().unwrap().sum, 30.0);
}

#[test]
fn subsampled_patch_session_enforces_chroma_aligned_rects_and_allows_frame_edges() {
    // 5x5 4:2:0 YCbCr frame -> Y is 5x5, Cb/Cr are 3x3 (odd right/bottom edges).
    let y_buf = vec![128u8; 5 * 5];
    let cb_buf = vec![128u8; 3 * 3];
    let cr_buf = vec![128u8; 3 * 3];
    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
    let cb_fmt = PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2);
    let cr_fmt = PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2);
    let full_planes = [
        PlaneView::new(&y_buf, 5, 5, 5, y_fmt).unwrap(),
        PlaneView::new(&cb_buf, 3, 3, 3, cb_fmt).unwrap(),
        PlaneView::new(&cr_buf, 3, 3, 3, cr_fmt).unwrap(),
    ];
    let full = FrameView::Planar(PlanarView::new(5, 5, &full_planes).unwrap());
    let prepared = prepare_reference(&SharedMetric, &full, EvalOpts::new()).unwrap();
    let mut sess = prepared
        .prepare_patch_session(&full, EvalOpts::new())
        .unwrap();

    // Even interior (2, 2, 2, 2) -> aligned -> accepted.
    let aligned_rect = PixelRect::new(2, 2, 2, 2);
    let aligned_patch = full.crop(aligned_rect).unwrap();
    sess.probe_patch(aligned_rect, &aligned_patch, EvalOpts::new())
        .unwrap();

    // Right/bottom odd frame edge (2, 2, 3, 3) -> x/y even, ends at frame edge (5, 5) -> accepted.
    let edge_rect = PixelRect::new(2, 2, 3, 3);
    let edge_patch = full.crop(edge_rect).unwrap();
    sess.probe_patch(edge_rect, &edge_patch, EvalOpts::new())
        .unwrap();

    // Odd origin (1, 0, 2, 2) -> unaligned -> refused with InvalidInput.
    let odd_x_rect = PixelRect::new(1, 0, 2, 2);
    let odd_x_patch = full.crop(odd_x_rect).unwrap();
    assert_eq!(
        sess.probe_patch(odd_x_rect, &odd_x_patch, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Even origin but odd non-edge end (0, 0, 3, 2) -> unaligned -> refused with InvalidInput.
    let odd_w_rect = PixelRect::new(0, 0, 3, 2);
    let odd_w_patch = full.crop(odd_w_rect).unwrap();
    assert_eq!(
        sess.probe_patch(odd_w_rect, &odd_w_patch, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::InvalidInput
    );
}
