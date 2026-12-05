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
    ColorSpace::Rgb {
        primaries: Primaries::Bt709,
        transfer: Transfer::Linear,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        diffuse_white: None,
    }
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
    let other_color = ColorSpace::Rgb {
        primaries: Primaries::Bt2020,
        transfer: Transfer::Linear,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        diffuse_white: None,
    };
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
        r.data().as_ptr(),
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
    let c = ColorSpace::Icc {
        profile: icc.clone(),
        color_channels: 3,
        alpha: AlphaMode::None,
        intent: RenderingIntent::RelativeColorimetric,
    };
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
            .with_color(ColorSpace::Icc {
                profile: Arc::from([4, 3, 2, 1]),
                color_channels: 3,
                alpha: AlphaMode::None,
                intent: RenderingIntent::RelativeColorimetric,
            })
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

    // 3. Auxiliary plane extent mismatch (same full-frame 4x4, Auxiliary plane 4x4 vs 2x2) -> DimensionMismatch!
    let aux_fmt = PlaneFormat::new(PlaneRole::extra(0), SampleType::U8);
    let y4 = vec![5u8; 16];
    let aux4 = vec![7u8; 16];
    let aux2 = vec![7u8; 4];
    let ref_aux_planes = [
        PlaneView::new(&y4, 4, 4, 4, y_fmt).unwrap(),
        PlaneView::new(&aux4, 4, 4, 4, aux_fmt).unwrap(),
    ];
    let cand_aux_planes = [
        PlaneView::new(&y4, 4, 4, 4, y_fmt).unwrap(),
        PlaneView::new(&aux2, 2, 2, 2, aux_fmt).unwrap(),
    ];
    let ref_aux = PlanarView::new(4, 4, &ref_aux_planes).unwrap();
    let cand_aux = PlanarView::new(4, 4, &cand_aux_planes).unwrap();
    let mut prep_aux = prepare_planar_reference(&m, &ref_aux, EvalOpts::new()).unwrap();
    assert_eq!(
        prep_aux
            .score(&cand_aux, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::DimensionMismatch
    );
    assert_eq!(
        prep_aux
            .with_evaluation::<()>(&cand_aux, EvalOpts::new(), |_| {
                panic!("mismatched auxiliary plane extent reached consumer")
            })
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::DimensionMismatch
    );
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
