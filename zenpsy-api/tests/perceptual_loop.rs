use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use zenpsy_api::zenpixels::{
    ColorSpace, F16Sample, PixelView, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleStride,
    SampleType, SignalRange, formats,
};
use zenpsy_api::{
    Direction, DynPreparePlanarReference, DynPrepareReference, Erased, EvalOpts, Evaluation,
    EvaluationRef, Implementation, MapGrid, MapView, Metric, MetricId, MetricResult, PlanarMetric,
    PlanarWarmReference, PreparePlanarReference, PrepareReference, Score, ScoreSpec, WarmReference,
    prepare_planar_reference, prepare_reference,
};

#[test]
fn score_spec_loss_handles_directions_and_edge_values() {
    let lower = ScoreSpec::new("dist", Direction::Lower).with_perfect(0.0);
    assert_eq!(lower.loss(0.0), Some(0.0));
    assert_eq!(lower.loss(1.5), Some(1.5));
    assert_eq!(lower.loss(-0.25), Some(0.0));
    assert_eq!(lower.loss(f64::NAN), None);
    assert_eq!(lower.loss(f64::INFINITY), None);

    let higher = ScoreSpec::new("ssim2", Direction::Higher).with_perfect(100.0);
    assert_eq!(higher.loss(100.0), Some(0.0));
    assert_eq!(higher.loss(82.5), Some(17.5));
    assert_eq!(higher.loss(101.0), Some(0.0));
    assert_eq!(Score::new(&higher, 91.0).loss(), Some(9.0));

    let psnr = ScoreSpec::new("psnr", Direction::Higher).with_perfect(f64::INFINITY);
    assert_eq!(psnr.loss(40.0), None);

    let no_perfect = ScoreSpec::new("raw", Direction::Lower);
    assert_eq!(no_perfect.loss(1.0), None);

    let unordered = ScoreSpec::new("diag", Direction::Unordered).with_perfect(0.0);
    assert_eq!(unordered.loss(0.0), None);
}

#[test]
fn map_grid_and_map_view_typed_accessors_work_on_strided_planes() {
    let aligned = MapGrid::new(16, 12).unwrap();
    assert!(aligned.is_pixel_aligned());
    assert_eq!(aligned.cell_bounds(3, 4), (3, 4, 4, 5));

    let subsampled = MapGrid::new(16, 12)
        .unwrap()
        .with_cells(-2, 1, 4, 3)
        .unwrap();
    assert!(!subsampled.is_pixel_aligned());
    assert_eq!(subsampled.cell_bounds(0, 0), (-2, 1, 2, 4));
    assert_eq!(subsampled.cell_bounds(2, 3), (6, 10, 10, 13));

    // Strided f32 map with NaN padding in the gutter
    let f32_spec = ScoreSpec::new("diff", Direction::Lower).with_perfect(0.0);
    let f32_buf: [f32; 10] = [
        0.25,
        0.75,
        1.25,
        f32::NAN,
        f32::NAN,
        2.0,
        3.0,
        4.0,
        f32::NAN,
        f32::NAN,
    ];
    let f32_plane = PlaneView::from_samples_strided(
        &f32_buf,
        3,
        2,
        SampleStride(5),
        PlaneFormat::new(PlaneRole::Y, SampleType::F32),
    )
    .unwrap();
    let f32_map = MapView::new(&f32_spec, f32_plane, MapGrid::new(3, 2).unwrap());
    assert_eq!(f32_map.width(), 3);
    assert_eq!(f32_map.height(), 2);
    assert_eq!(f32_map.f32_row(0), Some(&[0.25f32, 0.75, 1.25][..]));
    assert_eq!(f32_map.f32_row(1), Some(&[2.0f32, 3.0, 4.0][..]));
    assert_eq!(f32_map.f32_row(2), None);
    assert_eq!(f32_map.sample_f64(2, 1), Some(4.0));
    assert_eq!(f32_map.loss_at(1, 0), Some(0.75));
    assert_eq!(f32_map.sample_f64(3, 0), None);

    // Higher-is-better u16 map (e.g., scaled [0, 1000] quality map)
    let u16_spec = ScoreSpec::new("q16", Direction::Higher).with_perfect(1000.0);
    let u16_buf: [u16; 6] = [950, 800, 0xFFFF, 1000, 725, 0xFFFF];
    let u16_plane = PlaneView::from_samples_strided(
        &u16_buf,
        2,
        2,
        SampleStride(3),
        PlaneFormat::new(PlaneRole::Y, SampleType::U16),
    )
    .unwrap();
    let u16_map = MapView::new(&u16_spec, u16_plane, MapGrid::new(2, 2).unwrap());
    assert_eq!(u16_map.f32_row(0), None);
    assert_eq!(u16_map.sample_f64(0, 0), Some(950.0));
    assert_eq!(u16_map.loss_at(0, 0), Some(50.0));
    assert_eq!(u16_map.loss_at(1, 1), Some(275.0));

    // F16 sample decoding
    let f16_buf: [F16Sample; 2] = [F16Sample::ONE, F16Sample::ZERO];
    let f16_plane = PlaneView::from_samples(
        &f16_buf,
        2,
        1,
        PlaneFormat::new(PlaneRole::Y, SampleType::F16),
    )
    .unwrap();
    let f16_map = MapView::new(&f32_spec, f16_plane, MapGrid::new(2, 1).unwrap());
    assert_eq!(f16_map.sample_f64(0, 0), Some(1.0));
    assert_eq!(f16_map.loss_at(1, 0), Some(0.0));
}

struct LoopTestEval {
    primary: f64,
    secondary: f64,
    map_data: Vec<f32>,
    w: u32,
    h: u32,
    with_map: bool,
}

static PRIMARY_SPEC: ScoreSpec = ScoreSpec::new("score", Direction::Higher).with_perfect(100.0);
static SECONDARY_SPEC: ScoreSpec = ScoreSpec::new("aux", Direction::Lower).with_perfect(0.0);
static STEER_MAP_SPEC: ScoreSpec = ScoreSpec::new("steer_map", Direction::Lower).with_perfect(0.0);

impl Evaluation for LoopTestEval {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        [
            Score::new(&PRIMARY_SPEC, self.primary),
            Score::new(&SECONDARY_SPEC, self.secondary),
        ]
        .into_iter()
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        let map = if self.with_map {
            let plane = PlaneView::from_samples(
                &self.map_data,
                self.w,
                self.h,
                PlaneFormat::new(PlaneRole::Y, SampleType::F32),
            )
            .unwrap();
            Some(MapView::new(
                &STEER_MAP_SPEC,
                plane,
                MapGrid::new(self.w, self.h).unwrap(),
            ))
        } else {
            None
        };
        map.into_iter()
    }
}

struct LoopTestMetric {
    scratch_releases: Arc<AtomicUsize>,
}

struct LoopTestPrepared {
    w: u32,
    h: u32,
    scratch: Vec<f32>,
    scratch_releases: Arc<AtomicUsize>,
}

impl Metric for LoopTestMetric {
    type Output = LoopTestEval;
    fn id(&self) -> MetricId {
        MetricId::new("loop-test", Implementation::new("test", "0.1.0", 1))
    }
    fn steering_map_key(&self) -> Option<&str> {
        Some("steer_map")
    }
    fn evaluate(
        &mut self,
        r: &PixelView<'_>,
        _d: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let n = (r.width() * r.height()) as usize;
        Ok(LoopTestEval {
            primary: 92.5,
            secondary: 0.75,
            map_data: vec![0.5; n],
            w: r.width(),
            h: r.height(),
            with_map: opts.diagnostics(),
        })
    }
}

impl PrepareReference for LoopTestMetric {
    type Prepared<'a> = LoopTestPrepared;
    fn estimated_reference_bytes(&self, width: u32, height: u32) -> Option<u64> {
        Some(u64::from(width) * u64::from(height) * 16)
    }
    fn warm_reference(
        &mut self,
        reference: &PixelView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared<'_>> {
        Ok(LoopTestPrepared {
            w: reference.width(),
            h: reference.height(),
            scratch: vec![0.0; (reference.width() * reference.height()) as usize],
            scratch_releases: Arc::clone(&self.scratch_releases),
        })
    }
}

impl WarmReference for LoopTestPrepared {
    type Output = LoopTestEval;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.scratch.clear();
        self.scratch.shrink_to_fit();
        self.scratch_releases.fetch_add(1, Ordering::SeqCst);
    }
    fn evaluate(&mut self, _d: &PixelView<'_>, opts: EvalOpts<'_>) -> MetricResult<Self::Output> {
        let n = (self.w * self.h) as usize;
        self.scratch.resize(n, 0.25);
        self.scratch.fill(0.25);
        Ok(LoopTestEval {
            primary: 95.0,
            secondary: 0.25,
            map_data: self.scratch.clone(),
            w: self.w,
            h: self.h,
            with_map: opts.diagnostics(),
        })
    }
}

impl PlanarMetric for LoopTestMetric {
    fn evaluate_planar(
        &mut self,
        r: &PlanarView<'_>,
        _d: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let n = (r.width() * r.height()) as usize;
        Ok(LoopTestEval {
            primary: 92.5,
            secondary: 0.75,
            map_data: vec![0.5; n],
            w: r.width(),
            h: r.height(),
            with_map: opts.diagnostics(),
        })
    }
}

impl PreparePlanarReference for LoopTestMetric {
    type PlanarPrepared = LoopTestPrepared;
    fn estimated_reference_bytes(&self, width: u32, height: u32) -> Option<u64> {
        Some(u64::from(width) * u64::from(height) * 12)
    }
    fn warm_planar_reference(
        &mut self,
        reference: &PlanarView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarPrepared> {
        Ok(LoopTestPrepared {
            w: reference.width(),
            h: reference.height(),
            scratch: vec![0.0; (reference.width() * reference.height()) as usize],
            scratch_releases: Arc::clone(&self.scratch_releases),
        })
    }
}

impl PlanarWarmReference for LoopTestPrepared {
    type Output = LoopTestEval;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.scratch.clear();
        self.scratch.shrink_to_fit();
        self.scratch_releases.fetch_add(1, Ordering::SeqCst);
    }
    fn evaluate_planar(
        &mut self,
        _d: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let n = (self.w * self.h) as usize;
        self.scratch.resize(n, 0.25);
        self.scratch.fill(0.25);
        Ok(LoopTestEval {
            primary: 95.0,
            secondary: 0.25,
            map_data: self.scratch.clone(),
            w: self.w,
            h: self.h,
            with_map: opts.diagnostics(),
        })
    }
}

#[test]
fn prepared_helpers_forwarding_and_scratch_release() {
    let releases = Arc::new(AtomicUsize::new(0));
    let mut metric = LoopTestMetric {
        scratch_releases: Arc::clone(&releases),
    };
    assert_eq!(metric.steering_map_key(), Some("steer_map"));
    assert_eq!(
        PrepareReference::estimated_reference_bytes(&metric, 4, 4),
        Some(256)
    );
    assert_eq!(
        PreparePlanarReference::estimated_reference_bytes(&metric, 4, 4),
        Some(192)
    );

    // Packed prepared + Evaluation lookup helpers
    let buf = vec![0u8; 4 * 4 * 3];
    let pv = PixelView::new(&buf, 4, 4, 12, &formats::RGB8_SRGB).unwrap();
    let mut prep = prepare_reference(&mut metric, &pv, EvalOpts::new()).unwrap();
    assert_eq!(prep.size(), (4, 4));
    assert!(prep.is_deterministic());
    let eval = prep
        .score(&pv, EvalOpts::new().with_map("steer_map"))
        .unwrap();
    assert_eq!(eval.primary_score().unwrap().value, 95.0);
    assert_eq!(eval.score("aux").unwrap().value, 0.25);
    assert_eq!(eval.primary_map().unwrap().spec.key(), "steer_map");
    assert_eq!(eval.map("steer_map").unwrap().width(), 4);
    prep.release_scratch();
    assert_eq!(releases.load(Ordering::SeqCst), 1);

    // Planar prepared + lending EvaluationRef helpers
    let plane_data = vec![0.5f32; 16];
    let pr = PlaneView::from_samples(
        &plane_data,
        4,
        4,
        PlaneFormat::new(PlaneRole::R, SampleType::F32),
    )
    .unwrap();
    let pg = PlaneView::from_samples(
        &plane_data,
        4,
        4,
        PlaneFormat::new(PlaneRole::G, SampleType::F32),
    )
    .unwrap();
    let pb = PlaneView::from_samples(
        &plane_data,
        4,
        4,
        PlaneFormat::new(PlaneRole::B, SampleType::F32),
    )
    .unwrap();
    let planar = PlanarView::new(4, 4, &[pr, pg, pb])
        .unwrap()
        .with_color(ColorSpace::LINEAR_SRGB)
        .with_range_override(SignalRange::Full);
    let mut pprep = prepare_planar_reference(&mut metric, &planar, EvalOpts::new()).unwrap();
    assert_eq!(pprep.size(), (4, 4));
    assert!(pprep.is_deterministic());
    let loss = pprep
        .with_evaluation(&planar, EvalOpts::new().with_map("steer_map"), |view| {
            assert_eq!(view.primary_score().unwrap().value, 95.0);
            assert_eq!(view.score("aux").unwrap().value, 0.25);
            assert_eq!(view.primary_map().unwrap().spec.key(), "steer_map");
            assert_eq!(view.map("steer_map").unwrap().loss_at(0, 0), Some(0.25));
            Ok(view.primary_score().unwrap().loss().unwrap())
        })
        .unwrap();
    assert_eq!(loss, 5.0);
    pprep.release_scratch();
    assert_eq!(releases.load(Ordering::SeqCst), 2);

    // Erased + DynPrepareReference + DynPreparePlanarReference forwarding
    let mut erased = Erased::new(LoopTestMetric {
        scratch_releases: Arc::clone(&releases),
    });
    assert_eq!(erased.steering_map_key(), Some("steer_map"));
    assert_eq!(
        DynPrepareReference::estimated_reference_bytes(&erased, 4, 4),
        Some(256)
    );
    assert_eq!(
        DynPreparePlanarReference::estimated_reference_bytes(&erased, 4, 4),
        Some(192)
    );
    let mut dyn_packed = erased.prepare(&pv, EvalOpts::new()).unwrap();
    assert!(dyn_packed.is_deterministic());
    dyn_packed.release_scratch();
    assert_eq!(releases.load(Ordering::SeqCst), 3);
    drop(dyn_packed);

    let mut dyn_planar = erased.prepare_planar(&planar, EvalOpts::new()).unwrap();
    assert!(dyn_planar.is_deterministic());
    dyn_planar.release_scratch();
    assert_eq!(releases.load(Ordering::SeqCst), 4);
}

#[test]
fn validation_handles_more_than_eight_score_keys_and_rejects_duplicates() {
    struct WideEval {
        specs: Vec<ScoreSpec>,
    }
    impl Evaluation for WideEval {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            self.specs
                .iter()
                .enumerate()
                .map(|(i, s)| Score::new(s, i as f64))
        }
    }
    struct WideMetric {
        duplicate: bool,
    }
    impl Metric for WideMetric {
        type Output = WideEval;
        fn id(&self) -> MetricId {
            MetricId::new("wide", Implementation::new("test", "0.1", 1))
        }
        fn evaluate(
            &mut self,
            _r: &PixelView<'_>,
            _d: &PixelView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            let mut specs: Vec<ScoreSpec> = (0..12)
                .map(|i| ScoreSpec::new("k", Direction::Lower).with_key(format!("k{i}")))
                .collect();
            if self.duplicate {
                specs.push(ScoreSpec::new("k", Direction::Lower).with_key("k9"));
            }
            Ok(WideEval { specs })
        }
    }

    let buf = vec![0u8; 4 * 4 * 3];
    let pv = PixelView::new(&buf, 4, 4, 12, &formats::RGB8_SRGB).unwrap();

    let mut ok_m = WideMetric { duplicate: false };
    let ev = zenpsy_api::score(&mut ok_m, &pv, &pv, EvalOpts::new()).unwrap();
    assert_eq!(EvaluationRef::new(&ev).score("k11").unwrap().value, 11.0);

    let mut dup_m = WideMetric { duplicate: true };
    let err = zenpsy_api::score(&mut dup_m, &pv, &pv, EvalOpts::new());
    assert!(err.is_err());
}
