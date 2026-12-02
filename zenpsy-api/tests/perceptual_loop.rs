use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use zenpsy_api::{zenpixels::*, *};

fn linear_color() -> ColorSpace {
    ColorSpace::Rgb {
        primaries: Primaries::Bt709,
        transfer: Transfer::Linear,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        diffuse_white: None,
    }
}

fn rgb_planes(data: &[f32], width: u32, height: u32, stride_samples: usize) -> [PlaneView<'_>; 3] {
    [PlaneRole::R, PlaneRole::G, PlaneRole::B].map(|role| {
        PlaneView::from_samples_strided(
            data,
            width,
            height,
            SampleStride(stride_samples),
            PlaneFormat::new(role, SampleType::F32),
        )
        .unwrap()
    })
}

struct SimilarityOutput {
    score: f64,
    aux: f64,
    map_u16: [u16; 4],
    map_f32: [f32; 6], // 2x2 with stride 3 samples (1 padding sample per row)
    scores_iter_calls: Arc<AtomicUsize>,
    maps_iter_calls: Arc<AtomicUsize>,
}

static HEADLINE: ScoreSpec = ScoreSpec::new("similarity", Direction::Higher).with_perfect(100.0);
static AUX: ScoreSpec = ScoreSpec::new("aux", Direction::Unordered);
static MAP_COARSE: ScoreSpec = ScoreSpec::new("local_sim", Direction::Higher).with_perfect(100.0);
static MAP_F32: ScoreSpec = ScoreSpec::new("diffmap", Direction::Lower).with_perfect(0.0);

impl Evaluation for SimilarityOutput {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        self.scores_iter_calls.fetch_add(1, Ordering::SeqCst);
        [
            Score::new(&HEADLINE, self.score),
            Score::new(&AUX, self.aux),
        ]
        .into_iter()
    }
    fn visit_scores<'a>(&'a self, visitor: &mut dyn FnMut(Score<'a>)) {
        visitor(Score::new(&HEADLINE, self.score));
        visitor(Score::new(&AUX, self.aux));
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        self.maps_iter_calls.fetch_add(1, Ordering::SeqCst);
        let coarse = MapView::new(
            &MAP_COARSE,
            PlaneView::from_samples(
                &self.map_u16,
                2,
                2,
                PlaneFormat::new(PlaneRole::Y, SampleType::U16),
            )
            .unwrap(),
            MapGrid::new(4, 4).unwrap().with_cells(0, 0, 2, 2).unwrap(),
        );
        let fine = MapView::new(
            &MAP_F32,
            PlaneView::from_samples_strided(
                &self.map_f32,
                2,
                2,
                SampleStride(3),
                PlaneFormat::new(PlaneRole::Y, SampleType::F32),
            )
            .unwrap(),
            MapGrid::new(4, 4).unwrap().with_cells(0, 0, 2, 2).unwrap(),
        );
        [coarse, fine].into_iter()
    }
    fn visit_maps<'a>(&'a self, visitor: &mut dyn FnMut(MapView<'a>)) {
        visitor(MapView::new(
            &MAP_COARSE,
            PlaneView::from_samples(
                &self.map_u16,
                2,
                2,
                PlaneFormat::new(PlaneRole::Y, SampleType::U16),
            )
            .unwrap(),
            MapGrid::new(4, 4).unwrap().with_cells(0, 0, 2, 2).unwrap(),
        ));
        visitor(MapView::new(
            &MAP_F32,
            PlaneView::from_samples_strided(
                &self.map_f32,
                2,
                2,
                SampleStride(3),
                PlaneFormat::new(PlaneRole::Y, SampleType::F32),
            )
            .unwrap(),
            MapGrid::new(4, 4).unwrap().with_cells(0, 0, 2, 2).unwrap(),
        ));
    }
}

struct LoopMetric {
    scores_iter_calls: Arc<AtomicUsize>,
    maps_iter_calls: Arc<AtomicUsize>,
}

struct LoopPrepared {
    scores_iter_calls: Arc<AtomicUsize>,
    maps_iter_calls: Arc<AtomicUsize>,
}

impl LoopMetric {
    fn new() -> Self {
        Self {
            scores_iter_calls: Arc::new(AtomicUsize::new(0)),
            maps_iter_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
    fn output(&self) -> SimilarityOutput {
        SimilarityOutput {
            score: 88.5,
            aux: 3.0,
            map_u16: [100, 90, 80, 75],
            map_f32: [0.25, 0.5, f32::NAN, 1.0, 2.0, f32::NAN],
            scores_iter_calls: Arc::clone(&self.scores_iter_calls),
            maps_iter_calls: Arc::clone(&self.maps_iter_calls),
        }
    }
}

impl Metric for LoopMetric {
    type Output = SimilarityOutput;
    fn id(&self) -> MetricId {
        MetricId::new("sim-loop", Implementation::new("loop-test", "0.1.0", 1))
    }
    fn headline_score_key(&self) -> Option<&str> {
        Some("similarity")
    }
    fn primary_map_key(&self) -> Option<&str> {
        Some("local_sim")
    }
    fn evaluate(
        &mut self,
        _: &PixelView<'_>,
        _: &PixelView<'_>,
        _: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        Ok(self.output())
    }
}

impl PrepareReference for LoopMetric {
    type Prepared<'a> = LoopPrepared;
    fn warm_reference_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        let persistent = u64::from(width) * u64::from(height) * 16;
        let scratch = u64::from(width) * u64::from(height) * 8;
        Some(ReferenceMemory::new(persistent).with_eval_scratch_bytes(scratch))
    }
    fn warm_reference(
        &mut self,
        _: &PixelView<'_>,
        _: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared<'_>> {
        Ok(LoopPrepared {
            scores_iter_calls: Arc::clone(&self.scores_iter_calls),
            maps_iter_calls: Arc::clone(&self.maps_iter_calls),
        })
    }
}

impl WarmReference for LoopPrepared {
    type Output = SimilarityOutput;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn evaluate(&mut self, _: &PixelView<'_>, _: EvalOpts<'_>) -> MetricResult<Self::Output> {
        Ok(SimilarityOutput {
            score: 88.5,
            aux: 3.0,
            map_u16: [100, 90, 80, 75],
            map_f32: [0.25, 0.5, f32::NAN, 1.0, 2.0, f32::NAN],
            scores_iter_calls: Arc::clone(&self.scores_iter_calls),
            maps_iter_calls: Arc::clone(&self.maps_iter_calls),
        })
    }
}

impl PlanarMetric for LoopMetric {
    fn evaluate_planar(
        &mut self,
        r: &PlanarView<'_>,
        d: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.warm_planar_reference(r, opts)?
            .evaluate_planar(d, opts)
    }
}

impl PreparePlanarReference for LoopMetric {
    type PlanarPrepared = LoopPrepared;
    fn warm_planar_reference_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(
            u64::from(width) * u64::from(height) * 12,
        ))
    }
    fn warm_planar_reference(
        &mut self,
        _: &PlanarView<'_>,
        _: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarPrepared> {
        Ok(LoopPrepared {
            scores_iter_calls: Arc::clone(&self.scores_iter_calls),
            maps_iter_calls: Arc::clone(&self.maps_iter_calls),
        })
    }
}

impl PlanarWarmReference for LoopPrepared {
    type Output = SimilarityOutput;
    fn is_planar_deterministic(&self) -> bool {
        true
    }
    fn evaluate_planar(
        &mut self,
        _: &PlanarView<'_>,
        _: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        Ok(SimilarityOutput {
            score: 88.5,
            aux: 3.0,
            map_u16: [100, 90, 80, 75],
            map_f32: [0.25, 0.5, f32::NAN, 1.0, 2.0, f32::NAN],
            scores_iter_calls: Arc::clone(&self.scores_iter_calls),
            maps_iter_calls: Arc::clone(&self.maps_iter_calls),
        })
    }
}

struct NrMetric;
impl NoReferenceMetric for NrMetric {
    type Output = SimilarityOutput;
    fn id(&self) -> MetricId {
        MetricId::new("nr-loop", Implementation::new("nr-test", "0.1.0", 1))
    }
    fn headline_score_key(&self) -> Option<&str> {
        Some("similarity")
    }
    fn primary_map_key(&self) -> Option<&str> {
        Some("diffmap")
    }
    fn evaluate_image(&mut self, _: &PixelView<'_>, _: EvalOpts<'_>) -> MetricResult<Self::Output> {
        Ok(LoopMetric::new().output())
    }
}

#[test]
fn score_loss_handles_polarity_canonical_zero_overflow_and_uncalibrated() {
    let lower = ScoreSpec::new("d", Direction::Lower).with_perfect(0.0);
    assert_eq!(lower.loss(1.25), Some(1.25));
    let zero = lower.loss(-0.2).unwrap();
    assert_eq!(zero.to_bits(), 0.0f64.to_bits());
    assert_eq!(lower.loss(-0.0).unwrap().to_bits(), 0.0f64.to_bits());
    assert_eq!(lower.loss(f64::NAN), None);
    assert_eq!(lower.loss(f64::INFINITY), None);
    assert_eq!(lower.loss(f64::NEG_INFINITY), None);

    let higher = ScoreSpec::new("z", Direction::Higher).with_perfect(100.0);
    assert_eq!(Score::new(&higher, 87.5).loss(), Some(12.5));
    assert_eq!(
        Score::new(&higher, 100.2).loss().unwrap().to_bits(),
        0.0f64.to_bits()
    );
    assert_eq!(
        Score::new(&higher, 100.0).loss().unwrap().to_bits(),
        0.0f64.to_bits()
    );

    // Subtraction overflow must return None rather than Some(+inf).
    let extreme_lower = ScoreSpec::new("ext", Direction::Lower).with_perfect(-1e308);
    assert_eq!(extreme_lower.loss(1e308), None);
    let extreme_higher = ScoreSpec::new("ext_hi", Direction::Higher).with_perfect(1e308);
    assert_eq!(extreme_higher.loss(-1e308), None);

    let psnr = ScoreSpec::new("psnr", Direction::Higher).with_perfect(f64::INFINITY);
    assert_eq!(psnr.loss(40.0), None);
    assert_eq!(psnr.loss(f64::INFINITY), None);

    let no_perfect = ScoreSpec::new("raw", Direction::Lower);
    assert_eq!(no_perfect.loss(1.0), None);

    let unordered = ScoreSpec::new("diag", Direction::Unordered).with_perfect(0.0);
    assert_eq!(unordered.loss(0.5), None);
}

#[test]
fn reference_memory_tracks_persistent_scratch_and_saturating_peak() {
    let mem = ReferenceMemory::new(2400);
    assert_eq!(mem.persistent_bytes(), 2400);
    assert_eq!(mem.eval_scratch_bytes(), None);
    assert_eq!(mem.peak_bytes(), None);

    let with_scratch = mem.with_eval_scratch_bytes(1200);
    assert_eq!(with_scratch.persistent_bytes(), 2400);
    assert_eq!(with_scratch.eval_scratch_bytes(), Some(1200));
    assert_eq!(with_scratch.peak_bytes(), Some(3600));

    let saturated = ReferenceMemory::new(u64::MAX - 10).with_eval_scratch_bytes(100);
    assert_eq!(saturated.peak_bytes(), Some(u64::MAX));
}

#[test]
fn loop_metadata_and_accessors_forward_unambiguously_through_erased_and_box() {
    let metric = LoopMetric::new();
    let scores_iter_calls = Arc::clone(&metric.scores_iter_calls);
    let maps_iter_calls = Arc::clone(&metric.maps_iter_calls);

    let mut erased = Erased::new(Erased::new(metric));
    assert_eq!(erased.headline_score_key(), Some("similarity"));
    assert_eq!(erased.primary_map_key(), Some("local_sim"));

    // All four preparation memory methods are unambiguous on the same Erased<M>.
    let packed_mem = ReferenceMemory::new(3200).with_eval_scratch_bytes(1600);
    let planar_mem = ReferenceMemory::new(2400);
    assert_eq!(erased.warm_reference_memory(10, 20), Some(packed_mem));
    assert_eq!(erased.prepare_memory(10, 20), Some(packed_mem));
    assert_eq!(
        erased.warm_planar_reference_memory(10, 20),
        Some(planar_mem)
    );
    assert_eq!(erased.prepare_planar_memory(10, 20), Some(planar_mem));

    let mut boxed_packed: Box<dyn DynPrepareReference> = Box::new(Erased::new(LoopMetric::new()));
    assert_eq!(boxed_packed.headline_score_key(), Some("similarity"));
    assert_eq!(boxed_packed.primary_map_key(), Some("local_sim"));
    assert_eq!(boxed_packed.prepare_memory(10, 20), Some(packed_mem));

    let bytes = [0u8; 4 * 4 * 3];
    let packed_img = PixelView::new(&bytes, 4, 4, 12, &formats::RGB8_SRGB).unwrap();
    let dyn_warm = boxed_packed.prepare(&packed_img, EvalOpts::new()).unwrap();
    assert!(dyn_warm.is_deterministic());

    let mut boxed_planar: Box<dyn DynPreparePlanarReference> =
        Box::new(Erased::new(LoopMetric::new()));
    assert_eq!(boxed_planar.headline_score_key(), Some("similarity"));
    assert_eq!(boxed_planar.primary_map_key(), Some("local_sim"));
    assert_eq!(boxed_planar.prepare_planar_memory(10, 20), Some(planar_mem));

    let c = linear_color();
    let data = [0.25f32; 16];
    let p = rgb_planes(&data, 4, 4, 4);
    let view = PlanarView::new(4, 4, &p)
        .unwrap()
        .with_color(c.clone())
        .with_matrix_coefficients(MatrixCoefficients::IDENTITY)
        .with_chroma_siting(ChromaSiting::Center);

    let dyn_planar_warm = boxed_planar.prepare_planar(&view, EvalOpts::new()).unwrap();
    assert!(dyn_planar_warm.is_planar_deterministic());

    let mut prepared = prepare_planar_reference(&mut erased, &view, EvalOpts::new()).unwrap();
    assert_eq!(prepared.size(), (4, 4));
    assert_eq!(prepared.plane_count(), 3);
    assert_eq!(
        prepared.plane_format(0),
        Some(PlaneFormat::new(PlaneRole::R, SampleType::F32))
    );
    assert_eq!(prepared.plane_size(2), Some((4, 4)));
    assert_eq!(prepared.plane_format(3), None);
    assert_eq!(prepared.plane_size(3), None);
    assert_eq!(prepared.chroma_siting(), ChromaSiting::Center);
    assert_eq!(prepared.color(), Some(&c));
    assert_eq!(
        prepared.matrix_coefficients(),
        Some(MatrixCoefficients::IDENTITY)
    );
    assert_eq!(prepared.range(), Some(SignalRange::Full));
    assert_eq!(prepared.alpha_mode(), None);
    assert!(prepared.is_deterministic());
    assert!(prepared.is_planar_deterministic());

    // Alpha-bearing planar view propagates effective alpha mode through bound metadata.
    let rgba_planes = [PlaneRole::R, PlaneRole::G, PlaneRole::B, PlaneRole::Alpha].map(|role| {
        PlaneView::from_samples(&data, 4, 4, PlaneFormat::new(role, SampleType::F32)).unwrap()
    });
    let alpha_view = PlanarView::new(4, 4, &rgba_planes)
        .unwrap()
        .with_color(c)
        .with_alpha_override(AlphaMode::Straight);
    let prepared_alpha =
        prepare_planar_reference(&mut erased, &alpha_view, EvalOpts::new()).unwrap();
    assert_eq!(prepared_alpha.plane_count(), 4);
    assert_eq!(prepared_alpha.alpha_mode(), Some(AlphaMode::Straight));

    // Owned Evaluation keyed lookups on ErasedEvaluation avoid allocating boxed iterators.
    let map_key = erased.primary_map_key().unwrap();
    let score_key = erased.headline_score_key().unwrap();
    let owned = prepared
        .score(&view, EvalOpts::new().with_map(map_key))
        .unwrap();
    assert_eq!(owned.primary_score().unwrap().spec.key(), score_key);
    assert_eq!(owned.score(score_key).unwrap().loss(), Some(11.5));
    assert!(owned.score("missing").is_none());
    assert_eq!(owned.primary_map().unwrap().spec.key(), map_key);
    assert_eq!(owned.map("diffmap").unwrap().width(), 2);
    assert!(owned.map("missing").is_none());
    assert_eq!(scores_iter_calls.load(Ordering::SeqCst), 0);
    assert_eq!(maps_iter_calls.load(Ordering::SeqCst), 0);

    // Lending EvaluationRef keyed lookups + zero-copy f32 row iteration.
    let (loss, f32_rows, u16_samples) = prepared
        .with_evaluation(&view, EvalOpts::new().with_map("diffmap"), |eval| {
            let s = eval.score(score_key).unwrap();
            assert_eq!(eval.primary_score().unwrap().spec.key(), score_key);
            assert!(eval.score("missing").is_none());

            let coarse = eval.map(map_key).unwrap();
            assert_eq!(eval.primary_map().unwrap().spec.key(), map_key);
            assert!(!coarse.is_pixel_aligned());
            assert_eq!(coarse.width(), 2);
            assert_eq!(coarse.height(), 2);
            assert!(coarse.row_f32(0).is_none());
            assert!(coarse.rows_f32().is_none());
            assert_eq!(coarse.row_as::<u16>(0), Some(&[100u16, 90][..]));
            assert_eq!(coarse.row_as::<u16>(1), Some(&[80u16, 75][..]));
            assert!(coarse.row_as::<u16>(2).is_none());

            let fine = eval.map("diffmap").unwrap();
            assert_eq!(fine.row_f32(0), Some(&[0.25f32, 0.5][..]));
            assert_eq!(fine.row_f32(1), Some(&[1.0f32, 2.0][..]));
            let rows: Vec<Vec<f32>> = fine.rows_f32().unwrap().map(|r| r.to_vec()).collect();

            let samples = [
                coarse.sample_f64(0, 0).unwrap(),
                coarse.sample_f64(1, 0).unwrap(),
                coarse.sample_f64(0, 1).unwrap(),
                coarse.sample_f64(1, 1).unwrap(),
            ];
            assert!(coarse.sample_f64(2, 0).is_none());
            assert!(coarse.sample_f64(0, 2).is_none());
            Ok((s.loss().unwrap(), rows, samples))
        })
        .unwrap();
    assert_eq!(loss, 11.5);
    assert_eq!(f32_rows, vec![vec![0.25, 0.5], vec![1.0, 2.0]]);
    assert_eq!(u16_samples, [100.0, 90.0, 80.0, 75.0]);
    assert_eq!(scores_iter_calls.load(Ordering::SeqCst), 0);
    assert_eq!(maps_iter_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn no_reference_and_paired_forward_discovery_keys() {
    let nr = NrMetric;
    assert_eq!(nr.headline_score_key(), Some("similarity"));
    assert_eq!(nr.primary_map_key(), Some("diffmap"));

    let erased_nr: Box<DynNoReferenceMetric<'_>> = Box::new(Erased::new(Erased::new(NrMetric)));
    assert_eq!(erased_nr.headline_score_key(), Some("similarity"));
    assert_eq!(erased_nr.primary_map_key(), Some("diffmap"));

    let paired = PairedNoReference::new(NrMetric);
    assert_eq!(paired.headline_score_key(), Some("similarity"));
    assert_eq!(paired.primary_map_key(), Some("diffmap"));

    let erased_paired = Erased::new(paired);
    assert_eq!(erased_paired.headline_score_key(), Some("similarity"));
    assert_eq!(erased_paired.primary_map_key(), Some("diffmap"));
}

#[test]
fn packed_prepared_accessors_grid_bounds_and_map_formats() {
    let bytes = [0u8; 4 * 4 * 3];
    let img = PixelView::new(&bytes, 4, 4, 12, &formats::RGB8_SRGB).unwrap();
    let mut erased = Erased::new(LoopMetric::new());
    let prepared = prepare_reference(&mut erased, &img, EvalOpts::new()).unwrap();
    assert_eq!(prepared.size(), (4, 4));
    assert!(prepared.is_deterministic());

    // Unit pixel-aligned grid.
    let unit = MapGrid::new(8, 6).unwrap();
    assert!(unit.is_unit_grid());
    assert!(unit.is_pixel_aligned(8, 6));
    assert!(!unit.is_pixel_aligned(4, 6));
    let b = unit.cell_bounds(3, 2).unwrap();
    assert_eq!((b.x0(), b.y0(), b.x1(), b.y1()), (3, 2, 4, 3));
    assert_eq!((b.width(), b.height()), (1, 1));
    assert_eq!(
        unit.clipped_cell_bounds(3, 2),
        Some(PixelRect::new(3, 2, 1, 1))
    );
    assert_eq!(unit.clipped_cell_bounds(8, 2), None);

    // Offset overhanging grid: negative origin and border overhang clip cleanly.
    let overhang = MapGrid::new(5, 5)
        .unwrap()
        .with_cells(-2, -1, 4, 4)
        .unwrap();
    assert!(!overhang.is_unit_grid());
    let c0 = overhang.cell_bounds(0, 0).unwrap();
    assert_eq!((c0.x0(), c0.y0(), c0.x1(), c0.y1()), (-2, -1, 2, 3));
    assert_eq!(c0.clip_to(5, 5), Some(PixelRect::new(0, 0, 2, 3)));
    assert_eq!(
        overhang.clipped_cell_bounds(0, 0),
        Some(PixelRect::new(0, 0, 2, 3))
    );
    assert_eq!(
        overhang.clipped_cell_bounds(1, 1),
        Some(PixelRect::new(2, 3, 3, 2))
    );
    assert_eq!(overhang.clipped_cell_bounds(2, 0), None);

    // Overflowing i64 cell bounds return None rather than saturating to i64::MAX.
    let huge = MapGrid::new(4, 4)
        .unwrap()
        .with_cells(i64::MAX - 2, 0, 4, 1)
        .unwrap();
    assert_eq!(huge.cell_bounds(0, 0), None);
    assert_eq!(huge.clipped_cell_bounds(0, 0), None);

    // F16, F64, I16, bit-packed U16, U64 (non-exact -> None), and multi-component (refused).
    static SPEC: ScoreSpec = ScoreSpec::new("m", Direction::Lower).with_perfect(0.0);
    let grid = MapGrid::new(2, 1).unwrap();

    let f16_data = [F16Sample::from_f32(1.5), F16Sample::from_f32(-0.25)];
    let f16_map = MapView::new(
        &SPEC,
        PlaneView::from_samples(
            &f16_data,
            2,
            1,
            PlaneFormat::new(PlaneRole::Y, SampleType::F16),
        )
        .unwrap(),
        grid,
    );
    assert!(f16_map.is_pixel_aligned());
    assert_eq!(f16_map.sample_f64(0, 0), Some(1.5));
    assert_eq!(f16_map.sample_f64(1, 0), Some(-0.25));
    assert_eq!(f16_map.rows_as::<F16Sample>().unwrap().len(), 1);

    let f64_data = [0.125f64, 42.5];
    let f64_map = MapView::new(
        &SPEC,
        PlaneView::from_samples(
            &f64_data,
            2,
            1,
            PlaneFormat::new(PlaneRole::Y, SampleType::F64),
        )
        .unwrap(),
        grid,
    );
    assert_eq!(f64_map.sample_f64(1, 0), Some(42.5));

    let i16_data = [-12i16, 300];
    let i16_map = MapView::new(
        &SPEC,
        PlaneView::from_samples(
            &i16_data,
            2,
            1,
            PlaneFormat::new(PlaneRole::Y, SampleType::I16),
        )
        .unwrap(),
        grid,
    );
    assert_eq!(i16_map.sample_f64(0, 0), Some(-12.0));
    assert_eq!(i16_map.sample_f64(1, 0), Some(300.0));

    // Bit-packed 10-bit MSB in u16 (P010-like): row_as returns None (shifted words!), sample_f64 extracts code.
    let packed_words = [512u16 << 6, 1023u16 << 6];
    let p10_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16)
        .try_with_packing(BitPacking::Msb {
            bits: core::num::NonZeroU8::new(10).unwrap(),
        })
        .unwrap();
    let p10_map = MapView::new(
        &SPEC,
        PlaneView::new(bytemuck::cast_slice(&packed_words), 2, 1, 4, p10_fmt).unwrap(),
        grid,
    );
    assert!(p10_map.row_as::<u16>(0).is_none());
    assert!(p10_map.rows_as::<u16>().is_none());
    assert_eq!(p10_map.sample_f64(0, 0), Some(512.0));
    assert_eq!(p10_map.sample_f64(1, 0), Some(1023.0));

    // U64 cannot convert losslessly to f64 -> sample_f64 returns None; row_as still works.
    let u64_data = [1u64, 2];
    let u64_map = MapView::new(
        &SPEC,
        PlaneView::from_samples(
            &u64_data,
            2,
            1,
            PlaneFormat::new(PlaneRole::Y, SampleType::U64),
        )
        .unwrap(),
        grid,
    );
    assert_eq!(u64_map.sample_f64(0, 0), None);
    assert_eq!(u64_map.row_as::<u64>(0), Some(&[1u64, 2][..]));

    // Multi-component plane (CbCr) refused by scalar map accessors.
    let cbcr_data = [1.0f32, 2.0, 3.0, 4.0];
    let cbcr_map = MapView::new(
        &SPEC,
        PlaneView::from_samples(
            &cbcr_data,
            2,
            1,
            PlaneFormat::new(PlaneRole::CbCr, SampleType::F32),
        )
        .unwrap(),
        grid,
    );
    assert!(cbcr_map.row_f32(0).is_none());
    assert!(cbcr_map.rows_f32().is_none());
    assert_eq!(cbcr_map.sample_f64(0, 0), None);
}

#[test]
fn eval_opts_max_threads_and_all_maps_propagate_and_validate() {
    use core::num::NonZeroUsize;

    let one = NonZeroUsize::MIN;
    let four = NonZeroUsize::new(4).unwrap();
    assert_eq!(EvalOpts::new().max_threads(), None);
    assert_eq!(EvalOpts::new().map_request(), MapRequest::None);

    let opts = EvalOpts::new()
        .with_max_threads(one)
        .with_max_pixels(1024)
        .with_all_maps();
    assert_eq!(opts.max_threads(), Some(one));
    assert_eq!(opts.max_pixels(), Some(1024));
    assert_eq!(opts.map_request(), MapRequest::All);
    assert!(opts.diagnostics());

    // with_map and with_pulse preserve max_threads.
    let named = opts.with_map("diffmap");
    assert_eq!(named.max_threads(), Some(one));
    assert_eq!(named.map_request(), MapRequest::Named("diffmap"));
    let pulsed = opts.with_pulse(&how_far::NoPulse);
    assert_eq!(pulsed.max_threads(), Some(one));
    assert_eq!(pulsed.map_request(), MapRequest::All);
    assert!(format!("{opts:?}").contains("max_threads"));

    // Metric returning multiple maps succeeds under MapRequest::All and observes max_threads.
    struct ThreadCapture {
        seen: Arc<AtomicUsize>,
    }
    #[derive(Debug)]
    struct ScoreOnly;
    impl Evaluation for ScoreOnly {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            core::iter::once(Score::new(&HEADLINE, 95.0))
        }
    }
    impl Metric for ThreadCapture {
        type Output = ScoreOnly;
        fn id(&self) -> MetricId {
            MetricId::new("capture", Implementation::new("test", "0.1.0", 1))
        }
        fn evaluate(
            &mut self,
            _: &PixelView<'_>,
            _: &PixelView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            self.seen.store(
                opts.max_threads().map_or(0, NonZeroUsize::get),
                Ordering::SeqCst,
            );
            Ok(ScoreOnly)
        }
    }
    impl PlanarMetric for ThreadCapture {
        fn evaluate_planar(
            &mut self,
            _: &PlanarView<'_>,
            _: &PlanarView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            self.seen.store(
                opts.max_threads().map_or(0, NonZeroUsize::get),
                Ordering::SeqCst,
            );
            Ok(ScoreOnly)
        }
    }
    impl PreparePlanarReference for ThreadCapture {
        type PlanarPrepared = ThreadCapture;
        fn warm_planar_reference(
            &mut self,
            _: &PlanarView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::PlanarPrepared> {
            self.seen.store(
                opts.max_threads().map_or(0, NonZeroUsize::get),
                Ordering::SeqCst,
            );
            Ok(ThreadCapture {
                seen: Arc::clone(&self.seen),
            })
        }
    }
    impl PlanarWarmReference for ThreadCapture {
        type Output = ScoreOnly;
        fn evaluate_planar(
            &mut self,
            _: &PlanarView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            self.seen.store(
                opts.max_threads().map_or(0, NonZeroUsize::get),
                Ordering::SeqCst,
            );
            Ok(ScoreOnly)
        }
    }

    // Multi-map metric succeeds with with_all_maps on both owned score and lending with_evaluation.
    let data = [0.25f32; 16];
    let p = rgb_planes(&data, 4, 4, 4);
    let view = PlanarView::new(4, 4, &p)
        .unwrap()
        .with_color(linear_color());
    let mut loop_metric = LoopMetric::new();
    let mut prepared = prepare_planar_reference(
        &mut loop_metric,
        &view,
        EvalOpts::new().with_max_threads(four),
    )
    .unwrap();
    let all_owned = prepared
        .score(&view, EvalOpts::new().with_all_maps().with_max_threads(one))
        .unwrap();
    assert_eq!(all_owned.maps().count(), 2);
    let map_keys: Vec<String> = prepared
        .with_evaluation(
            &view,
            EvalOpts::new().with_all_maps().with_max_threads(one),
            |eval| {
                let mut keys = Vec::new();
                eval.visit_maps(|m| keys.push(m.spec.key().to_string()));
                Ok(keys)
            },
        )
        .unwrap();
    assert_eq!(map_keys, ["local_sim", "diffmap"]);

    // Score-only metric preserves max_threads through operation() and fails with NoMap on with_all_maps.
    let seen = Arc::new(AtomicUsize::new(99));
    let mut cap = ThreadCapture {
        seen: Arc::clone(&seen),
    };
    let bytes = [0u8; 4 * 4 * 3];
    let img = PixelView::new(&bytes, 4, 4, 12, &formats::RGB8_SRGB).unwrap();
    score(&mut cap, &img, &img, EvalOpts::new().with_max_threads(four)).unwrap();
    assert_eq!(seen.load(Ordering::SeqCst), 4);

    let err = score(
        &mut cap,
        &img,
        &img,
        EvalOpts::new().with_all_maps().with_max_threads(one),
    )
    .unwrap_err();
    assert_eq!(err.error().kind(), ErrorKind::NoMap);
    assert_eq!(seen.load(Ordering::SeqCst), 1);

    let mut prep_cap =
        prepare_planar_reference(&mut cap, &view, EvalOpts::new().with_max_threads(four)).unwrap();
    assert_eq!(seen.load(Ordering::SeqCst), 4);
    let lend_err = prep_cap
        .with_evaluation::<()>(
            &view,
            EvalOpts::new().with_all_maps().with_max_threads(one),
            |_| panic!("empty all-maps must fail before consumer"),
        )
        .unwrap_err();
    assert_eq!(lend_err.error().kind(), ErrorKind::NoMap);
    assert_eq!(seen.load(Ordering::SeqCst), 1);

    // Native diagnostics without common maps remains allowed (distinct from MapRequest::All).
    score(&mut cap, &img, &img, EvalOpts::new().with_native_map()).unwrap();
    assert_eq!(seen.load(Ordering::SeqCst), 0);
}
