use core::num::NonZeroUsize;
use std::sync::Arc;
use zenpsy_api::{
    zenpixels::{
        ChromaSiting, ColorSpace, MatrixCoefficients, PixelRect, PixelView, PlanarView,
        PlaneFormat, PlaneRole, PlaneView, SampleType, SignalRange, formats,
    },
    *,
};

static SCORE_SPECS: [ScoreSpec; 2] = [
    ScoreSpec::new_with_unit("primary", Direction::Higher, "JOD").with_perfect(10.0),
    ScoreSpec::new_with_unit("dist", Direction::Lower, "loss").with_perfect(0.0),
];
static MAP_SPECS: [ScoreSpec; 2] = [
    ScoreSpec::new_with_unit("err_map", Direction::Lower, "loss").with_perfect(0.0),
    ScoreSpec::new_with_unit("edge_map", Direction::Unordered, "grad"),
];
static NR_SPECS: [ScoreSpec; 1] = [ScoreSpec::new_with_unit(
    "sharpness",
    Direction::Higher,
    "idx",
)];
static NR_MAP_SPECS: [ScoreSpec; 1] = [ScoreSpec::new_with_unit(
    "sharpness_map",
    Direction::Unordered,
    "idx",
)];

#[derive(Clone, Copy)]
struct ZeroAllocEval {
    primary: f64,
    dist: f64,
}

impl Evaluation for ZeroAllocEval {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        [
            Score::new(&SCORE_SPECS[0], self.primary),
            Score::new(&SCORE_SPECS[1], self.dist),
        ]
        .into_iter()
    }
    fn visit_scores<'a>(&'a self, visitor: &mut dyn FnMut(Score<'a>)) {
        visitor(Score::new(&SCORE_SPECS[0], self.primary));
        visitor(Score::new(&SCORE_SPECS[1], self.dist));
    }
}

#[derive(Clone, Copy)]
struct FullCapMetric {
    family: &'static str,
    variant: Option<&'static str>,
    min: (u32, u32),
}

impl FullCapMetric {
    const fn new(family: &'static str, variant: Option<&'static str>, min: (u32, u32)) -> Self {
        Self {
            family,
            variant,
            min,
        }
    }
}

impl Metric for FullCapMetric {
    type Output = ZeroAllocEval;
    fn id(&self) -> MetricId {
        let mut id = MetricId::new(self.family, Implementation::new("test", "0.1.0", 1));
        if let Some(v) = self.variant {
            id = id.with_variant(v);
        }
        id
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        &SCORE_SPECS
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        &MAP_SPECS
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        Some(self.min)
    }
    fn evaluate(
        &mut self,
        _r: &FrameView<'_>,
        _d: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        Ok(ZeroAllocEval {
            primary: 10.0,
            dist: 0.0,
        })
    }
}

#[derive(Clone, Copy)]
struct FullCapWarm;

impl PrepareReference for FullCapMetric {
    type Prepared = FullCapWarm;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(
            u64::from(w) * u64::from(h) * 4,
            Some(4096),
        ))
    }
    fn warm_reference(&self, _r: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<FullCapWarm> {
        opts.checkpoint()?;
        Ok(FullCapWarm)
    }
}

impl WarmReference for FullCapWarm {
    type Output = ZeroAllocEval;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn evaluate(&mut self, _d: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<ZeroAllocEval> {
        opts.checkpoint()?;
        Ok(ZeroAllocEval {
            primary: 9.5,
            dist: 0.5,
        })
    }
    fn with_evaluation(
        &mut self,
        _d: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        opts.checkpoint()?;
        let eval = ZeroAllocEval {
            primary: 9.5,
            dist: 0.5,
        };
        consumer(&EvaluationRef::new(&eval))
    }
}

#[derive(Clone, Copy)]
struct FullCapRegion<'a> {
    _parent: &'a FullCapWarm,
}

impl PrepareRegion for FullCapWarm {
    type Region<'a>
        = FullCapRegion<'a>
    where
        Self: 'a;
    fn region_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(0, Some(u64::from(w) * u64::from(h))))
    }
    fn warm_region<'a>(
        &'a self,
        _region: PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        opts.checkpoint()?;
        Ok(FullCapRegion { _parent: self })
    }
}

impl WarmReference for FullCapRegion<'_> {
    type Output = ZeroAllocEval;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn evaluate(&mut self, _d: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<ZeroAllocEval> {
        opts.checkpoint()?;
        Ok(ZeroAllocEval {
            primary: 9.25,
            dist: 0.75,
        })
    }
}

struct FullCapSession<'a> {
    _parent: &'a FullCapWarm,
    current: ZeroAllocEval,
}

impl PreparePatchSession for FullCapWarm {
    type Session<'a>
        = FullCapSession<'a>
    where
        Self: 'a;
    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(1024, Some(256)))
    }
    fn patch_halo_pixels(&self) -> Option<u32> {
        Some(16)
    }
    fn warm_patch_session<'a>(
        &'a self,
        _baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        opts.checkpoint()?;
        Ok(FullCapSession {
            _parent: self,
            current: ZeroAllocEval {
                primary: 9.5,
                dist: 0.5,
            },
        })
    }
}

impl PatchSession for FullCapSession<'_> {
    type Output = ZeroAllocEval;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        consumer(&EvaluationRef::new(&self.current))
    }
    fn reset_candidate(
        &mut self,
        _baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<ZeroAllocEval> {
        opts.checkpoint()?;
        self.current = ZeroAllocEval {
            primary: 9.5,
            dist: 0.5,
        };
        Ok(self.current)
    }
    fn probe_patch(
        &mut self,
        _region: PixelRect,
        _patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<ZeroAllocEval> {
        opts.checkpoint()?;
        Ok(ZeroAllocEval {
            primary: 9.75,
            dist: 0.25,
        })
    }
    fn apply_patch(
        &mut self,
        _region: PixelRect,
        _patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<ZeroAllocEval> {
        opts.checkpoint()?;
        self.current = ZeroAllocEval {
            primary: 9.75,
            dist: 0.25,
        };
        Ok(self.current)
    }
}

#[derive(Clone, Copy)]
struct ZeroAllocNr;

#[derive(Clone, Copy)]
struct NrEval(f64);

impl Evaluation for NrEval {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&NR_SPECS[0], self.0))
    }
    fn visit_scores<'a>(&'a self, visitor: &mut dyn FnMut(Score<'a>)) {
        visitor(Score::new(&NR_SPECS[0], self.0));
    }
}

impl NoReferenceMetric for ZeroAllocNr {
    type Output = NrEval;
    fn id(&self) -> MetricId {
        MetricId::new("sharpness", Implementation::new("test", "0.1.0", 1))
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        &NR_SPECS
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        &NR_MAP_SPECS
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        Some((4, 4))
    }
    fn evaluate_image(
        &mut self,
        _image: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<NrEval> {
        opts.checkpoint()?;
        Ok(NrEval(42.0))
    }
}

struct LiveStop;
impl how_far::Stop for LiveStop {
    fn check(&self) -> Result<(), how_far::StopReason> {
        Ok(())
    }
}

#[test]
fn non_reporting_checked_calls_and_planar_bindings_allocate_zero() {
    let packed_buf = [0u8; 8 * 8 * 3];
    let packed =
        FrameView::Packed(PixelView::new(&packed_buf, 8, 8, 24, &formats::RGB8_SRGB).unwrap());

    let y_buf = [128u8; 8 * 8];
    let u_buf = [128u8; 4 * 4];
    let v_buf = [128u8; 4 * 4];
    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
    let u_fmt = PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420();
    let v_fmt = PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420();
    let planes = [
        PlaneView::new(&y_buf, 8, 8, 8, y_fmt).unwrap(),
        PlaneView::new(&u_buf, 4, 4, 4, u_fmt).unwrap(),
        PlaneView::new(&v_buf, 4, 4, 4, v_fmt).unwrap(),
    ];
    let planar = FrameView::Planar(
        PlanarView::new_with_crop_origin(8, 8, (0, 0), ChromaSiting::Center, &planes)
            .unwrap()
            .with_color(ColorSpace::SRGB)
            .with_matrix_coefficients(MatrixCoefficients::BT709)
            .with_range_override(SignalRange::Narrow),
    );
    let patch_rect = PixelRect::new(2, 2, 4, 4);
    let patch_planar = planar.crop(patch_rect).unwrap();

    let mut m = FullCapMetric::new("zero", None, (4, 4));
    let mut nr = ZeroAllocNr;
    let stop_only = how_far::StopOnly::new(LiveStop);

    for opts in [EvalOpts::new(), EvalOpts::new().with_pulse(&stop_only)] {
        let info = allocation_counter::measure(|| {
            let _ = score(&mut m, &packed, &packed, opts).unwrap();
            let _ = score(&mut m, &planar, &planar, opts).unwrap();
            let _ = score_image(&mut nr, &packed, opts).unwrap();
            let _ = score_image(&mut nr, &planar, opts).unwrap();
        });
        assert_eq!(info.count_total, 0, "score/score_image allocated: {info:?}");

        let info = allocation_counter::measure(|| {
            let mut prep_packed = prepare_reference(&m, &packed, opts).unwrap();
            let _ = prep_packed.score(&packed, opts).unwrap();
            prep_packed
                .with_evaluation(&packed, opts, &mut |ev| {
                    assert_eq!(ev.score("primary").map(|s| s.value), Some(9.5));
                    Ok(())
                })
                .unwrap();

            let mut prep_planar = prepare_reference(&m, &planar, opts).unwrap();
            let _ = prep_planar.score(&planar, opts).unwrap();
            prep_planar
                .with_evaluation(&planar, opts, &mut |ev| {
                    assert_eq!(ev.score("dist").map(|s| s.value), Some(0.5));
                    Ok(())
                })
                .unwrap();

            let mut reg = prep_planar.prepare_region(patch_rect, opts).unwrap();
            let _ = reg.score(&patch_planar, opts).unwrap();

            let mut sess = prep_planar.prepare_patch_session(&planar, opts).unwrap();
            sess.with_probe_patch(patch_rect, &patch_planar, opts, &mut |ev| {
                assert_eq!(ev.score("primary").map(|s| s.value), Some(9.75));
                Ok(())
            })
            .unwrap();
            let dec = sess
                .try_patch(patch_rect, &patch_planar, opts, &mut |_| {
                    Ok(PatchDecision::Commit)
                })
                .unwrap();
            assert_eq!(dec, PatchDecision::Commit);
        });
        assert_eq!(
            info.count_total, 0,
            "prepare_reference/region/patch_session allocated on 4:2:0 planar: {info:?}"
        );
    }
}

#[test]
fn five_plane_planar_binding_spills_and_validates_regions() {
    let buf = [10u8; 4 * 4];
    let planes: Vec<_> = (0u16..5)
        .map(|i| {
            PlaneView::new(
                &buf,
                4,
                4,
                4,
                PlaneFormat::new(PlaneRole::Generic(i), SampleType::U8),
            )
            .unwrap()
        })
        .collect();
    let frame = FrameView::Planar(PlanarView::new(4, 4, &planes).unwrap());
    let rect = PixelRect::new(1, 1, 2, 2);
    let cropped = frame.crop(rect).unwrap();

    let m = FullCapMetric::new("multi", None, (1, 1));
    let mut prep = prepare_reference(&m, &frame, EvalOpts::new()).unwrap();
    assert_eq!(prep.score(&frame, EvalOpts::new()).unwrap().primary, 9.5);
    let mut reg = prep.prepare_region(rect, EvalOpts::new()).unwrap();
    assert_eq!(reg.score(&cropped, EvalOpts::new()).unwrap().primary, 9.25);
}

#[test]
fn erased_preserves_capabilities_and_reports_runtime_supports() {
    let buf = [0u8; 4 * 4 * 3];
    let frame = FrameView::Packed(PixelView::new(&buf, 4, 4, 12, &formats::RGB8_SRGB).unwrap());
    let m = FullCapMetric::new("cap", None, (1, 1));

    // Check all 8 capability bit combinations on DynPrepareReference and DynWarmReference.
    let factories: [(Box<dyn DynPrepareReference>, bool, bool, bool); 8] = [
        (Box::new(Erased::new(m)), false, false, false),
        (Box::new(Erased::new(m).enable_sync()), true, false, false),
        (Box::new(Erased::new(m).enable_region()), false, true, false),
        (Box::new(Erased::new(m).enable_patch()), false, false, true),
        (
            Box::new(Erased::new(m).enable_sync().enable_region()),
            true,
            true,
            false,
        ),
        (
            Box::new(Erased::new(m).enable_sync().enable_patch()),
            true,
            false,
            true,
        ),
        (
            Box::new(Erased::new(m).enable_region().enable_patch()),
            false,
            true,
            true,
        ),
        (
            Box::new(Erased::new(m).enable_sync().enable_region().enable_patch()),
            true,
            true,
            true,
        ),
    ];

    for (factory, want_sync, want_reg, want_patch) in &factories {
        assert_eq!(factory.supports_sync_prepare(), *want_sync);
        assert_eq!(factory.supports_regions(), *want_reg);
        assert_eq!(factory.supports_patch_sessions(), *want_patch);

        let warm = factory
            .warm_reference_erased(&frame, EvalOpts::new())
            .unwrap();
        assert_eq!(warm.supports_regions(), *want_reg);
        assert_eq!(warm.supports_patch_sessions(), *want_patch);
        assert_eq!(
            warm.warm_region_erased(PixelRect::new(0, 0, 2, 2), EvalOpts::new())
                .is_some(),
            *want_reg
        );
        assert_eq!(
            warm.warm_patch_session_erased(&frame, EvalOpts::new())
                .is_some(),
            *want_patch
        );

        let sync_res = factory.warm_reference_erased_sync(&frame, EvalOpts::new());
        assert_eq!(sync_res.is_some(), *want_sync);
        if let Some(Ok(sync_warm)) = sync_res {
            assert_eq!(sync_warm.supports_regions(), *want_reg);
            assert_eq!(sync_warm.supports_patch_sessions(), *want_patch);
        }
    }

    // Verify `PrepareReference for Erased<M, C>` preserves `C` into `PreparedReference<Erased<M::Prepared, C>>`.
    let erased = Erased::new(m).enable_region().enable_patch();
    let prepared = prepare_reference(&erased, &frame, EvalOpts::new()).unwrap();
    let dyn_warm: Box<dyn DynWarmReference> =
        Box::new(Erased::new(prepared).enable_region().enable_patch());
    assert!(dyn_warm.supports_regions());
    assert!(dyn_warm.supports_patch_sessions());
    // And direct `Erased<M::Prepared, Caps<Disabled, Enabled, Enabled>>` from `warm_reference`:
    let raw_warm = erased.warm_reference(&frame, EvalOpts::new()).unwrap();
    let raw_dyn: Box<dyn DynWarmReference> = Box::new(raw_warm);
    assert!(raw_dyn.supports_regions());
    assert!(raw_dyn.supports_patch_sessions());
}

#[test]
fn map_view_from_f32_and_strided_helpers() {
    let tight = [0.0f32, 0.25, 0.5, 1.0, 1.5, 2.0];
    let mv = MapView::from_f32(&MAP_SPECS[0], &tight, 3, 2).unwrap();
    assert_eq!(mv.width(), 3);
    assert_eq!(mv.height(), 2);
    assert!(mv.grid.is_pixel_aligned());
    assert_eq!(mv.f32_row(0), Some(&[0.0, 0.25, 0.5][..]));
    assert_eq!(mv.f32_row(1), Some(&[1.0, 1.5, 2.0][..]));
    assert_eq!(mv.sample_f64(2, 1), Some(2.0));
    assert_eq!(mv.loss_at(1, 0), Some(0.25));
    assert!(mv.f32_grid().is_some());

    // Reduced grid via `with_grid`.
    let grid = MapGrid::new(12, 8).unwrap().with_cells(0, 0, 4, 4).unwrap();
    let reduced = mv.with_grid(grid);
    assert_eq!(reduced.grid.cell_bounds(2, 1), (8, 4, 12, 8));

    // Strided helper with padding element per row.
    let strided = [1.0f32, 2.0, 999.0, 3.0, 4.0, 999.0];
    let smv = MapView::from_f32_strided(&MAP_SPECS[0], &strided, 2, 2, 3).unwrap();
    assert_eq!(smv.f32_row(0), Some(&[1.0, 2.0][..]));
    assert_eq!(smv.f32_row(1), Some(&[3.0, 4.0][..]));

    // Validation errors.
    assert_eq!(
        MapView::from_f32(&MAP_SPECS[0], &tight[..4], 3, 2)
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        MapView::from_f32(&MAP_SPECS[0], &[], 0, 2)
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::InvalidConfig
    );
    assert_eq!(
        MapView::from_f32_strided(&MAP_SPECS[0], &strided, 3, 2, 2)
            .unwrap_err()
            .error()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn eval_opts_debug_includes_max_threads() {
    let opts = EvalOpts::new().with_max_threads(NonZeroUsize::new(4).unwrap());
    let dbg = format!("{opts:?}");
    assert!(
        dbg.contains("max_threads"),
        "Debug output missing max_threads: {dbg}"
    );
    assert!(
        dbg.contains('4'),
        "Debug output missing thread count: {dbg}"
    );
}

#[test]
fn heterogeneous_registry_introspection_is_zero_alloc_before_scoring() {
    enum Entry {
        Warm(Arc<dyn DynPrepareReference + Send + Sync>),
        Cold(Box<DynMetric<'static>>),
        NoRef(Box<DynNoReferenceMetric<'static>>),
    }

    let entries = [
        Entry::Warm(Arc::new(
            Erased::new(FullCapMetric::new("cvvdp", Some("standard_4k"), (8, 8)))
                .enable_sync()
                .enable_patch(),
        )),
        Entry::Cold(Box::new(Erased::new(PairedNoReference::new(ZeroAllocNr)))),
        Entry::NoRef(Box::new(Erased::new(ZeroAllocNr))),
    ];

    // Pre-run UI schema discovery: zero pixel runs, zero heap allocations.
    let info = allocation_counter::measure(|| {
        for entry in &entries {
            match entry {
                Entry::Warm(f) => {
                    assert_eq!(f.score_specs().len(), 2);
                    assert_eq!(f.score_specs()[0].unit(), "JOD");
                    assert_eq!(f.map_specs().len(), 2);
                    assert_eq!(f.primary_map_key(), Some("err_map"));
                    assert_eq!(f.min_size(), Some((8, 8)));
                    assert!(f.supports_sync_prepare());
                    assert!(!f.supports_regions());
                    assert!(f.supports_patch_sessions());
                }
                Entry::Cold(m) => {
                    // PairedNoReference synthesizes `_ref` keys dynamically, so score_specs is empty,
                    // while map_specs, primary_map_key, and min_size forward cleanly.
                    assert!(m.score_specs().is_empty());
                    assert_eq!(m.map_specs().len(), 1);
                    assert_eq!(m.primary_map_key(), Some("sharpness_map"));
                    assert_eq!(m.min_size(), Some((4, 4)));
                }
                Entry::NoRef(n) => {
                    assert_eq!(n.score_specs().len(), 1);
                    assert_eq!(n.score_specs()[0].key(), "sharpness");
                    assert_eq!(n.map_specs().len(), 1);
                    assert_eq!(n.primary_map_key(), Some("sharpness_map"));
                    assert_eq!(n.min_size(), Some((4, 4)));
                }
            }
        }
    });
    assert_eq!(
        info.count_total, 0,
        "pre-run runtime discovery should allocate zero bytes: {info:?}"
    );
}
