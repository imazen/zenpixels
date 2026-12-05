//! Unified admission and a real borrowed parent-cache region contract.
#![forbid(unsafe_code)]
use std::{
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
use zenpsy_api::{zenpixels::*, *};
#[derive(Debug)]
struct Native {
    loss: f64,
    cache_start: usize,
}
impl Evaluation for Native {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        static SPEC: ScoreSpec = ScoreSpec::new("loss", Direction::Lower).with_perfect(0.0);
        std::iter::once(Score::new(&SPEC, self.loss))
    }
}
struct Factory {
    prepares: Arc<AtomicUsize>,
    regions: Arc<AtomicUsize>,
    local: Rc<()>,
}
impl Default for Factory {
    fn default() -> Self {
        Self {
            prepares: Arc::default(),
            regions: Arc::default(),
            local: Rc::new(()),
        }
    }
}
fn bytes<'a, 'b>(v: &'b FrameView<'a>) -> (u32, u32, impl Fn(u32) -> &'b [u8]) {
    let (w, h) = v.size();
    (w, h, move |y| match v {
        FrameView::Packed(p) => p.row(y),
        FrameView::Planar(p) => p.planes()[0].row(y),
        _ => panic!("fixture domain"),
    })
}
impl Metric for Factory {
    type Output = Native;
    fn id(&self) -> MetricId {
        MetricId::new("analytic-parent-slice", implementation!(1))
            .with_config("local", Rc::strong_count(&self.local))
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        d: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Native> {
        self.warm_reference(r, o)?.evaluate(d, o)
    }
}
struct Parent {
    pixels: Vec<u8>,
    width: usize,
    height: usize,
    regions: Arc<AtomicUsize>,
}
struct Region<'a> {
    pixels: &'a [u8],
    width: usize,
    height: usize,
    stride: usize,
}
impl PrepareReference for Factory {
    type Prepared = Parent;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(u64::from(w) * u64::from(h), None))
    }
    fn warm_reference(&self, r: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Parent> {
        o.checkpoint()?;
        self.prepares.fetch_add(1, Ordering::SeqCst);
        let (w, h, row) = bytes(r);
        let pixels = (0..h).flat_map(row).copied().collect();
        Ok(Parent {
            pixels,
            width: w as usize,
            height: h as usize,
            regions: self.regions.clone(),
        })
    }
}
fn loss(reference: &[u8], width: usize, height: usize, stride: usize, d: &FrameView<'_>) -> Native {
    let (_, _, row) = bytes(d);
    let loss = (0..height)
        .map(|y| {
            (0..width)
                .map(|x| {
                    let diff = f64::from(reference[y * stride + x]) - f64::from(row(y as u32)[x]);
                    diff * diff
                })
                .sum::<f64>()
        })
        .sum();
    Native {
        loss,
        cache_start: reference.as_ptr() as usize,
    }
}
impl WarmReference for Parent {
    type Output = Native;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn evaluate(&mut self, d: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<Native> {
        Ok(loss(&self.pixels, self.width, self.height, self.width, d))
    }
}
impl WarmReference for Region<'_> {
    type Output = Native;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn evaluate(&mut self, d: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<Native> {
        Ok(loss(self.pixels, self.width, self.height, self.stride, d))
    }
}
impl PrepareRegion for Parent {
    type Region<'a> = Region<'a>;
    fn region_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(0, Some(u64::from(w) * u64::from(h))))
    }
    fn warm_region<'a>(&'a self, r: PixelRect, o: EvalOpts<'_>) -> MetricResult<Region<'a>> {
        o.checkpoint()?;
        self.regions.fetch_add(1, Ordering::SeqCst);
        let start = r.y as usize * self.width + r.x as usize;
        let end = start + (r.height as usize - 1) * self.width + r.width as usize;
        let pixels = self
            .pixels
            .get(start..end)
            .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::DimensionMismatch)))?;
        Ok(Region {
            pixels,
            width: r.width as usize,
            height: r.height as usize,
            stride: self.width,
        })
    }
}
fn packed(data: &[u8], w: u32, h: u32, stride: usize) -> FrameView<'_> {
    FrameView::try_from(zenpixels::RasterView::from(
        PixelView::new(data, w, h, stride, &formats::GRAY8_SRGB).unwrap(),
    ))
    .unwrap()
}
fn error<T>(r: MetricResult<T>) -> ErrorKind {
    match r {
        Err(e) => e.error().kind(),
        Ok(_) => panic!("expected refusal"),
    }
}
#[test]
fn packed_parent_slices_borrow_cached_samples_after_factory_and_input_drop() {
    let (mut parent, prepares, regions) = {
        let f = Factory::default();
        let data: Vec<u8> = (0..16).collect();
        let p = prepare_reference(&f, &packed(&data, 4, 4, 4), EvalOpts::new()).unwrap();
        (p, f.prepares.clone(), f.regions.clone())
    };
    let zeros = [0u8; 16];
    let root = parent
        .score(&packed(&zeros, 4, 4, 4), EvalOpts::new())
        .unwrap();
    let mut child = parent
        .prepare_region(PixelRect::new(1, 1, 2, 2), EvalOpts::new())
        .unwrap();
    let result = child
        .score(&packed(&zeros[..4], 2, 2, 2), EvalOpts::new())
        .unwrap();
    assert_eq!(result.loss, 25.0 + 36.0 + 81.0 + 100.0);
    assert_eq!(result.cache_start, root.cache_start + 5);
    assert_eq!(prepares.load(Ordering::SeqCst), 1);
    assert_eq!(regions.load(Ordering::SeqCst), 1);
    assert!(child.is_deterministic());
    let padded = [0, 0, 255, 0, 0];
    assert_eq!(
        child
            .score(&packed(&padded, 2, 2, 3), EvalOpts::new())
            .unwrap()
            .loss,
        result.loss
    );
}
#[test]
fn region_bounds_limits_and_overflow_refuse_before_native_slicing() {
    let f = Factory::default();
    let b = [0u8; 16];
    let parent = prepare_reference(&f, &packed(&b, 4, 4, 4), EvalOpts::new()).unwrap();
    for r in [
        PixelRect::new(4, 0, 1, 1),
        PixelRect::new(0, 4, 1, 1),
        PixelRect::new(u32::MAX, 0, 2, 1),
        PixelRect::new(0, u32::MAX, 1, 2),
    ] {
        assert_eq!(
            error(parent.prepare_region(r, EvalOpts::new())),
            ErrorKind::DimensionMismatch
        );
    }
    for r in [PixelRect::new(0, 0, 0, 1), PixelRect::new(0, 0, 1, 0)] {
        assert_eq!(
            error(parent.prepare_region(r, EvalOpts::new())),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        error(parent.prepare_region(
            PixelRect::new(0, 0, 2, 2),
            EvalOpts::new().with_max_pixels(3)
        )),
        ErrorKind::Resource
    );
    assert_eq!(f.regions.load(Ordering::SeqCst), 0);
}
#[test]
fn planar_region_binding_derives_and_composes_subsampling_phase() {
    let y: Vec<u8> = (0..24).collect();
    let chroma = [0u8; 6];
    let planes = [
        PlaneView::new(&y, 6, 4, 6, PlaneFormat::new(PlaneRole::Y, SampleType::U8)).unwrap(),
        PlaneView::new(
            &chroma,
            3,
            2,
            3,
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2),
        )
        .unwrap(),
        PlaneView::new(
            &chroma,
            3,
            2,
            3,
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2),
        )
        .unwrap(),
    ];
    let full = PlanarView::new(6, 4, &planes).unwrap();
    let f = Factory::default();
    let parent = prepare_reference(&f, &FrameView::Planar(full.clone()), EvalOpts::new()).unwrap();
    let mut child = parent
        .prepare_region(PixelRect::new(1, 0, 3, 2), EvalOpts::new())
        .unwrap();
    let same = FrameView::Planar(full.crop(PixelRect::new(1, 0, 3, 2)).unwrap());
    let wrong = FrameView::Planar(full.crop(PixelRect::new(0, 0, 3, 2)).unwrap());
    assert_eq!(child.score(&same, EvalOpts::new()).unwrap().loss, 0.0);
    assert_eq!(
        error(child.score(&wrong, EvalOpts::new())),
        ErrorKind::UnsupportedInput
    );
    let odd = full.crop(PixelRect::new(1, 0, 5, 4)).unwrap();
    let parent = prepare_reference(&f, &FrameView::Planar(odd), EvalOpts::new()).unwrap();
    let mut nested = parent
        .prepare_region(PixelRect::new(1, 0, 3, 2), EvalOpts::new())
        .unwrap();
    let even = FrameView::Planar(full.crop(PixelRect::new(2, 0, 3, 2)).unwrap());
    assert_eq!(nested.score(&even, EvalOpts::new()).unwrap().loss, 0.0);
    assert_eq!(
        error(nested.score(&same, EvalOpts::new())),
        ErrorKind::UnsupportedInput
    );
}
#[test]
fn every_pending_orientation_refused_in_both_domains_and_prepared_binding() {
    let b = [1u8, 2, 3, 4];
    let plane =
        PlaneView::new(&b, 2, 2, 2, PlaneFormat::new(PlaneRole::Y, SampleType::U8)).unwrap();
    let planar = PlanarView::new(2, 2, &[plane]).unwrap();
    let f = Factory::default();
    for normal in [packed(&b, 2, 2, 2), FrameView::Planar(planar)] {
        let mut warm = prepare_reference(&f, &normal, EvalOpts::new()).unwrap();
        for orientation in Orientation::ALL.into_iter().skip(1) {
            let bad = match &normal {
                FrameView::Packed(p) => FrameView::Packed(p.clone().with_orientation(orientation)),
                FrameView::Planar(p) => FrameView::Planar(p.clone().with_orientation(orientation)),
                _ => unreachable!(),
            };
            assert_eq!(
                error(prepare_reference(&f, &bad, EvalOpts::new())),
                ErrorKind::UnsupportedInput
            );
            assert_eq!(
                error(warm.score(&bad, EvalOpts::new())),
                ErrorKind::UnsupportedInput
            );
            assert_eq!(
                error(warm.with_evaluation(&bad, EvalOpts::new(), &mut |_| panic!(
                    "oriented candidate reached consumer"
                ))),
                ErrorKind::UnsupportedInput
            );
        }
    }
}
fn caps(f: impl DynPrepareReference, sync: bool, region: bool) {
    let b = [0u8; 16];
    let frame = packed(&b, 4, 4, 4);
    assert_eq!(
        f.reference_memory_erased(4, 4).unwrap().persistent_bytes,
        16
    );
    let synced = f.warm_reference_erased_sync(&frame, EvalOpts::new());
    assert_eq!(synced.is_some(), sync);
    let mut parents: Vec<Box<dyn DynWarmReference>> =
        vec![f.warm_reference_erased(&frame, EvalOpts::new()).unwrap()];
    if let Some(p) = synced {
        parents.push(p.unwrap());
    }
    drop(Box::new(f));
    for mut p in parents {
        assert_eq!(
            p.evaluate(&frame, EvalOpts::new())
                .unwrap()
                .primary_score()
                .unwrap()
                .value,
            0.0
        );
        assert_eq!(p.region_memory(2, 2).is_some(), region);
        let child = p.warm_region_erased(PixelRect::new(1, 1, 2, 2), EvalOpts::new());
        assert_eq!(child.is_some(), region);
        if let Some(child) = child {
            assert_eq!(
                child
                    .unwrap()
                    .evaluate(&packed(&b[..4], 2, 2, 2), EvalOpts::new())
                    .unwrap()
                    .primary_score()
                    .unwrap()
                    .value,
                0.0
            );
        }
    }
}
#[test]
fn erasure_sync_region_unions_all_orderings_and_repetitions() {
    caps(Erased::new(Factory::default()), false, false);
    caps(Erased::new(Factory::default()).enable_sync(), true, false);
    caps(Erased::new(Factory::default()).enable_region(), false, true);
    caps(
        Erased::new(Factory::default())
            .enable_sync()
            .enable_region(),
        true,
        true,
    );
    caps(
        Erased::new(Factory::default())
            .enable_region()
            .enable_sync(),
        true,
        true,
    );
    caps(
        Erased::new(Factory::default()).enable_sync().enable_sync(),
        true,
        false,
    );
    caps(
        Erased::new(Factory::default())
            .enable_region()
            .enable_region(),
        false,
        true,
    );
    caps(
        Erased::new(Factory::default())
            .enable_sync()
            .enable_region()
            .enable_sync()
            .enable_region(),
        true,
        true,
    );
    caps(
        Erased::new(Factory::default())
            .enable_region()
            .enable_sync()
            .enable_region()
            .enable_sync(),
        true,
        true,
    );
}
#[test]
fn sync_parent_shared_workers_borrow_actual_cache_regions() {
    let f = Erased::new(Factory::default())
        .enable_region()
        .enable_sync();
    let data: Vec<u8> = (0..16).collect();
    let p = f
        .warm_reference_erased_sync(&packed(&data, 4, 4, 4), EvalOpts::new())
        .unwrap()
        .unwrap();
    drop(Box::new(f));
    std::thread::scope(|scope| {
        for _ in 0..2 {
            let p = &p;
            scope.spawn(move || {
                let mut c = p
                    .warm_region_erased(PixelRect::new(1, 1, 2, 2), EvalOpts::new())
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    c.evaluate(&packed(&[5, 6, 9, 10], 2, 2, 2), EvalOpts::new())
                        .unwrap()
                        .primary_score()
                        .unwrap()
                        .value,
                    0.0
                );
            });
        }
    });
}
#[test]
fn native_score_loss_has_no_universal_normalization() {
    let lower = ScoreSpec::new("distance", Direction::Lower).with_perfect(0.0);
    let higher = ScoreSpec::new("quality", Direction::Higher).with_perfect(37.0);
    assert_eq!(Score::new(&higher, 35.5).loss(), Some(1.5));
    assert_eq!(lower.loss(-2.0), Some(0.0));
    assert_eq!(lower.loss(4.0), Some(4.0));
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(higher.loss(x), None);
    }
    assert_eq!(
        ScoreSpec::new("feature", Direction::Unordered)
            .with_perfect(0.0)
            .loss(1.0),
        None
    );
    assert_eq!(ScoreSpec::new("unknown", Direction::Higher).loss(1.0), None);
    assert_eq!(
        ScoreSpec::new("psnr", Direction::Higher)
            .with_perfect(f64::INFINITY)
            .loss(50.0),
        None
    );
    assert_eq!(
        ScoreSpec::new("overflow", Direction::Higher)
            .with_perfect(f64::MAX)
            .loss(-f64::MAX),
        None
    );
    assert_eq!(
        ReferenceMemory::new(u64::MAX, Some(5)).peak_bytes(),
        Some(u64::MAX)
    );
    let n = std::num::NonZeroUsize::new(3).unwrap();
    assert_eq!(
        EvalOpts::new()
            .with_max_threads(n)
            .with_map("m")
            .with_pulse(&how_far::NoPulse)
            .max_threads(),
        Some(n)
    );
}

#[test]
fn prepared_packed_format_and_domain_are_bound_before_native_evaluation() {
    let f = Factory::default();
    let b = [1u8; 12];
    let normal = packed(&b, 2, 2, 2);
    let mut warm = prepare_reference(&f, &normal, EvalOpts::new()).unwrap();
    let rgb = FrameView::Packed(PixelView::new(&b, 2, 2, 6, &formats::RGB8_SRGB).unwrap());
    let plane =
        PlaneView::new(&b, 2, 2, 2, PlaneFormat::new(PlaneRole::Y, SampleType::U8)).unwrap();
    let planar = FrameView::Planar(PlanarView::new(2, 2, &[plane]).unwrap());
    for bad in [rgb, planar] {
        assert_eq!(
            error(warm.score(&bad, EvalOpts::new())),
            ErrorKind::UnsupportedInput
        );
        assert_eq!(
            error(warm.with_evaluation(&bad, EvalOpts::new(), &mut |_| panic!(
                "wrong domain/format reached consumer"
            ))),
            ErrorKind::UnsupportedInput
        );
    }
}
#[test]
fn cancellation_and_unaligned_auxiliary_crops_refuse_before_native_region_hook() {
    struct Cancelled;
    impl how_far::Stop for Cancelled {
        fn check(&self) -> Result<(), how_far::StopReason> {
            Err(how_far::StopReason::Cancelled)
        }
    }
    let pulse = how_far::StopOnly::new(Cancelled);
    let f = Factory::default();
    let b = [0u8; 16];
    let plane =
        PlaneView::new(&b, 4, 4, 4, PlaneFormat::new(PlaneRole::Y, SampleType::U8)).unwrap();
    let frame = FrameView::Planar(PlanarView::new(4, 4, &[plane]).unwrap());
    let parent = prepare_reference(&f, &frame, EvalOpts::new()).unwrap();
    assert_eq!(
        error(parent.prepare_region(
            PixelRect::new(0, 0, 2, 2),
            EvalOpts::new().with_pulse(&pulse)
        )),
        ErrorKind::Stopped(how_far::StopReason::Cancelled)
    );
    // Auxiliary roles cannot enter primary planes in 0.6. Erased raw data is
    // likewise refused before any native region hook.
    let raw: zenpixels::RasterBuf = zenpixels::Raster::from_raw_grid(
        zenpixels::Grid::from_vec(vec![0u8; 16], 4, 4, zenpixels::SampleLayout::GRAY8).unwrap(),
    )
    .into();
    let raw_result = FrameView::try_from(zenpixels::RasterView::from(raw.as_view()));
    assert_eq!(
        raw_result.unwrap_err().error().kind(),
        ErrorKind::UnsupportedInput
    );
    assert_eq!(f.regions.load(Ordering::SeqCst), 0);
    assert_eq!(
        error(prepare_reference(
            &f,
            &frame,
            EvalOpts::new().with_pulse(&pulse)
        )),
        ErrorKind::Stopped(how_far::StopReason::Cancelled)
    );
    assert_eq!(f.prepares.load(Ordering::SeqCst), 1);
}
#[test]
fn paired_cold_scoring_does_not_require_clone() {
    struct ColdOnly;
    impl NoReferenceMetric for ColdOnly {
        type Output = Native;
        fn id(&self) -> MetricId {
            MetricId::new("cold-only", implementation!(1))
        }
        fn evaluate_image(&mut self, f: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<Native> {
            let (_, h, row) = bytes(f);
            Ok(Native {
                loss: (0..h).flat_map(row).copied().map(f64::from).sum(),
                cache_start: 0,
            })
        }
    }
    let mut paired = PairedNoReference::new(ColdOnly);
    let out = score(
        &mut paired,
        &packed(&[1; 4], 2, 2, 2),
        &packed(&[2; 4], 2, 2, 2),
        EvalOpts::new(),
    )
    .unwrap();
    assert_eq!(out.score("loss").unwrap().value, 8.0);
    assert_eq!(out.score("loss_ref").unwrap().value, 4.0);
}
#[test]
fn map_view_sample_f64_rejects_partial_bit_packing() {
    use core::num::NonZeroU8;
    let spec = ScoreSpec::new("err", Direction::Lower).with_perfect(0.0);
    let grid = MapGrid::new(2, 1).unwrap();
    let samples: [u16; 2] = [64, 0xFC01];
    let bytes: &[u8] = bytemuck::cast_slice(&samples);
    for packing in [
        BitPacking::P010,
        BitPacking::U10_LSB,
        BitPacking::Shifted {
            bits: NonZeroU8::new(10).unwrap(),
            shift: NonZeroU8::new(2).unwrap(),
        },
    ] {
        let fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U16)
            .try_with_packing(packing)
            .unwrap();
        let plane = PlaneView::new(bytes, 2, 1, 4, fmt).unwrap();
        let view = MapView::new(&spec, plane, grid);
        assert_eq!(view.sample_f64(0, 0), None);
        assert_eq!(view.sample_f64(1, 0), None);
        assert_eq!(view.loss_at(0, 0), None);
    }
    let full = PlaneFormat::new(PlaneRole::Y, SampleType::U16);
    let full_plane = PlaneView::new(bytes, 2, 1, 4, full).unwrap();
    let full_view = MapView::new(&spec, full_plane, grid);
    assert_eq!(full_view.sample_f64(0, 0), Some(64.0));
    assert_eq!(full_view.loss_at(0, 0), Some(64.0));
}
