use core::num::NonZeroUsize;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use zenpsy_api::{zenpixels::*, *};

static SCORE_SPEC: ScoreSpec = ScoreSpec::new("delta", Direction::Lower).with_perfect(0.0);

#[derive(Debug)]
struct CropScore {
    value: f64,
    inherited_factor: u32,
    region: PixelRect,
}

impl Evaluation for CropScore {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&SCORE_SPEC, self.value))
    }
}

/// Parent-frame prepared reference that:
/// - computes a resolution-dependent downscale factor at full-frame prep,
/// - stores precomputed full-frame luma values so `SlicedCrop<'a>` borrows `&'a self`
///   with zero reference recomputation (GAT proof), and
/// - implements both packed `PrepareCrop` and planar `PreparePlanarCrop` without collision.
struct FramePrepared {
    width: u32,
    height: u32,
    factor: u32,
    ref_luma: Vec<f32>,
    last_crop_threads: Arc<AtomicUsize>,
}

struct SlicedCrop<'a> {
    parent: &'a FramePrepared,
    region: PixelRect,
    inherited_factor: u32,
}

impl FramePrepared {
    fn luma_diff_at_region(&self, region: PixelRect, cand_y: &PlaneView<'_>) -> f64 {
        let mut sum = 0.0f64;
        for ry in 0..region.height {
            let row = cand_y.row_as::<f32>(ry).unwrap();
            let base = ((region.y + ry) * self.width + region.x) as usize;
            for rx in 0..region.width {
                let r = self.ref_luma[base + rx as usize];
                let c = row[rx as usize];
                sum += f64::from((r - c).abs());
            }
        }
        sum * f64::from(self.factor)
    }

    fn packed_diff_at_region(&self, region: PixelRect, cand: &PixelView<'_>) -> f64 {
        let mut sum = 0.0f64;
        for ry in 0..region.height {
            let row = cand.row(ry);
            let base = ((region.y + ry) * self.width + region.x) as usize;
            for rx in 0..region.width {
                let r = self.ref_luma[base + rx as usize];
                let c = f32::from(row[rx as usize * 3]);
                sum += f64::from((r - c).abs());
            }
        }
        sum * f64::from(self.factor)
    }
}

impl WarmReference for FramePrepared {
    type Output = CropScore;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn halo_radius_px(&self) -> Option<u32> {
        Some(self.factor * 8)
    }
    fn evaluate(
        &mut self,
        candidate: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<CropScore> {
        opts.checkpoint()?;
        let region = PixelRect::new(0, 0, self.width, self.height);
        Ok(CropScore {
            value: self.packed_diff_at_region(region, candidate),
            inherited_factor: self.factor,
            region,
        })
    }
}

impl PrepareCrop for FramePrepared {
    type CropPrepared<'a>
        = SlicedCrop<'a>
    where
        Self: 'a;

    fn warm_crop_memory(&self, crop_width: u32, crop_height: u32) -> Option<ReferenceMemory> {
        // Slicing parent buffers retains zero extra persistent crop bytes, only scratch.
        Some(
            ReferenceMemory::new(0)
                .with_eval_scratch_bytes(u64::from(crop_width) * u64::from(crop_height) * 4),
        )
    }

    fn warm_crop(
        &self,
        region: PixelRect,
        _crop: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::CropPrepared<'_>> {
        opts.checkpoint()?;
        self.last_crop_threads.store(
            opts.max_threads().map_or(0, NonZeroUsize::get),
            Ordering::SeqCst,
        );
        Ok(SlicedCrop {
            parent: self,
            region,
            inherited_factor: self.factor,
        })
    }
}

impl WarmReference for SlicedCrop<'_> {
    type Output = CropScore;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn halo_radius_px(&self) -> Option<u32> {
        Some(self.inherited_factor * 8)
    }
    fn evaluate(
        &mut self,
        candidate: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<CropScore> {
        opts.checkpoint()?;
        Ok(CropScore {
            value: self.parent.packed_diff_at_region(self.region, candidate),
            inherited_factor: self.inherited_factor,
            region: self.region,
        })
    }
}

impl PlanarWarmReference for FramePrepared {
    type Output = CropScore;
    fn is_planar_deterministic(&self) -> bool {
        true
    }
    fn planar_halo_radius_px(&self) -> Option<u32> {
        Some(self.factor * 12)
    }
    fn evaluate_planar(
        &mut self,
        candidate: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<CropScore> {
        opts.checkpoint()?;
        let region = PixelRect::new(0, 0, self.width, self.height);
        Ok(CropScore {
            value: self.luma_diff_at_region(region, &candidate.planes()[0]),
            inherited_factor: self.factor,
            region,
        })
    }
}

impl PreparePlanarCrop for FramePrepared {
    type PlanarCropPrepared<'a>
        = SlicedCrop<'a>
    where
        Self: 'a;

    fn warm_planar_crop_memory(
        &self,
        crop_width: u32,
        crop_height: u32,
    ) -> Option<ReferenceMemory> {
        Some(
            ReferenceMemory::new(u64::from(crop_width) * u64::from(crop_height) * 4)
                .with_eval_scratch_bytes(u64::from(crop_width) * u64::from(crop_height) * 8),
        )
    }

    fn warm_planar_crop(
        &self,
        region: PixelRect,
        _crop: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarCropPrepared<'_>> {
        opts.checkpoint()?;
        self.last_crop_threads.store(
            opts.max_threads().map_or(0, NonZeroUsize::get),
            Ordering::SeqCst,
        );
        Ok(SlicedCrop {
            parent: self,
            region,
            inherited_factor: self.factor,
        })
    }
}

impl PlanarWarmReference for SlicedCrop<'_> {
    type Output = CropScore;
    fn is_planar_deterministic(&self) -> bool {
        true
    }
    fn planar_halo_radius_px(&self) -> Option<u32> {
        Some(self.inherited_factor * 12)
    }
    fn evaluate_planar(
        &mut self,
        candidate: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<CropScore> {
        opts.checkpoint()?;
        Ok(CropScore {
            value: self
                .parent
                .luma_diff_at_region(self.region, &candidate.planes()[0]),
            inherited_factor: self.inherited_factor,
            region: self.region,
        })
    }
}

struct MultiScaleMetric {
    domain: InputDomain,
    last_crop_threads: Arc<AtomicUsize>,
}

impl MultiScaleMetric {
    fn new(domain: InputDomain) -> Self {
        Self {
            domain,
            last_crop_threads: Arc::new(AtomicUsize::new(99)),
        }
    }
}

impl Metric for MultiScaleMetric {
    type Output = CropScore;
    fn id(&self) -> MetricId {
        MetricId::new(
            "multiscale-crop",
            Implementation::new("crop-test", "0.1.0", 1),
        )
    }
    fn preferred_input_domain(&self) -> Option<InputDomain> {
        Some(self.domain)
    }
    fn evaluate(
        &mut self,
        r: &PixelView<'_>,
        d: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<CropScore> {
        self.warm_reference(r, opts)?.evaluate(d, opts)
    }
}

impl PrepareReference for MultiScaleMetric {
    type Prepared<'a>
        = FramePrepared
    where
        Self: 'a;

    fn warm_reference(
        &mut self,
        reference: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared<'_>> {
        opts.checkpoint()?;
        let mut ref_luma = Vec::with_capacity((reference.width() * reference.height()) as usize);
        for y in 0..reference.height() {
            let row = reference.row(y);
            for x in 0..reference.width() as usize {
                ref_luma.push(f32::from(row[x * 3]));
            }
        }
        let factor = (reference.width().min(reference.height()) / 4).max(1);
        Ok(FramePrepared {
            width: reference.width(),
            height: reference.height(),
            factor,
            ref_luma,
            last_crop_threads: Arc::clone(&self.last_crop_threads),
        })
    }
}

impl PlanarMetric for MultiScaleMetric {
    fn evaluate_planar(
        &mut self,
        r: &PlanarView<'_>,
        d: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<CropScore> {
        self.warm_planar_reference(r, opts)?
            .evaluate_planar(d, opts)
    }
}

impl PreparePlanarReference for MultiScaleMetric {
    type PlanarPrepared = FramePrepared;

    fn warm_planar_reference(
        &mut self,
        reference: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarPrepared> {
        opts.checkpoint()?;
        let y_plane = reference.planes()[0];
        let mut ref_luma = Vec::with_capacity((reference.width() * reference.height()) as usize);
        for y in 0..reference.height() {
            ref_luma.extend_from_slice(y_plane.row_as::<f32>(y).unwrap());
        }
        let factor = (reference.width().min(reference.height()) / 4).max(1);
        Ok(FramePrepared {
            width: reference.width(),
            height: reference.height(),
            factor,
            ref_luma,
            last_crop_threads: Arc::clone(&self.last_crop_threads),
        })
    }
}

struct NrDomainMetric;
impl NoReferenceMetric for NrDomainMetric {
    type Output = CropScore;
    fn id(&self) -> MetricId {
        MetricId::new("nr-domain", Implementation::new("nr-test", "0.1.0", 1))
    }
    fn preferred_input_domain(&self) -> Option<InputDomain> {
        Some(InputDomain::SrgbF32Packed)
    }
    fn evaluate_image(&mut self, _: &PixelView<'_>, _: EvalOpts<'_>) -> MetricResult<CropScore> {
        Ok(CropScore {
            value: 0.0,
            inherited_factor: 1,
            region: PixelRect::new(0, 0, 1, 1),
        })
    }
}

fn linear_color() -> ColorSpace {
    ColorSpace::Rgb {
        primaries: Primaries::Bt709,
        transfer: Transfer::Linear,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        diffuse_white: None,
    }
}

#[test]
fn input_domain_and_halo_radius_forward_through_erased_box_and_paired() {
    let m = MultiScaleMetric::new(InputDomain::LinearRgbF32Planar);
    assert_eq!(
        m.preferred_input_domain(),
        Some(InputDomain::LinearRgbF32Planar)
    );
    let erased = Erased::new(Erased::new(m));
    assert_eq!(
        erased.preferred_input_domain(),
        Some(InputDomain::LinearRgbF32Planar)
    );
    let boxed: Box<DynMetric<'_>> = Box::new(erased);
    assert_eq!(
        boxed.preferred_input_domain(),
        Some(InputDomain::LinearRgbF32Planar)
    );

    let nr_erased: Box<DynNoReferenceMetric<'_>> = Box::new(Erased::new(NrDomainMetric));
    assert_eq!(
        nr_erased.preferred_input_domain(),
        Some(InputDomain::SrgbF32Packed)
    );
    let paired = PairedNoReference::new(NrDomainMetric);
    assert_eq!(
        paired.preferred_input_domain(),
        Some(InputDomain::SrgbF32Packed)
    );
}

#[test]
fn planar_and_packed_crop_prep_inherit_parent_context_and_validate_bounds() {
    let metric = MultiScaleMetric::new(InputDomain::LinearRgbF32Planar);
    let threads_seen = Arc::clone(&metric.last_crop_threads);
    let mut erased = Erased::new(metric);

    // 12x8 frame -> parent auto factor = 8 / 4 = 2, planar halo = 24, packed halo = 16.
    let (w, h) = (12u32, 8u32);
    let ref_y: Vec<f32> = (0..(w * h) as usize).map(|i| i as f32).collect();
    let cand_y: Vec<f32> = ref_y.iter().map(|&v| v + 1.0).collect();
    let fmt_y = PlaneFormat::new(PlaneRole::Y, SampleType::F32);
    let ref_plane = [PlaneView::from_samples(&ref_y, w, h, fmt_y).unwrap()];
    let cand_plane = [PlaneView::from_samples(&cand_y, w, h, fmt_y).unwrap()];
    let ref_view = PlanarView::new(w, h, &ref_plane)
        .unwrap()
        .with_color(linear_color());
    let cand_view = PlanarView::new(w, h, &cand_plane)
        .unwrap()
        .with_color(linear_color());

    let prepared = prepare_planar_reference(&mut erased, &ref_view, EvalOpts::new()).unwrap();
    // PreparedPlanarReference survives dropping the metric factory.
    drop(erased);

    assert_eq!(prepared.halo_radius_px(), Some(24));
    assert_eq!(
        prepared.crop_memory(4, 4),
        Some(ReferenceMemory::new(64).with_eval_scratch_bytes(128))
    );

    let region = PixelRect::new(4, 2, 4, 4);
    let ref_crop = ref_view.crop(region).unwrap();
    let cand_crop = cand_view.crop(region).unwrap();
    let crop_opts = EvalOpts::new().with_max_threads(NonZeroUsize::MIN);

    let mut crop_prep = prepared.prepare_crop(region, &ref_crop, crop_opts).unwrap();
    assert_eq!(threads_seen.load(Ordering::SeqCst), 1);
    assert_eq!(crop_prep.size(), (4, 4));
    assert_eq!(crop_prep.halo_radius_px(), Some(24));
    assert!(crop_prep.is_deterministic());

    let out = crop_prep.score(&cand_crop, crop_opts).unwrap();
    let native = out.native::<CropScore>().unwrap();
    // 16 pixels * |1.0| * inherited parent factor 2 == 32.0 (not 16.0 from 4x4!).
    assert_eq!(native.inherited_factor, 2);
    assert_eq!(native.region, region);
    assert_eq!(native.value, 32.0);
    assert_eq!(out.primary_score().unwrap().value, 32.0);

    // Validation failures: OOB region, overflow, mismatched dims, changed color, max_pixels.
    assert_eq!(
        prepared
            .prepare_crop(PixelRect::new(10, 2, 4, 4), &ref_crop, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::DimensionMismatch
    );
    assert_eq!(
        prepared
            .prepare_crop(
                PixelRect::new(u32::MAX, 0, 4, 4),
                &ref_crop,
                EvalOpts::new()
            )
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::DimensionMismatch
    );
    assert_eq!(
        prepared
            .prepare_crop(PixelRect::new(0, 0, 0, 4), &ref_crop, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        prepared
            .prepare_crop(PixelRect::new(0, 0, 3, 4), &ref_crop, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::DimensionMismatch
    );
    let wrong_color_crop = ref_crop.clone().with_color(ColorSpace::Rgb {
        primaries: Primaries::DisplayP3,
        transfer: Transfer::Linear,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        diffuse_white: None,
    });
    assert_eq!(
        prepared
            .prepare_crop(region, &wrong_color_crop, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );
    assert_eq!(
        prepared
            .prepare_crop(region, &ref_crop, EvalOpts::new().with_max_pixels(15))
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::Resource
    );

    // Packed DynPrepareCrop + DynWarmCrop + zero-collision trait forwarding.
    let packed_ref: Vec<u8> = (0..(w * h * 3) as usize).map(|i| (i % 200) as u8).collect();
    let packed_cand: Vec<u8> = packed_ref.iter().map(|&v| v + 2).collect();
    let ref_px = PixelView::new(&packed_ref, w, h, (w * 3) as usize, &formats::RGB8_SRGB).unwrap();
    let cand_px =
        PixelView::new(&packed_cand, w, h, (w * 3) as usize, &formats::RGB8_SRGB).unwrap();
    let ref_px_crop = ref_px.crop(region).unwrap();
    let cand_px_crop = cand_px.crop(region).unwrap();

    let mut dyn_packed: Box<dyn DynPrepareCrop> = Box::new(Erased::new(MultiScaleMetric::new(
        InputDomain::SrgbU8Packed,
    )));
    assert_eq!(
        dyn_packed.preferred_input_domain(),
        Some(InputDomain::SrgbU8Packed)
    );
    let warm_packed = dyn_packed
        .prepare_croppable(&ref_px, EvalOpts::new())
        .unwrap();
    assert_eq!(warm_packed.halo_radius_px(), Some(16));
    assert_eq!(
        warm_packed.prepare_packed_crop_memory(4, 4),
        Some(ReferenceMemory::new(0).with_eval_scratch_bytes(64))
    );
    let mut packed_crop = warm_packed
        .prepare_packed_crop(region, &ref_px_crop, crop_opts)
        .unwrap();
    assert_eq!(packed_crop.halo_radius_px(), Some(16));
    let packed_out = packed_crop.evaluate(&cand_px_crop, crop_opts).unwrap();
    // 16 pixels * |2.0| * parent factor 2 == 64.0.
    assert_eq!(packed_out.primary_score().unwrap().value, 64.0);

    // Packed PreparedReference binds PixelFormat and rejects changed format on score & prepare_crop.
    let mut typed_packed = MultiScaleMetric::new(InputDomain::SrgbU8Packed);
    let mut prep_packed = prepare_reference(&mut typed_packed, &ref_px, EvalOpts::new()).unwrap();
    assert_eq!(prep_packed.format(), &formats::RGB8_SRGB);
    let wrong_fmt_full = PixelView::new(
        &packed_cand,
        w,
        h,
        (w * 3) as usize,
        &formats::RGB8_DISPLAY_P3,
    )
    .unwrap();
    assert_eq!(
        prep_packed
            .score(&wrong_fmt_full, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );
    let wrong_fmt_crop = wrong_fmt_full.crop(region).unwrap();
    assert_eq!(
        prep_packed
            .prepare_crop(region, &wrong_fmt_crop, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );
}

#[test]
fn dyn_prepare_planar_crop_and_subsampled_crop_phase_binding() {
    let mut dyn_planar: Box<dyn DynPreparePlanarCrop> = Box::new(Erased::new(
        MultiScaleMetric::new(InputDomain::LinearRgbF32Planar),
    ));

    // 8x8 4:2:0 frame (luma 8x8 F32, chroma 4x4 U8).
    let y_data = vec![0.5f32; 8 * 8];
    let cb_data = vec![128u8; 4 * 4];
    let cr_data = vec![128u8; 4 * 4];
    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::F32);
    let cb_fmt = PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2);
    let cr_fmt = PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2);
    let planes = [
        PlaneView::from_samples(&y_data, 8, 8, y_fmt).unwrap(),
        PlaneView::from_samples(&cb_data, 4, 4, cb_fmt).unwrap(),
        PlaneView::from_samples(&cr_data, 4, 4, cr_fmt).unwrap(),
    ];
    let frame = PlanarView::new(8, 8, &planes)
        .unwrap()
        .with_chroma_siting(ChromaSiting::Left)
        .with_matrix_coefficients(MatrixCoefficients::BT709);

    let warm = dyn_planar
        .prepare_planar_croppable(&frame, EvalOpts::new())
        .unwrap();
    assert_eq!(warm.planar_halo_radius_px(), Some(24));
    assert_eq!(
        warm.prepare_planar_crop_memory(3, 4),
        Some(ReferenceMemory::new(48).with_eval_scratch_bytes(96))
    );

    // Odd-origin crop binds odd subsampling phase; even-origin 3x4 candidate is rejected!
    let odd_rect = PixelRect::new(1, 0, 3, 4);
    let even_rect = PixelRect::new(0, 0, 3, 4);
    let odd_crop = frame.crop(odd_rect).unwrap();
    let even_crop = frame.crop(even_rect).unwrap();
    let mut crop_warm = warm
        .prepare_planar_crop(odd_rect, &odd_crop, EvalOpts::new())
        .unwrap();
    assert_eq!(
        crop_warm
            .evaluate_planar(&odd_crop, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value,
        0.0
    );
    assert_eq!(
        crop_warm
            .evaluate_planar(&even_crop, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );

    // Standalone tight 4:2:0 crop (crop_origin == (0,0)) passed with odd region (1,0)
    // must be rejected rather than silently binding even phase.
    let tight_y = vec![0.5f32; 3 * 4];
    let tight_cb = vec![128u8; 2 * 2];
    let tight_cr = vec![128u8; 2 * 2];
    let tight_planes = [
        PlaneView::from_samples(&tight_y, 3, 4, y_fmt).unwrap(),
        PlaneView::from_samples(&tight_cb, 2, 2, cb_fmt).unwrap(),
        PlaneView::from_samples(&tight_cr, 2, 2, cr_fmt).unwrap(),
    ];
    let tight_even_crop = PlanarView::new(3, 4, &tight_planes)
        .unwrap()
        .with_chroma_siting(ChromaSiting::Left)
        .with_matrix_coefficients(MatrixCoefficients::BT709);
    assert_eq!(
        warm.prepare_planar_crop(odd_rect, &tight_even_crop, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );

    // Nested crop on a parent prepared from odd crop_origin (1,0):
    // sub-region (1,0) inside that parent has true origin (2,0) -> even phase (0,0)!
    drop(crop_warm);
    drop(warm);
    let parent_odd_view = frame.crop(PixelRect::new(1, 0, 7, 8)).unwrap();
    let parent_odd_warm = dyn_planar
        .prepare_planar_croppable(&parent_odd_view, EvalOpts::new())
        .unwrap();
    let nested_region = PixelRect::new(1, 0, 4, 4);
    let nested_even_view = parent_odd_view.crop(nested_region).unwrap();
    assert_eq!(nested_even_view.crop_origin(), (2, 0));
    let mut nested_crop = parent_odd_warm
        .prepare_planar_crop(nested_region, &nested_even_view, EvalOpts::new())
        .unwrap();
    assert_eq!(
        nested_crop
            .evaluate_planar(&nested_even_view, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value,
        0.0
    );
    // Passing an odd-phase 4x4 crop at nested_region (1,0) (where expected phase is even) fails.
    let wrong_nested_odd = frame.crop(PixelRect::new(1, 0, 4, 4)).unwrap();
    assert_eq!(wrong_nested_odd.crop_origin(), (1, 0));
    assert_eq!(
        parent_odd_warm
            .prepare_planar_crop(nested_region, &wrong_nested_odd, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn concurrent_shared_ref_crop_prep_across_threads_requires_no_mutex() {
    let (w, h) = (16u32, 16u32);
    let ref_y: Vec<f32> = (0..(w * h) as usize).map(|i| i as f32).collect();
    let cand_y: Vec<f32> = ref_y.iter().map(|&v| v + 0.5).collect();
    let fmt_y = PlaneFormat::new(PlaneRole::Y, SampleType::F32);
    let ref_plane = [PlaneView::from_samples(&ref_y, w, h, fmt_y).unwrap()];
    let cand_plane = [PlaneView::from_samples(&cand_y, w, h, fmt_y).unwrap()];
    let ref_view = PlanarView::new(w, h, &ref_plane)
        .unwrap()
        .with_color(linear_color());
    let cand_view = PlanarView::new(w, h, &cand_plane)
        .unwrap()
        .with_color(linear_color());

    // Heterogeneous DynPreparePlanarCropSync factory collection produces Send + Sync
    // prepared references usable both &mut (full frame) and & (parallel crops) or via Arc::from.
    let mut factories: Vec<Box<dyn DynPreparePlanarCropSync>> = vec![Box::new(Erased::new(
        MultiScaleMetric::new(InputDomain::LinearRgbF32Planar),
    ))];
    let mut warm_box = factories[0]
        .prepare_planar_croppable_sync(&ref_view, EvalOpts::new())
        .unwrap();
    let full_score = warm_box
        .evaluate_planar(&cand_view, EvalOpts::new())
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert_eq!(full_score, 512.0);

    let shared: Arc<dyn DynPlanarWarmCrop + Send + Sync> = Arc::from(warm_box);

    let tiles = [
        PixelRect::new(0, 0, 8, 8),
        PixelRect::new(8, 0, 8, 8),
        PixelRect::new(0, 8, 8, 8),
        PixelRect::new(8, 8, 8, 8),
    ];

    let scores: Vec<f64> = std::thread::scope(|s| {
        let handles: Vec<_> = tiles
            .iter()
            .map(|&region| {
                let shared = Arc::clone(&shared);
                let ref_crop = ref_view.crop(region).unwrap();
                let cand_crop = cand_view.crop(region).unwrap();
                s.spawn(move || {
                    let opts = EvalOpts::new().with_max_threads(NonZeroUsize::MIN);
                    let mut crop_eval =
                        shared.prepare_planar_crop(region, &ref_crop, opts).unwrap();
                    let out = crop_eval.evaluate_planar(&cand_crop, opts).unwrap();
                    out.primary_score().unwrap().value
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Each 8x8 tile has 64 px * 0.5 * parent factor (16/4 = 4) == 128.0.
    assert_eq!(scores, [128.0, 128.0, 128.0, 128.0]);

    // Packed DynPrepareCropSync also shares across scoped threads via direct `&*boxed`.
    let packed_ref: Vec<u8> = (0..(w * h * 3) as usize).map(|i| (i % 200) as u8).collect();
    let packed_cand: Vec<u8> = packed_ref.iter().map(|&v| v + 1).collect();
    let ref_px = PixelView::new(&packed_ref, w, h, (w * 3) as usize, &formats::RGB8_SRGB).unwrap();
    let cand_px =
        PixelView::new(&packed_cand, w, h, (w * 3) as usize, &formats::RGB8_SRGB).unwrap();
    let mut packed_factories: Vec<Box<dyn DynPrepareCropSync>> = vec![Box::new(Erased::new(
        MultiScaleMetric::new(InputDomain::SrgbU8Packed),
    ))];
    let packed_warm = packed_factories[0]
        .prepare_croppable_sync(&ref_px, EvalOpts::new())
        .unwrap();
    let packed_ref_sync: &(dyn DynWarmCrop + Send + Sync) = &*packed_warm;
    let packed_scores: Vec<f64> = std::thread::scope(|s| {
        let handles: Vec<_> = tiles
            .iter()
            .map(|&region| {
                let ref_crop = ref_px.crop(region).unwrap();
                let cand_crop = cand_px.crop(region).unwrap();
                s.spawn(move || {
                    let opts = EvalOpts::new().with_max_threads(NonZeroUsize::MIN);
                    let mut crop_eval = packed_ref_sync
                        .prepare_packed_crop(region, &ref_crop, opts)
                        .unwrap();
                    crop_eval
                        .evaluate(&cand_crop, opts)
                        .unwrap()
                        .primary_score()
                        .unwrap()
                        .value
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    // Each 8x8 tile has 64 px * 1.0 * parent factor 4 == 256.0.
    assert_eq!(packed_scores, [256.0, 256.0, 256.0, 256.0]);
}
