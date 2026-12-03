use core::num::NonZeroUsize;
use std::sync::Arc;
use zenpsy_api::{zenpixels::*, *};

static MSE_SPEC: ScoreSpec = ScoreSpec::new("mse", Direction::Lower).with_perfect(0.0);
static QUALITY_SPEC: ScoreSpec = ScoreSpec::new("quality", Direction::Higher).with_perfect(100.0);
static META_SPEC: ScoreSpec = ScoreSpec::new("diag", Direction::Unordered);
static MAP_ERR_SPEC: ScoreSpec = ScoreSpec::new("err_map", Direction::Lower).with_perfect(0.0);
static MAP_QUAL_SPEC: ScoreSpec = ScoreSpec::new("qual_map", Direction::Higher).with_perfect(100.0);
static MAP_UNORD_SPEC: ScoreSpec = ScoreSpec::new("raw_map", Direction::Unordered);

const ACCEPTED: &[InputDomain] = &[
    InputDomain::LinearRgbF32Planar,
    InputDomain::LinearRgbF32Packed,
    InputDomain::SrgbU8Packed,
];
const GRAD_KEYS: &[&str] = &["mse", "quality"];

#[derive(Debug)]
struct GradOutput {
    mse: f64,
    quality: f64,
    include_unordered_primary: bool,
    omit_quality: bool,
    map_vals: Option<Vec<f32>>,
    map_kind: u8, // 0=err, 1=qual, 2=unord
    width: u32,
    height: u32,
}

impl Evaluation for GradOutput {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        let mut out = Vec::new();
        if self.include_unordered_primary {
            out.push(Score::new(&META_SPEC, 1.0));
        }
        out.push(Score::new(&MSE_SPEC, self.mse));
        if !self.omit_quality {
            out.push(Score::new(&QUALITY_SPEC, self.quality));
        }
        out.into_iter()
    }

    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        self.map_vals
            .as_ref()
            .map(|vals| {
                let fmt = PlaneFormat::new(PlaneRole::Y, SampleType::F32);
                let view = PlaneView::from_samples(vals, self.width, self.height, fmt).unwrap();
                let grid = MapGrid::new(self.width, self.height).unwrap();
                let spec = match self.map_kind {
                    0 => &MAP_ERR_SPEC,
                    1 => &MAP_QUAL_SPEC,
                    _ => &MAP_UNORD_SPEC,
                };
                MapView::new(spec, view, grid)
            })
            .into_iter()
    }
}

#[derive(Default)]
struct DiffMetric {
    include_unordered_primary: bool,
    omit_quality: bool,
    map_kind: u8,
}

struct PreparedDiff {
    width: u32,
    height: u32,
    ref_y: Vec<f32>,
    include_unordered_primary: bool,
    omit_quality: bool,
    map_kind: u8,
}

struct DiffCrop<'a> {
    parent: &'a PreparedDiff,
    region: PixelRect,
}

impl PreparedDiff {
    fn eval_region(&self, region: PixelRect, cand_y: &PlaneView<'_>) -> (f64, Vec<f32>) {
        let mut sum = 0.0f64;
        let mut diff_map = Vec::with_capacity((region.width * region.height) as usize);
        for ry in 0..region.height {
            let row = cand_y.row_as::<f32>(ry).unwrap();
            let base = ((region.y + ry) * self.width + region.x) as usize;
            for rx in 0..region.width {
                let d = f64::from(row[rx as usize] - self.ref_y[base + rx as usize]);
                sum += d * d;
                let cell = match self.map_kind {
                    0 => (d * d) as f32,
                    1 => (100.0 - d * d) as f32,
                    _ => d as f32,
                };
                diff_map.push(cell);
            }
        }
        let n = f64::from(region.width * region.height);
        (sum / n, diff_map)
    }
}

impl Metric for DiffMetric {
    type Output = GradOutput;

    fn id(&self) -> MetricId {
        MetricId::new("diff-mse", Implementation::new("di-test", "0.1.0", 1))
    }
    fn headline_score_key(&self) -> Option<&str> {
        Some("mse")
    }
    fn preferred_input_domain(&self) -> Option<InputDomain> {
        Some(InputDomain::LinearRgbF32Planar)
    }
    fn accepted_input_domains(&self) -> &[InputDomain] {
        ACCEPTED
    }
    fn evaluate(
        &mut self,
        _: &PixelView<'_>,
        _: &PixelView<'_>,
        _: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        fail(MetricError::new(ErrorKind::UnsupportedInput))
    }
}

impl PlanarMetric for DiffMetric {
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

impl PreparePlanarReference for DiffMetric {
    type PlanarPrepared = PreparedDiff;

    fn warm_planar_reference(
        &mut self,
        reference: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarPrepared> {
        opts.checkpoint()?;
        let p0 = &reference.planes()[0];
        let mut ref_y = Vec::with_capacity((reference.width() * reference.height()) as usize);
        for y in 0..reference.height() {
            ref_y.extend_from_slice(p0.row_as::<f32>(y).unwrap());
        }
        Ok(PreparedDiff {
            width: reference.width(),
            height: reference.height(),
            ref_y,
            include_unordered_primary: self.include_unordered_primary,
            omit_quality: self.omit_quality,
            map_kind: self.map_kind,
        })
    }
}

impl PlanarWarmReference for PreparedDiff {
    type Output = GradOutput;

    fn is_planar_deterministic(&self) -> bool {
        true
    }
    fn planar_halo_radius_px(&self) -> Option<u32> {
        Some(0)
    }
    fn evaluate_planar(
        &mut self,
        candidate: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let region = PixelRect::new(0, 0, self.width, self.height);
        let (mse, diff_map) = self.eval_region(region, &candidate.planes()[0]);
        Ok(GradOutput {
            mse,
            quality: 100.0 - mse,
            include_unordered_primary: self.include_unordered_primary,
            omit_quality: self.omit_quality,
            map_vals: opts.diagnostics().then_some(diff_map),
            map_kind: self.map_kind,
            width: self.width,
            height: self.height,
        })
    }
}

impl PlanarWarmReference for DiffCrop<'_> {
    type Output = GradOutput;

    fn evaluate_planar(
        &mut self,
        candidate: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (mse, diff_map) = self.parent.eval_region(self.region, &candidate.planes()[0]);
        Ok(GradOutput {
            mse,
            quality: 100.0 - mse,
            include_unordered_primary: self.parent.include_unordered_primary,
            omit_quality: self.parent.omit_quality,
            map_vals: opts.diagnostics().then_some(diff_map),
            map_kind: self.parent.map_kind,
            width: self.region.width,
            height: self.region.height,
        })
    }
}

impl PreparePlanarCrop for PreparedDiff {
    type PlanarCropPrepared<'a>
        = DiffCrop<'a>
    where
        Self: 'a;

    fn warm_planar_crop(
        &self,
        region: PixelRect,
        _crop: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarCropPrepared<'_>> {
        opts.checkpoint()?;
        Ok(DiffCrop {
            parent: self,
            region,
        })
    }
}

impl PlanarGradientReference for PreparedDiff {
    fn gradient_score_keys(&self) -> &[&str] {
        GRAD_KEYS
    }

    fn evaluate_planar_gradient(
        &mut self,
        candidate: &PlanarView<'_>,
        score_key: Option<&str>,
        grad_out: &mut PlanarViewMut<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let sign = match score_key {
            None | Some("mse") => 1.0f32,
            Some("quality") => -1.0f32,
            Some(_) => {
                return fail(
                    MetricError::new(ErrorKind::InvalidConfig)
                        .with_message("unsupported gradient score key"),
                );
            }
        };
        let region = PixelRect::new(0, 0, self.width, self.height);
        let cand_y = &candidate.planes()[0];
        let (mse, diff_map) = self.eval_region(region, cand_y);
        let n = (self.width * self.height) as f32;
        let gplane = &mut grad_out.planes_mut()[0];
        for y in 0..self.height {
            let crow = cand_y.row_as::<f32>(y).unwrap();
            let grow = gplane.row_as_mut::<f32>(y).unwrap();
            let base = (y * self.width) as usize;
            for x in 0..self.width as usize {
                // d(mse)/dc = 2*(c - r)/N; d(quality)/dc = -2*(c - r)/N
                grow[x] = sign * 2.0 * (crow[x] - self.ref_y[base + x]) / n;
            }
        }
        Ok(GradOutput {
            mse,
            quality: 100.0 - mse,
            include_unordered_primary: self.include_unordered_primary,
            omit_quality: self.omit_quality,
            map_vals: opts.diagnostics().then_some(diff_map),
            map_kind: self.map_kind,
            width: self.width,
            height: self.height,
        })
    }
}

struct NrAcceptedMetric;
impl NoReferenceMetric for NrAcceptedMetric {
    type Output = GradOutput;
    fn id(&self) -> MetricId {
        MetricId::new("nr-accepted", Implementation::new("di-test", "0.1.0", 1))
    }
    fn accepted_input_domains(&self) -> &[InputDomain] {
        ACCEPTED
    }
    fn evaluate_image(&mut self, _: &PixelView<'_>, _: EvalOpts<'_>) -> MetricResult<Self::Output> {
        Ok(GradOutput {
            mse: 0.0,
            quality: 100.0,
            include_unordered_primary: false,
            omit_quality: false,
            map_vals: None,
            map_kind: 0,
            width: 1,
            height: 1,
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
fn accepted_input_domains_forward_through_erased_box_and_paired() {
    let m = DiffMetric::default();
    assert_eq!(m.accepted_input_domains(), ACCEPTED);

    let erased = Erased::new(Erased::new(m));
    assert_eq!(erased.accepted_input_domains(), ACCEPTED);

    let boxed: Box<DynMetric<'_>> = Box::new(erased);
    assert_eq!(boxed.accepted_input_domains(), ACCEPTED);

    let nr = Erased::new(NrAcceptedMetric);
    assert_eq!(nr.accepted_input_domains(), ACCEPTED);
    let nr_boxed: Box<DynNoReferenceMetric<'_>> = Box::new(nr);
    assert_eq!(nr_boxed.accepted_input_domains(), ACCEPTED);

    let paired = PairedNoReference::new(NrAcceptedMetric);
    assert_eq!(paired.accepted_input_domains(), ACCEPTED);
}

#[test]
fn owned_static_erased_prep_survives_factory_drop_and_runs_concurrent_crops() {
    let (w, h) = (8u32, 8u32);
    let ref_y: Vec<f32> = (0..(w * h) as usize).map(|i| i as f32 * 0.01).collect();
    let cand_y: Vec<f32> = ref_y.iter().map(|&v| v + 0.5).collect();
    let fmt = PlaneFormat::new(PlaneRole::Y, SampleType::F32);
    let rplanes = [PlaneView::from_samples(&ref_y, w, h, fmt).unwrap()];
    let cplanes = [PlaneView::from_samples(&cand_y, w, h, fmt).unwrap()];
    let rview = PlanarView::new(w, h, &rplanes)
        .unwrap()
        .with_color(linear_color());
    let cview = PlanarView::new(w, h, &cplanes)
        .unwrap()
        .with_color(linear_color());

    // Build heterogeneous factory collection, prepare 'static Arc handles, and DROP the factories!
    let prepared_arcs: Vec<Arc<dyn DynPlanarWarmCrop + Send + Sync + 'static>> = {
        let mut factories: Vec<Box<dyn DynPreparePlanarCropOwnedSync>> = vec![
            Box::new(Erased::new(DiffMetric::default())),
            Box::new(Erased::new(DiffMetric::default())),
        ];
        factories
            .iter_mut()
            .map(|f| {
                let boxed: Box<dyn DynPlanarWarmCrop + Send + Sync + 'static> = f
                    .prepare_planar_croppable_owned_sync(&rview, EvalOpts::new())
                    .unwrap();
                Arc::from(boxed)
            })
            .collect()
    };

    // Also test DynPreparePlanarOwned directly without crop capability.
    let mut owned_plain: Box<dyn PlanarWarmReference<Output = ErasedEvaluation> + 'static> = {
        let mut factory: Box<dyn DynPreparePlanarOwned> =
            Box::new(Erased::new(DiffMetric::default()));
        factory
            .prepare_planar_owned(&rview, EvalOpts::new())
            .unwrap()
    };
    let full = owned_plain
        .evaluate_planar(&cview, EvalOpts::new())
        .unwrap();
    assert!((full.score("mse").unwrap().value - 0.25).abs() < 1e-6);

    // Concurrent crop preparation across threads on 'static Arc handles after factory drop.
    let regions = [
        PixelRect::new(0, 0, 4, 4),
        PixelRect::new(4, 0, 4, 4),
        PixelRect::new(0, 4, 4, 4),
        PixelRect::new(4, 4, 4, 4),
    ];
    std::thread::scope(|s| {
        for prep in &prepared_arcs {
            for &reg in &regions {
                let p = Arc::clone(prep);
                let rc = rview.crop(reg).unwrap();
                let cc = cview.crop(reg).unwrap();
                s.spawn(move || {
                    let opts = EvalOpts::new().with_max_threads(NonZeroUsize::MIN);
                    let mut crop_eval = p.prepare_planar_crop(reg, &rc, opts).unwrap();
                    let ev = crop_eval.evaluate_planar(&cc, opts).unwrap();
                    assert!((ev.score("mse").unwrap().value - 0.25).abs() < 1e-6);
                });
            }
        }
    });
}

#[test]
fn planar_gradient_validates_buffers_keys_and_polarity_typed_and_erased() {
    let (w, h) = (4u32, 4u32);
    let ref_y: Vec<f32> = vec![0.25; (w * h) as usize];
    let cand_y: Vec<f32> = vec![0.75; (w * h) as usize];
    let fmt = PlaneFormat::new(PlaneRole::Y, SampleType::F32);
    let rplanes = [PlaneView::from_samples(&ref_y, w, h, fmt).unwrap()];
    let cplanes = [PlaneView::from_samples(&cand_y, w, h, fmt).unwrap()];
    let rview = PlanarView::new(w, h, &rplanes)
        .unwrap()
        .with_color(linear_color());
    let cview = PlanarView::new(w, h, &cplanes)
        .unwrap()
        .with_color(linear_color());

    let mut metric = DiffMetric::default();
    let mut prepared = prepare_planar_reference(&mut metric, &rview, EvalOpts::new()).unwrap();
    assert_eq!(prepared.gradient_score_keys(), GRAD_KEYS);

    // 1. Primary score ("mse", lower is better): d(mse)/dc = 2*(0.75 - 0.25)/16 = +0.0625
    let mut grad_buf = vec![0.0f32; (w * h) as usize];
    {
        let gp = [PlaneViewMut::from_samples(&mut grad_buf, w, h, fmt).unwrap()];
        let mut gview = PlanarViewMut::from_array(w, h, gp).unwrap();
        let out = prepared
            .score_with_gradient(&cview, None, &mut gview, EvalOpts::new())
            .unwrap();
        assert!((out.score("mse").unwrap().value - 0.25).abs() < 1e-6);
    }
    assert!(grad_buf.iter().all(|&g| (g - 0.0625).abs() < 1e-6));

    // 2. Named score ("quality", higher is better): d(quality)/dc = -0.0625
    grad_buf.fill(0.0);
    {
        let gp = [PlaneViewMut::from_samples(&mut grad_buf, w, h, fmt).unwrap()];
        let mut gview = PlanarViewMut::from_array(w, h, gp).unwrap();
        let out = prepared
            .score_with_gradient(&cview, Some("quality"), &mut gview, EvalOpts::new())
            .unwrap();
        assert!((out.score("quality").unwrap().value - 99.75).abs() < 1e-6);
    }
    assert!(grad_buf.iter().all(|&g| (g + 0.0625).abs() < 1e-6));

    // 3. Erased 'static DynPreparePlanarGradientOwned survives factory drop!
    let mut erased_grad: Box<DynPlanarGradient<'static>> = {
        let mut factory: Box<dyn DynPreparePlanarGradientOwned> =
            Box::new(Erased::new(DiffMetric::default()));
        factory
            .prepare_planar_gradient_owned(&rview, EvalOpts::new())
            .unwrap()
    };
    assert_eq!(erased_grad.gradient_score_keys(), GRAD_KEYS);
    grad_buf.fill(0.0);
    {
        let gp = [PlaneViewMut::from_samples(&mut grad_buf, w, h, fmt).unwrap()];
        let mut gview = PlanarViewMut::from_array(w, h, gp).unwrap();
        let out = erased_grad
            .evaluate_planar_gradient(&cview, Some("mse"), &mut gview, EvalOpts::new())
            .unwrap();
        assert!((out.score("mse").unwrap().value - 0.25).abs() < 1e-6);
    }
    assert!(grad_buf.iter().all(|&g| (g - 0.0625).abs() < 1e-6));

    // 4. Reject empty key Some("")
    {
        let gp = [PlaneViewMut::from_samples(&mut grad_buf, w, h, fmt).unwrap()];
        let mut gview = PlanarViewMut::from_array(w, h, gp).unwrap();
        let err = prepared
            .score_with_gradient(&cview, Some(""), &mut gview, EvalOpts::new())
            .unwrap_err();
        assert_eq!(err.error().kind(), ErrorKind::InvalidConfig);
    }

    // 5. Reject dimension mismatch on grad_out
    let mut small_grad = vec![0.0f32; 4];
    {
        let gp = [PlaneViewMut::from_samples(&mut small_grad, 2, 2, fmt).unwrap()];
        let mut gview = PlanarViewMut::from_array(2, 2, gp).unwrap();
        let err = prepared
            .score_with_gradient(&cview, None, &mut gview, EvalOpts::new())
            .unwrap_err();
        assert_eq!(err.error().kind(), ErrorKind::DimensionMismatch);
    }

    // 6. Reject plane count mismatch on grad_out
    let mut g0 = vec![0.0f32; (w * h) as usize];
    let mut g1 = vec![0.0f32; (w * h) as usize];
    {
        let gp = [
            PlaneViewMut::from_samples(&mut g0, w, h, fmt).unwrap(),
            PlaneViewMut::from_samples(
                &mut g1,
                w,
                h,
                PlaneFormat::new(PlaneRole::Alpha, SampleType::F32),
            )
            .unwrap(),
        ];
        let mut gview = PlanarViewMut::from_array(w, h, gp).unwrap();
        let err = prepared
            .score_with_gradient(&cview, None, &mut gview, EvalOpts::new())
            .unwrap_err();
        assert_eq!(err.error().kind(), ErrorKind::UnsupportedInput);
    }

    // 7. Reject non-f32 gradient plane
    let mut u8_grad = vec![0u8; (w * h) as usize];
    {
        let gp = [PlaneViewMut::from_samples(
            &mut u8_grad,
            w,
            h,
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        )
        .unwrap()];
        let mut gview = PlanarViewMut::from_array(w, h, gp).unwrap();
        let err = prepared
            .score_with_gradient(&cview, None, &mut gview, EvalOpts::new())
            .unwrap_err();
        assert_eq!(err.error().kind(), ErrorKind::UnsupportedInput);
    }

    // 8. Reject unordered target score
    let mut bad_unord = DiffMetric {
        include_unordered_primary: true,
        ..Default::default()
    };
    let mut bad_prep = prepare_planar_reference(&mut bad_unord, &rview, EvalOpts::new()).unwrap();
    {
        let gp = [PlaneViewMut::from_samples(&mut grad_buf, w, h, fmt).unwrap()];
        let mut gview = PlanarViewMut::from_array(w, h, gp).unwrap();
        let err = bad_prep
            .score_with_gradient(&cview, None, &mut gview, EvalOpts::new())
            .unwrap_err();
        assert_eq!(err.error().kind(), ErrorKind::Internal);
    }

    // 9. Reject missing returned differentiated score key
    let mut bad_omit = DiffMetric {
        omit_quality: true,
        ..Default::default()
    };
    let mut omit_prep = prepare_planar_reference(&mut bad_omit, &rview, EvalOpts::new()).unwrap();
    {
        let gp = [PlaneViewMut::from_samples(&mut grad_buf, w, h, fmt).unwrap()];
        let mut gview = PlanarViewMut::from_array(w, h, gp).unwrap();
        let err = omit_prep
            .score_with_gradient(&cview, Some("quality"), &mut gview, EvalOpts::new())
            .unwrap_err();
        assert_eq!(err.error().kind(), ErrorKind::Internal);
    }
}

#[test]
fn map_view_sample_loss_f64_handles_lower_higher_unordered_and_oob() {
    let (w, h) = (2u32, 2u32);
    let ref_y = vec![0.0f32; 4];
    let cand_y = vec![0.5f32; 4];
    let fmt = PlaneFormat::new(PlaneRole::Y, SampleType::F32);
    let rplanes = [PlaneView::from_samples(&ref_y, w, h, fmt).unwrap()];
    let cplanes = [PlaneView::from_samples(&cand_y, w, h, fmt).unwrap()];
    let rview = PlanarView::new(w, h, &rplanes)
        .unwrap()
        .with_color(linear_color());
    let cview = PlanarView::new(w, h, &cplanes)
        .unwrap()
        .with_color(linear_color());

    // Lower-is-better map (perfect=0.0, value=0.25 -> loss=0.25)
    let mut m_err = DiffMetric {
        map_kind: 0,
        ..Default::default()
    };
    let out_err =
        score_planar(&mut m_err, &rview, &cview, EvalOpts::new().with_all_maps()).unwrap();
    let map_err = out_err.primary_map().unwrap();
    assert!((map_err.sample_loss_f64(0, 0).unwrap() - 0.25).abs() < 1e-6);
    assert_eq!(map_err.sample_loss_f64(2, 0), None);

    // Higher-is-better map (perfect=100.0, value=99.75 -> loss=0.25)
    let mut m_qual = DiffMetric {
        map_kind: 1,
        ..Default::default()
    };
    let out_qual =
        score_planar(&mut m_qual, &rview, &cview, EvalOpts::new().with_all_maps()).unwrap();
    let map_qual = out_qual.primary_map().unwrap();
    assert!((map_qual.sample_loss_f64(1, 1).unwrap() - 0.25).abs() < 1e-6);

    // Unordered map -> None
    let mut m_unord = DiffMetric {
        map_kind: 2,
        ..Default::default()
    };
    let out_unord = score_planar(
        &mut m_unord,
        &rview,
        &cview,
        EvalOpts::new().with_all_maps(),
    )
    .unwrap();
    let map_unord = out_unord.primary_map().unwrap();
    assert_eq!(map_unord.sample_loss_f64(0, 0), None);
}
