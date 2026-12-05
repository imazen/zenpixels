//! Optional planar ingress and owned preparation with lending comparisons.
use crate::metric::{
    admit_crop_region, admit_geometry, operation, validate_map_views, validate_scores,
};
use crate::{
    Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, Metric, MetricError, MetricResult,
    ReferenceMemory, fail,
};
use alloc::vec::Vec;
use whereat::ResultAtExt as _;
use zenpixels::{
    AlphaMode, BitPacking, ChromaSiting, ColorSpace, PixelRect, PlanarView, PlanarViewMut,
    PlaneFormat, SampleType, SignalRange,
};

/// Optional native planar input. The packed [`Metric`] contract stays usable
/// independently; no implicit conversion or packed replay is supplied.
pub trait PlanarMetric: Metric {
    /// Score complete color-described planes, preserving native output.
    fn evaluate_planar(
        &mut self,
        reference: &PlanarView<'_>,
        candidate: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;
}
/// Reusable native planar work owned independently of its factory scorer.
/// The preparation input and its Pulse are not retained. Configuration borrows
/// already held by the factory may be carried in the concrete prepared type.
pub trait PreparePlanarReference: PlanarMetric {
    /// Actual owned reference work, suitable for storage in an encoder callback.
    type PlanarPrepared: PlanarWarmReference<Output = Self::Output>;
    /// Optional pre-allocation memory estimate for preparing a `width × height`
    /// planar reference, for caller memory budgets.
    fn warm_planar_reference_memory(&self, _width: u32, _height: u32) -> Option<ReferenceMemory> {
        None
    }
    /// Build native reference work. Subsequent calls use fresh controls.
    fn warm_planar_reference(
        &mut self,
        reference: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarPrepared>;
}
/// Prepared native planar scoring. Implementors may override lending to let
/// consumers inspect native scratch before it is recycled, avoiding map export.
/// Workers must join before return. After failure, reuse must succeed correctly
/// or refuse explicitly; stale assessments must never be returned.
///
/// Implementations should honor [`EvalOpts::map_request`] **per evaluation
/// call** rather than baking diagnostic map generation into reference
/// preparation, so iterative encoder loops can run score-only evaluations
/// (`MapRequest::None`, without allocating maps) and request maps only on
/// steering iterations. Cheap secondary scalar aggregations (such as alternate
/// p-norms alongside a headline scalar) should still be populated under
/// `MapRequest::None` so callers can read them via [`Evaluation::score`] or
/// [`EvaluationRef::score`] without requesting a map.
pub trait PlanarWarmReference {
    /// Complete owned native assessment.
    type Output: Evaluation;
    /// Whether repeated evaluations of bit-identical candidate planes return
    /// bit-identical outputs with no call-dependent side effects.
    ///
    /// Defaults to `false` so stateful or non-deterministic backends never opt
    /// into fixed-point early stops implicitly.
    fn is_planar_deterministic(&self) -> bool {
        false
    }
    /// Optional spatial receptive-field radius (in full-resolution input
    /// pixels) around a modified region needed for a cropped evaluation to
    /// match local full-frame deltas.
    ///
    /// Returns `None` when unknown or when the metric has global data-dependent
    /// coupling across the whole frame.
    fn planar_halo_radius_px(&self) -> Option<u32> {
        None
    }
    /// Evaluate a candidate using actual prepared reference work.
    fn evaluate_planar(
        &mut self,
        candidate: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;
    /// Invoke `consumer` exactly once on success, while all borrowed native
    /// arrays remain valid. The default borrows an owned result; an override
    /// can lend scratch directly. A failed operation need not invoke it.
    fn with_evaluation(
        &mut self,
        candidate: &PlanarView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(EvaluationRef<'_>),
    ) -> MetricResult<()> {
        let output = self.evaluate_planar(candidate, opts)?;
        consumer(EvaluationRef::new(&output));
        Ok(())
    }
}
/// Optional crop/region preparation derived from an already-prepared planar
/// full-frame reference.
///
/// Taking `&self` allows outer-parallel callers (such as Rayon AC-group loops)
/// to prepare independent per-thread crop evaluators concurrently when
/// `Self: Sync`, while inheriting full-frame scale or viewing context (such as
/// an auto-selected downscale factor) or borrowing sliced precomputed pyramids.
pub trait PreparePlanarCrop: PlanarWarmReference {
    /// Prepared planar crop evaluator. Implementations that own independent
    /// crop state ignore `'a`; implementations that slice parent precomputed
    /// pyramids may borrow `&'a self`.
    type PlanarCropPrepared<'a>: PlanarWarmReference<Output = Self::Output>
    where
        Self: 'a;
    /// Optional pre-allocation memory estimate for preparing one
    /// `crop_width × crop_height` planar crop (for bounding concurrent crop
    /// workers).
    fn warm_planar_crop_memory(
        &self,
        _crop_width: u32,
        _crop_height: u32,
    ) -> Option<ReferenceMemory> {
        None
    }
    /// Prepare a warm planar evaluator for `crop` located at `region` within
    /// the bound full-frame reference.
    ///
    /// Callers inside an outer parallel loop should pass
    /// `EvalOpts::with_max_threads(NonZeroUsize::MIN)`.
    fn warm_planar_crop(
        &self,
        region: PixelRect,
        crop: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarCropPrepared<'_>>;
}
/// Optional first-order spatial gradient (`∂score / ∂candidate_sample`) in the
/// bound planar candidate domain for adjoint encoder-RDO loops.
///
/// Gradients are written in the differentiated scalar's native sign convention
/// (callers negate for [`Direction::Higher`] metrics to obtain
/// `∂loss / ∂sample`). Each output plane matches the bound candidate's
/// per-plane dimensions and uses single-component [`SampleType::F32`],
/// [`BitPacking::Full`] storage.
pub trait PlanarGradientReference: PlanarWarmReference {
    /// Optional stable scalar keys that support analytical gradients.
    /// An empty slice means callers may differentiate the primary score (`None`)
    /// or probe a named key at call time.
    fn gradient_score_keys(&self) -> &[&str] {
        &[]
    }
    /// Evaluate `candidate` and write `∂score / ∂candidate_sample` into
    /// `grad_out`.
    ///
    /// When `score_key` is `None`, differentiates the metric's primary score;
    /// when `Some(key)`, differentiates that exact named scalar and explicitly
    /// refuses unsupported keys rather than substituting another scalar.
    fn evaluate_planar_gradient(
        &mut self,
        candidate: &PlanarView<'_>,
        score_key: Option<&str>,
        grad_out: &mut PlanarViewMut<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct BoundPlane {
    format: PlaneFormat,
    size: (u32, u32),
    phase: (u8, u8),
}

fn plane_phase(format: PlaneFormat, crop_origin: (u32, u32)) -> (u8, u8) {
    let (hx, vy) = format.subsampling_divisors();
    (
        (crop_origin.0 % u32::from(hx)) as u8,
        (crop_origin.1 % u32::from(vy)) as u8,
    )
}

/// Checked owned planar work, binding image geometry, per-plane extent and
/// subsampling phase, plane interpretation, and color/luminance to preparation.
/// Strides and phase-equivalent crop origins may differ for every candidate.
pub struct PreparedPlanarReference<P> {
    inner: P,
    size: (u32, u32),
    planes: Vec<BoundPlane>,
    chroma_siting: ChromaSiting,
    color: Option<ColorSpace>,
    matrix_coefficients: Option<zenpixels::MatrixCoefficients>,
    range: Option<SignalRange>,
    alpha: Option<AlphaMode>,
}
impl<P: PlanarWarmReference> PreparedPlanarReference<P> {
    /// Dimensions `(width, height)` bound at reference preparation.
    pub const fn size(&self) -> (u32, u32) {
        self.size
    }
    /// Number of planes bound at reference preparation.
    pub fn plane_count(&self) -> usize {
        self.planes.len()
    }
    /// Plane format bound at `index`, if within [`Self::plane_count`].
    pub fn plane_format(&self, index: usize) -> Option<PlaneFormat> {
        self.planes.get(index).map(|p| p.format)
    }
    /// Plane dimensions `(width, height)` bound at `index`, if within [`Self::plane_count`].
    pub fn plane_size(&self, index: usize) -> Option<(u32, u32)> {
        self.planes.get(index).map(|p| p.size)
    }
    /// Chroma sample siting bound at reference preparation.
    pub const fn chroma_siting(&self) -> ChromaSiting {
        self.chroma_siting
    }
    /// Optional colour interpretation bound at reference preparation.
    pub fn color(&self) -> Option<&ColorSpace> {
        self.color.as_ref()
    }
    /// Optional ITU-T H.273 matrix coefficients bound at reference preparation.
    pub const fn matrix_coefficients(&self) -> Option<zenpixels::MatrixCoefficients> {
        self.matrix_coefficients
    }
    /// Effective signal range bound at reference preparation.
    pub const fn range(&self) -> Option<SignalRange> {
        self.range
    }
    /// Effective alpha interpretation bound at reference preparation.
    pub const fn alpha_mode(&self) -> Option<AlphaMode> {
        self.alpha
    }
    /// Whether repeated evaluations of bit-identical candidate planes return
    /// bit-identical outputs with no call-dependent side effects.
    pub fn is_deterministic(&self) -> bool {
        self.inner.is_planar_deterministic()
    }
    /// Optional spatial receptive-field radius (in full-resolution input
    /// pixels) around a modified region.
    pub fn halo_radius_px(&self) -> Option<u32> {
        self.inner.planar_halo_radius_px()
    }
    #[track_caller]
    fn admit_interpretation(
        &self,
        candidate: &PlanarView<'_>,
        message: &'static str,
    ) -> MetricResult<()> {
        let formats_match = candidate.planes().len() == self.planes.len()
            && candidate
                .planes()
                .iter()
                .zip(self.planes.iter())
                .all(|(p, expected)| p.format() == expected.format);
        if !formats_match
            || candidate.chroma_siting() != self.chroma_siting
            || candidate.color() != self.color.as_ref()
            || candidate.matrix_coefficients() != self.matrix_coefficients
            || candidate.effective_range() != self.range
            || candidate.effective_alpha() != self.alpha
        {
            return fail(MetricError::new(ErrorKind::UnsupportedInput).with_message(message));
        }
        Ok(())
    }
    fn admit(&self, candidate: &PlanarView<'_>, opts: EvalOpts<'_>) -> MetricResult<()> {
        admit(candidate, opts)?;
        if (candidate.width(), candidate.height()) != self.size {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        self.admit_interpretation(candidate, "prepared planar interpretation changed")?;
        let extents_match = candidate
            .planes()
            .iter()
            .zip(self.planes.iter())
            .all(|(p, expected)| (p.width(), p.height()) == expected.size);
        if !extents_match {
            return fail(
                MetricError::new(ErrorKind::DimensionMismatch)
                    .with_message("prepared plane extent changed"),
            );
        }
        let origin = candidate.crop_origin();
        let phases_match = candidate
            .planes()
            .iter()
            .zip(self.planes.iter())
            .all(|(p, expected)| plane_phase(p.format(), origin) == expected.phase);
        if !phases_match {
            return fail(
                MetricError::new(ErrorKind::UnsupportedInput)
                    .with_message("prepared planar subsampling phase changed"),
            );
        }
        Ok(())
    }
    /// Produce a checked owned native assessment.
    pub fn score(
        &mut self,
        candidate: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<P::Output> {
        operation(opts, "score prepared planar image", |opts| {
            self.admit(candidate, opts)?;
            let output = self.inner.evaluate_planar(candidate, opts).at()?;
            let view = EvaluationRef::new(&output);
            validate_scores(view)?;
            validate_map_views(view, candidate.width(), candidate.height(), opts)?;
            opts.checkpoint()?;
            Ok(output)
        })
    }
    /// Consume a checked borrowed assessment before native scratch is recycled.
    /// Returned `T` cannot borrow the temporary view. The callback is invoked
    /// once at most; callers commit side effects only after this call succeeds.
    pub fn with_evaluation<T>(
        &mut self,
        candidate: &PlanarView<'_>,
        opts: EvalOpts<'_>,
        consume: impl FnOnce(EvaluationRef<'_>) -> MetricResult<T>,
    ) -> MetricResult<T> {
        operation(opts, "inspect prepared planar image", |opts| {
            self.admit(candidate, opts)?;
            let mut consume = Some(consume);
            let mut output = None;
            let mut repeated = false;
            self.inner
                .with_evaluation(candidate, opts, &mut |view| {
                    let Some(consume) = consume.take() else {
                        repeated = true;
                        return;
                    };
                    output = Some((|| {
                        validate_scores(view)?;
                        validate_map_views(view, candidate.width(), candidate.height(), opts)?;
                        opts.checkpoint()?;
                        consume(view)
                    })());
                })
                .at()?;
            if repeated {
                return fail(
                    MetricError::new(ErrorKind::Internal).with_message("lending callback repeated"),
                );
            }
            let output = output.ok_or_else(|| {
                whereat::at(
                    MetricError::new(ErrorKind::Internal).with_message("lending callback omitted"),
                )
            })??;
            opts.checkpoint()?;
            Ok(output)
        })
    }
}
fn admit(image: &PlanarView<'_>, opts: EvalOpts<'_>) -> MetricResult<()> {
    admit_geometry(image.width(), image.height(), opts)
}
/// Checked native planar pair scoring. Color/encoding support is decided by
/// the metric, which must refuse unsupported interpretation explicitly.
pub fn score_planar<M: PlanarMetric + ?Sized>(
    metric: &mut M,
    reference: &PlanarView<'_>,
    candidate: &PlanarView<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<M::Output> {
    operation(opts, "score planar image pair", |opts| {
        admit(reference, opts)?;
        admit(candidate, opts)?;
        if (reference.width(), reference.height()) != (candidate.width(), candidate.height()) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let output = metric.evaluate_planar(reference, candidate, opts).at()?;
        let view = EvaluationRef::new(&output);
        validate_scores(view)?;
        validate_map_views(view, candidate.width(), candidate.height(), opts)?;
        opts.checkpoint()?;
        Ok(output)
    })
}
fn bind_planar<P>(inner: P, reference: &PlanarView<'_>) -> PreparedPlanarReference<P> {
    let origin = reference.crop_origin();
    let planes = reference
        .planes()
        .iter()
        .map(|p| BoundPlane {
            format: p.format(),
            size: (p.width(), p.height()),
            phase: plane_phase(p.format(), origin),
        })
        .collect();
    PreparedPlanarReference {
        inner,
        size: (reference.width(), reference.height()),
        planes,
        chroma_siting: reference.chroma_siting(),
        color: reference.color().cloned(),
        matrix_coefficients: reference.matrix_coefficients(),
        range: reference.effective_range(),
        alpha: reference.effective_alpha(),
    }
}
impl<P: PreparePlanarCrop> PreparedPlanarReference<P> {
    /// Optional pre-allocation memory estimate for preparing one
    /// `crop_width × crop_height` planar crop.
    pub fn crop_memory(&self, crop_width: u32, crop_height: u32) -> Option<ReferenceMemory> {
        self.inner.warm_planar_crop_memory(crop_width, crop_height)
    }
    /// Prepare a checked planar crop evaluator for `crop` located at `region`
    /// within this prepared reference.
    ///
    /// Validates `region` fits inside [`Self::size`], matches
    /// `(crop.width(), crop.height())`, matches this reference's bound plane
    /// formats, chroma siting, colour, matrix, range, and alpha, and matches
    /// the expected subsampling phase `(parent_phase + region_origin) mod (hx, vy)`.
    #[track_caller]
    pub fn prepare_crop(
        &self,
        region: PixelRect,
        crop: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<PreparedPlanarReference<P::PlanarCropPrepared<'_>>> {
        operation(opts, "prepare planar image crop reference", |opts| {
            admit_crop_region(self.size, region, crop.width(), crop.height(), opts)?;
            self.admit_interpretation(crop, "prepared planar crop interpretation changed")?;
            let crop_origin = crop.crop_origin();
            let phases_match = crop
                .planes()
                .iter()
                .zip(self.planes.iter())
                .all(|(p, expected)| {
                    let (hx, vy) = p.format().subsampling_divisors();
                    let expected_phase = (
                        ((u64::from(expected.phase.0) + u64::from(region.x)) % u64::from(hx)) as u8,
                        ((u64::from(expected.phase.1) + u64::from(region.y)) % u64::from(vy)) as u8,
                    );
                    plane_phase(p.format(), crop_origin) == expected_phase
                });
            if !phases_match {
                return fail(
                    MetricError::new(ErrorKind::UnsupportedInput)
                        .with_message("prepared planar crop subsampling phase mismatch"),
                );
            }
            let inner = self.inner.warm_planar_crop(region, crop, opts).at()?;
            opts.checkpoint()?;
            Ok(bind_planar(inner, crop))
        })
    }
}
impl<P: PlanarGradientReference> PreparedPlanarReference<P> {
    /// Stable scalar keys that support analytical gradients on this prepared
    /// reference.
    pub fn gradient_score_keys(&self) -> &[&str] {
        self.inner.gradient_score_keys()
    }
    #[track_caller]
    fn admit_gradient_buffer(&self, grad_out: &PlanarViewMut<'_>) -> MetricResult<()> {
        if (grad_out.width(), grad_out.height()) != self.size {
            return fail(
                MetricError::new(ErrorKind::DimensionMismatch)
                    .with_message("gradient frame dimensions mismatch"),
            );
        }
        if grad_out.planes().len() != self.planes.len() {
            return fail(
                MetricError::new(ErrorKind::UnsupportedInput)
                    .with_message("gradient plane count mismatch"),
            );
        }
        for (gp, expected) in grad_out.planes().iter().zip(self.planes.iter()) {
            if (gp.width(), gp.height()) != expected.size {
                return fail(
                    MetricError::new(ErrorKind::DimensionMismatch)
                        .with_message("gradient plane dimensions mismatch"),
                );
            }
            let fmt = gp.format();
            if fmt.components() != 1
                || fmt.packing() != BitPacking::Full
                || fmt.sample() != SampleType::F32
            {
                return fail(
                    MetricError::new(ErrorKind::UnsupportedInput)
                        .with_message("gradient planes must be single-component f32"),
                );
            }
        }
        Ok(())
    }
    /// Evaluate `candidate`, write `∂score / ∂candidate_sample` into
    /// `grad_out`, and return the validated native assessment.
    #[track_caller]
    pub fn score_with_gradient(
        &mut self,
        candidate: &PlanarView<'_>,
        score_key: Option<&str>,
        grad_out: &mut PlanarViewMut<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<P::Output> {
        operation(opts, "score prepared planar image with gradient", |opts| {
            if matches!(score_key, Some("")) {
                return fail(
                    MetricError::new(ErrorKind::InvalidConfig)
                        .with_message("empty gradient score key"),
                );
            }
            self.admit(candidate, opts)?;
            self.admit_gradient_buffer(grad_out)?;
            let output = self
                .inner
                .evaluate_planar_gradient(candidate, score_key, grad_out, opts)
                .at()?;
            let view = EvaluationRef::new(&output);
            validate_scores(view)?;
            validate_map_views(view, candidate.width(), candidate.height(), opts)?;
            let target = match score_key {
                Some(key) => view.score(key).ok_or_else(|| {
                    whereat::at(
                        MetricError::new(ErrorKind::Internal)
                            .with_message("differentiated score key was not returned"),
                    )
                })?,
                None => view.primary_score().ok_or_else(|| {
                    whereat::at(
                        MetricError::new(ErrorKind::Internal)
                            .with_message("primary score was not returned"),
                    )
                })?,
            };
            if matches!(target.spec.direction(), Direction::Unordered) {
                return fail(
                    MetricError::new(ErrorKind::Internal)
                        .with_message("differentiated score is unordered"),
                );
            }
            opts.checkpoint()?;
            Ok(output)
        })
    }
}
/// Prepare owned planar work, binding candidate interpretation and geometry.
pub fn prepare_planar_reference<M: PreparePlanarReference + ?Sized>(
    metric: &mut M,
    reference: &PlanarView<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<PreparedPlanarReference<M::PlanarPrepared>> {
    operation(opts, "prepare planar image reference", |opts| {
        admit(reference, opts)?;
        let inner = metric.warm_planar_reference(reference, opts).at()?;
        opts.checkpoint()?;
        Ok(bind_planar(inner, reference))
    })
}

impl<P: PlanarWarmReference> PlanarWarmReference for PreparedPlanarReference<P> {
    type Output = P::Output;
    fn is_planar_deterministic(&self) -> bool {
        self.inner.is_planar_deterministic()
    }
    fn planar_halo_radius_px(&self) -> Option<u32> {
        self.inner.planar_halo_radius_px()
    }
    fn evaluate_planar(
        &mut self,
        candidate: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.score(candidate, opts)
    }
    fn with_evaluation(
        &mut self,
        candidate: &PlanarView<'_>,
        opts: EvalOpts<'_>,
        consume: &mut dyn FnMut(EvaluationRef<'_>),
    ) -> MetricResult<()> {
        PreparedPlanarReference::with_evaluation(self, candidate, opts, |view| {
            consume(view);
            Ok(())
        })
    }
}
impl<P: PreparePlanarCrop> PreparePlanarCrop for PreparedPlanarReference<P> {
    type PlanarCropPrepared<'a>
        = PreparedPlanarReference<P::PlanarCropPrepared<'a>>
    where
        Self: 'a;
    fn warm_planar_crop_memory(
        &self,
        crop_width: u32,
        crop_height: u32,
    ) -> Option<ReferenceMemory> {
        self.crop_memory(crop_width, crop_height)
    }
    fn warm_planar_crop(
        &self,
        region: PixelRect,
        crop: &PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarCropPrepared<'_>> {
        PreparedPlanarReference::prepare_crop(self, region, crop, opts)
    }
}
impl<P: PlanarGradientReference> PlanarGradientReference for PreparedPlanarReference<P> {
    fn gradient_score_keys(&self) -> &[&str] {
        PreparedPlanarReference::gradient_score_keys(self)
    }
    fn evaluate_planar_gradient(
        &mut self,
        candidate: &PlanarView<'_>,
        score_key: Option<&str>,
        grad_out: &mut PlanarViewMut<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.score_with_gradient(candidate, score_key, grad_out, opts)
    }
}
