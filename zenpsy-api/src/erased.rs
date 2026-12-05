//! Optional erasure at collection boundaries, preserving native results.
use crate::{
    EvalOpts, Evaluation, InputDomain, MapView, Metric, MetricId, MetricResult, NoReferenceMetric,
    PrepareCrop, PrepareReference, PreparedReference, ReferenceMemory, Score, WarmReference,
};
use alloc::boxed::Box;
use core::any::{Any, TypeId};
use zenpixels::{PixelRect, PixelView};

trait NativeEvaluation: crate::eval::EvaluationAccess {
    fn scores(&self) -> Box<dyn Iterator<Item = Score<'_>> + '_>;
    fn maps(&self) -> Box<dyn Iterator<Item = MapView<'_>> + '_>;
    fn as_any(&self) -> &dyn Any;
}
impl<T: Evaluation + 'static> NativeEvaluation for T {
    fn scores(&self) -> Box<dyn Iterator<Item = Score<'_>> + '_> {
        Box::new(Evaluation::scores(self))
    }
    fn maps(&self) -> Box<dyn Iterator<Item = MapView<'_>> + '_> {
        Box::new(Evaluation::maps(self))
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// An owned native assessment with common borrowed score access. The native
/// result is moved into a box; scalar descriptors and diagnostic arrays are not
/// copied. Score iteration uses a short-lived erased iterator allocation.
pub struct ErasedEvaluation {
    inner: Box<dyn NativeEvaluation>,
}
impl ErasedEvaluation {
    /// Erase an assessment. Repeated erasure preserves the original native
    /// downcast target rather than retaining nested erased-result envelopes.
    pub fn new<T: Evaluation + 'static>(native: T) -> Self {
        if TypeId::of::<T>() == TypeId::of::<Self>() {
            let native: Box<dyn Any> = Box::new(native);
            return match native.downcast::<Self>() {
                Ok(native) => *native,
                Err(_) => unreachable!("matching erased result type"),
            };
        }
        Self {
            inner: Box::new(native),
        }
    }
    /// Borrow the original concrete assessment, including any explicitly
    /// requested native diagnostic data. Returns None for a different type.
    pub fn native<T: 'static>(&self) -> Option<&T> {
        self.inner.as_any().downcast_ref()
    }
}
impl Evaluation for ErasedEvaluation {
    fn visit_scores<'a>(&'a self, visitor: &mut dyn FnMut(Score<'a>)) {
        crate::eval::EvaluationAccess::visit_scores(&*self.inner, visitor);
    }
    fn visit_maps<'a>(&'a self, visitor: &mut dyn FnMut(MapView<'a>)) {
        crate::eval::EvaluationAccess::visit_maps(&*self.inner, visitor);
    }
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        self.inner.scores()
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        self.inner.maps()
    }
}

/// A heterogeneous metric object with a common structured result. The lifetime
/// permits a scorer to borrow configuration; only its owned result must be
/// static for native downcasting. Use [`crate::score`] for checked evaluation.
///
/// ```
/// use zenpsy_api::{DynMetric, ErasedEvaluation, EvalOpts, MetricResult, score};
/// use zenpsy_api::zenpixels::PixelView;
/// fn run_all(metrics: &mut [Box<DynMetric<'_>>], r: &PixelView<'_>, d: &PixelView<'_>)
///     -> MetricResult<Vec<ErasedEvaluation>>
/// {
///     metrics.iter_mut().map(|m| score(m, r, d, EvalOpts::new())).collect()
/// }
/// ```
pub type DynMetric<'a> = dyn Metric<Output = ErasedEvaluation> + 'a;

/// Stackable wrapper normalizing only the result type. It forwards identity,
/// actual pixel views and operation controls. Typed callers keep their native
/// result by omitting this wrapper. No Send/Sync bounds are added.
pub struct Erased<M>(M);
impl<M> Erased<M> {
    /// Wrap a typed metric or native prepared reference.
    pub const fn new(inner: M) -> Self {
        Self(inner)
    }
}
impl<M: Metric> Metric for Erased<M>
where
    M::Output: 'static,
{
    type Output = ErasedEvaluation;
    fn id(&self) -> MetricId {
        self.0.id()
    }
    fn headline_score_key(&self) -> Option<&str> {
        self.0.headline_score_key()
    }
    fn primary_map_key(&self) -> Option<&str> {
        self.0.primary_map_key()
    }
    fn preferred_input_domain(&self) -> Option<InputDomain> {
        self.0.preferred_input_domain()
    }
    fn accepted_input_domains(&self) -> &[InputDomain] {
        self.0.accepted_input_domains()
    }
    fn evaluate(
        &mut self,
        r: &PixelView<'_>,
        d: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.0.evaluate(r, d, opts).map(ErasedEvaluation::new)
    }
}
impl<P: WarmReference> WarmReference for Erased<P>
where
    P::Output: 'static,
{
    type Output = ErasedEvaluation;
    fn is_deterministic(&self) -> bool {
        self.0.is_deterministic()
    }
    fn halo_radius_px(&self) -> Option<u32> {
        self.0.halo_radius_px()
    }
    fn evaluate(&mut self, d: &PixelView<'_>, opts: EvalOpts<'_>) -> MetricResult<Self::Output> {
        self.0.evaluate(d, opts).map(ErasedEvaluation::new)
    }
}
impl<P: PrepareCrop> PrepareCrop for Erased<P>
where
    P::Output: 'static,
{
    type CropPrepared<'a>
        = Erased<P::CropPrepared<'a>>
    where
        Self: 'a;
    fn warm_crop_memory(&self, crop_width: u32, crop_height: u32) -> Option<ReferenceMemory> {
        self.0.warm_crop_memory(crop_width, crop_height)
    }
    fn warm_crop(
        &self,
        region: PixelRect,
        crop: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::CropPrepared<'_>> {
        self.0.warm_crop(region, crop, opts).map(Erased::new)
    }
}
impl<M: PrepareReference> PrepareReference for Erased<M>
where
    M::Output: 'static,
{
    type Prepared<'a>
        = Erased<M::Prepared<'a>>
    where
        Self: 'a;
    fn warm_reference_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        self.0.warm_reference_memory(width, height)
    }
    fn warm_reference(
        &mut self,
        r: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared<'_>> {
        self.0.warm_reference(r, opts).map(Erased::new)
    }
}

/// Object-safe optional preparation. Only metrics with native prepared work
/// implement this extension; a cold metric is not given a replay fallback.
pub trait DynPrepareReference: Metric<Output = ErasedEvaluation> {
    /// Optional pre-allocation memory estimate for preparing a `width × height`
    /// packed reference.
    fn prepare_memory(&self, _width: u32, _height: u32) -> Option<ReferenceMemory> {
        None
    }
    /// Prepare checked reference work. Returned objects retain dimensions and
    /// use fresh candidate controls, without retaining the preparation pulse.
    fn prepare(
        &mut self,
        reference: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn WarmReference<Output = ErasedEvaluation> + '_>>;
}
impl<M: PrepareReference> DynPrepareReference for Erased<M>
where
    M::Output: 'static,
{
    fn prepare_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        self.0.warm_reference_memory(width, height)
    }
    fn prepare(
        &mut self,
        r: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn WarmReference<Output = ErasedEvaluation> + '_>> {
        crate::prepare_reference(self, r, opts)
            .map(|p| Box::new(p) as Box<dyn WarmReference<Output = ErasedEvaluation> + '_>)
    }
}

/// Object-safe packed prepared reference supporting concurrent `&self` crop
/// preparation.
pub trait DynWarmCrop: WarmReference<Output = ErasedEvaluation> {
    /// Optional pre-allocation memory estimate for preparing one
    /// `crop_width × crop_height` packed crop.
    fn prepare_packed_crop_memory(
        &self,
        _crop_width: u32,
        _crop_height: u32,
    ) -> Option<ReferenceMemory> {
        None
    }
    /// Prepare a checked crop evaluator for `crop` at `region` within this
    /// prepared reference.
    fn prepare_packed_crop(
        &self,
        region: PixelRect,
        crop: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn WarmReference<Output = ErasedEvaluation> + '_>>;
}
impl<P: PrepareCrop<Output = ErasedEvaluation>> DynWarmCrop for PreparedReference<P> {
    fn prepare_packed_crop_memory(
        &self,
        crop_width: u32,
        crop_height: u32,
    ) -> Option<ReferenceMemory> {
        self.crop_memory(crop_width, crop_height)
    }
    fn prepare_packed_crop(
        &self,
        region: PixelRect,
        crop: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn WarmReference<Output = ErasedEvaluation> + '_>> {
        PreparedReference::prepare_crop(self, region, crop, opts)
            .map(|p| Box::new(p) as Box<dyn WarmReference<Output = ErasedEvaluation> + '_>)
    }
}
/// Object-safe packed preparation yielding a crop-capable prepared reference.
///
/// For outer-parallel loops that store heterogeneous factories and need to
/// share the prepared reference across threads, use [`DynPrepareCropSync`] or
/// erase at the prepared-reference boundary (`Arc<dyn DynWarmCrop + Send + Sync>`).
pub trait DynPrepareCrop: DynPrepareReference {
    /// Prepare checked reference work whose returned object also supports
    /// concurrent `&self` crop preparation.
    fn prepare_croppable(
        &mut self,
        reference: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn DynWarmCrop + '_>>;
}
impl<M: PrepareReference> DynPrepareCrop for Erased<M>
where
    M::Output: 'static,
    for<'a> M::Prepared<'a>: PrepareCrop,
{
    fn prepare_croppable(
        &mut self,
        reference: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn DynWarmCrop + '_>> {
        crate::prepare_reference(self, reference, opts)
            .map(|p| Box::new(p) as Box<dyn DynWarmCrop + '_>)
    }
}
/// Opt-in thread-safe variant of [`DynPrepareCrop`] for outer-parallel
/// heterogeneous factory collections.
///
/// The returned `Box<dyn DynWarmCrop + Send + Sync + '_>` preserves `&mut`
/// full-frame scoring, lock-free `&` crop preparation across scoped threads,
/// and one-line conversion to `Arc<dyn DynWarmCrop + Send + Sync + '_>` via
/// `Arc::from`.
pub trait DynPrepareCropSync: DynPrepareReference {
    /// Prepare checked, `Send + Sync` reference work supporting concurrent
    /// `&self` crop preparation across threads.
    fn prepare_croppable_sync(
        &mut self,
        reference: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn DynWarmCrop + Send + Sync + '_>>;
}
impl<M: PrepareReference> DynPrepareCropSync for Erased<M>
where
    M::Output: 'static,
    for<'a> M::Prepared<'a>: PrepareCrop + Send + Sync,
{
    fn prepare_croppable_sync(
        &mut self,
        reference: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn DynWarmCrop + Send + Sync + '_>> {
        crate::prepare_reference(self, reference, opts)
            .map(|p| Box::new(p) as Box<dyn DynWarmCrop + Send + Sync + '_>)
    }
}

// Forwarding lets boxes participate in generic wrapper stacks without adding
// observation phases, copying pixels or reconstructing native assessments.
impl<M: Metric + ?Sized> Metric for Box<M> {
    type Output = M::Output;
    fn id(&self) -> MetricId {
        (**self).id()
    }
    fn headline_score_key(&self) -> Option<&str> {
        (**self).headline_score_key()
    }
    fn primary_map_key(&self) -> Option<&str> {
        (**self).primary_map_key()
    }
    fn preferred_input_domain(&self) -> Option<InputDomain> {
        (**self).preferred_input_domain()
    }
    fn accepted_input_domains(&self) -> &[InputDomain] {
        (**self).accepted_input_domains()
    }
    fn evaluate(
        &mut self,
        r: &PixelView<'_>,
        d: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        (**self).evaluate(r, d, opts)
    }
}
impl<P: WarmReference + ?Sized> WarmReference for Box<P> {
    type Output = P::Output;
    fn is_deterministic(&self) -> bool {
        (**self).is_deterministic()
    }
    fn halo_radius_px(&self) -> Option<u32> {
        (**self).halo_radius_px()
    }
    fn evaluate(&mut self, d: &PixelView<'_>, opts: EvalOpts<'_>) -> MetricResult<Self::Output> {
        (**self).evaluate(d, opts)
    }
}
impl<P: PrepareCrop + ?Sized> PrepareCrop for Box<P> {
    type CropPrepared<'a>
        = P::CropPrepared<'a>
    where
        Self: 'a;
    fn warm_crop_memory(&self, crop_width: u32, crop_height: u32) -> Option<ReferenceMemory> {
        (**self).warm_crop_memory(crop_width, crop_height)
    }
    fn warm_crop(
        &self,
        region: PixelRect,
        crop: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::CropPrepared<'_>> {
        (**self).warm_crop(region, crop, opts)
    }
}
impl<M: PrepareReference + ?Sized> PrepareReference for Box<M> {
    type Prepared<'a>
        = M::Prepared<'a>
    where
        Self: 'a;
    fn warm_reference_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        (**self).warm_reference_memory(width, height)
    }
    fn warm_reference(
        &mut self,
        r: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared<'_>> {
        (**self).warm_reference(r, opts)
    }
}

/// A heterogeneous one-image metric object. Scorer configuration may be borrowed;
/// the erased owned native assessment must be static for downcasting.
pub type DynNoReferenceMetric<'a> = dyn NoReferenceMetric<Output = ErasedEvaluation> + 'a;
impl<M: NoReferenceMetric> NoReferenceMetric for Erased<M>
where
    M::Output: 'static,
{
    type Output = ErasedEvaluation;
    fn id(&self) -> MetricId {
        self.0.id()
    }
    fn headline_score_key(&self) -> Option<&str> {
        self.0.headline_score_key()
    }
    fn primary_map_key(&self) -> Option<&str> {
        self.0.primary_map_key()
    }
    fn preferred_input_domain(&self) -> Option<InputDomain> {
        self.0.preferred_input_domain()
    }
    fn accepted_input_domains(&self) -> &[InputDomain] {
        self.0.accepted_input_domains()
    }
    fn evaluate_image(
        &mut self,
        image: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.0
            .evaluate_image(image, opts)
            .map(ErasedEvaluation::new)
    }
}
impl<M: NoReferenceMetric + ?Sized> NoReferenceMetric for Box<M> {
    type Output = M::Output;
    fn id(&self) -> MetricId {
        (**self).id()
    }
    fn headline_score_key(&self) -> Option<&str> {
        (**self).headline_score_key()
    }
    fn primary_map_key(&self) -> Option<&str> {
        (**self).primary_map_key()
    }
    fn preferred_input_domain(&self) -> Option<InputDomain> {
        (**self).preferred_input_domain()
    }
    fn accepted_input_domains(&self) -> &[InputDomain] {
        (**self).accepted_input_domains()
    }
    fn evaluate_image(
        &mut self,
        image: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        (**self).evaluate_image(image, opts)
    }
}

impl<M: crate::PlanarMetric> crate::PlanarMetric for Erased<M>
where
    M::Output: 'static,
{
    fn evaluate_planar(
        &mut self,
        r: &zenpixels::PlanarView<'_>,
        d: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.0
            .evaluate_planar(r, d, opts)
            .map(ErasedEvaluation::new)
    }
}
impl<P: crate::PlanarWarmReference> crate::PlanarWarmReference for Erased<P>
where
    P::Output: 'static,
{
    type Output = ErasedEvaluation;
    fn is_planar_deterministic(&self) -> bool {
        self.0.is_planar_deterministic()
    }
    fn planar_halo_radius_px(&self) -> Option<u32> {
        self.0.planar_halo_radius_px()
    }
    fn evaluate_planar(
        &mut self,
        d: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.0.evaluate_planar(d, opts).map(ErasedEvaluation::new)
    }
    fn with_evaluation(
        &mut self,
        d: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(crate::EvaluationRef<'_>),
    ) -> MetricResult<()> {
        self.0.with_evaluation(d, opts, consumer)
    }
}
impl<P: crate::PreparePlanarCrop> crate::PreparePlanarCrop for Erased<P>
where
    P::Output: 'static,
{
    type PlanarCropPrepared<'a>
        = Erased<P::PlanarCropPrepared<'a>>
    where
        Self: 'a;
    fn warm_planar_crop_memory(
        &self,
        crop_width: u32,
        crop_height: u32,
    ) -> Option<ReferenceMemory> {
        self.0.warm_planar_crop_memory(crop_width, crop_height)
    }
    fn warm_planar_crop(
        &self,
        region: PixelRect,
        crop: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarCropPrepared<'_>> {
        self.0.warm_planar_crop(region, crop, opts).map(Erased::new)
    }
}
impl<P: crate::PlanarGradientReference> crate::PlanarGradientReference for Erased<P>
where
    P::Output: 'static,
{
    fn gradient_score_keys(&self) -> &[&str] {
        self.0.gradient_score_keys()
    }
    fn evaluate_planar_gradient(
        &mut self,
        candidate: &zenpixels::PlanarView<'_>,
        score_key: Option<&str>,
        grad_out: &mut zenpixels::PlanarViewMut<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.0
            .evaluate_planar_gradient(candidate, score_key, grad_out, opts)
            .map(ErasedEvaluation::new)
    }
}
impl<M: crate::PreparePlanarReference> crate::PreparePlanarReference for Erased<M>
where
    M::Output: 'static,
{
    type PlanarPrepared = Erased<M::PlanarPrepared>;
    fn warm_planar_reference_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        self.0.warm_planar_reference_memory(width, height)
    }
    fn warm_planar_reference(
        &mut self,
        r: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarPrepared> {
        self.0.warm_planar_reference(r, opts).map(Erased::new)
    }
}
impl<M: crate::PlanarMetric + ?Sized> crate::PlanarMetric for Box<M> {
    fn evaluate_planar(
        &mut self,
        r: &zenpixels::PlanarView<'_>,
        d: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        (**self).evaluate_planar(r, d, opts)
    }
}
impl<P: crate::PlanarWarmReference + ?Sized> crate::PlanarWarmReference for Box<P> {
    type Output = P::Output;
    fn is_planar_deterministic(&self) -> bool {
        (**self).is_planar_deterministic()
    }
    fn planar_halo_radius_px(&self) -> Option<u32> {
        (**self).planar_halo_radius_px()
    }
    fn evaluate_planar(
        &mut self,
        d: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        (**self).evaluate_planar(d, opts)
    }
    fn with_evaluation(
        &mut self,
        d: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(crate::EvaluationRef<'_>),
    ) -> MetricResult<()> {
        (**self).with_evaluation(d, opts, consumer)
    }
}
impl<P: crate::PreparePlanarCrop + ?Sized> crate::PreparePlanarCrop for Box<P> {
    type PlanarCropPrepared<'a>
        = P::PlanarCropPrepared<'a>
    where
        Self: 'a;
    fn warm_planar_crop_memory(
        &self,
        crop_width: u32,
        crop_height: u32,
    ) -> Option<ReferenceMemory> {
        (**self).warm_planar_crop_memory(crop_width, crop_height)
    }
    fn warm_planar_crop(
        &self,
        region: PixelRect,
        crop: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarCropPrepared<'_>> {
        (**self).warm_planar_crop(region, crop, opts)
    }
}
impl<P: crate::PlanarGradientReference + ?Sized> crate::PlanarGradientReference for Box<P> {
    fn gradient_score_keys(&self) -> &[&str] {
        (**self).gradient_score_keys()
    }
    fn evaluate_planar_gradient(
        &mut self,
        candidate: &zenpixels::PlanarView<'_>,
        score_key: Option<&str>,
        grad_out: &mut zenpixels::PlanarViewMut<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        (**self).evaluate_planar_gradient(candidate, score_key, grad_out, opts)
    }
}
impl<M: crate::PreparePlanarReference + ?Sized> crate::PreparePlanarReference for Box<M> {
    type PlanarPrepared = M::PlanarPrepared;
    fn warm_planar_reference_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        (**self).warm_planar_reference_memory(width, height)
    }
    fn warm_planar_reference(
        &mut self,
        r: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::PlanarPrepared> {
        (**self).warm_planar_reference(r, opts)
    }
}

/// Object-safe owned planar preparation for heterogeneous metric collections.
/// The returned object retains checked geometry and interpretation. Native
/// prepared state can still lend its map without boxing an assessment.
pub trait DynPreparePlanarReference: crate::PlanarMetric<Output = ErasedEvaluation> {
    /// Optional pre-allocation memory estimate for preparing a `width × height`
    /// planar reference.
    fn prepare_planar_memory(&self, _width: u32, _height: u32) -> Option<ReferenceMemory> {
        None
    }
    /// Prepare actual owned native work, with fresh per-candidate controls.
    fn prepare_planar(
        &mut self,
        reference: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn crate::PlanarWarmReference<Output = ErasedEvaluation> + '_>>;
}
impl<M: crate::PreparePlanarReference> DynPreparePlanarReference for Erased<M>
where
    M::Output: 'static,
{
    fn prepare_planar_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        self.0.warm_planar_reference_memory(width, height)
    }
    fn prepare_planar(
        &mut self,
        reference: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn crate::PlanarWarmReference<Output = ErasedEvaluation> + '_>> {
        crate::prepare_planar_reference(self, reference, opts)
            .map(|p| Box::new(p) as Box<dyn crate::PlanarWarmReference<Output = ErasedEvaluation>>)
    }
}

/// Object-safe planar prepared reference supporting concurrent `&self` crop
/// preparation.
pub trait DynPlanarWarmCrop: crate::PlanarWarmReference<Output = ErasedEvaluation> {
    /// Optional pre-allocation memory estimate for preparing one
    /// `crop_width × crop_height` planar crop.
    fn prepare_planar_crop_memory(
        &self,
        _crop_width: u32,
        _crop_height: u32,
    ) -> Option<ReferenceMemory> {
        None
    }
    /// Prepare a checked planar crop evaluator for `crop` at `region` within
    /// this prepared reference.
    fn prepare_planar_crop(
        &self,
        region: PixelRect,
        crop: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn crate::PlanarWarmReference<Output = ErasedEvaluation> + '_>>;
}
impl<P: crate::PreparePlanarCrop<Output = ErasedEvaluation>> DynPlanarWarmCrop
    for crate::PreparedPlanarReference<P>
{
    fn prepare_planar_crop_memory(
        &self,
        crop_width: u32,
        crop_height: u32,
    ) -> Option<ReferenceMemory> {
        self.crop_memory(crop_width, crop_height)
    }
    fn prepare_planar_crop(
        &self,
        region: PixelRect,
        crop: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn crate::PlanarWarmReference<Output = ErasedEvaluation> + '_>> {
        crate::PreparedPlanarReference::prepare_crop(self, region, crop, opts).map(|p| {
            Box::new(p) as Box<dyn crate::PlanarWarmReference<Output = ErasedEvaluation> + '_>
        })
    }
}
/// Object-safe planar preparation yielding a crop-capable prepared reference.
///
/// For outer-parallel loops that store heterogeneous factories and need to
/// share the prepared reference across threads, use
/// [`DynPreparePlanarCropSync`] or erase at the prepared-reference boundary
/// (`Arc<dyn DynPlanarWarmCrop + Send + Sync>`).
pub trait DynPreparePlanarCrop: DynPreparePlanarReference {
    /// Prepare actual owned native work whose returned object also supports
    /// concurrent `&self` crop preparation.
    fn prepare_planar_croppable(
        &mut self,
        reference: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn DynPlanarWarmCrop + '_>>;
}
impl<M: crate::PreparePlanarReference> DynPreparePlanarCrop for Erased<M>
where
    M::Output: 'static,
    M::PlanarPrepared: crate::PreparePlanarCrop,
{
    fn prepare_planar_croppable(
        &mut self,
        reference: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn DynPlanarWarmCrop + '_>> {
        crate::prepare_planar_reference(self, reference, opts)
            .map(|p| Box::new(p) as Box<dyn DynPlanarWarmCrop + '_>)
    }
}
/// Opt-in thread-safe variant of [`DynPreparePlanarCrop`] for outer-parallel
/// heterogeneous factory collections.
///
/// The returned `Box<dyn DynPlanarWarmCrop + Send + Sync + '_>` preserves
/// `&mut` full-frame scoring/lending, lock-free `&` crop preparation across
/// scoped threads, and one-line conversion to
/// `Arc<dyn DynPlanarWarmCrop + Send + Sync + '_>` via `Arc::from`.
pub trait DynPreparePlanarCropSync: DynPreparePlanarReference {
    /// Prepare actual owned, `Send + Sync` native work supporting concurrent
    /// `&self` crop preparation across threads.
    fn prepare_planar_croppable_sync(
        &mut self,
        reference: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn DynPlanarWarmCrop + Send + Sync + '_>>;
}
impl<M: crate::PreparePlanarReference> DynPreparePlanarCropSync for Erased<M>
where
    M::Output: 'static,
    M::PlanarPrepared: crate::PreparePlanarCrop + Send + Sync,
{
    fn prepare_planar_croppable_sync(
        &mut self,
        reference: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn DynPlanarWarmCrop + Send + Sync + '_>> {
        crate::prepare_planar_reference(self, reference, opts)
            .map(|p| Box::new(p) as Box<dyn DynPlanarWarmCrop + Send + Sync + '_>)
    }
}

/// Object-safe owned (`'static`) planar preparation for heterogeneous metric
/// factories whose prepared references do not borrow from the factory.
///
/// Unlike [`DynPreparePlanarReference::prepare_planar`], the returned box does
/// not borrow `&mut self`, so callers may drop the factory, store prepared
/// evaluators across sessions, or prepare multiple frames from one factory.
pub trait DynPreparePlanarOwned: DynPreparePlanarReference {
    /// Prepare `'static` owned native planar work with fresh per-candidate controls.
    fn prepare_planar_owned(
        &mut self,
        reference: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn crate::PlanarWarmReference<Output = ErasedEvaluation> + 'static>>;
}
impl<M: crate::PreparePlanarReference> DynPreparePlanarOwned for Erased<M>
where
    M::Output: 'static,
    M::PlanarPrepared: 'static,
{
    fn prepare_planar_owned(
        &mut self,
        reference: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn crate::PlanarWarmReference<Output = ErasedEvaluation> + 'static>>
    {
        crate::prepare_planar_reference(self, reference, opts).map(|p| {
            Box::new(p) as Box<dyn crate::PlanarWarmReference<Output = ErasedEvaluation> + 'static>
        })
    }
}

/// Object-safe owned (`'static`), thread-safe planar preparation yielding a
/// crop-capable prepared reference that outlives its factory.
///
/// The returned `Box<dyn DynPlanarWarmCrop + Send + Sync + 'static>` converts
/// directly into `Arc<dyn DynPlanarWarmCrop + Send + Sync>` via `Arc::from`
/// without keeping the factory borrowed.
pub trait DynPreparePlanarCropOwnedSync: DynPreparePlanarCropSync {
    /// Prepare `'static`, `Send + Sync` native work supporting concurrent
    /// `&self` crop preparation across threads after dropping the factory.
    fn prepare_planar_croppable_owned_sync(
        &mut self,
        reference: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn DynPlanarWarmCrop + Send + Sync + 'static>>;
}
impl<M: crate::PreparePlanarReference> DynPreparePlanarCropOwnedSync for Erased<M>
where
    M::Output: 'static,
    M::PlanarPrepared: crate::PreparePlanarCrop + Send + Sync + 'static,
{
    fn prepare_planar_croppable_owned_sync(
        &mut self,
        reference: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn DynPlanarWarmCrop + Send + Sync + 'static>> {
        crate::prepare_planar_reference(self, reference, opts)
            .map(|p| Box::new(p) as Box<dyn DynPlanarWarmCrop + Send + Sync + 'static>)
    }
}

/// A heterogeneous prepared planar evaluator that also exposes first-order
/// spatial gradients (`∂score / ∂candidate_sample`).
pub type DynPlanarGradient<'a> = dyn crate::PlanarGradientReference<Output = ErasedEvaluation> + 'a;

/// Object-safe owned (`'static`) planar preparation for heterogeneous metric
/// factories whose prepared references support analytical spatial gradients.
pub trait DynPreparePlanarGradientOwned: DynPreparePlanarOwned {
    /// Prepare `'static` owned native planar work supporting both ordinary
    /// scoring/lending and [`crate::PlanarGradientReference::evaluate_planar_gradient`].
    fn prepare_planar_gradient_owned(
        &mut self,
        reference: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<DynPlanarGradient<'static>>>;
}
impl<M: crate::PreparePlanarReference> DynPreparePlanarGradientOwned for Erased<M>
where
    M::Output: 'static,
    M::PlanarPrepared: crate::PlanarGradientReference + 'static,
{
    fn prepare_planar_gradient_owned(
        &mut self,
        reference: &zenpixels::PlanarView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<DynPlanarGradient<'static>>> {
        crate::prepare_planar_reference(self, reference, opts)
            .map(|p| Box::new(p) as Box<DynPlanarGradient<'static>>)
    }
}
