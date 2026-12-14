//! Type erasure for storing different metric types behind `dyn` trait objects.
//!
//! Wrap any concrete metric with [`Erased::new`] to coerce it into
//! [`DynMetric`], [`DynNoReferenceMetric`], or [`DynPrepareReference`]. Opt into
//! extra capabilities only when needed using [`.enable_sync()`](Erased::enable_sync),
//! [`.enable_region()`](Erased::enable_region), and
//! [`.enable_patch()`](Erased::enable_patch).
use crate::*;
use alloc::boxed::Box;
use core::{
    any::{Any, TypeId},
    marker::PhantomData,
};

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

/// Type-erased [`Evaluation`] returned by [`Erased`] metrics and `dyn` trait
/// objects.
///
/// Implements [`Evaluation`] so you can read scores and maps normally, and
/// preserves the concrete output type so callers can still downcast via
/// [`Self::native`] when needed.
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

/// Trait object for any full-reference metric whose output is erased to
/// [`ErasedEvaluation`]. Wrap concrete metrics with [`Erased::new`] and call
/// [`score`].
pub type DynMetric<'a> = dyn Metric<Output = ErasedEvaluation> + 'a;
/// Trait object for any single-image (no-reference) metric. Wrap concrete
/// metrics with [`Erased::new`] and call [`score_image`].
pub type DynNoReferenceMetric<'a> = dyn NoReferenceMetric<Output = ErasedEvaluation> + 'a;
/// Trait object for an incremental full-frame [`PatchSession`].
pub type DynPatchSession<'a> = dyn PatchSession<Output = ErasedEvaluation> + 'a;

/// Trait object for a metric that supports [`PrepareReference`].
///
/// Create one with `Erased::new(metric)` (plus `.enable_sync()`,
/// `.enable_region()`, or `.enable_patch()` if you need those capabilities
/// behind `dyn`). Query what was enabled at runtime via
/// `supports_sync_prepare()`, `supports_regions()`, and
/// `supports_patch_sessions()`.
pub trait DynPrepareReference: Metric<Output = ErasedEvaluation> {
    /// Whether [`Self::warm_reference_erased_sync`] is enabled on this factory.
    fn supports_sync_prepare(&self) -> bool {
        false
    }
    /// Whether prepared references produced by this factory expose parent-cache
    /// regions via [`DynWarmReference::warm_region_erased`].
    fn supports_regions(&self) -> bool {
        false
    }
    /// Whether prepared references produced by this factory expose incremental
    /// patch sessions via [`DynWarmReference::warm_patch_session_erased`].
    fn supports_patch_sessions(&self) -> bool {
        false
    }
    /// Full retained-reference/candidate-scratch estimate, or unknown.
    fn reference_memory_erased(&self, width: u32, height: u32) -> Option<ReferenceMemory>;
    /// Pre-allocation resource plan for preparing a reference behind `dyn`.
    fn plan_prepare_erased(&self, _query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        Ok(ResourcePlan::unknown(OperationKind::PrepareReference))
    }
    /// Prepare an owned cache that outlives the factory and input.
    fn warm_reference_erased(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn DynWarmReference>>;
    /// Available only after explicit sync selection and when the actual native
    /// prepared type is Send + Sync. Factory thread safety alone is insufficient.
    fn warm_reference_erased_sync(
        &self,
        _reference: &FrameView<'_>,
        _opts: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<dyn DynWarmReference + Send + Sync>>> {
        None
    }
}

/// Erased candidate evaluator with optional borrowed parent-cache regions and
/// optional incremental full-frame patch sessions.
pub trait DynWarmReference: WarmReference<Output = ErasedEvaluation> {
    /// Whether [`Self::warm_region_erased`] is enabled on this reference.
    fn supports_regions(&self) -> bool {
        false
    }
    /// Whether [`Self::warm_patch_session_erased`] is enabled on this reference.
    fn supports_patch_sessions(&self) -> bool {
        false
    }
    /// Region memory estimate, or unknown/unsupported.
    fn region_memory(&self, _width: u32, _height: u32) -> Option<ReferenceMemory> {
        None
    }
    /// Pre-allocation resource plan for preparing a region behind `dyn`.
    /// Returns `None` when region support was not enabled on this wrapper.
    fn plan_region_erased(
        &self,
        _region: zenpixels::PixelRect,
        _query: &ResourceQuery<'_>,
    ) -> Option<MetricResult<ResourcePlan>> {
        None
    }
    /// Borrow a checked native parent-cache slice; `None` means the capability
    /// was not selected. Invalid requests return `Some(Err(..))` when supported.
    fn warm_region_erased<'a>(
        &'a self,
        _region: zenpixels::PixelRect,
        _opts: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<dyn DynWarmReference + 'a>>> {
        None
    }
    /// Incremental patch-session memory estimate, or unknown/unsupported.
    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        None
    }
    /// Advisory spatial influence radius around a modified patch, if known.
    fn patch_halo_pixels(&self) -> Option<u32> {
        None
    }
    /// Pre-allocation resource plan for initializing a patch session behind
    /// `dyn`. Returns `None` when patch-session support was not enabled.
    fn plan_patch_session_erased(
        &self,
        _query: &ResourceQuery<'_>,
    ) -> Option<MetricResult<ResourcePlan>> {
        None
    }
    /// Start a checked incremental patch session borrowing this reference;
    /// `None` means the capability was not selected. Invalid requests return
    /// `Some(Err(..))` when supported.
    fn warm_patch_session_erased<'a>(
        &'a self,
        _baseline: &FrameView<'_>,
        _opts: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<DynPatchSession<'a>>>> {
        None
    }
}

/// Internal capability state; use the [`Erased`] builders.
#[doc(hidden)]
pub struct Disabled;
/// Internal capability state; use the [`Erased`] builders.
#[doc(hidden)]
pub struct Enabled;
/// Internal capability tuple; use the [`Erased`] builders.
#[doc(hidden)]
pub struct Caps<S = Disabled, R = Disabled, P = Disabled>(PhantomData<(S, R, P)>);

/// Wrapper that erases a concrete metric's `Output` type to
/// [`ErasedEvaluation`] so heterogeneous metrics can live in the same `Vec` or
/// behind `Box<dyn ...>`.
///
/// Start with [`Erased::new(metric)`](Self::new), then optionally chain
/// [`Self::enable_sync`], [`Self::enable_region`], and [`Self::enable_patch`]
/// in any order before coercing to `dyn DynPrepareReference`.
pub struct Erased<M, C = Caps> {
    inner: M,
    caps: PhantomData<C>,
}
impl<M> Erased<M> {
    /// Wrap a typed metric/cache without imposing Send/Sync, region, or patch
    /// capabilities.
    pub const fn new(inner: M) -> Self {
        Self {
            inner,
            caps: PhantomData,
        }
    }
}
impl<M, S, R, P> Erased<M, Caps<S, R, P>> {
    /// Enable sync factory output. Object conversion requires the prepared
    /// native type itself to be Send + Sync; other selected flags are retained.
    ///
    /// A thread-safe factory with a non-Send prepared cache cannot expose sync output:
    /// ```compile_fail,E0277
    /// use zenpsy_api::*;
    /// struct Output;
    /// impl Evaluation for Output {
    ///     fn scores(&self) -> impl Iterator<Item=Score<'_>> { core::iter::empty() }
    /// }
    /// struct Factory;
    /// struct Cache(std::rc::Rc<()>);
    /// impl Metric for Factory {
    ///     type Output=Output;
    ///     fn id(&self)->MetricId { MetricId::new("control",implementation!(1)) }
    ///     fn evaluate(&mut self,_:&FrameView<'_>,_:&FrameView<'_>,_:EvalOpts<'_>)->MetricResult<Output> { Ok(Output) }
    /// }
    /// impl WarmReference for Cache {
    ///     type Output=Output;
    ///     fn evaluate(&mut self,_:&FrameView<'_>,_:EvalOpts<'_>)->MetricResult<Output> { Ok(Output) }
    /// }
    /// impl PrepareReference for Factory {
    ///     type Prepared=Cache;
    ///     fn warm_reference(&self,_:&FrameView<'_>,_:EvalOpts<'_>)->MetricResult<Cache> { Ok(Cache(std::rc::Rc::new(()))) }
    /// }
    /// let _: Box<dyn DynPrepareReference> = Box::new(Erased::new(Factory).enable_sync());
    /// ```
    pub fn enable_sync(self) -> Erased<M, Caps<Enabled, R, P>> {
        Erased {
            inner: self.inner,
            caps: PhantomData,
        }
    }
    /// Enable actual parent-cache regions. Object conversion requires native
    /// [`PrepareRegion`] support; other selected flags are retained.
    pub fn enable_region(self) -> Erased<M, Caps<S, Enabled, P>> {
        Erased {
            inner: self.inner,
            caps: PhantomData,
        }
    }
    /// Enable incremental full-frame patch sessions. Object conversion requires
    /// native [`PreparePatchSession`] support; other selected flags are retained.
    ///
    /// A metric without [`PreparePatchSession`] cannot enable patch sessions:
    /// ```compile_fail,E0277
    /// use zenpsy_api::*;
    /// struct Output;
    /// impl Evaluation for Output {
    ///     fn scores(&self) -> impl Iterator<Item=Score<'_>> { core::iter::empty() }
    /// }
    /// struct Factory;
    /// struct Cache;
    /// impl Metric for Factory {
    ///     type Output=Output;
    ///     fn id(&self)->MetricId { MetricId::new("control",implementation!(1)) }
    ///     fn evaluate(&mut self,_:&FrameView<'_>,_:&FrameView<'_>,_:EvalOpts<'_>)->MetricResult<Output> { Ok(Output) }
    /// }
    /// impl WarmReference for Cache {
    ///     type Output=Output;
    ///     fn evaluate(&mut self,_:&FrameView<'_>,_:EvalOpts<'_>)->MetricResult<Output> { Ok(Output) }
    /// }
    /// impl PrepareReference for Factory {
    ///     type Prepared=Cache;
    ///     fn warm_reference(&self,_:&FrameView<'_>,_:EvalOpts<'_>)->MetricResult<Cache> { Ok(Cache) }
    /// }
    /// let _: Box<dyn DynPrepareReference> = Box::new(Erased::new(Factory).enable_patch());
    /// ```
    pub fn enable_patch(self) -> Erased<M, Caps<S, R, Enabled>> {
        Erased {
            inner: self.inner,
            caps: PhantomData,
        }
    }
}

impl<M: Metric, C> Metric for Erased<M, C>
where
    M::Output: 'static,
{
    type Output = ErasedEvaluation;
    fn id(&self) -> MetricId {
        self.inner.id()
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        self.inner.score_specs()
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        self.inner.map_specs()
    }
    fn primary_map_key(&self) -> Option<&str> {
        self.inner.primary_map_key()
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        self.inner.min_size()
    }
    fn is_symmetric(&self) -> bool {
        self.inner.is_symmetric()
    }
    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        self.inner.plan_resources(query)
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        d: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.inner.evaluate(r, d, o).map(ErasedEvaluation::new)
    }
}
impl<P: WarmReference, C> WarmReference for Erased<P, C>
where
    P::Output: 'static,
{
    type Output = ErasedEvaluation;
    fn score_specs(&self) -> &[ScoreSpec] {
        self.inner.score_specs()
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        self.inner.map_specs()
    }
    fn is_deterministic(&self) -> bool {
        self.inner.is_deterministic()
    }
    fn release_scratch(&mut self) {
        self.inner.release_scratch()
    }
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        self.inner.plan_eval(query)
    }
    fn evaluate(&mut self, d: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        self.inner.evaluate(d, o).map(ErasedEvaluation::new)
    }
    fn with_evaluation(
        &mut self,
        d: &FrameView<'_>,
        o: EvalOpts<'_>,
        c: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.inner.with_evaluation(d, o, c)
    }
    fn evaluate_shared(&self, d: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        self.inner.evaluate_shared(d, o).map(ErasedEvaluation::new)
    }
    fn with_evaluation_shared(
        &self,
        d: &FrameView<'_>,
        o: EvalOpts<'_>,
        c: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.inner.with_evaluation_shared(d, o, c)
    }
}
impl<S: PatchSession, C> PatchSession for Erased<S, C>
where
    S::Output: 'static,
{
    type Output = ErasedEvaluation;
    fn is_deterministic(&self) -> bool {
        self.inner.is_deterministic()
    }
    fn release_scratch(&mut self) {
        self.inner.release_scratch()
    }
    fn plan_patch(
        &self,
        region: zenpixels::PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        self.inner.plan_patch(region, query)
    }
    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.inner.with_current(consumer)
    }
    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.inner
            .reset_candidate(baseline, opts)
            .map(ErasedEvaluation::new)
    }
    fn probe_patch(
        &mut self,
        region: zenpixels::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.inner
            .probe_patch(region, patch, opts)
            .map(ErasedEvaluation::new)
    }
    fn with_probe_patch(
        &mut self,
        region: zenpixels::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.inner.with_probe_patch(region, patch, opts, consumer)
    }
    fn apply_patch(
        &mut self,
        region: zenpixels::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.inner
            .apply_patch(region, patch, opts)
            .map(ErasedEvaluation::new)
    }
    fn with_apply_patch(
        &mut self,
        region: zenpixels::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.inner.with_apply_patch(region, patch, opts, consumer)
    }
    fn try_patch(
        &mut self,
        region: zenpixels::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        self.inner.try_patch(region, patch, opts, decide)
    }
}
impl<M: PrepareReference, C: 'static> PrepareReference for Erased<M, C>
where
    M::Output: 'static,
{
    type Prepared = Erased<M::Prepared, C>;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        self.inner.reference_memory(w, h)
    }
    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        self.inner.plan_prepare(query)
    }
    fn warm_reference(&self, r: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Prepared> {
        self.inner.warm_reference(r, o).map(|inner| Erased {
            inner,
            caps: PhantomData,
        })
    }
}
impl<P: PrepareRegion, C> PrepareRegion for Erased<P, C>
where
    P::Output: 'static,
{
    type Region<'a>
        = Erased<P::Region<'a>>
    where
        Self: 'a;
    fn region_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        self.inner.region_memory(w, h)
    }
    fn plan_region(
        &self,
        region: zenpixels::PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        self.inner.plan_region(region, query)
    }
    fn warm_region<'a>(
        &'a self,
        r: zenpixels::PixelRect,
        o: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        self.inner.warm_region(r, o).map(Erased::new)
    }
}
impl<P: PreparePatchSession, C> PreparePatchSession for Erased<P, C>
where
    P::Output: 'static,
{
    type Session<'a>
        = Erased<P::Session<'a>>
    where
        Self: 'a;
    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        self.inner.patch_session_memory()
    }
    fn patch_halo_pixels(&self) -> Option<u32> {
        self.inner.patch_halo_pixels()
    }
    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        self.inner.plan_patch_session(query)
    }
    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        self.inner
            .warm_patch_session(baseline, opts)
            .map(Erased::new)
    }
}

#[diagnostic::on_unimplemented(
    message = "cannot enable erased region support for `{P}` because it does not implement `PrepareRegion`",
    label = "implement `PrepareRegion` on `{P}` before calling `.enable_regions()`"
)]
trait Regions<P: WarmReference> {
    const SUPPORTED: bool = false;
    fn memory(_p: &P, _w: u32, _h: u32) -> Option<ReferenceMemory> {
        None
    }
    fn plan(
        _p: &P,
        _r: zenpixels::PixelRect,
        _q: &ResourceQuery<'_>,
    ) -> Option<MetricResult<ResourcePlan>> {
        None
    }
    fn region<'a>(
        _p: &'a P,
        _r: zenpixels::PixelRect,
        _o: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<dyn DynWarmReference + 'a>>> {
        None
    }
}
impl<P: WarmReference> Regions<P> for Disabled {}
impl<P: PrepareRegion> Regions<P> for Enabled
where
    P::Output: 'static,
{
    const SUPPORTED: bool = true;
    fn memory(p: &P, w: u32, h: u32) -> Option<ReferenceMemory> {
        p.region_memory(w, h)
    }
    fn plan(
        p: &P,
        r: zenpixels::PixelRect,
        q: &ResourceQuery<'_>,
    ) -> Option<MetricResult<ResourcePlan>> {
        Some(p.plan_region(r, q))
    }
    fn region<'a>(
        p: &'a P,
        r: zenpixels::PixelRect,
        o: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<dyn DynWarmReference + 'a>>> {
        Some(
            p.warm_region(r, o)
                .map(|v| Box::new(Erased::new(v)) as Box<dyn DynWarmReference + 'a>),
        )
    }
}

#[diagnostic::on_unimplemented(
    message = "cannot enable erased patch sessions for `{P}` because it does not implement `PreparePatchSession`",
    label = "implement `PreparePatchSession` on `{P}` before calling `.enable_patch()`"
)]
trait PatchSessions<P: WarmReference> {
    const SUPPORTED: bool = false;
    fn memory(_p: &P) -> Option<ReferenceMemory> {
        None
    }
    fn halo(_p: &P) -> Option<u32> {
        None
    }
    fn plan(_p: &P, _q: &ResourceQuery<'_>) -> Option<MetricResult<ResourcePlan>> {
        None
    }
    fn session<'a>(
        _p: &'a P,
        _baseline: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<DynPatchSession<'a>>>> {
        None
    }
}
impl<P: WarmReference> PatchSessions<P> for Disabled {}
impl<P: PreparePatchSession> PatchSessions<P> for Enabled
where
    P::Output: 'static,
{
    const SUPPORTED: bool = true;
    fn memory(p: &P) -> Option<ReferenceMemory> {
        p.patch_session_memory()
    }
    fn halo(p: &P) -> Option<u32> {
        p.patch_halo_pixels()
    }
    fn plan(p: &P, q: &ResourceQuery<'_>) -> Option<MetricResult<ResourcePlan>> {
        Some(p.plan_patch_session(q))
    }
    fn session<'a>(
        p: &'a P,
        baseline: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<DynPatchSession<'a>>>> {
        Some(
            p.warm_patch_session(baseline, o)
                .map(|v| Box::new(Erased::new(v)) as Box<DynPatchSession<'a>>),
        )
    }
}

impl<P: WarmReference, S, R: Regions<P>, K: PatchSessions<P>> DynWarmReference
    for Erased<P, Caps<S, R, K>>
where
    P::Output: 'static,
{
    fn supports_regions(&self) -> bool {
        R::SUPPORTED
    }
    fn supports_patch_sessions(&self) -> bool {
        K::SUPPORTED
    }
    fn region_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        R::memory(&self.inner, w, h)
    }
    fn plan_region_erased(
        &self,
        r: zenpixels::PixelRect,
        q: &ResourceQuery<'_>,
    ) -> Option<MetricResult<ResourcePlan>> {
        R::plan(&self.inner, r, q)
    }
    fn warm_region_erased<'a>(
        &'a self,
        r: zenpixels::PixelRect,
        o: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<dyn DynWarmReference + 'a>>> {
        R::region(&self.inner, r, o)
    }
    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        K::memory(&self.inner)
    }
    fn patch_halo_pixels(&self) -> Option<u32> {
        K::halo(&self.inner)
    }
    fn plan_patch_session_erased(
        &self,
        q: &ResourceQuery<'_>,
    ) -> Option<MetricResult<ResourcePlan>> {
        K::plan(&self.inner, q)
    }
    fn warm_patch_session_erased<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<DynPatchSession<'a>>>> {
        K::session(&self.inner, baseline, o)
    }
}

#[diagnostic::on_unimplemented(
    message = "cannot enable sync erased preparation for `{M}` because its prepared reference is not `Send + Sync`",
    label = "ensure `<{M} as PrepareReference>::Prepared: Send + Sync` before calling `.enable_sync()`"
)]
trait SyncFactory<M: PrepareReference, R, K> {
    const SUPPORTED: bool = false;
    fn prepare(
        _m: &M,
        _r: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<dyn DynWarmReference + Send + Sync>>> {
        None
    }
}
impl<M: PrepareReference, R, K> SyncFactory<M, R, K> for Disabled {}
impl<
    M: PrepareReference,
    R: Regions<PreparedReference<M::Prepared>> + Send + Sync + 'static,
    K: PatchSessions<PreparedReference<M::Prepared>> + Send + Sync + 'static,
> SyncFactory<M, R, K> for Enabled
where
    M::Output: 'static,
    M::Prepared: Send + Sync,
{
    const SUPPORTED: bool = true;
    fn prepare(
        m: &M,
        r: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<dyn DynWarmReference + Send + Sync>>> {
        Some(prepare_reference(m, r, o).map(|inner| {
            Box::new(Erased::<_, Caps<Enabled, R, K>> {
                inner,
                caps: PhantomData,
            }) as Box<dyn DynWarmReference + Send + Sync>
        }))
    }
}

impl<
    M: PrepareReference,
    S: SyncFactory<M, R, K>,
    R: Regions<PreparedReference<M::Prepared>> + 'static,
    K: PatchSessions<PreparedReference<M::Prepared>> + 'static,
> DynPrepareReference for Erased<M, Caps<S, R, K>>
where
    M::Output: 'static,
{
    fn supports_sync_prepare(&self) -> bool {
        S::SUPPORTED
    }
    fn supports_regions(&self) -> bool {
        R::SUPPORTED
    }
    fn supports_patch_sessions(&self) -> bool {
        K::SUPPORTED
    }
    fn reference_memory_erased(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        self.inner.reference_memory(w, h)
    }
    fn plan_prepare_erased(&self, q: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_prepare(&self.inner, q)
    }
    fn warm_reference_erased(
        &self,
        r: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn DynWarmReference>> {
        prepare_reference(&self.inner, r, o).map(|inner| {
            Box::new(Erased::<_, Caps<Disabled, R, K>> {
                inner,
                caps: PhantomData,
            }) as Box<dyn DynWarmReference>
        })
    }
    fn warm_reference_erased_sync(
        &self,
        r: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<dyn DynWarmReference + Send + Sync>>> {
        S::prepare(&self.inner, r, o)
    }
}

impl<M: NoReferenceMetric, C> NoReferenceMetric for Erased<M, C>
where
    M::Output: 'static,
{
    type Output = ErasedEvaluation;
    fn id(&self) -> MetricId {
        self.inner.id()
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        self.inner.score_specs()
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        self.inner.map_specs()
    }
    fn primary_map_key(&self) -> Option<&str> {
        self.inner.primary_map_key()
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        self.inner.min_size()
    }
    fn plan_image_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        self.inner.plan_image_resources(query)
    }
    fn evaluate_image(&mut self, d: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        self.inner.evaluate_image(d, o).map(ErasedEvaluation::new)
    }
}

// Boxes participate in typed wrapper stacks without extra observation phases.
impl<M: Metric + ?Sized> Metric for Box<M> {
    type Output = M::Output;
    fn id(&self) -> MetricId {
        (**self).id()
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        (**self).score_specs()
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        (**self).map_specs()
    }
    fn primary_map_key(&self) -> Option<&str> {
        (**self).primary_map_key()
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        (**self).min_size()
    }
    fn is_symmetric(&self) -> bool {
        (**self).is_symmetric()
    }
    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        (**self).plan_resources(query)
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        d: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        (**self).evaluate(r, d, o)
    }
}
impl<P: WarmReference + ?Sized> WarmReference for Box<P> {
    type Output = P::Output;
    fn score_specs(&self) -> &[ScoreSpec] {
        (**self).score_specs()
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        (**self).map_specs()
    }
    fn is_deterministic(&self) -> bool {
        (**self).is_deterministic()
    }
    fn release_scratch(&mut self) {
        (**self).release_scratch()
    }
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        (**self).plan_eval(query)
    }
    fn evaluate(&mut self, d: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        (**self).evaluate(d, o)
    }
    fn with_evaluation(
        &mut self,
        d: &FrameView<'_>,
        o: EvalOpts<'_>,
        c: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        (**self).with_evaluation(d, o, c)
    }
}
impl<S: PatchSession + ?Sized> PatchSession for Box<S> {
    type Output = S::Output;
    fn is_deterministic(&self) -> bool {
        (**self).is_deterministic()
    }
    fn release_scratch(&mut self) {
        (**self).release_scratch()
    }
    fn plan_patch(
        &self,
        region: zenpixels::PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        (**self).plan_patch(region, query)
    }
    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        (**self).with_current(consumer)
    }
    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        (**self).reset_candidate(baseline, opts)
    }
    fn probe_patch(
        &mut self,
        region: zenpixels::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        (**self).probe_patch(region, patch, opts)
    }
    fn with_probe_patch(
        &mut self,
        region: zenpixels::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        (**self).with_probe_patch(region, patch, opts, consumer)
    }
    fn apply_patch(
        &mut self,
        region: zenpixels::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        (**self).apply_patch(region, patch, opts)
    }
    fn with_apply_patch(
        &mut self,
        region: zenpixels::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        (**self).with_apply_patch(region, patch, opts, consumer)
    }
    fn try_patch(
        &mut self,
        region: zenpixels::PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        (**self).try_patch(region, patch, opts, decide)
    }
}
impl<M: PrepareReference + ?Sized> PrepareReference for Box<M> {
    type Prepared = M::Prepared;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        (**self).reference_memory(w, h)
    }
    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        (**self).plan_prepare(query)
    }
    fn warm_reference(&self, r: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Prepared> {
        (**self).warm_reference(r, o)
    }
}
impl<P: PrepareRegion + ?Sized> PrepareRegion for Box<P> {
    type Region<'a>
        = P::Region<'a>
    where
        Self: 'a;
    fn region_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        (**self).region_memory(w, h)
    }
    fn plan_region(
        &self,
        region: zenpixels::PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        (**self).plan_region(region, query)
    }
    fn warm_region<'a>(
        &'a self,
        region: zenpixels::PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        (**self).warm_region(region, opts)
    }
}
impl<P: PreparePatchSession + ?Sized> PreparePatchSession for Box<P> {
    type Session<'a>
        = P::Session<'a>
    where
        Self: 'a;
    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        (**self).patch_session_memory()
    }
    fn patch_halo_pixels(&self) -> Option<u32> {
        (**self).patch_halo_pixels()
    }
    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        (**self).plan_patch_session(query)
    }
    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        (**self).warm_patch_session(baseline, opts)
    }
}
impl<M: NoReferenceMetric + ?Sized> NoReferenceMetric for Box<M> {
    type Output = M::Output;
    fn id(&self) -> MetricId {
        (**self).id()
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        (**self).score_specs()
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        (**self).map_specs()
    }
    fn primary_map_key(&self) -> Option<&str> {
        (**self).primary_map_key()
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        (**self).min_size()
    }
    fn plan_image_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        (**self).plan_image_resources(query)
    }
    fn evaluate_image(&mut self, d: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        (**self).evaluate_image(d, o)
    }
}
