//! Optional erasure at collection boundaries, preserving native assessments.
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

/// Heterogeneous full-reference scorer. Only the owned assessment is static;
/// the factory may borrow configuration. Checked calls use [`score`].
pub type DynMetric<'a> = dyn Metric<Output = ErasedEvaluation> + 'a;
/// Heterogeneous one-image scorer with the same assessment/error contracts.
pub type DynNoReferenceMetric<'a> = dyn NoReferenceMetric<Output = ErasedEvaluation> + 'a;
/// Object-safe factory for owned, checked erased references.
pub trait DynPrepareReference: Metric<Output = ErasedEvaluation> {
    /// Full retained-reference/candidate-scratch estimate, or unknown.
    fn reference_memory_erased(&self, width: u32, height: u32) -> Option<ReferenceMemory>;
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
/// Erased candidate evaluator with optional borrowed parent-cache regions.
pub trait DynWarmReference: WarmReference<Output = ErasedEvaluation> {
    /// Region memory estimate, or unknown/unsupported.
    fn region_memory(&self, _width: u32, _height: u32) -> Option<ReferenceMemory> {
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
}
/// Internal capability state; use the [`Erased`] builders.
#[doc(hidden)]
pub struct Disabled;
/// Internal capability state; use the [`Erased`] builders.
#[doc(hidden)]
pub struct Enabled;
/// Stackable result erasure with explicit, independent sync/region capability
/// selection. Builders take a union: repetition and ordering never remove a flag.
pub struct Erased<M, S = Disabled, R = Disabled> {
    inner: M,
    caps: PhantomData<(S, R)>,
}
impl<M> Erased<M> {
    /// Wrap a typed metric/cache without imposing Send/Sync or region support.
    pub const fn new(inner: M) -> Self {
        Self {
            inner,
            caps: PhantomData,
        }
    }
}
impl<M, S, R> Erased<M, S, R> {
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
    pub fn enable_sync(self) -> Erased<M, Enabled, R> {
        Erased {
            inner: self.inner,
            caps: PhantomData,
        }
    }
    /// Enable actual parent-cache regions. Object conversion requires native
    /// [`PrepareRegion`] support; the sync selection is retained.
    pub fn enable_region(self) -> Erased<M, S, Enabled> {
        Erased {
            inner: self.inner,
            caps: PhantomData,
        }
    }
}
impl<M: Metric, S, R> Metric for Erased<M, S, R>
where
    M::Output: 'static,
{
    type Output = ErasedEvaluation;
    fn id(&self) -> MetricId {
        self.inner.id()
    }
    fn primary_map_key(&self) -> Option<&str> {
        self.inner.primary_map_key()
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
impl<P: WarmReference, S, R> WarmReference for Erased<P, S, R>
where
    P::Output: 'static,
{
    type Output = ErasedEvaluation;
    fn is_deterministic(&self) -> bool {
        self.inner.is_deterministic()
    }
    fn release_scratch(&mut self) {
        self.inner.release_scratch()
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
}
impl<M: PrepareReference, S: 'static, R: 'static> PrepareReference for Erased<M, S, R>
where
    M::Output: 'static,
{
    type Prepared = Erased<M::Prepared, S, R>;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        self.inner.reference_memory(w, h)
    }
    fn warm_reference(&self, r: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Prepared> {
        self.inner.warm_reference(r, o).map(|inner| Erased {
            inner,
            caps: PhantomData,
        })
    }
}
impl<P: PrepareRegion, S, R> PrepareRegion for Erased<P, S, R>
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
    fn warm_region<'a>(
        &'a self,
        r: zenpixels::PixelRect,
        o: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        self.inner.warm_region(r, o).map(Erased::new)
    }
}
trait Regions<P: WarmReference> {
    fn memory(_p: &P, _w: u32, _h: u32) -> Option<ReferenceMemory> {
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
    fn memory(p: &P, w: u32, h: u32) -> Option<ReferenceMemory> {
        p.region_memory(w, h)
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
impl<P: WarmReference, S, R: Regions<P>> DynWarmReference for Erased<P, S, R>
where
    P::Output: 'static,
{
    fn region_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        R::memory(&self.inner, w, h)
    }
    fn warm_region_erased<'a>(
        &'a self,
        r: zenpixels::PixelRect,
        o: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<dyn DynWarmReference + 'a>>> {
        R::region(&self.inner, r, o)
    }
}
trait SyncFactory<M: PrepareReference, R> {
    fn prepare(
        _m: &M,
        _r: &FrameView<'_>,
        _o: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<dyn DynWarmReference + Send + Sync>>> {
        None
    }
}
impl<M: PrepareReference, R> SyncFactory<M, R> for Disabled {}
impl<M: PrepareReference, R: Regions<PreparedReference<M::Prepared>> + Send + Sync + 'static>
    SyncFactory<M, R> for Enabled
where
    M::Output: 'static,
    M::Prepared: Send + Sync,
{
    fn prepare(
        m: &M,
        r: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> Option<MetricResult<Box<dyn DynWarmReference + Send + Sync>>> {
        Some(prepare_reference(m, r, o).map(|inner| {
            Box::new(Erased::<_, Enabled, R> {
                inner,
                caps: PhantomData,
            }) as Box<dyn DynWarmReference + Send + Sync>
        }))
    }
}
impl<
    M: PrepareReference,
    S: SyncFactory<M, R>,
    R: Regions<PreparedReference<M::Prepared>> + 'static,
> DynPrepareReference for Erased<M, S, R>
where
    M::Output: 'static,
{
    fn reference_memory_erased(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        self.inner.reference_memory(w, h)
    }
    fn warm_reference_erased(
        &self,
        r: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Box<dyn DynWarmReference>> {
        prepare_reference(&self.inner, r, o).map(|inner| {
            Box::new(Erased::<_, Disabled, R> {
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
impl<M: NoReferenceMetric, S, R> NoReferenceMetric for Erased<M, S, R>
where
    M::Output: 'static,
{
    type Output = ErasedEvaluation;
    fn id(&self) -> MetricId {
        self.inner.id()
    }
    fn primary_map_key(&self) -> Option<&str> {
        self.inner.primary_map_key()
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
    fn primary_map_key(&self) -> Option<&str> {
        (**self).primary_map_key()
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
    fn is_deterministic(&self) -> bool {
        (**self).is_deterministic()
    }
    fn release_scratch(&mut self) {
        (**self).release_scratch()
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
impl<M: PrepareReference + ?Sized> PrepareReference for Box<M> {
    type Prepared = M::Prepared;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        (**self).reference_memory(w, h)
    }
    fn warm_reference(&self, r: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Prepared> {
        (**self).warm_reference(r, o)
    }
}
impl<M: NoReferenceMetric + ?Sized> NoReferenceMetric for Box<M> {
    type Output = M::Output;
    fn id(&self) -> MetricId {
        (**self).id()
    }
    fn primary_map_key(&self) -> Option<&str> {
        (**self).primary_map_key()
    }
    fn evaluate_image(&mut self, d: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        (**self).evaluate_image(d, o)
    }
}
