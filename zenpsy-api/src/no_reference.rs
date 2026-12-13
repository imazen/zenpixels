//! Single-image (no-reference) quality metrics and pair adapter.
use crate::FrameView;
use crate::resource::{MemoryFootprint, OperationKind, ResourcePlan, ResourceQuery};
use crate::{
    EvalOpts, Evaluation, MapRequest, Metric, MetricId, MetricResult, PrepareReference, Score,
    ScoreSpec, WarmReference, score_image,
};
use alloc::{format, sync::Arc, vec::Vec};

/// Single-image (no-reference) quality metric that scores one image without a
/// reference original.
///
/// **Callers** should use [`crate::score_image`] rather than calling
/// [`Self::evaluate_image`] directly. To use a no-reference metric where a
/// full-reference [`Metric`] is expected, wrap it in [`PairedNoReference`].
pub trait NoReferenceMetric {
    /// Complete native result, without mandatory boxing.
    type Output: Evaluation;
    /// Effective configuration and actual implementation provenance.
    fn id(&self) -> MetricId;
    /// Fixed scalar output descriptors emitted by this configuration, in
    /// emission order, when known ahead of evaluation. Empty means dynamic or
    /// undeclared (inspect an actual [`Evaluation`]).
    fn score_specs(&self) -> &[ScoreSpec] {
        &[]
    }
    /// Common native diagnostic map descriptors available on request, when
    /// known ahead of evaluation. The first entry is the default
    /// [`Self::primary_map_key`]. Empty means no common maps or dynamic maps.
    fn map_specs(&self) -> &[ScoreSpec] {
        &[]
    }
    /// Headline map key when common native diagnostics are available.
    /// Defaults to the first key in [`Self::map_specs`], if any.
    fn primary_map_key(&self) -> Option<&str> {
        self.map_specs().first().map(ScoreSpec::key)
    }
    /// Minimum supported `(width, height)` in pixels, when fixed by this
    /// configuration. `None` means unknown, dynamic, or `(1, 1)`.
    fn min_size(&self) -> Option<(u32, u32)> {
        None
    }
    /// Pre-allocation resource plan for single-image [`Self::evaluate_image`].
    fn plan_image_resources(&self, _query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        Ok(ResourcePlan::unknown(OperationKind::Evaluate))
    }
    /// Score one image; use [`crate::score_image`] for checked calls.
    fn evaluate_image(
        &mut self,
        image: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;
}

/// Adapter that runs a [`NoReferenceMetric`] on both a reference and candidate
/// image so it can be used anywhere a full-reference [`Metric`] is expected.
///
/// Candidate scores keep their original keys; reference scores are exposed
/// alongside them with a `_ref` suffix. Only candidate heatmaps are requested,
/// and [`PrepareReference`] caches the reference score once across candidates.
pub struct PairedNoReference<M>(M);
impl<M> PairedNoReference<M> {
    /// Wrap a one-image metric for pair consumers.
    pub const fn new(inner: M) -> Self {
        Self(inner)
    }
}

/// Both original native assessments, sharing cached reference work without
/// cloning native arrays. The common view exposes candidate scores/maps first.
pub struct PairedEvaluation<T> {
    reference: Arc<T>,
    candidate: T,
    reference_specs: Arc<[ScoreSpec]>,
}
impl<T> PairedEvaluation<T> {
    /// Original reference assessment (score-only).
    pub fn reference(&self) -> &T {
        &self.reference
    }
    /// Original candidate assessment, including requested native diagnostics.
    pub fn candidate(&self) -> &T {
        &self.candidate
    }
}
impl<T: Evaluation> Evaluation for PairedEvaluation<T> {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        self.candidate.scores().chain(
            self.reference_specs
                .iter()
                .zip(self.reference.scores())
                .map(|(spec, score)| Score::new(spec, score.value)),
        )
    }
    fn maps(&self) -> impl Iterator<Item = crate::MapView<'_>> {
        self.candidate.maps()
    }
}
type Reference<T> = (Arc<T>, Arc<[ScoreSpec]>);
fn reference<M: NoReferenceMetric>(
    metric: &mut M,
    image: &FrameView<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<Reference<M::Output>> {
    let result = score_image(metric, image, opts.without_diagnostics())?;
    let specs = result
        .scores()
        .map(|score| {
            score
                .spec
                .clone()
                .with_key(format!("{}_ref", score.spec.key()))
        })
        .collect::<Vec<_>>()
        .into();
    Ok((Arc::new(result), specs))
}
impl<M: NoReferenceMetric> Metric for PairedNoReference<M> {
    type Output = PairedEvaluation<M::Output>;
    fn id(&self) -> MetricId {
        self.0.id()
    }
    // `score_specs` intentionally stays `&[]` because paired evaluation appends
    // dynamically named `<key>_ref` descriptors alongside candidate scores.
    fn map_specs(&self) -> &[ScoreSpec] {
        self.0.map_specs()
    }
    fn primary_map_key(&self) -> Option<&str> {
        self.0.primary_map_key()
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        self.0.min_size()
    }
    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        // Reference is scored score-only, then candidate with caller's requested maps.
        let ref_query = query.clone().with_map_request(MapRequest::None);
        let cand_query = query.with_reference_spec(query.effective_candidate().clone());
        let r_plan = self.0.plan_image_resources(&ref_query)?;
        let c_plan = self.0.plan_image_resources(&cand_query)?;
        let peak_scratch = r_plan
            .eval_scratch()
            .saturating_add(r_plan.output())
            .max_envelope(r_plan.output().saturating_add(c_plan.eval_scratch()));
        let mut plan = ResourcePlan::unknown(OperationKind::Evaluate)
            .with_bound_scope(if r_plan.bound_scope() == c_plan.bound_scope() {
                r_plan.bound_scope()
            } else {
                crate::resource::BoundScope::None
            })
            .with_prepare_peak(MemoryFootprint::zero())
            .with_retained(MemoryFootprint::zero())
            .with_eval_scratch(peak_scratch)
            .with_output(r_plan.output().saturating_add(c_plan.output()))
            .with_context_init(r_plan.context_init().max_envelope(c_plan.context_init()))
            .with_concurrency(query.concurrency().get().min(u32::MAX as usize) as u32);
        if let Some(b) = c_plan.backend().or_else(|| r_plan.backend()) {
            plan = plan.with_backend(b);
        }
        if let (Some(rw), Some(cw)) = (r_plan.wall_ms(), c_plan.wall_ms()) {
            plan = plan.with_wall_ms(rw.saturating_add(cw));
        }
        if let (Some(rc), Some(cc)) = (r_plan.cpu_ms(), c_plan.cpu_ms()) {
            plan = plan.with_cpu_ms(rc.saturating_add(cc));
        }
        if let Some(t) = c_plan.threading().or_else(|| r_plan.threading()) {
            plan = plan.with_threading(t);
        }
        Ok(plan)
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        d: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let (reference, reference_specs) = reference(&mut self.0, r, opts)?;
        let candidate = score_image(&mut self.0, d, opts)?;
        Ok(PairedEvaluation {
            reference,
            candidate,
            reference_specs,
        })
    }
}
/// Owned scorer and cached reference assessment. Construct through
/// [`crate::prepare_reference`] on a cloneable [`PairedNoReference`].
pub struct PairedReference<M: NoReferenceMetric> {
    metric: M,
    reference: Arc<M::Output>,
    reference_specs: Arc<[ScoreSpec]>,
}
impl<M: NoReferenceMetric + Clone + 'static> PrepareReference for PairedNoReference<M>
where
    M::Output: 'static,
{
    type Prepared = PairedReference<M>;
    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let ref_query = query.clone().with_map_request(MapRequest::None);
        let r_plan = self.0.plan_image_resources(&ref_query)?;
        let retained = r_plan.output();
        let prep_peak = r_plan.eval_scratch().saturating_add(retained);
        let mut plan = ResourcePlan::unknown(OperationKind::PrepareReference)
            .with_bound_scope(r_plan.bound_scope())
            .with_prepare_peak(prep_peak)
            .with_retained(retained)
            .with_eval_scratch(MemoryFootprint::zero())
            .with_output(MemoryFootprint::zero())
            .with_context_init(r_plan.context_init());
        if let Some(b) = r_plan.backend() {
            plan = plan.with_backend(b);
        }
        if let Some(w) = r_plan.wall_ms() {
            plan = plan.with_wall_ms(w);
        }
        if let Some(c) = r_plan.cpu_ms() {
            plan = plan.with_cpu_ms(c);
        }
        if let Some(t) = r_plan.threading() {
            plan = plan.with_threading(t);
        }
        Ok(plan)
    }
    fn warm_reference(
        &self,
        r: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        let mut metric = self.0.clone();
        let (reference, reference_specs) = reference(&mut metric, r, opts)?;
        Ok(PairedReference {
            metric,
            reference,
            reference_specs,
        })
    }
}
impl<M: NoReferenceMetric> WarmReference for PairedReference<M> {
    type Output = PairedEvaluation<M::Output>;
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let cand_query = query.with_reference_spec(query.effective_candidate().clone());
        let c_plan = self.metric.plan_image_resources(&cand_query)?;
        let mut plan = ResourcePlan::unknown(OperationKind::WarmEvaluate)
            .with_bound_scope(c_plan.bound_scope())
            .with_prepare_peak(MemoryFootprint::zero())
            .with_retained(MemoryFootprint::zero())
            .with_eval_scratch(c_plan.eval_scratch())
            .with_output(c_plan.output())
            .with_context_init(c_plan.context_init())
            .with_concurrency(query.concurrency().get().min(u32::MAX as usize) as u32);
        if let Some(b) = c_plan.backend() {
            plan = plan.with_backend(b);
        }
        if let Some(w) = c_plan.wall_ms() {
            plan = plan.with_wall_ms(w);
        }
        if let Some(c) = c_plan.cpu_ms() {
            plan = plan.with_cpu_ms(c);
        }
        if let Some(t) = c_plan.threading() {
            plan = plan.with_threading(t);
        }
        Ok(plan)
    }
    fn evaluate(&mut self, d: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<Self::Output> {
        let candidate = score_image(&mut self.metric, d, opts)?;
        Ok(PairedEvaluation {
            reference: Arc::clone(&self.reference),
            candidate,
            reference_specs: Arc::clone(&self.reference_specs),
        })
    }
}
