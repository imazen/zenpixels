//! Stateful incremental full-frame patch sessions for rate-distortion loops.
//!
//! Unlike [`crate::PrepareRegion`], which evaluates an independent local crop,
//! [`PatchSession`] tracks a live full-frame candidate against a prepared
//! reference and evaluates dirty-rectangle updates against the **entire bound
//! frame** (including cross-boundary filter halos and global pooling).
use crate::frame::FrameBinding;
use crate::metric::{admit, operation, validate};
use crate::{
    ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameView, MetricError, MetricResult,
    PreparedReference, ReferenceMemory, WarmReference, fail,
};
use whereat::ResultAtExt as _;
use zenpixels::PixelRect;

/// Decision returned by a transactional [`PatchSession::try_patch`] callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchDecision {
    /// Commit the evaluated patch into the live candidate state.
    Commit,
    /// Discard the evaluated patch and keep the previously committed state intact.
    Rollback,
}

/// Optional stateful incremental full-frame candidate session borrowing a
/// prepared reference.
///
/// Because this trait extends [`WarmReference`] and [`PreparedReference`]
/// forwards it, a parent-sliced region from [`PreparedReference::prepare_region`]
/// automatically supports region-scoped patch sessions when its region type
/// implements `PreparePatchSession`.
pub trait PreparePatchSession: WarmReference {
    /// Mutable incremental session borrowing immutable parent reference state.
    type Session<'a>: PatchSession<Output = Self::Output>
    where
        Self: 'a;

    /// Persistent candidate-state and transient patch-scratch bytes for this
    /// prepared reference, if known.
    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        None
    }

    /// Advisory spatial influence radius (in pixels) around a modified patch
    /// beyond which pixel changes have negligible effect on local windowed
    /// evaluations, if known. `None` means unknown or global.
    fn patch_halo_pixels(&self) -> Option<u32> {
        None
    }

    /// Native session initialization hook; checked callers use
    /// [`PreparedReference::prepare_patch_session`].
    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>>;
}

/// Live full-frame candidate evaluator supporting speculative read-only probes,
/// commits, and transactional accept/reject without rebuilding unchanged areas.
///
/// Errors from `probe_patch` / `with_probe_patch`, or a [`PatchDecision::Rollback`]
/// or error from `try_patch`, must leave the committed candidate state intact
/// (or cause later explicit refusal), never silently advance to an uncommitted
/// patch.
///
/// # Precision & RDO Performance Guidance
///
/// - Incremental engines SHOULD accumulate running statistics in `f64` so
///   single-block `probe - current` differences preserve precision on large
///   frames, and MAY expose raw additive/pooled scalar keys alongside nonlinear
///   headline scores.
/// - In-place RDO engines SHOULD override [`Self::try_patch`] to avoid the 2×
///   probe-then-apply cost of the default implementation on `Commit`.
pub trait PatchSession {
    /// Same native assessment as the corresponding metric.
    type Output: Evaluation;

    /// Whether repeated identical sequences produce bit-identical results.
    fn is_deterministic(&self) -> bool {
        false
    }

    /// Release transient patch scratch without discarding committed state.
    fn release_scratch(&mut self) {}

    /// Borrow the current committed full-frame evaluation without recomputing.
    /// Invoke `consumer` exactly once on success.
    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()>;

    /// Replace the entire live candidate with `baseline`, reusing allocated
    /// pyramid/state buffers where possible, and return the new full-frame
    /// evaluation.
    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;

    /// Speculatively evaluate replacing `region` with `patch` without mutating
    /// committed candidate state, returning the full-frame evaluation.
    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;

    /// Lending form of [`Self::probe_patch`]. The default delegates to
    /// `probe_patch`; native overrides can avoid per-probe output allocations.
    fn with_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let out = self.probe_patch(region, patch, opts)?;
        consumer(&EvaluationRef::new(&out))
    }

    /// Commit replacing `region` with `patch` into the live candidate state and
    /// return the updated full-frame evaluation.
    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;

    /// Lending form of [`Self::apply_patch`]. The default delegates to
    /// `apply_patch`; native overrides can avoid per-commit output allocations.
    fn with_apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let out = self.apply_patch(region, patch, opts)?;
        consumer(&EvaluationRef::new(&out))
    }

    /// Transactionally evaluate `patch` at `region` and let `decide` choose
    /// [`PatchDecision::Commit`] or [`PatchDecision::Rollback`].
    ///
    /// - Read-only probe engines use the default (`with_probe_patch`, followed
    ///   by `with_apply_patch` only on `Commit`).
    /// - In-place checkpoint engines override this to update once in place and
    ///   keep the state on `Commit` or roll back on `Rollback` / error (zero
    ///   recomputation on commit).
    ///
    /// Returning `Err(_)` from `decide` must roll back to the previously
    /// committed state.
    fn try_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        let mut decision = PatchDecision::Rollback;
        self.with_probe_patch(region, patch, opts, &mut |eval| {
            decision = decide(eval)?;
            Ok(())
        })?;
        if decision == PatchDecision::Commit {
            self.with_apply_patch(region, patch, opts, &mut |_| Ok(()))?;
        }
        Ok(decision)
    }
}

/// Checked incremental patch session binding full-frame geometry, format, and
/// subsampling phase while performing zero wrapper heap allocations on hot
/// patch probes, commits, and transactions.
pub struct PreparedPatchSession<S> {
    binding: FrameBinding,
    inner: S,
}

impl<S: PatchSession> PreparedPatchSession<S> {
    /// Bound full-frame dimensions in storage pixels.
    pub fn size(&self) -> (u32, u32) {
        self.binding.size()
    }

    /// Whether repeated identical sequences produce bit-identical results.
    pub fn is_deterministic(&self) -> bool {
        self.inner.is_deterministic()
    }

    /// Release transient patch scratch without discarding committed state.
    pub fn release_scratch(&mut self) {
        self.inner.release_scratch()
    }

    /// Borrow the current committed full-frame evaluation without recomputing
    /// or allocating in wrapper validation.
    #[track_caller]
    pub fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let mut calls = 0usize;
        let mut callback_error = None;
        let result = self.inner.with_current(&mut |view| {
            calls += 1;
            if calls != 1 {
                return fail(MetricError::new(ErrorKind::Internal));
            }
            let r =
                validate(view, EvalOpts::new(), self.binding.size()).and_then(|()| consumer(view));
            if let Err(e) = r {
                callback_error = Some(e);
                return fail(MetricError::new(ErrorKind::Internal));
            }
            Ok(())
        });
        if let Some(e) = callback_error {
            return Err(e);
        }
        result.at()?;
        if calls != 1 {
            return fail(MetricError::new(ErrorKind::Internal));
        }
        Ok(())
    }

    /// Replace the entire live candidate with `baseline` after checking its
    /// binding and validating the returned full-frame evaluation.
    #[track_caller]
    pub fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<S::Output> {
        operation(opts, "reset patch session", |opts| {
            admit(baseline, opts)?;
            self.binding.admit(baseline)?;
            let out = self.inner.reset_candidate(baseline, opts).at()?;
            validate(&EvaluationRef::new(&out), opts, self.binding.size())?;
            Ok(out)
        })
    }

    /// Speculatively evaluate replacing `region` with `patch` without mutating
    /// committed state. Performs zero wrapper heap allocations.
    #[track_caller]
    pub fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<S::Output> {
        self.binding.admit_patch(region, patch, opts)?;
        let out = self.inner.probe_patch(region, patch, opts).at()?;
        validate(&EvaluationRef::new(&out), opts, self.binding.size())?;
        Ok(out)
    }

    /// Lending form of [`Self::probe_patch`], checking patch binding,
    /// full-frame output validity, exactly-once callback invocation, and
    /// cancellation with zero wrapper heap allocations.
    #[track_caller]
    pub fn with_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.binding.admit_patch(region, patch, opts)?;
        let mut calls = 0usize;
        let mut callback_error = None;
        let result = self
            .inner
            .with_probe_patch(region, patch, opts, &mut |view| {
                calls += 1;
                if calls != 1 {
                    return fail(MetricError::new(ErrorKind::Internal));
                }
                let r = validate(view, opts, self.binding.size()).and_then(|()| consumer(view));
                if let Err(e) = r {
                    callback_error = Some(e);
                    return fail(MetricError::new(ErrorKind::Internal));
                }
                Ok(())
            });
        if let Some(e) = callback_error {
            return Err(e);
        }
        result.at()?;
        if calls != 1 {
            return fail(MetricError::new(ErrorKind::Internal));
        }
        Ok(())
    }

    /// Commit replacing `region` with `patch` into the live candidate state.
    /// Performs zero wrapper heap allocations.
    #[track_caller]
    pub fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<S::Output> {
        self.binding.admit_patch(region, patch, opts)?;
        let out = self.inner.apply_patch(region, patch, opts).at()?;
        validate(&EvaluationRef::new(&out), opts, self.binding.size())?;
        Ok(out)
    }

    /// Lending form of [`Self::apply_patch`], checking patch binding,
    /// full-frame output validity, exactly-once callback invocation, and
    /// cancellation with zero wrapper heap allocations.
    #[track_caller]
    pub fn with_apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.binding.admit_patch(region, patch, opts)?;
        let mut calls = 0usize;
        let mut callback_error = None;
        let result = self
            .inner
            .with_apply_patch(region, patch, opts, &mut |view| {
                calls += 1;
                if calls != 1 {
                    return fail(MetricError::new(ErrorKind::Internal));
                }
                let r = validate(view, opts, self.binding.size()).and_then(|()| consumer(view));
                if let Err(e) = r {
                    callback_error = Some(e);
                    return fail(MetricError::new(ErrorKind::Internal));
                }
                Ok(())
            });
        if let Some(e) = callback_error {
            return Err(e);
        }
        result.at()?;
        if calls != 1 {
            return fail(MetricError::new(ErrorKind::Internal));
        }
        Ok(())
    }

    /// Transactionally evaluate `patch` at `region` and let `decide` choose
    /// [`PatchDecision::Commit`] or [`PatchDecision::Rollback`]. Validation
    /// failures or consumer errors force rollback and propagate the original
    /// error with zero wrapper heap allocations.
    #[track_caller]
    pub fn try_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        self.binding.admit_patch(region, patch, opts)?;
        let mut calls = 0usize;
        let mut callback_error = None;
        let mut chosen = PatchDecision::Rollback;
        let result = self.inner.try_patch(region, patch, opts, &mut |view| {
            calls += 1;
            if calls != 1 {
                callback_error = Some(whereat::at(MetricError::new(ErrorKind::Internal)));
                return Ok(PatchDecision::Rollback);
            }
            match validate(view, opts, self.binding.size()).and_then(|()| decide(view)) {
                Ok(decision) => {
                    chosen = decision;
                    Ok(decision)
                }
                Err(e) => {
                    callback_error = Some(e);
                    Ok(PatchDecision::Rollback)
                }
            }
        });
        if let Some(e) = callback_error {
            return Err(e);
        }
        let returned = result.at()?;
        if calls != 1 || returned != chosen {
            return fail(MetricError::new(ErrorKind::Internal));
        }
        Ok(returned)
    }
}

impl<S: PatchSession> PatchSession for PreparedPatchSession<S> {
    type Output = S::Output;
    fn is_deterministic(&self) -> bool {
        Self::is_deterministic(self)
    }
    fn release_scratch(&mut self) {
        Self::release_scratch(self)
    }
    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        Self::with_current(self, consumer)
    }
    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        Self::reset_candidate(self, baseline, opts)
    }
    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        Self::probe_patch(self, region, patch, opts)
    }
    fn with_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        Self::with_probe_patch(self, region, patch, opts, consumer)
    }
    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        Self::apply_patch(self, region, patch, opts)
    }
    fn with_apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        Self::with_apply_patch(self, region, patch, opts, consumer)
    }
    fn try_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        Self::try_patch(self, region, patch, opts, decide)
    }
}

impl<P: PreparePatchSession> PreparedReference<P> {
    /// Persistent candidate-state and patch-scratch bytes for this reference,
    /// if known.
    pub fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        self.inner().patch_session_memory()
    }

    /// Advisory spatial influence radius around a modified patch, if known.
    pub fn patch_halo_pixels(&self) -> Option<u32> {
        self.inner().patch_halo_pixels()
    }

    /// Start a checked incremental patch session initialized from `baseline`.
    #[track_caller]
    pub fn prepare_patch_session(
        &self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<PreparedPatchSession<P::Session<'_>>> {
        operation(opts, "prepare patch session", |opts| {
            admit(baseline, opts)?;
            self.binding().admit(baseline)?;
            let inner = self.inner().warm_patch_session(baseline, opts).at()?;
            opts.checkpoint()?;
            Ok(PreparedPatchSession {
                binding: self.binding().clone(),
                inner,
            })
        })
    }
}

impl<P: PreparePatchSession> PreparePatchSession for PreparedReference<P> {
    type Session<'a>
        = PreparedPatchSession<P::Session<'a>>
    where
        P: 'a;
    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        Self::patch_session_memory(self)
    }
    fn patch_halo_pixels(&self) -> Option<u32> {
        Self::patch_halo_pixels(self)
    }
    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        self.prepare_patch_session(baseline, opts)
    }
}
