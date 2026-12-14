//! Scoring entry points, per-call options, and reusable reference traits.
use crate::{ErrorKind, Evaluation, MetricError, MetricId, MetricResult, ScoreSpec, fail};
use core::fmt;
use how_far::{Complete, NoPulse, Pulse, Stop};
use whereat::ResultAtExt as _;

use crate::frame::{FrameBinding, admit_spec_query};
use crate::resource::{FrameSpec, OperationKind, ResourcePlan, ResourceQuery};
use crate::{EvaluationRef, FrameView};
use zenpixels::PixelRect;
/// Controls whether a scoring call computes spatial error maps (heatmaps).
///
/// By default ([`MapRequest::None`]), metrics compute only scalar scores.
/// Requesting specific map keys via [`MapRequest::Named`] or
/// [`MapRequest::NamedSet`] requires every requested map to be emitted;
/// missing keys return [`ErrorKind::NoMap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MapRequest<'a> {
    /// Score-only work.
    None,
    /// Native diagnostics; richer native results may omit common map views.
    Native,
    /// A specific common map, in its native units and placement.
    Named(&'a str),
    /// A specific non-empty set of common maps in one pass.
    NamedSet(&'a [&'a str]),
}
impl MapRequest<'_> {
    /// Whether no diagnostic maps were requested.
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }
    /// Whether this request asks for the map named `key`.
    pub fn wants_key(self, key: &str) -> bool {
        match self {
            Self::None => false,
            Self::Native => true,
            Self::Named(k) => k == key,
            Self::NamedSet(ks) => ks.contains(&key),
        }
    }
    pub(crate) fn is_invalid(self) -> bool {
        match self {
            Self::Named("") => true,
            Self::NamedSet(ks) => ks.is_empty() || ks.iter().any(|k| k.is_empty()),
            _ => false,
        }
    }
}

/// Per-call controls for scoring, reference preparation, and patch sessions.
///
/// Use [`EvalOpts::new`] for fast score-only calls, then chain builders to
/// opt into error heatmaps ([`Self::with_native_map`], [`Self::with_map`],
/// [`Self::with_maps`]), map-only evaluation ([`Self::with_skip_scores`]),
/// cancellation/progress ([`Self::with_pulse`]), or resource caps
/// ([`Self::with_max_pixels`], [`Self::with_max_threads`]).
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct EvalOpts<'a> {
    /// Cancellation/progress, never retained beyond the operation.
    pulse: &'a dyn Pulse,
    /// Active-pixel ceiling per input, excluding native scratch.
    max_pixels: Option<u64>,
    maps: MapRequest<'a>,
    max_threads: Option<core::num::NonZeroUsize>,
    skip_scores: bool,
}
impl fmt::Debug for EvalOpts<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EvalOpts")
            .field("maps", &self.maps)
            .field("max_pixels", &self.max_pixels)
            .field("max_threads", &self.max_threads)
            .field("skip_scores", &self.skip_scores)
            .finish_non_exhaustive()
    }
}
impl Default for EvalOpts<'_> {
    fn default() -> Self {
        Self::new()
    }
}
impl<'a> EvalOpts<'a> {
    /// Score-only work, without a cancellation source or pixel ceiling.
    pub const fn new() -> EvalOpts<'static> {
        EvalOpts {
            pulse: &NoPulse,
            max_pixels: None,
            maps: MapRequest::None,
            max_threads: None,
            skip_scores: false,
        }
    }
    /// Opt into native diagnostic arrays. The caller bounds the witness set
    /// and storage budget. Unsupported diagnostics must be refused.
    pub const fn with_native_map(mut self) -> Self {
        self.maps = MapRequest::Native;
        self
    }
    pub(crate) const fn without_diagnostics(mut self) -> Self {
        self.maps = MapRequest::None;
        self.skip_scores = false;
        self
    }
    /// Require a common native map by its stable key. Implementations may
    /// compute shared components, but must not substitute another map.
    pub fn with_map<'b>(self, key: &'b str) -> EvalOpts<'b>
    where
        'a: 'b,
    {
        EvalOpts {
            pulse: self.pulse,
            max_pixels: self.max_pixels,
            maps: MapRequest::Named(key),
            max_threads: self.max_threads,
            skip_scores: self.skip_scores,
        }
    }
    /// Require multiple common native maps in one pass by their stable keys.
    pub fn with_maps<'b>(self, keys: &'b [&'b str]) -> EvalOpts<'b>
    where
        'a: 'b,
    {
        EvalOpts {
            pulse: self.pulse,
            max_pixels: self.max_pixels,
            maps: MapRequest::NamedSet(keys),
            max_threads: self.max_threads,
            skip_scores: self.skip_scores,
        }
    }
    /// Advisory hint that scalar scores are not needed when maps are requested.
    ///
    /// Metrics with expensive global pooling or MLP heads may omit scalar
    /// outputs and return only the requested maps. Must be paired with a map
    /// request (otherwise rejected with [`ErrorKind::InvalidConfig`]).
    pub const fn with_skip_scores(mut self, skip: bool) -> Self {
        self.skip_scores = skip;
        self
    }
    /// Whether the caller allowed skipping scalar scores on map requests.
    pub const fn skip_scores(&self) -> bool {
        self.skip_scores
    }
    /// Convenience for [`Self::with_map`] paired with [`Self::with_skip_scores`].
    pub fn with_map_only<'b>(self, key: &'b str) -> EvalOpts<'b>
    where
        'a: 'b,
    {
        self.with_map(key).with_skip_scores(true)
    }
    /// Convenience for [`Self::with_maps`] paired with [`Self::with_skip_scores`].
    pub fn with_maps_only<'b>(self, keys: &'b [&'b str]) -> EvalOpts<'b>
    where
        'a: 'b,
    {
        self.with_maps(keys).with_skip_scores(true)
    }
    /// Convenience for [`Self::with_native_map`] paired with [`Self::with_skip_scores`].
    pub const fn with_native_map_only(self) -> Self {
        self.with_native_map().with_skip_scores(true)
    }
    /// Requested diagnostic selection.
    pub const fn map_request(&self) -> MapRequest<'a> {
        self.maps
    }
    /// Whether diagnostics were explicitly requested.
    pub const fn diagnostics(&self) -> bool {
        !matches!(self.maps, MapRequest::None)
    }
    /// Attach a [`how_far::Pulse`] for per-call cancellation and progress
    /// reporting (for example `how_far::StopOnly::new(&stop)` or a `PulseTree`).
    /// Never retained after the call returns.
    pub fn with_pulse<'b>(self, pulse: &'b dyn Pulse) -> EvalOpts<'b>
    where
        'a: 'b,
    {
        EvalOpts {
            pulse,
            max_pixels: self.max_pixels,
            maps: self.maps,
            max_threads: self.max_threads,
            skip_scores: self.skip_scores,
        }
    }
    /// Limit active pixels per input.
    pub const fn with_max_pixels(mut self, limit: u64) -> Self {
        self.max_pixels = Some(limit);
        self
    }
    /// Operation-local progress and cancellation source.
    pub const fn pulse(&self) -> &'a dyn Pulse {
        self.pulse
    }
    /// Active-pixel limit, when configured.
    pub const fn max_pixels(&self) -> Option<u64> {
        self.max_pixels
    }
    /// Set an upper bound (`<= n`) on worker threads for this call.
    ///
    /// Single-threaded (`1`-thread) implementations already satisfy any
    /// `max_threads(n >= 1)` ceiling without needing to refuse. Only metrics
    /// that would spawn `> n` worker threads and cannot cap or fall back to
    /// serial execution must refuse with [`ErrorKind::UnsupportedRequest`].
    pub const fn with_max_threads(mut self, n: core::num::NonZeroUsize) -> Self {
        self.max_threads = Some(n);
        self
    }
    /// Configured advisory worker ceiling.
    pub const fn max_threads(&self) -> Option<core::num::NonZeroUsize> {
        self.max_threads
    }
    /// Borrow cancellation for native kernels accepting only Stop.
    pub fn stop(&self) -> &'a dyn Stop {
        self.pulse
    }
    /// Check cancellation between native phases.
    #[track_caller]
    pub fn checkpoint(&self) -> MetricResult<()> {
        self.pulse
            .check()
            .map_err(|r| whereat::at(MetricError::stopped(r)))
    }
}
/// Reference-cache and candidate-scratch estimates, when a native metric knows them.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct ReferenceMemory {
    /// Persistent cache storage in bytes, including wrapper-owned input.
    pub persistent_bytes: u64,
    /// Peak candidate scratch bytes; `None` means unknown, not zero.
    pub eval_scratch_bytes: Option<u64>,
}
impl ReferenceMemory {
    /// Describe known persistent bytes and optional candidate scratch.
    pub const fn new(persistent_bytes: u64, eval_scratch_bytes: Option<u64>) -> Self {
        Self {
            persistent_bytes,
            eval_scratch_bytes,
        }
    }
    /// Saturating combined estimate; unknown when scratch is unknown.
    pub fn peak_bytes(self) -> Option<u64> {
        self.eval_scratch_bytes
            .map(|s| self.persistent_bytes.saturating_add(s))
    }
}
/// Full-reference image quality metric comparing a reference image to a
/// candidate image.
///
/// **Callers** should use [`score`] (or [`prepare_reference`]) rather than
/// calling [`Self::evaluate`] directly, so dimensions, rotations, caps, and
/// outputs are validated automatically.
///
/// **Implementers** return their own concrete result type implementing
/// [`Evaluation`], and explicitly reject unsupported pixel formats, color
/// spaces, alpha modes, or HDR transfers rather than silently converting.
pub trait Metric {
    /// Original native assessment; erasure is optional.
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
    /// Headline diagnostic key, when a common native map is available.
    /// Defaults to the first key in [`Self::map_specs`], if any.
    fn primary_map_key(&self) -> Option<&str> {
        self.map_specs().first().map(ScoreSpec::key)
    }
    /// Minimum supported `(width, height)` in pixels, when fixed by this
    /// configuration. `None` means unknown, dynamic, or `(1, 1)`.
    fn min_size(&self) -> Option<(u32, u32)> {
        None
    }
    /// Whether `evaluate(a, b, opts)` is symmetric under swapping inputs
    /// (`a <-> b`), e.g. unordered comparison metrics with no designated
    /// pristine reference. Defaults to `false` (directed reference vs candidate).
    fn is_symmetric(&self) -> bool {
        false
    }
    /// Pre-allocation resource plan for one-shot [`Self::evaluate`].
    ///
    /// Default returns an unknown plan. Implementations that model their
    /// footprint return host/device estimates and/or conservative bounds
    /// without allocating pixel buffers.
    fn plan_resources(&self, _query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        Ok(ResourcePlan::unknown(OperationKind::Evaluate))
    }
    /// Native implementation hook. Use [`score`] for checked admission/output.
    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;
}
/// Optional extension for metrics that can precompute reusable work on a
/// reference image once and reuse it across many candidates.
///
/// **Callers** use [`prepare_reference`] to get a checked [`PreparedReference`].
/// Dropping the factory or reference buffer after preparation never invalidates
/// the prepared cache.
pub trait PrepareReference: Metric {
    /// Owned cache, independent of the factory and preparation input lifetimes.
    type Prepared: WarmReference<Output = Self::Output> + 'static;
    /// Full wrapper/cache memory estimate; `None` means unknown.
    fn reference_memory(&self, _width: u32, _height: u32) -> Option<ReferenceMemory> {
        None
    }
    /// Pre-allocation resource plan for [`Self::warm_reference`].
    ///
    /// Default returns an unknown plan. `prepare_peak` is inclusive of
    /// `retained`; `eval_scratch` and `output` are normally zero on prepare
    /// plans because candidate evaluation is planned via
    /// [`WarmReference::plan_eval`].
    fn plan_prepare(&self, _query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        Ok(ResourcePlan::unknown(OperationKind::PrepareReference))
    }
    /// Native preparation hook; use [`prepare_reference`] for checked calls.
    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared>;
}
/// Reusable candidate scorer produced by [`PrepareReference`].
///
/// **Callers** normally interact with this through [`PreparedReference`], which
/// validates candidate dimensions, format, and outputs on every call.
///
/// Errors must leave the cache reusable (or refuse subsequent calls explicitly),
/// never return stale scores.
pub trait WarmReference {
    /// Same native assessment as the corresponding cold metric.
    type Output: Evaluation;
    /// Fixed scalar output descriptors emitted by this prepared reference, when
    /// known ahead of evaluation. Empty means dynamic or undeclared.
    fn score_specs(&self) -> &[ScoreSpec] {
        &[]
    }
    /// Common native diagnostic map descriptors available on request from this
    /// prepared reference, when known ahead of evaluation. Empty means no
    /// declared maps or dynamic maps.
    fn map_specs(&self) -> &[ScoreSpec] {
        &[]
    }
    /// Whether repeated evaluations with identical inputs/configuration agree.
    fn is_deterministic(&self) -> bool {
        false
    }
    /// Release reusable scratch without discarding persistent reference work.
    fn release_scratch(&mut self) {}
    /// Pre-allocation resource plan for evaluating one candidate against this
    /// already-prepared reference.
    ///
    /// `retained` must be zero so the parent cache (already charged once by
    /// [`PrepareReference::plan_prepare`]) is never double-counted.
    fn plan_eval(&self, _query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        Ok(ResourcePlan::unknown(OperationKind::WarmEvaluate))
    }
    /// Native candidate hook; checked wrappers also bind input interpretation.
    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;
    /// Invoke the consumer exactly once on success. The default borrows a local
    /// owned result; only native overrides can promise retained scratch reuse.
    /// Join workers before return. Consumer errors must propagate unchanged.
    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let output = self.evaluate(candidate, opts)?;
        consumer(&EvaluationRef::new(&output))
    }
    /// Thread-safe candidate scoring sharing this immutable reference cache without
    /// reusing `&mut self` scratch (enabling parallel candidate scoring across worker
    /// threads from one `Sync` prepared reference). Default refuses with
    /// [`ErrorKind::UnsupportedRequest`].
    fn evaluate_shared(
        &self,
        _candidate: &FrameView<'_>,
        _opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        fail(MetricError::new(ErrorKind::UnsupportedRequest))
    }
    /// Lending form of [`Self::evaluate_shared`]. The default delegates to
    /// `evaluate_shared`.
    fn with_evaluation_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let output = self.evaluate_shared(candidate, opts)?;
        consumer(&EvaluationRef::new(&output))
    }
}
/// Optional extension for scoring rectangular sub-regions (tiles) against an
/// already-prepared reference without recopying the reference crop.
///
/// **Callers** use [`PreparedReference::prepare_region`]. Multiple worker
/// threads can prepare and score regions concurrently from one `Sync` parent.
///
/// Note that region scores are **not** required to match cropping both images
/// and cold-scoring them, because implementations may reuse parent filter
/// context across tile borders. For exact full-frame incremental updates across
/// patch borders, see [`crate::PreparePatchSession`].
pub trait PrepareRegion: WarmReference {
    /// Evaluator borrowing parent cached reference data for the requested rectangle.
    type Region<'a>: WarmReference<Output = Self::Output>
    where
        Self: 'a;
    /// Region-specific memory estimate, or unknown.
    fn region_memory(&self, _width: u32, _height: u32) -> Option<ReferenceMemory> {
        None
    }
    /// Pre-allocation resource plan for [`Self::warm_region`].
    ///
    /// `retained` reports only incremental persistent state owned by the
    /// region itself (`zero` when borrowing the parent cache zero-copy).
    fn plan_region(
        &self,
        region: PixelRect,
        _query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        Ok(ResourcePlan::unknown(OperationKind::PrepareRegion {
            region,
        }))
    }
    /// Native parent-slicing hook; checked callers use
    /// [`PreparedReference::prepare_region`] for bounds and phase validation.
    fn warm_region<'a>(
        &'a self,
        region: PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>>;
}
#[track_caller]
pub(crate) fn admit_geometry(w: u32, h: u32, opts: EvalOpts<'_>) -> MetricResult<()> {
    opts.checkpoint()?;
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput));
    }
    if opts
        .max_pixels()
        .is_some_and(|n| u64::from(w) * u64::from(h) > n)
    {
        return fail(MetricError::new(ErrorKind::Resource));
    }
    if opts.map_request().is_invalid() {
        return fail(MetricError::new(ErrorKind::InvalidConfig));
    }
    if opts.skip_scores() && !opts.diagnostics() {
        return fail(
            MetricError::new(ErrorKind::InvalidConfig)
                .with_message("skip_scores requires a map request"),
        );
    }
    Ok(())
}
#[track_caller]
pub(crate) fn admit(v: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<()> {
    let (w, h) = v.size();
    admit_geometry(w, h, opts)?;
    crate::frame::admit_orientation(v)
}
// O(n²) comparisons deliberately trade repeated borrowed visits for zero heap
// allocation, including erased visitors. Implementations expose stable output sets.
#[track_caller]
pub(crate) fn validate(
    view: &EvaluationRef<'_>,
    opts: EvalOpts<'_>,
    size: (u32, u32),
) -> MetricResult<()> {
    let mut n = 0usize;
    let mut bad_keys = false;
    let mut bad_values = false;
    view.visit_scores(|s| {
        n += 1;
        bad_keys |= s.spec.key().is_empty();
        bad_values |=
            !s.value.is_finite() && !(s.value == f64::INFINITY && s.spec.positive_infinity());
    });
    if n > 1 && !bad_keys {
        view.visit_scores(|s| {
            let mut occurrences = 0;
            view.visit_scores(|t| {
                occurrences += usize::from(s.spec.key() == t.spec.key());
            });
            bad_keys |= occurrences != 1;
        });
    }
    if bad_keys {
        return fail(
            MetricError::new(ErrorKind::Internal).with_message("empty or duplicate output key"),
        );
    }
    let allow_empty_scores = opts.skip_scores() && opts.diagnostics();
    if (n == 0 && !allow_empty_scores) || bad_values {
        return fail(
            MetricError::new(ErrorKind::Internal).with_message("empty or invalid native score set"),
        );
    }
    let mut found = false;
    let mut map_count = 0usize;
    let mut bad_geometry = false;
    view.visit_maps(|m| {
        map_count += 1;
        let mut occurrences = 0;
        view.visit_maps(|t| {
            occurrences += usize::from(m.spec.key() == t.spec.key());
        });
        bad_keys |= m.spec.key().is_empty() || occurrences != 1;
        bad_geometry |= (m.grid.input_width(), m.grid.input_height()) != size;
        if let MapRequest::Named(key) = opts.map_request() {
            found |= key == m.spec.key();
        }
    });
    if bad_keys {
        return fail(
            MetricError::new(ErrorKind::Internal).with_message("empty or duplicate output key"),
        );
    }
    if bad_geometry {
        return fail(MetricError::new(ErrorKind::Internal).with_message("invalid native map view"));
    }
    match opts.map_request() {
        MapRequest::Named(_) if !found => return fail(MetricError::new(ErrorKind::NoMap)),
        MapRequest::NamedSet(keys) => {
            for &req in keys {
                let mut found_req = false;
                view.visit_maps(|m| {
                    found_req |= m.spec.key() == req;
                });
                if !found_req {
                    return fail(MetricError::new(ErrorKind::NoMap));
                }
            }
        }
        MapRequest::Native if n == 0 && map_count == 0 => {
            return fail(MetricError::new(ErrorKind::NoMap));
        }
        _ => {}
    }
    opts.checkpoint()
}
#[track_caller]
pub(crate) fn operation<T>(
    opts: EvalOpts<'_>,
    label: &'static str,
    work: impl FnOnce(EvalOpts<'_>) -> MetricResult<T>,
) -> MetricResult<T> {
    // Non-reporting pulses (`NoPulse`, `StopOnly`) bypass `how_far::Stages` so
    // checked scoring and reference/region preparation incur zero wrapper heap
    // allocations while keeping all `opts.checkpoint()` cancellation checks.
    if !opts.pulse().may_report() {
        return work(opts).at();
    }
    let mut stages = how_far::Stages::new(
        opts.pulse(),
        &[how_far::PhaseSpec::new(label, 1, how_far::Total::Unknown)],
    );
    let result = stages.run_classified(crate::is_stopped, |pulse| work(opts.with_pulse(pulse)));
    stages.complete_classified(result, crate::is_stopped).at()
}
/// Checked prepared reference cache for scoring multiple candidates against one
/// reference image.
///
/// Construct with [`prepare_reference`], then call [`Self::score`] (single
/// thread) or [`Self::score_shared`] (parallel threads when `P: Sync`).
/// Candidates must match the reference's dimensions, pixel format, and color
/// space, while row strides may vary freely.
pub struct PreparedReference<P> {
    binding: FrameBinding,
    inner: P,
}
impl<P> PreparedReference<P> {
    pub(crate) fn binding(&self) -> &FrameBinding {
        &self.binding
    }
    pub(crate) fn inner(&self) -> &P {
        &self.inner
    }
}
impl<P: WarmReference> PreparedReference<P> {
    /// Prepared reference dimensions in storage pixels.
    pub fn size(&self) -> (u32, u32) {
        self.binding.size()
    }
    /// Fixed scalar output descriptors emitted by this prepared reference, when
    /// declared by the underlying [`WarmReference`].
    pub fn score_specs(&self) -> &[ScoreSpec] {
        self.inner.score_specs()
    }
    /// Common native diagnostic map descriptors available on request from this
    /// prepared reference, when declared by the underlying [`WarmReference`].
    pub fn map_specs(&self) -> &[ScoreSpec] {
        self.inner.map_specs()
    }
    /// Pre-allocation [`FrameSpec`] describing the bound reference geometry,
    /// layout, and color interpretation.
    pub fn bound_frame_spec(&self) -> FrameSpec {
        self.binding.to_frame_spec()
    }
    /// Pre-allocation resource plan for scoring a candidate against this
    /// prepared reference. Validates candidate dimensions, format, orientation,
    /// and query limits against the bound reference before calling
    /// [`WarmReference::plan_eval`].
    #[track_caller]
    pub fn plan_score(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let cand = query.effective_candidate();
        admit_spec_query(cand, query)?;
        self.binding.admit_spec(cand)?;
        self.inner.plan_eval(query).at()
    }
    /// Score `candidate` against this prepared reference.
    ///
    /// Validates candidate dimensions, format, orientation, limits, and
    /// returned outputs before returning. Row strides may differ from the
    /// reference.
    #[track_caller]
    pub fn score(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<P::Output> {
        operation(opts, "score prepared image", |opts| {
            admit(candidate, opts)?;
            self.binding.admit(candidate)?;
            let out = self.inner.evaluate(candidate, opts).at()?;
            validate(&EvaluationRef::new(&out), opts, candidate.size())?;
            Ok(out)
        })
    }
    /// Validate borrowed native output and exactly-once invocation. A callback
    /// failure keeps its original error/trace even if native code catches it.
    /// Commit consumer side effects only after this method succeeds.
    #[track_caller]
    pub fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        operation(opts, "inspect prepared image", |opts| {
            admit(candidate, opts)?;
            self.binding.admit(candidate)?;
            let mut calls = 0;
            let mut callback_error = None;
            let result = self.inner.with_evaluation(candidate, opts, &mut |view| {
                calls += 1;
                if calls != 1 {
                    return fail(MetricError::new(ErrorKind::Internal));
                }
                let result = validate(view, opts, candidate.size()).and_then(|()| consumer(view));
                if let Err(e) = result {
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
            opts.checkpoint()
        })
    }
    /// Thread-safe candidate scoring sharing this immutable reference cache (`&self`),
    /// admitting candidate interpretation and validating the native assessment.
    #[track_caller]
    pub fn score_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<P::Output> {
        operation(opts, "score prepared image", |opts| {
            admit(candidate, opts)?;
            self.binding.admit(candidate)?;
            let out = self.inner.evaluate_shared(candidate, opts).at()?;
            validate(&EvaluationRef::new(&out), opts, candidate.size())?;
            Ok(out)
        })
    }
    /// Lending form of [`Self::score_shared`], validating borrowed native output and
    /// exactly-once invocation.
    #[track_caller]
    pub fn with_evaluation_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        operation(opts, "inspect prepared image", |opts| {
            admit(candidate, opts)?;
            self.binding.admit(candidate)?;
            let mut calls = 0;
            let mut callback_error = None;
            let result = self
                .inner
                .with_evaluation_shared(candidate, opts, &mut |view| {
                    calls += 1;
                    if calls != 1 {
                        return fail(MetricError::new(ErrorKind::Internal));
                    }
                    let result =
                        validate(view, opts, candidate.size()).and_then(|()| consumer(view));
                    if let Err(e) = result {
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
            opts.checkpoint()
        })
    }
}
impl<P: PrepareRegion> PreparedReference<P> {
    /// Pre-allocation resource plan for [`Self::prepare_region`], checking
    /// region bounds, subsampling geometry, and pixel limits first.
    #[track_caller]
    pub fn plan_region(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        self.binding.admit_region_rect(region, query)?;
        self.inner.plan_region(region, query).at()
    }
    /// Create a region scorer for `region` that borrows this prepared reference
    /// without recopying the reference pixels.
    ///
    /// Checks non-empty bounds, coordinate overflow, pixel limits, and planar
    /// subsampling alignment. Candidates passed to the returned region scorer
    /// must match `(region.width, region.height)` and the derived subsampling
    /// phase.
    #[track_caller]
    pub fn prepare_region(
        &self,
        region: PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<PreparedReference<P::Region<'_>>> {
        operation(opts, "prepare reference region", |opts| {
            let binding = self.binding.region(region, opts)?;
            let inner = self.inner.warm_region(region, opts).at()?;
            opts.checkpoint()?;
            Ok(PreparedReference { binding, inner })
        })
    }
}
impl<P: WarmReference> WarmReference for PreparedReference<P> {
    type Output = P::Output;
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
        Self::plan_score(self, query)
    }
    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.score(candidate, opts)
    }
    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        Self::with_evaluation(self, candidate, opts, consumer)
    }
    fn evaluate_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.score_shared(candidate, opts)
    }
    fn with_evaluation_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        Self::with_evaluation_shared(self, candidate, opts, consumer)
    }
}
impl<P: PrepareRegion> PrepareRegion for PreparedReference<P> {
    type Region<'a>
        = PreparedReference<P::Region<'a>>
    where
        P: 'a;
    fn region_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        self.inner.region_memory(w, h)
    }
    fn plan_region(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        Self::plan_region(self, region, query)
    }
    fn warm_region<'a>(
        &'a self,
        region: PixelRect,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Region<'a>> {
        self.prepare_region(region, opts)
    }
}
/// Checked pre-allocation resource plan for [`prepare_reference`].
///
/// Validates non-zero dimensions, identity orientation, pixel limits, and map
/// keys before invoking [`PrepareReference::plan_prepare`].
#[track_caller]
pub fn plan_prepare<M: PrepareReference + ?Sized>(
    metric: &M,
    query: &ResourceQuery<'_>,
) -> MetricResult<ResourcePlan> {
    admit_spec_query(query.reference(), query)?;
    metric.plan_prepare(query).at()
}
/// Checked pre-allocation resource plan for one-shot [`score`].
///
/// Validates non-zero matching reference/candidate dimensions, identity
/// orientation, pixel limits, and map keys before invoking
/// [`Metric::plan_resources`].
#[track_caller]
pub fn plan_score<M: Metric + ?Sized>(
    metric: &M,
    query: &ResourceQuery<'_>,
) -> MetricResult<ResourcePlan> {
    admit_spec_query(query.reference(), query)?;
    let cand = query.effective_candidate();
    admit_spec_query(cand, query)?;
    if query.reference().size() != cand.size() {
        return fail(MetricError::new(ErrorKind::DimensionMismatch));
    }
    metric.plan_resources(query).at()
}
/// Checked pre-allocation resource plan for [`score_image`].
#[track_caller]
pub fn plan_score_image<M: crate::NoReferenceMetric + ?Sized>(
    metric: &M,
    query: &ResourceQuery<'_>,
) -> MetricResult<ResourcePlan> {
    admit_spec_query(query.reference(), query)?;
    metric.plan_image_resources(query).at()
}

/// Precompute reusable work for `reference` so you can score many candidates
/// against it quickly.
///
/// Checks geometry, orientation, pixel caps, and cancellation, and binds the
/// reference's format and dimensions into the returned [`PreparedReference`].
/// Dropping `metric` or the `reference` buffer afterward does not invalidate
/// the prepared cache.
#[track_caller]
pub fn prepare_reference<M: PrepareReference + ?Sized>(
    metric: &M,
    reference: &FrameView<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<PreparedReference<M::Prepared>> {
    operation(opts, "prepare image reference", |opts| {
        admit(reference, opts)?;
        let binding = FrameBinding::new(reference)?;
        let inner = metric.warm_reference(reference, opts).at()?;
        opts.checkpoint()?;
        Ok(PreparedReference { binding, inner })
    })
}
/// Compare a `candidate` image against a `reference` image using `metric`.
///
/// This is the standard entry point for one-shot full-reference scoring. It
/// validates that both images have matching non-zero dimensions and identity
/// orientation, enforces [`EvalOpts`] limits and cancellation, and checks that
/// the returned [`Evaluation`] has valid unique score keys and map geometry.
#[track_caller]
pub fn score<M: Metric + ?Sized>(
    metric: &mut M,
    reference: &FrameView<'_>,
    candidate: &FrameView<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<M::Output> {
    operation(opts, "score image pair", |opts| {
        admit(reference, opts)?;
        admit(candidate, opts)?;
        if reference.size() != candidate.size() {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let out = metric.evaluate(reference, candidate, opts).at()?;
        validate(&EvaluationRef::new(&out), opts, candidate.size())?;
        Ok(out)
    })
}
/// Score a single `image` with a [`crate::NoReferenceMetric`].
///
/// Validates non-zero dimensions, identity orientation, [`EvalOpts`] limits
/// and cancellation, and returned score/map keys and geometry.
#[track_caller]
pub fn score_image<M: crate::NoReferenceMetric + ?Sized>(
    metric: &mut M,
    image: &FrameView<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<M::Output> {
    operation(opts, "score one image", |opts| {
        admit(image, opts)?;
        let out = metric.evaluate_image(image, opts).at()?;
        validate(&EvaluationRef::new(&out), opts, image.size())?;
        Ok(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Direction, ErasedEvaluation, MapGrid, MapView, Score, ScoreSpec};
    use alloc::{format, vec::Vec};
    use zenpixels::{PlaneFormat, PlaneRole, PlaneView, SampleType};
    struct Outputs(Vec<ScoreSpec>);
    impl Evaluation for Outputs {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            self.0.iter().map(|s| Score::new(s, 0.0))
        }
        fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
            static CELL: [f32; 1] = [0.0];
            self.0.iter().map(|s| {
                MapView::new(
                    s,
                    PlaneView::from_samples(
                        &CELL,
                        1,
                        1,
                        PlaneFormat::new(PlaneRole::Y, SampleType::F32),
                    )
                    .unwrap(),
                    MapGrid::new(1, 1).unwrap(),
                )
            })
        }
    }
    #[test]
    fn output_key_validation_allocates_zero_for_large_typed_and_erased_sets() {
        let outputs = Outputs(
            (0..130)
                .map(|i| ScoreSpec::new("native", Direction::Lower).with_key(format!("native-{i}")))
                .collect(),
        );
        let info = allocation_counter::measure(|| {
            validate(
                &EvaluationRef::new(&outputs),
                EvalOpts::new().with_map("native-129"),
                (1, 1),
            )
            .unwrap()
        });
        assert_eq!(info.count_total, 0);
        let erased = ErasedEvaluation::new(outputs);
        let info = allocation_counter::measure(|| {
            validate(
                &EvaluationRef::new(&erased),
                EvalOpts::new().with_maps(&["native-0", "native-129"]),
                (1, 1),
            )
            .unwrap()
        });
        assert_eq!(info.count_total, 0);
    }

    struct MapsOnly(Vec<ScoreSpec>);
    impl Evaluation for MapsOnly {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            core::iter::empty()
        }
        fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
            static CELL: [f32; 1] = [0.5];
            self.0.iter().map(|s| {
                MapView::new(
                    s,
                    PlaneView::from_samples(
                        &CELL,
                        1,
                        1,
                        PlaneFormat::new(PlaneRole::Y, SampleType::F32),
                    )
                    .unwrap(),
                    MapGrid::new(1, 1).unwrap(),
                )
            })
        }
    }

    #[test]
    fn skip_scores_and_named_set_contracts() {
        let specs = alloc::vec![
            ScoreSpec::new(crate::DIAGNOSTIC_DETAIL_LOSS_KEY, Direction::Lower)
                .with_perfect(0.0)
                .with_map_normalization(crate::MapNormalization::DiagnosticField),
            ScoreSpec::new(crate::DIAGNOSTIC_ARTIFACT_KEY, Direction::Lower)
                .with_perfect(0.0)
                .with_map_normalization(crate::MapNormalization::DiagnosticField),
        ];
        let only = MapsOnly(specs);
        let keys = [
            crate::DIAGNOSTIC_DETAIL_LOSS_KEY,
            crate::DIAGNOSTIC_ARTIFACT_KEY,
        ];
        // Normal mode rejects empty scores.
        assert_eq!(
            validate(
                &EvaluationRef::new(&only),
                EvalOpts::new().with_maps(&keys),
                (1, 1)
            )
            .unwrap_err()
            .error()
            .kind(),
            ErrorKind::Internal
        );
        // Map-only mode accepts 0 scores when requested maps are present.
        validate(
            &EvaluationRef::new(&only),
            EvalOpts::new().with_maps_only(&keys),
            (1, 1),
        )
        .unwrap();
        validate(
            &EvaluationRef::new(&only),
            EvalOpts::new().with_native_map_only(),
            (1, 1),
        )
        .unwrap();
        // Missing key in NamedSet fails with NoMap.
        assert_eq!(
            validate(
                &EvaluationRef::new(&only),
                EvalOpts::new().with_maps_only(&[crate::DIAGNOSTIC_DETAIL_LOSS_KEY, "missing"]),
                (1, 1),
            )
            .unwrap_err()
            .error()
            .kind(),
            ErrorKind::NoMap
        );
        // Empty score + empty map fails Native map-only.
        let empty = MapsOnly(Vec::new());
        assert_eq!(
            validate(
                &EvaluationRef::new(&empty),
                EvalOpts::new().with_native_map_only(),
                (1, 1),
            )
            .unwrap_err()
            .error()
            .kind(),
            ErrorKind::NoMap
        );
        // Invalid configs rejected at admission.
        assert_eq!(
            admit_geometry(1, 1, EvalOpts::new().with_skip_scores(true))
                .unwrap_err()
                .error()
                .kind(),
            ErrorKind::InvalidConfig
        );
        assert_eq!(
            admit_geometry(1, 1, EvalOpts::new().with_maps(&[]))
                .unwrap_err()
                .error()
                .kind(),
            ErrorKind::InvalidConfig
        );
        assert_eq!(
            admit_geometry(1, 1, EvalOpts::new().with_maps(&["detail_loss", ""]))
                .unwrap_err()
                .error()
                .kind(),
            ErrorKind::InvalidConfig
        );
        let req = MapRequest::NamedSet(&keys);
        assert!(req.wants_key("detail_loss"));
        assert!(req.wants_key("artifact"));
        assert!(!req.wants_key("masking"));
    }

    #[cfg(feature = "implementer-helpers")]
    #[test]
    fn helpers_from_maps_and_simple_rgb_metric() {
        use crate::helpers::{Assessment, MapData, SimpleRgbMetric, validate_map_request};
        let keys = [
            crate::DIAGNOSTIC_DETAIL_LOSS_KEY,
            crate::DIAGNOSTIC_ARTIFACT_KEY,
        ];
        validate_map_request(EvalOpts::new().with_maps(&keys), keys).unwrap();
        assert_eq!(
            validate_map_request(EvalOpts::new().with_maps(&["detail_loss", "missing"]), keys,)
                .unwrap_err()
                .error()
                .kind(),
            ErrorKind::NoMap
        );
        let map = MapData::new(
            ScoreSpec::new(crate::DIAGNOSTIC_DETAIL_LOSS_KEY, Direction::Lower),
            alloc::vec![0.25],
            (1, 1),
            1,
            MapGrid::new(1, 1).unwrap(),
        )
        .unwrap();
        let a = Assessment::from_maps(alloc::vec![map]).unwrap();
        assert_eq!(a.scores().count(), 0);
        assert_eq!(a.maps().count(), 1);

        let mut m = SimpleRgbMetric::new(
            "l1_rgb",
            ScoreSpec::new("l1", Direction::Lower).with_perfect(0.0),
            |_w, _h, r, c| {
                r.iter()
                    .zip(c)
                    .map(|(a, b)| {
                        f64::from((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs())
                    })
                    .sum::<f64>()
                    / (r.len() * 3) as f64
            },
        )
        .with_symmetric(true);
        assert!(m.is_symmetric());
        let r_buf = [0u8, 128, 255];
        let c_buf = [0u8, 128, 255];
        let r = FrameView::from(
            zenpixels::PixelView::from_bytes(&r_buf, 1, 1, &zenpixels::formats::RGB8_SRGB).unwrap(),
        );
        let c = FrameView::from(
            zenpixels::PixelView::from_bytes(&c_buf, 1, 1, &zenpixels::formats::RGB8_SRGB).unwrap(),
        );
        let ev = score(&mut m, &r, &c, EvalOpts::new()).unwrap();
        assert_eq!(ev.primary_score().unwrap().value, 0.0);
        let prep = prepare_reference(&m, &r, EvalOpts::new()).unwrap();
        let ev2 = prep.score_shared(&c, EvalOpts::new()).unwrap();
        assert_eq!(ev2.primary_score().unwrap().value, 0.0);

        // Linear-HDR admission: SDR-only refuses HDR metadata & DiffuseWhite; with_linear_hdr accepts them.
        let hdr_color = zenpixels::ColorSpace::rgb(
            zenpixels::Primaries::Bt2020,
            zenpixels::Transfer::Linear,
            zenpixels::SignalRange::Full,
            zenpixels::AlphaMode::None,
            Some(zenpixels::DiffuseWhite::BT2408),
        );
        let hdr_fmt =
            zenpixels::PixelFormat::new(zenpixels::SampleLayout::RGBF32, hdr_color).unwrap();
        let hdr_meta =
            zenpixels::HdrMetadata::new(Some(zenpixels::ContentLightLevel::new(1000, 400)), None);
        let hdr_px: [f32; 4] = [2.5, 1.5, 0.5, f32::NAN]; // trailing NaN in stride gutter
        let hdr_bytes = bytemuck::cast_slice(&hdr_px);
        let hdr_view = FrameView::from(
            zenpixels::PixelView::new(hdr_bytes, 1, 1, 16, &hdr_fmt)
                .unwrap()
                .with_hdr(hdr_meta),
        );
        assert_eq!(
            score(&mut m, &hdr_view, &hdr_view, EvalOpts::new())
                .err()
                .unwrap()
                .error()
                .kind(),
            ErrorKind::UnsupportedInput
        );
        let mut m_hdr = m.clone().with_linear_hdr(zenpixels::DiffuseWhite::BT2408);
        assert_eq!(
            m_hdr.id().config_value("hdr_diffuse_white_nits"),
            Some("203")
        );
        let ev_hdr = score(&mut m_hdr, &hdr_view, &hdr_view, EvalOpts::new()).unwrap();
        assert_eq!(ev_hdr.primary_score().unwrap().value, 0.0);
        // DiffuseWhite anchor normalization (100 nits vs 203 nits anchor).
        let dw100 = zenpixels::DiffuseWhite::new(100.0).unwrap();
        let mut m_val = SimpleRgbMetric::new(
            "mean_r",
            ScoreSpec::new("mean_r", Direction::Unordered),
            |_w, _h, r, _c| f64::from(r[0][0]),
        )
        .with_linear_hdr(zenpixels::DiffuseWhite::BT2408);
        let bt709_100 = zenpixels::PixelFormat::new(
            zenpixels::SampleLayout::RGBF32,
            zenpixels::ColorSpace::rgb(
                zenpixels::Primaries::Bt709,
                zenpixels::Transfer::Linear,
                zenpixels::SignalRange::Full,
                zenpixels::AlphaMode::None,
                Some(dw100),
            ),
        )
        .unwrap();
        let one_px: [f32; 3] = [2.03, 0.0, 0.0];
        let v100 = FrameView::from(
            zenpixels::PixelView::from_bytes(bytemuck::cast_slice(&one_px), 1, 1, &bt709_100)
                .unwrap(),
        );
        let scaled = score(&mut m_val, &v100, &v100, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        assert!((scaled - 1.0).abs() < 1e-5, "got {scaled}");
        // PQ remains refused (non-linear HDR).
        let pq_fmt = zenpixels::PixelFormat::new(
            zenpixels::SampleLayout::RGBF32,
            zenpixels::ColorSpace::rgb(
                zenpixels::Primaries::Bt2020,
                zenpixels::Transfer::Pq,
                zenpixels::SignalRange::Full,
                zenpixels::AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        let pq_view = FrameView::from(
            zenpixels::PixelView::from_bytes(bytemuck::cast_slice(&one_px), 1, 1, &pq_fmt).unwrap(),
        );
        assert_eq!(
            score(&mut m_hdr, &pq_view, &pq_view, EvalOpts::new())
                .err()
                .unwrap()
                .error()
                .kind(),
            ErrorKind::UnsupportedInput
        );
    }
}
