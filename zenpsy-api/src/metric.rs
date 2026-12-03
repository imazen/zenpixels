//! Typed comparisons and optional reusable reference work.
use crate::{ErrorKind, Evaluation, MetricError, MetricId, MetricResult, fail};
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroUsize;
use how_far::{Complete, NoPulse, Pulse, Stop};
use whereat::ResultAtExt as _;
use zenpixels::{PixelFormat, PixelRect, PixelView};
/// Explicit native diagnostic request. Named and all-map requests require
/// matching common [`crate::MapView`]s; absence is an error, never successful
/// empty output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MapRequest<'a> {
    /// Score-only work.
    None,
    /// Native diagnostics; richer native results may omit common map views.
    Native,
    /// A specific common map, in its native units and placement.
    Named(&'a str),
    /// All common native maps published by the metric (such as multi-level
    /// spatial pyramids), in their native units and placement.
    All,
}

/// Operation-local controls. Diagnostic arrays are off by default.
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct EvalOpts<'a> {
    /// Cancellation/progress, never retained beyond the operation.
    pulse: &'a dyn Pulse,
    /// Active-pixel ceiling per input, excluding native scratch.
    max_pixels: Option<u64>,
    /// Optional upper bound on internal worker threads for this operation.
    max_threads: Option<NonZeroUsize>,
    maps: MapRequest<'a>,
}
impl fmt::Debug for EvalOpts<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EvalOpts")
            .field("maps", &self.maps)
            .field("max_pixels", &self.max_pixels)
            .field("max_threads", &self.max_threads)
            .finish_non_exhaustive()
    }
}
impl Default for EvalOpts<'_> {
    fn default() -> Self {
        Self::new()
    }
}
impl<'a> EvalOpts<'a> {
    /// Score-only work, without a cancellation source, pixel ceiling, or
    /// thread cap.
    pub const fn new() -> EvalOpts<'static> {
        EvalOpts {
            pulse: &NoPulse,
            max_pixels: None,
            max_threads: None,
            maps: MapRequest::None,
        }
    }
    /// Opt into native diagnostic arrays. The caller bounds the witness set
    /// and storage budget. Unsupported diagnostics must be refused.
    pub const fn with_native_map(mut self) -> Self {
        self.maps = MapRequest::Native;
        self
    }
    /// Require all common native maps published by the metric (for example,
    /// every scale of a multi-level spatial pyramid). Metrics that publish no
    /// common maps fail with [`ErrorKind::NoMap`].
    pub const fn with_all_maps(mut self) -> Self {
        self.maps = MapRequest::All;
        self
    }
    pub(crate) const fn without_diagnostics(mut self) -> Self {
        self.maps = MapRequest::None;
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
            max_threads: self.max_threads,
            maps: MapRequest::Named(key),
        }
    }
    /// Requested diagnostic selection.
    pub const fn map_request(&self) -> MapRequest<'a> {
        self.maps
    }
    /// Whether diagnostics were explicitly requested.
    pub const fn diagnostics(&self) -> bool {
        !matches!(self.maps, MapRequest::None)
    }
    /// Replace operation-local observation; never complete its parent.
    pub fn with_pulse<'b>(self, pulse: &'b dyn Pulse) -> EvalOpts<'b>
    where
        'a: 'b,
    {
        EvalOpts {
            pulse,
            max_pixels: self.max_pixels,
            max_threads: self.max_threads,
            maps: self.maps,
        }
    }
    /// Limit active pixels per input.
    pub const fn with_max_pixels(mut self, limit: u64) -> Self {
        self.max_pixels = Some(limit);
        self
    }
    /// Cap internal worker parallelism for this operation (e.g.
    /// `NonZeroUsize::MIN` for single-threaded execution inside an outer
    /// parallel loop).
    pub const fn with_max_threads(mut self, limit: NonZeroUsize) -> Self {
        self.max_threads = Some(limit);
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
    /// Upper bound on internal worker threads, when configured.
    pub const fn max_threads(&self) -> Option<NonZeroUsize> {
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
/// Pre-allocation memory estimate (in bytes) for preparing and evaluating a
/// reusable reference at a given image size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ReferenceMemory {
    /// Bytes retained by the prepared reference across candidate evaluations.
    persistent_bytes: u64,
    /// Optional peak transient scratch bytes during preparation or evaluation.
    eval_scratch_bytes: Option<u64>,
}
impl ReferenceMemory {
    /// Estimate with known persistent reference storage and unknown scratch.
    pub const fn new(persistent_bytes: u64) -> Self {
        Self {
            persistent_bytes,
            eval_scratch_bytes: None,
        }
    }
    /// Record optional peak transient scratch bytes during preparation or
    /// evaluation.
    #[must_use]
    pub const fn with_eval_scratch_bytes(mut self, bytes: u64) -> Self {
        self.eval_scratch_bytes = Some(bytes);
        self
    }
    /// Bytes retained by the prepared reference across candidate evaluations.
    pub const fn persistent_bytes(self) -> u64 {
        self.persistent_bytes
    }
    /// Optional peak transient scratch bytes during preparation or evaluation.
    pub const fn eval_scratch_bytes(self) -> Option<u64> {
        self.eval_scratch_bytes
    }
    /// Conservative peak bytes (`persistent + scratch`) using saturating
    /// addition when transient scratch is known; `None` otherwise.
    pub const fn peak_bytes(self) -> Option<u64> {
        match self.eval_scratch_bytes {
            Some(scratch) => Some(self.persistent_bytes.saturating_add(scratch)),
            None => None,
        }
    }
}

/// Advisory hint naming a metric's preferred native input domain.
///
/// Multi-metric orchestrators (such as perceptual encoder loops) may use this
/// to convert each candidate image at most once per domain and to avoid lossy
/// 8-bit quantization for float-native metrics. Metrics must still validate
/// and explicitly refuse unsupported inputs at evaluation time.
///
/// [`Self::LinearRgbF32Planar`] (physical linear RGB with explicit
/// `ColorSpace` primaries and `diffuse_white`) is the canonical shared float
/// interchange domain: perceptual metrics define opsin/XYB transforms
/// differently (different matrices, cube-root biases, and intensity scales),
/// so no single generic XYB domain is assumed across metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InputDomain {
    /// Planar linear-light `f32` RGB (e.g. Butteraugli, Zensim, SSIMULACRA2).
    LinearRgbF32Planar,
    /// Packed interleaved linear-light `f32` RGB/RGBA.
    LinearRgbF32Packed,
    /// Planar continuous sRGB-encoded `f32` RGB (unquantized OETF).
    SrgbF32Planar,
    /// Packed interleaved continuous sRGB-encoded `f32` RGB/RGBA.
    SrgbF32Packed,
    /// Packed interleaved 8-bit sRGB RGB/RGBA.
    SrgbU8Packed,
    /// Planar YCbCr (any bit depth or subsampling).
    YcbcrPlanar,
}

/// Configured full-reference metric over actual strided, colour-described
/// inputs. Reject unsupported precision, alpha and HDR interpretation explicitly.
pub trait Metric {
    /// Native structured assessment; no mandatory erasure or boxing.
    type Output: Evaluation;
    /// Effective scoring configuration and actual implementation provenance.
    fn id(&self) -> MetricId;
    /// Optional stable key of the headline scalar in [`Evaluation::scores`].
    /// When `None`, callers may fall back to [`Evaluation::primary_score`] or
    /// require an explicit key.
    fn headline_score_key(&self) -> Option<&str> {
        None
    }
    /// Optional stable key of the primary common spatial map requestable via
    /// [`EvalOpts::with_map`]. Discovery does not by itself qualify a map for
    /// a particular encoder steering policy.
    fn primary_map_key(&self) -> Option<&str> {
        None
    }
    /// Optional preferred native input domain, for callers coordinating
    /// multiple metrics over shared candidate buffers.
    fn preferred_input_domain(&self) -> Option<InputDomain> {
        None
    }
    /// Optional ordered list of native input domains accepted without caller
    /// fallback, from most preferred to least preferred.
    ///
    /// Multi-metric orchestrators (such as perceptual encoder loops) may
    /// intersect their native reconstructed domain with each metric's accepted
    /// domains so each candidate is converted at most once per shared domain.
    /// Defaults to `&[]` (callers may fall back to
    /// [`Self::preferred_input_domain`]).
    fn accepted_input_domains(&self) -> &[InputDomain] {
        &[]
    }
    /// Native comparison. Poll controls and join owned workers before return.
    /// Use [`score`] for admission and returned-score checks.
    fn evaluate(
        &mut self,
        reference: &PixelView<'_>,
        candidate: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;
}
/// Optional actual reference precomputation, never implicit cold replay.
pub trait PrepareReference: Metric {
    /// Retained work may borrow the scorer, but not the input or preparation
    /// pulse. Each subsequent evaluation receives fresh controls.
    type Prepared<'a>: WarmReference<Output = Self::Output>
    where
        Self: 'a;
    /// Optional pre-allocation memory estimate for preparing a `width × height`
    /// packed reference, for caller memory budgets.
    fn warm_reference_memory(&self, _width: u32, _height: u32) -> Option<ReferenceMemory> {
        None
    }
    /// Prepare work preserving cold-result scalar bits.
    fn warm_reference(
        &mut self,
        reference: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared<'_>>;
}
/// Native prepared work. Errors leave it reusable or make later calls refuse;
/// never return stale results after failure.
///
/// Implementations should honor [`EvalOpts::map_request`] **per evaluation
/// call** rather than baking diagnostic map generation into reference
/// preparation, so iterative encoder loops can run score-only evaluations
/// (`MapRequest::None`, without allocating maps) and request maps only on
/// steering iterations. Cheap secondary scalar aggregations (such as alternate
/// p-norms alongside a headline scalar) should still be populated under
/// `MapRequest::None` so callers can read them via [`Evaluation::score`]
/// without requesting a map.
pub trait WarmReference {
    /// Same structured result as the corresponding cold scorer.
    type Output: Evaluation;
    /// Whether repeated evaluations of bit-identical candidate pixels return
    /// bit-identical outputs with no call-dependent side effects.
    ///
    /// Defaults to `false` so stateful or non-deterministic backends never opt
    /// into fixed-point early stops implicitly.
    fn is_deterministic(&self) -> bool {
        false
    }
    /// Optional spatial receptive-field radius (in full-resolution input
    /// pixels) around a modified region needed for a cropped evaluation to
    /// match local full-frame deltas.
    ///
    /// Returns `None` when unknown or when the metric has global data-dependent
    /// coupling across the whole frame.
    fn halo_radius_px(&self) -> Option<u32> {
        None
    }
    /// Score with fresh operation-local controls.
    fn evaluate(
        &mut self,
        candidate: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output>;
}
/// Optional crop/region preparation derived from an already-prepared packed
/// full-frame reference.
///
/// Taking `&self` allows outer-parallel callers (such as tile/group RDO loops)
/// to prepare independent per-thread crop evaluators concurrently when
/// `Self: Sync`, while inheriting full-frame scale or viewing context (such as
/// an auto-selected downscale factor) or borrowing sliced precomputed buffers.
pub trait PrepareCrop: WarmReference {
    /// Prepared crop evaluator. Implementations that own independent crop state
    /// ignore `'a`; implementations that slice parent precomputed buffers may
    /// borrow `&'a self`.
    type CropPrepared<'a>: WarmReference<Output = Self::Output>
    where
        Self: 'a;
    /// Optional pre-allocation memory estimate for preparing one
    /// `crop_width × crop_height` packed crop (for bounding concurrent crop
    /// workers).
    fn warm_crop_memory(&self, _crop_width: u32, _crop_height: u32) -> Option<ReferenceMemory> {
        None
    }
    /// Prepare a warm evaluator for `crop` located at `region` within the
    /// bound full-frame reference.
    ///
    /// Callers inside an outer parallel loop should pass
    /// `EvalOpts::with_max_threads(NonZeroUsize::MIN)`.
    fn warm_crop(
        &self,
        region: PixelRect,
        crop: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::CropPrepared<'_>>;
}
/// Checked prepared work with retained geometry and pixel format, and no
/// per-call identity copies.
pub struct PreparedReference<P> {
    size: (u32, u32),
    format: PixelFormat,
    inner: P,
}
impl<P: WarmReference> PreparedReference<P> {
    /// Dimensions `(width, height)` bound at reference preparation.
    pub const fn size(&self) -> (u32, u32) {
        self.size
    }
    /// Pixel layout and colour interpretation bound at reference preparation.
    pub fn format(&self) -> &PixelFormat {
        &self.format
    }
    /// Whether repeated evaluations of bit-identical candidate pixels return
    /// bit-identical outputs with no call-dependent side effects.
    pub fn is_deterministic(&self) -> bool {
        self.inner.is_deterministic()
    }
    /// Optional spatial receptive-field radius (in full-resolution input
    /// pixels) around a modified region.
    pub fn halo_radius_px(&self) -> Option<u32> {
        self.inner.halo_radius_px()
    }
    /// Check candidate dimensions and format and return a validated native
    /// assessment.
    #[track_caller]
    pub fn score(&mut self, image: &PixelView<'_>, opts: EvalOpts<'_>) -> MetricResult<P::Output> {
        operation(opts, "score prepared image", |opts| {
            admit(image, opts)?;
            if (image.width(), image.height()) != self.size {
                return fail(MetricError::new(ErrorKind::DimensionMismatch));
            }
            if image.format() != &self.format {
                return fail(
                    MetricError::new(ErrorKind::UnsupportedInput)
                        .with_message("prepared packed format changed"),
                );
            }
            let result = self.inner.evaluate(image, opts).at()?;
            validate(&result)?;
            validate_maps(&result, image.width(), image.height(), opts)?;
            opts.checkpoint()?;
            Ok(result)
        })
    }
}
impl<P: PrepareCrop> PreparedReference<P> {
    /// Optional pre-allocation memory estimate for preparing one
    /// `crop_width × crop_height` packed crop.
    pub fn crop_memory(&self, crop_width: u32, crop_height: u32) -> Option<ReferenceMemory> {
        self.inner.warm_crop_memory(crop_width, crop_height)
    }
    /// Prepare a checked crop evaluator for `crop` located at `region` within
    /// this prepared reference.
    ///
    /// Validates `region` fits inside [`Self::size`], matches
    /// `(crop.width(), crop.height())`, and matches [`Self::format`].
    #[track_caller]
    pub fn prepare_crop(
        &self,
        region: PixelRect,
        crop: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<PreparedReference<P::CropPrepared<'_>>> {
        operation(opts, "prepare image crop reference", |opts| {
            admit_crop_region(self.size, region, crop.width(), crop.height(), opts)?;
            if crop.format() != &self.format {
                return fail(
                    MetricError::new(ErrorKind::UnsupportedInput)
                        .with_message("prepared packed crop format changed"),
                );
            }
            let inner = self.inner.warm_crop(region, crop, opts).at()?;
            opts.checkpoint()?;
            Ok(PreparedReference {
                size: (crop.width(), crop.height()),
                format: crop.format().clone(),
                inner,
            })
        })
    }
}
impl<P: WarmReference> WarmReference for PreparedReference<P> {
    type Output = P::Output;
    fn is_deterministic(&self) -> bool {
        self.inner.is_deterministic()
    }
    fn halo_radius_px(&self) -> Option<u32> {
        self.inner.halo_radius_px()
    }
    fn evaluate(
        &mut self,
        candidate: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.score(candidate, opts)
    }
}
impl<P: PrepareCrop> PrepareCrop for PreparedReference<P> {
    type CropPrepared<'a>
        = PreparedReference<P::CropPrepared<'a>>
    where
        Self: 'a;
    fn warm_crop_memory(&self, crop_width: u32, crop_height: u32) -> Option<ReferenceMemory> {
        self.crop_memory(crop_width, crop_height)
    }
    fn warm_crop(
        &self,
        region: PixelRect,
        crop: &PixelView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::CropPrepared<'_>> {
        PreparedReference::prepare_crop(self, region, crop, opts)
    }
}
#[track_caller]
fn admit(image: &PixelView<'_>, opts: EvalOpts<'_>) -> MetricResult<()> {
    admit_geometry(image.width(), image.height(), opts)
}
/// Validate a crop `region` against the parent frame size and crop view dims.
#[track_caller]
pub(crate) fn admit_crop_region(
    parent_size: (u32, u32),
    region: PixelRect,
    crop_width: u32,
    crop_height: u32,
    opts: EvalOpts<'_>,
) -> MetricResult<()> {
    admit_geometry(crop_width, crop_height, opts)?;
    if region.width == 0 || region.height == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput).with_message("empty crop region"));
    }
    if (crop_width, crop_height) != (region.width, region.height) {
        return fail(
            MetricError::new(ErrorKind::DimensionMismatch)
                .with_message("crop view dimensions do not match region"),
        );
    }
    let fits_x = region
        .x
        .checked_add(region.width)
        .is_some_and(|x1| x1 <= parent_size.0);
    let fits_y = region
        .y
        .checked_add(region.height)
        .is_some_and(|y1| y1 <= parent_size.1);
    if !fits_x || !fits_y {
        return fail(
            MetricError::new(ErrorKind::DimensionMismatch)
                .with_message("crop region exceeds prepared reference"),
        );
    }
    Ok(())
}
/// Shared operation admission for packed and native planar views. Storage and
/// interpretation have already been bound by the respective zenpixels view.
#[track_caller]
pub(crate) fn admit_geometry(width: u32, height: u32, opts: EvalOpts<'_>) -> MetricResult<()> {
    opts.checkpoint()?;
    if matches!(opts.maps, MapRequest::Named("")) {
        return fail(MetricError::new(ErrorKind::InvalidConfig).with_message("empty map request"));
    }
    if width == 0 || height == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput));
    }
    if opts
        .max_pixels
        .is_some_and(|limit| u64::from(width) * u64::from(height) > limit)
    {
        return fail(MetricError::new(ErrorKind::Resource));
    }
    Ok(())
}
#[track_caller]
fn validate(result: &impl Evaluation) -> MetricResult<()> {
    validate_scores(crate::EvaluationRef::new(result))
}

// Borrow descriptor keys for this assessment; reserve before pushing so
// allocation failures retain their Resource classification.
#[track_caller]
fn insert_name<'a>(names: &mut Vec<&'a str>, key: &'a str) -> MetricResult<()> {
    if key.is_empty() || names.contains(&key) {
        return fail(
            MetricError::new(ErrorKind::Internal).with_message("empty or duplicate output key"),
        );
    }
    names
        .try_reserve(1)
        .map_err(|e| whereat::at(MetricError::from_detail(ErrorKind::Resource, e)))?;
    names.push(key);
    Ok(())
}
#[track_caller]
pub(crate) fn validate_scores(result: crate::EvaluationRef<'_>) -> MetricResult<()> {
    let mut names = Vec::new();
    let mut status = Ok(());
    let mut count = 0;
    result.visit_scores(|score| {
        if status.is_err() {
            return;
        }
        count += 1;
        if !score.value.is_finite()
            && !(score.spec.positive_infinity() && score.value == f64::INFINITY)
        {
            status =
                fail(MetricError::new(ErrorKind::Internal).with_message("invalid native score"));
        } else {
            status = insert_name(&mut names, score.spec.key());
        }
    });
    status?;
    if count == 0 {
        return fail(MetricError::new(ErrorKind::Internal).with_message("empty native score set"));
    }
    Ok(())
}
#[track_caller]
pub(crate) fn operation<T>(
    opts: EvalOpts<'_>,
    label: &'static str,
    work: impl FnOnce(EvalOpts<'_>) -> MetricResult<T>,
) -> MetricResult<T> {
    let mut stages = how_far::Stages::new(
        opts.pulse,
        &[how_far::PhaseSpec::new(label, 1, how_far::Total::Unknown)],
    );
    let result = stages.run_classified(crate::is_stopped, |pulse| work(opts.with_pulse(pulse)));
    stages.complete_classified(result, crate::is_stopped).at()
}
/// Admit image geometry and validate scores, preserving typed native results
/// and located failures. Native errors take precedence over a later stop.
#[track_caller]
pub fn score<M: Metric + ?Sized>(
    metric: &mut M,
    reference: &PixelView<'_>,
    candidate: &PixelView<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<M::Output> {
    operation(opts, "score image pair", |opts| {
        admit(reference, opts)?;
        admit(candidate, opts)?;
        if (reference.width(), reference.height()) != (candidate.width(), candidate.height()) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let result = metric.evaluate(reference, candidate, opts).at()?;
        validate(&result)?;
        validate_maps(&result, candidate.width(), candidate.height(), opts)?;
        opts.checkpoint()?;
        Ok(result)
    })
}
/// Prepare native reference work with admission and an owned child phase.
#[track_caller]
pub fn prepare_reference<'a, M: PrepareReference + ?Sized>(
    metric: &'a mut M,
    reference: &PixelView<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<PreparedReference<M::Prepared<'a>>> {
    operation(opts, "prepare image reference", |opts| {
        admit(reference, opts)?;
        let inner = metric.warm_reference(reference, opts).at()?;
        opts.checkpoint()?;
        Ok(PreparedReference {
            size: (reference.width(), reference.height()),
            format: reference.format().clone(),
            inner,
        })
    })
}

/// Admit one image and validate its complete native no-reference assessment.
#[track_caller]
pub fn score_image<M: crate::NoReferenceMetric + ?Sized>(
    metric: &mut M,
    image: &PixelView<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<M::Output> {
    operation(opts, "score one image", |opts| {
        admit(image, opts)?;
        let result = metric.evaluate_image(image, opts).at()?;
        validate(&result)?;
        validate_maps(&result, image.width(), image.height(), opts)?;
        opts.checkpoint()?;
        Ok(result)
    })
}
#[track_caller]
fn validate_maps(
    result: &impl Evaluation,
    width: u32,
    height: u32,
    opts: EvalOpts<'_>,
) -> MetricResult<()> {
    validate_map_views(crate::EvaluationRef::new(result), width, height, opts)
}
#[track_caller]
pub(crate) fn validate_map_views(
    result: crate::EvaluationRef<'_>,
    width: u32,
    height: u32,
    opts: EvalOpts<'_>,
) -> MetricResult<()> {
    if !opts.diagnostics() {
        return Ok(());
    }
    let mut names = Vec::new();
    let mut found = false;
    let mut count = 0usize;
    let mut status = Ok(());
    result.visit_maps(|map| {
        if status.is_err() {
            return;
        }
        count += 1;
        if map.values.width() == 0
            || map.values.height() == 0
            || map.grid.input_width() != width
            || map.grid.input_height() != height
        {
            status =
                fail(MetricError::new(ErrorKind::Internal).with_message("invalid native map view"));
            return;
        }
        found |= matches!(opts.maps, MapRequest::Named(key) if key == map.spec.key());
        status = insert_name(&mut names, map.spec.key());
    });
    status?;
    if matches!(opts.maps, MapRequest::Named(_)) && !found {
        return fail(
            MetricError::new(ErrorKind::NoMap)
                .with_message("requested common map was not returned"),
        );
    }
    if matches!(opts.maps, MapRequest::All) && count == 0 {
        return fail(
            MetricError::new(ErrorKind::NoMap)
                .with_message("requested common maps were not returned"),
        );
    }
    Ok(())
}
