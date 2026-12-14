//! Shared traits for still-image quality metrics over [`zenpixels`].
//!
//! `zenpsy-api` contains no metric math of its own. Applications, encoders,
//! and test suites call one common API while metric crates implement [`Metric`]
//! (or [`NoReferenceMetric`]). `zenpixels` 0.6 is re-exported at
//! [`zenpsy_api::zenpixels`](zenpixels), and [`how_far`] is re-exported at
//! [`zenpsy_api::how_far`](how_far).
//!
//! # Scoring frames with any metric
//!
//! Always call the checked free functions ([`score`], [`prepare_reference`],
//! [`score_image`]) rather than raw trait methods — they validate dimensions,
//! orientation, pixel caps, cancellation, and outputs.
//!
//! Use [`score`] for a one-shot comparison or [`prepare_reference`] when scoring
//! many candidates against one reference. Chain [`EvalOpts`] builders for
//! thread ceilings ([`EvalOpts::with_max_threads`]), cooperative cancellation
//! ([`EvalOpts::with_pulse`] with [`how_far::StopOnly`]), and opt-in per-pixel
//! error heatmaps ([`EvalOpts::with_native_map`] or [`EvalOpts::with_map`]):
//!
//! ```
//! use core::num::NonZeroUsize;
//! use zenpsy_api::how_far::StopOnly;
//! use zenpsy_api::zenpixels::{PixelView, formats};
//! use zenpsy_api::{
//!     EvalOpts, Evaluation, FrameView, Metric, PrepareReference, is_stopped, prepare_reference,
//!     score,
//! };
//!
//! fn score_candidates<M: Metric + PrepareReference>(
//!     metric: &mut M,
//!     orig: &[u8],
//!     candidates: &[&[u8]],
//!     w: u32,
//!     h: u32,
//!     want_map: bool,
//! ) -> Result<Vec<f64>, Box<dyn core::error::Error>> {
//!     let reference = FrameView::from(PixelView::from_bytes(orig, w, h, &formats::RGB8_SRGB)?);
//!
//!     // Pass a real `enough::Stop` token (e.g. `almost_enough::Stopper`) to cancel from
//!     // another thread; `enough::Unstoppable` is a zero-cost no-op token.
//!     let pulse = StopOnly::new(zenpsy_api::how_far::Unstoppable);
//!     let base = EvalOpts::new()
//!         .with_pulse(&pulse)
//!         .with_max_threads(NonZeroUsize::new(2).unwrap());
//!
//!     let mut prepared = prepare_reference(metric, &reference, base)?;
//!     let opts = if want_map { base.with_native_map() } else { base };
//!
//!     let mut out = Vec::with_capacity(candidates.len());
//!     for bytes in candidates {
//!         let candidate = FrameView::from(PixelView::from_bytes(bytes, w, h, &formats::RGB8_SRGB)?);
//!         let eval = match prepared.score(&candidate, opts) {
//!             Ok(e) => e,
//!             Err(err) if is_stopped(&err) => return Err("cancelled".into()),
//!             Err(err) => return Err(err.into()),
//!         };
//!         let primary = eval.primary_score().expect("checked scoring guarantees >= 1 score");
//!         if let Some(map) = eval.primary_map() {
//!             let _center_loss = map.loss_at(map.width() / 2, map.height() / 2);
//!             let _row0 = map.f32_row(0);
//!         }
//!         out.push(primary.loss().unwrap_or(primary.value));
//!     }
//!     Ok(out)
//! }
//! # use zenpsy_api::{Direction, ErrorKind, MapView, MetricError, MetricId, MetricResult, Score, ScoreSpec, WarmReference, fail, implementation};
//! # struct Demo;
//! # struct Prep(Vec<u8>, u32, u32);
//! # struct Out(f64, Option<(Vec<f32>, u32, u32)>);
//! # static SPEC: ScoreSpec = ScoreSpec::new("mad", Direction::Lower).with_perfect(0.0);
//! # static MAP: ScoreSpec = ScoreSpec::new("mad.map", Direction::Lower).with_perfect(0.0);
//! # impl Evaluation for Out {
//! #     fn scores(&self) -> impl Iterator<Item = Score<'_>> { core::iter::once(Score::new(&SPEC, self.0)) }
//! #     fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
//! #         self.1.as_ref().map(|(v, w, h)| MapView::from_f32(&MAP, v, *w, *h).unwrap()).into_iter()
//! #     }
//! # }
//! # impl Metric for Demo {
//! #     type Output = Out;
//! #     fn id(&self) -> MetricId { MetricId::new("mad", implementation!(1)) }
//! #     fn primary_map_key(&self) -> Option<&str> { Some("mad.map") }
//! #     fn evaluate(&mut self, r: &FrameView<'_>, c: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Out> {
//! #         self.warm_reference(r, o)?.evaluate(c, o)
//! #     }
//! # }
//! # impl PrepareReference for Demo {
//! #     type Prepared = Prep;
//! #     fn warm_reference(&self, r: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Prep> {
//! #         o.checkpoint()?;
//! #         let FrameView::Packed(p) = r else { return fail(MetricError::new(ErrorKind::UnsupportedInput)); };
//! #         let mut buf = Vec::new();
//! #         for y in 0..p.height() { buf.extend_from_slice(p.row(y)); }
//! #         Ok(Prep(buf, p.width(), p.height()))
//! #     }
//! # }
//! # impl WarmReference for Prep {
//! #     type Output = Out;
//! #     fn evaluate(&mut self, c: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Out> {
//! #         o.checkpoint()?;
//! #         let FrameView::Packed(p) = c else { return fail(MetricError::new(ErrorKind::UnsupportedInput)); };
//! #         let (mut sum, mut n) = (0u64, 0u64);
//! #         let mut map = o.diagnostics().then(|| Vec::with_capacity((self.1 * self.2) as usize));
//! #         for y in 0..p.height() {
//! #             let r_row = &self.0[(y * self.1 * 3) as usize..((y + 1) * self.1 * 3) as usize];
//! #             let c_row = p.row(y);
//! #             for x in 0..self.1 as usize {
//! #                 let d = u64::from(r_row[x*3].abs_diff(c_row[x*3]))
//! #                     + u64::from(r_row[x*3+1].abs_diff(c_row[x*3+1]))
//! #                     + u64::from(r_row[x*3+2].abs_diff(c_row[x*3+2]));
//! #                 sum += d; n += 3;
//! #                 if let Some(m) = map.as_mut() { m.push(d as f32 / 3.0); }
//! #             }
//! #         }
//! #         Ok(Out(sum as f64 / n as f64, map.map(|m| (m, self.1, self.2))))
//! #     }
//! # }
//! let orig = [10u8, 20, 30, 40, 50, 60];
//! let comp = [10u8, 22, 30, 40, 48, 60];
//! let losses = score_candidates(&mut Demo, &orig, &[&orig, &comp], 2, 1, true).unwrap();
//! assert_eq!(losses[0], 0.0);
//! assert!(losses[1] > 0.0);
//! // One-shot `score()` works on any `Metric` (even without `PrepareReference`):
//! let r = FrameView::from(PixelView::from_bytes(&orig, 2, 1, &formats::RGB8_SRGB).unwrap());
//! let c = FrameView::from(PixelView::from_bytes(&comp, 2, 1, &formats::RGB8_SRGB).unwrap());
//! assert!(score(&mut Demo, &r, &c, EvalOpts::new()).unwrap().primary_score().unwrap().value > 0.0);
//! ```
//!
//! # Swapping in a concrete metric
//!
//! Because callers code against [`Metric`] / [`PrepareReference`], swapping in a
//! real metric only changes construction. For example, with
//! `butteraugli` (`features = ["zenpsy"]`, compiled in CI at
//! `examples/zenpsy-examples/examples/butteraugli_adapter.rs`):
//!
//! ```rust,ignore
//! use butteraugli::{ButteraugliMetric, ButteraugliParams, Numerics};
//! use zenpsy_api::{EvalOpts, Evaluation, FrameView, prepare_reference};
//! use zenpsy_api::zenpixels::{PixelView, formats};
//!
//! // Through `zenpsy-api`, per-pixel diffmap generation is controlled per call
//! // by `EvalOpts` (not `ButteraugliParams::with_compute_diffmap`).
//! let params = ButteraugliParams::new()
//!     .with_intensity_target(250.0)       // HDR display nits (default 80.0)
//!     .with_numerics(Numerics::Fast)      // or Numerics::LibjxlExact
//!     .with_single_resolution(false);     // true skips half-scale pyramid
//! let metric = ButteraugliMetric::with_params(params);
//!
//! let ref_frame = FrameView::from(PixelView::from_bytes(&orig, w, h, &formats::RGB8_SRGB)?);
//! let dist_frame = FrameView::from(PixelView::from_bytes(&dist, w, h, &formats::RGB8_SRGB)?);
//! let mut prepared = prepare_reference(&metric, &ref_frame, EvalOpts::new())?;
//!
//! // Score-only by default; request `"butteraugli.diffmap"` explicitly when needed:
//! let eval = prepared.score(
//!     &dist_frame,
//!     EvalOpts::new().with_map(ButteraugliMetric::MAP_KEY),
//! )?;
//! let max = eval.primary_score().unwrap();         // key: "butteraugli_max"
//! let p3  = eval.score("butteraugli_pnorm3").unwrap();
//! let map = eval.map(ButteraugliMetric::MAP_KEY).unwrap();
//! ```
//!
//! Sibling adapters on the same traits:
//! - **`zensim`** (feature `zenpsy`): `zensim::Zensim` directly implements
//!   [`Metric`] and [`PrepareReference`] (or `zensim::zenpsy::ZenpsyMetric`;
//!   map key `zensim::zenpsy::MAP_KEY` = `"zensim.diffmap"`).
//! - **`fast-ssim2`** (feature `zenpsy`): `fast_ssim2::zenpsy::Ssimulacra2`
//!   implements [`Metric`], [`PrepareReference`], [`PrepareRegion`], and
//!   [`PreparePatchSession`] (map key `fast_ssim2::zenpsy::MAP_KEY` = `"diffmap"`).
//!
//! # Non-sRGB, ICC, wide-gamut, and alpha inputs
//!
//! `zenpsy-api` metrics never silently convert color spaces, composite alpha, or
//! apply EXIF rotations — unsupported inputs fail with [`ErrorKind::UnsupportedInput`].
//!
//! ## Alpha-preserving IQA (recommended, feature `alpha`)
//!
//! Flattening transparent inputs onto a solid color such as
//! `AlphaPolicy::CompositeOnto(Color::BLACK)` has a blind spot on dark/shadow
//! alpha corruption: a dark pixel with corrupted alpha composites to near-black
//! regardless of its alpha value, hiding errors from the metric. Reserve
//! `AlphaPolicy::CompositeOnto(solid_bg)` strictly for measuring appearance on
//! a known fixed display background.
//!
//! Enable the optional `alpha` feature and call
//! `zenpsy_api::alpha::normalize(&frame, MattePattern::default(), (0, 0), opts)?`
//! before scoring with any RGB metric. Alpha-free frames pass through
//! zero-copy; alpha-bearing SDR frames (both straight and premultiplied,
//! including wide-gamut `Display P3`, `BT.2020`, `Adobe RGB`, `GrayAlpha`,
//! `BGRA`/`RGBx`/`BGRx`, and planar RGBA/YCbCrA) are converted row-by-row to
//! linear BT.709 `RGBF32_LINEAR` and composited onto the chosen
//! `MattePattern` (by default `alpha::MattePattern::SmoothWave02To08`, a
//! tilted mesoscale smooth wave in `[0.2, 0.8]` avoiding contrast-masking
//! collapse, or `alpha::MattePattern::LinearNoise02To08` for bit-exact `zensim`
//! compatibility). For sub-regions and dirty-rect patches, pass
//! `origin = (rect.x, rect.y)` so tile composites match full-frame compositing
//! bit-for-bit.
//!
//! ```rust,ignore
//! use zenpsy_api::{EvalOpts, score};
//! use zenpsy_api::alpha::{self, MattePattern}; // requires feature = "alpha"
//!
//! let pat = MattePattern::default();
//! let ref_norm = alpha::normalize(&ref_frame, pat, (0, 0), opts)?;
//! let cand_norm = alpha::normalize(&cand_frame, pat, (0, 0), opts)?;
//! let eval = score(&mut metric, &ref_norm.as_view(), &cand_norm.as_view(), opts)?;
//! ```
//!
//! ## ICC-tagged and CMYK inputs
//!
//! Convert ICC-tagged or CMYK frames to linear BT.709 with `zenpixels-convert`
//! (`cms-lcms`) first, refusing untagged or unknown color spaces up front
//! (compiled in CI at `examples/zenpsy-examples/examples/cms_convert.rs`).
//! Preserve alpha into `formats::RGBAF32_LINEAR` and pass the result to
//! `zenpsy_api::alpha::normalize`, or use
//! `AlphaPolicy::CompositeOnto(solid_bg)` only when flattening onto a known
//! fixed display background:
//!
//! ```rust,ignore
//! use zenpixels_convert::{
//!     AlphaMode, ColorServices, ColorSpace, ConvertExt, ConvertPolicy, Lcms, PixelBuf, PixelView,
//!     Primaries, Transfer, formats,
//! };
//! use zenpsy_api::{EvalOpts, FrameView, alpha, score};
//!
//! fn to_linear_bt709(
//!     view: &PixelView<'_>,
//!     cms_policy: &ConvertPolicy,
//! ) -> Result<PixelBuf, Box<dyn std::error::Error>> {
//!     match view.format().color() {
//!         ColorSpace::Untagged { .. } => return Err("refusing untagged frame".into()),
//!         ColorSpace::Rgb { primaries: Primaries::Unknown, .. }
//!         | ColorSpace::Rgb { transfer: Transfer::Unknown, .. }
//!         | ColorSpace::RgbCustom { transfer: Transfer::Unknown, .. }
//!         | ColorSpace::Gray { transfer: Transfer::Unknown, .. } => {
//!             return Err("refusing frame with unknown primaries or transfer".into());
//!         }
//!         ColorSpace::Cmyk { icc: None, .. } => return Err("refusing untagged CMYK".into()),
//!         _ => {}
//!     }
//!     if view.format().color().alpha() != AlphaMode::None {
//!         // Preserve linear alpha for `zenpsy_api::alpha::normalize`.
//!         Ok(view.convert_to(&formats::RGBAF32_LINEAR, cms_policy)?)
//!     } else {
//!         Ok(view.convert_to(&formats::RGBF32_LINEAR, cms_policy)?)
//!     }
//! }
//!
//! let services = ColorServices::with_cms_binding(Lcms::binding());
//! let cms_policy = ConvertPolicy::working_linear()
//!     .with_color_services(&services)
//!     .with_icc_substitution(false);
//! // Then normalize alpha (zero-copy if opaque) before calling `score`:
//! // let pat = alpha::MattePattern::default();
//! // let norm = alpha::normalize(&frame, pat, (0, 0), EvalOpts::new())?;
//! // let eval = score(&mut metric, &ref_norm.as_view(), &norm.as_view(), EvalOpts::new())?;
//! ```
//!
//! # Implementing a metric
//!
//! Implement [`Metric::id`], [`Metric::evaluate`], and [`Evaluation::scores`].
//! Optional methods ([`Metric::score_specs`], [`Metric::map_specs`],
//! [`Metric::min_size`]) let callers inspect your metric ahead of time.
//!
//! ```
//! use zenpsy_api::zenpixels::{PixelView, formats};
//! use zenpsy_api::{
//!     Direction, ErrorKind, EvalOpts, Evaluation, FrameView, Metric, MetricError, MetricId,
//!     MetricResult, Score, ScoreSpec, fail, implementation, score,
//! };
//!
//! struct MeanAbsDiff;
//! struct MadOutput(f64);
//!
//! static MAD_SPEC: ScoreSpec = ScoreSpec::new("mad", Direction::Lower).with_perfect(0.0);
//!
//! impl Evaluation for MadOutput {
//!     fn scores(&self) -> impl Iterator<Item = Score<'_>> {
//!         core::iter::once(Score::new(&MAD_SPEC, self.0))
//!     }
//! }
//!
//! impl Metric for MeanAbsDiff {
//!     type Output = MadOutput;
//!
//!     fn id(&self) -> MetricId {
//!         MetricId::new("mad", implementation!(1))
//!     }
//!
//!     fn score_specs(&self) -> &[ScoreSpec] {
//!         core::slice::from_ref(&MAD_SPEC)
//!     }
//!
//!     fn evaluate(
//!         &mut self,
//!         reference: &FrameView<'_>,
//!         candidate: &FrameView<'_>,
//!         opts: EvalOpts<'_>,
//!     ) -> MetricResult<MadOutput> {
//!         opts.checkpoint()?;
//!         if opts.diagnostics() {
//!             return fail(MetricError::new(ErrorKind::NoMap));
//!         }
//!         let (FrameView::Packed(r), FrameView::Packed(c)) = (reference, candidate) else {
//!             return fail(MetricError::new(ErrorKind::UnsupportedInput));
//!         };
//!         if !r.orientation().is_identity()
//!             || !c.orientation().is_identity()
//!             || r.format() != &formats::RGB8_SRGB
//!             || c.format() != &formats::RGB8_SRGB
//!         {
//!             return fail(MetricError::new(ErrorKind::UnsupportedInput));
//!         }
//!         if (r.width(), r.height()) != (c.width(), c.height()) {
//!             return fail(MetricError::new(ErrorKind::DimensionMismatch));
//!         }
//!         let mut sum = 0u64;
//!         let mut count = 0u64;
//!         for y in 0..r.height() {
//!             for (&a, &b) in r.row(y).iter().zip(c.row(y)) {
//!                 sum += u64::from(a.abs_diff(b));
//!                 count += 1;
//!             }
//!         }
//!         Ok(MadOutput(sum as f64 / count as f64))
//!     }
//! }
//!
//! let orig = [10u8, 20, 30, 40, 50, 60];
//! let comp = [10u8, 22, 30, 40, 48, 60];
//! let r = FrameView::from(PixelView::from_bytes(&orig, 2, 1, &formats::RGB8_SRGB).unwrap());
//! let c = FrameView::from(PixelView::from_bytes(&comp, 2, 1, &formats::RGB8_SRGB).unwrap());
//! let eval = score(&mut MeanAbsDiff, &r, &c, EvalOpts::new()).unwrap();
//! assert!((eval.primary_score().unwrap().loss().unwrap() - (4.0 / 6.0)).abs() < 1e-12);
//! ```
//!
//! # Trait-to-caller map
//!
//! | Trait you implement | Checked API callers use | Purpose |
//! |---|---|---|
//! | [`Metric`] | [`score`] | One-shot comparison of two images |
//! | [`NoReferenceMetric`] | [`score_image`] | Score a single image alone (wrap in [`PairedNoReference`] for pair callers) |
//! | [`PrepareReference`] + [`WarmReference`] | [`prepare_reference`] → [`PreparedReference`] | Precompute reference work once and score many candidates |
//! | [`PrepareRegion`] | [`PreparedReference::prepare_region`] | Score local rectangular tiles against a prepared reference |
//! | [`PreparePatchSession`] + [`PatchSession`] | [`PreparedReference::prepare_patch_session`] → [`PreparedPatchSession`] | Incremental full-frame dirty-rectangle updates for encoders |
//! | Any RGB metric + `alpha::normalize` | `alpha::normalize` (feature `alpha`) | Composite SDR alpha frames onto the canonical linear noise matte (zero-copy on opaque) |
//! | Any of the above + [`Erased::new`] | [`DynMetric`], [`DynPrepareReference`] | Store different metric types behind `dyn` |
//! | [`cues::CueModel`] / [`cues::PrepareCueModel`] | [`cues::analyze_cues`] | Extract spatial importance cues and semantic regions (or inject [`cues::PrecomputedCues`]) |
//!
//! # Quick glossary
//!
//! - **Cold / one-shot:** scoring via [`score`] with no precomputed reference cache.
//! - **Prepared / warm reference:** a [`PreparedReference`] holding reusable precomputed reference state.
//! - **Loss ([`Score::loss`]):** non-negative, lower-is-better distance from the metric's `perfect` value (`0.0` = identical to perfect; not bounded to `[0, 1]`; `None` if no finite perfect value is defined).
//! - **Scale linearity ([`ScoreScale`]):** whether a scalar is a compressed [`ScoreScale::Psychophysical`] headline score, a degree-1 [`ScoreScale::PerceptualDistance`], or a pre-compression [`ScoreScale::LinearEnergy`] suitable for regional Lagrangian RDO (`ΔE + λ · ΔR` via [`Evaluation::linear_energy_score`]).
//! - **Heatmap / map ([`MapView`]):** optional 2D spatial error grid requested via [`EvalOpts::with_native_map`] or [`EvalOpts::with_map`], carrying explicit [`MapNormalization`] ([`MapNormalization::Density`] vs [`MapNormalization::AdditiveShare`]) and conservative tile-overlap pooling via [`MapView::visit_rect_densities`].
//! - **Lending (`with_evaluation`):** a callback API borrowing an [`EvaluationRef`] only until the closure returns, letting metrics reuse scratch buffers.
//! - **Errors ([`MetricResult`]):** `Result<T, whereat::At<MetricError>>` — branch on `err.error().kind()`.
//!
//! # Designing maps & sessions for codec loops
//!
//! Metric authors and encoder authors divide responsibility cleanly:
//! - **Metric crates own perceptual measurement & geometry:** honest color/range
//!   admission, dual scalar emission (headline [`ScoreScale::Psychophysical`] plus
//!   pre-compression [`ScoreScale::LinearEnergy`]), explicit
//!   [`MapNormalization`] (`Density` vs Euler `AdditiveShare`), native [`MapGrid`]
//!   placement without blurred upsampling, `f64` running patch accumulators, and
//!   `patch_halo_pixels()` / transactional [`PatchSession::try_patch`].
//! - **Codecs own rate-distortion adaptation:** degree-1 power-law calibration,
//!   AM-GM tile equilibrium, codec-specific distance-to-target curves `T(d)`,
//!   stream-faithful in-loop reconstruction, chain-rule `λ_E = λ_score / |df/dE|`,
//!   and heterogeneous cross-metric veto policies.
//!
//! See `docs/zenpsy-map-and-codec-contract.md` in the `zenpixels` repository for
//! the full mathematical contract and a six-role JPEG XL VarDCT case study.
//!
//! Metric authors can validate implementations with the companion `zenpsy-testkit`
//! crate (including `check_map_semantics`), and enable the `implementer-helpers`
//! feature for [`helpers`].
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;
#[cfg(feature = "alpha")]
pub mod alpha;
#[cfg(feature = "convert")]
pub mod convert;
pub mod cues;
mod erased;
mod error;
mod eval;
mod frame;
#[cfg(feature = "implementer-helpers")]
pub mod helpers;
mod identity;
mod maps;
mod metric;
mod no_reference;
mod patch;
pub mod resource;
pub use enough::StopReason;
pub use erased::{
    DynMetric, DynNoReferenceMetric, DynPatchSession, DynPrepareReference, DynWarmReference,
    Erased, ErasedEvaluation,
};
pub use error::{
    ErrorKind, MetricError, MetricResult, ResultMetricExt, fail, find_metric_error, is_stopped,
    stop_reason,
};
pub use eval::{
    DIAGNOSTIC_ARTIFACT_KEY, DIAGNOSTIC_DETAIL_LOSS_KEY, DIAGNOSTIC_MASKING_KEY, Direction,
    Evaluation, EvaluationRef, MapNormalization, Score, ScoreScale, ScoreSpec, SpatialPooling,
};
pub use frame::FrameView;
pub use how_far;
pub use identity::{Backend, Implementation, MetricId};
pub use maps::{MapGrid, MapView};
pub use metric::{
    EvalOpts, MapRequest, Metric, PrepareReference, PrepareRegion, PreparedReference,
    ReferenceMemory, WarmReference, plan_prepare, plan_score, plan_score_image, prepare_reference,
    score, score_image,
};
pub use no_reference::{NoReferenceMetric, PairedEvaluation, PairedNoReference, PairedReference};
pub use patch::{PatchDecision, PatchSession, PreparePatchSession, PreparedPatchSession};
pub use resource::{
    FrameLayoutSpec, FrameSpec, MemoryAmount, MemoryFootprint, MemoryFormula, MetricCostProfile,
    OperationKind, OutputDelivery, PlanarLayoutSpec, ResourcePlan, ResourceQuery, ScaleGeometry,
    ScaleLayout, StorageKind, validate_standard_rgb_spec,
};
pub use whereat;
pub use zenpixels;
