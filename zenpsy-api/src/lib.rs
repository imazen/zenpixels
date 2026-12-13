//! Shared traits for still-image quality metrics over [`zenpixels`].
//!
//! `zenpsy-api` contains no metric math of its own. Applications, encoders,
//! and test suites call one common API while metric crates implement [`Metric`]
//! (or [`NoReferenceMetric`]). `zenpixels` 0.6 is re-exported at
//! [`zenpsy_api::zenpixels`](zenpixels).
//!
//! # Calling a metric
//!
//! Wrap decoded pixel buffers in [`FrameView`] and call [`score`] (or
//! [`prepare_reference`] when scoring many candidates against one original):
//!
//! ```
//! use zenpsy_api::zenpixels::{PixelView, formats};
//! use zenpsy_api::{EvalOpts, Evaluation, FrameView, Metric, score};
//!
//! fn score_rgb8(
//!     metric: &mut impl Metric,
//!     orig: &[u8],
//!     comp: &[u8],
//!     w: u32,
//!     h: u32,
//! ) -> Result<f64, Box<dyn core::error::Error>> {
//!     let reference = FrameView::from(PixelView::from_bytes(orig, w, h, &formats::RGB8_SRGB)?);
//!     let candidate = FrameView::from(PixelView::from_bytes(comp, w, h, &formats::RGB8_SRGB)?);
//!     let eval = score(metric, &reference, &candidate, EvalOpts::new())?;
//!     let primary = eval.primary_score().expect("checked scoring guarantees >= 1 score");
//!     Ok(primary.loss().unwrap_or(primary.value))
//! }
//! # use zenpsy_api::{Direction, ErrorKind, MetricError, MetricId, MetricResult, Score, ScoreSpec, fail, implementation};
//! # struct Demo;
//! # struct Out(f64);
//! # static SPEC: ScoreSpec = ScoreSpec::new("mad", Direction::Lower).with_perfect(0.0);
//! # impl Evaluation for Out {
//! #     fn scores(&self) -> impl Iterator<Item = Score<'_>> { core::iter::once(Score::new(&SPEC, self.0)) }
//! # }
//! # impl Metric for Demo {
//! #     type Output = Out;
//! #     fn id(&self) -> MetricId { MetricId::new("mad", implementation!(1)) }
//! #     fn evaluate(&mut self, r: &FrameView<'_>, c: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<Out> {
//! #         let (FrameView::Packed(r), FrameView::Packed(c)) = (r, c) else {
//! #             return fail(MetricError::new(ErrorKind::UnsupportedInput));
//! #         };
//! #         let (mut sum, mut n) = (0u64, 0u64);
//! #         for y in 0..r.height() {
//! #             for (&a, &b) in r.row(y).iter().zip(c.row(y)) { sum += u64::from(a.abs_diff(b)); n += 1; }
//! #         }
//! #         Ok(Out(sum as f64 / n as f64))
//! #     }
//! # }
//! let orig = [10u8, 20, 30, 40, 50, 60];
//! let comp = [10u8, 22, 30, 40, 48, 60];
//! assert!(score_rgb8(&mut Demo, &orig, &comp, 2, 1).unwrap() > 0.0);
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
//! | Any of the above + [`Erased::new`] | [`DynMetric`], [`DynPrepareReference`] | Store different metric types behind `dyn` |
//!
//! # Quick glossary
//!
//! - **Cold / one-shot:** scoring via [`score`] with no precomputed reference cache.
//! - **Prepared / warm reference:** a [`PreparedReference`] holding reusable precomputed reference state.
//! - **Loss ([`Score::loss`]):** non-negative, lower-is-better distance from the metric's `perfect` value (`0.0` = identical to perfect; not bounded to `[0, 1]`; `None` if no finite perfect value is defined).
//! - **Heatmap / map ([`MapView`]):** optional 2D spatial error grid requested via [`EvalOpts::with_native_map`] or [`EvalOpts::with_map`].
//! - **Lending (`with_evaluation`):** a callback API borrowing an [`EvaluationRef`] only until the closure returns, letting metrics reuse scratch buffers.
//! - **Errors ([`MetricResult`]):** `Result<T, whereat::At<MetricError>>` — branch on `err.error().kind()`.
//!
//! Metric authors can validate implementations with the companion `zenpsy-testkit`
//! crate, and enable the `implementer-helpers` feature for [`helpers`].
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;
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
pub use eval::{Direction, Evaluation, EvaluationRef, Score, ScoreSpec};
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
