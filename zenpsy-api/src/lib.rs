//! Still-image quality contracts over unified packed and planar [`FrameView`]s.
//!
//! Implement [`Metric`] with a native [`Evaluation`]. [`PrepareReference`] owns
//! reusable reference work; [`PrepareRegion`] optionally borrows parent cached
//! state for independent local crops; [`PreparePatchSession`] optionally starts
//! stateful full-frame incremental [`PatchSession`]s for dirty-rectangle RDO.
//! Checked entry points preserve interpretation, cancellation, original errors
//! and native output semantics. Diagnostics are explicit.
//!
//! No colour conversion, codec-specific ingress, gradients, finite-support
//! promise, scheduling, persistence policy or mandatory Send/Sync is imposed.
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
extern crate alloc;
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
    ReferenceMemory, WarmReference, prepare_reference, score, score_image,
};
pub use no_reference::{NoReferenceMetric, PairedEvaluation, PairedNoReference, PairedReference};
pub use patch::{PatchDecision, PatchSession, PreparePatchSession, PreparedPatchSession};
pub use whereat;
pub use zenpixels;
