//! Typed still-image quality results over colour-described zenpixels views.
//!
//! [`Metric::Output`] preserves native structured assessments. [`Evaluation`]
//! exposes named scalars; [`PrepareReference`] optionally reuses reference work.
//! Diagnostic arrays remain native data, explicitly requested in [`EvalOpts`];
//! borrowed [`MapView`]s expose common native placement and semantics.
//! [`NoReferenceMetric`] provides the corresponding one-image contract.
//! [`Erased`] composes with typed wrappers and supports heterogeneous metric
//! collections. Persistence, map processing, scheduling and video composition
//! belong to consumers. Worker adapters supply any required
//! Send/Sync bounds; the core imposes none.
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
extern crate alloc;
mod erased;
mod error;
mod eval;
mod identity;
mod maps;
mod metric;
mod no_reference;
mod planar;
pub use erased::{
    DynMetric, DynNoReferenceMetric, DynPlanarGradient, DynPlanarWarmCrop, DynPrepareCrop,
    DynPrepareCropSync, DynPreparePlanarCrop, DynPreparePlanarCropOwnedSync,
    DynPreparePlanarCropSync, DynPreparePlanarGradientOwned, DynPreparePlanarOwned,
    DynPreparePlanarReference, DynPrepareReference, DynWarmCrop, Erased, ErasedEvaluation,
};
pub use error::{
    ErrorKind, MetricError, MetricResult, ResultMetricExt, fail, find_metric_error, is_stopped,
    stop_reason,
};
pub use eval::{Direction, Evaluation, EvaluationRef, Score, ScoreSpec};
pub use how_far;
pub use identity::{Backend, Implementation, MetricId};
pub use maps::{CellBounds, MapGrid, MapView};
pub use metric::{
    EvalOpts, InputDomain, MapRequest, Metric, PrepareCrop, PrepareReference, PreparedReference,
    ReferenceMemory, WarmReference, prepare_reference, score, score_image,
};
pub use no_reference::{NoReferenceMetric, PairedEvaluation, PairedNoReference, PairedReference};
pub use whereat;
pub use zenpixels;

pub use planar::{
    PlanarGradientReference, PlanarMetric, PlanarWarmReference, PreparePlanarCrop,
    PreparePlanarReference, PreparedPlanarReference, prepare_planar_reference, score_planar,
};
