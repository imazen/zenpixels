//! Exhaustive cancellation and progress checkpoint tests for metrics using
//! `how_far::Pulse` / `EvalOpts::checkpoint`.
//!
//! Each check runs one uninterrupted discovery pass to count all cancellation
//! checkpoints, then replays the operation stopping at each checkpoint in turn
//! with both `Cancelled` and `TimedOut` stop reasons to verify nothing is
//! swallowed or left hanging.
use crate::fixtures::domains;
use crate::{Conformance, fail};
use crate::{MetricProfile, profile};
use how_far::{Complete, PhaseSpec, Pulse, Stages, Stop, StopReason};
use how_far_along::{Outcome, Phase, PulseTree, Snapshot, Status, Total};
use how_far_really::{
    diagnostics::{DiagnosticPulse, Kind, Options},
    profile::{Profiler, SpanKind, StdClock, Trace},
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use zenpsy_api::{EvalOpts, Metric, PrepareReference, PrepareRegion, prepare_reference, score};

/// Which independently constructed operation produced an observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Case {
    /// Successful discovery run; its observed check count defines the sweep.
    Uninterrupted,
    /// Inject one stop at this zero-based check, then return success on later polls.
    StopAt {
        /// Zero-based observed stop-check index.
        checkpoint: usize,
        /// Exact reason returned for this one checkpoint.
        reason: StopReason,
    },
}

/// Bounds on checkpoint sweeps and retained profiler traces.
///
/// [`Limits::default()`] allows up to 512 checkpoints and 4096 trace events
/// per run, and requires progress reporting (`require_progress = true`). Use
/// `Limits::default().with_require_progress(false)` if your metric only checks
/// cancellation without reporting progress.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Maximum checkpoints in the discovery run; excess refuses, never samples.
    pub checkpoints: usize,
    /// Profiler capacity per execution; dropped evidence fails conformance.
    pub trace_capacity: usize,
    /// Require positive completed work in leaf phases on the successful run.
    pub require_progress: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            checkpoints: 512,
            trace_capacity: 4096,
            require_progress: true,
        }
    }
}
impl Limits {
    /// Set explicit discovery-checkpoint and per-run trace bounds; require progress.
    pub fn new(checkpoints: usize, trace_capacity: usize) -> Self {
        Self {
            checkpoints,
            trace_capacity,
            require_progress: true,
        }
    }
    /// Explicitly allow cancellation-only paths when false.
    pub fn with_require_progress(mut self, value: bool) -> Self {
        self.require_progress = value;
        self
    }
}
fn leaf_units(tree: &Snapshot) -> u64 {
    if tree.children.is_empty() {
        tree.completed
    } else {
        tree.children
            .iter()
            .map(leaf_units)
            .fold(0, u64::saturating_add)
    }
}
fn finished_tree(tree: &Snapshot) -> bool {
    matches!(tree.status, Status::Finished(outcome) if outcome != Outcome::Abandoned)
        && tree.children.iter().all(finished_tree)
}

struct StopAt {
    calls: Arc<AtomicUsize>,
    case: Case,
}
impl Stop for StopAt {
    fn check(&self) -> Result<(), StopReason> {
        let index = self.calls.fetch_add(1, Ordering::SeqCst);
        if let Case::StopAt { checkpoint, reason } = self.case
            && index == checkpoint
        {
            return Err(reason);
        }
        Ok(())
    }
}

/// Exercise every cancellation checkpoint in a synchronous operation with both
/// `StopReason::Cancelled` and `StopReason::TimedOut`.
///
/// - `run`: executes a fresh call on the same deterministic test image using
///   the provided `&dyn Pulse` (must join any worker threads before returning).
/// - `classify`: extracts `Option<StopReason>` from your typed error (for
///   `zenpsy-api`, pass `zenpsy_api::stop_reason`).
/// - `inspect`: called with every completed [`Case`] and profiler [`Trace`] so
///   you can assert custom progress units or keep diagnostic output.
///
/// Runs one uninterrupted discovery pass to count checkpoints, then replays
/// stopping at each checkpoint in turn. Wrap the test in an external timeout
/// because `Limits` caps checkpoint count and trace memory, not wall-clock time.
pub fn check_checkpoints<E: core::fmt::Debug>(
    limits: Limits,
    mut run: impl FnMut(&dyn Pulse) -> Result<(), E>,
    classify: impl Fn(&E) -> Option<StopReason>,
    mut inspect: impl FnMut(Case, &Trace) -> Conformance,
) -> Conformance {
    const CHECK: &str = "pulse_checkpoints";
    if limits.checkpoints == 0 || limits.trace_capacity == 0 {
        return Err(fail(CHECK, "zero checkpoint/trace budget"));
    }
    let mut execute = |case| -> Result<usize, crate::Failure> {
        let calls = Arc::new(AtomicUsize::new(0));
        let profiler = Profiler::new(StdClock::new(), limits.trace_capacity);
        let operation = profiler.span(None, "metric operation", SpanKind::Work);
        let pulse = DiagnosticPulse::new(
            PulseTree::new(
                Phase::new("zenpsy", Total::Unknown),
                StopAt {
                    calls: calls.clone(),
                    case,
                },
            ),
            &profiler,
        );
        let observer = pulse.observer();
        let result = run(&pulse);
        profiler.operation_returned();
        // Report the ACTUAL returned outcome; reporting the expected one would
        // hide swallowed stops from the diagnostic oracle.
        let outcome = match &result {
            Ok(()) => Outcome::Succeeded,
            Err(error) if classify(error).is_some() => Outcome::Cancelled,
            Err(_) => Outcome::Failed,
        };
        let finish = pulse.finish(outcome);
        operation.finish(outcome);
        let trace = profiler.snapshot().with_progress(observer.snapshot());
        inspect(case, &trace)?;
        finish.map_err(|e| fail(CHECK, format!("{case:?}: finish: {e:?}")))?;
        let count = calls.load(Ordering::SeqCst);
        match case {
            Case::Uninterrupted => {
                if limits.require_progress
                    && trace
                        .progress
                        .as_ref()
                        .is_none_or(|tree| leaf_units(tree) == 0)
                {
                    return Err(fail(
                        CHECK,
                        "successful operation reported zero completed leaf work units",
                    ));
                }
                if result.is_err() || count == 0 || count > limits.checkpoints {
                    return Err(fail(
                        CHECK,
                        format!(
                            "discovery: result={result:?}, checks={count}, limit={}",
                            limits.checkpoints
                        ),
                    ));
                }
            }
            Case::StopAt { checkpoint, reason } => {
                if count <= checkpoint || result.as_ref().err().and_then(&classify) != Some(reason)
                {
                    return Err(fail(
                        CHECK,
                        format!("{case:?}: checks={count}, result={result:?}"),
                    ));
                }
                if !trace
                    .spans
                    .iter()
                    .any(|span| span.stats.stop_reason == Some(reason))
                {
                    return Err(fail(CHECK, format!("{case:?}: missing stop evidence")));
                }
            }
        }
        if !trace.progress.as_ref().is_some_and(finished_tree) {
            return Err(fail(
                CHECK,
                format!("{case:?}: unfinished or abandoned progress phase"),
            ));
        }
        if trace.active_spans != 0
            || trace.dropped_spans != 0
            || trace.dropped_incidents != 0
            || !trace.incidents.is_empty()
        {
            return Err(fail(
                CHECK,
                format!("{case:?}: incomplete or invalid diagnostic trace: {trace:?}"),
            ));
        }
        if trace.diagnose(&Options::default()).iter().any(|finding| {
            matches!(
                finding.kind,
                Kind::AbandonedPhase
                    | Kind::CountMismatch
                    | Kind::ProtocolMisuse
                    | Kind::InvalidReport
                    | Kind::StopOutcomeMismatch
                    | Kind::UnobservedCancellation
            )
        }) {
            return Err(fail(
                CHECK,
                format!(
                    "{case:?}: protocol diagnostics: {:?}",
                    trace.diagnose(&Options::default())
                ),
            ));
        }
        Ok(count)
    };
    let checks = execute(Case::Uninterrupted)?;
    for checkpoint in 0..checks {
        for reason in [StopReason::Cancelled, StopReason::TimedOut] {
            execute(Case::StopAt { checkpoint, reason })?;
        }
    }
    Ok(())
}

/// Test every cancellation checkpoint of a one-shot [`Metric`] across each
/// supported input format. `fresh` should return an identically configured
/// metric on each call.
pub fn check_metric_pulse<M: Metric>(
    mut fresh: impl FnMut() -> M,
    p: &MetricProfile,
    limits: Limits,
) -> Conformance {
    profile(p)?;
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, false, false)?;
        let d = domain.make(p.sample_size, false, true)?;
        check_checkpoints(
            limits,
            |pulse| {
                let mut metric = fresh();
                score(
                    &mut metric,
                    &r.view(),
                    &d.view(),
                    EvalOpts::new().with_pulse(pulse),
                )
                .map(|_| ())
            },
            zenpsy_api::stop_reason,
            |_, _| Ok(()),
        )?;
    }
    Ok(())
}
/// Test every cancellation checkpoint across both reference preparation and
/// candidate scoring, using a fresh metric instance on each replay.
pub fn check_prepare_and_score_pulse<M: PrepareReference>(
    mut fresh: impl FnMut() -> M,
    p: &MetricProfile,
    limits: Limits,
) -> Conformance {
    profile(p)?;
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, false, false)?;
        let d = domain.make(p.sample_size, false, true)?;
        check_checkpoints(
            limits,
            |pulse| {
                let metric = fresh();
                let mut stages = Stages::new(
                    pulse,
                    &[
                        PhaseSpec::new("prepare", 1, Total::Unknown),
                        PhaseSpec::new("score", 1, Total::Unknown),
                    ],
                );
                let prepared = stages.run_classified(zenpsy_api::is_stopped, |child| {
                    prepare_reference(&metric, &r.view(), EvalOpts::new().with_pulse(child))
                });
                let result = match prepared {
                    Ok(mut prepared) => stages.run_classified(zenpsy_api::is_stopped, |child| {
                        prepared
                            .score(&d.view(), EvalOpts::new().with_pulse(child))
                            .map(|_| ())
                    }),
                    Err(e) => Err(e),
                };
                stages.complete_classified(result, zenpsy_api::is_stopped)
            },
            zenpsy_api::stop_reason,
            |_, _| Ok(()),
        )?;
    }
    Ok(())
}
/// Test every cancellation checkpoint across reference preparation, region
/// construction, and region scoring using rectangles from `profile` (default:
/// full frame).
pub fn check_region_pulse<M: PrepareReference>(
    mut fresh: impl FnMut() -> M,
    p: &MetricProfile,
    limits: Limits,
) -> Conformance
where
    M::Prepared: PrepareRegion,
{
    profile(p)?;
    let rects = if p.region_rects.is_empty() {
        vec![zenpixels::PixelRect::new(
            0,
            0,
            p.sample_size.0,
            p.sample_size.1,
        )]
    } else {
        p.region_rects.clone()
    };
    for (domain, _) in domains(p).filter(|(_, v)| *v) {
        let r = domain.make(p.sample_size, false, false)?;
        let d = domain.make(p.sample_size, false, true)?;
        for rect in &rects {
            let crop = d.crop(*rect)?;
            check_checkpoints(
                limits,
                |pulse| {
                    let metric = fresh();
                    let mut stages = Stages::new(
                        pulse,
                        &[
                            PhaseSpec::new("prepare", 1, Total::Unknown),
                            PhaseSpec::new("region", 1, Total::Unknown),
                            PhaseSpec::new("score", 1, Total::Unknown),
                        ],
                    );
                    let prepared = stages.run_classified(zenpsy_api::is_stopped, |child| {
                        prepare_reference(&metric, &r.view(), EvalOpts::new().with_pulse(child))
                    });
                    let result = match prepared {
                        Ok(parent) => {
                            let region = stages.run_classified(zenpsy_api::is_stopped, |child| {
                                parent.prepare_region(*rect, EvalOpts::new().with_pulse(child))
                            });
                            match region {
                                Ok(mut region) => {
                                    stages.run_classified(zenpsy_api::is_stopped, |child| {
                                        region
                                            .score(&crop, EvalOpts::new().with_pulse(child))
                                            .map(|_| ())
                                    })
                                }
                                Err(e) => Err(e),
                            }
                        }
                        Err(e) => Err(e),
                    };
                    stages.complete_classified(result, zenpsy_api::is_stopped)
                },
                zenpsy_api::stop_reason,
                |_, _| Ok(()),
            )?;
        }
    }
    Ok(())
}
