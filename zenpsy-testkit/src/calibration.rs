//! Repeatable external calibration, JSONL trace schema, and offline holdout
//! validation for [`zenpsy_api::resource`] plans.
//!
//! This module cleanly separates two jobs that should never be conflated:
//!
//! 1. **Conservative bound validation** ([`CalibrationPanel::validate_bounds`]):
//!    checks whether declared `upper_bound_bytes` cover every observed host or
//!    device peak, tracking unknowns and probe-unavailable observations
//!    explicitly rather than treating missing data as zero.
//! 2. **Empirical estimate fitting and holdout validation**
//!    ([`CalibrationPanel::evaluate_reported_estimates`] and
//!    [`CalibrationPanel::fit_and_validate_holdout`]): fits an affine
//!    `fixed_bytes + bytes_per_pixel * pixels` estimate and a separate
//!    conservative envelope on a training split, then scores both on an unseen
//!    holdout split.
//!
//! # Observation limits
//!
//! Process RSS / HWM counters (such as Linux `/proc/self/status`) are coarse:
//! `VmHWM` is monotonic across the process lifetime, and allocator arenas may
//! retain freed pages without returning them to the OS. Every
//! [`CalibrationSample`] carries an explicit [`ObservationLimits`] record so
//! offline analyzers know whether bytes came from an exact tracking allocator,
//! coarse process RSS/HWM, or an external runner (for example GPU VRAM /
//! `heaptrack` / isolated subprocess instrumentation).

use std::fmt;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use zenpsy_api::{
    Backend, BoundScope, ComputeEnvironment, EvalOpts, FrameSpec, FrameView, MapRequest,
    MemoryAmount, MemoryFootprint, Metric, OperationKind, OutputDelivery, PrepareReference,
    ResourcePlan, ResourceQuery, WarmReference, plan_prepare, plan_score, prepare_reference, score,
};

/// Stable schema tag written into every JSONL [`CalibrationSample`].
pub const CALIBRATION_SCHEMA_VERSION: &str = "zenpsy-cal-v1";

/// Errors returned by calibration capture, external runner execution, JSONL
/// replay, or holdout fitting.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum CalibrationError {
    /// Failed to serialize or parse JSON / JSONL.
    Json {
        /// 1-based line number for JSONL parsing errors, or `0` for single JSON values.
        line: usize,
        /// Underlying parser error text.
        detail: String,
    },
    /// Sample carried an unexpected `schema_version`.
    SchemaMismatch {
        /// 1-based line number in the input JSONL stream.
        line: usize,
        /// Schema string encountered in the sample.
        found: String,
    },
    /// Filesystem or subprocess I/O failure.
    Io(String),
    /// External runner exited unsuccessfully.
    ExternalRunnerFailed {
        /// Process exit code, if terminated normally.
        exit_code: Option<i32>,
        /// Captured standard error output.
        stderr: String,
    },
    /// Feature unavailable on the current compilation target (for example
    /// subprocess execution on `wasm32`).
    UnsupportedPlatform(&'static str),
    /// Not enough eligible samples for training + holdout fitting.
    InsufficientSamples {
        /// Minimum samples required.
        needed: usize,
        /// Eligible samples found.
        found: usize,
    },
    /// Metric returned a runtime error during capture.
    MetricError(String),
}

impl fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json { line, detail } => {
                if *line == 0 {
                    write!(f, "calibration JSON error: {detail}")
                } else {
                    write!(f, "calibration JSONL error at line {line}: {detail}")
                }
            }
            Self::SchemaMismatch { line, found } => write!(
                f,
                "calibration schema mismatch at line {line}: expected {CALIBRATION_SCHEMA_VERSION:?}, found {found:?}"
            ),
            Self::Io(msg) => write!(f, "calibration I/O error: {msg}"),
            Self::ExternalRunnerFailed { exit_code, stderr } => write!(
                f,
                "external calibration runner failed (exit={exit_code:?}): {stderr}"
            ),
            Self::UnsupportedPlatform(msg) => write!(f, "unsupported platform: {msg}"),
            Self::InsufficientSamples { needed, found } => {
                write!(
                    f,
                    "insufficient calibration samples: need {needed}, found {found}"
                )
            }
            Self::MetricError(msg) => write!(f, "metric error during calibration: {msg}"),
        }
    }
}

impl std::error::Error for CalibrationError {}

/// Identifying metadata for the metric implementation being calibrated.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunnerIdentity {
    /// Stable metric identifier (for example `"fast_ssim2"`, `"zensim_b"`, `"cvvdp"`).
    pub metric_id: String,
    /// Metric crate version string (for example `"0.10.0"`).
    pub crate_version: String,
    /// Enabled Cargo features relevant to memory or threading.
    #[serde(default)]
    pub feature_flags: Vec<String>,
    /// Backend label (`"cpu"`, `"gpu"`, or `"unknown"`).
    pub backend: String,
    /// Human-readable metric configuration label (for example `"profile=B,single_res=false"`).
    #[serde(default)]
    pub config_label: String,
}

/// Hardware and runtime snapshot attached to a calibration sample.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareSnapshot {
    /// Operating system (`std::env::consts::OS`).
    pub os: String,
    /// CPU architecture (`std::env::consts::ARCH`).
    pub arch: String,
    /// Logical CPU cores exposed to the runner.
    pub cpu_cores: usize,
    /// SIMD tier identifier (`SimdTier::as_str`).
    pub simd_tier: String,
    /// Total host RAM in bytes, if reported by the runner.
    #[serde(default)]
    pub total_ram_bytes: Option<u64>,
    /// GPU/accelerator device label, if applicable.
    #[serde(default)]
    pub device_name: Option<String>,
    /// Total device VRAM in bytes, if reported by the runner.
    #[serde(default)]
    pub total_device_bytes: Option<u64>,
}

impl HardwareSnapshot {
    /// Build a snapshot from the current process and a [`ComputeEnvironment`].
    #[must_use]
    pub fn from_env(env: ComputeEnvironment) -> Self {
        Self {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            cpu_cores: env.cores(),
            simd_tier: env.simd_tier().map_or("unknown", |t| t.as_str()).to_owned(),
            total_ram_bytes: env.available_ram_bytes(),
            device_name: None,
            total_device_bytes: env.available_device_bytes(),
        }
    }
}

/// Input image metadata recorded in a calibration sample.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputSnapshot {
    /// Active image width in pixels.
    pub width: u32,
    /// Active image height in pixels.
    pub height: u32,
    /// Active pixel count (`width * height`).
    pub pixels: u64,
    /// Layout summary (`"packed"` or `"planar"`).
    pub layout: String,
    /// Storage arrangement (`"contiguous"`, `"strided"`, or `"banded"`).
    pub storage: String,
    /// Tightly packed caller input bytes, if computable.
    #[serde(default)]
    pub uncompressed_bytes: Option<u64>,
    /// Format/color description label.
    #[serde(default)]
    pub format_label: String,
}

impl InputSnapshot {
    /// Extract an [`InputSnapshot`] from a [`FrameSpec`].
    #[must_use]
    pub fn from_spec(spec: &FrameSpec, format_label: impl Into<String>) -> Self {
        Self {
            width: spec.width(),
            height: spec.height(),
            pixels: spec.pixels().unwrap_or(0),
            layout: if spec.is_planar() {
                "planar".to_owned()
            } else {
                "packed".to_owned()
            },
            storage: spec.storage().as_str().to_owned(),
            uncompressed_bytes: spec.uncompressed_bytes(),
            format_label: format_label.into(),
        }
    }
}

/// Operation options recorded in a calibration sample.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperationSnapshot {
    /// Primary operation kind (`OperationKind::as_str`).
    pub kind: String,
    /// Whether diagnostic heatmaps were requested.
    pub maps_requested: bool,
    /// Requested map key, if `MapRequest::Named`.
    #[serde(default)]
    pub map_key: Option<String>,
    /// Output delivery mode (`"owned"` or `"lending"`).
    pub delivery: String,
    /// Configured `max_threads` cap, if any.
    #[serde(default)]
    pub max_threads: Option<usize>,
    /// Concurrent in-flight evaluation lanes.
    pub concurrency: u32,
    /// Optional explicit split label (`"train"` or `"holdout"`) for offline
    /// holdout validation.
    #[serde(default)]
    pub split_group: Option<String>,
}

/// Serializable mirror of [`MemoryAmount`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryAmountSnapshot {
    /// Empirical/typical estimate in bytes, if reported.
    #[serde(default)]
    pub estimate_bytes: Option<u64>,
    /// Conservative upper bound in bytes, if reported.
    #[serde(default)]
    pub upper_bound_bytes: Option<u64>,
}

impl From<MemoryAmount> for MemoryAmountSnapshot {
    fn from(v: MemoryAmount) -> Self {
        Self {
            estimate_bytes: v.estimate_bytes(),
            upper_bound_bytes: v.upper_bound_bytes(),
        }
    }
}

/// Serializable mirror of [`MemoryFootprint`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryFootprintSnapshot {
    /// Host RAM amount.
    pub host: MemoryAmountSnapshot,
    /// Device VRAM amount.
    pub device: MemoryAmountSnapshot,
}

impl From<MemoryFootprint> for MemoryFootprintSnapshot {
    fn from(v: MemoryFootprint) -> Self {
        Self {
            host: v.host().into(),
            device: v.device().into(),
        }
    }
}

/// Serializable snapshot of a metric's pre-allocation [`ResourcePlan`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportedPlanSnapshot {
    /// Operation kind label.
    pub operation: String,
    /// Backend label (`"cpu"`, `"gpu"`, or `"unknown"`).
    pub backend: String,
    /// Scope of claimed conservative upper bounds (`BoundScope::as_str`).
    pub bound_scope: String,
    /// Inclusive peak memory during preparation.
    pub prepare_peak: MemoryFootprintSnapshot,
    /// Persistent memory retained after preparation.
    pub retained: MemoryFootprintSnapshot,
    /// Per-call working/scratch memory.
    pub eval_scratch: MemoryFootprintSnapshot,
    /// Per-call returned owned output memory.
    pub output: MemoryFootprintSnapshot,
    /// One-time process/device initialization memory.
    pub context_init: MemoryFootprintSnapshot,
    /// Derived operation peak at `concurrency`.
    pub operation_peak: MemoryFootprintSnapshot,
    /// Predicted wall-clock milliseconds, if reported.
    #[serde(default)]
    pub wall_ms: Option<u64>,
    /// Predicted total CPU milliseconds, if reported.
    #[serde(default)]
    pub cpu_ms: Option<u64>,
    /// Concurrency recorded on the plan.
    pub concurrency: u32,
}

impl From<&ResourcePlan> for ReportedPlanSnapshot {
    fn from(plan: &ResourcePlan) -> Self {
        let backend = match plan.backend() {
            Some(Backend::Cpu) => "cpu",
            Some(Backend::Gpu { .. }) => "gpu",
            _ => "unknown",
        };
        Self {
            operation: plan.operation().as_str().to_owned(),
            backend: backend.to_owned(),
            bound_scope: plan.bound_scope().as_str().to_owned(),
            prepare_peak: plan.prepare_peak().into(),
            retained: plan.retained().into(),
            eval_scratch: plan.eval_scratch().into(),
            output: plan.output().into(),
            context_init: plan.context_init().into(),
            operation_peak: plan.operation_peak().into(),
            wall_ms: plan.wall_ms(),
            cpu_ms: plan.cpu_ms(),
            concurrency: plan.concurrency(),
        }
    }
}

/// Measured resource observations for a single operation phase (cold eval or
/// reference preparation).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PhaseMeasurement {
    /// Observed peak metric-owned host heap bytes during the phase (if an exact
    /// tracking allocator or heap profiler was active).
    #[serde(default)]
    pub peak_host_bytes: Option<u64>,
    /// Observed peak device VRAM bytes during the phase, if probed.
    #[serde(default)]
    pub peak_device_bytes: Option<u64>,
    /// Process resident set size (`VmRSS`) before the phase, if available.
    #[serde(default)]
    pub rss_before_bytes: Option<u64>,
    /// Process resident set size (`VmRSS`) after the phase, if available.
    #[serde(default)]
    pub rss_after_bytes: Option<u64>,
    /// Increase in process high-water mark (`VmHWM`) across the phase, if available.
    #[serde(default)]
    pub hwm_delta_bytes: Option<u64>,
    /// Measured wall-clock duration in milliseconds.
    #[serde(default)]
    pub wall_ms: Option<f64>,
}

/// Measured steady-state retained memory immediately after `prepare_reference`
/// returns.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedMeasurement {
    /// Net retained metric-owned host bytes (`live_after - live_before`).
    #[serde(default)]
    pub live_host_bytes: Option<u64>,
    /// Net retained device VRAM bytes.
    #[serde(default)]
    pub live_device_bytes: Option<u64>,
    /// Process `VmRSS` delta across preparation (coarse; may be 0 due to arena reuse).
    #[serde(default)]
    pub rss_delta_bytes: Option<i64>,
}

/// Measured warm-evaluation observations against an already-prepared reference.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WarmEvalMeasurement {
    /// Number of concurrent evaluation lanes executed simultaneously.
    pub concurrency: u32,
    /// Peak *additional* host bytes above retained reference state during warm
    /// evaluation (`eval_scratch + output` across `concurrency` lanes).
    #[serde(default)]
    pub peak_additional_host_bytes: Option<u64>,
    /// Peak *total* live host bytes (`retained + eval_scratch + output`).
    #[serde(default)]
    pub peak_total_host_bytes: Option<u64>,
    /// Peak *additional* device bytes above retained state.
    #[serde(default)]
    pub peak_additional_device_bytes: Option<u64>,
    /// Peak *total* device bytes (`retained + eval_scratch + output`).
    #[serde(default)]
    pub peak_total_device_bytes: Option<u64>,
    /// Live host bytes remaining above pre-prepare baseline after
    /// `release_scratch()` (verifies cleanup).
    #[serde(default)]
    pub after_release_scratch_host_bytes: Option<u64>,
    /// Measured average wall-clock milliseconds per evaluation lane.
    #[serde(default)]
    pub wall_ms_per_eval: Option<f64>,
}

/// Container for all phase measurements captured in one calibration sample.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PhaseObservations {
    /// Cold one-shot evaluation (`OperationKind::Evaluate`), if run.
    #[serde(default)]
    pub cold_eval: Option<PhaseMeasurement>,
    /// Reference preparation (`OperationKind::PrepareReference`), if run.
    #[serde(default)]
    pub prepare: Option<PhaseMeasurement>,
    /// Steady-state retained reference footprint after preparation, if run.
    #[serde(default)]
    pub retained: Option<RetainedMeasurement>,
    /// Warm evaluation against the prepared reference, if run.
    #[serde(default)]
    pub warm_eval: Option<WarmEvalMeasurement>,
}

/// Explicit declaration of what the active memory probe can and cannot observe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationLimits {
    /// Probe identifier (for example `"allocator_tracker"`, `"proc_self_status"`,
    /// `"external_runner"`, or `"unavailable"`).
    pub probe_kind: String,
    /// True if `peak_host_bytes` / `live_host_bytes` come from exact allocator
    /// instrumentation rather than coarse OS counters.
    pub sees_heap_live_bytes: bool,
    /// True if process `VmRSS` / `VmHWM` counters are populated.
    pub sees_process_rss: bool,
    /// True if device VRAM counters are populated.
    pub sees_device_vram: bool,
    /// True when `VmHWM` is monotonic across process lifetime (so only an
    /// isolated fresh process gives an uncontaminated HWM peak).
    pub rss_monotonic_hwm_caveat: bool,
    /// True when the system allocator may retain freed arenas in RSS without
    /// returning pages to the OS, hiding subsequent smaller peaks.
    pub allocator_arena_retention_caveat: bool,
    /// Free-form notes documenting additional measurement caveats.
    #[serde(default)]
    pub notes: Vec<String>,
}

impl ObservationLimits {
    /// Limits for an exact process-global tracking allocator on CPU.
    #[must_use]
    pub fn tracking_allocator() -> Self {
        Self {
            probe_kind: "allocator_tracker".to_owned(),
            sees_heap_live_bytes: true,
            sees_process_rss: cfg!(target_os = "linux"),
            sees_device_vram: false,
            rss_monotonic_hwm_caveat: cfg!(target_os = "linux"),
            allocator_arena_retention_caveat: true,
            notes: vec![
                "Tracks Rust global allocator requests (live and peak bytes); excludes OS page rounding, stack frames, and non-Rust C/driver allocations.".to_owned(),
            ],
        }
    }

    /// Limits for built-in Linux `/proc/self/status` `VmRSS`/`VmHWM` probing.
    #[must_use]
    pub fn proc_self_status() -> Self {
        Self {
            probe_kind: "proc_self_status".to_owned(),
            sees_heap_live_bytes: false,
            sees_process_rss: true,
            sees_device_vram: false,
            rss_monotonic_hwm_caveat: true,
            allocator_arena_retention_caveat: true,
            notes: vec![
                "Reads Linux /proc/self/status VmRSS and VmHWM (KiB granularity). VmHWM is monotonic per process; use isolated subprocesses or a tracking allocator for tight per-phase peaks.".to_owned(),
            ],
        }
    }

    /// Limits when no OS or allocator memory probe is available on this platform.
    #[must_use]
    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            probe_kind: "unavailable".to_owned(),
            sees_heap_live_bytes: false,
            sees_process_rss: false,
            sees_device_vram: false,
            rss_monotonic_hwm_caveat: false,
            allocator_arena_retention_caveat: false,
            notes: vec![reason.into()],
        }
    }
}

/// Execution outcome of a calibration sample.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SampleStatus {
    /// Plan and measurement succeeded.
    Ok,
    /// Metric refused the input or options pre-allocation or at runtime.
    Refused {
        /// Diagnostic error kind label.
        error_kind: String,
    },
    /// Operation was cancelled via `how_far`.
    Cancelled,
    /// Execution succeeded, but no memory probe was available on this host.
    ProbeUnavailable,
}

/// One line of a `zenpsy-cal-v1` JSONL calibration panel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationSample {
    /// Always [`CALIBRATION_SCHEMA_VERSION`] (`"zenpsy-cal-v1"`).
    pub schema_version: String,
    /// Metric implementation identity.
    pub runner: RunnerIdentity,
    /// Host/device hardware snapshot.
    pub hardware: HardwareSnapshot,
    /// Input frame descriptor snapshot.
    pub input: InputSnapshot,
    /// Operation and option snapshot.
    pub operation: OperationSnapshot,
    /// Pre-allocation plan for preparation (or cold eval when `reported_eval` is `None`).
    #[serde(default)]
    pub reported_prepare: Option<ReportedPlanSnapshot>,
    /// Pre-allocation plan for warm evaluation, if measured.
    #[serde(default)]
    pub reported_eval: Option<ReportedPlanSnapshot>,
    /// Measured runtime memory and timing observations.
    pub observations: PhaseObservations,
    /// Explicit probe capabilities and measurement caveats.
    pub limits: ObservationLimits,
    /// Sample outcome status.
    pub status: SampleStatus,
}

/// Process memory counters read from Linux `/proc/self/status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcMemoryCounters {
    /// Current resident set size (`VmRSS`) in bytes, if reported.
    pub vm_rss_bytes: Option<u64>,
    /// Process peak resident set size (`VmHWM`) in bytes, if reported.
    pub vm_hwm_bytes: Option<u64>,
}

/// Parse `VmRSS` and `VmHWM` from `/proc/self/status`-formatted text.
#[must_use]
pub fn parse_proc_status_memory(text: &str) -> ProcMemoryCounters {
    fn parse_kb_line(line: &str, prefix: &str) -> Option<u64> {
        let rest = line.strip_prefix(prefix)?.trim();
        let num_str = rest.split_whitespace().next()?;
        let kb: u64 = num_str.parse().ok()?;
        kb.checked_mul(1024)
    }

    let mut vm_rss_bytes = None;
    let mut vm_hwm_bytes = None;
    for line in text.lines() {
        if vm_rss_bytes.is_none()
            && let Some(b) = parse_kb_line(line, "VmRSS:")
        {
            vm_rss_bytes = Some(b);
        }
        if vm_hwm_bytes.is_none()
            && let Some(b) = parse_kb_line(line, "VmHWM:")
        {
            vm_hwm_bytes = Some(b);
        }
    }
    ProcMemoryCounters {
        vm_rss_bytes,
        vm_hwm_bytes,
    }
}

/// Read the current process's `VmRSS` and `VmHWM` on Linux; returns `None` on
/// non-Linux targets (including macOS, Windows, and `wasm32`).
#[must_use]
pub fn read_proc_self_memory() -> Option<ProcMemoryCounters> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/self/status").ok()?;
        Some(parse_proc_status_memory(&text))
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Pluggable memory probe for in-process calibration capture.
///
/// Implement this trait around a global tracking allocator, `jemalloc`/
/// `mimalloc` stats, or device VRAM counters for exact per-phase peaks. Use
/// [`ProcSelfStatusProbe`] when only coarse Linux process RSS/HWM is available.
pub trait MemoryProbe {
    /// Explicit capabilities and caveats of this probe.
    fn limits(&self) -> ObservationLimits;

    /// Current live metric-owned host bytes, if observable.
    fn live_host_bytes(&self) -> Option<u64> {
        None
    }

    /// Reset the high-water mark to current live bytes and begin a new peak window.
    fn begin_window(&mut self) {}

    /// Peak host bytes observed since [`Self::begin_window`], if observable.
    fn window_peak_host_bytes(&self) -> Option<u64> {
        None
    }

    /// Current live device VRAM bytes, if observable.
    fn live_device_bytes(&self) -> Option<u64> {
        None
    }

    /// Peak device VRAM bytes observed since [`Self::begin_window`], if observable.
    fn window_peak_device_bytes(&self) -> Option<u64> {
        None
    }
}

/// Built-in zero-`unsafe` probe reading Linux `/proc/self/status` when
/// available and reporting [`ObservationLimits::unavailable`] on other targets.
#[derive(Clone, Debug, Default)]
pub struct ProcSelfStatusProbe;

impl MemoryProbe for ProcSelfStatusProbe {
    fn limits(&self) -> ObservationLimits {
        if read_proc_self_memory().is_some() {
            ObservationLimits::proc_self_status()
        } else {
            ObservationLimits::unavailable(
                "/proc/self/status is unavailable on this platform; use ExternalRunner or a tracking MemoryProbe",
            )
        }
    }
}

/// Configuration for in-process calibration capture.
#[derive(Clone, Debug)]
pub struct CaptureConfig {
    /// Metric identity written into emitted samples.
    pub runner: RunnerIdentity,
    /// Hardware/runtime environment passed into [`ResourceQuery`].
    pub env: ComputeEnvironment,
    /// Human-readable input format label (for example `"linear_rgb_f32_planar"`).
    pub format_label: String,
    /// Whether to request a map (`None` = score-only default).
    pub map_key: Option<String>,
    /// Output delivery mode (`Owned` or `Lending`).
    pub delivery: OutputDelivery,
    /// Optional explicit split label (`"train"` or `"holdout"`).
    pub split_group: Option<String>,
}

/// Capture one cold one-shot calibration sample for `metric` on `(reference, candidate)`.
pub fn measure_cold_sample<M, P>(
    metric: &mut M,
    reference: &FrameView<'_>,
    candidate: &FrameView<'_>,
    cfg: &CaptureConfig,
    probe: &mut P,
) -> Result<CalibrationSample, CalibrationError>
where
    M: Metric,
    P: MemoryProbe,
{
    let ref_spec = FrameSpec::from_frame(reference);
    let cand_spec = FrameSpec::from_frame(candidate);
    let mut query = ResourceQuery::new(ref_spec.clone())
        .with_candidate(cand_spec)
        .with_environment(cfg.env)
        .with_delivery(cfg.delivery);
    let mut opts = EvalOpts::new();
    if let Some(ref key) = cfg.map_key {
        query = query.with_map(key.as_str());
        opts = opts.with_map(key.as_str());
    }

    let plan =
        plan_score(metric, &query).map_err(|e| CalibrationError::MetricError(e.to_string()))?;
    let reported = ReportedPlanSnapshot::from(&plan);

    let live_before = probe.live_host_bytes();
    let dev_before = probe.live_device_bytes();
    let rss_before = read_proc_self_memory();
    probe.begin_window();
    let t0 = Instant::now();
    let eval_res = score(metric, reference, candidate, opts);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let peak_host = probe
        .window_peak_host_bytes()
        .and_then(|p| live_before.map(|b| p.saturating_sub(b)));
    let peak_dev = probe
        .window_peak_device_bytes()
        .and_then(|p| dev_before.map(|b| p.saturating_sub(b)));
    let rss_after = read_proc_self_memory();
    drop(eval_res.map_err(|e| CalibrationError::MetricError(e.to_string()))?);

    let hwm_delta = match (
        rss_before.and_then(|c| c.vm_hwm_bytes),
        rss_after.and_then(|c| c.vm_hwm_bytes),
    ) {
        (Some(b), Some(a)) => Some(a.saturating_sub(b)),
        _ => None,
    };

    let limits = probe.limits();
    let status =
        if limits.sees_heap_live_bytes || limits.sees_process_rss || limits.sees_device_vram {
            SampleStatus::Ok
        } else {
            SampleStatus::ProbeUnavailable
        };

    Ok(CalibrationSample {
        schema_version: CALIBRATION_SCHEMA_VERSION.to_owned(),
        runner: cfg.runner.clone(),
        hardware: HardwareSnapshot::from_env(cfg.env),
        input: InputSnapshot::from_spec(&ref_spec, cfg.format_label.clone()),
        operation: OperationSnapshot {
            kind: OperationKind::Evaluate.as_str().to_owned(),
            maps_requested: cfg.map_key.is_some(),
            map_key: cfg.map_key.clone(),
            delivery: cfg.delivery.as_str().to_owned(),
            max_threads: None,
            concurrency: 1,
            split_group: cfg.split_group.clone(),
        },
        reported_prepare: Some(reported),
        reported_eval: None,
        observations: PhaseObservations {
            cold_eval: Some(PhaseMeasurement {
                peak_host_bytes: peak_host,
                peak_device_bytes: peak_dev,
                rss_before_bytes: rss_before.and_then(|c| c.vm_rss_bytes),
                rss_after_bytes: rss_after.and_then(|c| c.vm_rss_bytes),
                hwm_delta_bytes: hwm_delta,
                wall_ms: Some(elapsed_ms),
            }),
            prepare: None,
            retained: None,
            warm_eval: None,
        },
        limits,
        status,
    })
}

/// Capture one prepare + retained + warm-eval + `release_scratch()` sample.
///
/// Works for any [`PrepareReference`] metric at `concurrency = 1`. Use
/// [`measure_prepared_concurrent_sample`] when `M::Prepared: Sync` and you want
/// to observe simultaneous multi-lane warm scratch scaling.
pub fn measure_prepared_sample<M, P>(
    metric: &M,
    reference: &FrameView<'_>,
    candidate: &FrameView<'_>,
    cfg: &CaptureConfig,
    probe: &mut P,
) -> Result<CalibrationSample, CalibrationError>
where
    M: PrepareReference,
    P: MemoryProbe,
{
    let ref_spec = FrameSpec::from_frame(reference);
    let cand_spec = FrameSpec::from_frame(candidate);
    let prep_query = ResourceQuery::new(ref_spec.clone()).with_environment(cfg.env);
    let prep_plan = plan_prepare(metric, &prep_query)
        .map_err(|e| CalibrationError::MetricError(e.to_string()))?;

    // Phase 1: prepare_reference
    let base_live = probe.live_host_bytes();
    let base_dev = probe.live_device_bytes();
    let rss_before_prep = read_proc_self_memory();
    probe.begin_window();
    let t0 = Instant::now();
    let mut prepared = prepare_reference(metric, reference, EvalOpts::new())
        .map_err(|e| CalibrationError::MetricError(e.to_string()))?;
    let prep_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let prep_peak_host = probe
        .window_peak_host_bytes()
        .and_then(|p| base_live.map(|b| p.saturating_sub(b)));
    let prep_peak_dev = probe
        .window_peak_device_bytes()
        .and_then(|p| base_dev.map(|b| p.saturating_sub(b)));
    let live_after_prep = probe.live_host_bytes();
    let dev_after_prep = probe.live_device_bytes();
    let rss_after_prep = read_proc_self_memory();

    let retained_host = match (base_live, live_after_prep) {
        (Some(b), Some(a)) => Some(a.saturating_sub(b)),
        _ => None,
    };
    let retained_dev = match (base_dev, dev_after_prep) {
        (Some(b), Some(a)) => Some(a.saturating_sub(b)),
        _ => None,
    };
    let rss_delta = match (
        rss_before_prep.and_then(|c| c.vm_rss_bytes),
        rss_after_prep.and_then(|c| c.vm_rss_bytes),
    ) {
        (Some(b), Some(a)) => {
            Some((a as i128 - b as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64)
        }
        _ => None,
    };
    let prep_hwm_delta = match (
        rss_before_prep.and_then(|c| c.vm_hwm_bytes),
        rss_after_prep.and_then(|c| c.vm_hwm_bytes),
    ) {
        (Some(b), Some(a)) => Some(a.saturating_sub(b)),
        _ => None,
    };

    // Phase 2: plan & execute warm evaluation
    let mut eval_query = ResourceQuery::new(prepared.bound_frame_spec())
        .with_candidate(cand_spec)
        .with_environment(cfg.env)
        .with_delivery(cfg.delivery);
    let mut opts = EvalOpts::new();
    if let Some(ref key) = cfg.map_key {
        eval_query = eval_query.with_map(key.as_str());
        opts = opts.with_map(key.as_str());
    }
    let eval_plan = prepared
        .plan_score(&eval_query)
        .map_err(|e| CalibrationError::MetricError(e.to_string()))?;

    probe.begin_window();
    let t1 = Instant::now();
    match cfg.delivery {
        OutputDelivery::Owned => {
            let out = prepared
                .score(candidate, opts)
                .map_err(|e| CalibrationError::MetricError(e.to_string()))?;
            let _ = out;
        }
        OutputDelivery::Lending => {
            prepared
                .with_evaluation(candidate, opts, &mut |_ev| Ok(()))
                .map_err(|e| CalibrationError::MetricError(e.to_string()))?;
        }
        _ => {
            let out = prepared
                .score(candidate, opts)
                .map_err(|e| CalibrationError::MetricError(e.to_string()))?;
            let _ = out;
        }
    }
    let eval_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let eval_peak_abs_host = probe.window_peak_host_bytes();
    let eval_peak_abs_dev = probe.window_peak_device_bytes();

    let peak_add_host = match (eval_peak_abs_host, live_after_prep) {
        (Some(p), Some(r)) => Some(p.saturating_sub(r)),
        _ => None,
    };
    let peak_total_host = match (eval_peak_abs_host, base_live) {
        (Some(p), Some(b)) => Some(p.saturating_sub(b)),
        _ => None,
    };
    let peak_add_dev = match (eval_peak_abs_dev, dev_after_prep) {
        (Some(p), Some(r)) => Some(p.saturating_sub(r)),
        _ => None,
    };
    let peak_total_dev = match (eval_peak_abs_dev, base_dev) {
        (Some(p), Some(b)) => Some(p.saturating_sub(b)),
        _ => None,
    };

    // Phase 3: release_scratch cleanup check
    prepared.release_scratch();
    let after_release_host = match (probe.live_host_bytes(), base_live) {
        (Some(a), Some(b)) => Some(a.saturating_sub(b)),
        _ => None,
    };

    let limits = probe.limits();
    let status =
        if limits.sees_heap_live_bytes || limits.sees_process_rss || limits.sees_device_vram {
            SampleStatus::Ok
        } else {
            SampleStatus::ProbeUnavailable
        };

    Ok(CalibrationSample {
        schema_version: CALIBRATION_SCHEMA_VERSION.to_owned(),
        runner: cfg.runner.clone(),
        hardware: HardwareSnapshot::from_env(cfg.env),
        input: InputSnapshot::from_spec(&ref_spec, cfg.format_label.clone()),
        operation: OperationSnapshot {
            kind: OperationKind::WarmEvaluate.as_str().to_owned(),
            maps_requested: cfg.map_key.is_some(),
            map_key: cfg.map_key.clone(),
            delivery: cfg.delivery.as_str().to_owned(),
            max_threads: None,
            concurrency: 1,
            split_group: cfg.split_group.clone(),
        },
        reported_prepare: Some(ReportedPlanSnapshot::from(&prep_plan)),
        reported_eval: Some(ReportedPlanSnapshot::from(&eval_plan)),
        observations: PhaseObservations {
            cold_eval: None,
            prepare: Some(PhaseMeasurement {
                peak_host_bytes: prep_peak_host,
                peak_device_bytes: prep_peak_dev,
                rss_before_bytes: rss_before_prep.and_then(|c| c.vm_rss_bytes),
                rss_after_bytes: rss_after_prep.and_then(|c| c.vm_rss_bytes),
                hwm_delta_bytes: prep_hwm_delta,
                wall_ms: Some(prep_ms),
            }),
            retained: Some(RetainedMeasurement {
                live_host_bytes: retained_host,
                live_device_bytes: retained_dev,
                rss_delta_bytes: rss_delta,
            }),
            warm_eval: Some(WarmEvalMeasurement {
                concurrency: 1,
                peak_additional_host_bytes: peak_add_host,
                peak_total_host_bytes: peak_total_host,
                peak_additional_device_bytes: peak_add_dev,
                peak_total_device_bytes: peak_total_dev,
                after_release_scratch_host_bytes: after_release_host,
                wall_ms_per_eval: Some(eval_ms),
            }),
        },
        limits,
        status,
    })
}

/// Capture one prepare + retained + concurrent multi-lane warm-eval sample for
/// a `Sync` prepared reference using [`zenpsy_api::PreparedReference::score_shared`].
///
/// Spawns `concurrency` synchronized lanes sharing the single prepared
/// reference so the probe observes `retained` charged once plus `concurrency`
/// overlapping scratch/output allocations.
pub fn measure_prepared_concurrent_sample<M, P>(
    metric: &M,
    reference: &FrameView<'_>,
    candidate: &FrameView<'_>,
    concurrency: u32,
    cfg: &CaptureConfig,
    probe: &mut P,
) -> Result<CalibrationSample, CalibrationError>
where
    M: PrepareReference,
    M::Prepared: Sync,
    P: MemoryProbe,
{
    let concurrency = concurrency.max(1);
    if concurrency == 1 {
        return measure_prepared_sample(metric, reference, candidate, cfg, probe);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (metric, reference, candidate, cfg, probe);
        Err(CalibrationError::UnsupportedPlatform(
            "concurrent thread capture is unavailable on wasm32",
        ))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let ref_spec = FrameSpec::from_frame(reference);
        let cand_spec = FrameSpec::from_frame(candidate);
        let prep_query = ResourceQuery::new(ref_spec.clone()).with_environment(cfg.env);
        let prep_plan = plan_prepare(metric, &prep_query)
            .map_err(|e| CalibrationError::MetricError(e.to_string()))?;

        let base_live = probe.live_host_bytes();
        let base_dev = probe.live_device_bytes();
        let rss_before_prep = read_proc_self_memory();
        probe.begin_window();
        let t0 = Instant::now();
        let mut prepared = prepare_reference(metric, reference, EvalOpts::new())
            .map_err(|e| CalibrationError::MetricError(e.to_string()))?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prep_peak_host = probe
            .window_peak_host_bytes()
            .and_then(|p| base_live.map(|b| p.saturating_sub(b)));
        let prep_peak_dev = probe
            .window_peak_device_bytes()
            .and_then(|p| base_dev.map(|b| p.saturating_sub(b)));
        let live_after_prep = probe.live_host_bytes();
        let dev_after_prep = probe.live_device_bytes();
        let rss_after_prep = read_proc_self_memory();

        let retained_host = match (base_live, live_after_prep) {
            (Some(b), Some(a)) => Some(a.saturating_sub(b)),
            _ => None,
        };
        let retained_dev = match (base_dev, dev_after_prep) {
            (Some(b), Some(a)) => Some(a.saturating_sub(b)),
            _ => None,
        };
        let rss_delta = match (
            rss_before_prep.and_then(|c| c.vm_rss_bytes),
            rss_after_prep.and_then(|c| c.vm_rss_bytes),
        ) {
            (Some(b), Some(a)) => {
                Some((a as i128 - b as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64)
            }
            _ => None,
        };
        let prep_hwm_delta = match (
            rss_before_prep.and_then(|c| c.vm_hwm_bytes),
            rss_after_prep.and_then(|c| c.vm_hwm_bytes),
        ) {
            (Some(b), Some(a)) => Some(a.saturating_sub(b)),
            _ => None,
        };

        let nz_c = core::num::NonZeroUsize::new(concurrency as usize)
            .unwrap_or(core::num::NonZeroUsize::MIN);
        let mut eval_query = ResourceQuery::new(prepared.bound_frame_spec())
            .with_candidate(cand_spec)
            .with_environment(cfg.env)
            .with_delivery(cfg.delivery)
            .with_concurrency(nz_c);
        if let Some(ref key) = cfg.map_key {
            eval_query = eval_query.with_map(key.as_str());
        }
        let eval_plan = prepared
            .plan_score(&eval_query)
            .map_err(|e| CalibrationError::MetricError(e.to_string()))?;

        probe.begin_window();
        let t1 = Instant::now();
        let barrier = std::sync::Barrier::new(concurrency as usize);
        let shared_ref = &prepared;
        let map_key_ref = cfg.map_key.as_deref();
        let mut lane_err: Option<String> = None;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(concurrency as usize);
            for _ in 0..concurrency {
                let b_ref = &barrier;
                handles.push(s.spawn(move || {
                    b_ref.wait();
                    let mut opts = EvalOpts::new();
                    if let Some(k) = map_key_ref {
                        opts = opts.with_map(k);
                    }
                    shared_ref.score_shared(candidate, opts).map(|_| ())
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if lane_err.is_none() {
                            lane_err = Some(e.to_string());
                        }
                    }
                    Err(_) => {
                        if lane_err.is_none() {
                            lane_err = Some("concurrent worker thread panicked".to_owned());
                        }
                    }
                }
            }
        });
        if let Some(err) = lane_err {
            return Err(CalibrationError::MetricError(err));
        }
        let eval_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let eval_peak_abs_host = probe.window_peak_host_bytes();
        let eval_peak_abs_dev = probe.window_peak_device_bytes();

        let peak_add_host = match (eval_peak_abs_host, live_after_prep) {
            (Some(p), Some(r)) => Some(p.saturating_sub(r)),
            _ => None,
        };
        let peak_total_host = match (eval_peak_abs_host, base_live) {
            (Some(p), Some(b)) => Some(p.saturating_sub(b)),
            _ => None,
        };
        let peak_add_dev = match (eval_peak_abs_dev, dev_after_prep) {
            (Some(p), Some(r)) => Some(p.saturating_sub(r)),
            _ => None,
        };
        let peak_total_dev = match (eval_peak_abs_dev, base_dev) {
            (Some(p), Some(b)) => Some(p.saturating_sub(b)),
            _ => None,
        };

        prepared.release_scratch();
        let after_release_host = match (probe.live_host_bytes(), base_live) {
            (Some(a), Some(b)) => Some(a.saturating_sub(b)),
            _ => None,
        };

        let limits = probe.limits();
        let status =
            if limits.sees_heap_live_bytes || limits.sees_process_rss || limits.sees_device_vram {
                SampleStatus::Ok
            } else {
                SampleStatus::ProbeUnavailable
            };

        Ok(CalibrationSample {
            schema_version: CALIBRATION_SCHEMA_VERSION.to_owned(),
            runner: cfg.runner.clone(),
            hardware: HardwareSnapshot::from_env(cfg.env),
            input: InputSnapshot::from_spec(&ref_spec, cfg.format_label.clone()),
            operation: OperationSnapshot {
                kind: OperationKind::WarmEvaluate.as_str().to_owned(),
                maps_requested: cfg.map_key.is_some(),
                map_key: cfg.map_key.clone(),
                delivery: cfg.delivery.as_str().to_owned(),
                max_threads: None,
                concurrency,
                split_group: cfg.split_group.clone(),
            },
            reported_prepare: Some(ReportedPlanSnapshot::from(&prep_plan)),
            reported_eval: Some(ReportedPlanSnapshot::from(&eval_plan)),
            observations: PhaseObservations {
                cold_eval: None,
                prepare: Some(PhaseMeasurement {
                    peak_host_bytes: prep_peak_host,
                    peak_device_bytes: prep_peak_dev,
                    rss_before_bytes: rss_before_prep.and_then(|c| c.vm_rss_bytes),
                    rss_after_bytes: rss_after_prep.and_then(|c| c.vm_rss_bytes),
                    hwm_delta_bytes: prep_hwm_delta,
                    wall_ms: Some(prep_ms),
                }),
                retained: Some(RetainedMeasurement {
                    live_host_bytes: retained_host,
                    live_device_bytes: retained_dev,
                    rss_delta_bytes: rss_delta,
                }),
                warm_eval: Some(WarmEvalMeasurement {
                    concurrency,
                    peak_additional_host_bytes: peak_add_host,
                    peak_total_host_bytes: peak_total_host,
                    peak_additional_device_bytes: peak_add_dev,
                    peak_total_device_bytes: peak_total_dev,
                    after_release_scratch_host_bytes: after_release_host,
                    wall_ms_per_eval: Some(eval_ms / f64::from(concurrency)),
                }),
            },
            limits,
            status,
        })
    }
}

/// Request payload passed on `stdin` as JSON to an [`ExternalRunner`] binary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalRunRequest {
    /// Expected output schema version (`CALIBRATION_SCHEMA_VERSION`).
    pub schema_version: String,
    /// Requested metric identifiers (empty means runner's default suite).
    #[serde(default)]
    pub metrics: Vec<String>,
    /// Requested `(width, height)` test sizes.
    pub sizes: Vec<(u32, u32)>,
    /// Requested concurrency levels (for example `[1, 4]`).
    #[serde(default)]
    pub concurrencies: Vec<u32>,
    /// Whether to include diagnostic-map cases alongside score-only defaults.
    #[serde(default)]
    pub include_maps: bool,
    /// Optional runner-specific JSON parameters.
    #[serde(default)]
    pub extra: serde_json::Value,
}

impl ExternalRunRequest {
    /// Create a default score-only external calibration request for `sizes`.
    #[must_use]
    pub fn new(sizes: Vec<(u32, u32)>) -> Self {
        Self {
            schema_version: CALIBRATION_SCHEMA_VERSION.to_owned(),
            metrics: Vec::new(),
            sizes,
            concurrencies: vec![1],
            include_maps: false,
            extra: serde_json::Value::Null,
        }
    }
}

/// Adapter that invokes an external calibration binary/script over JSON stdin
/// and parses `zenpsy-cal-v1` JSONL samples from stdout.
///
/// This decouples `zenpsy-testkit` from platform-specific memory tooling
/// (custom global tracking allocators, isolated subprocess `VmHWM`, `heaptrack`,
/// GPU VRAM monitors, or cross-host runners).
#[derive(Clone, Debug)]
pub struct ExternalRunner {
    program: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
}

impl ExternalRunner {
    /// Create an external runner for `program`.
    #[must_use]
    pub fn new(program: impl Into<String>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
            env: Vec::new(),
        }
    }

    /// Append a command-line argument.
    #[must_use]
    pub fn arg(mut self, arg: impl Into<String>) -> Self {
        self.args.push(arg.into());
        self
    }

    /// Append multiple command-line arguments.
    #[must_use]
    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.args.extend(args.into_iter().map(Into::into));
        self
    }

    /// Set an environment variable for the child process.
    #[must_use]
    pub fn env(mut self, key: impl Into<String>, val: impl Into<String>) -> Self {
        self.env.push((key.into(), val.into()));
        self
    }

    /// Program executable path or name.
    #[must_use]
    pub fn program(&self) -> &str {
        &self.program
    }

    /// Configured command-line arguments.
    #[must_use]
    pub fn args_slice(&self) -> &[String] {
        &self.args
    }

    /// Configured environment variable overrides.
    #[must_use]
    pub fn env_vars(&self) -> &[(String, String)] {
        &self.env
    }

    /// Execute the external runner, writing `request` as JSON to stdin and
    /// parsing a [`CalibrationPanel`] from stdout JSONL.
    pub fn run(&self, request: &ExternalRunRequest) -> Result<CalibrationPanel, CalibrationError> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = request;
            Err(CalibrationError::UnsupportedPlatform(
                "ExternalRunner subprocess execution is unavailable on wasm32",
            ))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            use std::io::Write;
            use std::process::{Command, Stdio};

            let payload = serde_json::to_vec(request).map_err(|e| CalibrationError::Json {
                line: 0,
                detail: e.to_string(),
            })?;
            let mut cmd = Command::new(&self.program);
            cmd.args(&self.args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            for (k, v) in &self.env {
                cmd.env(k, v);
            }

            let mut child = cmd.spawn().map_err(|e| {
                CalibrationError::Io(format!("failed to spawn {}: {e}", self.program))
            })?;
            if let Some(mut stdin) = child.stdin.take() {
                stdin
                    .write_all(&payload)
                    .map_err(|e| CalibrationError::Io(format!("failed to write stdin: {e}")))?;
            }
            let output = child
                .wait_with_output()
                .map_err(|e| CalibrationError::Io(format!("failed waiting on child: {e}")))?;
            if !output.status.success() {
                return Err(CalibrationError::ExternalRunnerFailed {
                    exit_code: output.status.code(),
                    stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
                });
            }
            let stdout = String::from_utf8_lossy(&output.stdout);
            CalibrationPanel::from_jsonl(&stdout)
        }
    }
}

/// Phase selector for bound validation and holdout model fitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationPhase {
    /// Cold one-shot evaluation peak (`cold_eval.peak_host_bytes`).
    ColdEval,
    /// Reference preparation peak (`prepare.peak_host_bytes`).
    PreparePeak,
    /// Retained persistent reference footprint (`retained.live_host_bytes`).
    Retained,
    /// Additional per-eval scratch + output (`warm_eval.peak_additional_host_bytes`).
    WarmEvalAdditional,
    /// Combined total host peak (`warm_eval.peak_total_host_bytes`).
    WarmEvalTotal,
}

/// Memory axis checked in bound validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryAxis {
    /// Host RAM.
    Host,
    /// Device VRAM.
    Device,
}

/// A single conservative upper-bound miss detected during validation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundMiss {
    /// Index of the offending sample in the [`CalibrationPanel`].
    pub sample_index: usize,
    /// Metric identifier.
    pub metric_id: String,
    /// Phase where the bound missed.
    pub phase: CalibrationPhase,
    /// Memory axis (`Host` or `Device`).
    pub axis: MemoryAxis,
    /// Reported conservative upper bound in bytes.
    pub reported_bound_bytes: u64,
    /// Observed peak or retained bytes.
    pub observed_bytes: u64,
    /// Excess bytes (`observed - reported_bound`).
    pub overflow_bytes: u64,
    /// Ratio `observed / max(1, reported_bound)`.
    pub ratio: f64,
}

/// Aggregate result of checking conservative upper bounds across a panel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundValidationReport {
    /// Number of phase/axis observations checked against a declared upper bound.
    pub checked_bounds: usize,
    /// Number of checked bounds that covered the observed bytes.
    pub passed_bounds: usize,
    /// Detailed list of every bound miss (`observed > upper_bound`).
    pub misses: Vec<BoundMiss>,
    /// Observations where the metric reported no upper bound (`None`).
    pub unknown_bounds: usize,
    /// Samples/phases where the probe did not report an exact byte observation.
    pub unavailable_observations: usize,
}

impl BoundValidationReport {
    /// True when zero conservative upper bounds were violated.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.misses.is_empty()
    }
}

/// Aggregate accuracy report for empirical `estimate_bytes` values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EstimateAccuracyReport {
    /// Number of `(estimate, observed)` pairs evaluated.
    pub sample_count: usize,
    /// Median absolute relative error `|estimate - observed| / max(1, observed)`.
    pub median_abs_rel_err: f64,
    /// 95th percentile absolute relative error.
    pub p95_abs_rel_err: f64,
    /// Maximum absolute relative error.
    pub max_abs_rel_err: f64,
    /// Count of samples where `observed > estimate`.
    pub underestimate_count: usize,
    /// Worst ratio `observed / max(1, estimate)`.
    pub max_underestimate_ratio: f64,
}

/// Affine empirical estimate model `max(0, intercept_bytes + bytes_per_pixel * pixels)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AffineMemoryModel {
    /// Fixed overhead term in bytes.
    pub intercept_bytes: f64,
    /// Slope in bytes per active pixel.
    pub bytes_per_pixel: f64,
}

impl AffineMemoryModel {
    /// Predict typical bytes for `pixels`.
    #[must_use]
    pub fn predict_bytes(&self, pixels: u64) -> u64 {
        let raw = self.intercept_bytes + self.bytes_per_pixel * (pixels as f64);
        if raw <= 0.0 || !raw.is_finite() {
            0
        } else {
            raw.round() as u64
        }
    }
}

/// Conservative envelope model derived strictly from training residuals:
/// `ceil(estimate(pixels) * safety_multiplier) + fixed_margin_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConservativeBoundModel {
    /// Underlying empirical estimate model.
    pub base: AffineMemoryModel,
    /// Multiplicative safety factor (`>= 1.0`).
    pub safety_multiplier: f64,
    /// Additive fixed margin in bytes.
    pub fixed_margin_bytes: u64,
}

impl ConservativeBoundModel {
    /// Predict conservative upper bound in bytes for `pixels`.
    #[must_use]
    pub fn predict_bound_bytes(&self, pixels: u64) -> u64 {
        let est = self.base.predict_bytes(pixels) as f64;
        let scaled = (est * self.safety_multiplier).ceil();
        let base_u64 = if scaled <= 0.0 || !scaled.is_finite() {
            0
        } else {
            scaled as u64
        };
        base_u64.saturating_add(self.fixed_margin_bytes)
    }
}

/// Offline holdout validation report separating empirical estimate accuracy
/// from conservative upper-bound coverage on unseen holdout samples.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HoldoutCalibrationReport {
    /// Metric identifier fitted.
    pub metric_id: String,
    /// Phase fitted.
    pub phase: CalibrationPhase,
    /// Number of training samples used to fit models.
    pub train_count: usize,
    /// Number of unseen holdout samples used strictly for evaluation.
    pub holdout_count: usize,
    /// Empirical affine model fitted on training split.
    pub estimate_model: AffineMemoryModel,
    /// Conservative envelope model fitted on training split.
    pub bound_model: ConservativeBoundModel,
    /// Empirical estimate accuracy on the training split.
    pub train_estimate_accuracy: EstimateAccuracyReport,
    /// Empirical estimate accuracy on the unseen holdout split.
    pub holdout_estimate_accuracy: EstimateAccuracyReport,
    /// Conservative bound misses on the unseen holdout split.
    pub holdout_bound_misses: Vec<BoundMiss>,
    /// Maximum `observed / predicted_bound` across the unseen holdout split.
    pub holdout_max_bound_utilization: f64,
}

/// Collection of [`CalibrationSample`] records supporting JSONL replay,
/// conservative bound validation, and offline train/holdout fitting.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CalibrationPanel {
    /// Samples in panel order.
    pub samples: Vec<CalibrationSample>,
}

impl CalibrationPanel {
    /// Create an empty panel.
    #[must_use]
    pub fn new() -> Self {
        Self {
            samples: Vec::new(),
        }
    }

    /// Push one sample onto the panel.
    pub fn push(&mut self, sample: CalibrationSample) {
        self.samples.push(sample);
    }

    /// Parse a `zenpsy-cal-v1` JSONL string into a panel.
    pub fn from_jsonl(text: &str) -> Result<Self, CalibrationError> {
        let mut samples = Vec::new();
        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let sample: CalibrationSample =
                serde_json::from_str(trimmed).map_err(|e| CalibrationError::Json {
                    line: line_no,
                    detail: e.to_string(),
                })?;
            if sample.schema_version != CALIBRATION_SCHEMA_VERSION {
                return Err(CalibrationError::SchemaMismatch {
                    line: line_no,
                    found: sample.schema_version,
                });
            }
            samples.push(sample);
        }
        Ok(Self { samples })
    }

    /// Serialize this panel as newline-delimited JSON (`zenpsy-cal-v1`).
    pub fn to_jsonl(&self) -> Result<String, CalibrationError> {
        let mut out = String::new();
        for (idx, sample) in self.samples.iter().enumerate() {
            let line = serde_json::to_string(sample).map_err(|e| CalibrationError::Json {
                line: idx + 1,
                detail: e.to_string(),
            })?;
            out.push_str(&line);
            out.push('\n');
        }
        Ok(out)
    }

    /// Read a `zenpsy-cal-v1` JSONL file from disk.
    pub fn read_file(path: impl AsRef<Path>) -> Result<Self, CalibrationError> {
        let text = std::fs::read_to_string(path.as_ref())
            .map_err(|e| CalibrationError::Io(format!("{}: {e}", path.as_ref().display())))?;
        Self::from_jsonl(&text)
    }

    /// Write this panel as JSONL to disk.
    pub fn write_file(&self, path: impl AsRef<Path>) -> Result<(), CalibrationError> {
        let text = self.to_jsonl()?;
        std::fs::write(path.as_ref(), text)
            .map_err(|e| CalibrationError::Io(format!("{}: {e}", path.as_ref().display())))
    }

    /// Validate all declared conservative upper bounds against observed exact
    /// host/device measurements without conflating estimates and bounds.
    #[must_use]
    pub fn validate_bounds(&self) -> BoundValidationReport {
        let mut report = BoundValidationReport {
            checked_bounds: 0,
            passed_bounds: 0,
            misses: Vec::new(),
            unknown_bounds: 0,
            unavailable_observations: 0,
        };

        for (idx, sample) in self.samples.iter().enumerate() {
            if !matches!(sample.status, SampleStatus::Ok) {
                if matches!(sample.status, SampleStatus::ProbeUnavailable) {
                    report.unavailable_observations += 1;
                }
                continue;
            }
            let metric_id = &sample.runner.metric_id;

            // Cold one-shot eval
            if let Some(ref obs) = sample.observations.cold_eval {
                let rep = sample.reported_prepare.as_ref().map(|p| p.operation_peak);
                check_slot(
                    &mut report,
                    idx,
                    metric_id,
                    CalibrationPhase::ColdEval,
                    MemoryAxis::Host,
                    rep.and_then(|f| f.host.upper_bound_bytes),
                    obs.peak_host_bytes,
                );
                if sample.limits.sees_device_vram {
                    check_slot(
                        &mut report,
                        idx,
                        metric_id,
                        CalibrationPhase::ColdEval,
                        MemoryAxis::Device,
                        rep.and_then(|f| f.device.upper_bound_bytes),
                        obs.peak_device_bytes,
                    );
                }
            }

            // Prepare peak
            if let Some(ref obs) = sample.observations.prepare {
                let rep = sample.reported_prepare.as_ref().map(|p| p.prepare_peak);
                check_slot(
                    &mut report,
                    idx,
                    metric_id,
                    CalibrationPhase::PreparePeak,
                    MemoryAxis::Host,
                    rep.and_then(|f| f.host.upper_bound_bytes),
                    obs.peak_host_bytes,
                );
                if sample.limits.sees_device_vram {
                    check_slot(
                        &mut report,
                        idx,
                        metric_id,
                        CalibrationPhase::PreparePeak,
                        MemoryAxis::Device,
                        rep.and_then(|f| f.device.upper_bound_bytes),
                        obs.peak_device_bytes,
                    );
                }
            }

            // Retained after prepare
            if let Some(ref obs) = sample.observations.retained {
                let rep = sample.reported_prepare.as_ref().map(|p| p.retained);
                check_slot(
                    &mut report,
                    idx,
                    metric_id,
                    CalibrationPhase::Retained,
                    MemoryAxis::Host,
                    rep.and_then(|f| f.host.upper_bound_bytes),
                    obs.live_host_bytes,
                );
                if sample.limits.sees_device_vram {
                    check_slot(
                        &mut report,
                        idx,
                        metric_id,
                        CalibrationPhase::Retained,
                        MemoryAxis::Device,
                        rep.and_then(|f| f.device.upper_bound_bytes),
                        obs.live_device_bytes,
                    );
                }
            }

            // Warm eval (additional scratch+output & combined total)
            if let Some(ref obs) = sample.observations.warm_eval {
                let c = u64::from(obs.concurrency.max(1));
                let add_host_bound = sample.reported_eval.as_ref().and_then(|e| {
                    let s = e.eval_scratch.host.upper_bound_bytes?;
                    let o = e.output.host.upper_bound_bytes?;
                    Some(s.saturating_add(o).saturating_mul(c))
                });
                check_slot(
                    &mut report,
                    idx,
                    metric_id,
                    CalibrationPhase::WarmEvalAdditional,
                    MemoryAxis::Host,
                    add_host_bound,
                    obs.peak_additional_host_bytes,
                );
                let total_host_bound = match (
                    sample
                        .reported_prepare
                        .as_ref()
                        .and_then(|p| p.retained.host.upper_bound_bytes),
                    add_host_bound,
                ) {
                    (Some(r), Some(a)) => Some(r.saturating_add(a)),
                    _ => None,
                };
                check_slot(
                    &mut report,
                    idx,
                    metric_id,
                    CalibrationPhase::WarmEvalTotal,
                    MemoryAxis::Host,
                    total_host_bound,
                    obs.peak_total_host_bytes,
                );
            }
        }

        report
    }

    /// Evaluate accuracy of metrics' reported empirical `estimate_bytes` for
    /// `phase` across all matching samples (optionally filtered by `metric_id`).
    #[must_use]
    pub fn evaluate_reported_estimates(
        &self,
        metric_id: Option<&str>,
        phase: CalibrationPhase,
    ) -> EstimateAccuracyReport {
        let mut pairs = Vec::new();
        for sample in &self.samples {
            if !matches!(sample.status, SampleStatus::Ok) {
                continue;
            }
            if let Some(want) = metric_id
                && sample.runner.metric_id != want
            {
                continue;
            }
            if let (Some(est), Some(obs)) = (
                reported_estimate_host(sample, phase),
                observed_host(sample, phase),
            ) {
                pairs.push((est, obs));
            }
        }
        summarize_estimate_pairs(&pairs)
    }

    /// Fit an affine empirical estimate model and a separate conservative
    /// upper-bound model on a deterministic training split, then validate both
    /// on an unseen holdout split.
    ///
    /// Split selection:
    /// - If any eligible sample specifies `split_group == Some("holdout")`,
    ///   samples labeled `"holdout"` form the holdout split and all others form
    ///   the training split.
    /// - Otherwise, eligible samples are sorted deterministically by
    ///   `(pixels, width, height, storage, maps_requested, concurrency)` and
    ///   every `holdout_stride.max(2)`-th sample (offset 1) is held out.
    pub fn fit_and_validate_holdout(
        &self,
        metric_id: &str,
        phase: CalibrationPhase,
        holdout_stride: usize,
    ) -> Result<HoldoutCalibrationReport, CalibrationError> {
        let mut eligible: Vec<(usize, &CalibrationSample, u64)> = self
            .samples
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| {
                if !matches!(s.status, SampleStatus::Ok) || s.runner.metric_id != metric_id {
                    return None;
                }
                let obs = observed_host(s, phase)?;
                Some((idx, s, obs))
            })
            .collect();

        if eligible.len() < 3 {
            return Err(CalibrationError::InsufficientSamples {
                needed: 3,
                found: eligible.len(),
            });
        }

        let explicit_holdout = eligible
            .iter()
            .any(|(_, s, _)| s.operation.split_group.as_deref() == Some("holdout"));

        let mut train = Vec::new();
        let mut holdout = Vec::new();
        if explicit_holdout {
            for item in eligible {
                if item.1.operation.split_group.as_deref() == Some("holdout") {
                    holdout.push(item);
                } else {
                    train.push(item);
                }
            }
        } else {
            eligible.sort_by(|a, b| {
                (
                    a.1.input.pixels,
                    a.1.input.width,
                    a.1.input.height,
                    &a.1.input.storage,
                    a.1.operation.maps_requested,
                    a.1.operation.concurrency,
                )
                    .cmp(&(
                        b.1.input.pixels,
                        b.1.input.width,
                        b.1.input.height,
                        &b.1.input.storage,
                        b.1.operation.maps_requested,
                        b.1.operation.concurrency,
                    ))
            });
            let stride = holdout_stride.max(2);
            for (rank, item) in eligible.into_iter().enumerate() {
                if rank % stride == 1 {
                    holdout.push(item);
                } else {
                    train.push(item);
                }
            }
        }

        if train.len() < 2 || holdout.is_empty() {
            return Err(CalibrationError::InsufficientSamples {
                needed: 3,
                found: train.len() + holdout.len(),
            });
        }

        // Fit affine OLS model on training split only.
        let estimate_model = fit_affine_ols(&train);

        // Derive conservative bound envelope strictly from training residuals.
        let mut max_ratio = 1.0_f64;
        let mut max_residual_bytes = 0u64;
        for (_, s, obs) in &train {
            let pred = estimate_model.predict_bytes(s.input.pixels);
            if pred == 0 {
                max_residual_bytes = max_residual_bytes.max(*obs);
            } else {
                let ratio = (*obs as f64) / (pred as f64);
                if ratio > max_ratio {
                    max_ratio = ratio;
                }
            }
        }
        // Add a modest 5% envelope cushion on top of worst training ratio plus
        // fixed overhead margin to absorb allocator rounding on unseen sizes.
        let bound_model = ConservativeBoundModel {
            base: estimate_model,
            safety_multiplier: (max_ratio * 1.05).max(1.05),
            fixed_margin_bytes: max_residual_bytes.max(64 * 1024),
        };

        let train_pairs: Vec<(u64, u64)> = train
            .iter()
            .map(|(_, s, obs)| (estimate_model.predict_bytes(s.input.pixels), *obs))
            .collect();
        let holdout_pairs: Vec<(u64, u64)> = holdout
            .iter()
            .map(|(_, s, obs)| (estimate_model.predict_bytes(s.input.pixels), *obs))
            .collect();

        let mut holdout_bound_misses = Vec::new();
        let mut holdout_max_util = 0.0_f64;
        for (sample_index, s, obs) in &holdout {
            let bound = bound_model.predict_bound_bytes(s.input.pixels);
            let util = (*obs as f64) / (bound.max(1) as f64);
            if util > holdout_max_util {
                holdout_max_util = util;
            }
            if *obs > bound {
                holdout_bound_misses.push(BoundMiss {
                    sample_index: *sample_index,
                    metric_id: metric_id.to_owned(),
                    phase,
                    axis: MemoryAxis::Host,
                    reported_bound_bytes: bound,
                    observed_bytes: *obs,
                    overflow_bytes: obs - bound,
                    ratio: util,
                });
            }
        }

        Ok(HoldoutCalibrationReport {
            metric_id: metric_id.to_owned(),
            phase,
            train_count: train.len(),
            holdout_count: holdout.len(),
            estimate_model,
            bound_model,
            train_estimate_accuracy: summarize_estimate_pairs(&train_pairs),
            holdout_estimate_accuracy: summarize_estimate_pairs(&holdout_pairs),
            holdout_bound_misses,
            holdout_max_bound_utilization: holdout_max_util,
        })
    }
}

fn check_slot(
    report: &mut BoundValidationReport,
    sample_index: usize,
    metric_id: &str,
    phase: CalibrationPhase,
    axis: MemoryAxis,
    reported_bound: Option<u64>,
    observed: Option<u64>,
) {
    let Some(obs) = observed else {
        report.unavailable_observations += 1;
        return;
    };
    let Some(bound) = reported_bound else {
        report.unknown_bounds += 1;
        return;
    };
    report.checked_bounds += 1;
    if obs <= bound {
        report.passed_bounds += 1;
    } else {
        report.misses.push(BoundMiss {
            sample_index,
            metric_id: metric_id.to_owned(),
            phase,
            axis,
            reported_bound_bytes: bound,
            observed_bytes: obs,
            overflow_bytes: obs - bound,
            ratio: (obs as f64) / (bound.max(1) as f64),
        });
    }
}

fn reported_estimate_host(sample: &CalibrationSample, phase: CalibrationPhase) -> Option<u64> {
    match phase {
        CalibrationPhase::ColdEval => {
            sample
                .reported_prepare
                .as_ref()?
                .operation_peak
                .host
                .estimate_bytes
        }
        CalibrationPhase::PreparePeak => {
            sample
                .reported_prepare
                .as_ref()?
                .prepare_peak
                .host
                .estimate_bytes
        }
        CalibrationPhase::Retained => {
            sample
                .reported_prepare
                .as_ref()?
                .retained
                .host
                .estimate_bytes
        }
        CalibrationPhase::WarmEvalAdditional => {
            let e = sample.reported_eval.as_ref()?;
            let c = u64::from(
                sample
                    .observations
                    .warm_eval
                    .as_ref()
                    .map_or(1, |w| w.concurrency.max(1)),
            );
            let s = e.eval_scratch.host.estimate_bytes?;
            let o = e.output.host.estimate_bytes?;
            Some(s.saturating_add(o).saturating_mul(c))
        }
        CalibrationPhase::WarmEvalTotal => {
            let r = sample
                .reported_prepare
                .as_ref()?
                .retained
                .host
                .estimate_bytes?;
            let add = reported_estimate_host(sample, CalibrationPhase::WarmEvalAdditional)?;
            Some(r.saturating_add(add))
        }
    }
}

fn observed_host(sample: &CalibrationSample, phase: CalibrationPhase) -> Option<u64> {
    match phase {
        CalibrationPhase::ColdEval => sample.observations.cold_eval.as_ref()?.peak_host_bytes,
        CalibrationPhase::PreparePeak => sample.observations.prepare.as_ref()?.peak_host_bytes,
        CalibrationPhase::Retained => sample.observations.retained.as_ref()?.live_host_bytes,
        CalibrationPhase::WarmEvalAdditional => {
            sample
                .observations
                .warm_eval
                .as_ref()?
                .peak_additional_host_bytes
        }
        CalibrationPhase::WarmEvalTotal => {
            sample
                .observations
                .warm_eval
                .as_ref()?
                .peak_total_host_bytes
        }
    }
}

fn fit_affine_ols(train: &[(usize, &CalibrationSample, u64)]) -> AffineMemoryModel {
    let n = train.len() as f64;
    let mean_x = train
        .iter()
        .map(|(_, s, _)| s.input.pixels as f64)
        .sum::<f64>()
        / n;
    let mean_y = train.iter().map(|(_, _, y)| *y as f64).sum::<f64>() / n;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    for (_, s, y) in train {
        let dx = (s.input.pixels as f64) - mean_x;
        let dy = (*y as f64) - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
    }
    if sxx <= f64::EPSILON {
        let slope = if mean_x > 0.0 { mean_y / mean_x } else { 0.0 };
        return AffineMemoryModel {
            intercept_bytes: 0.0,
            bytes_per_pixel: slope.max(0.0),
        };
    }
    let slope = (sxy / sxx).max(0.0);
    let intercept = (mean_y - slope * mean_x).max(0.0);
    AffineMemoryModel {
        intercept_bytes: intercept,
        bytes_per_pixel: slope,
    }
}

fn summarize_estimate_pairs(pairs: &[(u64, u64)]) -> EstimateAccuracyReport {
    if pairs.is_empty() {
        return EstimateAccuracyReport {
            sample_count: 0,
            median_abs_rel_err: 0.0,
            p95_abs_rel_err: 0.0,
            max_abs_rel_err: 0.0,
            underestimate_count: 0,
            max_underestimate_ratio: 0.0,
        };
    }
    let mut rel_errs = Vec::with_capacity(pairs.len());
    let mut under_count = 0usize;
    let mut max_under_ratio = 0.0_f64;
    for &(est, obs) in pairs {
        let denom = obs.max(1) as f64;
        let err = ((est as f64) - (obs as f64)).abs() / denom;
        rel_errs.push(err);
        if obs > est {
            under_count += 1;
            let r = (obs as f64) / (est.max(1) as f64);
            if r > max_under_ratio {
                max_under_ratio = r;
            }
        }
    }
    rel_errs.sort_by(|a, b| a.total_cmp(b));
    let n = rel_errs.len();
    let median = if n % 2 == 1 {
        rel_errs[n / 2]
    } else {
        0.5 * (rel_errs[n / 2 - 1] + rel_errs[n / 2])
    };
    let p95_idx = ((n - 1) * 95) / 100;
    let p95 = rel_errs[p95_idx];
    let max = rel_errs[n - 1];
    EstimateAccuracyReport {
        sample_count: n,
        median_abs_rel_err: median,
        p95_abs_rel_err: p95,
        max_abs_rel_err: max,
        underestimate_count: under_count,
        max_underestimate_ratio: max_under_ratio,
    }
}

/// Ensure unused-import cleanliness across targets.
const _: fn(BoundScope) -> &'static str = BoundScope::as_str;
const _: fn(MapRequest<'_>) -> bool = |m| !matches!(m, MapRequest::None);
