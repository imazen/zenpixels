# ZenPsyAPI Resource Planning & External Calibration Contract

This document specifies the pre-allocation resource planning contract in
`zenpsy-api::resource` and the conformance/calibration harness in
`zenpsy-testkit::{resource, calibration}`.

## 1. Goals & Alignment with `zencodec::estimate`

Image quality metrics vary widely in memory footprint and compute cost — from
~36 B/px streaming statistics up to >180 B/px multi-scale pyramids plus optional
full-resolution diagnostic heatmaps and GPU/VRAM state. Callers, encoders, and
batch orchestrators need to predict peak host RAM, device VRAM, wall/CPU time,
and thread scaling **before** allocating pyramids or launching concurrent jobs.

`zenpsy-api::resource` intentionally mirrors the sealed vocabulary of
`zencodec::estimate` (`SimdTier`, `ComputeEnvironment`, `ThreadingInformation`,
and `ResourcePlan::at_cores`) without adding any Cargo dependency between
`zenpsy-api` and `zencodec`. All planning types are `#![no_std]` + `alloc`,
`#![forbid(unsafe_code)]`, MSRV 1.88, and 100% additive on `zenpsy-api 0.1`
(unimplemented metrics default to `ResourcePlan::unknown(...)` with zero heap
allocations).

## 2. Memory Ownership, Lifetimes, and Zero Double-Counting

Every `ResourcePlan` splits metric-owned allocations into disjoint buckets, each
carried as a `MemoryFootprint { host, device }` (host RAM and device VRAM are
never summed):

| Bucket | Lifetime & Ownership | Multiplied by concurrency `C`? |
|---|---|---|
| `prepare_peak` | Inclusive peak live memory during `prepare_reference` / `prepare_region` / `prepare_patch_session` (`prepare_peak >= retained`). Always `0` on `Evaluate`, `WarmEvaluate`, and `PatchProbe`. | No (1 prepare) |
| `retained` | Persistent cache memory owned by the prepared object after preparation returns. Charged **once** at prepare/session init and **always `0`** on `WarmEvaluate` / `PatchProbe` / zero-copy parent-borrowing `PrepareRegion`. | No (charged once) |
| `eval_scratch` | Per-concurrent-call working memory (including lazily retained reusable scratch released by `release_scratch()`), excluding `retained`, `output`, and caller-owned input slabs. | Yes (`× C`) |
| `output` | Owned bytes returned to the caller per evaluation (for example owned `Vec<f32>` heatmaps under `OutputDelivery::Owned`). Always `0` for zero-copy `OutputDelivery::Lending` callbacks. | Yes (`× C`) |
| `context_init` | Optional one-time per-process or per-device initialization (for example GPU context/pipelines). | No (charged once per process/device) |

**Caller-owned input buffers** (`FrameView` pixel slabs) are strictly excluded
from `ResourcePlan`. Callers that eagerly collect queued inputs before dispatch
(for example an eager batch queue holding all `Vec<Task>` inputs simultaneously
prior to sorting and scheduling) add `FrameSpec::uncompressed_bytes()` explicitly
on top of the metric plans via `zenpsy_testkit::resource::orchestrator::EagerBatchAccounting`
or equivalent host-side accounting.

### Composition Formulas

- **One-shot or single plan at concurrency `C`:**
  `operation_peak(C) = max(prepare_peak, retained + C * (eval_scratch + output))`
- **Prepared reference + `C` simultaneous warm evaluations (`ResourcePlan::combine_warm`):**
  `max(prep.prepare_peak, prep.retained + C * (eval.eval_scratch + eval.output))`
- **Parent reference + `C` concurrent regions (`ResourcePlan::combine_region`):**
  `max(parent.prepare_peak, parent.retained + C * max(reg_prep.prepare_peak, reg_prep.retained + reg_eval.eval_scratch + reg_eval.output))`
- **Parent reference + incremental patch session (`ResourcePlan::combine_patch_session`):**
  `max(parent.prepare_peak, parent.retained + max(sess.prepare_peak, sess.retained + patch.eval_scratch + patch.output))`

## 3. Bounds vs. Estimates vs. Unknowns

Every byte slot is a `MemoryAmount` separating:

- `estimate_bytes: Option<u64>` — empirical/typical bytes (for cost planning and throughput modeling)
- `upper_bound_bytes: Option<u64>` — conservative upper bound (for admission gating)

Invariants enforced by `MemoryAmount` and `ResourcePlan::validate_invariants()`:

1. Whenever both are present, `estimate_bytes <= upper_bound_bytes`.
2. Unknowns (`None`) propagate strictly through `saturating_add`, `max_envelope`,
   and `saturating_mul(n >= 1)` — they never collapse silently to `0`.
3. `BoundScope` declares honestly what `upper_bound_bytes` covers:
   - `BoundScope::None` — no conservative upper bound claimed.
   - `BoundScope::MetricOwned` — covers allocations owned by the metric crate
     (excluding allocator fragmentation, global thread pools, and opaque third-party scratch).
   - `BoundScope::AllKnownDependencies` — covers metric-owned allocations plus
     modeled dependency buffers (excluding OS page rounding, allocator arena retention,
     and global runtime/driver pools).

## 4. Honest Budget & Orchestrator Boundary

`zenpsy-api` does **not** add a fake in-metric hard byte-cap option to `EvalOpts`,
because metrics cannot intercept allocator arena retention, thread-pool stacks,
or third-party/driver allocations mid-call. Instead:

- Metrics expose pre-allocation `plan_resources`, `plan_prepare`, `plan_eval`,
  `plan_region`, `plan_patch_session`, and `plan_patch` (all forwarded identically
  through `Erased` / `Dyn*` trait objects) and refuse invalid geometry, pending
  orientations, `max_pixels`, unsupported map keys, and overflowing dimensions
  **before** allocating.
- Callers inspect `BudgetCheck::{FitsBound, FitsEstimateOnly, ExceedsEstimate, ExceedsBound, Unknown}`
  via `plan.fits_host_budget(limit)` / `plan.fits_device_budget(limit)`.
- External orchestrators own admission policy, queueing, reservations, device
  scheduling, eager batch input accounting, and empty-box progress rules (such as
  admitting a single oversized job alone when `in_flight_jobs == 0` so queues do
  not deadlock, then deferring concurrent jobs until it completes — modeled in
  `zenpsy_testkit::resource::orchestrator::BoxAdmissionPolicy`).

## 5. Repeatable Conformance & External Calibration Harness

`zenpsy-testkit` provides two complementary test/calibration layers:

### Contract Conformance (`zenpsy_testkit::resource`)

- `check_resource_plan(&metric, &profile)`
- `check_prepared_resource_plan(&metric, &profile)`
- `check_region_resource_plan(&metric, &profile)`
- `check_patch_resource_plan(&metric, &profile)`
- `check_erased_resource_plan(metric, &profile)`

These verify invariants (`prepare_peak >= retained`, CPU VRAM == 0), pre-allocation
refusals, overflow safety on `u32::MAX × u32::MAX`, maps-OFF vs maps-ON and
`Owned` vs `Lending` monotonicity, contiguous/strided/banded inputs, `at_cores`
monotonicity, cache-charged-once semantics, concurrent scratch scaling, typed vs.
erased parity, and post-cancellation / post-refusal / `release_scratch()` cleanup.

### External Calibration & Holdout Replay (`zenpsy_testkit::calibration`)

- **Schema `zenpsy-cal-v1` (JSONL):** one self-contained JSON object per sample
  recording `runner`, `hardware`, `input`, `operation`, `reported_prepare`,
  `reported_eval`, `observations` (`cold_eval`, `prepare`, `retained`, `warm_eval`),
  explicit `limits` (`ObservationLimits`), and `status`.
- **Observation limits honesty:** Linux `/proc/self/status` (`VmRSS`/`VmHWM`) is
  coarse (monotonic HWM per process, allocator arena retention); non-Linux and
  `wasm32` targets report `ProbeUnavailable` rather than fabricating zeros.
  Exact heap peaks require an instrumented tracking allocator (`MemoryProbe`) or
  an isolated subprocess binary driven through `ExternalRunner`.
- **Separated validation and fitting:**
  1. `CalibrationPanel::validate_bounds()` checks declared conservative
     `upper_bound_bytes` against measured peaks, reporting every miss (`BoundMiss`)
     and counting `unknown_bounds` and `unavailable_observations` separately.
  2. `CalibrationPanel::evaluate_reported_estimates()` reports median/p95/max
     relative error and underestimate ratios for empirical `estimate_bytes`.
  3. `CalibrationPanel::fit_and_validate_holdout()` fits an affine empirical
     estimate (`intercept + bpp * pixels`) and a separate conservative envelope
     strictly on a training split, then validates both on an unseen holdout split.

## 6. Current Ecosystem Inventory

Live `zenpsy-api` metric implementations adopting this contract:

| Crate / Metric | Operations Modeled | Maps | Notes |
|---|---|---|---|
| `fast-ssim2` (`Ssimulacra2`) | Cold, Prepare, Warm, Region, Patch | `diffmap` | Zero-copy linear planar vs. packed unpack; zero-retained regions; patch session ~2× pyramid. |
| `zensim` (`Zensim` / `ZenpsyMetric`) | Cold, Prepare, Warm, Region (Profile B) | `error_map` | Distinguishes Profile A vs. lightweight Profile B (`RefMoments2`); zero-retained regions. |
| `cvvdp` (`CvvdpSpatial`, `Cvvdp`) | Cold, Prepare, Warm, Patch (`Cvvdp`) | `diffmap` (`CvvdpSpatial`) | Separates spatial pyramid (`CvvdpSpatial`) and incremental score-only (`Cvvdp`) adapters. |
| `butteraugli` (`ButteraugliMetric`) | Cold, Prepare, Warm, Region | `diffmap` | Honors `single_resolution`, `Numerics`, `iir-blur`, `scratch_cache_bytes`, and `max_threads`. |
| `margarine` (`MargarineMetric`) | Cold, Prepare, Warm, Region | `diffmap` | Models `single_resolution` pyramid/scratch and `rayon` `max_threads` refusal. |
