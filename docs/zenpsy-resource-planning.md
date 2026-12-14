# ZenPsyAPI Resource Planning & Algebraic Calibration

Pre-allocation resource planning in `zenpsy-api` lets schedulers, encoders, and
benchmark harnesses budget host RAM, device VRAM, and concurrency **before**
decoding or allocating metric workspaces — while keeping per-IQA adapter code
under ~30–50 lines via externally calibrated `const` algebraic profiles.

## 1. Contract (`zenpsy-api`)

- **Inputs without pixel buffers:** `FrameSpec` describes `(width, height)`,
  packed/planar layout, `StorageKind`, `Orientation`, and HDR presence.
- **Phase-separated `ResourcePlan`:** every metric-owned plan separates:
  - `context_init`: one-time process/context statics (e.g. `OnceLock` model
    weights or GPU pipeline compile), charged once per process.
  - `prepare_peak`: peak working set during `prepare_reference` (inclusive of
    `retained`).
  - `retained`: persistent cache retained after preparation (`0` on warm eval
    and zero-copy region plans).
  - `eval_scratch`: per-lane transient working set for one candidate evaluation
    or patch probe.
  - `output`: per-lane owned output buffers (`0` for score-only or
    `OutputDelivery::Lending`).
- **Concurrency & multi-candidate math:**
  `ResourcePlan::combined_prepare_and_eval_host(&prep, &eval, lanes)` computes
  `max(prep.prepare_peak, prep.retained + lanes * (eval.eval_scratch + eval.output))`
  so `1 ref × N candidates` never double-counts the prepared cache.
- **Ownership boundary:** all reported amounts are **metric-owned**. Caller-owned
  decoded input frames (for example an eager batch kept resident in RAM) are
  accounted separately by the caller/orchestrator.
- **`Unknown` vs `0`:** unmodeled metrics default to `MemoryAmount::Unknown`
  (never coerced to `0`), while exact zero-copy operations report
  `MemoryAmount::ZERO`.

## 2. Universal Algebraic Cost Model (`ScaleLayout` + `MemoryFormula` + `MetricCostProfile`)

Instead of hand-maintaining bespoke byte arithmetic in every metric crate,
`zenpsy-api` provides a `no_std`, `Copy`, `const`-constructible cost model:

- **`ScaleLayout { max_scales, min_scale_dim, min_input_dim, row_align_px }`**:
  models adaptive multiscale cutoffs (e.g. `min(w, h) >= 15` for 2-scale
  butteraugli/margarine, `>= 16` for 6-scale fast-ssim2, `>= 8` for 16-scale
  cvvdp), minimum-clamped inputs (`>= 64` for zensim A), and SIMD/GPU row pitch
  alignment (`16` px SIMD, `64` px GPU 256 B f32 pitch).
- **`MemoryFormula`** evaluates non-negative `q8` fixed-point byte laws across:
  - constant `fixed_bytes`,
  - 1D row/column rings (`per_col_bytes * w_0 + per_row_bytes * h_0`),
  - **nonsymmetric per-scale plane counts** (`scale_bpp_q8: [scale0, scale1, scale2, tail_3+]`),
  - **capped streaming strips & 2D tiles** (`strip_rows`, `tile_cols`,
    `strip_scale0_bpp_q8`, `strip_all_bpp_q8`),
  - **parallel worker thread scaling** (`worker_fixed_bytes`,
    `worker_per_col_bytes`, `worker_strip_bpp_q8`, `worker_px_bpp_q8` scaled by
    `eff_threads - 1` up to `max_scaling_threads`, gated by an optional
    `parallel_min_pixels` activation threshold and `worker_cap_bytes` budget cap
    via `with_worker_limits`), and
  - conservative upper-bound envelope (`bound_margin_pct`, `bound_slack_bytes`).
- **`MetricCostProfile`** combines host/device formulas, layout unpack deltas
  (`RGB8`, `RGBF32`, banded planar), map scratch & owned-output deltas, optional
  dedicated cold one-shot streaming formulas (`with_cold_eval`, used for
  score-only `OperationKind::Evaluate` when cold evaluation avoids retaining a
  full prepared reference cache), patch session halo/formulas, and
  `plan_standard_rgb(...)` into one reusable engine. Discrete algorithmic
  configurations (such as `single_resolution`, Profile A vs B, serial vs
  parallel factories, or streaming vs full-frame modes) select or parameterize
  their `MetricCostProfile`.

## 3. External Runtime Custom-Allocator Fitter (`zenpsy-testkit::calibration`)

Coefficients are learned directly from runtime allocations rather than guessed:

1. Plug a `#[global_allocator]` tracking allocator (and optional GPU VRAM
   counter) into `zenpsy_testkit::calibration::MemoryProbe`.
2. `calibrate_prepared_metric(&mut metric, &spec, &mut probe)` runs:
   - first-call `measure_context_init` (`OnceLock` statics),
   - a **2D multi-regime training grid** (`CalibrationGrid::standard`):
     adaptive multiscale activation ladder (`8×8..96×96`), extreme tall/wide
     aspect ratios (`32×512..1024×48`) so `{1, w, h, scale_px[0..4], strip0, strip_all}`
     are linearly independent, and steady-state sizes (`128×96..1024×768`),
   - relative-error weighted NNLS (`fit_memory_formula`) with strip-knee search,
     uniform vs nonsymmetric 4-scale BIC/MDL sparsification, and conservative
     upper-bound fitting,
   - paired differentials for `RGB8`/`RGBF32` unpack, owned/lending maps,
     optional dedicated cold one-shot streaming (`spec.calibrate_cold`), and
     serial (`max_threads=1`) vs parallel (`max_threads=T`) worker scaling
     (respecting `spec.parallel_min_pixels` and `spec.worker_cap_bytes`), and
   - **independent odd/unaligned holdout validation** (`17×19..1280×720`) that
     was never seen during fitting.
3. `emit_rust_profile(&report.profile, "COST_PROFILE")` prints the exact Rust
   `const` block to commit in the metric crate; `verify_live_metric_plans`
   re-verifies live trait implementations against the holdout grid to catch
   memory regressions or formula drift automatically.
