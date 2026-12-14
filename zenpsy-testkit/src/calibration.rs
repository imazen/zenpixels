//! Runtime custom-allocator calibration fitter & independent holdout verifier
//! for [`zenpsy_api::MetricCostProfile`] and [`zenpsy_api::MemoryFormula`].
//!
//! # Architecture
//!
//! 1. **2D multi-regime geometry grid** ([`CalibrationGrid`]): probes adaptive
//!    multiscale activation (`8..96`), extreme tall/wide aspects (`32×512`,
//!    `1024×48`) so `{1, w, h, scale_px[0..4], strip0, strip_all}` are linearly
//!    independent, standard/large frames (`128×96..1024×768`), and an
//!    **independent odd/unaligned holdout grid** never touched during fitting.
//! 2. **Relative-error weighted NNLS** ([`fit_memory_formula`]): weights each
//!    point by `1 / max(obs, 4096)` so small images and large images carry equal
//!    relative weight, enforces non-negative physical coefficients, searches
//!    strip/tile knees (`strip_rows`, `tile_cols`), compares uniform vs
//!    nonsymmetric 4-scale models via BIC/MDL pruning, and fits a conservative
//!    upper-bound envelope (`bound_margin_pct`, `bound_slack_bytes`).
//! 3. **Differential fits:** learns paired layout unpack deltas (`RGB8`,
//!    `RGBF32`), map scratch & owned-output deltas, and serial-vs-parallel
//!    thread scaling (`worker_*`), then emits a ready-to-commit Rust `const`
//!    via [`emit_rust_profile`].

use crate::fixtures;
use core::fmt::Write as _;
use core::num::NonZeroUsize;
use std::time::Instant;
use zenpsy_api::{
    EvalOpts, FrameSpec, MemoryAmount, MemoryFootprint, MemoryFormula, MetricCostProfile,
    OutputDelivery, PrepareReference, ResourcePlan, ResourceQuery, ScaleLayout, plan_prepare,
    plan_score, prepare_reference, score,
};

/// Safe memory observation probe implemented by an external runner (typically
/// backed by a `#[global_allocator]` tracking allocator and optional GPU VRAM
/// counters).
pub trait MemoryProbe {
    /// Current live heap bytes owned by this process, if observable.
    fn live_host_bytes(&self) -> Option<u64>;
    /// Reset peak tracking for a new measurement window.
    fn begin_window(&mut self);
    /// Peak live heap bytes observed since [`Self::begin_window`].
    fn window_peak_host_bytes(&self) -> Option<u64>;
    /// Current live device (VRAM) bytes, if observable.
    fn live_device_bytes(&self) -> Option<u64> {
        None
    }
    /// Peak device (VRAM) bytes since [`Self::begin_window`].
    fn window_peak_device_bytes(&self) -> Option<u64> {
        None
    }
}

/// One measured `(width, height, bytes)` point for algebraic fitting.
#[derive(Clone, Copy, Debug)]
pub struct ByteSample {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Observed host or device bytes.
    pub bytes: u64,
}

/// Multi-regime 2D geometry grids separating adaptive scale cutoffs, 1D rings,
/// 2D strips/tiles, and odd/unaligned holdouts.
#[derive(Clone, Debug)]
pub struct CalibrationGrid {
    /// Geometries used for fitting (multiscale ladder + extreme aspects + standard sizes).
    pub train: Vec<(u32, u32)>,
    /// Independent unseen geometries used strictly for holdout validation.
    pub holdout: Vec<(u32, u32)>,
    /// Subset used for layout/map/thread differential measurements.
    pub diff_sizes: Vec<(u32, u32)>,
}

impl CalibrationGrid {
    /// Standard 2D multi-regime grid filtered to `min_size` and capped at `max_dim`.
    pub fn standard(min_size: (u32, u32), max_dim: u32) -> Self {
        let ok = |&(w, h): &(u32, u32)| {
            w >= min_size.0 && h >= min_size.1 && w <= max_dim && h <= max_dim
        };
        let train = [
            // Regime A: adaptive multiscale activation ladder
            (8, 8),
            (12, 12),
            (14, 14),
            (15, 15),
            (16, 16),
            (24, 24),
            (32, 32),
            (48, 48),
            (64, 64),
            (96, 96),
            // Regime B: extreme tall/wide aspects separating w, h, strip_rows, w*h
            (512, 32),
            (1024, 48),
            (768, 96),
            (32, 512),
            (48, 1024),
            (96, 768),
            (640, 192),
            (512, 256),
            // Regime C: standard & large steady-state geometries (including
            // non-power-of-two heights to trigger remainder-strip pool reuse)
            (128, 96),
            (256, 192),
            (360, 290),
            (384, 256),
            (512, 384),
            (768, 512),
            (1024, 768),
        ]
        .into_iter()
        .filter(ok)
        .collect();

        let holdout = [
            // Odd/unaligned + unseen aspect ratios + 720p
            (17, 19),
            (63, 65),
            (113, 89),
            (200, 300),
            (600, 140),
            (140, 600),
            (400, 300),
            (800, 600),
            (1280, 720),
        ]
        .into_iter()
        .filter(ok)
        .collect();

        let diff_sizes = [
            (64, 64),
            (128, 96),
            (256, 192),
            (192, 640),
            (640, 256),
            (512, 384),
            (768, 512),
            (1024, 768),
        ]
        .into_iter()
        .filter(ok)
        .collect();

        Self {
            train,
            holdout,
            diff_sizes,
        }
    }
}

/// Configuration for [`fit_memory_formula`].
#[derive(Clone, Debug)]
pub struct FitConfig {
    /// Candidate strip heights searched during model selection (`0` = no strip).
    pub candidate_strip_rows: Vec<u16>,
    /// Candidate 2D tile widths searched (`0` = full-width row strips).
    pub candidate_tile_cols: Vec<u16>,
    /// Extra safety margin percentage added on top of worst training overshoot.
    pub safety_margin_pct: u16,
    /// Minimum additive slack floor in bytes (covers allocator fragmentation).
    pub min_slack_bytes: u64,
    /// Relative-error floor denominator (prevents tiny byte counts from dominating).
    pub rel_floor_bytes: f64,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            candidate_strip_rows: vec![0, 64, 96, 128, 160, 168, 176, 256, 320, 384],
            candidate_tile_cols: vec![0],
            safety_margin_pct: 12,
            min_slack_bytes: 64 * 1024,
            rel_floor_bytes: 4096.0,
        }
    }
}

/// Summary statistics of a fitted formula on its training set.
#[derive(Clone, Copy, Debug)]
pub struct FitMetrics {
    /// Median absolute relative error across samples.
    pub median_abs_rel_err: f64,
    /// Maximum relative error across samples.
    pub max_abs_rel_err: f64,
    /// Number of non-zero algebraic terms retained after sparsification.
    pub active_terms: usize,
    /// Maximum `observed / upper_bound` utilization (`<= 1.0` means 0 misses).
    pub max_bound_util: f64,
}

/// Result of [`fit_memory_formula`].
#[derive(Clone, Copy, Debug)]
pub struct FitResult {
    /// Fitted non-negative algebraic formula with conservative bound envelope.
    pub formula: MemoryFormula,
    /// Training error and bound-utilization summary.
    pub train: FitMetrics,
}

/// Relative-error weighted non-negative least squares via projected coordinate
/// descent on column-normalized columns (`x >= 0`).
fn solve_nnls(cols: &[Vec<f64>], y: &[f64], weights: &[f64]) -> Vec<f64> {
    let m = cols.len();
    let n = y.len();
    if m == 0 || n == 0 {
        return Vec::new();
    }
    // Build weighted A_w and y_w, scaling each active column to unit L2 norm.
    let mut aw: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut scales = vec![0.0f64; m];
    for (j, col) in cols.iter().enumerate() {
        let mut wc = vec![0.0; n];
        let mut norm2 = 0.0;
        for i in 0..n {
            let v = col[i] * weights[i];
            wc[i] = v;
            norm2 += v * v;
        }
        let s = norm2.sqrt();
        if s > 1e-12 {
            for v in &mut wc {
                *v /= s;
            }
            scales[j] = s;
        }
        aw.push(wc);
    }
    let yw: Vec<f64> = (0..n).map(|i| y[i] * weights[i]).collect();

    // Gram matrix G = A^T A + ridge*I and b = A^T y.
    let ridge = 1e-9;
    let mut gram = vec![vec![0.0; m]; m];
    let mut rhs = vec![0.0; m];
    for j in 0..m {
        if scales[j] == 0.0 {
            continue;
        }
        let mut r = 0.0;
        for i in 0..n {
            r += aw[j][i] * yw[i];
        }
        rhs[j] = r;
        for k in j..m {
            if scales[k] == 0.0 {
                continue;
            }
            let mut g = 0.0;
            for (&a, &b) in aw[j][..n].iter().zip(&aw[k][..n]) {
                g += a * b;
            }
            gram[j][k] = g;
            gram[k][j] = g;
        }
        gram[j][j] += ridge;
    }

    // Projected Gauss-Seidel coordinate descent for min_{z >= 0} 0.5 z^T G z - b^T z.
    let mut z = vec![0.0f64; m];
    for _ in 0..400 {
        let mut max_delta = 0.0f64;
        for j in 0..m {
            if scales[j] == 0.0 {
                continue;
            }
            let mut dot = 0.0;
            for k in 0..m {
                if k != j {
                    dot += gram[j][k] * z[k];
                }
            }
            let new_z = ((rhs[j] - dot) / gram[j][j]).max(0.0);
            max_delta = max_delta.max((new_z - z[j]).abs());
            z[j] = new_z;
        }
        if max_delta < 1e-11 {
            break;
        }
    }
    (0..m)
        .map(|j| {
            if scales[j] > 0.0 {
                z[j] / scales[j]
            } else {
                0.0
            }
        })
        .collect()
}

fn quantize_formula(
    raw: &[f64; 9],
    uniform_scales: bool,
    single_scale: bool,
    strip_rows: u16,
    tile_cols: u16,
) -> MemoryFormula {
    let to_q8 = |v: f64| -> u32 { (v.max(0.0) * 256.0).round().min(u32::MAX as f64) as u32 };
    let scales = if single_scale {
        [to_q8(raw[3]), 0, 0, 0]
    } else if uniform_scales {
        [to_q8(raw[3]); 4]
    } else {
        [to_q8(raw[3]), to_q8(raw[4]), to_q8(raw[5]), to_q8(raw[6])]
    };
    let s0 = to_q8(raw[7]);
    let sa = to_q8(raw[8]);
    let eff_strip = if s0 > 0 || sa > 0 { strip_rows } else { 0 };
    let eff_tile = if eff_strip > 0 { tile_cols } else { 0 };
    MemoryFormula::ZERO
        .with_fixed(raw[0].max(0.0).round() as u64)
        .with_linear(
            raw[1].max(0.0).round().min(u32::MAX as f64) as u32,
            raw[2].max(0.0).round().min(u32::MAX as f64) as u32,
        )
        .with_scales_q8(scales)
        .with_strip(eff_strip, eff_tile, s0, sa)
}

fn eval_stats(
    formula: &MemoryFormula,
    layout: ScaleLayout,
    samples: &[ByteSample],
    rel_floor: f64,
    active_terms: usize,
) -> (FitMetrics, f64) {
    let mut errs = Vec::with_capacity(samples.len());
    let mut mse = 0.0;
    let mut max_err = 0.0f64;
    let mut max_util = 0.0f64;
    for s in samples {
        let amt = formula
            .eval(layout, u64::from(s.width), u64::from(s.height), 1, 1)
            .unwrap_or(MemoryAmount::ZERO);
        let est = amt.estimate_bytes().unwrap_or(0) as f64;
        let bnd = amt.upper_bound_bytes().unwrap_or(0) as f64;
        let obs = s.bytes as f64;
        let denom = obs.max(rel_floor);
        let rel = (est - obs).abs() / denom;
        errs.push(rel);
        mse += rel * rel;
        max_err = max_err.max(rel);
        if bnd > 0.0 {
            max_util = max_util.max(obs / bnd);
        } else if obs > 0.0 {
            max_util = f64::INFINITY;
        }
    }
    errs.sort_by(|a, b| a.total_cmp(b));
    let med = if errs.is_empty() {
        0.0
    } else {
        errs[errs.len() / 2]
    };
    let mean_sq = if samples.is_empty() {
        0.0
    } else {
        mse / samples.len() as f64
    };
    (
        FitMetrics {
            median_abs_rel_err: med,
            max_abs_rel_err: max_err,
            active_terms,
            max_bound_util: max_util,
        },
        mean_sq,
    )
}

fn attach_conservative_bound(
    mut formula: MemoryFormula,
    layout: ScaleLayout,
    samples: &[ByteSample],
    cfg: &FitConfig,
) -> MemoryFormula {
    if samples.iter().all(|s| s.bytes == 0) && formula.is_zero() {
        return MemoryFormula::ZERO;
    }
    let mut max_ratio = 1.0f64;
    let mut max_abs_over = 0u64;
    for s in samples {
        let est = formula
            .eval_bytes(layout, u64::from(s.width), u64::from(s.height), 1)
            .unwrap_or(0);
        if s.bytes > est {
            max_abs_over = max_abs_over.max(s.bytes - est);
            if est >= cfg.min_slack_bytes {
                max_ratio = max_ratio.max(s.bytes as f64 / est as f64);
            }
        }
    }
    let overshoot_pct = ((max_ratio - 1.0).max(0.0) * 100.0).ceil() as u16;
    let margin_pct = overshoot_pct.saturating_add(cfg.safety_margin_pct).max(10);
    // Guarantee every single training point (including tiny sizes) fits strictly.
    let mut slack = cfg.min_slack_bytes;
    for s in samples {
        let est = formula
            .eval_bytes(layout, u64::from(s.width), u64::from(s.height), 1)
            .unwrap_or(0);
        let with_margin =
            est.saturating_add(((est as u128 * margin_pct as u128).div_ceil(100)) as u64);
        if s.bytes > with_margin {
            let need = (s.bytes - with_margin).saturating_add(16 * 1024);
            slack = slack.max(need);
        }
    }
    if max_abs_over > 0 && slack < cfg.min_slack_bytes {
        slack = cfg.min_slack_bytes;
    }
    formula = formula.with_bound(margin_pct, slack);
    formula
}

/// Fit a non-negative [`MemoryFormula`] to observed `(width, height, bytes)`
/// samples using relative-error weighted NNLS, strip/tile knee search, and
/// BIC/MDL sparsification (preferring uniform-scale & sparse formulas when
/// relative error is equivalent).
pub fn fit_memory_formula(
    samples: &[ByteSample],
    layout: ScaleLayout,
    cfg: &FitConfig,
) -> FitResult {
    if samples.is_empty() || samples.iter().all(|s| s.bytes == 0) {
        return FitResult {
            formula: MemoryFormula::ZERO,
            train: FitMetrics {
                median_abs_rel_err: 0.0,
                max_abs_rel_err: 0.0,
                active_terms: 0,
                max_bound_util: 0.0,
            },
        };
    }

    let y: Vec<f64> = samples.iter().map(|s| s.bytes as f64).collect();
    let weights: Vec<f64> = y
        .iter()
        .map(|&v| 1.0 / v.max(cfg.rel_floor_bytes))
        .collect();

    let mut best_score = f64::INFINITY;
    let mut best_formula = MemoryFormula::ZERO;
    let mut best_terms = 0usize;

    for &strip_rows in &cfg.candidate_strip_rows {
        let tile_list: &[u16] = if strip_rows == 0 {
            &[0]
        } else {
            &cfg.candidate_tile_cols
        };
        for &tile_cols in tile_list {
            let geoms: Vec<_> = samples
                .iter()
                .map(|s| {
                    layout
                        .geometry(
                            u64::from(s.width),
                            u64::from(s.height),
                            strip_rows,
                            tile_cols,
                        )
                        .expect("valid sample geometry")
                })
                .collect();

            // Test both uniform-across-scales (compact) and nonsymmetric 4-scale models.
            // Only attempt the 4-scale nonsymmetric basis when enough multi-regime
            // samples exist to separate individual scale levels cleanly.
            let scale_modes: &[bool] = if layout.max_scales > 1 && samples.len() >= 12 {
                &[true, false]
            } else {
                &[true]
            };
            for &uniform_scales in scale_modes {
                let mut cols: Vec<Vec<f64>> = Vec::new();
                let mut col_map: Vec<usize> = Vec::new();
                // 0: fixed, 1: per_col, 2: per_row
                cols.push(vec![1.0; samples.len()]);
                col_map.push(0);
                cols.push(geoms.iter().map(|g| g.scale0_w as f64).collect());
                col_map.push(1);
                cols.push(geoms.iter().map(|g| g.scale0_h as f64).collect());
                col_map.push(2);
                if uniform_scales {
                    cols.push(
                        geoms
                            .iter()
                            .map(|g| g.total_pyramid_px().unwrap_or(0) as f64)
                            .collect(),
                    );
                    col_map.push(3);
                } else {
                    for k in 0..4 {
                        if geoms.iter().any(|g| g.scale_px[k] > 0) {
                            cols.push(geoms.iter().map(|g| g.scale_px[k] as f64).collect());
                            col_map.push(3 + k);
                        }
                    }
                }
                if strip_rows > 0 {
                    cols.push(geoms.iter().map(|g| g.strip0_px as f64).collect());
                    col_map.push(7);
                    cols.push(geoms.iter().map(|g| g.strip_all_px as f64).collect());
                    col_map.push(8);
                }

                let sol = solve_nnls(&cols, &y, &weights);

                // Prune any term whose maximum relative contribution is < 0.5%, then refit.
                let mut kept_cols = Vec::new();
                let mut kept_map = Vec::new();
                for (j, &c) in sol.iter().enumerate() {
                    if c <= 0.0 {
                        continue;
                    }
                    let max_contrib = (0..samples.len())
                        .map(|i| (c * cols[j][i]) / y[i].max(cfg.rel_floor_bytes))
                        .fold(0.0f64, f64::max);
                    if max_contrib >= 0.005 {
                        kept_cols.push(cols[j].clone());
                        kept_map.push(col_map[j]);
                    }
                }
                let final_sol = if kept_cols.is_empty() {
                    sol
                } else {
                    solve_nnls(&kept_cols, &y, &weights)
                };
                let final_map = if kept_cols.is_empty() {
                    col_map
                } else {
                    kept_map
                };

                let mut raw = [0.0f64; 9];
                let mut active = 0usize;
                for (&idx, &val) in final_map.iter().zip(&final_sol) {
                    if val > 0.0 {
                        raw[idx] = val;
                        active += 1;
                    }
                }
                if strip_rows > 0 && (raw[7] > 0.0 || raw[8] > 0.0) {
                    active += 1; // penalize extra strip_rows hyperparameter
                }
                let cand = quantize_formula(
                    &raw,
                    uniform_scales,
                    layout.max_scales <= 1,
                    strip_rows,
                    tile_cols,
                );
                let (_, mse) = eval_stats(&cand, layout, samples, cfg.rel_floor_bytes, active);
                let bic_score = mse + 0.0004 * (active as f64);
                if bic_score < best_score {
                    best_score = bic_score;
                    best_formula = cand;
                    best_terms = active;
                }
            }
        }
    }

    let bounded = attach_conservative_bound(best_formula, layout, samples, cfg);
    let (metrics, _) = eval_stats(&bounded, layout, samples, cfg.rel_floor_bytes, best_terms);
    FitResult {
        formula: bounded,
        train: metrics,
    }
}

/// Fit per-extra-worker scaling terms (`worker_*`) onto an existing serial
/// [`MemoryFormula`] from paired `(width, height, threads, extra_bytes)` samples
/// where `threads >= 2` and `extra_bytes = obs(threads) - obs(1)`.
pub fn fit_worker_scaling(
    base: MemoryFormula,
    layout: ScaleLayout,
    extra_samples: &[(u32, u32, u16, u64)],
) -> MemoryFormula {
    let valid: Vec<_> = extra_samples
        .iter()
        .copied()
        .filter(|&(w, h, t, b)| {
            t >= 2
                && b > 0
                && (base.parallel_min_pixels == 0
                    || u64::from(w).saturating_mul(u64::from(h)) >= base.parallel_min_pixels)
        })
        .collect();
    if valid.is_empty() {
        return base;
    }
    let y: Vec<f64> = valid
        .iter()
        .map(|&(_, _, t, b)| b as f64 / f64::from(t - 1))
        .collect();
    let weights: Vec<f64> = y.iter().map(|&v| 1.0 / v.max(4096.0)).collect();
    let geoms: Vec<_> = valid
        .iter()
        .map(|&(w, h, _, _)| {
            layout
                .geometry(u64::from(w), u64::from(h), base.strip_rows, base.tile_cols)
                .expect("valid geometry")
        })
        .collect();
    let has_strip = base.strip_rows > 0;
    let mut cols = vec![
        vec![1.0; valid.len()],
        geoms.iter().map(|g| g.scale0_w as f64).collect(),
        geoms
            .iter()
            .map(|g| g.total_pyramid_px().unwrap_or(0) as f64)
            .collect(),
    ];
    if has_strip {
        cols.push(geoms.iter().map(|g| g.strip_all_px as f64).collect());
    }
    let sol = solve_nnls(&cols, &y, &weights);
    let to_q8 = |v: f64| -> u32 { (v.max(0.0) * 256.0).round().min(u32::MAX as f64) as u32 };
    base.with_worker_scaling(
        sol[0].max(0.0).round() as u64,
        sol[1].max(0.0).round().min(u32::MAX as f64) as u32,
        if has_strip { to_q8(sol[3]) } else { 0 },
        to_q8(sol[2]),
    )
}

fn tighten_bound_for_parallel(
    mut formula: MemoryFormula,
    layout: ScaleLayout,
    par_totals: &[(u32, u32, u16, u64)],
    safety_margin_pct: u16,
) -> MemoryFormula {
    if par_totals.is_empty() {
        return formula;
    }
    let mut margin_pct = formula.bound_margin_pct;
    let mut slack = formula.bound_slack_bytes;
    for &(w, h, t, obs) in par_totals {
        let est = formula
            .eval_bytes(layout, u64::from(w), u64::from(h), t)
            .unwrap_or(0);
        if est >= slack.max(64 * 1024) && obs > est {
            let need_pct = (((obs as f64 / est as f64) - 1.0).max(0.0) * 100.0).ceil() as u16;
            margin_pct = margin_pct.max(need_pct.saturating_add(safety_margin_pct));
        }
    }
    for &(w, h, t, obs) in par_totals {
        let est = formula
            .eval_bytes(layout, u64::from(w), u64::from(h), t)
            .unwrap_or(0);
        let with_margin =
            est.saturating_add(((est as u128 * margin_pct as u128).div_ceil(100)) as u64);
        if obs > with_margin {
            slack = slack.max((obs - with_margin).saturating_add(16 * 1024));
        }
    }
    formula = formula.with_bound(margin_pct, slack);
    formula
}

/// Specification passed to [`calibrate_prepared_metric`] or [`verify_live_metric_plans`].
#[derive(Clone, Debug)]
pub struct CalibrationSpec {
    /// Human-readable metric/config label.
    pub name: String,
    /// Known adaptive pyramid layout of this metric configuration.
    pub scale_layout: ScaleLayout,
    /// Minimum valid `(width, height)`.
    pub min_size: (u32, u32),
    /// Maximum dimension cap (`0` = default 4096).
    pub max_dim: u32,
    /// Optional primary map key if maps are supported.
    pub map_key: Option<String>,
    /// Whether `EvalOpts::with_max_threads` is supported.
    pub supports_thread_limit: bool,
    /// Parallel worker scaling knee (`1` = serial).
    pub max_scaling_threads: u16,
    /// Minimum pixel count (`w * h`) before parallel worker scaling activates (`0` = always).
    pub parallel_min_pixels: u64,
    /// Hard cap on total extra-worker bytes (`0` = uncapped).
    pub worker_cap_bytes: u64,
    /// When `true`, also fit a dedicated cold one-shot `score()` formula (`with_cold_eval`)
    /// and verify cold `plan_score` across every holdout size.
    pub calibrate_cold: bool,
    /// Whether the metric supports linear planar F32 natively.
    pub native_planar: bool,
    /// Fitter hyperparameters.
    pub fit_config: FitConfig,
}

impl CalibrationSpec {
    /// Create a default calibration spec for a standard CPU metric.
    pub fn new(name: impl Into<String>, scale_layout: ScaleLayout, min_size: (u32, u32)) -> Self {
        Self {
            name: name.into(),
            scale_layout,
            min_size,
            max_dim: 0,
            map_key: None,
            supports_thread_limit: true,
            max_scaling_threads: 1,
            parallel_min_pixels: 0,
            worker_cap_bytes: 0,
            calibrate_cold: false,
            native_planar: true,
            fit_config: FitConfig::default(),
        }
    }
}

/// A single conservative-bound miss detected during holdout verification.
#[derive(Clone, Debug)]
pub struct BoundMiss {
    /// Operation/phase name (`prepare_peak`, `retained`, `warm_eval`, `cold_eval`).
    pub phase: &'static str,
    /// Geometry `(width, height)`.
    pub size: (u32, u32),
    /// Input layout + mode label.
    pub mode: String,
    /// Reported conservative upper bound in bytes.
    pub bound_bytes: u64,
    /// Observed peak or retained bytes.
    pub observed_bytes: u64,
}

/// Summary of independent holdout verification against live probe measurements.
#[derive(Clone, Debug)]
pub struct HoldoutReport {
    /// Total conservative bounds checked.
    pub checked: usize,
    /// Total bounds satisfied (`observed <= bound`).
    pub passed: usize,
    /// Any bound violations (`empty` = clean pass).
    pub misses: Vec<BoundMiss>,
    /// Median absolute relative error across all checked points.
    pub median_abs_rel_err: f64,
    /// Maximum `observed / upper_bound` utilization across all checked points.
    pub max_bound_util: f64,
}

impl HoldoutReport {
    /// True if every checked holdout bound passed with zero misses.
    pub fn is_clean(&self) -> bool {
        self.misses.is_empty() && self.checked > 0
    }
}

/// Complete output of [`calibrate_prepared_metric`].
#[derive(Clone, Debug)]
pub struct CalibrationReport {
    /// Metric/config label.
    pub name: String,
    /// Learned `MetricCostProfile` ready to emit as Rust `const`.
    pub profile: MetricCostProfile,
    /// Measured one-time `context_init` bytes on first call.
    pub context_init_bytes: u64,
    /// Training fit quality for prepare peak.
    pub prepare_fit: FitMetrics,
    /// Training fit quality for retained cache.
    pub retained_fit: FitMetrics,
    /// Training fit quality for warm eval scratch.
    pub eval_fit: FitMetrics,
    /// Optional training fit quality for dedicated cold one-shot scoring.
    pub cold_eval_fit: Option<FitMetrics>,
    /// Independent unseen holdout verification result.
    pub holdout: HoldoutReport,
}

fn measure_cold_pair<M: PrepareReference, P: MemoryProbe>(
    metric: &mut M,
    r: &zenpsy_api::FrameView<'_>,
    c: &zenpsy_api::FrameView<'_>,
    max_threads: Option<NonZeroUsize>,
    probe: &mut P,
) -> Result<(u64, f64), String> {
    let mut opts = EvalOpts::new();
    if let Some(t) = max_threads {
        opts = opts.with_max_threads(t);
    }
    let base = probe
        .live_host_bytes()
        .ok_or("probe missing live_host_bytes")?;
    probe.begin_window();
    let t0 = Instant::now();
    let out = score(metric, r, c, opts).map_err(|e| e.to_string())?;
    let peak = probe
        .window_peak_host_bytes()
        .ok_or("probe missing peak")?
        .saturating_sub(base);
    let ns = t0.elapsed().as_nanos() as f64;
    drop(out);
    Ok((peak, ns))
}

fn measure_pair<M: PrepareReference, P: MemoryProbe>(
    metric: &M,
    r: &zenpsy_api::FrameView<'_>,
    c: &zenpsy_api::FrameView<'_>,
    map_key: Option<&str>,
    delivery: OutputDelivery,
    max_threads: Option<NonZeroUsize>,
    probe: &mut P,
) -> Result<(u64, u64, u64, u64, f64, f64), String> {
    let mut prep_opts = EvalOpts::new();
    let mut eval_opts = EvalOpts::new();
    if let Some(t) = max_threads {
        prep_opts = prep_opts.with_max_threads(t);
        eval_opts = eval_opts.with_max_threads(t);
    }
    if let Some(k) = map_key {
        eval_opts = eval_opts.with_map(k);
    }
    let base = probe
        .live_host_bytes()
        .ok_or("probe missing live_host_bytes")?;
    probe.begin_window();
    let t0 = Instant::now();
    let mut prepared = prepare_reference(metric, r, prep_opts).map_err(|e| e.to_string())?;
    let prep_ns = t0.elapsed().as_nanos() as f64;
    let prep_peak = probe
        .window_peak_host_bytes()
        .ok_or("probe missing peak")?
        .saturating_sub(base);
    let after_prep = probe.live_host_bytes().ok_or("probe missing live")?;
    let retained = after_prep.saturating_sub(base);

    probe.begin_window();
    let t1 = Instant::now();
    match delivery {
        OutputDelivery::Lending => {
            prepared
                .with_evaluation(c, eval_opts, &mut |_ev| Ok(()))
                .map_err(|e| e.to_string())?;
            let eval_peak = probe
                .window_peak_host_bytes()
                .ok_or("probe missing peak")?
                .saturating_sub(after_prep);
            let eval_ns = t1.elapsed().as_nanos() as f64;
            drop(prepared);
            Ok((prep_peak, retained, eval_peak, 0, prep_ns, eval_ns))
        }
        _ => {
            let out = prepared.score(c, eval_opts).map_err(|e| e.to_string())?;
            let eval_peak = probe
                .window_peak_host_bytes()
                .ok_or("probe missing peak")?
                .saturating_sub(after_prep);
            let eval_ns = t1.elapsed().as_nanos() as f64;
            let live_with_out = probe.live_host_bytes().ok_or("probe missing live")?;
            drop(out);
            let live_without_out = probe.live_host_bytes().ok_or("probe missing live")?;
            let owned_out = live_with_out.saturating_sub(live_without_out);
            drop(prepared);
            Ok((prep_peak, retained, eval_peak, owned_out, prep_ns, eval_ns))
        }
    }
}

/// Measure one-time process-global initialization (`OnceLock` model tables etc.)
/// by warming & scoring a tiny frame once and returning the permanent live delta.
pub fn measure_context_init<M: PrepareReference, P: MemoryProbe>(
    metric: &M,
    min_size: (u32, u32),
    probe: &mut P,
) -> Result<u64, String> {
    let w = min_size.0.max(16);
    let h = min_size.1.max(16);
    let r = fixtures::linear_planar(w, h, [0, 0, 0], false).map_err(|e| e.to_string())?;
    let c = fixtures::linear_planar(w, h, [0, 0, 0], true).map_err(|e| e.to_string())?;
    let before = probe
        .live_host_bytes()
        .ok_or("probe missing live_host_bytes")?;
    let mut p = prepare_reference(metric, &r.view(), EvalOpts::new()).map_err(|e| e.to_string())?;
    let _ = p
        .score(&c.view(), EvalOpts::new())
        .map_err(|e| e.to_string())?;
    drop(p);
    let after = probe
        .live_host_bytes()
        .ok_or("probe missing live_host_bytes")?;
    Ok(after.saturating_sub(before))
}

/// Run the full 2D multi-regime calibration sweep on `metric`, learn its
/// algebraic [`MetricCostProfile`], and validate it against the independent
/// unseen holdout grid.
pub fn calibrate_prepared_metric<M: PrepareReference, P: MemoryProbe>(
    metric: &mut M,
    spec: &CalibrationSpec,
    probe: &mut P,
) -> Result<CalibrationReport, String> {
    let grid = CalibrationGrid::standard(spec.min_size, 1280);
    let context_init_bytes = measure_context_init(metric, spec.min_size, probe)?;
    let serial_threads = if spec.supports_thread_limit && spec.max_scaling_threads > 1 {
        Some(NonZeroUsize::new(1).unwrap())
    } else {
        None
    };

    // 1. 2D multi-regime training sweep (native planar F32, score-only, serial if limitable).
    let mut prep_samples = Vec::new();
    let mut ret_samples = Vec::new();
    let mut eval_samples = Vec::new();
    let mut cold_samples = Vec::new();
    let mut prep_ns_per_px = Vec::new();
    let mut eval_ns_per_px = Vec::new();
    let mut cold_ns_per_px = Vec::new();

    for &(w, h) in &grid.train {
        let r = fixtures::linear_planar(w, h, [0, 0, 0], false).map_err(|e| e.to_string())?;
        let c = fixtures::linear_planar(w, h, [0, 0, 0], true).map_err(|e| e.to_string())?;
        let trials = if !spec.supports_thread_limit && spec.max_scaling_threads > 1 {
            2
        } else {
            1
        };
        let mut pp = 0u64;
        let mut ret = 0u64;
        let mut ev = 0u64;
        let mut pns = 0.0;
        let mut ens = 0.0;
        for _ in 0..trials {
            let (p0, r0, e0, _, pn, en) = measure_pair(
                metric,
                &r.view(),
                &c.view(),
                None,
                OutputDelivery::Owned,
                serial_threads,
                probe,
            )?;
            pp = pp.max(p0);
            ret = ret.max(r0);
            ev = ev.max(e0);
            pns = pn;
            ens = en;
        }
        prep_samples.push(ByteSample {
            width: w,
            height: h,
            bytes: pp,
        });
        ret_samples.push(ByteSample {
            width: w,
            height: h,
            bytes: ret,
        });
        eval_samples.push(ByteSample {
            width: w,
            height: h,
            bytes: ev,
        });
        let px = f64::from(w) * f64::from(h);
        if px >= 16_384.0 {
            prep_ns_per_px.push(pns / px);
            eval_ns_per_px.push(ens / px);
        }
        if spec.calibrate_cold {
            let mut cp = 0u64;
            let mut cns = 0.0;
            for _ in 0..trials {
                let (p0, ns0) =
                    measure_cold_pair(metric, &r.view(), &c.view(), serial_threads, probe)?;
                cp = cp.max(p0);
                cns = ns0;
            }
            cold_samples.push(ByteSample {
                width: w,
                height: h,
                bytes: cp,
            });
            if px >= 16_384.0 {
                cold_ns_per_px.push(cns / px);
            }
        }
    }

    let mut prep_fit = fit_memory_formula(&prep_samples, spec.scale_layout, &spec.fit_config);
    let ret_fit = fit_memory_formula(&ret_samples, spec.scale_layout, &spec.fit_config);
    let mut eval_fit = fit_memory_formula(&eval_samples, spec.scale_layout, &spec.fit_config);
    let mut cold_fit = if spec.calibrate_cold {
        Some(fit_memory_formula(
            &cold_samples,
            spec.scale_layout,
            &spec.fit_config,
        ))
    } else {
        None
    };

    // 2. Paired layout unpack deltas (RGB8 & RGBF32 packed vs planar F32),
    //    map deltas, exact live owned-output size, and parallel worker scaling.
    let mut rgb8_deltas = Vec::new();
    let mut rgbf32_deltas = Vec::new();
    let mut map_lending_deltas = Vec::new();
    let mut map_owned_rates = Vec::new();
    let mut prep_worker_extras = Vec::new();
    let mut eval_worker_extras = Vec::new();
    let mut cold_worker_extras = Vec::new();
    let mut prep_par_totals = Vec::new();
    let mut eval_par_totals = Vec::new();
    let mut cold_par_totals = Vec::new();
    let par_threads = std::thread::available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .min(spec.max_scaling_threads.max(1) as usize)
        .max(1) as u16;

    for &(w, h) in &grid.diff_sizes {
        let r_pl = fixtures::linear_planar(w, h, [0, 0, 0], false).map_err(|e| e.to_string())?;
        let c_pl = fixtures::linear_planar(w, h, [0, 0, 0], true).map_err(|e| e.to_string())?;
        let (pp_pl, _, ev_pl, out_score, _, _) = measure_pair(
            metric,
            &r_pl.view(),
            &c_pl.view(),
            None,
            OutputDelivery::Owned,
            serial_threads,
            probe,
        )?;

        let r_u8 = fixtures::rgb8(w, h, 0, false).map_err(|e| e.to_string())?;
        let c_u8 = fixtures::rgb8(w, h, 0, true).map_err(|e| e.to_string())?;
        let (pp_u8, _, ev_u8, _, _, _) = measure_pair(
            metric,
            &r_u8.view(),
            &c_u8.view(),
            None,
            OutputDelivery::Owned,
            serial_threads,
            probe,
        )?;
        rgb8_deltas.push(ByteSample {
            width: w,
            height: h,
            bytes: pp_u8.saturating_sub(pp_pl).max(ev_u8.saturating_sub(ev_pl)),
        });

        let (r_f32, c_f32) = fixtures::linear_pair(w, h, 0).map_err(|e| e.to_string())?;
        let (pp_f32, _, ev_f32, _, _, _) = measure_pair(
            metric,
            &r_f32.view(),
            &c_f32.view(),
            None,
            OutputDelivery::Owned,
            serial_threads,
            probe,
        )?;
        rgbf32_deltas.push(ByteSample {
            width: w,
            height: h,
            bytes: pp_f32
                .saturating_sub(pp_pl)
                .max(ev_f32.saturating_sub(ev_pl)),
        });

        if let Some(ref key) = spec.map_key {
            let (_, _, ev_lend, _, _, _) = measure_pair(
                metric,
                &r_pl.view(),
                &c_pl.view(),
                Some(key.as_str()),
                OutputDelivery::Lending,
                serial_threads,
                probe,
            )?;
            let (_, _, _, out_map, _, _) = measure_pair(
                metric,
                &r_pl.view(),
                &c_pl.view(),
                Some(key.as_str()),
                OutputDelivery::Owned,
                serial_threads,
                probe,
            )?;
            map_lending_deltas.push(ByteSample {
                width: w,
                height: h,
                bytes: ev_lend.saturating_sub(ev_pl),
            });
            let out_diff = out_map.saturating_sub(out_score);
            let px = f64::from(w) * f64::from(h);
            map_owned_rates.push((out_diff as f64 / px) * 256.0);
        }

        if spec.supports_thread_limit && par_threads > 1 {
            // Measure unrestricted default parallelism across 3 trials to capture
            // worst-case concurrent fork-join overlap (passing a capped `Some(k)`
            // may fall back to serial when the ambient pool exceeds `k`).
            let mut pp_par = 0u64;
            let mut ev_par = 0u64;
            for _ in 0..3 {
                let (p0, _, e0, _, _, _) = measure_pair(
                    metric,
                    &r_pl.view(),
                    &c_pl.view(),
                    None,
                    OutputDelivery::Owned,
                    None,
                    probe,
                )?;
                pp_par = pp_par.max(p0);
                ev_par = ev_par.max(e0);
            }
            prep_worker_extras.push((w, h, par_threads, pp_par.saturating_sub(pp_pl)));
            eval_worker_extras.push((w, h, par_threads, ev_par.saturating_sub(ev_pl)));
            prep_par_totals.push((w, h, par_threads, pp_par));
            eval_par_totals.push((w, h, par_threads, ev_par));

            if spec.calibrate_cold {
                let (cold_ser, _) =
                    measure_cold_pair(metric, &r_pl.view(), &c_pl.view(), serial_threads, probe)?;
                let mut cold_par = 0u64;
                for _ in 0..3 {
                    let (c0, _) =
                        measure_cold_pair(metric, &r_pl.view(), &c_pl.view(), None, probe)?;
                    cold_par = cold_par.max(c0);
                }
                cold_worker_extras.push((w, h, par_threads, cold_par.saturating_sub(cold_ser)));
                cold_par_totals.push((w, h, par_threads, cold_par));
            }
        }
    }

    if !prep_worker_extras.is_empty() {
        prep_fit.formula = fit_worker_scaling(
            prep_fit
                .formula
                .with_worker_limits(spec.parallel_min_pixels, spec.worker_cap_bytes),
            spec.scale_layout,
            &prep_worker_extras,
        );
        prep_fit.formula = tighten_bound_for_parallel(
            prep_fit.formula,
            spec.scale_layout,
            &prep_par_totals,
            spec.fit_config.safety_margin_pct,
        );
    }
    if !eval_worker_extras.is_empty() {
        eval_fit.formula = fit_worker_scaling(
            eval_fit
                .formula
                .with_worker_limits(spec.parallel_min_pixels, spec.worker_cap_bytes),
            spec.scale_layout,
            &eval_worker_extras,
        );
        eval_fit.formula = tighten_bound_for_parallel(
            eval_fit.formula,
            spec.scale_layout,
            &eval_par_totals,
            spec.fit_config.safety_margin_pct,
        );
    }
    if let Some(ref mut cf) = cold_fit
        && !cold_worker_extras.is_empty()
    {
        cf.formula = fit_worker_scaling(
            cf.formula
                .with_worker_limits(spec.parallel_min_pixels, spec.worker_cap_bytes),
            spec.scale_layout,
            &cold_worker_extras,
        );
        cf.formula = tighten_bound_for_parallel(
            cf.formula,
            spec.scale_layout,
            &cold_par_totals,
            spec.fit_config.safety_margin_pct,
        );
    }

    let delta_cfg = FitConfig {
        candidate_strip_rows: vec![0],
        safety_margin_pct: 5,
        min_slack_bytes: 0,
        ..spec.fit_config.clone()
    };
    let rgb8_fit = fit_memory_formula(&rgb8_deltas, ScaleLayout::SINGLE, &delta_cfg);
    let rgbf32_fit = fit_memory_formula(&rgbf32_deltas, ScaleLayout::SINGLE, &delta_cfg);
    let map_fit = if spec.map_key.is_some() {
        fit_memory_formula(
            &map_lending_deltas,
            spec.scale_layout,
            &FitConfig {
                candidate_strip_rows: vec![0],
                safety_margin_pct: 12,
                min_slack_bytes: 32 * 1024,
                ..spec.fit_config.clone()
            },
        )
        .formula
    } else {
        MemoryFormula::ZERO
    };
    map_owned_rates.sort_by(|a, b| a.total_cmp(b));
    let owned_map_q8 = if map_owned_rates.is_empty() {
        0
    } else {
        // Snap near-4.0 B/px f32 diffmaps cleanly to exact 4 * 256.
        let med = map_owned_rates[map_owned_rates.len() / 2];
        if (med - 1024.0).abs() < 64.0 {
            MemoryFormula::bpp(4)
        } else {
            med.max(0.0).round() as u32
        }
    };

    let ctx_fp = if context_init_bytes > 16 * 1024 {
        let est = context_init_bytes.div_ceil(16 * 1024) * (16 * 1024);
        let bnd = est.saturating_add(est / 2).saturating_add(64 * 1024);
        MemoryFootprint::host_only(MemoryAmount::bounded(est, bnd))
    } else {
        MemoryFootprint::ZERO
    };

    let median_f64 = |v: &mut Vec<f64>| -> u32 {
        if v.is_empty() {
            return 0;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2].max(1.0).round() as u32
    };

    let mut profile = MetricCostProfile::new(spec.scale_layout, spec.min_size)
        .with_max_dim(spec.max_dim)
        .with_threading(spec.max_scaling_threads, spec.supports_thread_limit)
        .with_context_init(ctx_fp)
        .with_host_formulas(prep_fit.formula, ret_fit.formula, eval_fit.formula)
        .with_layout_deltas(rgb8_fit.formula, rgbf32_fit.formula, rgbf32_fit.formula)
        .with_map_deltas(map_fit, MemoryFormula::ZERO, owned_map_q8)
        .with_wall_ns_per_px(
            median_f64(&mut prep_ns_per_px),
            median_f64(&mut eval_ns_per_px),
        );
    if let Some(ref cf) = cold_fit {
        profile = profile.with_cold_eval(
            cf.formula,
            MemoryFormula::ZERO,
            median_f64(&mut cold_ns_per_px),
        );
    }

    let holdout = verify_profile_on_holdout(metric, &profile, spec, &grid.holdout, probe)?;

    Ok(CalibrationReport {
        name: spec.name.clone(),
        profile,
        context_init_bytes,
        prepare_fit: prep_fit.train,
        retained_fit: ret_fit.train,
        eval_fit: eval_fit.train,
        cold_eval_fit: cold_fit.map(|f| f.train),
        holdout,
    })
}

/// Validate a [`MetricCostProfile`] against live measurements on unseen holdout
/// geometries (planar F32 + packed RGB8, score-only + optional owned/lending maps,
/// serial & parallel when supported).
pub fn verify_profile_on_holdout<M: PrepareReference, P: MemoryProbe>(
    metric: &mut M,
    profile: &MetricCostProfile,
    spec: &CalibrationSpec,
    holdout_sizes: &[(u32, u32)],
    probe: &mut P,
) -> Result<HoldoutReport, String> {
    let allowed: Vec<&str> = spec.map_key.iter().map(String::as_str).collect();
    let mut checked = 0usize;
    let mut passed = 0usize;
    let mut misses = Vec::new();
    let mut rel_errs = Vec::new();
    let mut max_util = 0.0f64;

    let mut check_amt =
        |phase: &'static str, size: (u32, u32), mode: &str, amt: MemoryAmount, obs: u64| {
            if let Some(bnd) = amt.upper_bound_bytes() {
                checked += 1;
                if obs <= bnd {
                    passed += 1;
                } else {
                    misses.push(BoundMiss {
                        phase,
                        size,
                        mode: mode.to_owned(),
                        bound_bytes: bnd,
                        observed_bytes: obs,
                    });
                }
                if bnd > 0 {
                    max_util = max_util.max(obs as f64 / bnd as f64);
                }
            }
            if let Some(est) = amt.estimate_bytes() {
                let err = (est as f64 - obs as f64).abs() / (obs as f64).max(4096.0);
                rel_errs.push(err);
            }
        };

    for &(w, h) in holdout_sizes {
        let r_pl = fixtures::linear_planar(w, h, [0, 0, 0], false).map_err(|e| e.to_string())?;
        let c_pl = fixtures::linear_planar(w, h, [0, 0, 0], true).map_err(|e| e.to_string())?;
        let r_u8 = fixtures::rgb8(w, h, 0, false).map_err(|e| e.to_string())?;
        let c_u8 = fixtures::rgb8(w, h, 0, true).map_err(|e| e.to_string())?;

        let thread_modes: Vec<Option<NonZeroUsize>> =
            if spec.supports_thread_limit && spec.max_scaling_threads > 1 {
                vec![Some(NonZeroUsize::new(1).unwrap()), None]
            } else {
                vec![None]
            };

        for &mt in &thread_modes {
            for (lbl, rv, cv) in [
                ("planar", r_pl.view(), c_pl.view()),
                ("rgb8", r_u8.view(), c_u8.view()),
            ] {
                let rspec = FrameSpec::from_frame(&rv);
                let cspec = FrameSpec::from_frame(&cv);
                let mut pq = ResourceQuery::new(rspec.clone());
                let mut eq = ResourceQuery::new(rspec).with_candidate(cspec);
                if let Some(t) = mt {
                    pq = pq.with_max_threads(t);
                    eq = eq.with_max_threads(t);
                }
                let pplan = profile
                    .plan(
                        zenpsy_api::OperationKind::PrepareReference,
                        &pq,
                        &allowed,
                        None,
                    )
                    .map_err(|e| e.to_string())?;
                let eplan = profile
                    .plan(
                        zenpsy_api::OperationKind::WarmEvaluate,
                        &eq,
                        &allowed,
                        Some((w, h)),
                    )
                    .map_err(|e| e.to_string())?;
                let (pp, ret, ev, _, _, _) =
                    measure_pair(metric, &rv, &cv, None, OutputDelivery::Owned, mt, probe)?;
                let mode = format!("{lbl}/t={:?}/score", mt.map(NonZeroUsize::get));
                check_amt(
                    "prepare_peak",
                    (w, h),
                    &mode,
                    pplan.prepare_peak().host(),
                    pp,
                );
                check_amt("retained", (w, h), &mode, pplan.retained().host(), ret);
                check_amt("warm_eval", (w, h), &mode, eplan.eval_scratch().host(), ev);
                if spec.calibrate_cold {
                    let cplan = profile
                        .plan(zenpsy_api::OperationKind::Evaluate, &eq, &allowed, None)
                        .map_err(|e| e.to_string())?;
                    let (cp, _) = measure_cold_pair(metric, &rv, &cv, mt, probe)?;
                    let cbnd = cplan
                        .eval_scratch()
                        .host()
                        .saturating_add(cplan.output().host());
                    check_amt("cold_eval", (w, h), &mode, cbnd, cp);
                }
            }

            if let Some(ref key) = spec.map_key {
                for deliv in [OutputDelivery::Lending, OutputDelivery::Owned] {
                    let rspec = FrameSpec::from_frame(&r_pl.view());
                    let mut eq = ResourceQuery::new(rspec)
                        .with_map(key.as_str())
                        .with_delivery(deliv);
                    if let Some(t) = mt {
                        eq = eq.with_max_threads(t);
                    }
                    let eplan = profile
                        .plan(
                            zenpsy_api::OperationKind::WarmEvaluate,
                            &eq,
                            &allowed,
                            Some((w, h)),
                        )
                        .map_err(|e| e.to_string())?;
                    let (_, _, ev, _, _, _) = measure_pair(
                        metric,
                        &r_pl.view(),
                        &c_pl.view(),
                        Some(key.as_str()),
                        deliv,
                        mt,
                        probe,
                    )?;
                    let total_eval = eplan
                        .eval_scratch()
                        .host()
                        .saturating_add(eplan.output().host());
                    let mode = format!("planar/t={:?}/map/{deliv:?}", mt.map(NonZeroUsize::get));
                    check_amt("warm_eval", (w, h), &mode, total_eval, ev);
                }
            }
        }
    }

    rel_errs.sort_by(|a, b| a.total_cmp(b));
    let med = if rel_errs.is_empty() {
        0.0
    } else {
        rel_errs[rel_errs.len() / 2]
    };
    Ok(HoldoutReport {
        checked,
        passed,
        misses,
        median_abs_rel_err: med,
        max_bound_util: max_util,
    })
}

/// Verify a live metric's own `plan_prepare`, `plan_eval`, and `plan_resources`
/// implementations against live probe measurements on unseen holdout geometries.
pub fn verify_live_metric_plans<M: PrepareReference, P: MemoryProbe>(
    metric: &mut M,
    spec: &CalibrationSpec,
    probe: &mut P,
) -> Result<HoldoutReport, String> {
    let grid = CalibrationGrid::standard(spec.min_size, 1280);
    let _ = measure_context_init(metric, spec.min_size, probe)?;
    let mut checked = 0usize;
    let mut passed = 0usize;
    let mut misses = Vec::new();
    let mut rel_errs = Vec::new();
    let mut max_util = 0.0f64;

    let mut check_amt =
        |phase: &'static str, size: (u32, u32), mode: &str, amt: MemoryAmount, obs: u64| {
            if let Some(bnd) = amt.upper_bound_bytes() {
                checked += 1;
                if obs <= bnd {
                    passed += 1;
                } else {
                    misses.push(BoundMiss {
                        phase,
                        size,
                        mode: mode.to_owned(),
                        bound_bytes: bnd,
                        observed_bytes: obs,
                    });
                }
                if bnd > 0 {
                    max_util = max_util.max(obs as f64 / bnd as f64);
                }
            }
            if let Some(est) = amt.estimate_bytes() {
                let err = (est as f64 - obs as f64).abs() / (obs as f64).max(4096.0);
                rel_errs.push(err);
            }
        };

    for &(w, h) in &grid.holdout {
        let r_pl = fixtures::linear_planar(w, h, [0, 0, 0], false).map_err(|e| e.to_string())?;
        let c_pl = fixtures::linear_planar(w, h, [0, 0, 0], true).map_err(|e| e.to_string())?;
        let r_u8 = fixtures::rgb8(w, h, 0, false).map_err(|e| e.to_string())?;
        let c_u8 = fixtures::rgb8(w, h, 0, true).map_err(|e| e.to_string())?;

        let thread_modes: Vec<Option<NonZeroUsize>> =
            if spec.supports_thread_limit && spec.max_scaling_threads > 1 {
                vec![Some(NonZeroUsize::new(1).unwrap()), None]
            } else {
                vec![None]
            };

        for &mt in &thread_modes {
            for (lbl, rv, cv) in [
                ("planar", r_pl.view(), c_pl.view()),
                ("rgb8", r_u8.view(), c_u8.view()),
            ] {
                let rspec = FrameSpec::from_frame(&rv);
                let cspec = FrameSpec::from_frame(&cv);
                let mut pq = ResourceQuery::new(rspec);
                if let Some(t) = mt {
                    pq = pq.with_max_threads(t);
                }
                let pplan = plan_prepare(metric, &pq).map_err(|e| e.to_string())?;
                let (pp, ret, ev, _, _, _) =
                    measure_pair(metric, &rv, &cv, None, OutputDelivery::Owned, mt, probe)?;
                let mut prep_opts = EvalOpts::new();
                if let Some(t) = mt {
                    prep_opts = prep_opts.with_max_threads(t);
                }
                let prepared =
                    prepare_reference(metric, &rv, prep_opts).map_err(|e| e.to_string())?;
                let mut eq = ResourceQuery::new(prepared.bound_frame_spec()).with_candidate(cspec);
                if let Some(t) = mt {
                    eq = eq.with_max_threads(t);
                }
                let eplan = prepared.plan_score(&eq).map_err(|e| e.to_string())?;
                drop(prepared);

                let mode = format!("{lbl}/t={:?}", mt.map(NonZeroUsize::get));
                check_amt(
                    "prepare_peak",
                    (w, h),
                    &mode,
                    pplan.prepare_peak().host(),
                    pp,
                );
                check_amt("retained", (w, h), &mode, pplan.retained().host(), ret);
                check_amt("warm_eval", (w, h), &mode, eplan.eval_scratch().host(), ev);
                let combined = ResourcePlan::combined_prepare_and_eval_host(&pplan, &eplan, 1);
                check_amt(
                    "warm_total",
                    (w, h),
                    &mode,
                    combined,
                    ret.saturating_add(ev),
                );
            }
        }

        // Check one-shot cold `plan_score` (all holdouts + layouts/threads when calibrate_cold, else 400x300).
        if spec.calibrate_cold {
            for &mt in &thread_modes {
                for (lbl, rv, cv) in [
                    ("planar", r_pl.view(), c_pl.view()),
                    ("rgb8", r_u8.view(), c_u8.view()),
                ] {
                    let rspec = FrameSpec::from_frame(&rv);
                    let cspec = FrameSpec::from_frame(&cv);
                    let mut cq = ResourceQuery::new(rspec).with_candidate(cspec);
                    if let Some(t) = mt {
                        cq = cq.with_max_threads(t);
                    }
                    let cplan = plan_score(metric, &cq).map_err(|e| e.to_string())?;
                    let (peak, _) = measure_cold_pair(metric, &rv, &cv, mt, probe)?;
                    let bnd = cplan
                        .eval_scratch()
                        .host()
                        .saturating_add(cplan.output().host());
                    let mode = format!("{lbl}/t={:?}/cold", mt.map(NonZeroUsize::get));
                    check_amt("cold_eval", (w, h), &mode, bnd, peak);
                }
            }
        } else if (w, h) == (400, 300) {
            let rspec = FrameSpec::from_frame(&r_pl.view());
            let cplan =
                plan_score(metric, &ResourceQuery::new(rspec)).map_err(|e| e.to_string())?;
            let (peak, _) = measure_cold_pair(metric, &r_pl.view(), &c_pl.view(), None, probe)?;
            let bnd = cplan
                .eval_scratch()
                .host()
                .saturating_add(cplan.output().host());
            check_amt("cold_eval", (w, h), "planar/cold", bnd, peak);
        }

        if let Some(ref key) = spec.map_key {
            let rv = r_pl.view();
            let cv = c_pl.view();
            let prepared =
                prepare_reference(metric, &rv, EvalOpts::new()).map_err(|e| e.to_string())?;
            for deliv in [OutputDelivery::Lending, OutputDelivery::Owned] {
                let eq = ResourceQuery::new(prepared.bound_frame_spec())
                    .with_map(key.as_str())
                    .with_delivery(deliv);
                let eplan = prepared.plan_score(&eq).map_err(|e| e.to_string())?;
                let (_, _, ev, _, _, _) =
                    measure_pair(metric, &rv, &cv, Some(key.as_str()), deliv, None, probe)?;
                let tot = eplan
                    .eval_scratch()
                    .host()
                    .saturating_add(eplan.output().host());
                check_amt("warm_eval_map", (w, h), &format!("map/{deliv:?}"), tot, ev);
            }
        }
    }

    rel_errs.sort_by(|a, b| a.total_cmp(b));
    let med = if rel_errs.is_empty() {
        0.0
    } else {
        rel_errs[rel_errs.len() / 2]
    };
    Ok(HoldoutReport {
        checked,
        passed,
        misses,
        median_abs_rel_err: med,
        max_bound_util: max_util,
    })
}

/// Format a [`MemoryFormula`] as concise, `rustfmt`-friendly Rust `const` code.
pub fn emit_rust_formula(f: &MemoryFormula) -> String {
    if f.is_zero() {
        return "MemoryFormula::ZERO".to_owned();
    }
    let mut s = String::from("MemoryFormula::ZERO");
    if f.fixed_bytes > 0 {
        let _ = write!(s, ".with_fixed({})", f.fixed_bytes);
    }
    if f.per_col_bytes > 0 || f.per_row_bytes > 0 {
        let _ = write!(s, ".with_linear({}, {})", f.per_col_bytes, f.per_row_bytes);
    }
    if f.scale_bpp_q8 != [0; 4] {
        if f.scale_bpp_q8[0] == f.scale_bpp_q8[1]
            && f.scale_bpp_q8[1] == f.scale_bpp_q8[2]
            && f.scale_bpp_q8[2] == f.scale_bpp_q8[3]
        {
            let _ = write!(s, ".with_all_scales_q8({})", f.scale_bpp_q8[0]);
        } else if f.scale_bpp_q8[1] == 0 && f.scale_bpp_q8[2] == 0 && f.scale_bpp_q8[3] == 0 {
            let _ = write!(s, ".with_scale0_q8({})", f.scale_bpp_q8[0]);
        } else {
            let _ = write!(s, ".with_scales_q8({:?})", f.scale_bpp_q8);
        }
    }
    if f.strip_rows > 0 && (f.strip_scale0_bpp_q8 > 0 || f.strip_all_bpp_q8 > 0) {
        let _ = write!(
            s,
            ".with_strip({}, {}, {}, {})",
            f.strip_rows, f.tile_cols, f.strip_scale0_bpp_q8, f.strip_all_bpp_q8
        );
    }
    if f.worker_fixed_bytes > 0
        || f.worker_per_col_bytes > 0
        || f.worker_strip_bpp_q8 > 0
        || f.worker_px_bpp_q8 > 0
    {
        let _ = write!(
            s,
            ".with_worker_scaling({}, {}, {}, {})",
            f.worker_fixed_bytes, f.worker_per_col_bytes, f.worker_strip_bpp_q8, f.worker_px_bpp_q8
        );
        if f.parallel_min_pixels > 0 || f.worker_cap_bytes > 0 {
            let _ = write!(
                s,
                ".with_worker_limits({}, {})",
                f.parallel_min_pixels, f.worker_cap_bytes
            );
        }
    }
    if f.bound_margin_pct > 0 || f.bound_slack_bytes > 0 {
        let _ = write!(
            s,
            ".with_bound({}, {})",
            f.bound_margin_pct, f.bound_slack_bytes
        );
    }
    s
}

/// Format a complete [`MetricCostProfile`] as a ready-to-paste Rust `const`.
pub fn emit_rust_profile(profile: &MetricCostProfile, const_name: &str) -> String {
    let sl = profile.scale_layout();
    let (mw, mh) = profile.min_size();
    let (max_t, sup_t) = profile.threading();
    let (prep, ret, eval) = profile.host_formulas();
    let (cold_h, _, cold_ns) = profile.cold_eval_formulas();
    let (u8_d, f32_d, band_d) = profile.layout_deltas();
    let (map_h, _, map_out) = profile.map_deltas();
    let (pns, ens) = profile.wall_ns_per_px();
    let mut out = String::new();
    let _ = writeln!(
        out,
        "const {const_name}: MetricCostProfile = MetricCostProfile::new("
    );
    let _ = writeln!(
        out,
        "    ScaleLayout::new({}, {}, {}, {}),",
        sl.max_scales, sl.min_scale_dim, sl.min_input_dim, sl.row_align_px
    );
    let _ = writeln!(out, "    ({mw}, {mh}),");
    let _ = writeln!(out, ")");
    if profile.max_dim() > 0 {
        let _ = writeln!(out, ".with_max_dim({})", profile.max_dim());
    }
    if max_t > 1 || !sup_t {
        let _ = writeln!(out, ".with_threading({max_t}, {sup_t})");
    }
    if let (Some(e), Some(u)) = (
        profile.context_init().host().estimate_bytes(),
        profile.context_init().host().upper_bound_bytes(),
    ) && u > 0
    {
        let _ = writeln!(
            out,
            ".with_context_init(MemoryFootprint::host_only(MemoryAmount::bounded({e}, {u})))"
        );
    }
    let _ = writeln!(out, ".with_host_formulas(");
    let _ = writeln!(out, "    {},", emit_rust_formula(&prep));
    let _ = writeln!(out, "    {},", emit_rust_formula(&ret));
    let _ = writeln!(out, "    {},", emit_rust_formula(&eval));
    let _ = writeln!(out, ")");
    if !cold_h.is_zero() {
        let _ = writeln!(
            out,
            ".with_cold_eval({}, MemoryFormula::ZERO, {cold_ns})",
            emit_rust_formula(&cold_h)
        );
    }
    if !u8_d.is_zero() || !f32_d.is_zero() || !band_d.is_zero() {
        let _ = writeln!(out, ".with_layout_deltas(");
        let _ = writeln!(out, "    {},", emit_rust_formula(&u8_d));
        let _ = writeln!(out, "    {},", emit_rust_formula(&f32_d));
        let _ = writeln!(out, "    {},", emit_rust_formula(&band_d));
        let _ = writeln!(out, ")");
    }
    if !map_h.is_zero() || map_out > 0 {
        let _ = writeln!(
            out,
            ".with_map_deltas({}, MemoryFormula::ZERO, {map_out})",
            emit_rust_formula(&map_h)
        );
    }
    if pns > 0 || ens > 0 {
        let _ = writeln!(out, ".with_wall_ns_per_px({pns}, {ens})");
    }
    out.push(';');
    out
}
