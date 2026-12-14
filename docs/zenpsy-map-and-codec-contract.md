# Designing and Adapting Spatial IQA Maps for Codecs (`zenpsy-api` Contract Guide)

**Audience:** Image quality assessment (IQA) metric authors implementing `zenpsy-api`, and image/video codec authors plugging `zenpsy-api` metrics into encoding loops.  
**Scope:** Division of ownership across the `zenpsy-api` ↔ codec boundary, mathematical properties of spatial maps and incremental sessions, pitfalls observed in production integration, and a six-role JPEG XL VarDCT case study.

---

## 1. Two-Sided Ownership: What Each Side of the Contract Owns

A perceptual metric crate and an image encoder optimize different sides of the rate-distortion equation `min (D(x, x̂) + λ · R(x̂))`. Keeping the boundary strict lets arbitrary metrics plug into arbitrary codecs without circular crate dependencies or per-metric codec forks.

| Responsibility | Owned by `zenpsy-api` & IQA Crates | Owned by Codecs (and `zencodec` Playbook) |
| :--- | :--- | :--- |
| **Color & geometry honesty** | Strict `FrameView` format/color/orientation/HDR admission; explicit display preset in `MetricId` | Stream-faithful internal reconstruction matching decoded pixels |
| **Polarity & identity anchor** | `Direction`, finite `perfect`, `ScoreSpec::loss()`, exact `0.0` at identity | Target distance `T(d)` / `T(d, display)` calibration curves |
| **Scalar linearity** | Emit both headline `ScoreScale::Psychophysical` and pre-compression `ScoreScale::LinearEnergy` (`Evaluation::linear_energy_score`) | Chain-rule `λ_E = λ_score / |df/dE(E_0)|` and Lagrangian rate weighting |
| **Spatial map normalization** | Declare `MapNormalization::Density` vs `AdditiveShare` vs `DiagnosticField` and native `MapGrid` geometry | Degree-1 `PowerLaw` `(s, α, p)`, AM-GM block equilibrium, `L_p` tile pooling |
| **Incremental evaluation** | `PrepareReference`, `PrepareRegion`, `PreparePatchSession`, `patch_halo_pixels()`, transactional `try_patch` with `f64` running sums | Transform/quantizer/trellis move generation, rate pricing `ΔR`, and heterogeneous cross-metric veto |
| **Resource & cancellation** | Accurate `ReferenceMemory` / `patch_session_memory`, `how_far::Pulse` checkpoints (`<= 20 ms`), zero-alloc lending | Folding `ReferenceMemory` into `ResourceEstimate`, fail-closed `ResourceLimits` checks |

**What `zenpsy-api` deliberately does NOT own:** codec quantization matrices, DCT/wavelet basis projections, entropy bit pricing `ΔR`, codec-specific `distance -> target` tables `T(d)`, or in-loop restoration filter internals.

---

## 2. What Every IQA Developer Should Know Before Shipping Maps for Codecs

Every rule below corresponds to a real failure mode encountered when plugging published metrics (`butteraugli`, `margarine`, `fast-ssim2`, `cvvdp`, `zensim-a`) and custom DI wavelet metrics into closed-loop encoding.

### 2.1 Emit Both the Human Headline Score and the Linear Internal Energy (`ScoreScale`)
Human-calibrated headline scores almost always wrap an internal distortion energy `E` in a concave, sub-linear, or saturating nonlinearity `f(E)`:
- **SSIMULACRA2:** `S(E) = 100 - 10 · g(0.95624 · E)^{0.62763}` (`|dS/dE| ∝ E^{-0.372}` diverges as `E -> 0` and flattens at low bitrates).
- **ColorVideoVDP:** `10 - JOD(D)` compresses large distortions softly toward `0` JOD.

Inside a regional rate-distortion optimizer (`ΔD + λ · ΔR`), a concave `f(E)` makes a fixed `λ` overspend bits on clean images and underspend on degraded images. Because every metric already computes `E` on the way to `f(E)`, emit **both** scores at zero extra compute cost and tag their `ScoreSpec` in `const` contexts:

- Headline score: `.with_scale(ScoreScale::Psychophysical)` (first in `scores()`, for reporting and calibration).
- Internal energy: `.with_scale(ScoreScale::LinearEnergy)` (discovered automatically by codecs via `Evaluation::linear_energy_score()`).
- Degree-1 perceptual distances (`Butteraugli d`, `Margarine d`): `.with_scale(ScoreScale::PerceptualDistance)`.

### 2.2 Declare Spatial Normalization Explicitly (`MapNormalization`: `Density` vs `AdditiveShare`)
Spatial error maps fall into two physically incompatible scaling classes:

1. **`MapNormalization::Density` (intensive):** Cell losses are `O(1)` local distortion densities independent of frame area `W × H` (e.g., Butteraugli `d_p`, Margarine `d_p`, CVVDP `D_px`, or `mean(map) ≈ E`).
2. **`MapNormalization::AdditiveShare` (extensive):** Cell losses are Euler attribution shares whose **sum** over all active cells equals frame energy `E` (`Σ_cell loss(c) ≈ E`, so `mean(map) ≈ E / (W × H)` on 1:1 maps, as in `fast_ssim2::zenpsy::Ssimulacra2`).

If a codec averages an undeclared `AdditiveShare` map over `8×8` blocks without multiplying by `(W × H) / A_cell`, block distortion collapses by `4,096×` at `64×64`, `65,536×` at `256×256`, and `8.3×10^6×` at 4K—slamming every block onto the minimum quantizer clamp on iteration 1. Tagging the map's `ScoreSpec` with `.with_map_normalization(MapNormalization::AdditiveShare)` lets `MapView::density_loss_at` and `MapView::visit_rect_densities` recover exact crop- and resolution-invariant intensive density `(W × H) / A_cell · loss` automatically across any `MapGrid`!

### 2.3 Report Honest `MapGrid` Geometry Instead of Blurred Upsampling
If your metric computes errors on `4×4` blocks, `8×8` blocks, or a cropped interior border, return the native cells verbatim with `MapGrid::with_cells(origin_x, origin_y, cell_w, cell_h)` instead of bilinearly upsampling to `W × H`. Codecs call `MapView::visit_rect_densities(tile_rect, ...)` to integrate exact pixel-overlap areas onto arbitrary coding tiles (`8×8`..`128×128`), conserving energy on partial edge blocks without interpolation smear or wasted memory.

### 2.4 Pyramid Pitfalls: Full-Octave Support, Dirty-Cone Halos, and `L_4`-Root Dust
Multi-scale Gaussian/Laplacian pyramids introduce three subtle hazards that metric crates must own cleanly:

1. **Minimum full-octave spatial support:** A `k`-octave pyramid whose weights are calibrated for all `k` scales changes physical meaning when `min(w, h)` drops below `8 · 2^{k-1}`. For example, canonical 6-octave SSIMULACRA2 stops at `< 8 px` and indexes its flat 108-element weight vector by `(channel · n_scales + scale) · 6`; below `256×256` (`n_scales < 6`), luma `Y` shifts onto `X`'s tiny coarse weights, shrinking `weighted_sum` by `~3–4×`. Document full-octave minimum size clearly alongside `Metric::min_size()`, and avoid cross-channel index shifts in new metric designs.
2. **Accurate `patch_halo_pixels()` and dirty-cone updates:** A `k`-octave pyramid with per-scale kernel radius `r` propagates a single pixel edit across radius `R_halo ≈ r · (2^k - 1)` (`±4 px` across 6 scales = up to `±128 px` at scale 5). `PreparePatchSession::patch_halo_pixels()` informs encoders how far apart independent parallel patches must sit, while `PatchSession` updates the exact full-frame dirty cone so group borders never suffer crop-reflection bias.
3. **`f64` running sums and full-frame `L_4`-root cancellation:** Always accumulate global `L_p^p` totals in `f64` (never `f32`, which loses single-block deltas on 4K+ frames). When a `PatchSession` replaces the full frame (or returns to exact identity), recompute the `L_p` sum directly rather than subtracting the old full-frame `L_p^p`: a `10^{-14}` IEEE-754 cancellation residual becomes `(10^{-14})^{1/4} ≈ 3.16 × 10^{-4}` after taking a 4th root!

### 2.5 Expose Viewing Conditions and Asymmetric Component Maps When Available
- **Display-referenced metrics (e.g., CVVDP):** Record the viewing preset slug in `MetricId::with_config("display", slug)` and honor `FrameView::hdr()`. On a 3000 cd/m² 5-lux HDR OLED vs a 200 cd/m² 250-lux SDR monitor, both `D_px` and `10 - JOD` amplify `3×–20×` for identical compression error; exposing the display preset lets codecs switch target tables cleanly for nominal quality while preserving higher bit allocation at fixed `ΔJOD`.
- **Asymmetric restoration maps:** Symmetric error maps over-blur micro-textures when guiding in-loop deblocking or edge-preserving filters (EPF). Metrics that internally separate texture erasure (`detail_loss`) from ringing/blocking (`artifact`) should expose them as named `MapNormalization::DiagnosticField` maps so codecs can weight blur higher than mild residual noise.

### 2.6 Match Execution Traits to Codec Inner-Loop Budgets
- **Outer full-frame loops (`2–12` calls/frame):** Implement `PrepareReference` + `WarmReference::with_evaluation` (lending scratch buffers with zero per-iteration heap allocation) + `reference_memory`.
- **Local / row-streamed metrics (e.g., Margarine):** Implement `PrepareRegion` borrowing the parent cache with zero persistent region allocation.
- **Multi-scale pyramid regional RDO (`10^2–10^4` probes/frame):** Implement `PreparePatchSession` + override `PatchSession::try_patch` using in-place checkpoint + bit-exact rollback on `PatchDecision::Rollback` (eliminating the `2×` probe-then-apply cost).

---

## 3. Case Study: Six Perceptual Roles in JPEG XL VarDCT (`jxl-encoder`)

JPEG XL VarDCT demonstrates how a single encoder adapts five published `zenpsy-api` metric families (`butteraugli`, `margarine`, `fast-ssim2`, `cvvdp`, `zensim-a`) plus arbitrary metadata/DI custom metrics across six specialized roles:

| Role | JXL VarDCT Stage | Calls/Frame | Metric Interface & Adaptation |
| :--- | :--- | :--- | :--- |
| **1** | Reference Masking (`aq`) | `1` | Reference-only masking `M(x) -> q_0(b) ∝ M(b)^{-γ}` seeding dynamic clamp envelope `[qf_lower, qf_higher]` |
| **2** | Transform (`AcStrategy`) & CfL | `10^3–10^4` | `8×8..128×128` (27 shapes) seeded by Role 1/4 sensitivity + late layout re-quoting via Role 5 `GroupJudge` |
| **3** | Coeff Trellis / Deadzone RDOQ | `10^5–10^7` | Diagonal Hessian / Parseval projection `½ Σ w_{b,c,k} (c_k - q_k Δ_k)^2 + λ ΔR` (`O(1)` per coefficient) |
| **4** | Outer Quant-Field Loop | `2–12` | `WarmReference::with_evaluation` -> intensive density via `visit_rect_densities` -> `PowerLaw (s, α, p)` -> coherent `T(d, display)` |
| **5** | Group Terminal Polish (`GroupJudge`) | `10^2–10^4` | `PatchSession` / `PrepareRegion` on `ScoreScale::LinearEnergy` + chain-rule `λ_E` + transactional cross-metric veto |
| **6** | EPF Sharpness Fitting (`0..7`) | `8` trials/grp | Asymmetric 4-octave directional edge objective (`w_blur > w_art`) preventing symmetric texture erasure |

### Key Empirical Lessons Validated in JPEG XL
1. **Why `PowerLaw` beats `RelativeToScore`:** Global rescaling `rms_b · (frame_loss / rms_frame)` couples disjoint image regions through `rms_frame`, breaking crop invariance and exploding mild blocks on sparse-error frames. Degree-1 calibrated `PowerLaw` (`tile_dist = s · L_p(d^α)`) keeps updates strictly local.
2. **Why AM-GM equilibrium and `bad_rate` calibration matter:**
   - For area-normalized `fast-ssim2` (`mean(d) == weighted_sum`), coarse scales dominate `85%` of weight (`L_4(block) ≈ 1.02 · mean(block)`). By AM-GM across heterogeneous blocks, `geom_mean < arith_mean`, so `scale = 1.15` centers multiplicative block updates right at `weighted_sum ≈ T` so multi-seed `final_score ≤ 1.05 · T` succeeds.
   - For CVVDP, raw `D_px` (`2..40`) compared directly against `10 - JOD` (`0.0029..0.30`) triggered uniform above-target `bad_rate` inflation (`+155%..+286%` bitrate bloat) until `scale = 0.00288` (`0.018 × 0.16`) with `L_16` aligned `tile_dist` onto `10 - JOD`.
3. **Why heterogeneous Role 5 judging defeats Goodharting:** Optimizing solely for one metric exploits its blind spots (ringing under coarse `L_1`/`L_4` pooling or peak over-allocation under `L_16`). Pairing a primary `LinearEnergy` ranker (`Ssimulacra2`, `Cvvdp`, or `Margarine` via `PrepareRegion`) with an independent transactional `PatchSession` veto (`ΔE_veto ≤ ε_veto`, rolling back the primary ranker on veto) closes the Goodhart gap at near-zero self-metric cost.

### Three-Step Onboarding Checklist for a New `zenpsy-api` Metric
1. **Declare contracts in code:** Tag `ScoreSpec` with `ScoreScale` (emitting both headline and `LinearEnergy` where applicable) and `MapNormalization` (`Density` vs `AdditiveShare`), set accurate `min_size()` / `reference_memory()` / `patch_halo_pixels()`, and pass `zenpsy_testkit::{check_metric, check_map_semantics, check_prepared, check_patch_session}`.
2. **Calibrate on a disjoint `≥ 256×256` reference corpus:** Regress `ln(L_p(d_b))` against `ln(T(d))` across `d ∈ [0.5, 5.0]` to obtain `(α, p)` and solve `s` so `median_i geom_mean_b(s · L_p(d_b^α) / T(d)) = 1.00`.
3. **Verify closed-loop monotonicity and crop invariance:** Assert strict rate decrease (`bytes(1) > bytes(2) > bytes(4)`), strict self-loss increase, bitrate coherence vs baseline, and `< 5%` interior `tile_dist` shift under canvas padding.
