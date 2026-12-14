# Spatial Cues (`zenpsy_api::cues`) and the PyTorch Bridge Architecture

**Audience:** Visual-importance / saliency model authors, Python/PyTorch ML researchers, and image/video codec authors combining attention cues with full-reference IQA maps in rate-distortion loops.  
**Scope:** The `zenpsy_api::cues` contract (`CueKind`, `CueScale`, `CueView`, `SemanticRegion`, `CueModel`, `PrepareCueModel`, `PrecomputedCues`, `DynCueModel`), its six-family external-library validation matrix, joint cue × IQA pooling via `MapView::cue_weighted_mean_rect_density`, and the three-tier PyTorch integration architecture.

---

## 1. Why `zenpsy_api::cues` Is Separate from `Metric`

Full-reference IQA metrics (`Metric`, `PrepareReference`, `PatchSession`) compare a reference image against a candidate reconstruction to measure distortion `d(x, y)`. Visual-importance cues (gaze saliency, foreground person/subject mattes, text probability masks, deep feature energy, face/text bounding boxes) depend **only on the source frame** and answer a different question: *where should a codec spend bits?*

Keeping cues in `zenpsy_api::cues` gives three clean boundaries:

1. **Zero inference dependencies in `zenpsy-api`:** `zenpsy-api` stays `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`. Models live in external pure-Rust SIMD crates, OS framework wrappers, or Python/PyTorch bridges.
2. **Native grid and scale honesty:** Models return their native tensor grid (`128×128` stretched, `256×256` letterboxed with negative `MapGrid` origin, `14×14` ViT patch tokens, `68×68` attention maps) and native mathematical scale (`UnitInterval`, `ProbabilityMass`, `LogDensity`, `UnboundedEnergy`) without blurred upsampling or ad-hoc min-max rescaling.
3. **Composable with any IQA map:** `MapView::cue_weighted_mean_rect_density` integrates exact pixel overlap `d(x, y) * ((1 - s) + s * c(x, y))` across matching or mismatched `MapGrid` placements while preserving tile-partition conservation.

---

## 2. Six-Library Theoretical Validation Matrix

Every type in `zenpsy_api::cues` was validated against six distinct external saliency, segmentation, vision-transformer, OS-framework, and OCR families (with mock adapters verified in `zenpsy-api/tests/cues.rs`):

| Library / Family | Emitted `CueKind` | Required `CueScale` | Native `MapGrid` Geometry | `SemanticRegion` Usage | Key Edge Case Verified |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`zensally-micro`** (`W24` + `SelfieSeg` + face detector) | `Saliency`, `PersonMatte` | `UnitInterval` `[0, 1]` | `128×128` stretched (`cell = (W/128, H/128)`); `256×256` letterboxed with negative `origin_x`/`origin_y` | `RegionKind::Face` via `from_percent` (`0..=100`) + eye/mouth `core_bbox` via `with_core_percent` | Letterbox pad bars have `clipped_cell_area == 0` and are never read during pooling |
| **`DeepGaze IIE / III`** (PyTorch fixation models) | `Saliency` (and optional `Custom` mass map) | `LogDensity` (`ln p`) and `ProbabilityMass` (`Σ p = 1`) | Full-res or downsampled `MapGrid::with_cells` | Optional `RegionKind::Focus` peak boxes | Exact resolution invariance across `64×64` vs `512×512`; two-pass max-shifted `exp(v - v_max)` immune to `±5000` logit shifts and underflow |
| **`U²-Net` / `BiRefNet` / `SAM-2`** (salient object & matting) | `SubjectMatte`, `PersonMatte` | `UnitInterval` `[0, 1]` | `320×320` or `1024×1024` resized or letterboxed (`origin < 0` on non-square frames) | `RegionKind::Subject`, `Person`, `Product`, `Pet` via `from_unit` / `from_pixels` | High-contrast soft alpha boundaries pool conservatively onto `8×8..128×128` codec tiles |
| **`ViT` / `DINOv2` + `AnyUp` / `UPLiFT`** (dense self-supervised features) | `EdgeEnergy` or `Custom("cue.dinov2_norm")` | `UnboundedEnergy` (`>= 0`, no fixed ceiling) | `MapGrid::with_cells(0, 0, 14, 14)` native patch tokens on unaligned `W×H` (or 1:1 after `AnyUp`/`UPLiFT`) | Optional `RegionKind::Subject` / `Custom` | Partial right/bottom edge tokens on unaligned frames (`285×200`) conserve exact area integral across `8×8` and `16×16` codec tiles |
| **`Apple Vision` / OpenCV** (`VNGenerateAttentionBasedSaliencyImageRequest`, spectral residual) | `Saliency` | `UnitInterval` `[0, 1]` | `68×68` native attention grid (Apple Vision) or 1:1 / downsampled (OpenCV) | `RegionKind::Subject` / `Focus` salient object boxes via `from_unit` | Canonicalizes reversed/out-of-bounds `[x1, y1, x2, y2]` coordinates safely to `[0, 1]` |
| **`DBNet` / OCR** (scene text detectors) | `TextMask` | `UnitInterval` `[0, 1]` | Full-res or `1/4`-scale probability map (`with_cells(0, 0, 4, 4)`) | `RegionKind::Text` via `from_pixels` | `to_pixel_rect` applies conservative `floor`/`ceil` rounding so codec text-protection tiles never clip glyph strokes |

### How `CueScale` Normalization Keeps Codec Tuning Resolution-Invariant

| `CueScale` | Raw Sample Meaning | Normalized Value `c` in `CueView` | Frame Mean |
| :--- | :--- | :--- | :--- |
| `UnitInterval` | Intensive `[0, 1]` probability / matte | `raw` | Data-dependent (`∈ [0, 1]`) |
| `UnboundedEnergy` | Intensive `>= 0` gradient / feature norm | `raw` | Data-dependent (`>= 0`) |
| `ProbabilityMass` | Extensive fixation mass (`Σ raw ≈ 1`) | `(W * H) / clipped_cell_area * raw` | `= Σ raw ≈ 1.0` |
| `LogDensity` | Log-fixation density `ln p(x, y)` | `exp(raw - v_max) / mean_active(exp(v - v_max))` | Exact `1.0` |

Because `ProbabilityMass` and `LogDensity` both normalize to `O(1)` relative importance with frame mean `1.0` (peaks `> 1.0`, background `< 1.0`), a codec's `strength ∈ [0.0, 1.0]` parameter in `MapView::cue_weighted_mean_rect_density(&cue, tile_rect, strength)` behaves consistently from `64×64` thumbnails up to 4K frames.

---

## 3. Joint Cue × IQA Weighting in Codec Loops

Inside an encoder's quant-field or tile-RDO loop:

1. Run `analyze_cues(&mut cue_model, &reference, opts)?` **once per source frame** (or accept caller-supplied `PrecomputedCues`).
2. Extract the desired cue (`eval.cue(CueKind::Saliency)`, `eval.cue(CueKind::TextMask)`) and semantic regions (`eval.regions()`).
3. On each IQA iteration, call:
   ```rust,ignore
   let weighted = iqa_map.cue_weighted_mean_rect_density(&cue_view, tile_rect, strength)?;
   ```
   This evaluates the exact pixel-overlap integral `E[d(x, y) * ((1 - s) + s * c(x, y))]` on `[0, 1]`-clamped `s = strength.clamp(0.0, 1.0)`:
   - Fast single-pass loop when `iqa_map` and `cue_view` share the same `MapGrid`.
   - Exact cell-overlap integration when grids differ (e.g., 1:1 `AdditiveShare` IQA map paired with `14×14` ViT tokens or letterboxed `256×256` person mattes), guaranteeing zero drift under disjoint tile partitioning.
   - Zero heap allocations.

Heterogeneous cue extractors (for example combining a lightweight Rust saliency detector with a precomputed text mask or remote PyTorch model) can be stored uniformly in `Vec<Box<DynCueModel<'_>>>` via `ErasedCueModel::new(model)` and still downcast to their concrete type via `ErasedCueEvaluation::native::<T>()`.

---

## 4. Three-Tier PyTorch Bridge Architecture

To support both rapid ML research with state-of-the-art PyTorch models (`DeepGaze IIE/III`, `BiRefNet`, `SAM-2`, `DINOv2` + `AnyUp`/`UPLiFT`) and zero-overhead production Rust deployment without coupling `zenpsy-api` to Python or `libtorch`, adapters follow a three-tier bridge progression:

```text
                       ┌─────────────────────────────────────────────┐
                       │         zenpsy_api::cues (no_std)           │
                       │  CueModel / PrepareCueModel / PrecomputedCues│
                       └──────────────────────┬──────────────────────┘
                                              │
        ┌─────────────────────────────────────┼─────────────────────────────────────┐
        ▼                                     ▼                                     ▼
┌───────────────────┐              ┌───────────────────────┐             ┌────────────────────────┐
│ Tier 1: Subprocess│              │ Tier 2: Python-Driven │             │ Tier 3: Native Rust    │
│ ExternalCueRunner │              │ PyO3 + numpy/DLPack   │             │ tch-rs OR Pure-Rust    │
│ (Unix sock / pipe)│              │  -> PrecomputedCues   │             │ SIMD (zensally-*)      │
└───────────────────┘              └───────────────────────┘             └────────────────────────┘
  Research & eval in                 Python notebooks /                    Production codecs &
  Rust CLIs, CUDA/MPS,               training loops calling                headless servers, zero
  forbid(unsafe_code)                Rust codecs in-process                Python runtime
```

### Tier 1: Zero-FFI Persistent Python `torch` Subprocess / Unix-Socket Worker (`ExternalCueRunner`)

- **How it works:** An external Rust adapter crate spawns a persistent Python worker process (communicating over a Unix domain socket, stdio pipes, or a length-prefixed binary frame header + shared memory buffer) and implements `CueModel` + `PrepareCueModel`.
- **Properties:**
  - Keeps the Rust binary `#![forbid(unsafe_code)]` with zero Python/CUDA/libtorch link dependencies or ABI fragility.
  - Amortizes Python + CUDA/MPS model load time to once per worker lifecycle; per-frame framing overhead is ~1–2 ms (negligible compared to 15–120 ms GPU forward passes for DeepGaze/BiRefNet/AnyUp/UPLiFT).
  - Supports `how_far::Pulse` cancellation between request chunks and clean timeout/restart supervision if the worker exits.
  - Emits exact `CueScale` (`LogDensity` for DeepGaze, `UnitInterval` for BiRefNet/DBNet, `UnboundedEnergy` for DINOv2+AnyUp) and `MapGrid` metadata in the response header.

### Tier 2: Python-Driven In-Process (`PyO3` + `numpy` / DLPack -> `PrecomputedCues`)

- **How it works:** When Python already owns the orchestration loop (PyTorch evaluation scripts, dataset sweeps, Jupyter notebooks), Python executes the neural models on GPU/CPU, converts the resulting 2D attention/matte tensors to contiguous `float32` buffers (via `numpy` or DLPack `.cpu().contiguous()`), and constructs a `PrecomputedCues` carrier through a thin `PyO3` binding.
- **Properties:**
  - Zero Rust-side inference: `PrecomputedCues` implements `CueEvaluation`, `CueModel`, and `PrepareCueModel`, so Rust codecs and `zenpsy-api` pipelines accept precomputed PyTorch outputs through the exact same trait interface as native Rust models.
  - `PrecomputedCues` is `Send + Sync`, allowing parallel Rust encoding threads to borrow or clone cues with zero GIL contention once constructed.
  - Validates exact frame dimensions (`DimensionMismatch` on size mismatch), finite active values, and non-negativity for `ProbabilityMass` at construction time.

### Tier 3: External `tch-rs` (`CModule`) Adapter or Safetensors/ONNX Graduation to Pure-Rust SIMD

Once a cue architecture proves measurable rate-distortion gains in Tier 1 or Tier 2 experiments, it graduates into standalone Rust deployment along one of two paths:

1. **TorchScript `tch-rs` adapter crate:** Wrap an exported `CModule` behind an external crate implementing `CueModel` + `PrepareCueModel` (sharing immutable module weights across workers) when full PyTorch operator coverage or GPU batching is needed without a Python runtime.
2. **Pure-Rust SIMD graduation (`zensally-micro` / `zensally-zentract`):** Export validated weights to Safetensors or ONNX and run them in a lightweight `#![forbid(unsafe_code)]` SIMD crate with explicit `workspace_bytes()` budgets, `<= 20 ms` `how_far::Pulse` checkpoints, and full `zenpsy_testkit::check_cue_model` conformance.

---

## 5. Conformance Verification

Any crate implementing `CueModel` (native Rust, Tier 1 worker, Tier 2 carrier, or Tier 3 `tch-rs` adapter) should run `zenpsy_testkit::check_cue_model(&mut model)` in its integration tests. This verifies:

- Non-empty stable `MetricId` and valid unique `cue_specs()`.
- Finite active cue samples (ignoring out-of-frame letterbox padding bars) and valid `MapGrid` input geometry.
- Canonical `[0.0, 1.0]` `SemanticRegion` bounding boxes and confidences.
- Explicit `ErrorKind::UnsupportedInput` refusal of pending non-identity orientations (both through `analyze_cues` and native `CueModel::analyze`).
- Immediate `ErrorKind::Stopped` propagation on `how_far::Pulse` cancellation/timeout, plus `max_pixels` (`Resource`) and `min_size` (`TooSmall`) enforcement.
