# zenpsy-api [![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenpixels/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenpixels/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/zenpsy-api?style=flat-square)](https://crates.io/crates/zenpsy-api) [![docs.rs](https://img.shields.io/docsrs/zenpsy-api/latest?style=flat-square)](https://docs.rs/zenpsy-api/latest/zenpsy_api/) [![deps.rs](https://deps.rs/crate/zenpsy-api/latest/status.svg?style=flat-square)](https://deps.rs/crate/zenpsy-api) [![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/zenpixels/blob/main/zenpsy-api/Cargo.toml) [![license](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue?style=flat-square)](#license--support)

Shared Rust traits for still-image quality metrics — full-reference scorers comparing a candidate to its original (Butteraugli, Zensim, SSIMULACRA2, PSNR) and no-reference scorers judging a single image alone.

`zenpsy-api` contains **no metric math of its own**. Libraries, encoders, and benchmarks depend on this small trait crate so callers can swap metrics without changing scoring code; applications pair it with an adapter (`butteraugli`, `zensim`, `fast-ssim2`, or a custom ~30-line impl below).

`no_std + alloc` by default · `#![forbid(unsafe_code)]` · Rust 1.89+ (edition 2024) · re-exports [`zenpixels`](https://github.com/imazen/zenpixels) 0.6 at `zenpsy_api::zenpixels` and `how_far` at `zenpsy_api::how_far`.

## Quick start: score frames with any metric

Add `zenpsy-api` (plus your chosen metric crate; `zenpixels` is re-exported).

```toml
[dependencies]
zenpsy-api = "0.1"
almost-enough = "0.4" # optional: cross-thread cancellation token (`Stopper`)
```

Wrap decoded buffers in `FrameView`, then call `zenpsy_api::score` (one-shot) or `zenpsy_api::prepare_reference` (precompute reference once). Chain `EvalOpts` for thread caps, cooperative cancellation, and opt-in heatmaps (full compiling sample in [`examples/zenpsy-examples/examples/generic_scoring.rs`](https://github.com/imazen/zenpixels/blob/main/examples/zenpsy-examples/examples/generic_scoring.rs)):

```rust,ignore
use std::error::Error;
use std::num::NonZeroUsize;
use almost_enough::Stopper;
use zenpsy_api::how_far::StopOnly;
use zenpsy_api::zenpixels::{PixelView, formats};
use zenpsy_api::{
    ErrorKind, EvalOpts, Evaluation, FrameView, Metric, PrepareReference, is_stopped,
    prepare_reference, score,
};

fn score_many<M: Metric + PrepareReference>(
    metric: &mut M, orig_rgb: &[u8], candidates: &[&[u8]],
    w: u32, h: u32, want_map: bool, stop: &Stopper,
) -> Result<(), Box<dyn Error>> {
    let reference = FrameView::from(PixelView::from_bytes(orig_rgb, w, h, &formats::RGB8_SRGB)?);
    let pulse = StopOnly::new(stop.clone());
    let base = EvalOpts::new().with_pulse(&pulse).with_max_threads(NonZeroUsize::new(2).unwrap());
    let mut prepared = prepare_reference(metric, &reference, base)?;
    let opts = if want_map { base.with_native_map() } else { base };
    for (i, bytes) in candidates.iter().enumerate() {
        let cand = FrameView::from(PixelView::from_bytes(bytes, w, h, &formats::RGB8_SRGB)?);
        match prepared.score(&cand, opts) {
            Ok(eval) => {
                let primary = eval.primary_score().expect("checked scoring guarantees >= 1 score");
                println!("candidate {i}: {} = {:.4} (loss={:?})", primary.spec.key(), primary.value, primary.loss());
                if let Some(map) = eval.primary_map() {
                    println!("  map '{}' ({}x{}), center loss={:?}", map.spec.key(), map.width(), map.height(), map.loss_at(map.width() / 2, map.height() / 2));
                }
            }
            Err(err) if is_stopped(&err) => return Err("cancelled".into()),
            Err(err) if err.error().kind() == ErrorKind::DimensionMismatch => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Ok(())
}
```

## Swapping in a concrete metric

### Butteraugli (`butteraugli`, feature `zenpsy`)

Enable `butteraugli`'s `zenpsy` feature (`default-features = false` drops
`imgref`/`rgb`) and pass `butteraugli::ButteraugliMetric` into the same
`prepare_reference` / `score` flow (full compiling sample in
[`examples/zenpsy-examples/examples/butteraugli_adapter.rs`](https://github.com/imazen/zenpixels/blob/main/examples/zenpsy-examples/examples/butteraugli_adapter.rs)):

```toml
[dependencies]
zenpsy-api = "0.1"
butteraugli = { version = "0.10", default-features = false, features = ["rayon", "zenpsy"] }
```

```rust,ignore
use butteraugli::{ButteraugliMetric, ButteraugliParams, Numerics};
use zenpsy_api::zenpixels::{PixelView, formats};
use zenpsy_api::{EvalOpts, Evaluation, FrameView, prepare_reference};

// Configure Butteraugli-specific knobs via `ButteraugliParams`.
// Note: through `zenpsy-api`, per-pixel diffmap generation is controlled per call
// by `EvalOpts` (score-only by default, ignoring `ButteraugliParams::with_compute_diffmap`).
let params = ButteraugliParams::new()
    .with_intensity_target(250.0)        // HDR display peak in nits (default: 80.0)
    .with_numerics(Numerics::LibjxlExact) // default: Numerics::Fast
    .with_single_resolution(false);      // true skips half-scale pyramid
let metric = ButteraugliMetric::with_params(params);

let ref_frame = FrameView::from(PixelView::from_bytes(&orig, w, h, &formats::RGB8_SRGB)?);
let dist_frame = FrameView::from(PixelView::from_bytes(&dist, w, h, &formats::RGB8_SRGB)?);

let mut prepared = prepare_reference(&metric, &ref_frame, EvalOpts::new())?;
let eval = prepared.score(
    &dist_frame,
    EvalOpts::new().with_map(ButteraugliMetric::MAP_KEY), // "butteraugli.diffmap"
)?;

let max = eval.primary_score().unwrap();         // key: "butteraugli_max"
let p3  = eval.score("butteraugli_pnorm3").unwrap();
let map = eval.map(ButteraugliMetric::MAP_KEY).unwrap();
println!("max={:.4} pnorm3={:.4} map={}x{}", max.value, p3.value, map.width(), map.height());
```

### Other adapters

- **`zensim`** (feature `zenpsy`): [`zensim`](https://github.com/imazen/zensim) implements `Metric` and `PrepareReference` directly on `zensim::Zensim` (or via `zensim::zenpsy::ZenpsyMetric`; primary score `"zensim"`, map key `zensim::zenpsy::MAP_KEY` = `"zensim.diffmap"`).
- **`fast-ssim2`** (feature `zenpsy`): [`fast-ssim2`](https://github.com/imazen/fast-ssim2) exposes `fast_ssim2::zenpsy::Ssimulacra2` implementing `Metric`, `PrepareReference`, `PrepareRegion`, and `PreparePatchSession` (primary score `"ssimulacra2"`, map key `fast_ssim2::zenpsy::MAP_KEY` = `"diffmap"`).

## Non-sRGB, ICC, wide-gamut, and alpha inputs

`zenpsy-api` metrics accept only the exact color space and layout they declare
(for example BT.709 `RGB8_SRGB` or linear BT.709 `RGBF32_LINEAR` for Butteraugli)
and **refuse** ICC profiles, wide-gamut primaries, alpha, or pending EXIF
rotations with `ErrorKind::UnsupportedInput`.

### Built-in optional normalizers (`alpha` and `convert` features)

For common tagged inputs (non-ICC Display P3, BT.2020, YCbCr planar, HDR PQ/HLG
with explicit `DiffuseWhite`, and straight/premultiplied alpha), enable the
default-off `alpha` and/or `convert` features:

```toml
[dependencies]
zenpsy-api = { version = "0.1", features = ["alpha", "convert"] }
```

- **`zenpsy_api::alpha`** (`MattePattern`, `NormalizedFrame`, `normalize`):
  composites alpha-bearing SDR frames onto a deterministic linear-light pattern
  (`MattePattern::SmoothWave02To08` default, or `LinearNoise02To08`) so dark
  shadow alpha corruption is never hidden by a solid black matte; passes opaque
  frames through zero-copy.
- **`zenpsy_api::convert`** (`ConvertedFrame`, `LinearPlanes`, `to_srgb8`,
  `to_linear_bt709`, `to_linear_bt709_planes`): routes through `zenpixels-convert`'s
  `ConvertPlan` and SIMD `PixelScanExt` with strict IQA ingress checks (zero-copy
  when already matching, explicit `Option<DiffuseWhite>` for HDR, and
  scratch-reusing 3-plane linear BT.709 `f32` unpacking for planar metrics).

### Custom ICC / CMYK inputs via `zenpixels-convert`

For ICC-tagged `RGBA16` or CMYK inputs, refuse
unknown/untagged color spaces explicitly and convert via
[`zenpixels-convert`](https://github.com/imazen/zenpixels/blob/main/zenpixels-convert/README.md)
with the pure-Rust `cms-lcms` backend first (full compiling sample in
[`examples/zenpsy-examples/examples/cms_convert.rs`](https://github.com/imazen/zenpixels/blob/main/examples/zenpsy-examples/examples/cms_convert.rs)):

```toml
[dependencies]
zenpsy-api = "0.1"
zenpixels-convert = { version = "0.6", features = ["cms-lcms"] }
```

```rust,ignore
use std::error::Error;
use zenpixels_convert::{
    AlphaMode, AlphaPolicy, Color, ColorServices, ColorSpace, ConvertExt, ConvertPolicy, Lcms,
    PixelBuf, PixelView, Primaries, Transfer, formats,
};
use zenpsy_api::{EvalOpts, FrameView, score};

fn to_linear_bt709(
    view: &PixelView<'_>,
    cms: &ConvertPolicy,
    matte: &ConvertPolicy,
) -> Result<PixelBuf, Box<dyn Error>> {
    match view.format().color() {
        ColorSpace::Untagged { .. } | ColorSpace::Cmyk { icc: None, .. } => {
            return Err("refusing untagged frame or CMYK without ICC".into());
        }
        ColorSpace::Rgb { primaries, transfer, .. }
            if matches!(primaries, Primaries::Unknown) || matches!(transfer, Transfer::Unknown) =>
        {
            return Err("refusing RGB frame with unknown primaries or transfer".into());
        }
        ColorSpace::RgbCustom { transfer, .. } | ColorSpace::Gray { transfer, .. }
            if matches!(transfer, Transfer::Unknown) =>
        {
            return Err("refusing frame with unknown transfer".into());
        }
        _ => {}
    }
    if view.format().color().alpha() != AlphaMode::None {
        let rgba = view.convert_to(&formats::RGBAF32_LINEAR, cms)?;
        Ok(rgba.convert_to(&formats::RGBF32_LINEAR, matte)?)
    } else {
        Ok(view.convert_to(&formats::RGBF32_LINEAR, cms)?)
    }
}

let services = ColorServices::with_cms_binding(Lcms::binding());
let cms = ConvertPolicy::working_linear().with_color_services(&services).with_icc_substitution(false);
let matte = ConvertPolicy::working_linear().with_alpha(AlphaPolicy::CompositeOnto(Color::BLACK));
let ref_lin = to_linear_bt709(&ref_buf.as_view(), &cms, &matte)?;
let dist_lin = to_linear_bt709(&dist_buf.as_view(), &cms, &matte)?;
let eval = score(&mut metric, &FrameView::from(ref_lin.as_view()), &FrameView::from(dist_lin.as_view()), EvalOpts::new())?;
```

## Three things worth knowing up front

1. **Always call the checked functions, not raw trait methods.**
   Call `score`, `prepare_reference`, `score_image`, and methods on
   `PreparedReference` / `PreparedPatchSession`. They check image dimensions,
   unapplied rotations, pixel caps, cancellation, and returned outputs for you.
   (`Metric::evaluate` and `PrepareReference::warm_reference` are the raw hooks
   that metric crates implement.)
2. **Every metric keeps its own scale; `Score::loss()` gives a consistent direction.**
   Higher is better for metrics like SSIMULACRA2 and Zensim; lower is better for
   Butteraugli and MSE. `score.value` always keeps the metric's original units.
   `score.loss()` converts a score into a non-negative, lower-is-better distance
   from the metric's `perfect` value (`0.0` = perfect, **not** `[0, 1]` and
   **not** comparable across different metrics; `None` when no finite perfect
   value exists, e.g. PSNR).
3. **No silent color conversions or auto-rotation, and typed errors.**
   `FrameView` preserves exact pixel layout (`PixelView` for interleaved RGB,
   `PlanarView` for separate channel planes), row strides, and color space.
   Unsupported formats or pending EXIF rotations fail with `whereat::At<MetricError>`
   — branch on `err.error().kind()` or `zenpsy_api::is_stopped(&err)`.

## Implementing a metric

You only have to implement `Metric::id`, `Metric::evaluate`, and
`Evaluation::scores`. Optional metadata methods (`score_specs`, `map_specs`,
`min_size`) help callers inspect your metric before running it.

Here is a complete, conformance-passing RGB8 mean-absolute-difference metric:

```rust,ignore
use zenpsy_api::zenpixels::formats;
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, FrameView, Metric, MetricError, MetricId,
    MetricResult, Score, ScoreSpec, fail, implementation,
};

pub struct MeanAbsDiff;
pub struct MadOutput(f64);
static MAD_SPEC: ScoreSpec = ScoreSpec::new("mad", Direction::Lower).with_perfect(0.0);

impl Evaluation for MadOutput {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&MAD_SPEC, self.0))
    }
}

impl Metric for MeanAbsDiff {
    type Output = MadOutput;
    fn id(&self) -> MetricId { MetricId::new("mad", implementation!(1)) }
    fn score_specs(&self) -> &[ScoreSpec] { core::slice::from_ref(&MAD_SPEC) }
    fn min_size(&self) -> Option<(u32, u32)> { Some((1, 1)) }
    fn evaluate(&mut self, r: &FrameView<'_>, c: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<MadOutput> {
        opts.checkpoint()?;
        if opts.diagnostics() { return fail(MetricError::new(ErrorKind::NoMap)); }
        let (FrameView::Packed(r), FrameView::Packed(c)) = (r, c) else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        if !r.orientation().is_identity() || !c.orientation().is_identity()
            || r.format() != &formats::RGB8_SRGB || c.format() != &formats::RGB8_SRGB
        {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        }
        if (r.width(), r.height()) != (c.width(), c.height()) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let (mut sum, mut count) = (0u64, 0u64);
        for y in 0..r.height() {
            for (&a, &b) in r.row(y).iter().zip(c.row(y)) {
                sum += u64::from(a.abs_diff(b));
                count += 1;
            }
        }
        Ok(MadOutput(sum as f64 / count as f64))
    }
}
```

- Enable the optional `implementer-helpers` feature if you want ready-made RGB
  validation/extraction (`helpers::validate_rgb`, `helpers::extract_rgb`),
  map-request checks (`helpers::validate_map_request`), and a checked result
  container (`helpers::Assessment`).
- Test your metric automatically with
  [`zenpsy-testkit`](https://github.com/imazen/zenpixels/blob/main/zenpsy-testkit/README.md).

## More capabilities

| Need | Where to look |
|---|---|
| Score candidates in parallel across threads | `prepared.score_shared(&candidate, opts)` (requires `P: Sync` and a metric that overrides `WarmReference::evaluate_shared`) |
| Store different metric types in one `Vec` / `Box<dyn ...>` | `Erased::new(metric)` with `DynMetric` or `DynPrepareReference` (opt into `.enable_sync()`, `.enable_region()`, `.enable_patch()`) |
| Single-image (no-reference) metrics | `zenpsy_api::score_image(&mut metric, &image, opts)` or wrap in `PairedNoReference` for pair callers |
| Per-pixel error heatmaps & map-only RDO | `EvalOpts::new().with_native_map()`, `.with_map("key")`, `.with_maps(&[...])` (`MapRequest::NamedSet`), or map-only `.with_map_only` / `.with_maps_only` / `.with_skip_scores(true)` (standard keys: `DIAGNOSTIC_DETAIL_LOSS_KEY`, `DIAGNOSTIC_ARTIFACT_KEY`, `DIAGNOSTIC_MASKING_KEY`) |
| Spatial map normalization & tile pooling | Tag `ScoreSpec` with `ScoreScale` (`Psychophysical` vs `LinearEnergy`), `MapNormalization` (`Density` vs `AdditiveShare`), and `SpatialPooling` (`Mean` / `Lp` / `Max`); call `Evaluation::linear_energy_score()`, `PreparedReference::{score_specs, map_specs}`, and `MapView::visit_rect_densities` / `mean_rect_density` / `max_rect_density` |
| Visual cues & salience DI | `zenpsy_api::cues` (`CueModel`, `PrepareCueModel`, `PrecomputedCues`, `CueView`, `SemanticRegion`, `analyze_cues`) + `MapView::cue_weighted_mean_rect_density` (see [`docs/zenpsy-cues-and-pytorch-bridge.md`](https://github.com/imazen/zenpixels/blob/main/docs/zenpsy-cues-and-pytorch-bridge.md)) |
| Lightweight RGB metric adapter | `SimpleRgbMetric` + `SimpleRgbAdapter` (wrap a minimal RGB8/RGBF32 scorer as a full `Metric + PrepareReference`) |
| `FrameView` ↔ `zenpixels` signal interop | `FrameView::as_signal()` and `From<FrameView> for ImageSignalView` (for direct `zenpixels-convert::ConvertPlan` use) |
| Cancellation, timeouts, or pixel/thread caps | `EvalOpts::new().with_pulse(pulse)` (using `how_far::Pulse`), `.with_max_pixels(n)`, `.with_max_threads(n)` |
| Pre-allocation RAM/VRAM/time planning | `plan_score`, `plan_prepare`, `PreparedReference::plan_score` / `plan_region` / `plan_patch_session`, `ResourcePlan::combine_warm`, `at_cores` (see [`docs/zenpsy-resource-planning.md`](https://github.com/imazen/zenpixels/blob/main/docs/zenpsy-resource-planning.md)) |
| Encoder block-level optimization loops | `PreparedReference::prepare_region` (independent local tiles) or `PreparedReference::prepare_patch_session` (`probe_patch`, `apply_patch`, `try_patch` for full-frame incremental updates across patch borders) |

## Designing & Using Spatial Maps in Encoders

Metrics own **perceptual measurement and geometry**: emit both your human-calibrated
headline scalar (`ScoreScale::Psychophysical`) and any pre-compression linear energy
(`ScoreScale::LinearEnergy`) from the same pass, declare whether spatial maps are
intensive densities (`MapNormalization::Density`, `O(1)` per pixel) or extensive Euler
attribution shares (`MapNormalization::AdditiveShare`, `Σ cell == energy`), keep native
`MapGrid` cell placement verbatim, accumulate `PatchSession` totals in `f64`, and validate
with `zenpsy_testkit::check_map_semantics`.

Codecs own **rate-distortion adaptation**: degree-1 power-law calibration, AM-GM block
equilibrium, codec-specific distance-to-target tables `T(d)`, stream-faithful in-loop
reconstruction, and heterogeneous cross-metric veto policies. See
[`docs/zenpsy-map-and-codec-contract.md`](https://github.com/imazen/zenpixels/blob/main/docs/zenpsy-map-and-codec-contract.md)
for the complete contract and a six-role JPEG XL VarDCT case study.

## Features

- `std` (default off): enables `zenpixels/std` (and `std` on optional `zenpixels-convert`/`archmage`/`magetypes` when enabled).
- `implementer-helpers` (default off): exposes `zenpsy_api::helpers` (`validate_rgb`, `extract_rgb`, `validate_map_request`, `Assessment`, `Assessment::from_maps`, `MapData`) for metric authors.
- `alpha` (default off): exposes `zenpsy_api::alpha` (`MattePattern`, `NormalizedFrame`, `normalize`) for deterministic linear-light alpha compositing over `zenpixels-convert` + SIMD (`archmage`/`magetypes`).
- `convert` (default off): exposes `zenpsy_api::convert` (`ConvertedFrame`, `LinearPlanes`, `to_srgb8`, `to_linear_bt709`, `to_linear_bt709_planes`) backed by `zenpixels-convert`'s `ConvertPlan` and `PixelScanExt`.

## Status

`zenpsy-api` is at `0.1.2` with an evolving API. It lives in the
[`zenpixels`](https://github.com/imazen/zenpixels) repository and covers
still-image quality metrics and visual-importance cues over `zenpixels 0.6`.
Full color conversion and CMS backends live in [`zenpixels-convert`](https://github.com/imazen/zenpixels/blob/main/zenpixels-convert/README.md);
video/temporal metrics are out of scope for 0.1.

### Production Supply Chain

Non-dev `[dependencies]` (`#![forbid(unsafe_code)]`, `no_std + alloc`):
- **Default features (4 Imazen direct deps):** `zenpixels`, `enough`, `how-far`, `whereat` (plus transitive `bytemuck` and compile-time `bytemuck_derive`).
- **Optional `alpha` / `convert` features:** Imazen `zenpixels-convert`, `archmage`, `magetypes`, `magemath`, `linear-srgb`, `garb`; audited external `bytemuck`, `libm`, `safe_unaligned_simd`, `cfg-if` (plus compile-time proc-macro deps).

## License & Support

Apache-2.0 OR MIT

**Imazen-Supported:** Tier 1 — Core Production · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
