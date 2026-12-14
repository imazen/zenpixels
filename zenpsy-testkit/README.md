# zenpsy-testkit [![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenpixels/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenpixels/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/zenpsy-testkit?style=flat-square)](https://crates.io/crates/zenpsy-testkit) [![docs.rs](https://img.shields.io/docsrs/zenpsy-testkit/latest?style=flat-square)](https://docs.rs/zenpsy-testkit/latest/zenpsy_testkit/) [![deps.rs](https://deps.rs/crate/zenpsy-testkit/latest/status.svg?style=flat-square)](https://deps.rs/crate/zenpsy-testkit) [![MSRV](https://img.shields.io/badge/MSRV-1.88-52525b?style=flat-square)](https://github.com/imazen/zenpixels/blob/main/zenpsy-testkit/Cargo.toml) [![license](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue?style=flat-square)](#license--support)

Ready-made conformance test suite for crates implementing
[`zenpsy-api`](https://github.com/imazen/zenpixels/blob/main/zenpsy-api/README.md)
image quality metrics (both crates live in the [`zenpixels`](https://github.com/imazen/zenpixels)
repository).

Add `zenpsy-testkit` under `[dev-dependencies]` to catch common API contract
bugs automatically: mismatched dimensions, unapplied EXIF rotations, `NaN` or
infinite pixels, reading past row stride padding, leaking heatmaps when none
were requested, stale prepared caches, and swallowed cancellation requests.

This suite tests **API contracts and edge-case handling** — it does **not**
verify your metric's math/perceptual accuracy, benchmark speed, or audit heap
allocations. Add a separate unit test for your metric's actual scores.

Uses `std` (intended for tests) · `#![forbid(unsafe_code)]` · Rust 1.88+ (edition 2024) · pairs with `zenpsy-api` 0.1.

## Quick start

```toml
[dependencies]
zenpsy-api = "0.1"

[dev-dependencies]
zenpsy-testkit = "0.1"
```

Tell `MetricProfile` what your metric accepts and emits, then run `check_metric`
inside a normal `#[test]`.

`MetricProfile::new()` defaults to accepting all three SDR RGB formats (sRGB
RGB8 packed, linear RGB f32 packed, linear RGB f32 planar), minimum size `8×8`,
`64×64` test images, deterministic scores, and no heatmaps. Override whatever
differs for your metric — formats you disable are tested to ensure your metric
rejects them cleanly.

For example, to test the RGB8-only `MeanAbsDiff` metric from the `zenpsy-api`
README:

```rust,ignore
use zenpsy_testkit::{MetricProfile, assert_conformance, check_metric};

#[test]
fn mad_conforms_to_zenpsy_api() {
    let profile = MetricProfile::new()
        .with_min_size((1, 1))
        .with_inputs(
            /* srgb_packed */ true,
            /* linear_packed */ false,
            /* linear_planar */ false,
        )
        .with_scalar_keys(&["mad"]);

    assert_conformance(check_metric(&mut MeanAbsDiff, &profile));
}
```

When a check fails, `assert_conformance` panics with the check name and the
exact test case that failed, for example:

```text
[input_admission] orientation=Rotate90: expected UnsupportedInput, got success
```

Note: `check_metric` exercises your raw `Metric::evaluate` hook directly for
cases like unapplied EXIF rotations and unknown map requests, so bugs aren't
masked by `zenpsy_api::score`.

## Optional checks for extra traits

Start with `check_metric` (or `check_no_reference` for single-image metrics).
Add whichever of these match the optional traits your metric implements:

| Trait implemented | Check to call | What it verifies |
|---|---|---|
| `PrepareReference` | `check_prepared(&mut m, &profile)` | Prepared cache survives poisoning/dropping the reference buffer, matches one-shot scoring, and propagates `with_evaluation` callback errors (`check_prepared_reference` if you only have `&m`) |
| `DynPrepareReference` | `check_prepared_erased(&Erased::new(m).enable_sync(), &profile)` | Type-erased preparation including `Send + Sync` prepared caches |
| `PrepareRegion` (`Prepared: Sync`) | `check_regions(&m, &profile)` | Concurrent tile scoring from a shared prepared reference, bounds/overflow rejections, and smaller region memory estimates |
| `PreparePatchSession` | `check_patch_session(&m, &profile, max_abs_delta)` | `probe_patch` is read-only, `try_patch` rollback restores state, `apply_patch` matches full-frame scoring within `max_abs_delta` (e.g. `1e-5` for float drift), and `reset_candidate` restores baseline |
| Cancellation / progress (`how-far`) | `pulse::check_metric_pulse`, `check_prepare_and_score_pulse`, `check_region_pulse` | Runs one discovery pass to find every checkpoint, then replays stopping at each checkpoint with `Cancelled` and `TimedOut` |
| Resource planning & calibration | `check_resource_plan`, `check_prepared_resource_plan`, `check_region_resource_plan`, `check_patch_resource_plan`, `check_erased_resource_plan`, `calibration::*` | Verifies pre-allocation bounds/invariants, cache-charged-once semantics, concurrent scratch scaling, orchestrator admission helpers, `zenpsy-cal-v1` JSONL capture/replay, `ExternalRunner`, and offline holdout validation |
| Spatial map normalization & pooling | `check_map_semantics(&mut m, &profile)` | Verifies `ScoreScale`, `MapNormalization` (`Density` vs `AdditiveShare`), `SpatialPooling`, tile-partition conservation via `MapView::visit_rect_densities`, and `AdditiveShare` energy-sum agreement |
| Visual cues / salience (`cues::CueModel`) | `check_cue_model(&mut model, min_size)` | Verifies unique `CueSpec` keys, honest `MapGrid` bounds, finite active samples (`ProbabilityMass >= 0`), tile-partition conservation, non-identity `Orientation` refusal, and `how_far::Pulse` cancellation |

### Example: testing `PrepareReference` and cancellation

```rust,ignore
use zenpsy_testkit::{MetricProfile, assert_conformance, check_prepared, pulse};

#[test]
fn prepared_and_cancellation_conform() {
    let profile = MetricProfile::new();
    let mut metric = MyPreparedMetric::new();
    assert_conformance(check_prepared(&mut metric, &profile));

    // Defaults: up to 512 checkpoints, 4096 profiler events, requires progress reporting.
    // Chain `.with_require_progress(false)` if your metric only checks cancellation.
    let limits = pulse::Limits::default().with_require_progress(false);
    assert_conformance(pulse::check_metric_pulse(MyPreparedMetric::new, &profile, limits));
}
```

## Other `MetricProfile` options

- `.with_primary_map(Some("diff_map"))` — assert that score-only calls emit no maps, requesting `"diff_map"` returns it, and requesting an unknown map fails with `ErrorKind::NoMap`.
- `.with_sample_size((w, h))` — change the default `64×64` test image size (must be `>= min_size`).
- `.with_deterministic(false)` — skip bit-identical repeat checks if your metric is intentionally nondeterministic.
- `.with_max_threads(Some(true | false))` — assert `EvalOpts::with_max_threads` is accepted or cleanly refused (`None`, the default, skips this check).
- `.with_regions(rects)` / `.with_invalid_regions(rects)` — supply custom valid or invalid rectangles for `check_regions`.

See the [rustdoc](https://docs.rs/zenpsy-testkit) for synthetic test fixtures
(`fixtures`) and custom cancellation harnesses (`pulse::check_checkpoints`).

## Status

`zenpsy-testkit` is at `0.1.1` with an evolving API.

### Production Supply Chain

Non-dev `[dependencies]` (`#![forbid(unsafe_code)]`, `std`, intended for `[dev-dependencies]`):
- **Imazen-maintained (6 direct + 1 transitive):** `zenpsy-api`, `zenpixels`, `how-far`, `how-far-along`, `how-far-really`, `whereat` (plus transitive `enough`).
- **Audited external:** `bytemuck` (POD casting & fallible allocs), `critical-section` (via `how-far-along`), and compile-time `bytemuck_derive` (`proc-macro2`, `quote`, `syn`, `unicode-ident`).

## License & Support

Apache-2.0 OR MIT

**Imazen-Supported:** Tier 1 — Core Production · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Need our
dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS
projects? One [All Products Pack](https://www.imazen.io/pricing)
commercial-permissive license covers all of them (starting at $1 for qualifying
startups/OSS).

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
