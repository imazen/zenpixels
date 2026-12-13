# zenpsy-api [![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenpixels/ci.yml?style=flat-square&label=CI)](https://github.com/imazen/zenpixels/actions/workflows/ci.yml) [![MSRV](https://img.shields.io/badge/MSRV-1.88-52525b?style=flat-square)](https://github.com/imazen/zenpixels/blob/main/zenpsy-api/Cargo.toml) [![license](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue?style=flat-square)](#license--support)

Shared Rust traits for still-image quality metrics — full-reference scorers that
compare a candidate image to its original (like SSIMULACRA2, Butteraugli, PSNR,
or Zensim) and no-reference scorers that judge a single image alone.

`zenpsy-api` contains **no metric math of its own**. Libraries, encoders, and
benchmarks depend on this small trait crate so callers can swap metric
implementations freely. Applications pair it with a metric crate implementing
these traits (adapters are landing across `zensim`, `fast-ssim2`, `butteraugli`,
and others, or you can write your own in ~30 lines below).

`no_std + alloc` by default · `#![forbid(unsafe_code)]` · Rust 1.88+ (edition 2024) · re-exports [`zenpixels`](https://github.com/imazen/zenpixels) 0.6 at `zenpsy_api::zenpixels`.

## Quick start (calling a metric)

Add `zenpsy-api` (plus your metric crate) to `Cargo.toml`. Because `zenpsy-api`
re-exports `zenpixels`, you don't need to pin `zenpixels` separately unless you
want to.

```toml
[dependencies]
zenpsy-api = "0.1"
```

### Compare candidates against an original image

Decode your images to RGB8 bytes first (tightly packed `R, G, B, R, G, B, ...`,
length `width * height * 3`; use `PixelView::new` if rows have stride padding).
Wrap each buffer in `FrameView` and call `zenpsy_api::score`:

```rust,ignore
use std::error::Error;
use zenpsy_api::zenpixels::{PixelView, formats};
use zenpsy_api::{ErrorKind, EvalOpts, Evaluation, FrameView, Metric, score};

fn compare_candidates(
    metric: &mut impl Metric,
    orig_rgb: &[u8],
    candidates: &[&[u8]],
    w: u32,
    h: u32,
) -> Result<(), Box<dyn Error>> {
    let reference = FrameView::from(PixelView::from_bytes(orig_rgb, w, h, &formats::RGB8_SRGB)?);

    for (i, bytes) in candidates.iter().enumerate() {
        let candidate = FrameView::from(PixelView::from_bytes(bytes, w, h, &formats::RGB8_SRGB)?);

        match score(metric, &reference, &candidate, EvalOpts::new()) {
            Ok(eval) => {
                // `Evaluation` must be in scope to call `primary_score()`.
                let primary = eval.primary_score().expect("checked scoring guarantees >= 1 score");
                match primary.loss() {
                    Some(loss) => println!("candidate {i}: {} = {:.4} (loss {loss:.4})", primary.spec.key(), primary.value),
                    None => println!("candidate {i}: {} = {:.4}", primary.spec.key(), primary.value),
                }
            }
            Err(err) if err.error().kind() == ErrorKind::DimensionMismatch => {
                eprintln!("candidate {i} skipped: wrong dimensions");
            }
            Err(err) => return Err(err.into()),
        }
    }
    Ok(())
}
```

### Faster loops with `prepare_reference`

If your metric also implements `PrepareReference`, precompute reference work
once instead of repeating it for every candidate:

```rust,ignore
use zenpsy_api::{EvalOpts, Evaluation, FrameView, PrepareReference, prepare_reference};

let mut prepared = prepare_reference(&metric, &reference, EvalOpts::new())?;
for candidate in &candidate_views {
    let eval = prepared.score(candidate, EvalOpts::new())?;
    let primary = eval.primary_score().unwrap();
    println!("{} = {:.4} (loss {:?})", primary.spec.key(), primary.value, primary.loss());
}
```

If a metric only implements `Metric` (not `PrepareReference`), calling
`score(&mut metric, &reference, &candidate, opts)` in a loop works everywhere.

## Three things worth knowing up front

1. **Always call the checked functions, not raw trait methods.**
   Call `score`, `prepare_reference`, `score_image`, and methods on
   `PreparedReference` / `PreparedPatchSession`. They check image dimensions,
   unapplied rotations, pixel caps, cancellation, and returned outputs for you.
   (`Metric::evaluate` and `PrepareReference::warm_reference` are the raw hooks
   that metric crates implement.)
2. **Every metric keeps its own scale; `Score::loss()` gives a consistent direction.**
   Higher is better for metrics like SSIMULACRA2 and PSNR; lower is better for
   Butteraugli and MSE. `score.value` always keeps the metric's original units.
   `score.loss()` converts a score into a non-negative, lower-is-better distance
   from the metric's `perfect` value (`value - perfect` for `Lower`,
   `perfect - value` for `Higher`, clamped to `>= 0.0`). `0.0` matches the
   metric's perfect score, **not** a `[0, 1]` range and **not** comparable
   across different metrics. It returns `None` when the metric has no finite
   perfect value (such as PSNR, where identical is `∞`), `Direction::Unordered`,
   or a non-finite score.
3. **No silent color conversions or auto-rotation, and typed errors.**
   `FrameView` preserves exact pixel layout (`PixelView` for interleaved RGB,
   `PlanarView` for separate channel planes), row strides, and color space.
   Unsupported formats or pending EXIF rotations fail with a typed `MetricError`
   (wrapped in `whereat::At<MetricError>` for file/line traces — use
   `err.error().kind()` to branch on `ErrorKind`, and `?` into `Box<dyn Error>`
   works directly). Use [`zenpixels-convert`](https://github.com/imazen/zenpixels/blob/main/zenpixels-convert/README.md)
   if you need to convert color spaces or apply EXIF orientation first.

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

    fn id(&self) -> MetricId {
        // `1` is your output revision — bump it whenever score numbers can change.
        MetricId::new("mad", implementation!(1))
    }

    fn score_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&MAD_SPEC)
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        Some((1, 1))
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<MadOutput> {
        opts.checkpoint()?;
        if opts.diagnostics() {
            return fail(MetricError::new(ErrorKind::NoMap));
        }
        let (FrameView::Packed(r), FrameView::Packed(c)) = (reference, candidate) else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        if !r.orientation().is_identity() || !c.orientation().is_identity() {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        }
        if r.format() != &formats::RGB8_SRGB || c.format() != &formats::RGB8_SRGB {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        }
        if (r.width(), r.height()) != (c.width(), c.height()) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch));
        }
        let mut sum = 0u64;
        let mut count = 0u64;
        for y in 0..r.height() {
            // `row(y)` slices only active pixels, skipping any row stride padding.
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
| Per-pixel error heatmaps | `EvalOpts::new().with_native_map()` or `.with_map("key")`, then `eval.primary_map()` / `MapView` |
| Cancellation, timeouts, or pixel/thread caps | `EvalOpts::new().with_pulse(pulse)` (using `how_far::Pulse`), `.with_max_pixels(n)`, `.with_max_threads(n)` |
| Pre-allocation RAM/VRAM/time planning | `plan_score`, `plan_prepare`, `PreparedReference::plan_score` / `plan_region` / `plan_patch_session`, `ResourcePlan::combine_warm`, `at_cores` (see [docs/zenpsy-resource-planning.md](../docs/zenpsy-resource-planning.md)) |
| Encoder block-level optimization loops | `PreparedReference::prepare_region` (independent local tiles) or `PreparedReference::prepare_patch_session` (`probe_patch`, `apply_patch`, `try_patch` for full-frame incremental updates across patch borders) |

## Features

- `std` (default off): enables `zenpixels/std` (useful if you want `std::error::Error` interop in older tooling or `std` features on re-exported `zenpixels` types).
- `implementer-helpers` (default off): exposes `zenpsy_api::helpers` (`validate_rgb`, `extract_rgb`, `validate_map_request`, `Assessment`, `MapData`) for metric authors.

## Status

`zenpsy-api` is at `0.1.0` with an evolving API. It lives in the
[`zenpixels`](https://github.com/imazen/zenpixels) repository and covers
still-image quality metrics over `zenpixels 0.6`. Color conversion lives in
[`zenpixels-convert`](https://github.com/imazen/zenpixels/blob/main/zenpixels-convert/README.md);
video/temporal metrics are out of scope for 0.1.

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
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · **zenpsy-api** · [zenpsy-testkit] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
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
[ultrahdr]: https://github.com/imazen/ultrahdr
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
[zenpixels-convert]: https://github.com/imazen/zenpixels/blob/main/zenpixels-convert/README.md
[zenpsy-testkit]: https://github.com/imazen/zenpixels/blob/main/zenpsy-testkit/README.md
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
