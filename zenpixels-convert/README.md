# <img src="https://raw.githubusercontent.com/imazen/zenpixels/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zenpixels-convert

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenpixels/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenpixels/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/zenpixels-convert?style=flat-square)](https://crates.io/crates/zenpixels-convert)
[![docs.rs](https://img.shields.io/docsrs/zenpixels-convert/latest?style=flat-square)](https://docs.rs/zenpixels-convert/latest/zenpixels_convert/)
[![deps.rs](https://deps.rs/crate/zenpixels-convert/latest/status.svg?style=flat-square)](https://deps.rs/crate/zenpixels-convert)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/zenpixels/blob/main/zenpixels-convert/Cargo.toml)
[![crates.io downloads](https://img.shields.io/crates/d/zenpixels-convert?style=flat-square)](https://crates.io/crates/zenpixels-convert)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zenpixels-convert-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zenpixels-convert-light.svg">
    <img alt="Imazen-Supported zenpixels-convert spec plate" src="https://www.imazen.io/badges/zenpixels-convert.svg">
  </picture>
</a>

`zenpixels-convert` provides pixel format conversion, HDR tone mapping,
ISO 21496-1 gain-map handling, color/ICC routing, and planar reconstruction for
[`zenpixels`](https://github.com/imazen/zenpixels). It re-exports the core
`zenpixels` types at the crate root so callers can convert between packed,
planar, and multi-layer image buffers in one crate.

Start with the [Type Atlas & Visual Drilldown](https://github.com/imazen/zenpixels/blob/main/docs/types-and-relationships.md)
or [User Guide & Cookbook](https://github.com/imazen/zenpixels/blob/main/docs/guide.md).

## Which Type & Entry Point Should I Use?

| Caller task | Carrier and entry point |
|---|---|
| Ordinary packed color pixels (1-band or N-band) | `PixelBuf` / `PixelView` → `ConvertExt` / `PixelPlan` |
| Typed numerical kernel, without color metadata | `TypedGridView<T>`; `try_typed_grid` once at the boundary, then `row(y)` / `try_as_imgref` |
| Mixed packed-or-planar primary carrier | `ImageSignal` / `ImageSignalView` → `ConvertExt` / `ConvertPlan::convert_signal` |
| Subsampled YCbCr or planar RGB | `PlanarView` / `PlanarBuf` → `ConvertExt` (`.convert_to` / `.to_rgba8`) or `PlanarConvertExt` |
| Forward packed-to-planar capture | `PlanarCapturePlan` (`capture_to_buf` / `execute`) |
| GainMap, Depth, Matte or Data groups | `ImageBuf` / `ImageView` / `GainMapImage`; `ConvertPlan::convert_image_with_gain_map` / `apply_gain_map_with` for gain maps, `view.groups()` + `try_typed_grid` for raw Depth/Data |

`PixelPlan` accepts packed `PixelSource`; `ConvertExt` and `ConvertPlan` accept
packed, planar, `ImageSignal`, and `Image` carriers uniformly. Selecting
`primary()` never silently applies a gain map. `ImageBuf::as_view()` is O(1),
infallible, and zero-allocation.

## Unified Conversion & Bounded Streaming

`ConvertExt` (also exported as `PixelConvertExt`) provides `.convert_to`, `.convert_into`,
`.convert_to_layout`, and HDR-safe `.to_rgba8` / `.to_bgra8` / `.to_rgb8_if_opaque` /
`.to_gray8_if_opaque` uniformly across packed (`PixelBuf`, `PixelView`, `BandView`), planar
(`PlanarView`, `PlanarBuf`), `ImageSignal`, and `Image` carriers.

Under the hood, `ConvertPlan` runs a 1-pass SIMD `planar_simd` fast path whenever bit-exact
with `RowPlan`, and otherwise streams bounded 16-row strips directly into the destination
`PixelSink` without allocating a full-frame intermediate buffer. `ConvertPlan::convert_image`
refuses images that still need spot colors or a gain map rendered. To render a gain map, use
`ConvertPlan::convert_image_with_gain_map` or `ConvertPlan::convert_image_with_options`.
These routes also refuse separate spot channels. If you only want the primary signal, pass
`image.primary()` to `ConvertPlan::convert_signal`.

## Which API should I pick?

| Need | API |
|---|---|
| Unified one-shot conversion (packed, planar, `ImageSignal`, `Image`) | `ConvertExt` (`src.convert_to(...)`, `src.convert_into(&mut dst, ...)`, `src.convert_to_layout(...)`, `src.to_rgba8()`, `src.to_rgb8_if_opaque()`) or `ConvertPlan::*` / `PixelPlan::convert` — add `_with_peak` for explicit `PeakSource` |
| Evidence for a conversion or diagnostics | Use `verify_claims(required)` to check a claim, `check_samples(bounds)` / `check_nominal_samples()` to locate an invalid pixel, or `measure_and_attach_claims()` to refresh the attached evidence. These methods come from `PixelScanExt`. See the [runnable examples](https://github.com/imazen/zenpixels/blob/main/docs/guide.md#validate-and-measure-an-image). |
| Quick 8-bit sRGB output (HDR-safe via `codec_fit`) | `src.to_rgb8_if_opaque()`, `src.to_gray8_if_opaque()` (refuse unproven alpha discard), `src.to_rgba8()`, `src.to_bgra8()` (or `PixelPlan::to_*` for packed inputs) |
| Reusable whole-image packed plan | `PixelPlan::build(src, dst, &policy, peak)` → `.execute(&src)` / `.execute_into(&src, &mut dst)` |
| Streaming row loop (zero per-row heap scratch) | `RowPlan::build(src, dst, &policy, resolved_source_peak)` → `.convert_row(src_row, dst_row, width_pixels)` (or `.convert_row_at(row_index, ...)` for ordered dithering) |
| Planar YCbCr / GBR / RGB / monochrome reconstruction | `planar.reconstruct_to_buf(layout, &opts)` / `planar.reconstruct_into(&mut dst, &opts)` / `planar.reconstruct_rows_into(y_range, &mut dst, &opts)` / `planar.reconstruct_f32(&opts)` |
| ISO 21496-1 / UltraHDR gain maps (`gainmap` module) | `gainmap::apply_gain_map_with`, `gainmap::apply_gain_map_oriented`, `gainmap::extract_gain_map_only`, `gainmap::GainMapApplier`, `gainmap::GainMapRowExtractor` |
| Content compaction (alpha, chroma, U16→U8) | `CompactionReport::measure(&view)`, `compact_to_buf(&view)`, `compact_in_place(&mut buf, mode)?` |
| Encoder negotiation + CICP/ICC signaling | `OutputPlan::adapt_for_encode(view, origin, &[PixelFormat], &policy, peak, signaling)` or reusable `OutputPlan::build(...)` |

## Quick start

```rust
use zenpixels_convert::{ConvertExt, ConvertPolicy, PixelBuf, PixelFormat, formats};

let src = PixelBuf::from_typed(
    vec![255u8, 0, 0, 0, 255, 0], 2, 1, PixelFormat::RGB8_SRGB,
)?;

// 1. One-call 8-bit sRGB conversion (works uniformly across packed, planar, ImageSignal, and Image):
let rgba = src.to_rgba8()?;
assert_eq!(rgba.row(0), &[255, 0, 0, 255, 0, 255, 0, 255]);

// 2. Arbitrary destination with safe-by-default lossless policy (widening RGB8 -> linear F32):
let linear = src.convert_to(&formats::RGBF32_LINEAR, &ConvertPolicy::lossless())?;
assert_eq!(linear.format(), &formats::RGBF32_LINEAR);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Safe-by-default `ConvertPolicy`

`ConvertPolicy::default()` equals **`ConvertPolicy::lossless()`** — a strict
loss-permission preset that refuses unprovable depth narrowing, alpha removal,
and range scaling, and preserves extended float gamut. Opt in explicitly to
`ConvertPolicy::codec_fit()`, `ConvertPolicy::canvas_render()`,
`ConvertPolicy::display_sdr_bt2408()`, `ConvertPolicy::permissive()`,
`ConvertPolicy::working_linear()`, or `ConvertPolicy::display_sdr(white, peak)`
when lossy conversion or HDR tone mapping is desired.
`ConvertExt::convert_to` / `PixelPlan::convert` default to
`PeakSource::Measured` (measured only when HDR tone mapping actually needs a
peak); use `*_with_peak` for explicit `PeakSource::Declared` / `Fixed`.

## Streaming strips & windows (0.6)

Owned and borrowed packed and planar carriers share `.strips(rows)` and
`.windows(config)` via `zenpixels::StripSource`, `RewindStripSource`, and
`IntoStripSource`. `StripSource::windowed` and `StripSource::map_err` provide
clipped halo windows and zero-boilerplate error mapping directly on custom
producers, while `ConvertPlan` and `ConvertExt` stream bounded 16-row strips
into any `PixelSink` without full-frame intermediate allocations.

## Streaming rows (`RowPlan`)

```rust
use zenpixels_convert::{ConvertPolicy, PixelFormat, PixelBuf, RowPlan};

let src = PixelBuf::from_typed(vec![64u8, 128, 192, 255, 0, 0], 2, 1, PixelFormat::RGB8_SRGB)?;
let mut dst = PixelBuf::new(2, 1, PixelFormat::RGBF32_LINEAR)?;
let plan = RowPlan::build(src.format(), dst.format(), &ConvertPolicy::lossless(), None)?;
for y in 0..src.height() {
    plan.convert_row_at(y, src.row(y), dst.row_mut(y), src.width())?;
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Opt-in SIMD (`accelerators` & `const Accelerators`)

By default, every native pair runs on a compact scalar core with 0-bit parity
against x86-64/AArch64/WASM128 SIMD kernels so libraries and Wasm builds stay
small. Enable SIMD globally (`Accelerators::WEB_SDR.install_global()`,
`Accelerators::WEB_HDR.install_global()`, or `Accelerators::ALL.install_global()`)
or per-policy via `ConvertPolicy::with_accelerators(Accelerators::WEB_HDR)`.

## Key capabilities (see [docs/guide.md](https://github.com/imazen/zenpixels/blob/main/docs/guide.md) for recipes)

- **Orientation & `ImageBuf`:** `compose_orientation` updates metadata in
  O(1); `apply_orientation*` physically applies an explicit transform;
  `bake_orientation*` / `gainmap::bake_image_orientation*` bake pending
  orientation (zero-copy when already `Identity`). Apply gain maps via
  `gainmap::apply_gain_map_with` or `gainmap::apply_gain_map_oriented` with
  explicit `gainmap::GainMapApplyConfig::from_headroom_stops` (log₂ stops) or
  `from_display_boost_linear` (linear multiplier) and an optional
  `Option<&dyn Pulse>` (pass `None` when cancellation/progress is not needed).
- **Planar YCbCr, GBR, RGB & monochrome:** `reconstruct_planar_to_buf`,
  zero-alloc `reconstruct_planar_into`, bounded-slice `reconstruct_planar_rows_into`,
  `reconstruct_planar_f32`, and forward `PlanarCapturePlan` all read source
  interpretation (`color()`, `effective_range()`, `matrix_coefficients()`,
  `effective_alpha()`) identically from `PlanarView`, supporting all 9 H.273 NCL
  matrices and siting-exact `PlanarReconstructionOptions::bilinear()`.
- **HDR & ICC/CMS:** `Bt2446A::pipeline_managed()` (or explicit typed
  `Bt2446A::with_peaks(hdr_peak, sdr_peak)`) with streaming `PeakSource::Measured`,
  plus pure-Rust `MoxCms` and `Lcms` CMS backends (`with_icc_substitution(false)`
  forces CMS execution).
- **Content compaction (`compact`):** `CompactionReport::measure(&view)` returns
  `CompactionReport` (`requires_alpha()`, `requires_chroma()`, `requires_u16_precision()`, `candidate_format()`),
  with `compact_to_buf(&view)` and fallible zero-reallocation
  `compact_in_place(&mut buf, AlphaCompaction::RetagOpaque | DropUnusedLanes)?`.
- **Encoder signaling (`OutputPlan` & `EncodeReady`):** validates destination
  signaling eagerly (`OutputSignaling::{Auto, PreserveOrigin, CicpOnly, IccOnly, CicpAndIcc, ExplicitIcc, Strip}`),
  refuses `HlgMode::Display` on `dst` under `CicpOnly`/`Auto`, and stays
  zero-copy on identity.

## Features

| Feature | Effect |
|---|---|
| `std` | Default; disable default features for `no_std + alloc` |
| `fast-transpose` | Default; runtime-dispatched SIMD orientation kernels |
| `oklab` | Default; CIE XYZ D65 Oklab conversions and OKLch soft gamut compression |
| `hdr-transfers` | Default; PQ (ST 2084) and HLG (ARIB STD-B67 + BT.2100-3 display OOTF) |
| `gainmap` | Default; ISO 21496-1 / UltraHDR gain-map extraction & reconstruction |
| `perceptual` | Default-off; Oklch, CIE Lab/Lch, Jzazbz/Jzczhz, HSL, HSV |
| `bt2446a` | Built-in ITU-R BT.2446 Method A HDR→SDR tone mapper |
| `icc-db` | Committed LZ4-compressed CICP→ICC profile bundle |
| `cms-moxcms`, `cms-lcms` | Pure-Rust `MoxCms` and `Lcms` ICC CMS backends |
| `fast` | Default-off (binaries only); defaults plans to `Accelerators::ROW_PIPELINE` (all row-pipeline SIMD without gainmap bloat) |
| `avx512` | Opt-in AVX-512F F16C & vector tiers |
| `precise-portable` | Portable bit-exact FMA on strict WASM engines |
| `rgb-08` (`rgb`), `imgref-1` (`imgref`) | Forwards versioned `rgb` 0.8 (`PixelElement`) and `imgref` 1.x interop from `zenpixels` |
| `allocator-api` | Forwards opt-in Rust 1.100+ `core::alloc::Allocator` support from `zenpixels` |

## MSRV

Rust 1.89, edition 2024. `#![forbid(unsafe_code)]`; supports `no_std + alloc`
(disable default `std` feature).

## Status

`zenpixels-convert` is at `0.6.3` (Tier 1 — Core Production, evolving 0.6 API)
covering pixel conversion, HDR tone mapping, ISO 21496-1 gain maps, planar
YCbCr/RGB reconstruction and capture, EXIF orientation, and pluggable ICC/CMS
backends over `zenpixels 0.6`.

### Production Supply Chain

Non-dev `[dependencies]` (`#![forbid(unsafe_code)]`, `no_std + alloc`):
- **Imazen-maintained (9 default + 1 optional):** `zenpixels`, `linear-srgb`, `garb`, `archmage`, `magetypes`, `magemath`, `enough`, `how-far`, `whereat`, and optional `lcms` (`cms-lcms`).
- **Audited external (default):** `bytemuck` (POD casting & fallible heap allocs), `libm` (Rust-lang `no_std` math), `once_cell` (`default-features = false, features = ["race", "alloc"]` — used for lock-free `no_std` `OnceBox` caches where `std::sync::OnceLock` is unavailable), plus transitive `num-traits`, `safe_unaligned_simd`, and compile-time proc-macro crates (`archmage-macros`, `bytemuck_derive`, `syn`, `quote`, `proc-macro2`, `unicode-ident`).
- **Optional feature deps (default-off):** `lz4_flex` (`icc-db`, safe LZ4 decode/encode), `moxcms` + `pxfm` (`cms-moxcms`, BSD-3-Clause OR Apache-2.0), `rgb` (`rgb-08`), `imgref` (`imgref-1`).

## License & Support
**Imazen-Supported:** Tier 1 — Core Production · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

Apache-2.0 OR MIT

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · **zenpixels-convert** · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zenpsy-api] · [zenpsy-testkit] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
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
[zenpsy-api]: https://github.com/imazen/zenpsy/blob/main/zenpsy-api/README.md
[zenpsy-testkit]: https://github.com/imazen/zenpsy/blob/main/zenpsy-testkit/README.md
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
