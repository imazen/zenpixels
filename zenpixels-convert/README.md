# zenpixels-convert [![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenpixels/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenpixels/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/zenpixels-convert?style=flat-square)](https://crates.io/crates/zenpixels-convert) [![lib.rs](https://img.shields.io/crates/v/zenpixels-convert?style=flat-square&label=lib.rs&color=blue)](https://lib.rs/crates/zenpixels-convert) [![docs.rs](https://img.shields.io/docsrs/zenpixels-convert?style=flat-square)](https://docs.rs/zenpixels-convert) [![MSRV](https://img.shields.io/badge/MSRV-1.89-blue?style=flat-square)](https://doc.rust-lang.org/cargo/reference/manifest.html#the-rust-version-field) [![license](https://img.shields.io/crates/l/zenpixels-convert?style=flat-square)](#license)

Transfer-function-aware pixel conversion, HDR tone mapping, gamut compression,
ICC/CMS routing, gain-map reconstruction, EXIF orientation, planar YCbCr/RGB/monochrome
reconstruction, and codec format negotiation for [`zenpixels`](https://github.com/imazen/zenpixels).
Re-exports `zenpixels::*` at the crate root with zero module name collisions.

Start with the [Type Atlas & Visual Drilldown](../docs/types-and-relationships.md),
[docs/guide.md](../docs/guide.md), or [docs/migration-0.2-to-0.5.md](../docs/migration-0.2-to-0.5.md).

## Which Type & Entry Point Should I Use?

| Caller task | Carrier and entry point |
|---|---|
| Ordinary packed color pixels | `PixelBuf` / `PixelView` → `ImagePlan` / `PixelConvertExt` in zenpixels-convert |
| Typed numerical kernel, without color metadata | `TypedGridView<P>`; `try_typed_grid` once at the boundary, then `as_imgref` / `row(y)` |
| Mixed packed-or-planar primary carrier | `RasterBuf` / `RasterView`; narrow with `into_pixel_view`, or `lazy_reconstruct` before packed conversion |
| Subsampled YCbCr or planar RGB | `PlanarView` → `reconstruct_planar_*` / `PlanarConvertExt`, or `.strips(n).lazy_reconstruct(...)` |
| GainMap, Depth, Matte or Data groups | `ImageBuf` / `ImageView`; `view.lazy_hdr(...)` / `apply_gain_map_with` for gain maps, `view.groups()` + `try_typed_grid` for raw Depth/Data |

`ImagePlan` accepts packed `PixelSource`, not a multi-group `ImageBuf` or an
arbitrary planar `RasterBuf`. Selecting `primary()` does not apply a gain map.
Borrow `ImageBuf` once outside loops: `as_view()` may allocate group descriptors;
`try_as_view()` reports descriptor allocation failure. Both borrow the pixels.

## Eager vs Lazy Contract

`ImagePlan::convert` measures HDR peak automatically when the route needs it.
`lazy_convert(..., None)` means no resolved peak was supplied; it does not request
measurement. A one-pass source must supply the required resolved `Option<Nits>`.
`lazy_convert_with_peak` requires both `IntoStripSource` and `OpenStripSource`.
It opens a bounded 32-row cursor to inspect metadata, reads a measured pass only
when needed, then opens a fresh consuming cursor for output. Reopening starts at
the beginning, even after a resident cursor was partially consumed.

`LazyConvert::pipe_into` fuses the final conversion into destination rows using
its conversion policy. `LazyReconstruct::pipe_into` and `LazyGainMap::pipe_into`
use `ConvertPolicy::lossless()`: the destination must match the emitted
`PixelFormat` and `HdrMetadata`. Chain `.lazy_convert(...)` to change channels or
metadata, or use `.collect_buf(None)` to allocate a matching output.

| Stage | Pixel storage / copying |
|---|---|
| Packed identity `LazyConvert::next_strip` | Borrows original rows and pitch with finalized metadata |
| Nonidentity `LazyConvert::next_strip` | Reuses an output scratch strip |
| `LazyConvert::pipe_into` | Avoids that final output scratch; upstream scratch remains |
| One-pass `Windowed` / planar reconstruction / gain-map application | Owns retained input chunks / reuses bounded window or output scratch; no full-frame intermediate required |

Planar reconstruction emits up to 16 core rows at once. Nearest-neighbor and
vertically full-resolution planes use no vertical halo; vertically subsampled
bilinear input retains clipped chroma context at real edges.

## Which API should I pick?

| Need | API |
|---|---|
| Unified one-shot conversion (`PixelBuf` / `PixelView` / `BandedBuf`) | `ImagePlan::convert(&src, dst, &policy)`, `ImagePlan::convert_into(&src, &mut dst, &policy)`, or method syntax via `PixelConvertExt` (`src.convert_to(...)`, `src.convert_into(&mut dst, ...)`, `src.to_rgba8()`, `src.to_rgb8_if_opaque()`) — add `_with_peak` for explicit `PeakSource` |
| Evidence for a conversion or diagnostics | Use `verify_claims(required)` to check a claim, `check_samples(bounds)` / `check_nominal_samples()` to locate an invalid pixel, or `measure_and_attach_claims()` to refresh the attached evidence. These methods come from `PixelScanExt`. See the [runnable examples](../docs/guide.md#validate-and-measure-an-image). |
| Quick 8-bit sRGB output | `ImagePlan::to_rgb8_if_opaque(&src)`, `ImagePlan::to_gray8_if_opaque(&src)` (refuse unproven alpha discard), `ImagePlan::to_rgba8(&src)`, `ImagePlan::to_bgra8(&src)` (also available through `PixelConvertExt`) |
| Reusable whole-image plan (`PixelBuf` / `PixelView` / `BandedBuf`) | `ImagePlan::build(src, dst, &policy, peak)` → `.execute(&src)` / `.execute_into(&src, &mut dst)` |
| Streaming row loop (zero per-row heap scratch) | `RowPlan::build(src, dst, &policy, resolved_source_peak)` → `.convert_row(src_row, dst_row, width_pixels)` (or `.convert_row_at(row_index, ...)` for ordered dithering) |
| Planar YCbCr / GBR / RGB / monochrome reconstruction | `planar.reconstruct_to_buf(layout, &opts)` / `planar.reconstruct_into(&mut dst, &opts)` / `planar.reconstruct_f32(&opts)` |
| ISO 21496-1 / UltraHDR gain maps (`gainmap` module) | `gainmap::apply_gain_map_with`, `gainmap::apply_gain_map_oriented`, `gainmap::extract_gain_map_only`, `gainmap::GainMapApplier`, `gainmap::GainMapRowExtractor` |
| Content compaction (alpha, chroma, U16→U8) | `CompactionReport::measure(&view)`, `compact_to_buf(&view)`, `compact_in_place(&mut buf, mode)?` |
| Encoder negotiation + CICP/ICC signaling | `OutputPlan::adapt_for_encode(view, origin, &[PixelFormat], &policy, peak, signaling)` or reusable `OutputPlan::build(...)` |

## Quick start

```rust
use zenpixels_convert::{ConvertPolicy, PixelBuf, PixelConvertExt, PixelFormat, formats};

let src = PixelBuf::from_typed(
    vec![255u8, 0, 0, 0, 255, 0], 2, 1, PixelFormat::RGB8_SRGB,
)?;

// 1. One-call 8-bit sRGB conversion (works uniformly on PixelBuf, PixelView, and BandedBuf):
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
`ConvertPolicy::permissive()`, `ConvertPolicy::working_linear()`, or
`ConvertPolicy::display_sdr(white, peak)` when lossy conversion is desired.
`ImagePlan::convert` / `PixelConvertExt::convert_to` / `convert_into` default to
`PeakSource::Measured` (measured only when HDR tone mapping actually needs a peak);
use `*_with_peak` for explicit `PeakSource::Declared` / `Fixed`.

## Lazy strips (0.6)

Owned and borrowed packed/planar/banded carriers share `.strips(rows)` and
`.windows(config)`; native views also implement consuming and replay factories.

`LazyConvertExt` adds `windowed`, `lazy_reconstruct`, `lazy_gain_map`, `lazy_convert`, and
`lazy_convert_with_peak`; `LazyImageExt::lazy_hdr` reads the attached gain-map group.
`pipe_into` converts directly into a `PixelSink`; `collect_buf` and `collect_banded`
allocate only the requested final owner. Replay uses `OpenStripSource::open_strips`
and consuming `IntoStripSource` cursors, without cloning pixel buffers.

Packed identity conversion preserves the original row pointers. Bilinear planar
reconstruction retains real-edge context across odd-origin strips. One-pass
producers may supply arbitrary strip heights; scratch grows fallibly to the largest strip. Resident replay factories choose strips near 64 KiB.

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
against x86-64/AArch64 SIMD kernels so libraries and Wasm builds stay small.
Enable SIMD globally (`Accelerators::WEB_SDR.install_global()`, `Accelerators::WEB_HDR.install_global()`, or `Accelerators::ALL.install_global()`) or
per-policy via `ConvertPolicy::with_accelerators(Accelerators::WEB_HDR)`.

## Key capabilities (see [docs/guide.md](../docs/guide.md) for recipes)

- **Orientation & `ImageBuf`:** `compose_orientation` updates metadata in
  O(1); `apply_orientation*` physically applies an explicit transform;
  `bake_orientation*` / `gainmap::bake_image_orientation*` bake pending
  orientation (zero-copy when already `Identity`). Apply gain maps via
  `gainmap::apply_gain_map_with` or `gainmap::apply_gain_map_oriented` with
  explicit `gainmap::GainMapApplyConfig::from_headroom_stops` (log₂ stops) or
  `from_display_boost_linear` (linear multiplier) and an optional
  `Option<&dyn Pulse>` (pass `None` when cancellation/progress is not needed).
- **Planar YCbCr, GBR, RGB & monochrome:** `reconstruct_planar_to_buf`,
  zero-alloc `reconstruct_planar_into`, and `reconstruct_planar_f32` all read
  source interpretation (`color()`, `effective_range()`, `matrix_coefficients()`,
  `effective_alpha()`) identically from `PlanarView`, supporting all 9 H.273 NCL
  matrices and siting-exact `PlanarReconstructionOptions::bilinear()`.
- **HDR & ICC/CMS:** `Bt2446A::pipeline_managed()` (or explicit typed
  `Bt2446A::with_peaks(hdr_peak, sdr_peak)`) with streaming `PeakSource::Measured`,
  plus pure-Rust `MoxCms` and `Lcms` CMS backends (`with_icc_substitution(false)`
  forces CMS execution).
- **Content compaction (`compact`):** `CompactionReport::measure(&view)` returns
  `CompactionReport { requires_alpha, requires_chroma, requires_u16_precision }`,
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
| `rgb`, `imgref` | Core `PixelType` and `imgref` interop |

## MSRV

Rust 1.89, edition 2024. `#![forbid(unsafe_code)]`; supports `no_std + alloc`
(disable default `std` feature).

## License

Apache-2.0 OR MIT

## Image tech I maintain

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [heic] · [zentiff] · [zenpdf] · [zensvg] · [zenjp2] · [zenraw] · [ultrahdr] |
| Codec internals | [zenrav1e] · [rav1d-safe] · [zenravif] · [zenavif-parse] · [zenavif-serialize] |
| Compression | [zenflate] · [zenzop] · [zenzstd] |
| Processing | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] |
| Pixels & color | [zenpixels] · **zenpixels-convert** · [linear-srgb] · [garb] · [zenyuv] |
| Pipeline & framework | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zentract] |
| Metrics | [zensim] · [fast-ssim2] · [butteraugli] · [zenmetrics] · [resamplescope-rs] |
| Pickers & ML | [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] |
| Test corpora | [codec-corpus] · [imazen-26] |
| Products | [Imageflow] image engine ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) |

<sub>¹ pure-Rust, `#![forbid(unsafe_code)]` codecs, as of 2026</sub>

### General Rust awesomeness

[zenbench] · [archmage] · [magetypes] · [enough] · [whereat] · [cargo-copter] · [zenutils]

[Open source](https://www.imazen.io/open-source) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[heic]: https://github.com/imazen/heic
[zentiff]: https://github.com/imazen/zenextras
[zenpdf]: https://github.com/imazen/zenextras
[zensvg]: https://github.com/imazen/zenextras
[zenjp2]: https://github.com/imazen/zenextras
[zenraw]: https://github.com/imazen/zenraw
[ultrahdr]: https://github.com/imazen/ultrahdr
[zenrav1e]: https://github.com/imazen/zenrav1e
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenravif]: https://github.com/imazen/cavif-rs
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenflate]: https://github.com/imazen/zenflate
[zenzop]: https://github.com/imazen/zenzop
[zenzstd]: https://github.com/imazen/zenzstd
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zentract]: https://github.com/imazen/zentract
[zensim]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenmetrics]: https://github.com/imazen/zenmetrics
[resamplescope-rs]: https://github.com/imazen/resamplescope-rs
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[codec-corpus]: https://github.com/imazen/codec-corpus
[imazen-26]: https://github.com/imazen/imazen-26
[zenbench]: https://github.com/imazen/zenbench
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[whereat]: https://github.com/lilith/whereat
[cargo-copter]: https://github.com/imazen/cargo-copter
[zenutils]: https://github.com/imazen/zenutils
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
