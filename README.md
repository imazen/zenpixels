# <img src="https://raw.githubusercontent.com/imazen/zenpixels/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zenpixels

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenpixels/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenpixels/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/zenpixels?style=flat-square)](https://crates.io/crates/zenpixels)
[![docs.rs](https://img.shields.io/docsrs/zenpixels/latest?style=flat-square)](https://docs.rs/zenpixels/latest/zenpixels/)
[![deps.rs](https://deps.rs/crate/zenpixels/latest/status.svg?style=flat-square)](https://deps.rs/crate/zenpixels)
[![MSRV](https://img.shields.io/badge/MSRV-1.85-52525b?style=flat-square)](https://github.com/imazen/zenpixels/blob/main/Cargo.toml)
[![crates.io dependents](https://img.shields.io/crates/dependents/zenpixels?style=flat-square)](https://crates.io/crates/zenpixels/reverse_dependencies)
[![crates.io downloads](https://img.shields.io/crates/d/zenpixels?style=flat-square)](https://crates.io/crates/zenpixels)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zenpixels-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zenpixels-light.svg">
    <img alt="Imazen-Supported zenpixels spec plate" src="https://www.imazen.io/badges/zenpixels.svg">
  </picture>
</a>

`zenpixels` is a zero-cost, comprehensive, color-accurate, HDR-first pixel
interchange and conversion library (`zenpixels` + `zenpixels-convert`) designed
to support every image and video format across the Zen ecosystem — **JPEG,
JPEG XL (JXL), JPEG XS, AVIF, AV1, WebP, HEIC/HEIF, PNG, GIF, TIFF, Ultra HDR (ISO
21496-1 gain maps), OpenEXR, Camera RAW/DNG, JPEG 2000, PDF, SVG, BMP, QOI,
TGA, PNM/PAM/PFM, Farbfeld, Radiance HDR, CCITT Fax, and IMI** — keeping
samples, dimensions, stride, subsampling, bit packing, orientation, and color
meaning together under `#![forbid(unsafe_code)]` and `no_std + alloc` (disable
default `std` feature).

- **Start by struct/enum name?** Browse the [Type Atlas & Visual Drilldown](https://github.com/imazen/zenpixels/blob/main/docs/types-and-relationships.md) (`PixelFormat`, `PixelBuf`, `PixelView`, `PlanarBuf`, `ConvertPolicy`, …).
- **New to `zenpixels`?** Read the task-oriented [User Guide & Cookbook](https://github.com/imazen/zenpixels/blob/main/docs/guide.md).
- **Upgrading from 0.2 / 0.4?** See [docs/migration-0.2-to-0.5.md](https://github.com/imazen/zenpixels/blob/main/docs/migration-0.2-to-0.5.md).
- **Need color conversion, HDR, orientation, or planar reconstruction?** See [zenpixels-convert/README.md](https://github.com/imazen/zenpixels/blob/main/zenpixels-convert/README.md).

## Which Type & Entry Point Should I Use?

| Caller task | Carrier and entry point |
|---|---|
| Ordinary packed color pixels (1-band or N-band) | `PixelBuf` / `PixelView` → `ConvertExt` / `PixelPlan` in `zenpixels-convert` |
| Typed numerical kernel, without color metadata | `TypedGridView<T>`; `try_typed_grid` once at the boundary, then `row(y)` / `try_as_imgref` |
| Mixed packed-or-planar primary carrier | `ImageSignal` / `ImageSignalView` → `ConvertExt` / `ConvertPlan::convert_signal` |
| Subsampled YCbCr or planar RGB | `PlanarView` / `PlanarBuf` → `ConvertExt` (`.convert_to` / `.to_rgba8`) or `PlanarConvertExt` |
| GainMap, Depth, Matte or Data groups | `ImageBuf` / `ImageView` / `GainMapImage`; `ConvertPlan::convert_image_with_gain_map` / `apply_gain_map_with` for gain maps, `view.groups()` + `try_typed_grid` for raw Depth/Data |

`PixelPlan` accepts packed `PixelSource`; `ConvertExt` and `ConvertPlan` accept
packed, planar, `ImageSignal`, and `Image` carriers uniformly. Selecting
`primary()` never silently applies a gain map. `ImageBuf::as_view()` is O(1),
infallible, and zero-allocation.

## The 5 Concrete Carrier Families

| Family | Role |
|---|---|
| `PixelFormat` | Pairs physical `SampleLayout` + algebraic `ColorSpace` (RGB, Gray, Oklab, XYZ, Perceptual, CMYK, ICC, Untagged). Use `PixelFormat::RGB8_SRGB` for owned specs and `&formats::RGB8_SRGB` for `'static` borrowed views. |
| `PixelBuf` / `PixelView<'a>` / `PixelViewMut<'a>` | Owned and zero-copy borrowed strided packed buffers (adopt `Vec<T>`, `Arc<[u8]>`, `Box<[T]>`, custom FFI storage, or 16 MiB bands via `PixelBuf::new_banded`), carrying `Orientation`, `HdrMetadata`, `ColorOrigin`, and `SampleClaims`. |
| `PlaneBuf` / `PlaneView<'a>` / `PlanarBuf` / `PlanarView<'a>` | Single-plane and multi-plane YCbCr/RGB/alpha/depth carriers (`56 B` `PlanarLayout`, `1..=3` stack-inline planes with 0 alloc, `4..=255` heap-spilled, single-slab `BufferPool::checkout_planar_with`, and `carve_from_bytes`). |
| `ImageSignal` / `ImageBuf` / `GainMapImage` | Polymorphic packed-or-planar signals and multi-layer images carrying ISO 21496-1 gain maps, depth, matte, or data planes with O(1) zero-alloc `.as_view()`. |
| `TypedGridView<'a, T>` / `TypedGridBuf<T>` | 32-byte `Copy` typed 2D grid for SIMD & numerical kernels checking `align_of::<T>()` so `RowAlign::Cache64` 3-channel RGB views succeed for 100% of widths. |

See the [0.6 guide](https://github.com/imazen/zenpixels/blob/main/docs/guide.md) for full carrier and streaming recipes.

## Quick start

```rust
use zenpixels::{PixelBuf, PixelFormat, PixelRect, PixelView, formats};

// Wrap typed pixel data and take a zero-copy crop:
let decoded = vec![255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
let image = PixelBuf::from_typed(decoded, 2, 2, PixelFormat::RGB8_SRGB)?;
let right_col = image.crop_view(PixelRect::new(1, 0, 1, 2))?;

assert_eq!((right_col.width(), right_col.height()), (1, 2));
assert_eq!(right_col.as_strided().unwrap().1, image.as_strided().unwrap().1); // Parent stride: 6 bytes.
assert_eq!(right_col.row(0), &[0, 255, 0]);                 // Only the cropped pixel.

// Borrow raw bytes with zero heap allocation using a static preset:
let raw = [10u8, 20, 30, 40, 50, 60];
let view = PixelView::from_bytes(&raw, 2, 1, &formats::RGB8_SRGB)?;
assert_eq!(view.row(0), &[10, 20, 30, 40, 50, 60]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

> **Quick tips:**
> - `PixelBuf::from_typed` checks the Rust element type against `format.layout()` (annotate literals like `vec![255u8, ...]`, or use `PixelBuf::from_bytes` for raw byte buffers).
> - Carrier/pipeline errors return `whereat::At<E>` — inspect the inner enum with `*err.error()` (or `err.decompose()` / `err.map_error(...)`). Const-capable layout/storage/code/CICP-projection primitives return bare `E`.
> - Need your buffer back on error? Use `from_bytes_recover`, `from_typed_recover`, `from_parts_recover`, or `from_external*` (`Err((err, original))`).

## Crates in this repository

```toml
# Storage, views, color spaces, CICP, HDR metadata, planes (lightweight — OK to expose in public APIs)
zenpixels = "0.6.0"

# Conversion, HDR tone mapping, CMS, gain maps, planar reconstruction, orientation (curated re-exports of zenpixels core types)
zenpixels-convert = "0.6.0"

# Shared traits for still-image quality metrics (SSIMULACRA2, Butteraugli, PSNR, Zensim, custom scorers)
zenpsy-api = "0.1.0"

# Conformance test suite for crates implementing zenpsy-api (dev-dependency)
zenpsy-testkit = "0.1.0"
```

See [`zenpsy-api/README.md`](https://github.com/imazen/zenpixels/blob/main/zenpsy-api/README.md) and [`zenpsy-testkit/README.md`](https://github.com/imazen/zenpixels/blob/main/zenpsy-testkit/README.md) for quick-start guides and conformance testing.

## What else is included?

See [docs/guide.md](https://github.com/imazen/zenpixels/blob/main/docs/guide.md) for copy-pasteable recipes covering every area:

- **External zero-copy ownership, cropping & fallible tightening:** `PixelBuf::from_external` / `from_external_mut` (`Arc<[u8]>`, `Box<[T]>`, FFI), opt-in Rust 1.100+ `allocator-api` (`Vec<T, A>`, `Box<[T], A>`, `*_in`), O(1) zero-copy `PixelBuf::into_crop`, symmetric `crop_view` / `crop_view_mut` / `sub_rows` / `sub_rows_mut` across carriers, fallible copy-on-write `try_cow_view_mut` / `into_tight_rows`, `into_vec_zero_copy`, and explicit metadata relabeling (`relabel_color`, `relabel_format`, `reinterpret_bytes`).
- **Sound `AlphaMode::Opaque` & fast fill-then-retag:** `PixelBuf::new` (black + max alpha), `new_signal_white`, and `new_raw_zeroed` (refuses unverified `Opaque`) paired with `into_opaque_verified` / `into_opaque_filled` / `assume_opaque`.
- **Planar, banded & dual-layer HDR:** `PlanarBuf` / `PlanarView` / `PlaneBuf` / `PlaneView` (4-arg `PlaneView::from_samples(samples, width, height, format)`, strided `from_samples_strided(..., SampleStride(n), format)`, typed 1-byte `MatrixCoefficients`, `CodePlane` bit-packed inspection), `StripSource::{windowed, map_err}`, banded gigapixel storage (`PixelBuf::new_banded`), and `ImageBuf` / `GainMapImage` for ISO 21496-1 / UltraHDR gain maps.
- **Lossless CICP & ICC.1 `cicpType`:** all H.273 codes plus 44-byte signed `s15Fixed16` custom primaries (`CicpTag`, `CustomPrimaries::ACES_AP0` / `ACES_CG` / `PROPHOTO_RGB`, Annex 1 D50 matrices) and ISO 15076-1 structural ICC validation (`validate_icc_structure`).
- **Orientation on every carrier:** O(1) `with_orientation` / `compose_orientation` / `display_dimensions()`.

## Conversion

```rust
use zenpixels_convert::{ConvertExt, PixelBuf, PixelFormat};

let src = PixelBuf::from_typed(vec![128u8, 128, 128], 1, 1, PixelFormat::RGB8_SRGB)?;
let rgba = src.to_rgba8()?;
assert_eq!(rgba.row(0), &[128, 128, 128, 255]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

For custom destinations, linear-light working spaces, HDR tone mapping, planar
reconstruction, or ICC profiles, use `ConvertExt::convert_to`, `ConvertPlan`,
`PixelPlan`, `RowPlan`, or `OutputPlan` — see
[docs/guide.md](https://github.com/imazen/zenpixels/blob/main/docs/guide.md) and
[zenpixels-convert/README.md](https://github.com/imazen/zenpixels/blob/main/zenpixels-convert/README.md).

## Features (`zenpixels`)

| Feature | Effect |
|---|---|
| `std` | Default; disable default features for `no_std + alloc` |
| `icc` | Default; paired-fingerprint ICC recognition with intent-scoped substitution |
| `rgb-08` (`rgb`) | `PixelElement` / `TypedElement` impls for `rgb` 0.8 (`rgb` aliases `rgb-08` in 0.6; future `rgb-09` can coexist additively) |
| `imgref-1` (`imgref`) | Zero-copy `imgref` 1.x interchange (`imgref` aliases `imgref-1` + `rgb` in 0.6; sealed input traits) |
| `image-025` | Zero-copy `image` 0.25 interop with CICP color-space propagation via sealed `interop::*` traits (future `image-026` coexists additively); requires Rust 1.88 |
| `hash` | Portable endian/stride-independent XXH3-64 pixel hashing via `zenhash` (`#![forbid(unsafe_code)]`, runtime SIMD; requires Rust 1.89) |
| `allocator-api` | Opt-in Rust 1.100+ `core::alloc::Allocator` support (`Vec<T, A>`, `Box<[T], A>`, `*_in` constructors) |

## MSRV

`zenpixels` requires Rust 1.85 (`image-025`: 1.88; `hash`: 1.89; `allocator-api`: 1.100+).
`zenpixels-convert` requires Rust 1.89. `zenpsy-api` and `zenpsy-testkit`
require Rust 1.88. All crates use edition 2024.

## License & Support
**Imazen-Supported:** Tier 1 — Core Production · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

Apache-2.0 OR MIT

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · **zenpixels** · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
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
[zenpixels-convert]: https://github.com/imazen/zenpixels/blob/main/zenpixels-convert/README.md
[zenpsy-api]: https://github.com/imazen/zenpixels/blob/main/zenpsy-api/README.md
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
