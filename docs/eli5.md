# Plain-English Mental Model (ELI5)

New to the `zenpixels` 0.6 stack? This page explains how **`garb`**,
**`linear-srgb`**, **`zenpixels`**, and **`zenpixels-convert`** fit together,
what every type actually means, and the real-world gotchas to avoid on day one.

- Want an interactive visual diagram & inspector? Open the **[Data Structures Atlas](types.html)** or read the [Type Atlas drilldown](types-and-relationships.md).
- Looking for copy-paste storage basics? Start with the [pixel types guide](guide.md).
- Want interactive charts? Try [transfer functions & codegen](transfers.html),
  [primaries, HDR & CICP/ICC](color-hdr.html), or the
  [conversion kernel browser](kernels.html).
- Tuning throughput vs. binary size and compile time? See
  [balancing speed and light compilation](speed-and-size.md).

## 1. Which crate should I reach for?

| If you want to… | Use | Why |
|---|---|---|
| Swap, expand, or strip raw `u8` channels (`RGBA↔BGRA`, `RGB→RGBA`, strided rows) with zero color math | **`garb`** (`garb::bytes`) | Tiny, `no_std`, zero-panic `Result<(), SizeError>`, pure byte layout |
| Apply a transfer curve (`sRGB`, gamma, `PQ`, `HLG`, `BT.709`) to `f32`/`u8`/`u16` slices | **`linear-srgb`** (`linear_srgb::default`) | Pure transfer math, SIMD slices (`*_slice` / `*_slice_into`), no buffer types |
| Carry images, row stride, and color meaning (`PixelBuf`, `PixelView`, `PlanarBuf`, `PixelFormat`, `ColorOrigin`) | **`zenpixels`** | Lightweight interchange types (`no_std + alloc`, `#![forbid(unsafe_code)]`) for codecs and image pipelines |
| Convert images, rows, planar YCbCr, gain maps, orientation, HDR, or ICC profiles | **`zenpixels-convert`** | Full planner + executor (curated re-exports of the `zenpixels` 0.6 core surface at crate root) |

## 2. Start with the everyday names

A `PixelBuf` owns packed image pixels. A `PixelView` borrows them, including a
strided crop. A `PlanarView` borrows separate Y/Cb/Cr or R/G/B planes. A
`RasterView` handles either primary shape; an `ImageView` adds auxiliary groups.
You can use these names without writing generic parameters.

Under these aliases are two distinct responsibilities:

- **Grid is memory:** `Grid<B, L>` knows dimensions, stride, backing storage and
  element layout. It carries no color meaning. `Slab` owns allocation words.
- **Raster is interpretation:** `Raster<B, S, G>` attaches a current signal,
  metadata, and optional registered auxiliary groups. A raw depth grid stays raw;
  it does not need an invented grayscale color space.

`B` selects borrowed, owned or banded storage; `S` selects packed or planar
interpretation; `G` selects no groups or image groups. Most callers keep those
choices behind the everyday aliases. `SampleLayout` describes physical samples;
`ColorSpace` says what their values mean; `PixelFormat` pairs them. `ColorOrigin`
records the original file declarations and never overrides current color meaning.
Relabeling changes metadata; conversion changes sample values.

The layout dial can be dynamic (`SampleLayout`) or checked once (`Typed<P>`);
use the short `TypedGridView<P>` alias and `.try_typed_grid::<P>()` in kernels.
A typed **Grid** view is Copy and exactly four machine words (32 bytes on a
64-bit target); `row(y)` returns `&[P]` without repeating layout checks. A typed
Raster still carries its color/metadata, so it is not the same 32-byte object.

`ImageBuf` attaches `GroupRole::GainMap`, `Depth`, `Matte`, or `Data` to separate
rasters with explicit spatial registration. Borrowed planar descriptors stay
inline for 1–3 planes; owned planar descriptors use heap storage. Borrowing
`ImageBuf::as_view()` borrows pixels while allocating group descriptors;
`try_as_view()` reports reservation failure instead of panicking. Pixel data stays zero-copy.

### Streaming without a full-frame intermediate

A `StripSource` supplies one lending pass. `IntoStripSource` consumes a source
handle into a cursor. `OpenStripSource` borrows a replayable source to open a new
pass, which measured HDR peak selection needs. These are three different jobs;
ordinary use calls `.strips(rows)` and chains lazy adapters.

`ConvertExt` (`.convert_to`, `.convert_into`, `.to_rgba8`) and `ConvertPlan` handle packed,
planar, and gain-map images uniformly using 1-pass SIMD or bounded 16-row streaming under the hood.
`pipe_into` writes directly into caller-owned output rows. Resident factories
choose about 64 KiB of strip pixels; external producers may supply 8/16/64-row
strips and scratch grows fallibly to fit. Memory follows the largest supplied
strip and required lookahead, not an automatic frame allocation. A producer
that supplies an entire frame in one strip can therefore require frame-sized
scratch. Prefer bounded producer strips for bounded memory.

## 3. Policy → Plan → Execute

Converting pixels separates **policy** (what lossy changes are allowed) from **plan compilation** and **zero-scratch execution**:

1. **Choose a `ConvertPolicy`:**
   - `ConvertPolicy::default()` equals **`ConvertPolicy::lossless()`** — it refuses silent depth reduction, alpha loss, gamut clipping, and Narrow↔Full range rescaling.
   - Opt into lossy rules explicitly with `ConvertPolicy::permissive()`, `ConvertPolicy::working_linear()`, or `ConvertPolicy::display_sdr(white, peak)` (or chain `.with_depth(...)`, `.with_alpha(...)`, `.with_gamut(...)`, `.with_range(...)`, `.with_color_services(&services)`).
2. **Pick the entry point that matches your loop:**
   - **One-liner 8-bit sRGB:** `view.to_rgb8_if_opaque()`, `view.to_gray8_if_opaque()`, `view.to_rgba8()`, `view.to_bgra8()`.
   - **One-shot arbitrary format:** `view.convert_to(&formats::RGBF32_LINEAR, &policy)` or `src.convert_into(&mut dst, &policy)`.
   - **Reusable whole-image plan:** `ImagePlan::build(src_fmt, dst_fmt, &policy, PeakSource::Measured)` works on `PixelView`, `PixelBuf`, and `BandedBuf` via `PixelSource` / `PixelSink`.
   - **Streaming row loop (zero per-row heap allocation):** `RowPlan::build(src_fmt, dst_fmt, &policy, resolved_peak)` executes via `convert_row` / `convert_row_at` over a 1 KiB stack-allocated SoA `StripBuf`.
   - **Encoder adaptation + CICP/ICC signaling:** `OutputPlan::adapt_for_encode` / `OutputPlan::build` returns `EncodeReady<'a>` (`PixelCow::Borrowed` on identity with zero copy!) whose `cicp` and `icc` match the converted pixels atomically.
   - **Planar YCbCr ↔ Packed:** `reconstruct_planar_to_buf` / `reconstruct_planar_into` (planar → packed) and `PlanarCapturePlan` + `CaptureScratch` (packed → planar YCbCr / GBR / RGB with phase-exact chroma downsampling).

## 4. Universal scalar core vs. opt-in SIMD (`accelerators` & `const Accelerators`)

In Rust, Cargo features unify globally across the dependency tree. If every codec crate turned on every SIMD conversion table (sRGB, BT.709, Gamma 2.2, PQ, HLG, Oklab, GainMap, gamut matrices), tiny decoders and Wasm apps would pay hundreds of kilobytes of dead code and slow builds.

Instead, `zenpixels-convert` 0.6 separates **correctness** from **SIMD codegen**:

- **Zero config (default):** Every valid native pair runs on a compact, zero-heap-scratch **64-pixel L1 strip engine** (`Accelerators::SCALAR`) that produces **0-bit identical output** to the x86-64/AArch64/WASM128 SIMD kernels. Libraries never fail for missing SIMD knobs, and unused SIMD kernels dead-strip to `0 B`.
- **Opt in at your exact boundary:**
  - `Accelerators::ALL.install_global()` once in `main()` installs every compiled SIMD accelerator (including gain-map SIMD) across the process, including inside codec crates.
  - Selective startup: `Accelerators::ROW_PIPELINE.install_global()` (everything except gain-map SIMD), `Accelerators::WEB_SDR.install_global()`, or `MY_CONST_ACCEL.install_global()`.
  - Compile-time `const Accelerators` presets and builders (`SCALAR`, `LAYOUT`, `WEB_SDR`, `HDR`, `GAINMAP`, `OKLAB`, `ROW_PIPELINE`, `ALL`, `.with_*()`, `.merge_prefer_self(...)`) passed to `ConvertPolicy::with_accelerators(...)` with zero global state.
  - Top-level binary Cargo feature `fast` (never enable in library crates — it unifies globally across Cargo's dependency graph, though per-policy `.with_accelerators(Accelerators::SCALAR)` still overrides it hermetically).

```rust
use zenpixels_convert::{Accelerators, ConvertPolicy, accelerators};

// Full SIMD for apps/CLIs/servers (returns true on first install, false if already installed):
let _ = Accelerators::ALL.install_global();

// Compile-time scoped subset (dead-strips unused SIMD families):
const LAYOUT_AND_SRGB: Accelerators = Accelerators::SCALAR
    .with_byte_layout()
    .with_strip_simd()
    .with_srgb();
let scoped = ConvertPolicy::lossless().with_accelerators(LAYOUT_AND_SRGB);

// Hermetic scalar-only override for 0-bit parity tests (ignores global registry):
let scalar = ConvertPolicy::lossless().with_accelerators(Accelerators::SCALAR);
assert!(!accelerators::resolve(Some(Accelerators::SCALAR)).has_byte_layout());
# let _ = (scoped, scalar);
```

See **[Balancing speed and light compilation](speed-and-size.md)** for feature budgets and recipes by workload.

## 5. `SampleClaims` & `FloatClaims`: proven bounds without guesswork

Untrusted `f32` buffers can contain `NaN`, `±inf`, subnormals, negatives, or values above `1.0`, and `RGBA8` buffers may secretly be 100% opaque or grayscale.

`SampleClaims` bundles content invariants on buffers, views, and policies:
- `float: FloatClaims` — bitflags (`NO_NAN`, `NO_INFINITE`, `NO_SUBNORMALS`, `NON_NEGATIVE`, `POSITIVE`, `AT_MOST_ONE`, `FINITE`, `UNIT_INTERVAL`, `NORMAL_UNIT_INTERVAL`).
- `depth: Option<ExactDepth>` — proven bit-grid precision (e.g. U16 samples that actually came from 8-bit data).
- `all_opaque: bool`, `all_grayscale: bool`, `binary_alpha: bool` — unlocks lossless `AlphaPolicy::DiscardIfOpaque` and `compact_to_buf`.

```rust
use zenpixels_convert::{
    ConvertPolicy, DepthPolicy, FloatClaims, PixelBuf, PixelFormat, SampleClaims, PixelConvertExt,
    PixelScanExt, formats,
};

let mut buf = PixelBuf::new(4, 1, PixelFormat::RGBF32_LINEAR)?;
let claims = buf.measure_claims();
assert!(claims.float.contains(FloatClaims::UNIT_INTERVAL));

// Attach proven claims to the buffer or policy:
buf.assume_claims(claims);
let policy = ConvertPolicy::lossless()
    .with_depth(DepthPolicy::Round)
    .with_source_claims(claims);
let srgb = buf.convert_to(&formats::RGB8_SRGB, &policy)?;
assert_eq!(srgb.row(0), &[0; 12]);

// Any mutable borrow automatically clears cached claims so stale proofs never lie:
let _mut_view = buf.as_view_mut();
assert_eq!(buf.attached_claims(), SampleClaims::NONE);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## 6. Real-world gotchas (Oklab, HDR, CMS, features, errors)

- **Wide-gamut Oklab is CIE XYZ D65-anchored (zero BT.709 clipping):**
  `PixelFormat::OKLAB_F32` represents perceptual color in CIE XYZ D65. Converting Display P3 or BT.2020 → `formats::OKLAB_F32` → Display P3 uses that gamut's own `RGB ↔ LMS` matrix directly — bit-exact roundtrip with zero BT.709 clipping:

  ```rust
  use zenpixels_convert::{
      ConvertPolicy, DepthPolicy, PixelBuf, PixelFormat, Primaries, PixelConvertExt, formats,
  };

  let p3_srgb = PixelFormat::RGB8_SRGB.with_primaries(Primaries::DisplayP3)?;
  let src = PixelBuf::from_typed(vec![0u8, 255, 128], 1, 1, p3_srgb.clone())?;
  let policy = ConvertPolicy::lossless().with_depth(DepthPolicy::Round);

  let oklab = src.convert_to(&formats::OKLAB_F32, &policy)?;
  let back = oklab.convert_to(&p3_srgb, &policy)?;
  assert_eq!(back.row(0), &[0, 255, 128]);
  # Ok::<(), Box<dyn std::error::Error>>(())
  ```

- **Flat single-crate re-export:** `zenpixels-convert` re-exports the curated `zenpixels` 0.6 core surface flat at its crate root — you can import `PixelBuf`, `PixelFormat`, `Nits`, `DiffuseWhite`, `HlgRendering`, `ConvertPolicy`, `ConvertPlan`, `PixelPlan`, `RowPlan`, and `ColorServices` straight from `zenpixels_convert`.
- **HDR→SDR needs `features = ["bt2446a"]` (or a custom `ToneMapper`) and explicit peaks:**
  - Under default features, enabling `tone_map_hdr_to_sdr` on PQ/HLG → SDR returns `ConvertError::HdrFeatureRequired` until you enable `bt2446a` or attach a custom `ToneMapper` (via `policy.with_tone_mapper(...)` or `ColorServices`).
  - `PixelPlan::build` accepts `PeakSource::{Measured, Declared, Fixed(Nits)}` because it can inspect whole images; `RowPlan::build` sees rows one at a time and therefore takes a pre-resolved `Option<Nits>`.
  - `Transfer::Hlg(HlgMode::Scene)` vs `Transfer::Hlg(HlgMode::Display(HlgRendering))`: scene-referred HLG requires explicit `HlgRendering` (e.g. `HlgRendering::REFERENCE_1000_NIT`) before converting to display-referred SDR/PQ, or planning fails with `ConvertError::HlgRenderingRequired`.
- **CMS backends are always explicit (`ColorServices` / `with_cms`):**
  - Enabling `cms-moxcms` or `cms-lcms` never silently routes pixels through a CMS. Configure `ColorServices::with_cms_binding(MoxCms::binding())` (or `Lcms::binding()` when you need `AbsoluteColorimetric` or ICC v4 float MPE) and apply `.with_color_services(&services)` on `ConvertPolicy`.
  - Without a CMS (and when an arbitrary ICC profile doesn't match a safe matrix+TRC substitution), conversion fails explicitly with `ConvertError::CmsRequired`.
- **Features & `ConvertError::FeatureRequired`:**
  - Default-on in `zenpixels-convert`: `std`, `fast-transpose`, `oklab`, `hdr-transfers`, `gainmap`.
  - Default-off: `perceptual` (`Oklch`, `CieLab`, `CieLch`, `Jzazbz`, `Jzczhz`, `Hsl`, `Hsv`), `bt2446a`, `icc-db`, `cms-moxcms`, `cms-lcms`, `rgb`, `imgref`, `avx512`, `precise-portable`, `fast`.
  - Planar carriers (`PlanarBuf`, `PlanarView`, `reconstruct_planar_*`, `PlanarCapturePlan`) are **always compiled in** (no `planar` feature needed in 0.6).
  - `ConvertError::FeatureRequired(name)` fires when a conversion route needs an optional feature (`"oklab"`, `"hdr-transfers"`, `"perceptual"`).
- **Located errors:** Carrier and conversion errors are wrapped in `whereat::At<E>`, so `{err:?}` prints the exact raising source location alongside the variant.

[Data Structures Atlas](types.html) ·
[Type drilldown](types-and-relationships.md) ·
[Pixel types guide](guide.md) ·
[Transfer functions](transfers.html) ·
[Primaries, HDR & CICP/ICC](color-hdr.html) ·
[Kernel browser](kernels.html) ·
[Speed & light builds](speed-and-size.md) ·
[Explore one pixel](explorer.html) ·
[Quick starts](index.html)
