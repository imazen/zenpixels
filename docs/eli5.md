# Plain-English Mental Model (ELI5)

New to the `zenpixels` 0.5 stack? This page explains how **`garb`**,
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
| Convert images, rows, planar YCbCr, gain maps, orientation, HDR, or ICC profiles | **`zenpixels-convert`** | Full planner + executor (re-exports `zenpixels::*` flat at the crate root) |

## 2. The 5 nouns in `zenpixels` 0.5

Think of a shipping box:

1. **`SampleLayout`** = **the box shape** (`sample: SampleType`, `order: ChannelOrder`, `packing: BitPacking` — e.g. `SampleLayout::RGB8`, `RGBAF32`, or 10-bit `U10_LSB` / `P010`). It describes bytes in memory only; it cannot authorize a color conversion by itself.
2. **`ColorSpace`** = **what the numbers mean *right now*** (`Rgb`, `Gray`, `Oklab`, `Xyz`, `Perceptual`, `Cmyk`, `Icc`, or `Untagged`). Primaries (`Primaries`), transfer curve (`Transfer`), signal range (`SignalRange`), alpha mode (`AlphaMode`), and optional diffuse-white anchor (`Option<DiffuseWhite>`) live inside the variant that actually uses them — impossible states don't exist.
3. **`PixelFormat`** = **the complete shipping label** (`layout: SampleLayout` + `color: ColorSpace`).
   - Use owned presets like `PixelFormat::RGB8_SRGB` when constructing buffers, `&formats::RGB8_SRGB` (`&'static PixelFormat`) for zero-allocation views and plans, and `Copy + const` `ParametricFormat` for static codec capability tables (no `Arc<[u8]>` ICC drop glue).
   - **Gotcha:** `buf.relabel_color(...)` or `buf.relabel_format(...)` **only replaces the sticker on the box** — it never converts a single pixel byte. To change sample values, use `zenpixels-convert`.
4. **`ColorOrigin`** = **what the original file claimed on disk** (for example a PNG or AVIF carrying both an ICC chunk and a CICP chunk). It is history for encoder provenance (`OutputSignaling::SameAsOrigin` / `Auto`) and never overrides the active `ColorSpace`.
5. **Carriers (`PixelBuf`, `PixelView`, `BandedBuf`, `PlanarBuf`, `DualLayerHdrBuf`)**:
   - `PixelBuf` owns one alignment-exact, stride-preserving 2D image allocation (or adopts zero-copy external `Arc<[u8]>` / FFI memory with fallible copy-on-write via `try_cow_view_mut()`), carrying `Orientation`, `HdrMetadata`, `ColorOrigin`, and `SampleFacts`.
   - `PixelView<'a>` / `PixelViewMut<'a>` is a zero-copy borrowed strided view or rectangular crop (`PixelRect`). **Width and height count pixels; `stride_bytes()` counts bytes.** Crops preserve the parent stride, so read active pixels with `row(y)`.
   - `BandedBuf` owns a gigapixel-safe image split into capped-size horizontal `PixelBuf` bands (`BandSizing`).
   - `PlanarBuf` / `PlanarView<'a>` carries multi-plane YCbCr / GBR / planar RGB (`PlaneFormat`, `MatrixCoefficients`, `ChromaSiting`) plus zero-copy `CodePlane` access.
   - `DualLayerHdrBuf` / `DualLayerHdrView<'a>` pairs a base rendition with an ISO 21496-1 / UltraHDR gain map and `GainMapMetadata`.

## 3. Policy → Plan → Execute

Converting pixels separates **policy** (what lossy changes are allowed) from **plan compilation** and **zero-scratch execution**:

1. **Choose a `ConvertPolicy`:**
   - `ConvertPolicy::default()` equals **`ConvertPolicy::lossless()`** — it refuses silent depth reduction, alpha loss, gamut clipping, and Narrow↔Full range rescaling.
   - Opt into lossy rules explicitly with `ConvertPolicy::permissive()`, `ConvertPolicy::working_linear()`, or `ConvertPolicy::display_sdr(white, peak)` (or chain `.with_depth(...)`, `.with_alpha(...)`, `.with_gamut(...)`, `.with_range(...)`, `.with_color_services(&services)`).
2. **Pick the entry point that matches your loop:**
   - **One-liner 8-bit sRGB:** `to_rgb8_if_opaque(&view)`, `to_gray8_if_opaque(&view)`, `to_rgba8(&view)`, `to_bgra8(&view)`.
   - **One-shot arbitrary format:** `convert_to_buf(&view, &formats::RGBF32_LINEAR, &policy)` or `convert_into(&src, &mut dst, &policy)`.
   - **Reusable whole-image plan:** `ImagePlan::build(src_fmt, dst_fmt, &policy, PeakSource::Measured)` works on `PixelView`, `PixelBuf`, and `BandedBuf` via `PixelSource` / `PixelSink`.
   - **Streaming row loop (zero per-row heap allocation):** `RowPlan::build(src_fmt, dst_fmt, &policy, resolved_peak)` executes via `convert_row` / `convert_row_at` over a 1 KiB stack-allocated SoA `StripBuf`.
   - **Encoder adaptation + CICP/ICC signaling:** `adapt_for_encode_parametric` / `OutputPlan::build` returns `EncodeReady<'a>` (`PixelCow::Borrowed` on identity with zero copy!) whose `cicp` and `icc` match the converted pixels atomically.
   - **Planar YCbCr ↔ Packed:** `reconstruct_planar_to_buf` / `reconstruct_planar_into` (planar → packed) and `PlanarCapturePlan` + `CaptureScratch` (packed → planar YCbCr / GBR / RGB with phase-exact chroma downsampling).

## 4. Universal scalar core vs. opt-in SIMD (`accelerators` & `const Accelerators`)

In Rust, Cargo features unify globally across the dependency tree. If every codec crate turned on every SIMD conversion table (sRGB, BT.709, Gamma 2.2, PQ, HLG, Oklab, GainMap, gamut matrices), tiny decoders and Wasm apps would pay hundreds of kilobytes of dead code and slow builds.

Instead, `zenpixels-convert` 0.5 separates **correctness** from **SIMD codegen**:

- **Zero config (default):** Every valid native pair runs on a compact, zero-heap-scratch **64-pixel L1 strip engine** (`Accelerators::SCALAR`) that produces **0-bit identical output** to the x86-64/AArch64/WASM128 SIMD kernels. Libraries never fail for missing SIMD knobs, and unused SIMD kernels dead-strip to `0 B`.
- **Opt in at your exact boundary:**
  - `accelerators::enable_all()` once in `main()` installs every compiled SIMD accelerator (including gain-map SIMD) across the process, including inside codec crates.
  - Selective startup: `accelerators::enable_row_pipeline()` (everything except gain-map SIMD), `accelerators::enable_web_sdr()`, or `accelerators::install(MY_CONST_ACCEL)`.
  - Compile-time `const Accelerators` presets and builders (`SCALAR`, `LAYOUT`, `WEB_SDR`, `HDR`, `GAINMAP`, `OKLAB`, `ROW_PIPELINE`, `ALL`, `.with_*()`, `.merge_prefer_self(...)`) passed to `ConvertPolicy::with_accelerators(...)` with zero global state.
  - Top-level binary Cargo feature `fast` (never enable in library crates — it unifies globally across Cargo's dependency graph, though per-policy `.with_accelerators(Accelerators::SCALAR)` still overrides it hermetically).

```rust
use zenpixels_convert::{Accelerators, ConvertPolicy, accelerators};

// Full SIMD for apps/CLIs/servers (returns true on first install, false if already installed):
let _ = accelerators::enable_all();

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

## 5. `SampleFacts` & `FloatFacts`: proven bounds without guesswork

Untrusted `f32` buffers can contain `NaN`, `±inf`, subnormals, negatives, or values above `1.0`, and `RGBA8` buffers may secretly be 100% opaque or grayscale.

`SampleFacts` bundles content invariants on buffers, views, and policies:
- `float: FloatFacts` — bitflags (`NO_NAN`, `NO_INFINITE`, `NO_SUBNORMALS`, `NON_NEGATIVE`, `POSITIVE`, `AT_MOST_ONE`, `FINITE`, `UNIT_INTERVAL`, `NORMAL_UNIT_INTERVAL`).
- `depth: Option<ExactDepth>` — proven bit-grid precision (e.g. U16 samples that actually came from 8-bit data).
- `all_opaque: bool`, `all_grayscale: bool`, `binary_alpha: bool` — unlocks lossless `AlphaPolicy::DiscardIfOpaque` and `compact_to_buf`.

```rust
use zenpixels_convert::{
    ConvertPolicy, DepthPolicy, FloatFacts, PixelBuf, PixelFormat, SampleFacts, convert_to_buf,
    formats, scan_facts,
};

let mut buf = PixelBuf::new(4, 1, PixelFormat::RGBF32_LINEAR)?;
let facts = scan_facts(&buf.as_view());
assert!(facts.float.contains(FloatFacts::UNIT_INTERVAL));

// Attach proven facts to the buffer or policy:
buf.assume_facts(facts);
let policy = ConvertPolicy::lossless()
    .with_depth(DepthPolicy::Round)
    .with_source_facts(facts);
let srgb = convert_to_buf(&buf.as_view(), &formats::RGB8_SRGB, &policy)?;
assert_eq!(srgb.row(0), &[0; 12]);

// Any mutable borrow automatically clears cached facts so stale proofs never lie:
let _mut_view = buf.as_view_mut();
assert_eq!(buf.facts(), SampleFacts::NONE);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## 6. Real-world gotchas (Oklab, HDR, CMS, features, errors)

- **Wide-gamut Oklab is CIE XYZ D65-anchored (zero BT.709 clipping):**
  `PixelFormat::OKLAB_F32` represents perceptual color in CIE XYZ D65. Converting Display P3 or BT.2020 → `formats::OKLAB_F32` → Display P3 uses that gamut's own `RGB ↔ LMS` matrix directly — bit-exact roundtrip with zero BT.709 clipping:

  ```rust
  use zenpixels_convert::{
      ConvertPolicy, DepthPolicy, PixelBuf, PixelFormat, Primaries, convert_to_buf, formats,
  };

  let p3_srgb = PixelFormat::RGB8_SRGB.with_primaries(Primaries::DisplayP3);
  let src = PixelBuf::from_typed(vec![0u8, 255, 128], 1, 1, p3_srgb.clone())?;
  let policy = ConvertPolicy::lossless().with_depth(DepthPolicy::Round);

  let oklab = convert_to_buf(&src.as_view(), &formats::OKLAB_F32, &policy)?;
  let back = convert_to_buf(&oklab.as_view(), &p3_srgb, &policy)?;
  assert_eq!(back.row(0), &[0, 255, 128]);
  # Ok::<(), Box<dyn std::error::Error>>(())
  ```

- **Flat single-crate re-export:** `zenpixels-convert` re-exports all of `zenpixels` flat (`pub use zenpixels::*;`) with zero shadowed module names — you can import `PixelBuf`, `PixelFormat`, `Nits`, `DiffuseWhite`, `HlgRendering`, `ConvertPolicy`, `ImagePlan`, `RowPlan`, and `ColorServices` straight from `zenpixels_convert`.
- **HDR→SDR needs `features = ["bt2446a"]` (or a custom `ToneMapper`) and explicit peaks:**
  - Under default features, enabling `tone_map_hdr_to_sdr` on PQ/HLG → SDR returns `ConvertError::HdrFeatureRequired` until you enable `bt2446a` or attach a custom `ToneMapper` (via `policy.with_tone_mapper(...)` or `ColorServices`).
  - `ImagePlan::build` accepts `PeakSource::{Measured, Declared, Fixed(Nits)}` because it can inspect whole images; `RowPlan::build` sees rows one at a time and therefore takes a pre-resolved `Option<Nits>`.
  - `Transfer::Hlg(HlgMode::Scene)` vs `Transfer::Hlg(HlgMode::Display(HlgRendering))`: scene-referred HLG requires explicit `HlgRendering` (e.g. `HlgRendering::REFERENCE_1000_NIT`) before converting to display-referred SDR/PQ, or planning fails with `ConvertError::HlgRenderingRequired`.
- **CMS backends are always explicit (`ColorServices` / `with_cms`):**
  - Enabling `cms-moxcms` or `cms-lcms` never silently routes pixels through a CMS. Configure `ColorServices::with_cms_binding(MoxCms::binding())` (or `Lcms::binding()` when you need `AbsoluteColorimetric` or ICC v4 float MPE) and apply `.with_color_services(&services)` on `ConvertPolicy`.
  - Without a CMS (and when an arbitrary ICC profile doesn't match a safe matrix+TRC substitution), conversion fails explicitly with `ConvertError::CmsRequired`.
- **Features & `ConvertError::FeatureRequired`:**
  - Default-on in `zenpixels-convert`: `std`, `fast-transpose`, `oklab`, `hdr-transfers`, `gainmap`.
  - Default-off: `perceptual` (`Oklch`, `CieLab`, `CieLch`, `Jzazbz`, `Jzczhz`, `Hsl`, `Hsv`), `bt2446a`, `icc-db`, `cms-moxcms`, `cms-lcms`, `rgb`, `imgref`, `avx512`, `precise-portable`, `fast`.
  - Planar carriers (`PlanarBuf`, `PlanarView`, `reconstruct_planar_*`, `PlanarCapturePlan`) are **always compiled in** (no `planar` feature needed in 0.5).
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
