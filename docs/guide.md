# zenpixels 0.6 User Guide & Cookbook

A task-oriented guide to storing, borrowing, and converting pixels in Rust with `zenpixels` and `zenpixels-convert`. Both crates are `#![forbid(unsafe_code)]` and support `no_std + alloc` (disable default `std` features for `no_std`).

If you want an interactive visual diagram & inspector, open the **[Data Structures Atlas](types.html)** (or read the [Type Atlas drilldown](types-and-relationships.md)). If you are upgrading from `zenpixels` 0.2, 0.4 or 0.5, see the [migration mapping through 0.6](migration-0.2-to-0.5.md). Unfamiliar term (`SampleFacts`, `DiffuseWhite`, `CICP`, `ChromaSiting`, `whereat::At<E>`)? Jump to the [Quick Glossary](#11-quick-glossary).

---

## Your First 60 Seconds (Wrap → Crop → Convert)

```rust
use zenpixels_convert::{
    ConvertPolicy, PixelBuf, PixelFormat, PixelRect, formats, PixelConvertExt,
};

// 1. Own tightly packed sRGB RGB8 pixels (annotate literals so Rust infers u8):
let img = PixelBuf::from_typed(
    vec![255u8, 0, 0,  0, 255, 0,  0, 0, 255,  255, 255, 255],
    2, 2,
    PixelFormat::RGB8_SRGB,
)?;

// 2. Borrow a zero-copy rectangular crop (keeps parent stride = 6 bytes):
let right_col = img.crop_view(PixelRect::new(1, 0, 1, 2))?;
assert_eq!(right_col.row(0), &[0, 255, 0]);

// 3. Convert to straight-alpha RGBA8 in one call, or widen losslessly to linear F32:
let rgba = right_col.to_rgba8()?;
assert_eq!(rgba.row(0), &[0, 255, 0, 255]);

let linear = right_col.convert_to(&formats::RGBF32_LINEAR, &ConvertPolicy::lossless())?;
assert_eq!(linear.format(), &formats::RGBF32_LINEAR);
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 1. The 4-Type Mental Model

You only need four types on day one:

| Type | What it is | Owns memory? | `Copy`? | When to use |
|---|---|---|---|---|
| `PixelFormat` | Full image description: `SampleLayout` (bytes/order/depth) + `ColorSpace` (RGB/Gray/Oklab/XYZ/CMYK/ICC/Untagged) | Only if `ColorSpace::Icc` (`Arc<[u8]>`) | No | Describing any buffer or conversion endpoint |
| `PixelBuf` | Owned, stride-preserving, alignment-exact 2D pixel buffer (+ `Orientation`, `HdrMetadata`, `ColorOrigin`, `SampleFacts`) | Yes (`Vec`, aligned, or external `Arc`/`Box`/FFI) | No | Holding decoded or converted images |
| `PixelView<'a>` / `PixelViewMut<'a>` | Borrowed strided 2D view or rectangular crop (zero copies) | No | No | Passing images or tiles into functions |

**Two preset jobs, two spellings:**
- **Owned `const` values** (for `PixelBuf` constructors or builder chaining `.with_alpha(...)`): `PixelFormat::RGB8_SRGB`, `PixelFormat::RGBA8_SRGB`, `PixelFormat::RGBF32_LINEAR`, `PixelFormat::GRAY8_SRGB`, `PixelFormat::RGB16_BT2100_PQ`, `PixelFormat::RGB16_BT2100_HLG_1000`, etc.
- **Borrowed `'static` statics** (for zero-allocation `PixelView` / `PixelViewMut` constructors and planner endpoints): `&formats::RGB8_SRGB`, `&formats::RGBA8_SRGB`, `&formats::RGBF32_LINEAR`, `&formats::GRAY8_SRGB`, `&formats::RGB16_BT2100_PQ`, etc.
  *(Because `PixelFormat` owns an `Arc<[u8]>` in `ColorSpace::Icc` and therefore has non-trivial `Drop`, Rust does not static-promote `&PixelFormat::RGB8_SRGB`; `&formats::RGB8_SRGB` borrows a true `'static` item with zero heap allocation.)*
- Display P3 has `RGB8_DISPLAY_P3`, `RGB16_DISPLAY_P3`, `RGBA8_DISPLAY_P3`, and `RGBA16_DISPLAY_P3` presets on `PixelFormat` and `formats`. They use full-range RGB with the sRGB transfer curve. The RGBA presets use straight alpha.
- Note on defaults: `PixelFormat::RGBA8_SRGB` and `BGRA8_SRGB` default to `AlphaMode::Straight`; change alpha, primaries, transfer, or range with the fallible `with_*` methods. `with_diffuse_white` preserves format compatibility. To build a `PixelFormat` by intentionally assuming default color for a raw `SampleLayout`, use `PixelFormat::from_layout_assuming_color(layout)`.
- `PixelFormat::new(layout, color)?` checks layout and color compatibility, including any active ICC profile. Use `PixelFormat::new_const` for statically known layouts and colors without owned profile data. `SampleLayout::try_with_packing` and `PlaneFormat::try_with_packing` check packing against storage and channel count.

**Auxiliary metadata carried on buffers/views:**
- `Orientation` — EXIF orientation (`Identity`, `Rotate90`, `FlipH`, etc.), carried directly on all image/planar/banded/dual-layer buffers and views.
- `ColorOrigin` — Provenance of the file's original color signaling (`ColorOrigin::assumed()`, `from_cicp`, `from_icc`, `from_icc_and_cicp`), separate from the pixel's active `ColorSpace`.
- `HdrMetadata` — Optional `ContentLightLevel` (MaxCLL / MaxFALL) and ST 2086 `MasteringDisplay`.
- `SampleClaims` — Content claims (`all_opaque`, `all_grayscale`, `binary_alpha`, `float`, `depth`). Distinguish **measured/seeded claims** (`view.measure_claims()`, `into_opaque_verified()`, or freshly filled `PixelBuf::new` / `new_signal_white` / `new_raw_zeroed`) from **caller-asserted claims** (`buf.assume_claims(claims)`, `view.with_assumed_claims(claims)`, `policy.with_source_claims(claims)`). Automatically cleared whenever mutable pixel access is taken.

### Validate and measure an image

`PixelBuf` owns the sample bytes. `PixelView` borrows them. Dimensions, stride,
and `SampleLayout` tell you where each sample lives, and `ColorSpace` tells you
how to interpret it. Constructors check that the bytes can be viewed with the
given layout. Use `PixelScanExt` when you also need to check the sample values.

| What do you need to know? | API |
|---|---|
| What claims are already attached to this image? | `attached_claims()` reads the inline metadata in constant time. |
| Is a particular claim true of these pixels? | `verify_claims(required)` checks the requested properties and names the first one it cannot establish. |
| What can I prove about these pixels now? | `measure_claims()` returns fresh opacity, grayscale, depth, and float evidence. |
| How do I refresh the claims before conversion? | `measure_and_attach_claims()` replaces the attached claims with fresh measurements and returns them. |
| Which pixel violated the requested bounds? | `check_samples(bounds)` reports the violated bound and view-relative pixel. Use `check_nominal_samples()` for nominal bounds. |

Claims travel with the buffer or view as a small value beside its format, even
when the sample bytes are borrowed or externally owned. Each positive flag
asserts a property. For example, `all_opaque == false` leaves opacity unknown.
Planners trust attached claims, which may come from construction, measurement,
or a caller assertion. Mutable pixel access clears them.

#### Verify a claim for conversion

When you own a straight RGBA8 buffer, use `into_opaque_verified()` to check
that every stored alpha is `255` and retag the buffer without copying pixels.

```rust
use zenpixels_convert::{PixelBuf, PixelConvertExt, PixelFormat};

let image = PixelBuf::from_typed(vec![17u8, 85, 153, 255], 1, 1, PixelFormat::RGBA8_SRGB)?;
let rgb = image.into_opaque_verified()?.to_rgb8_if_opaque()?;
assert_eq!(rgb.row(0), &[17, 85, 153]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

The conversion uses the alpha mode and attached claims to decide whether it
can discard alpha. To verify only opacity while retaining the original
format, use `verify_claims` with `SampleClaims::NONE.with_all_opaque(true)`.
Attach that verified claim if a conversion needs to use it.

When a decoder guarantees the stored alpha it wrote, it can attach that claim
directly with `assume_claims` for a constant-time handoff. This method replaces
the attached claims. To retain other established claims about the same pixels,
combine them with `SampleClaims::intersect_same_buffer`.

#### Diagnose sample values and attached claims

Check the bounds and the attached claims independently. If you want to take
new measurements for further processing, use `measure_and_attach_claims()`
to replace the claims with the measured properties. This example shows a
valid straight-alpha pixel with an incorrect opacity claim.

```rust
use zenpixels_convert::{PixelBuf, PixelFormat, PixelScanExt, SampleBounds, SampleClaims};

let mut image = PixelBuf::from_typed(vec![17u8, 85, 153, 128], 1, 1, PixelFormat::RGBA8_SRGB)?;
image.assume_claims(SampleClaims::NONE.with_all_opaque(true));

let bounds = image.check_samples(SampleBounds::Nominal);
let recorded = image.verify_claims(image.attached_claims());
let observed = image.measure_and_attach_claims();
eprintln!("bounds={bounds:?}, attached claims={recorded:?}, observed={observed:?}");
assert!(bounds.is_ok());
assert!(recorded.is_err());
assert!(!observed.all_opaque);
assert_eq!(image.attached_claims(), observed);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Pass an explicit `SampleClaims` to `verify_claims` to check an expectation that
the caller has yet to attach. For a format tagged `AlphaMode::Opaque`, bounds
validation already checks that the stored alpha is maximal.

`SampleBounds::Format` requires finite tagged float color and normalized alpha,
including maximum alpha when declared opaque. It permits finite extended float
color and narrow-range headroom and footroom. `SampleBounds::Nominal` adds
the nominal color-code limits for narrow-range integers and `[0, 1]` for RGB,
gray, and CMYK floats. Both policies check numerical values. Row padding,
RGBX/BGRX padding, and unused packed bits are outside their scope. File-format
conformance and color-profile behavior are separate from these checks.

Both bounds policies report the exact pixel on failure. The checker searches
within the failing row only after an error. Coordinates are zero-based and
relative to the checked view, including when it is a crop.
`view.check_nominal_samples()?` is equivalent to
`view.check_samples(SampleBounds::Nominal)?`.

```rust
use zenpixels_convert::{PixelBuf, PixelFormat, PixelRect, PixelScanExt};

let image = PixelBuf::from_typed(
    vec![[0.25f32, 0.5, 0.75], [0.25, 1.25, 0.75]],
    2, 1, PixelFormat::RGBF32_LINEAR,
)?;
let view = image.as_view();
let error = view.check_nominal_samples().unwrap_err();
assert_eq!(error.to_string(), "color outside nominal range at pixel (1, 0)");
let pixel = view.crop(error.pixel())?;
assert_eq!(error.pixel(), PixelRect::new(1, 0, 1, 1));
assert_eq!(pixel.row_samples::<f32>(0)?, &[0.25, 1.25, 0.75]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### White fill and luminance

`Color::WHITE` is relative-linear `[1.0; 3]` in sRGB/BT.709 primaries with a
D65 white point. As an alpha matte, it is transformed into the working
primaries and takes the luminance of the resolved white anchor.

`ColorSpace::diffuse_white()` reads the optional luminance anchor for
relative-linear `1.0`. With `DiffuseWhite::BT2408`, linear `1.0` represents
203 cd/m² and neutral linear `2.0` represents 406 cd/m² in a luminance
conversion. When crossing between PQ and relative light, the relative
format's anchor takes precedence over the conversion policy's fallback.
A display peak comes from the rendering target, such as
`HlgRendering::peak()`. A content peak comes from image measurement or
metadata. [ITU-R BT.2408, §2.1](https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2408-9-2026-PDF-E.pdf)

For RGB and gray, `PixelBuf::new_signal_white` fills nominal signal white, the code
for normalized signal `1.0`. For example, it writes `255` in full-range U8
or `235` in narrow-range U8. The transfer determines what that code
represents. In PQ it represents 10,000 cd/m². In display-rendered HLG it
represents the configured display peak. Scene HLG and unanchored SDR carry
relative values. `new_signal_white` uses model-specific values for formats such as
XYZ and CMYK. [ITU-R BT.2100, tables 4, 5 and 9](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2100-3-202502-I%21%21PDF-E.pdf)

---

## 2. Error Handling (3 Exact Shapes)

Not every fallible API returns `whereat::At<E>`. The boundary is consistent:

1. **Located `whereat::At<E>`** — carrier constructors, `into_tight_rows`, plans, conversions, orientation, planar reconstruction, gain maps, CMS, measurements, and `PixelFormat::validate` / `Cicp::try_from_bytes` / `CicpTag::from_tag_bytes`:
   ```rust
   use zenpixels::{BufferError, PixelFormat, PixelBuf};

   # let (bytes, w, h) = (vec![0u8; 12], 2, 2);
   let _buf = match PixelBuf::from_bytes(bytes, w, h, PixelFormat::RGB8_SRGB) {
       Ok(buf) => buf,
       Err(err) => match *err.error() { // or `err.decompose()` to take ownership of `(E, trace)`
           BufferError::InsufficientData => return Ok(()),
           BufferError::UnverifiedOpaqueAlpha => return Ok(()),
           other => return Err(other.into()),
       },
   };
   # Ok::<(), Box<dyn std::error::Error>>(())
   ```
2. **Bare `E`** — const-capable layout, storage, code-plane, validation, and CICP projection primitives (`LayoutError`, `StorageError`, `SampleEncodingError`, `ExactDepthError`, `CodePlaneError`, `CicpProjectionError`, `IccValidationError`, `CodeMapError`, plus `TryFrom<Cicp> for image::metadata::Cicp`):
   ```rust
   use zenpixels::{CicpProjectionError, ColorSpace};

   # let color = ColorSpace::SRGB;
   match color.project_cicp_tag() {
       Ok(_tag) => { /* ... */ }
       Err(CicpProjectionError::HlgDisplayRenderingLost) => { /* ... */ }
       Err(_other) => { /* ... */ }
   }
   ```
3. **Recovery returns** — when you want your input buffer back on error:
   - `from_bytes_recover`, `from_typed_recover`, `from_parts_recover`, `from_external`, `from_external_mut` return `Result<PixelBuf, (At<BufferError>, OriginalInput)>`.
   - Zero-copy extractors (`into_vec_zero_copy`, `into_external`, `into_external_mut`, `into_imgvec_zero_copy`) return `Result<T, Self>` (returning the untouched `PixelBuf` on mismatch).

**Naming rule for `try_`:** Standalone fallible methods use ordinary names (`from_typed`, `from_bytes`, `into_tight_rows`, `into_vec_zero_copy`, `make_mut`, `merge`, `project_cicp`). The `try_` prefix appears **only** when the same type already has a direct value-returning twin or returns `Option` for partial domain inputs (`try_clone`/`clone`, `try_cow_view_mut`/`as_view_mut`, `try_with_*`/`with_*`, `try_image_srgb_default_color`, `Cicp::try_from_bytes`/`Cicp::from_bytes_lenient`).

---

## 3. Buffers, Views, Cropping & External Storage

### Choosing a `PixelBuf` Constructor

| Goal | Constructor | Notes |
|---|---|---|
| Fresh black buffer (max alpha if `AlphaMode::Opaque`) | `PixelBuf::new(w, h, spec)` | Safe default; sets `claims.all_opaque = true` when opaque |
| Fresh signal-white buffer | `PixelBuf::new_signal_white(w, h, spec)` | `255` for U8, `65535` for U16, `1.0` for F32 |
| Fast zeroed buffer for decoders that overwrite every pixel | `PixelBuf::new_raw_zeroed(w, h, spec)` | Skips alpha-fill pass; **refuses** `AlphaMode::Opaque` on alpha-bearing layouts (`BufferError::UnverifiedOpaqueAlpha`) |
| Fresh buffer preflighted for an interop target | `PixelBuf::new_for_interop(w, h, spec, target)` | Checks `InteropTarget` compatibility upfront (does not convert) |
| Adopt tightly packed `Vec<u8>` | `PixelBuf::from_bytes(vec, w, h, spec)` | Handles odd-address allocators; use `from_bytes_recover` to get `vec` back on error |
| Adopt typed `Vec<P>` (`u8`, `u16`, `f32`, `[u8; 3]`, `Rgb<u8>`, …) | `PixelBuf::from_typed(vec, w, h, spec)` | Validates `P` against `spec.layout()` (annotate literals like `vec![255u8, ...]`); use `from_typed_recover` to recover on error |
| Adopt scalar channel `Vec<S>` (`u8`/`u16`/`f32`/`F16Sample`) | `PixelBuf::from_samples(vec, w, h, spec)` | Checks sample type only |
| Adopt external owned storage zero-copy (`Arc<[u8]>`, `Box<[T]>`, FFI) | `PixelBuf::from_external(storage, w, h, stride, spec)` | Mutable zero-copy: `from_external_mut`; returns `(err, storage)` on error |
| Rebuild from `PixelBufParts` / raw `PixelStorage` | `PixelBuf::from_parts(parts)` / `from_storage_parts(...)` | Use `from_parts_recover` to keep parts on error |

**Relabeling vs numeric conversion (pixel bytes untouched):**
- `buf.relabel_color(color)` — changes `ColorSpace` only (layout unchanged; resets `origin` and domain-sensitive `claims`).
- `buf.relabel_format(spec)` — allows channel-order relabeling with equal `sample`, `packing`, and `bytes_per_pixel` (no swizzle; clears `claims`).
- `buf.reinterpret_bytes(spec)` — allows sample-type/packing changes with equal `bytes_per_pixel` and alignment (clears `claims`, `origin`, and `hdr`).
- `buf.into_tight_rows() -> Result<PixelBuf, At<BufferError>>` — compacts row stride to `row_bytes()` (may allocate via CoW if backed by shared external storage; zero-copy when already tight).

### Fast Opaque Decode (Zero-Overhead Fill-Then-Retag)

```rust
use zenpixels::{AlphaMode, BufferError, PixelFormat, PixelBuf};

// 1. `new_raw_zeroed` refuses unverified `AlphaMode::Opaque` on alpha-bearing layouts:
let opaque_rgba = PixelFormat::RGBA8_SRGB.with_alpha(AlphaMode::Opaque)?;
let err = PixelBuf::new_raw_zeroed(4, 4, opaque_rgba).unwrap_err();
assert_eq!(*err.error(), BufferError::UnverifiedOpaqueAlpha);

// 2. Allocate as Straight, write every pixel (with A = 255), then verify & retag zero-copy:
let mut buf = PixelBuf::new_raw_zeroed(4, 4, PixelFormat::RGBA8_SRGB)?;
for y in 0..buf.height() {
    for px in buf.row_mut(y).chunks_exact_mut(4) {
        px.copy_from_slice(&[10, 20, 30, 255]);
    }
}
// `into_opaque_verified` scans all active pixels itself (no prior `assume_claims` needed):
let opaque = buf.into_opaque_verified()?;
assert!(opaque.attached_claims().all_opaque);
assert_eq!(opaque.format().color().alpha(), AlphaMode::Opaque);
// (Or `into_opaque_filled()` to fill alpha to max, or `assume_opaque()` if caller guarantees it.)
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Zero-Copy External `Arc<[u8]>` + Crop + Fallible Copy-on-Write

```rust
use std::sync::Arc;
use zenpixels::{PixelBuf, PixelFormat, PixelRect};

let shared: Arc<[u8]> = Arc::from(vec![42u8; 8 * 6 * 3]);
let mut buf = PixelBuf::from_external(shared.clone(), 8, 6, 8 * 3, PixelFormat::RGB8_SRGB)
    .map_err(|(err, _orig)| err)?;

// Rectangular zero-copy crop preserves parent stride (24 bytes):
let tile = buf.crop_view(PixelRect::new(2, 1, 4, 3))?;
assert_eq!((tile.width(), tile.height()), (4, 3));
assert_eq!(tile.as_strided().unwrap().1, 24);
assert_eq!(tile.row(0).len(), 4 * 3);

// Fallible CoW mutation promotes `buf` to owned storage without touching `shared`:
buf.try_cow_view_mut()?.row_mut(0)[0] = 99;
assert_eq!(buf.row(0)[0], 99);
// Mutable crops (`crop_view_mut` / `sub_rows_mut`) also promote fallibly on CoW;
// `buf.into_crop(PixelRect::new(x, y, w, h))?` crops an owned `PixelBuf` in O(1) without copying pixels
// (chain `.into_tight_rows()?` afterwards to compact row stride).
assert_eq!(shared[0], 42);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Zero-Allocation Borrowed Views (`PixelView` / `PixelViewMut`)

Primary view constructors take `&'a PixelFormat` so borrowing raw bytes **never allocates**:

```rust
use zenpixels::{PixelFormat, PixelView, PixelViewMut, formats};

# let (w, h, stride_bytes) = (2u32, 2u32, 6usize);
# let rgb_bytes = &[0u8; 12][..];
# let mut rgb_mut_arr = [0u8; 12];
# let rgb_bytes_mut = &mut rgb_mut_arr[..];
// Tightly packed bytes (zero allocations):
let view = PixelView::from_bytes(rgb_bytes, w, h, &formats::RGB8_SRGB)?;

// Strided bytes (zero allocations):
let strided = PixelView::new(rgb_bytes, w, h, stride_bytes, &formats::RGB8_SRGB)?;
let mut_view = PixelViewMut::new(rgb_bytes_mut, w, h, stride_bytes, &formats::RGB8_SRGB)?;

// Owned PixelFormat directly (no wrapper needed; 0-alloc for standard presets, Arc for custom/ICC):
let cow_view = PixelView::new(
    rgb_bytes, w, h, stride_bytes, PixelFormat::RGB8_SRGB,
)?;
# let _ = (view, strided, mut_view, cow_view);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Error Recovery & Zero-Copy `Vec` Extraction

```rust
use zenpixels::{PixelFormat, PixelBuf};

// Recover original Vec intact on failure:
let too_small = vec![1u8, 2, 3];
let (_err, recovered) = PixelBuf::from_typed_recover(too_small, 2, 2, PixelFormat::RGB8_SRGB)
    .unwrap_err();
assert_eq!(recovered, vec![1, 2, 3]);

// Zero-copy extraction back to Vec<u8> (fails returning `Err(buf)` if alignment/stride differs;
// use `into_vec::<P>()` to copy if zero-copy isn't possible):
let data = vec![10u8; 2 * 2 * 3];
let ptr = data.as_ptr();
let buf = PixelBuf::from_typed(data, 2, 2, PixelFormat::RGB8_SRGB)?;
let back: Vec<u8> = buf.into_vec_zero_copy::<u8>().expect("tight u8 Vec");
assert_eq!(back.as_ptr(), ptr);
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 4. Converting Pixels (`zenpixels-convert`)

`zenpixels-convert` re-exports all of `zenpixels::*` at its root with zero module collisions.

### Which Conversion API Should I Pick?

| Task | Function / Type | Policy & Peak |
|---|---|---|
| Quick full-range sRGB 8-bit output | `view.to_rgb8_if_opaque()`, `view.to_gray8_if_opaque()` | `permissive().with_alpha(DiscardIfOpaque)` (refuses unproven alpha loss!) |
| Quick straight-alpha sRGB 8-bit output | `view.to_rgba8()`, `view.to_bgra8()` | `permissive()` |
| One-shot conversion into a new `PixelBuf` | `view.convert_to(destination_format, &policy)` | Defaults to `PeakSource::Measured` (measured **only when HDR tone mapping needs a peak**); use `convert_to_with_peak` for explicit `PeakSource` |
| One-shot conversion into an existing sink | `src.convert_into(&mut dst, &policy)` | Works with `PixelBuf`, `PixelViewMut`, `BandedBuf`; use `convert_into_with_peak` for explicit `PeakSource` |
| Reusable whole-image converter | `ImagePlan::build(src, dst, &policy, peak)` | `.execute(&src)` or `.execute_into(&src, &mut dst)` |
| Streaming row-by-row converter (zero heap scratch) | `RowPlan::build(src, dst, &policy, resolved_source_peak)` | Takes `Option<Nits>` (cannot measure a whole image from one row); `plan.convert_row(src_row, dst_row, width_pixels)` (or `convert_row_at(row_index, ...)` for ordered dithering) |
| Negotiate + convert + resolve CICP/ICC for an encoder | `OutputPlan::adapt_for_encode` | Returns `EncodeReady` with pixel and signaling accessors under `OutputSignaling` |

### `ConvertPolicy` Presets (Safe by Default)

`ConvertPolicy::default()` equals **`ConvertPolicy::lossless()`** — a strict **loss-permission preset** (not a universal mathematical identity proof for float operations) that refuses unprovable depth narrowing, alpha discard, and range scaling, and preserves extended float gamut. It is **content-aware** on whole-image plans (`ImagePlan`): freshly allocated all-black/white buffers (`PixelBuf::new`, `new_signal_white`) seed exact 1-bit `SampleClaims`, so narrowing an untouched black `RGB16` buffer to `RGB8` is provably lossless and succeeds, whereas non-exact 16-bit content fails with `ConvertError::DepthReductionForbidden` (and `RowPlan::build`, which cannot see image content, refuses unconditionally unless claims are attached on the policy). Opt in explicitly when loss is desired:

| Preset | Depth | Alpha | Gamut | Range | HDR→SDR Tone Map | ICC Sub |
|---|---|---|---|---|---|---|
| `ConvertPolicy::lossless()` / `default()` | `Forbid` | `Forbid` | `PreserveExtended` | `Forbid` | `false` | `false` |
| `ConvertPolicy::permissive()` | `Round` | `DiscardUnchecked` | `Clip` | `Convert` | `false` | `true` |
| `ConvertPolicy::working_linear()` | `Round` | `DiscardIfOpaque` | `PreserveExtended` | `Convert` | `false` (`BT2408` white) | `true` |
| `ConvertPolicy::display_sdr(white, peak)` | `Round` | `CompositeOnto(BLACK)` | `Clip` | `Convert` | `true` | `true` |

**RGB → Gray luma domain:** Defaults to `LumaDomain::Encoded` (`Y'` on encoded samples, matching JPEG/video — sRGB `(255, 0, 0)` → `54`). Switch to physical luminance with `.with_luma_domain(LumaDomain::LinearLight)` (sRGB `(255, 0, 0)` → `127`).

### HDR PQ → SDR Tone Mapping & SIMD/Scalar 0-Bit Parity

Plain `ConvertPolicy::permissive()` refuses unanchored PQ→SDR routes (`ConvertError::MissingHdrAnchor`) until you configure a diffuse white anchor and tone mapper (`Bt2446A`, enabled via the `bt2446a` Cargo feature; use `Bt2446A::pipeline_managed()` or explicit typed `Bt2446A::with_peaks(Nits::new_positive(1000.0).unwrap(), Nits::new_positive(100.0).unwrap())`):

```rust
use std::sync::Arc;
use zenpixels_convert::{
    Accelerators, Bt2446A, ConvertPolicy, DiffuseWhite, Nits, PeakSource, PixelBuf, PixelFormat,
    PixelPlan, RowPlan, formats,
};

# let pq16_buf = PixelBuf::new_signal_white(2, 2, PixelFormat::RGB16_BT2100_PQ)?;
let policy = ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive(100.0).unwrap())
    .with_tone_mapper(Arc::new(Bt2446A::pipeline_managed()));

// Whole-image streaming peak measurement (O(1) row memory):
let plan = PixelPlan::build(
    &formats::RGB16_BT2100_PQ,
    &formats::RGB8_SRGB,
    &policy,
    PeakSource::Measured,
)?;
let sdr_buf = plan.execute(&pq16_buf)?;

// Streaming row-by-row with explicit resolved source peak (e.g. 1000 nits) + SIMD vs scalar parity:
let peak = Nits::new_positive(1000.0);
let simd_row = RowPlan::build(
    &formats::RGB16_BT2100_PQ,
    &formats::RGB8_SRGB,
    &policy.clone().with_accelerators(Accelerators::ALL),
    peak,
)?;
let scalar_row = RowPlan::build(
    &formats::RGB16_BT2100_PQ,
    &formats::RGB8_SRGB,
    &policy.with_accelerators(Accelerators::SCALAR),
    peak,
)?;
// `simd_row.convert_row(...)` and `scalar_row.convert_row(...)` produce 0-bit identical bytes!
# let _ = (sdr_buf, simd_row, scalar_row);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Explicit ICC Conversion via `MoxCms` and `Lcms`

Enable Cargo features `cms-moxcms` and/or `cms-lcms` on `zenpixels-convert`:

```rust
use std::sync::Arc;
use zenpixels_convert::{
    AlphaMode, ColorSpace, ConvertPolicy, Lcms, MoxCms, PixelBuf, PixelFormat, RenderingIntent,
    SampleLayout, PixelConvertExt, formats, icc_profiles,
};

let adobe_spec = PixelFormat::new(
    SampleLayout::RGB8,
    ColorSpace::icc(
        Arc::from(icc_profiles::ADOBE_RGB),
        3,
        AlphaMode::None,
        RenderingIntent::RelativeColorimetric,
    ),
)?;
# let src = PixelBuf::new_signal_white(2, 2, adobe_spec)?;

// Disable matrix+TRC fast substitution so the CMS backend actually executes:
let mox_pol = ConvertPolicy::permissive()
    .with_icc_substitution(false)
    .with_cms(Arc::new(MoxCms));
let lcms_pol = ConvertPolicy::permissive()
    .with_icc_substitution(false)
    .with_cms(Arc::new(Lcms));

let out_mox = src.convert_to(&formats::RGB8_SRGB, &mox_pol)?;
let out_lcms = src.convert_to(&formats::RGB8_SRGB, &lcms_pol)?;
# assert_eq!(out_mox.row(0), out_lcms.row(0));
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Encoder Format Negotiation & Output Signaling (`OutputPlan`)

```rust
use zenpixels_convert::{
    ConvertError, ConvertPolicy, OutputPlan, OutputSignaling, PeakSource,
    PixelBuf, PixelCow, PixelFormat, formats,
};

# let buf = PixelBuf::new_signal_white(2, 2, PixelFormat::RGB8_SRGB)?;
const SUPPORTED: &[PixelFormat] = &[PixelFormat::RGB8_SRGB, PixelFormat::RGBA8_SRGB];

// Borrows zero-copy (`PixelCow::Borrowed`) when input already matches a supported format:
let (chosen, ready) = OutputPlan::adapt_for_encode(
    buf.as_view(),
    buf.origin(),
    SUPPORTED,
    &ConvertPolicy::permissive(),
    PeakSource::Measured,
    OutputSignaling::Auto,
)?;
assert!(matches!(ready.pixels(), PixelCow::Borrowed(_)));
# assert_eq!(chosen.index(), 0);

// Reusable OutputPlan (borrows specs & policy; checks DESTINATION signaling eagerly):
let plan = OutputPlan::build(
    &formats::RGB8_SRGB,
    &formats::RGB8_SRGB,
    &ConvertPolicy::permissive(),
    PeakSource::Measured,
    OutputSignaling::Auto,
)?;
assert!(plan.is_identity());
let ready_owned = plan.execute_buf(buf)?; // Zero-copy move on identity!

// Destination signaling guard: CICP cannot carry `HlgMode::Display(_)`, so targeting
// `RGB16_BT2100_HLG_1000` as `dst` under `CicpOnly` or `Auto` fails eagerly:
let err = OutputPlan::build(
    &formats::RGB8_SRGB,
    &formats::RGB16_BT2100_HLG_1000,
    &ConvertPolicy::permissive(),
    PeakSource::Measured,
    OutputSignaling::CicpOnly,
)
.unwrap_err();
assert_eq!(*err.error(), ConvertError::OutputSignalingUnavailable);
# let _ = ready_owned;
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 5. Planar YCbCr, GBR, Planar RGB & Monochrome (`planar`)

Plane constructors (`PlaneView`, `PlaneViewMut`, `PlaneBuf`) keep byte vs. sample strides unambiguous:
- **Borrowed typed words (5 args):** `PlaneView::from_samples(samples, width, height, stride_samples, plane_spec)` and `PlaneViewMut::from_samples_mut(...)` take scalar-sample strides directly (`width` for tight luma, `width * 2` for tight semi-planar UV).
- **Owned tight samples (4 args):** `PlaneBuf::from_samples(samples, width, height, plane_spec)` derives the tight scalar-sample stride.
- **Strided typed samples (5 args):** `from_samples_strided(samples, width, height, SampleStride(stride_samples), plane_spec)` takes an explicit [`SampleStride`] measured in **`S` elements** (not bytes).
- **Strided raw bytes (5 args):** `new` / `from_external` take `(data, width, height, stride_bytes, plane_spec)`; `.stride_bytes()` always returns **bytes**.
- `code_u32(x, y, component)` and `as_code_plane(component)` take `component = 0` for 1-channel planes (`Y`, `Cb`, `Cr`, `R`, `G`, `B`, `Alpha`) and `0` or `1` for semi-planar `CbCr`/`CrCb`.
- `PlanarConvertExt` methods (`reconstruct_to_buf`, `reconstruct_into`, `reconstruct_f32`) read source interpretation (`color()`, `effective_range()`, `matrix_coefficients()`, `effective_alpha()`, `chroma_siting()`, `crop_origin()`) **identically** from `PlanarView`. `reconstruct_into` validates that `dst.format().color()` matches the derived destination color space (refusing mismatched primaries/transfer/range/alpha rather than silently converting) and sets `dst.set_orientation(src.orientation())`.

### 10-bit 4:2:0 YCbCr → Pre-Allocated `BGRA8` (Zero Allocation)

```rust
use zenpixels_convert::{
    BitPacking, ChromaSiting, ColorSpace, PixelFormat, MatrixCoefficients, PixelBuf,
    PlanarReconstructionOptions, PlanarView, PlaneRole, PlaneFormat, PlaneView, SampleType,
    SignalRange, PlanarConvertExt,
};

let y_spec = PlaneFormat::new(PlaneRole::Y, SampleType::U16).try_with_packing(BitPacking::U10_LSB)?;
let cb_spec = PlaneFormat::new(PlaneRole::Cb, SampleType::U16)
    .try_with_packing(BitPacking::U10_LSB)?
    .with_subsampling(2, 2);
let cr_spec = PlaneFormat::new(PlaneRole::Cr, SampleType::U16)
    .try_with_packing(BitPacking::U10_LSB)?
    .with_subsampling(2, 2);

// Tight typed planes (for padded strides, use `from_samples_strided(..., SampleStride(n), spec)`):
# let y_u16 = vec![512u16; 16];
# let cb_u16 = vec![512u16; 4];
# let cr_u16 = vec![512u16; 4];
let py = PlaneView::from_samples(&y_u16, 4, 4, y_spec)?;
let pcb = PlaneView::from_samples(&cb_u16, 2, 2, cb_spec)?;
let pcr = PlaneView::from_samples(&cr_u16, 2, 2, cr_spec)?;

let planar = PlanarView::new(4, 4, &[py, pcb, pcr])?
    .with_color(ColorSpace::SRGB)
    .with_matrix_coefficients(MatrixCoefficients::BT709)
    .with_range_override(SignalRange::Narrow)
    .with_chroma_siting(ChromaSiting::Left);

// Inspect 10-bit luma code directly (component 0):
let y_plane = planar.plane_by_role(PlaneRole::Y).unwrap();
let code_plane = y_plane.as_code_plane(0)?;
assert_eq!(code_plane.code(0, 0), Some(512));

// Zero-alloc reconstruction into pre-allocated BGRA8 buffer (source metadata drives range/matrix):
let mut dst = PixelBuf::new(4, 4, PixelFormat::BGRA8_SRGB)?;
planar.reconstruct_into(
    &mut dst.as_view_mut(),
    &PlanarReconstructionOptions::bilinear(),
)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Planar F32 RGB+Alpha → Interleaved `RGBA8`

```rust
use zenpixels_convert::{
    ColorSpace, Orientation, PlanarBuf, PlanarReconstructionOptions, PlaneRole, PlaneFormat,
    RowAlign, SampleLayout, SampleType, bake_orientation_owned, PlanarConvertExt,
};

let specs = [
    PlaneFormat::new(PlaneRole::R, SampleType::F32),
    PlaneFormat::new(PlaneRole::G, SampleType::F32),
    PlaneFormat::new(PlaneRole::B, SampleType::F32),
    PlaneFormat::new(PlaneRole::Alpha, SampleType::F32),
];
let mut planar = PlanarBuf::new_zeroed(4, 2, &specs, RowAlign::Tight)?
    .with_color(ColorSpace::LINEAR_SRGB_ALPHA)
    .with_orientation(Orientation::Rotate90);

// Write pixels via typed row slices:
planar.planes_mut()[0].as_view_mut().row_as_mut::<f32>(0)?[0] = 1.0;

// Reconstruct to interleaved RGBA8 (preserves Orientation::Rotate90):
let rgba = planar.as_view().reconstruct_to_buf(
    SampleLayout::RGBA8,
    &PlanarReconstructionOptions::nearest(),
)?;
assert_eq!(rgba.display_dimensions(), (2, 4));

// Physically bake pending orientation -> dimensions become (2, 4), orientation becomes Identity:
let baked = bake_orientation_owned(rgba)?;
assert_eq!((baked.width(), baked.height()), (2, 4));
assert_eq!(baked.orientation(), Orientation::Identity);
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 6. Orientation & Gigapixel `BandedBuf`

### Orientation Verb Reference

| Intent | API | Pixel movement? | Resulting `orientation()` |
|---|---|---|---|
| Replace EXIF metadata | `with_orientation(self, o)` / `set_orientation(&mut self, o)` | None (O(1)) | `o` |
| Compose EXIF metadata (`old.then(delta)`) | `compose_orientation(self, delta)` | None (O(1)) | `old.then(delta)` |
| Physically apply **explicit** `o` into a new/owned buffer (ignores pending metadata) | `apply_orientation(&view, o)` / `apply_orientation_owned(buf, o)` / `apply_orientation_banded(&bands, o, sizing)` | Yes (`apply_orientation_owned(_, Identity)` is zero-copy) | `Identity` |
| Physically apply **explicit** `o` into a caller sink | `apply_orientation_into(&view, o, &mut dst)` / `apply_orientation_banded_into(&bands, o, &mut dst_bands)` | Yes (zero allocation) | Unchanged on caller's `dst` (pixel write only) |
| Physically **bake** pending metadata | `bake_orientation(&view)` / `bake_orientation_owned(buf)` / `bake_orientation_banded(&bands, sizing)` | Yes (`bake_orientation_owned` is zero-copy when `Identity`) | `Identity` |
| Dual-layer gain-map physical bake | `gainmap::bake_image_orientation(&view)` / `gainmap::bake_image_orientation_after(&view, delta)` | Both layers | `Identity` |

### Gigapixel `BandedBuf`

`BandedBuf` splits huge images into row bands sized via `BandSizing::{MaxBandBytes(usize), RowsPerBand(u32)}` (default `BandSizing::DEFAULT`) and implements both `PixelSource` and `PixelSink`:

```rust
use zenpixels_convert::{
    BandSizing, ConvertPolicy, Orientation, PeakSource, PixelBuf, PixelFormat, PixelPlan,
    apply_orientation,
};

let mut src = PixelBuf::new_banded(8, 6, PixelFormat::RGB8_SRGB, BandSizing::MaxBandBytes(48))?;
assert!(src.band_count() > 1);
src.row_mut(0)[0..3].copy_from_slice(&[200, 100, 50]);

let mut dst = PixelBuf::new_banded(8, 6, PixelFormat::RGBA8_SRGB, BandSizing::MaxBandBytes(64))?;
PixelPlan::build(src.format(), dst.format(), &ConvertPolicy::permissive(), PeakSource::Measured)?
    .execute_into(&src, &mut dst)?;

let rotated = apply_orientation(&src.as_view(), Orientation::Rotate90)?;
assert_eq!((rotated.width(), rotated.height()), (6, 8));

// Materialize to tight contiguous rows when needed (zero-copy if already single-band tight):
let flat = rotated.into_tight_rows()?;
assert_eq!((flat.width(), flat.height()), (6, 8));
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 7. Lossless H.273 CICP & 44-Byte ICC.1 `cicpType`

`ColorOrigin::from_icc_cicp(embedded_icc, embedded_cicp)` preserves either or both raw declarations and returns `None` when both are absent. A decoder can then select its own fallback, such as `ColorOrigin::gama_chrm()` or `ColorOrigin::assumed()`.

```rust
use zenpixels::{AlphaMode, Cicp, CicpTag, CustomPrimaries};

// Standard 4-byte H.273 CICP round-trip:
let bt601 = Cicp::new(6, 6, 0, true);
let cs = bt601.to_color_space(AlphaMode::None)?;
assert_eq!(cs.project_cicp()?, bt601);

// 44-byte ICC.1 cicpType with custom primaries (negative y_B supported via signed s15Fixed16):
let tag = CicpTag::with_custom_primaries(CustomPrimaries::ACES_AP0, 16, 0, true);
let bytes = tag.to_tag_bytes_vec();
assert_eq!(bytes.len(), 44);
let decoded = CicpTag::from_tag_bytes(&bytes)?;
// Wire encoding quantizes chromaticities to signed s15Fixed16 (1/65536), so raw `f32`
// constants differ slightly from decoded floats. Compare serialized bytes or `to_s15fixed16()`:
assert_eq!(decoded.to_tag_bytes_vec(), bytes);
assert_eq!(decoded.cicp(), tag.cicp());
assert_eq!(
    decoded.custom_primaries().unwrap().to_s15fixed16(),
    CustomPrimaries::ACES_AP0.to_s15fixed16(),
);
let _cs_custom = decoded.to_color_space(AlphaMode::None)?;

// ICC Annex 1 D50 Bradford matrix (rows sum to ICC PCS D50 = [0.9642, 1.0, 0.8249]):
let m = CustomPrimaries::ACES_AP0.to_icc_d50_matrix_f64().unwrap();
# let _ = m;
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 8. UltraHDR / ISO 21496-1 Gain Maps (`ImageBuf` & `gainmap::*`)

- Core gain-map data types (`ImageBuf`, `ImageView`, `GainMapMetadata`, `GainMapColorSpace`, etc.) live at the `zenpixels` / `zenpixels_convert` root; gain-map **conversion, extraction, and resampling APIs** live under `zenpixels_convert::gainmap::*`.
- Cancellable gain-map and whole-image `*_with_pulse` APIs accept `Option<&dyn Pulse>` (from `how-far`, re-exported at `zenpixels_convert::{Pulse, NoPulse, StopOnly}`). Pass **`None`** when no cancellation or progress reporting is needed.
- Always state units explicitly via `gainmap::GainMapApplyConfig::from_headroom_stops(stops)` (log₂ stops) or `from_display_boost_linear(boost)` (linear multiplier, e.g. `2.5×`), and apply with `gainmap::apply_gain_map_with` or `gainmap::apply_gain_map_oriented`.
- Use `ImageBuf::with_gain_map(base, gain_map, metadata, Some(Arc::new(color)))` when `metadata.application_space == GainMapColorSpace::Alternate` (inherits layer orientation; chain `.with_orientation(...)` to replace it). Reassembly uses `ImageBuf::from_parts(primary, groups)` and validates shared orientation. Borrow the primary via `primary()` and find auxiliaries through `groups()` or `gain_map_raster()`.

```rust
use zenpixels_convert::gainmap::{
    GainMapApplyConfig, GainMapExtractConfig, GainMapOrientation, apply_gain_map_oriented,
    apply_gain_map_with, extract_gain_map_only,
};
use zenpixels_convert::{ImageBuf, Orientation, PixelBuf, PixelFormat};

# let sdr_base = PixelBuf::new_signal_white(4, 2, PixelFormat::RGB8_SRGB)?;
# let hdr_alt = PixelBuf::from_typed(vec![2.0f32; 4 * 2 * 3], 4, 2, PixelFormat::RGBF32_LINEAR)?;
let cfg = GainMapExtractConfig::default();
let (gain_map, meta) = extract_gain_map_only(&sdr_base.as_view(), &hdr_alt.as_view(), &cfg, None)?;
let dual = ImageBuf::with_gain_map(sdr_base, gain_map, meta, None)?
    .compose_orientation(Orientation::Rotate90); // O(1) EXIF orientation update

let apply_bake = GainMapApplyConfig::from_display_boost_linear(2.5)
    .with_orientation(GainMapOrientation::Bake);
let hdr_baked = apply_gain_map_with(&dual.as_view(), &apply_bake, None)?;
assert_eq!(hdr_baked.orientation(), Orientation::Identity);

let apply_pass = GainMapApplyConfig::from_display_boost_linear(2.5)
    .with_orientation(GainMapOrientation::Passthrough);
let (hdr_stored, pending_orient) = apply_gain_map_oriented(&dual.as_view(), &apply_pass, None)?;
assert_eq!(pending_orient, Orientation::Rotate90);
# let _ = hdr_stored;
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 9. Content Inspection & Lossless Compaction (`compact`)

Inspect actual pixel data to find whether alpha, chroma, or full U16 precision are needed, and compact without loss (plain free functions — no extension traits to import):

```rust
use zenpixels_convert::{
    AlphaCompaction, AlphaMode, CompactOutcome, PixelBuf, PixelFormat, SampleLayout,
    CompactionReport, compact_in_place, compact_to_buf,
};

# let rgba16_neutral = PixelBuf::new_signal_white(2, 2, PixelFormat::RGBA16_SRGB)?;
# let mut rgba8_opaque = PixelBuf::from_typed(vec![200u8, 100, 50, 255, 10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255], 2, 2, PixelFormat::RGBA8_SRGB)?;
// Inspect & allocating compaction (e.g. neutral opaque RGBA16 -> GRAY8):
let report = CompactionReport::measure(&rgba16_neutral.as_view());
assert_eq!(report.requires_alpha(), Some(false));
assert_eq!(report.requires_chroma(), Some(false));
assert_eq!(report.requires_u16_precision(), Some(false));
let compact = compact_to_buf(&rgba16_neutral.as_view())?.unwrap();
assert_eq!(compact.format().layout(), SampleLayout::GRAY8);

// Zero-reallocation in-place compaction on opaque RGBA8:
// 1. Retag alpha to AlphaMode::Opaque without shifting lanes:
let outcome = compact_in_place(&mut rgba8_opaque, AlphaCompaction::RetagOpaque)?;
assert_eq!(outcome, CompactOutcome::Compacted);
assert_eq!(rgba8_opaque.format().color().alpha(), AlphaMode::Opaque);
assert_eq!(rgba8_opaque.format().layout(), SampleLayout::RGBA8);

// 2. Physically drop unused alpha lane in-place (reusing the same allocation):
let outcome = compact_in_place(&mut rgba8_opaque, AlphaCompaction::DropUnusedLanes)?;
assert!(outcome.is_compacted());
assert_eq!(rgba8_opaque.format().layout(), SampleLayout::RGB8);
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 10. Interop (`rgb`, `imgref`, `image 0.25`)

Enable `features = ["imgref-1", "image-025"]` on `zenpixels` (`rgb` and `imgref`
alias `rgb-08` and `imgref-1` for 0.6; versioned features let future `rgb-09`
and `image-026` coexist additively without breaking `0.6`):

```rust
use imgref::ImgVec;
use rgb::Rgb;
use zenpixels::{ColorSpace, PixelBuf, PixelFormat};

# let buf = PixelBuf::new_signal_white(2, 2, PixelFormat::RGB8_SRGB)?;
// `imgref` round-trip (note `ImgVec::new(pixels, width, height)` and `img[(x_usize, y_usize)]`):
let img_ref = buf.as_view().as_imgref::<Rgb<u8>>()?;
let top_left = img_ref[(0usize, 0usize)];
let owned_img = ImgVec::new(vec![top_left; 4], 2, 2);
let back_from_imgref = PixelBuf::from_imgvec(owned_img, ColorSpace::SRGB)?;

// `image` 0.25 round-trip (propagates CICP color space automatically):
let dyn_img: image::DynamicImage = buf.into_dynamic_image()?;
let back_from_image = PixelBuf::from_dynamic_image(dyn_img.clone())?;
// Or attach an explicit ColorSpace (e.g. Display P3):
let p3_from_image = PixelBuf::from_dynamic_image_with_color(dyn_img, ColorSpace::DISPLAY_P3)?;
# let _ = (back_from_imgref, back_from_image, p3_from_image);
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 11. Quick Glossary

| Term | Meaning in `zenpixels` 0.6 |
|---|---|
| **`whereat::At<E>`** | Error wrapper pairing the typed error `E` with source-location trace frames. Match the inner enum via `*err.error()` (or take `(E, trace)` via `err.decompose()`). |
| **`SampleClaims`** | Proven or caller-asserted content invariants (`all_opaque`, `all_grayscale`, `binary_alpha`, `float`, `depth`). Measured via `view.measure_claims()` / `into_opaque_verified()`, seeded by `PixelBuf::new`/`new_signal_white`/`new_raw_zeroed`, or asserted via `assume_claims` / `with_assumed_claims` / `policy.with_source_claims`. Cleared on mutable access. |
| **`ColorOrigin`** | File-level provenance (`assumed()`, `from_cicp`, `from_icc`, `from_icc_and_cicp`) recording *how the file originally signaled color*, distinct from the buffer's active `ColorSpace`. |
| **`OutputSignaling`** | Encoder signaling policy (`Auto`, `PreserveOrigin`, `CicpOnly`, `IccOnly`, `CicpAndIcc`, `ExplicitIcc`, `Strip`) controlling which CICP/ICC metadata `OutputPlan` emits alongside encoded pixels. |
| **`CICP` / ITU-T H.273** | 4-byte wire code `(color_primaries, transfer_characteristics, matrix_coefficients, full_range)` used in PNG, AVIF, HEIF, JPEG XL, and video. `CicpTag` also supports the 44-byte ICC.1 custom-primaries amendment. |
| **`MatrixCoefficients`** | 1-byte lossless wrapper around an ITU-T H.273 Table 4 matrix code (`BT709`, `BT601`, `BT2020_NCL`, `IDENTITY`, `ICTCP`, or any unknown `from_code(u8)`), attached to `PlanarBuf` / `PlanarView` / `PlanarViewMut`. |
| **`SampleStride`** | Newtype (`SampleStride(n)`) expressing a plane row stride in scalar samples (not bytes) for `Plane*::from_samples_strided`. |
| **`SignalRange`** | Integer code swing: `Full` (`0..=255` / `0..=65535`) vs `Narrow` (video "limited" / studio swing: `16..=235` / `4096..=60160`). |
| **`AlphaMode`** | `None` (no alpha channel), `Opaque` (alpha slot present and logically all-max), `Straight` (unpremultiplied / unassociated), `Premultiplied` (associated), `Undefined` (ignored `RGBx`/`BGRx` padding byte). |
| **`BitPacking`** | How coded integers sit inside `U8`/`U16`/`U32` storage: `Full`, `Lsb { bits }` (`U10_LSB`), `Msb { bits }` (`P010`), or packed-word `Bitfields` (`RGB565`, `RGB10A2`). |
| **`CodePlane`** | Zero-copy borrowed reader (`CodePlaneMut` writer) exposing raw coded integer samples (`0..=1023`, etc.) from bit-packed or multi-component planes without color conversion. |
| **`ChromaSiting`** | Subsampled chroma sample position relative to luma pixels (also called chroma location): `Unknown`, `Center` (JPEG), `Left` (H.264/HEVC/AV1), `TopLeft` (BT.2020), `Top`, `BottomLeft`, `Bottom`. |
| **`Nits` & `DiffuseWhite`** | Typed luminance in cd/m² (`Nits::new_positive(100.0).unwrap()` or const `Nits::new_positive_or_panic(100.0)`). `DiffuseWhite` anchors SDR paper white in HDR workflows (e.g. `DiffuseWhite::BT2408` = `203` cd/m²). |
| **`PeakSource`** | How HDR→SDR tone mapping obtains source peak luminance on whole-image plans: `Measured` (streaming O(1) scan when needed), `Declared` (`MaxCLL` / `MasteringDisplay`), or `Fixed(Nits)`. |
| **`HlgMode`** | Distinguishes `HlgMode::Scene` (scene-referred ARIB STD-B67, representable in 4-byte CICP) from `HlgMode::Display(HlgRendering)` (BT.2100 display-rendered at e.g. `1000` nits; cannot be carried by CICP alone). |
| **`FormatCow<'a>`** | Borrow-or-share `PixelFormat` wrapper inside views (`Borrowed(&'a PixelFormat)` for 0-alloc views vs `Owned(Arc<PixelFormat>)` for dynamic specs). |
| **`try_cow_view_mut` / `make_mut`** | Fallible copy-on-write (CoW) promotion for `PixelBuf` / `PlaneBuf` / `PlanarBuf` backed by immutable external storage (`Arc<[u8]>`, `&'static [u8]`, FFI pools). |


## 0.6: memory, interpretation, and registered image groups

Start with `PixelBuf`/`PixelView` for packed color, `PlanarView` for primary planes,
`RasterView` for either shape, and `ImageView` when auxiliary groups matter.
`Grid<B, L>` is the physical memory layer beneath these aliases. `Raster<B, S, G>`
adds interpretation; the default aliases hide backing, signal and group parameters.

### Narrow once for a hot kernel

```rust
use zenpixels::{PixelBuf, PixelFormat};
let image = PixelBuf::from_typed(vec![[0.25f32, 0.5, 0.75, 1.0]; 8], 4, 2, PixelFormat::RGBAF32_LINEAR)?;
let grid = image.as_view().try_typed_grid::<[f32; 4]>()?;
assert_eq!(std::mem::size_of_val(&grid), 4 * std::mem::size_of::<usize>());
let copy = grid; // Copy: no allocation and no metadata refcount operation.
let row: &[[f32; 4]] = copy.row(1); // Infallible layout access after one check.
assert_eq!(row[0], [0.25, 0.5, 0.75, 1.0]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

That exact four-word proof applies to the typed Grid, not a metadata-bearing Raster.

### Depth and data remain raw

```rust
use zenpixels::{AlphaMode, ChannelOrder, ColorSpace, DepthKind, GridRegistration, GroupRole,
    ImageBuf, ImageSignal, PixelBuf, PixelFormat, SampleLayout, SampleType};
let primary = PixelBuf::new(4, 2, PixelFormat::RGB8_SRGB)?;
let layout = SampleLayout::new(SampleType::F32, ChannelOrder::Generic(1));
let raw_fmt = PixelFormat::new(layout, ColorSpace::untagged(1, AlphaMode::None))?;
let depth: ImageSignal = PixelBuf::from_typed(vec![2.0f32; 8], 4, 2, raw_fmt.clone())?.into();
let mut image = ImageBuf::from_primary(primary);
image.add_group(GroupRole::depth(DepthKind::Linear), GridRegistration::CoSited, depth)?;
let data: ImageSignal = PixelBuf::from_typed(vec![7.0f32; 8], 4, 2, raw_fmt)?.into();
image.add_group(GroupRole::data(7, None), GridRegistration::CoSited, data)?;
assert_eq!(image.as_view().group_count(), 2);
# Ok::<(), Box<dyn std::error::Error>>(())
```

A gain-map image uses `ImageBuf::with_gain_map(base, map, metadata, alternate_color)`.
Both signals can be packed or planar. Smaller maps receive proportional pixel-center
registration. Full-image orientation baking transforms registered groups together;
unregistered groups refuse nonidentity spatial transforms.

### Planar reconstruction, conversion, and direct output

```rust
use zenpixels_convert::*;
let source = PlanarBuf::new_zeroed(37, 29, &[
    PlaneFormat::new(PlaneRole::Y, SampleType::U8),
    PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420(),
    PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420(),
], RowAlign::Tight)?.with_color(ColorSpace::SRGB).with_chroma_siting(ChromaSiting::Center)
  .with_matrix_coefficients(MatrixCoefficients::BT709);
let mut dst = PixelBuf::new(37, 29, PixelFormat::RGBA8_SRGB)?;
ConvertPlan::convert_signal_into_with_options(
    ImageSignalView::Planar(source.as_view()),
    &mut dst,
    &ConvertPolicy::permissive(),
    PeakSource::Measured,
    PlanarReconstructionOptions::bilinear(),
    None,
)?;
assert_eq!(dst.size(), (37, 29));
# Ok::<(), Box<dyn std::error::Error>>(())
```

Bilinear reconstruction retains boundary chroma and clamps only at real frame edges.
It preserves odd crop phase and rejects contradictory duplicated boundary samples.
The direct conversion sink uses `RowPlan::convert_row_at(global_y, ...)`, so ordered
dither retains its phase. A supplied pulse steps per completed output row; the
adapter never completes the parent's phase.

```rust
use zenpixels_convert::*;
use zenpixels_convert::gainmap::GainMapApplyConfig;
let base = PixelBuf::new_signal_white(8, 8, PixelFormat::RGB8_SRGB)?;
let raw_map = PixelFormat::new(SampleLayout::GRAY8, ColorSpace::untagged(1, AlphaMode::None))?;
let map = PixelBuf::from_typed(vec![255u8; 4], 2, 2, raw_map)?;
let image = ImageBuf::with_gain_map(base, map, GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(), None)?;
let view = image.as_view();
let cfg = GainMapApplyConfig::alternate_rendition();
let policy = ConvertPolicy::display_sdr(DiffuseWhite::BT2408, Nits::new_positive(100.0).unwrap());
let mut output = PixelBuf::new_banded(8, 8, PixelFormat::RGBA8_SRGB, BandSizing::RowsPerBand(4))?;
ConvertPlan::convert_image_into_with_gain_map(&view, Some(&cfg), &mut output, &policy)?;
assert_eq!(output.size(), (8, 8));
# Ok::<(), Box<dyn std::error::Error>>(())
```

Forward gain-map streaming requires identity orientation or explicit Passthrough.
Use eager `apply_gain_map_oriented` for nonidentity physical Bake.

### Clipped halo windows

```rust
use zenpixels_convert::*;
let image = PixelBuf::new(4, 20, PixelFormat::RGB8_SRGB)?;
let mut windows = image.strips(8)?.windowed(WindowedConfig::new(8, 2)?)?;
let first = windows.next_window()?.unwrap();
assert_eq!(first.window_start_y, 0);
assert_eq!(first.core_start_y, 0);
assert_eq!(first.window.height(), 10); // Real top edge: no synthetic padding.
# Ok::<(), Box<dyn std::error::Error>>(())
```

`collect_buf` allocates the requested final image; `collect_banded` allocates final
bands. Neither promises constant total memory when the caller chooses to collect.
Lazy intermediate memory scales with producer strip size, lookahead and row taps.

### Borrow P010 decoder words and stream a gain-map rendition

The fourth `PlaneView::from_samples` argument is **stride in scalar samples**,
including interleaved UV components and row padding. `PlaneViewMut::from_samples_mut`
uses the same convention. Code packing remains explicit; P010 means 10-bit codes
in the high bits of u16 words, not unshifted ten-bit integers.

```rust
use zenpixels::*;
use zenpixels_convert::{ConvertPlan, ConvertPolicy, PeakSource, PlanarReconstructionOptions};
use zenpixels_convert::gainmap::GainMapApplyConfig;
let y = [256u16 << 6; 4 * 4];
let uv = [512u16 << 6; 2 * 2 * 2];
let yf = PlaneFormat::new(PlaneRole::Y, SampleType::U16).try_with_packing(BitPacking::P010)?;
let uvf = PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
    .try_with_packing(BitPacking::P010)?.with_subsampling_420();
let base = PlanarView::new(4, 4, &[
    PlaneView::from_samples_strided(&y, 4, 4, SampleStride(4), yf)?,
    PlaneView::from_samples_strided(&uv, 2, 2, SampleStride(4), uvf)?,
])?.with_color(ColorSpace::SRGB).with_chroma_siting(ChromaSiting::Center)
   .with_matrix_coefficients(MatrixCoefficients::BT709);
let map_format = PixelFormat::new(SampleLayout::GRAY8, ColorSpace::untagged(1, AlphaMode::None))?;
let map_samples = [128u8; 4];
let map = PixelView::from_bytes(&map_samples, 2, 2, &map_format)?;
let groups = [PlaneGroupView::new(
    GroupRole::gain_map(GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap(), None),
    GridRegistration::Proportional,
    map,
)];
let image = ImageView::with_groups(base, &groups)?;
assert_eq!(image.size(), (4, 4));
let cfg = GainMapApplyConfig::alternate_rendition();
let policy = ConvertPolicy::permissive();
let rendered = ConvertPlan::convert_image_with_options(
    &image,
    Some(&cfg),
    &formats::RGBAF32_LINEAR,
    &policy,
    PeakSource::Measured,
    PlanarReconstructionOptions::nearest(),
    None,
)?;
let mut windows = rendered.strips(2)?.windowed(WindowedConfig::new(2, 1)?)?;
let first = windows.next_window()?.unwrap();
assert_eq!(first.core.height, 2);
# Ok::<(), Box<dyn std::error::Error>>(())
```

### A typed inner kernel with a strip fallback

```rust
use zenpixels::*;
fn red_sum(grid: TypedGridView<'_, [f32; 4]>) -> f32 {
    (0..grid.height()).flat_map(|y| grid.row(y)).map(|p| p[0]).sum()
}
fn visit(view: &PixelView<'_>) -> Result<f32, At<BufferError>> {
    if let Ok(grid) = view.try_typed_grid::<[f32; 4]>() {
        return Ok(red_sum(grid)); // contiguous fast path, no pixel copy
    }
    let mut strips = view.strips(1)?;
    let mut sum = 0.0;
    while let Some(entry) = strips.next_strip()? {
        sum += red_sum(entry.strip.as_packed().unwrap().try_typed_grid::<[f32; 4]>()?);
    }
    Ok(sum)
}
let image = PixelBuf::from_typed(vec![[0.25f32, 0.5, 0.75, 1.0]; 8],
    4, 2, PixelFormat::RGBAF32_LINEAR)?;
assert_eq!(visit(&image.as_view())?, 2.0);
let mut banded = PixelBuf::new_banded(4, 2, PixelFormat::RGBAF32_LINEAR, BandSizing::RowsPerBand(1))?;
for y in 0..2 {
    banded.row_mut(y).copy_from_slice(image.row(y));
}
assert_eq!(visit(&banded.as_view())?, 2.0);
# Ok::<(), Box<dyn std::error::Error>>(())
```

`TypedGridView`, `TypedGridViewMut` and `TypedGridBuf` name the physical proof,
without color metadata. Typed grids require a whole-pixel stride for multi-row
images, making `as_imgref()` infallible. Use `RowAlign::PixelCache64` for aligned
typed owners. Byte-layout grids and PixelView still
accept arbitrary sample-aligned byte padding; one-row strips can narrow those.
The fallback handles band topology, not pixel-format conversion: incompatible
representations still return an error.

### Read raw auxiliary samples back

```rust
use zenpixels::*;
let mut image = ImageBuf::from_primary(PixelBuf::new(4, 2, PixelFormat::RGB8_SRGB)?);
let depth_fmt = PixelFormat::new(SampleLayout::GRAYF32, ColorSpace::untagged(1, AlphaMode::None))?;
let depth = PixelBuf::from_typed(vec![2.0f32; 8], 4, 2, depth_fmt)?;
image.add_group(GroupRole::depth(DepthKind::Linear), GridRegistration::CoSited, depth)?;
let data_fmt = PixelFormat::new(SampleLayout::new(SampleType::U16, ChannelOrder::Generic(2)),
    ColorSpace::untagged(2, AlphaMode::None))?;
let data = PixelBuf::from_typed(vec![[7u16, 11]; 8], 4, 2, data_fmt)?;
image.add_group(GroupRole::data(7, None), GridRegistration::CoSited, data)?;
let borrowed = image.as_view();
assert_eq!(borrowed.size(), (4, 2));
for group in borrowed.groups_iter() {
    let packed = group.signal().as_packed().unwrap();
    match group.role() {
        GroupRole::Depth { .. } => assert_eq!(packed.try_typed_grid::<f32>()?.row(1), &[2.0; 4]),
        GroupRole::Data { .. } => assert_eq!(packed.try_typed_grid::<[u16; 2]>()?.row(0), &[[7, 11]; 4]),
        _ => {}
    }
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

`GRAYA16` here describes the physical two-word layout only; `RawSignal` gives it
no grayscale or alpha meaning. GroupRole carries the application interpretation.
`as_view()` can allocate descriptors and panic on reservation failure; use
`try_as_view()` for untrusted admission. Neither copies pixel allocations.

### Byte ownership, typed ownership, and imgref

```rust
use zenpixels::*;
let bytes = PixelBuf::from_bytes(vec![1u8, 2, 3, 4, 5, 6], 2, 1, PixelFormat::RGB8_SRGB)?;
assert_eq!(bytes.row(0), &[1, 2, 3, 4, 5, 6]);
let mut pixels = Vec::with_capacity(13); // capacity can exceed active dimensions
pixels.extend_from_slice(&[[1u16, 2, 3]; 4]);
let ptr = pixels.as_ptr();
let cap = pixels.capacity();
let image = PixelBuf::from_typed(pixels, 2, 2, PixelFormat::RGB16_SRGB)?;
let recovered = image.into_vec_zero_copy::<[u16; 3]>().unwrap();
assert_eq!(recovered.as_ptr(), ptr);
assert_eq!(recovered.capacity(), cap);
let img = imgref::ImgRef::new_stride(&recovered[..], 2, 2, 2);
let physical = TypedGridView::from_imgref(img)?; // no color required
assert_eq!(physical.try_as_imgref().unwrap().buf().as_ptr(), ptr);
let rgb_pixels = [rgb::Rgb::new(1u16, 2, 3); 4];
let interpreted = PixelView::from_imgref(
    imgref::ImgRef::new(&rgb_pixels[..], 2, 2), ColorSpace::SRGB)?;
assert_eq!(interpreted.size(), (2, 2));
# Ok::<(), Box<dyn std::error::Error>>(())
```

`from_bytes` treats a byte vector as raw native-endian storage and copies only
when stronger sample alignment requires it. `from_typed` validates element
meaning and preserves exact allocation alignment and spare capacity. A zero-copy
extraction into a different element type can refuse when its alignment or capacity
divisibility differs; `.into_vec()` is the explicit fallible copying alternative.
`Grid::from_imgref_mut` / `as_imgref_mut` preserve exclusive borrows;
`Grid::from_imgvec` adopts owned storage while retaining padded row strides.


### Mutate an erased raster without replacing its descriptors

```rust
use zenpixels::*;
let mut image: ImageSignal = PixelBuf::new(3, 2, PixelFormat::RGB8_SRGB)?.into();
image.as_packed_mut().unwrap().row_mut(1)[0] = 42;
assert_eq!(image.as_packed().unwrap().format(), &PixelFormat::RGB8_SRGB);
assert_eq!(image.size(), (3, 2));
assert_eq!(image.attached_claims(), SampleClaims::NONE);
let mut planes: ImageSignal = PlanarBuf::new_zeroed(3, 2,
    &[PlaneFormat::new(PlaneRole::Y, SampleType::U8)], RowAlign::Tight)?.into();
planes.as_planar_mut().unwrap().planes_mut()[0].row_mut(1)[2] = 99;
assert_eq!(planes.as_planar().unwrap().planes()[0].row(1), &[0, 0, 99]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

These row methods preserve shape, roles, subsampling and interpretation. They
return `None` for the other signal shape, and `OutOfBounds` for invalid row/plane
indices. External immutable owners promote through fallible CoW. Replace a whole
raster through its checked constructors, rather than swapping an interior Grid.
