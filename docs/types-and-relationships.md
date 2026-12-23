# zenpixels 0.6 Type Atlas & Visual Drilldown

Start with an everyday alias. Open the backing/signal/layout parameters only when
you need a stronger proof or a more general pipeline boundary. The
[interactive atlas](types.html) connects these layers; the [guide](guide.md)
contains runnable recipes.

## The two layers

```mermaid
flowchart TD
    Slab[Slab: exact allocation ownership] --> Grid[Grid B,L: physical 2D samples]
    Grid --> Raster[Raster B,S,G: current interpretation]
    Layout[SampleLayout or Typed P] --> Grid
    Signal[Interleaved or Planar] --> Raster
    Color[PixelFormat / ColorSpace / RawSignal] --> Raster
    Raster --> Pixel[PixelBuf / PixelView / PlanarView]
    Raster --> Erased[RasterBuf / RasterView]
    Groups[Groups: GainMap / Depth / Matte / Data] --> Image[ImageBuf / ImageView]
    Raster --> Image
    Erased --> Source[StripSource]
    Source --> Windowed[Windowed: clipped real context]
    Source --> Convert[ConvertPlan / ConvertExt (16-row bounded streaming)]
    Convert --> Sink[convert_into PixelSink]
```

## Everyday aliases and their underlying choices

| Alias | Physical backing | Signal / groups | Typical use |
|---|---|---|---|
| `TypedGridView<'a, P>` / `TypedGridViewMut<'a, P>` | Slice / SliceMut | Grid with Typed<P> | Checked physical rows for kernels |
| `TypedGridBuf<P>` | Owned | Grid with Typed<P> | Own physical typed rows without color |
| `PixelBuf` | Owned | Interleaved runtime layout + PixelFormat | Own packed color samples |
| `PixelView<'a>` / `PixelViewMut<'a>` | Slice / SliceMut | Interleaved + FormatCow | Borrow strided packed pixels |
| `BandedBuf` / `BandedView<'a>` | BandedOwned / Banded | Interleaved + packed format | Large packed images |
| `PlaneBuf` / `PlaneView<'a>` | Owned / Slice | Grid with PlaneFormat | Physical primary component plane |
| `PlanarBuf` / `PlanarView<'a>` | Owned / Slice | Planar + optional color | YCbCr, planar RGB, CMYK |
| `BandedPlanarBuf` / `BandedPlanarView<'a>` | BandedOwned / Banded | Planar | Resident banded primary planes |
| `RasterBuf` / `RasterView<'a>` | AnyOwned / AnyRef | AnySignal, NoGroups | Erase packed/planar topology |
| `ImageBuf` / `ImageView<'a>` | AnyOwned / AnyRef | AnySignal + Groups | Primary plus registered auxiliaries |
| `Strip<'a>` | Slice | AnySignal, NoGroups | One contiguous lending strip |

`AnyRef` erases contiguous versus banded backing without copying pixels. It is
not a promise that the whole raster is contiguous. `into_pixel_view` and
`into_planar_view` narrow a raster only when the requested physical specialization
is possible. Pass strips or regions when a raster crosses physical bands.

## Slab: allocation layout is an ownership contract

<a id="anatomy-of-pixelbuf-and-pixelstorage"></a>

| Variant | Owner | Allocation alignment |
|---|---|---:|
| W1 | Vec&lt;u8&gt; | 1 |
| W2 | WordVec&lt;u16&gt; | 2 |
| W4 | WordVec&lt;u32&gt; | 4 |
| W8 | WordVec&lt;Word8&gt; | 8 |
| Align64 | AlignedSamples | 64 |
| External | ByteStorage owner | Preserved original drop glue |
| ExternalMut | ByteStorageMut owner | Preserved original drop glue |

`Word8([u8; 8])` has size/alignment 8 on every target. Native i686 u64/f64
allocations use W4 because their native alignment is 4. There is no F64 Slab
variant. `PixelStorage` remains an alias of Slab.
`WordVec<T>` keeps a Vec and exact logical byte length; construct a whole-word
payload with `vec.into()`. Byte allocation/truncation exposes precisely the
requested prefix, even for partial words. Strict zero-copy Vec extraction refuses
partial words until explicitly truncated to a whole-word boundary. Original Vec
capacity and deallocation alignment stay intact. Slab occupies 40 B on 64-bit and
20 B on 32-bit targets.


A Vec conversion must preserve **both** original byte capacity and deallocation
alignment. An incidentally aligned u8 pointer cannot become a Vec of u16.
Over-aligned vectors retain their original external mutable owner. Strict
`into_vec_zero_copy` can refuse indivisible slack capacity or a different
allocation alignment; the copying extraction route is a separate choice.

```mermaid
flowchart LR
    VecP["Vec of P"] -->|"adopt_vec checks align and size"| Dispatch{"align_of P"}
    Dispatch -->|"align 1"| W1["Slab::W1 (Vec u8)"]
    Dispatch -->|"align 2"| W2["Slab::W2 (WordVec u16)"]
    Dispatch -->|"align 4"| W4["Slab::W4 (WordVec u32)"]
    Dispatch -->|"align 8"| W8["Slab::W8 (WordVec Word8)"]
    Dispatch -->|"over-aligned"| ExtM["Slab::ExternalMut"]
    W1 -->|"into_vec_zero_copy"| OutP["Exact Vec of P"]
    W2 -->|"into_vec_zero_copy"| OutP
    W4 -->|"into_vec_zero_copy"| OutP
    W8 -->|"into_vec_zero_copy"| OutP
    ExtM -->|"downcast Box"| OutP
```

## Grid: physical storage and a layout dial

`Grid<B, L>` describes active width, height, row stride and the element proof.
`B` selects `Slice`, `SliceMut`, `Owned`, `Banded`, `BandedOwned`, `AnyRef`, or
`AnyOwned`. `L` selects runtime `SampleLayout`, primary `PlaneFormat`, checked
`Typed<P>`, scalar `Samples<S>`, or storage `RawWords<S>`.

```rust
use zenpixels::{PixelBuf, PixelFormat};
let image = PixelBuf::from_typed(vec![[1.0f32, 0.0, 0.0, 1.0]; 6], 3, 2, PixelFormat::RGBAF32_LINEAR)?;
let typed = image.as_view().try_typed_grid::<[f32; 4]>()?;
let copy = typed;
assert_eq!(copy.row(1), &[[1.0, 0.0, 0.0, 1.0]; 3]);
assert_eq!(std::mem::size_of_val(&typed), 4 * std::mem::size_of::<usize>());
# Ok::<(), Box<dyn std::error::Error>>(())
```

This Copy **Grid view** is exactly 32 B on a 64-bit target, 16 B on a 32-bit
target. Typed Raster views retain color and metadata and are larger.
The aliases `TypedGridView<P>`, `TypedGridViewMut<P>` and `TypedGridBuf<P>`
name this layer directly; `.try_typed_grid()` narrows packed or raw data without
manual erasure. Typed multi-row strides are whole pixels, enabling infallible
imgref export; untyped byte layouts retain arbitrary sample-aligned strides. Runtime
casts remain available at dynamic boundaries; typed layout checks move once to
the narrowing operation before a hot loop.

## Raster: signal and interpretation

<a id="drilldown-1-pixelformat-formatcow-samplelayout-colorspace"></a>
<a id="pixelformat-formatcow-and-formats"></a>
<a id="anatomy-of-pixelformat"></a>

`Raster<B, S, G = NoGroups>` combines a Grid-backed signal with one current
interpretation and metadata. `Interleaved<L, C>` and `Planar<C>` select the primary
shape. `RawSignal` explicitly means numerical data without color interpretation.
`AnySignal` erases the packed/planar choice at orchestration boundaries.

- `SampleLayout`: scalar SampleType, ChannelOrder, and BitPacking; physical only.
- `ColorSpace`: current primaries, transfer, range, alpha, ICC, or Untagged meaning.
- `PixelFormat`: a checked packed layout + color pairing.
- `FormatCow` / `ColorCow`: borrowed or owned/shared metadata.
- `ColorOrigin`: original container declarations, which never override active color.
- `HdrMetadata`, `Orientation`, `SampleClaims`: photometry, pending display transform,
  and caller-proven sample facts. Mutable sample access clears cached claims.

### Packed and banded carriers

<a id="drilldown-2-packed-image-carriers-pixelbuf-pixelview-pixelviewmut-pixelstorage-bandedbuf"></a>
<a id="constructing-borrowing-cropping--relabeling"></a>

Everyday packed aliases retain their checked byte-row APIs, typed adapters,
external storage, CoW, and stride-preserving crops. `PixelBuf::into_crop` narrows
an owned extent without copying. Relabeling never performs color conversion.
`BandedBuf` owns bounded physical bands; its PixelSource/PixelSink implementations
let one-shot and bounded streaming conversion write rows without a full packed intermediate.

### Planar carriers and chroma phase

Primary PlaneRole values describe Y/Cb/Cr/CbCr/CrCb, R/G/B, CMYK, and Alpha.
Auxiliary roles do not belong in primary plane lists. Borrowed planar descriptors
stay inline for 1–3 planes; owned descriptors are heap-backed to keep owner
moves compact. Plane crops preserve absolute `crop_origin`, independent strides,
subsampling divisors, siting, matrix, range, alpha and color declarations.

`PlanarReconstructionOptions::bilinear` uses real neighboring chroma. Strip
windows retain the boundary rows needed for exact seam parity, compare duplicated
boundary chroma, and clip only at real frame edges. `PlanarCapturePlan` and
`CaptureScratch` handle the opposite packed-to-planar direction.

## Images and registered auxiliary groups

<a id="duallayerhdrbuf-and-gainmapmetadata"></a>

An `ImageBuf` has one primary `ImageSignal` and zero or more auxiliary groups.

| GroupRole | Meaning |
|---|---|
| GainMap { metadata, alternate_color } | ISO 21496-1 reconstruction parameters |
| Depth { kind } | Linear distance, disparity or unspecified depth |
| Matte { kind } | Selection coverage, foreground or segmentation labels |
| Channel { index, kind, name } | One independently addressable scalar signal |
| Data { id, name } | Application-defined raw data |
| SpotColor / Thermal | Explicit independent auxiliary interpretation |

`GridRegistration::CoSited` means identical coordinates and dimensions.
`Proportional` declares full-extent pixel-center mapping (for smaller gain maps).
`Unregistered` makes no spatial mapping claim. Nontrivial Image crops currently
require co-sited groups; eager image orientation baking supports co-sited and
proportional groups and refuses unregistered groups for nonidentity transforms.

`ImageBuf::as_view()` borrows both pixels and group descriptors without allocating.
Use `GroupRole::channel` when the same kind can occur more than once. For
example, two depth channels can share a name and still have distinct indices.
The index belongs to the image and survives a change in group order. A codec
decides whether indices correspond across frames.

Store these samples in a one-component untagged pixel buffer or a single
full-resolution generic plane. Registration describes the returned grid.
A reduction factor in a file cannot establish that grid after upsampling.
The channel's role does not authorize compositing, color conversion or copying
a potentially private name to another file.

Dynamic `RasterBuf` mutation uses `interleaved_row_bytes_mut(y)` or
`plane_row_bytes_mut(plane, y)`: these return sample bytes, preserve descriptors,
invalidate sample claims and promote immutable external storage fallibly.
Whole-grid replacement is not exposed through mutable references.

```mermaid
flowchart TD
    Primary["Primary Raster (Interleaved or Planar)"] --> Img["ImageBuf / ImageView"]
    GM["GroupRole::GainMap (Proportional or CoSited)"] --> Img
    Depth["GroupRole::Depth (RawSignal, no fake Gray)"] --> Img
    Matte["GroupRole::Matte / SpotColor / Thermal"] --> Img
    Data["GroupRole::Data (RawSignal application tensor)"] --> Img
    Img -->|"primary()"| PrimView["RasterView"]
    Img -->|"groups()"| GrpSlice["PlaneGroup slice"]
    Img -->|"convert_image_with_gain_map()"| HdrStream["ConvertPlan (bounded 16-row stream)"]
```

### Choose the row proof at the boundary

| Need | Proof and limitation |
|---|---|
| Whole typed pixels | `try_typed_grid::<P>()` / Grid `try_typed::<P>()`: exact layout, alignment and whole-pixel multi-row pitch |
| Full-width scalar channels | `try_samples::<S>()`: sample type and unpacked full-width storage |
| Native packed words (P010, RGB565) | `try_raw_words::<S>()`: preserves packing; codes still need explicit extraction |

A byte-strided PixelView may have a pitch not divisible by the pixel size. It is
valid, but cannot prove a multi-row typed pixel grid. Narrow one-row strips for
that kernel, or use runtime byte rows. A view crossing physical bands also cannot
become one contiguous typed grid; process strips inside each fragment. These are
physical layout refusals, independent of color conversion.

## Streaming and conversion contracts

| Type / trait | Job |
|---|---|
| StripSource | One lending forward pass; entry borrow lasts until next source call |
| IntoStripSource | Consume a source handle into a fresh cursor |
| RewindStripSource | Zero-GAT mutable multi-pass strip source with scratch-reusing `rewind()` |
| MapErr | Error-mapping strip source adapter (`StripSource::map_err`) |
| Windowed / WindowedStrip | Clipped context plus the exact non-overlapping output core (`StripSource::windowed`) |
| ConvertExt / ConvertPlan | Unified packed, planar, signal, and gain-map conversion (1-pass SIMD or bounded 16-row streaming) |
| convert_into / convert_*_into | Direct destination-row fusion into any `PixelSink` with metadata and cooperative cancellation |

`StripSource` supplies `.windowed(config)` and `.map_err(f)` directly.
`ConvertPlan::convert_image_with_gain_map` and `ConvertPlan::convert_image_with_options`
stream attached gain-map groups directly into a `PixelBuf` or `PixelSink` (using internal
bounded 16-row streaming and `RewindStripSource` when HDR peak measurement is required).
Ordinary packed conversion and `Windowed` preserve pending `Orientation`; bake it separately
when reordered pixels are wanted. Streaming gain-map application requires `Identity` or
explicit `GainMapOrientation::Passthrough`, with matching base/map orientations.

Resident factories target roughly 64 KiB of strip pixels. External producers can
supply 8/16/64-row strips; reusable scratch grows fallibly to their largest strip.
Lookahead and resampling add row/tap memory. A frame-sized producer chunk can
require frame-sized retention: “no full-frame intermediate” assumes bounded
producer strips. `collect_buf` and `collect_banded` deliberately allocate the
requested final output owner; `pipe_into` uses caller-owned output.

```mermaid
flowchart LR
    Src["PixelView / PlanarView / ImageView"] -->|"ConvertExt::convert_to / ConvertPlan"| Conv["1-pass SIMD or internal 16-row bounded streaming"]
    Src -->|"strips(n).windowed(cfg)"| Win["Windowed (clipped halo rows)"]
    Conv -->|"convert_into / convert_*_into"| Sink["PixelSink (PixelBuf / BandedBuf / encoder)"]
```

### Policy → plan → execute

`ConvertPolicy::lossless` refuses unapproved depth, alpha, gamut and range loss.
`RowPlan` executes rows with a 1 KiB stack tile; `ImagePlan` owns planning and
optional measured-peak passes through erased PixelSource/PixelSink drivers.
`OutputPlan` negotiates encoder output and matching ICC/CICP signaling.
`ColorServices` binds explicit CMS and tone-mapper capabilities. Accelerator
function-pointer bundles select existing SIMD kernels without cloning numerical
loops per source carrier. Dynamic pipeline wrappers terminate at concrete drivers.

[Guide](guide.md) · [ELI5](eli5.md) · [Speed and size](speed-and-size.md)
