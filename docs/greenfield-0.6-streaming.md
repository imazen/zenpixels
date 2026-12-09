# 0.6 raster and conversion streaming

`ImageBuf::with_gain_map(base, map, metadata, alternate_color)` accepts packed or
primary-planar rasters. `ImageBuf::as_view()` allocates group descriptors (`try_as_view()` is fallible);
the pixels remain borrowed. Gain-map application reconstructs base and map rows
on demand. `gainmap::bake_image_orientation*` transforms primary and all registered
co-sited/proportional groups, refusing unregistered groups for nonidentity transforms.

`ConvertExt` (alias of `PixelConvertExt`) and `ConvertPlan` provide the unified public
entry points over packed, planar, polymorphic signal, and multi-layer gain-map images.
Under the hood, planar and gain-map conversions use a 1-pass SIMD `planar_simd` fast path
when bit-exact with `RowPlan`, or internal bounded 16-row strip streaming over `StripSource` /
`RewindStripSource` with zero full-frame intermediate buffer.

`StripSource::windowed` and `StripSource::map_err` live directly on `zenpixels::StripSource`
for clipped halo windows and custom error adaptation. `ConvertPlan::convert_image_with_gain_map`,
`ConvertPlan::convert_image_with_options`, `ConvertPlan::convert_gain_map`, and their `*_into*`
sink-writing counterparts stream gain-map reconstruction directly into any `PixelSink`
(`PixelBuf`, `PixelViewMut`, or banded `PixelBuf`), sharing `RowPlan::convert_row_at`,
metadata completion, global ordered-dither phase, and cooperative `Pulse` cancellation.
The numerical row kernels, 1 KiB stack tile, and accelerator function tables are
shared with eager conversion.

One-pass producers may supply 8/16/64-row strips. Scratch grows fallibly to the
largest supplied strip plus required lookahead; resident factories choose about
64 KiB of strip pixels. A full-frame producer strip can require frame-sized
scratch, so choose bounded producer strips when bounding total memory matters.

Borrowed planar descriptors remain inline for 1–3 planes; owned descriptors remain
heap-backed. `Word8` has exact size/alignment 8 on every architecture. On i686,
native u64/f64 vectors have alignment 4 and use `Slab::W4`, preserving the exact
allocation pointer and slack capacity in both directions.

Lazy conversion finalizes metadata identically for identity and nonidentity
strips; identity retains exact source pixels and byte pitch. Converted streams
retain consuming/replay factories whenever their upstream supports them, including
resolved tone-map peaks. Direct lazy gain-map admission requires matching base/map
orientations before applying the shared orientation policy.

Frame declarations may exceed a single allocation's addressable byte extent.
Only row geometry is validated at admission; actual retained chunks and windows
still enforce checked allocation-size limits.
