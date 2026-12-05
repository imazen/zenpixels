# 0.6 raster and conversion streaming

`ImageBuf::with_gain_map(base, map, metadata, alternate_color)` accepts packed or
primary-planar rasters. `ImageBuf::as_view()` allocates group descriptors (`try_as_view()` is fallible);
the pixels remain borrowed. Gain-map application reconstructs base and map rows
on demand. `gainmap::bake_image_orientation*` transforms primary and all registered
co-sited/proportional groups, refusing unregistered groups for nonidentity transforms.

`LazyConvertExt` operates on lending `StripSource` cursors. Use
`src.strips(rows)?.lazy_reconstruct(options)?` for planar reconstruction, then
`lazy_convert(destination, policy, resolved_peak)` for row conversion. Identity
packed conversion returns the exact original row pointers without allocation.
Ordered dithering uses the global frame row index.

`LazyImageExt::lazy_hdr` reads an image's gain-map group. It supports resident
packed or planar maps, and forward base strips. Nonidentity pending orientation
requires `GainMapOrientation::Passthrough`; eager application also supports physical
`Bake`. Measured tone mapping opens a fresh `OpenStripSource` pass only when a
peak is needed, then consumes an `IntoStripSource` cursor for output.

`LazyConvert::pipe_into` invokes `RowPlan::convert_row_at` directly on sink rows.
It shares metadata completion with eager `ImagePlan` and steps the supplied pulse
per completed row without completing the parent's phase. `collect_buf` and
`collect_banded` allocate the final output owner and use the same direct driver.
The numerical row kernels, 1 KiB stack tile, and accelerator function tables are
shared with eager conversion.

One-pass producers may supply 8/16/64-row strips. Scratch grows fallibly to the
largest supplied strip plus required lookahead; resident factories choose about
64 KiB of strip pixels. A full-frame producer strip can require frame-sized
scratch, so choose bounded producer strips when bounding total memory matters.

Borrowed planar descriptors remain inline for 1–5 planes; owned descriptors remain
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
