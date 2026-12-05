# 0.6 raster and conversion streaming

`ImageBuf::with_gain_map(base, map, metadata, alternate_color)` accepts packed or
primary-planar rasters. `ImageBuf::as_view()` fallibly allocates group descriptors;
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

For a one-pass lending source, lookahead must retain an input strip after its
borrow expires. Buffered adapters therefore refuse input/output strips larger
than `max(64 KiB, width * 32)` active bytes with `UnsupportedRoute` before copying.
Replayable gain-map factories request one-row strips, keeping lookahead bounded.
An oversized packed input can still go straight through identity conversion or
`LazyConvert::pipe_into`, which allocates no intermediate output strip. Callers
with larger planar producer chunks must request bounded producer strips first.

Borrowed planar descriptors remain inline for 1–5 planes; owned descriptors remain
heap-backed. `Word8` has exact size/alignment 8 on every architecture. On i686,
native u64/f64 vectors have alignment 4 and use `Slab::W4`, preserving the exact
allocation pointer and slack capacity in both directions.
