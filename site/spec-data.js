/* Shared locked-in zenpixels 0.6 greenfield specification across 6 domain tabs.
 * Consumed by site/architecture.html.
 */
(function () {
  const EDGE_STYLE = {
    flows:    { color: '#f6c85f', dash: '',    label: 'leases / feeds →' },
    owns:     { color: '#f6c85f', dash: '',    label: 'leases / feeds →' },
    borrows:  { color: '#35d893', dash: '6 4', label: 'borrows / 0-copy' },
    converts: { color: '#ff5a9c', dash: '',    label: 'plans / converts →' },
  };

  const TABS = [
    {
      id: 'color',
      num: '01',
      label: 'Color & Metadata',
      accent: '#f6c85f',
      defaultNode: 'PixelFormat',
      headline: 'What sample numbers mean right now vs what the container claimed',
      oneLiner: 'Physical memory layout (SampleLayout / PlaneFormat) and active interpretation (ColorSpace) pair into checked descriptors. Public FormatCow and ColorCow are gone: views accept PixelFormat or &PixelFormat directly without entangling lifetimes.',
      visualStrip: [
        { k: 'Physical Bytes', v: 'SampleLayout (4 B Copy): SampleType + ChannelOrder + BitPacking', c: '#f6c85f' },
        { k: 'Active Meaning', v: 'ColorSpace (32 B enum): Rgb | Gray | Oklab | Xyz | Cmyk | Icc | Untagged', c: '#35d893' },
        { k: 'No Public *Cow', v: 'Views take PixelFormat or &PixelFormat directly (0 heap alloc, \'a = pixel bytes only)', c: '#c27bff' },
        { k: 'Mutable Safety', v: 'SampleClaims (all_opaque / ExactDepth / FloatClaims): cleared automatically on &mut', c: '#ff5a9c' },
      ],
      flowchart: {
        title: 'Flowchart · How color & metadata flow through a frame',
        steps: [
          { tag: '1 · Decode', title: 'Container headers', desc: 'Store file ICC/CICP untouched in ColorOrigin, HDR caps in HdrMetadata, EXIF 1..=8 in Orientation.', target: 'ColorOrigin' },
          { tag: '2 · Active', title: 'Tag active samples', desc: 'Interleaved uses PixelFormat { SampleLayout, ColorSpace }; planar uses PlaneFormat + ColorSpace.', target: 'PixelFormat' },
          { tag: '3 · Mutate', title: 'Auto-safe claims', desc: 'SampleClaims accelerate opaque/float fast paths and clear automatically on any bare &mut borrow.', target: 'SampleClaims' },
          { tag: '4 · Encode', title: 'Atomic signaling', desc: 'ColorSpace::project_cicp() or OutputPlan emits CICP/ICC guaranteed to match encoded bytes.', target: 'ColorSpace' },
        ],
      },
      height: 316,
      lanes: [
        { y: 12,  h: 152, label: 'INTERLEAVED VS PLANAR DESCRIPTORS — SHARED PHYSICAL LAYOUT (zenpixels)', color: '#f6c85f' },
        { y: 176, h: 128, label: 'CARRIER METADATA SIDECARS — ATTACHED TO PIXEL* / PLANAR* / IMAGE* (zenpixels)', color: '#c27bff' },
      ],
      nodes: [
        { uid: 'PixelFormat', id: 'PixelFormat',  x: 24,  y: 38,  w: 408, h: 112, sub: 'interleaved shipping label' },
        { uid: 'pf_sl',       id: 'SampleLayout', x: 38,  y: 74,  w: 182, h: 64,  parent: 'PixelFormat', sub: 'Type + Order + Pack' },
        { uid: 'ColorSpace',  id: 'ColorSpace',   x: 234, y: 74,  w: 184, h: 64,  parent: 'PixelFormat', sub: 'Rgb | Gray | Oklab | Icc' },
        { uid: 'PlaneFormat', id: 'PlaneFormat',  x: 448, y: 38,  w: 408, h: 112, sub: 'single-plane descriptor' },
        { uid: 'pl_sl',       id: 'SampleLayout', x: 462, y: 74,  w: 182, h: 64,  parent: 'PlaneFormat', sub: 'SampleType + BitPacking' },
        { uid: 'pl_stride',   id: 'SampleStride', x: 658, y: 74,  w: 184, h: 64,  parent: 'PlaneFormat', sub: 'Role + Subsample (hx, vy)' },
        { uid: 'ColorOrigin', id: 'ColorOrigin',  x: 24,  y: 210, w: 196, h: 60,  sub: 'File ICC / CICP claim' },
        { uid: 'HdrMetadata', id: 'HdrMetadata',  x: 236, y: 210, w: 196, h: 60,  sub: 'CLLI + MDCV + White' },
        { uid: 'Orientation', id: 'Orientation',  x: 448, y: 210, w: 196, h: 60,  sub: 'D4 pending EXIF op' },
        { uid: 'SampleClaims',id: 'SampleClaims', x: 660, y: 210, w: 196, h: 60,  sub: 'Opaque / Depth / Float' },
      ],
      containment: [
        ['PixelFormat', 'SampleLayout', 'layout()'],
        ['PixelFormat', 'ColorSpace', 'color()'],
        ['PlaneFormat', 'SampleLayout', 'sample() + packing()'],
        ['PlaneFormat', 'SampleStride', 'role + subsampling'],
      ],
      edges: [
        ['ColorSpace', 'ColorOrigin', 'borrows', 'project_cicp()'],
        ['ColorSpace', 'HdrMetadata', 'flows', 'DiffuseWhite / HLG'],
      ],
    },
    {
      id: 'interleaved',
      num: '02',
      label: 'Interleaved',
      accent: '#35d893',
      defaultNode: 'PixelBuf',
      headline: 'Concrete PixelBuf with intrinsic 16 MiB bands, zero-Box pools & typed grids',
      oneLiner: 'PixelBuf is a concrete ~136 B struct with intrinsic horizontal band support (0 B struct bloat — deleting BandedBuf / BandedView). BufferPool hands out 64B-aligned PooledSamples inside opaque PixelStorage with zero Box::new and in-place try_reconfigure() for tail strips.',
      visualStrip: [
        { k: 'Intrinsic Bands', v: 'PixelBuf::new_banded() splits >16 MiB frames with 0 B struct bloat (no BandedBuf type)', c: '#35d893' },
        { k: 'Zero-Box Pool', v: 'BufferPool → 64 B-aligned PooledSamples inside PixelStorage (0 Box::new per lease)', c: '#f6c85f' },
        { k: 'In-Place Reuse', v: 'buf.try_reconfigure(w, 8, align, fmt) reuses 16-row strip capacity on frame tail', c: '#c27bff' },
        { k: 'Typed Raw Grid', v: 'TypedGridBuf<T> holds color-free f32 diffmaps & kernel buffers without fake ColorSpace', c: '#ff5a9c' },
      ],
      flowchart: {
        title: 'Flowchart · Allocating & reusing interleaved buffers',
        steps: [
          { tag: '1 · Pool', title: 'Repeated strips/frames?', desc: 'Use BufferPool::checkout_pixel_buf(w, h, RowAlign::Simd64, fmt) for 0-Box 64B reuse.', target: 'BufferPool' },
          { tag: '2 · Size', title: 'Frame > 16 MiB?', desc: 'Call PixelBuf::new_banded(w, h, fmt, BandSizing::DEFAULT_16_MIB) — same concrete type!', target: 'BandSizing' },
          { tag: '3 · Color?', title: 'Raw numeric grid?', desc: 'Use TypedGridBuf<T> for color-free f32 diffmaps or kernel scratch (shares PixelStorage).', target: 'TypedGridBuf' },
          { tag: '4 · Identity', title: 'Zero-copy output?', desc: 'Return PixelCow::Borrowed on match or PixelCow::Owned(PixelBuf) when converted.', target: 'PixelCow' },
        ],
      },
      height: 332,
      lanes: [
        { y: 12,  h: 108, label: 'ZERO-BOX POOLING, ALIGNMENT & GEOMETRY CONTROLS (zenpixels)', color: '#35d893' },
        { y: 132, h: 188, label: 'CONCRETE INTERLEAVED OWNERS — REPEATED PIXELSTORAGE & SUM VARIANTS (zenpixels)', color: '#f6c85f' },
      ],
      nodes: [
        { uid: 'BufferPool',  id: 'BufferPool',   x: 24,  y: 44,  w: 220, h: 60, sub: '64B 0-Box strip / frame pool' },
        { uid: 'RowAlign',    id: 'RowAlign',     x: 260, y: 44,  w: 188, h: 60, sub: 'Tight | Simd32 | Simd64' },
        { uid: 'BandSizing',  id: 'BandSizing',   x: 464, y: 44,  w: 192, h: 60, sub: '16 MiB / rows_per_band' },
        { uid: 'PixelRect',   id: 'PixelRect',    x: 672, y: 44,  w: 184, h: 60, sub: '{ x, y, w, h } O(1) crop' },
        { uid: 'PixelBuf',    id: 'PixelBuf',     x: 24,  y: 166, w: 304, h: 140, sub: '1 slab or 16 MiB bands' },
        { uid: 'pb_storage',  id: 'PixelStorage', x: 38,  y: 204, w: 132, h: 88,  parent: 'PixelBuf', sub: 'Vec | Pool | Bands' },
        { uid: 'pb_fmt',      id: 'PixelFormat',  x: 182, y: 204, w: 132, h: 88,  parent: 'PixelBuf', sub: 'Layout + Color' },
        { uid: 'TypedGridBuf',id: 'TypedGridBuf', x: 344, y: 166, w: 224, h: 140, sub: 'color-free T grid' },
        { uid: 'tg_storage',  id: 'PixelStorage', x: 358, y: 204, w: 196, h: 88,  parent: 'TypedGridBuf', sub: 'Aligned raw T slab' },
        { uid: 'PixelCow',    id: 'PixelCow',     x: 584, y: 166, w: 272, h: 140, sub: 'Borrowed | Owned' },
        { uid: 'cow_view',    id: 'PixelView',    x: 598, y: 204, w: 116, h: 88,  parent: 'PixelCow', sub: 'Borrowed' },
        { uid: 'cow_buf',     id: 'PixelBuf',     x: 726, y: 204, w: 116, h: 88,  parent: 'PixelCow', sub: 'Owned' },
      ],
      containment: [
        ['PixelBuf', 'PixelStorage', 'single or band slabs'],
        ['PixelBuf', 'PixelFormat', 'active format'],
        ['TypedGridBuf', 'PixelStorage', 'raw typed slab'],
        ['PixelCow', 'PixelView', 'Borrowed variant'],
        ['PixelCow', 'PixelBuf', 'Owned variant'],
      ],
      edges: [
        ['BufferPool', 'pb_storage', 'flows', '0-Box PooledSamples'],
        ['PixelBuf', 'TypedGridBuf', 'converts', 'into_typed_grid'],
      ],
    },
    {
      id: 'planar',
      num: '03',
      label: 'Planar',
      accent: '#35d893',
      defaultNode: 'PlanarBuf',
      headline: 'Unified PlaneBuf, inline PlanarView, shared video slabs & intrinsic co-bands',
      oneLiner: 'PlaneBuf unifies raw 2D single planes and component planes (Y, Cb, Cr, CbCr, Depth, Matte, Generic(u16)) with intrinsic bands. PlanarBuf holds 1..=255 planes (1..=3 stack-inline, 0 alloc; >5 heap-spilled) with intrinsic co-banded caching and single-slab SharedAlignedSlab pooling.',
      visualStrip: [
        { k: 'Shared Video Slab', v: '1 Arc<PooledSamples> backs Y+U+V via 64B byte_offset; returns to pool on last drop', c: '#f6c85f' },
        { k: 'Unified PlaneBuf', v: 'Replaces GridBuf + PlaneBuf + BandedPlaneBuf with one concrete struct + 4-arg tight ctor', c: '#35d893' },
        { k: 'Intrinsic Co-Bands', v: 'PlanarBuf::new_banded aligns band rows to max_subsampling_y (0.5x RGB RAM for 4:2:0)', c: '#c27bff' },
        { k: 'N-Bit Precision', v: 'PlaneFormat + CodePlane inspect U10_LSB / U12_LSB / P010 without silent shifts', c: '#ff5a9c' },
      ],
      flowchart: {
        title: 'Flowchart · Video & multi-plane YCbCr lifecycle',
        steps: [
          { tag: '1 · Alloc', title: '1 slab for Y+U+V', desc: 'BufferPool::checkout_planar_with() or StorageBudget slices 1 slab at 64B byte_offsets.', target: 'SharedAlignedSlab' },
          { tag: '2 · Pack', title: 'Wrap in PlanarBuf', desc: 'Holds 1..=3 PlaneBufs stack-inline (spills >3 to Box<[T]>) + chroma siting, matrix, crop phase.', target: 'PlanarBuf' },
          { tag: '3 · Raw N-bit', title: 'Skip color math?', desc: 'Call as_code_plane() -> CodePlane for bit-exact 10/12-bit U10_LSB / P010 access.', target: 'CodePlane' },
          { tag: '4 · Bands', title: 'Stream slabs', desc: 'Call .bands() -> PlaneBandView with infallible stride_bytes() for SIMD loops.', target: 'PlaneBandView' },
        ],
      },
      height: 356,
      lanes: [
        { y: 12,  h: 108, label: 'SHARED VIDEO SLABS, STRIDES & N-BIT CODE VIEWS (zenpixels)', color: '#f6c85f' },
        { y: 132, h: 212, label: 'MULTI-PLANE CONTAINER & CONTIGUOUS BAND VIEW (zenpixels)', color: '#35d893' },
      ],
      nodes: [
        { uid: 'SharedAlignedSlab', id: 'SharedAlignedSlab', x: 24,  y: 44,  w: 266, h: 60, sub: '1 Arc<PooledSamples> Y+U+V' },
        { uid: 'SampleStride',      id: 'SampleStride',      x: 306, y: 44,  w: 268, h: 60, sub: 'Explicit padded sample pitch' },
        { uid: 'CodePlane',         id: 'CodePlane',         x: 590, y: 44,  w: 266, h: 60, sub: 'Checked N-bit integer codes' },
        { uid: 'PlanarBuf',         id: 'PlanarBuf',         x: 24,  y: 166, w: 568, h: 164, sub: '1..=3 inline planes + co-bands' },
        { uid: 'PlanarLayout',      id: 'PlanarLayout',      x: 38,  y: 206, w: 168, h: 110, parent: 'PlanarBuf', sub: 'Siting + Matrix + Crop' },
        { uid: 'PlaneBuf',          id: 'PlaneBuf',          x: 220, y: 204, w: 358, h: 114, parent: 'PlanarBuf', sub: '1..=3 single or banded planes' },
        { uid: 'pb_pfmt',           id: 'PlaneFormat',       x: 234, y: 242, w: 160, h: 64,  parent: 'PlaneBuf',  sub: 'Role + Type + Pack' },
        { uid: 'pb_pstore',         id: 'PixelStorage',      x: 406, y: 242, w: 158, h: 64,  parent: 'PlaneBuf',  sub: 'Slab | Shared | Bands' },
        { uid: 'PlaneBandView',     id: 'PlaneBandView',     x: 608, y: 166, w: 248, h: 164, sub: 'infallible band slab' },
        { uid: 'pbv_fmt',           id: 'PlaneFormat',       x: 622, y: 206, w: 220, h: 110, parent: 'PlaneBandView', sub: '&[u8] + stride + Role' },
      ],
      containment: [
        ['PlanarBuf', 'PlanarLayout', 'siting + matrix + phase'],
        ['PlanarBuf', 'PlaneBuf', '1..=3 primary planes'],
        ['PlaneBuf', 'PlaneFormat', 'role + BitPacking'],
        ['PlaneBuf', 'PixelStorage', 'backing slab'],
        ['PlaneBandView', 'PlaneFormat', 'infallible slab + format'],
      ],
      edges: [
        ['SharedAlignedSlab', 'PlaneBuf', 'flows', 'Y/U/V byte_offset'],
        ['PlaneBuf', 'PlaneBandView', 'borrows', 'bands() slab view'],
        ['PlaneBuf', 'CodePlane', 'borrows', 'as_code_plane()'],
      ],
    },
    {
      id: 'groups',
      num: '04',
      label: 'Groups',
      accent: '#c27bff',
      defaultNode: 'GainMapView',
      headline: 'Zero-alloc static gain maps + unified ImageBuf / ImageView sidecars',
      oneLiner: 'GainMapImage and GainMapView<\'a> statically guarantee base + gain map over packed OR planar ImageSignal layers with 0 heap allocation. ImageBuf / ImageView<\'a> replace Raster* and carry GainMap + Depth + Matte + Thermal sidecars with infallible zero-alloc borrowing.',
      visualStrip: [
        { k: 'Static Gain Map', v: 'GainMapView<\'a> borrows packed/planar base + map + Option<ColorSpace> (0 Vec alloc)', c: '#c27bff' },
        { k: 'Zero-Alloc ImageView', v: 'image_buf.as_view() borrows &[PlaneGroupBuf]; stack &[PlaneGroupView] needs 0 heap allocs', c: '#35d893' },
        { k: 'No Raster* Types', v: 'ImageSignal { Packed, Planar } + ImageBuf replace Raster<B, S, G> / RasterBuf / RasterView', c: '#f6c85f' },
        { k: 'Registration', v: 'CoSited (lockstep crop), Proportional (1/4-res gain map / disparity), or Unregistered', c: '#ff5a9c' },
      ],
      flowchart: {
        title: 'Flowchart · Choosing GainMapView vs ImageBuf',
        steps: [
          { tag: '1 · 95% HDR', title: 'Base + Gain Map only?', desc: 'Use GainMapImage (owned) or GainMapView (0 Vec allocs) — accepts packed OR planar base.', target: 'GainMapView' },
          { tag: '2 · Sidecars', title: 'Depth, Matte, Thermal?', desc: 'Use ImageBuf holding primary ImageSignal + Vec<PlaneGroupBuf> auxiliaries.', target: 'ImageBuf' },
          { tag: '3 · Mapping', title: 'How do grids align?', desc: 'Tag CoSited (1:1 lockstep crop), Proportional (1/4-res gain/disparity), or Unregistered.', target: 'GridRegistration' },
          { tag: '4 · Borrow', title: 'Zero-alloc extract', desc: 'image.as_view().gain_map() yields Option<GainMapView> in O(1) with 0 heap allocs.', target: 'GainMapMetadata' },
        ],
      },
      height: 360,
      lanes: [
        { y: 12,  h: 148, label: 'ZERO-ALLOC STATIC GAIN MAPS — REPEATED SIGNAL & METADATA (zenpixels)', color: '#c27bff' },
        { y: 172, h: 176, label: 'MULTI-AUXILIARY CROSS-CODEC CONTAINERS: HEIC ↔ AVIF ↔ JXL (zenpixels)', color: '#f6c85f' },
      ],
      nodes: [
        { uid: 'GainMapImage', id: 'GainMapImage',    x: 24,  y: 38,  w: 408, h: 108, sub: 'owned base + map pair' },
        { uid: 'gmi_sig',      id: 'ImageSignalView', x: 38,  y: 74,  w: 182, h: 60,  parent: 'GainMapImage', sub: 'base + map signals' },
        { uid: 'gmi_meta',     id: 'GainMapMetadata', x: 234, y: 74,  w: 184, h: 60,  parent: 'GainMapImage', sub: 'Copy ISO 21496-1' },
        { uid: 'GainMapView',  id: 'GainMapView',     x: 448, y: 38,  w: 408, h: 108, sub: '0-alloc borrowed pair' },
        { uid: 'gmv_sig',      id: 'ImageSignalView', x: 462, y: 74,  w: 182, h: 60,  parent: 'GainMapView',  sub: '0-alloc base + map' },
        { uid: 'gmv_meta',     id: 'GainMapMetadata', x: 658, y: 74,  w: 184, h: 60,  parent: 'GainMapView',  sub: 'Copy ISO 21496-1' },
        { uid: 'ImageBuf',     id: 'ImageBuf',        x: 24,  y: 198, w: 832, h: 138, sub: 'primary ImageSignal + registered auxiliaries' },
        { uid: 'ib_sig',       id: 'ImageSignalView', x: 38,  y: 236, w: 204, h: 88,  parent: 'ImageBuf', sub: 'primary Packed | Planar' },
        { uid: 'PlaneGroupBuf',id: 'PlaneGroupBuf',   x: 258, y: 234, w: 584, h: 90,  parent: 'ImageBuf', sub: '0..N sidecars (each owns ImageSignal)' },
        { uid: 'GroupRole',    id: 'GroupRole',       x: 274, y: 268, w: 268, h: 46,  parent: 'PlaneGroupBuf', sub: 'GainMap | Depth | Matte | Thermal' },
        { uid: 'GridRegistration', id: 'GridRegistration', x: 558, y: 268, w: 268, h: 46, parent: 'PlaneGroupBuf', sub: 'CoSited | Proportional | Unregistered' },
      ],
      containment: [
        ['GainMapImage', 'ImageSignalView', 'owned base + map'],
        ['GainMapImage', 'GainMapMetadata', 'exact fractions'],
        ['GainMapView', 'ImageSignalView', 'borrowed base + map'],
        ['GainMapView', 'GainMapMetadata', 'Copy metadata'],
        ['ImageBuf', 'ImageSignalView', 'primary signal'],
        ['ImageBuf', 'PlaneGroupBuf', 'registered auxiliaries'],
        ['PlaneGroupBuf', 'GroupRole', 'auxiliary meaning'],
        ['PlaneGroupBuf', 'GridRegistration', 'spatial mapping'],
      ],
      edges: [
        ['GainMapImage', 'GainMapView', 'borrows', 'as_view() (0 alloc)'],
        ['GainMapImage', 'ImageBuf', 'converts', 'From<GainMapImage>'],
        ['ImageBuf', 'GainMapView', 'borrows', 'as_view().gain_map()'],
      ],
    },
    {
      id: 'views',
      num: '05',
      label: 'Views',
      accent: '#83efc0',
      defaultNode: 'PixelView',
      headline: 'Scanline-first .rows() / .bands(), covariant views & 32B SIMD kernel proofs',
      oneLiner: 'Every borrowed view is concrete and covariant in \'a. Callers iterate active scanlines via .rows() / .rows_mut() (zero-branch across bands, padding stripped), stream slabs via .bands() (infallible BandView stride), or opt into flat 2D slabs via .as_strided() -> Option<(&[u8], usize)> or 32B Copy TypedGridView<T>.',
      visualStrip: [
        { k: 'Scanline-First', v: '.rows() / .rows_mut() strips padding, handles unpadded tails, crosses bands at 0 div cost', c: '#35d893' },
        { k: 'Infallible Bands', v: '.bands() yields BandView<\'a> with infallible as_bytes() + stride_bytes() (1 or N slabs)', c: '#f6c85f' },
        { k: '32 B Kernel View', v: 'TypedGridView<\'a, T>: &[u8] + stride + u32 w/h = 32 B Copy; fixes Simd64 RGB widths', c: '#c27bff' },
        { k: 'Coupled Stride', v: '.as_strided() -> Option<(&[u8], usize)> & .with_format(spec) replace raw stride_bytes()', c: '#ff5a9c' },
      ],
      flowchart: {
        title: 'Flowchart · Reading pixels without stride bugs',
        steps: [
          { tag: '1 · Default', title: 'Row-by-row loop?', desc: 'Call view.rows() / view.rows_mut() — strips padding, works identically on 1 or N bands.', target: 'RowsIter' },
          { tag: '2 · Slab', title: 'Need contiguous slab?', desc: 'Loop for band in view.bands() -> BandView with infallible as_bytes() + stride_bytes().', target: 'BandView' },
          { tag: '3 · SIMD', title: 'Inner typed kernel?', desc: 'Call band.try_typed_grid::<[f32;4]>() -> 32B Copy TypedGridView (handles Simd64 odd widths).', target: 'TypedGridView' },
          { tag: '4 · Stream', title: 'Lending pipeline?', desc: 'StripEntry delivers start_y + Strip { Packed(BandView) | Planar(PlanarView) }.', target: 'StripEntry' },
        ],
      },
      height: 388,
      lanes: [
        { y: 12,  h: 204, label: 'COVARIANT BORROWED VIEWS, INFALLIBLE BANDS & SCANLINE ITERATORS (zenpixels)', color: '#35d893' },
        { y: 228, h: 148, label: '32B COPY SIMD KERNEL PROOF & STREAMING STRIP ENVELOPE (zenpixels)', color: '#f6c85f' },
      ],
      nodes: [
        { uid: 'ImageView',       id: 'ImageView',       x: 24,  y: 36,  w: 580, h: 168, sub: '0-alloc primary + &[PlaneGroup*]' },
        { uid: 'ImageSignalView', id: 'ImageSignalView', x: 38,  y: 70,  w: 552, h: 122, parent: 'ImageView',       sub: 'Packed(PixelView) | Planar(PlanarView)' },
        { uid: 'PixelView',       id: 'PixelView',       x: 54,  y: 106, w: 196, h: 74,  parent: 'ImageSignalView', sub: '.rows() .bands() .as_strided()' },
        { uid: 'PlanarView',      id: 'PlanarView',      x: 266, y: 104, w: 308, h: 78,  parent: 'ImageSignalView', sub: 'inline 1..=3 planes' },
        { uid: 'PlaneView',       id: 'PlaneView',       x: 280, y: 136, w: 280, h: 36,  parent: 'PlanarView',      sub: '4-arg tight | strided plane' },
        { uid: 'BandView',        id: 'BandView',        x: 620, y: 36,  w: 236, h: 76,  sub: 'Infallible slab + stride_bytes()' },
        { uid: 'RowsIter',        id: 'RowsIter',        x: 620, y: 128, w: 236, h: 76,  sub: 'Rows / RowsMut active scanlines' },
        { uid: 'TypedGridView',   id: 'TypedGridView',   x: 24,  y: 254, w: 344, h: 110, sub: '32B Copy SIMD kernel proof' },
        { uid: 'tgv_stride',      id: 'SampleStride',    x: 38,  y: 290, w: 316, h: 62,  parent: 'TypedGridView',   sub: '&[u8] + stride_bytes + u32 w/h' },
        { uid: 'StripEntry',      id: 'StripEntry',      x: 384, y: 254, w: 472, h: 110, sub: 'start_y: u32 + Strip<\'a>' },
        { uid: 'Strip',           id: 'Strip',           x: 398, y: 286, w: 444, h: 68,  parent: 'StripEntry',      sub: 'Packed | Planar variants' },
        { uid: 'st_band',         id: 'BandView',        x: 412, y: 316, w: 198, h: 30,  parent: 'Strip',           sub: 'Packed' },
        { uid: 'st_planar',       id: 'PlanarView',      x: 626, y: 316, w: 202, h: 30,  parent: 'Strip',           sub: 'Planar' },
      ],
      containment: [
        ['ImageView', 'ImageSignalView', 'primary + &[Group]'],
        ['ImageSignalView', 'PixelView', 'Packed variant'],
        ['ImageSignalView', 'PlanarView', 'Planar variant'],
        ['PlanarView', 'PlaneView', 'inline 1..=3'],
        ['TypedGridView', 'SampleStride', 'byte stride proof'],
        ['StripEntry', 'Strip', 'start_y + strip'],
        ['Strip', 'BandView', 'Packed variant'],
        ['Strip', 'PlanarView', 'Planar variant'],
      ],
      edges: [
        ['PixelView', 'BandView', 'borrows', 'bands() / bands_mut()'],
        ['PixelView', 'RowsIter', 'borrows', 'rows() / rows_mut()'],
        ['BandView', 'TypedGridView', 'borrows', 'try_typed_grid()'],
        ['PlaneView', 'TypedGridView', 'borrows', 'try_raw_word_grid()'],
      ],
    },
    {
      id: 'conversions',
      num: '06',
      label: 'Conversions',
      accent: '#ff5a9c',
      defaultNode: 'PixelPlan',
      headline: 'Explicit PixelPlan + ConvertPlan + zero-GAT streaming, fan-out & rewind',
      oneLiner: 'ImagePlan is renamed to PixelPlan for packed pixels, joined by ConvertPlan for dynamic ImageView/PlanarView orchestration. ConvertPolicy defaults to lossless(), &\'a T: IntoStripSource provides lock-free fan-out, and RewindStripSource replaces GAT OpenStripSource.',
      visualStrip: [
        { k: 'Honest Naming', v: 'PixelPlan converts packed PixelBuf/PixelView; ConvertPlan routes ImageView + Planar + GainMap', c: '#ff5a9c' },
        { k: 'Concurrent Fan-Out', v: '(&cached_planar).strips() spawns lock-free parallel srcset cursors (0 GATs)', c: '#35d893' },
        { k: 'Mutable Rewind', v: 'RewindStripSource::rewind(&mut self) checks info() first; supports TempFile & Read+Seek', c: '#c27bff' },
        { k: 'Symmetric Planar', v: 'Unified ConvertExt / ConvertPlan (1-pass planar SIMD + internal 16-row bounded streaming)', c: '#f6c85f' },
      ],
      flowchart: {
        title: 'Flowchart · Picking the right conversion engine',
        steps: [
          { tag: '1 · Policy', title: 'Set permission gate', desc: 'Start from ConvertPolicy::lossless() (safe default) or display_sdr() + ColorServices.', target: 'ConvertPolicy' },
          { tag: '2 · Encode', title: 'Targeting an encoder?', desc: 'Use OutputPlan::adapt_for_encode(&SUPPORTED) -> 0-copy PixelCow::Borrowed + CICP/ICC.', target: 'OutputPlan' },
          { tag: '3 · Eager', title: 'Row, Packed, or Image?', desc: 'RowPlan (parallel rows), PixelPlan (packed), or ConvertPlan (ImageView/Planar/GainMap).', target: 'ConvertPlan' },
          { tag: '4 · Stream', title: 'Bounded RAM / Video?', desc: 'Stream via StripSource / RewindStripSource -> LazyPipeline + reusable StreamScratch.', target: 'LazyPipeline' },
        ],
      },
      height: 452,
      lanes: [
        { y: 12,  h: 136, label: 'POLICY, COLOR SERVICES & ATOMIC ENCODER NEGOTIATION (zenpixels-convert)', color: '#ff5a9c' },
        { y: 160, h: 136, label: 'COMPILED CONVERSION PLANS — IMAGE, PACKED, ROW & GAIN-MAP (zenpixels-convert)', color: '#f6c85f' },
        { y: 308, h: 136, label: 'ZERO-GAT STREAMING, REWIND & REUSABLE HALO SCRATCH (zenpixels + convert)', color: '#c27bff' },
      ],
      nodes: [
        { uid: 'ConvertPolicy',     id: 'ConvertPolicy',     x: 24,  y: 38,  w: 472, h: 98, sub: 'lossless() default gate' },
        { uid: 'ColorServices',     id: 'ColorServices',     x: 38,  y: 74,  w: 444, h: 50, parent: 'ConvertPolicy', sub: 'Frozen CMS + ToneMapper + Accelerators' },
        { uid: 'OutputPlan',        id: 'OutputPlan',        x: 512, y: 38,  w: 344, h: 98, sub: 'Negotiate → EncodeReady' },
        { uid: 'op_cow',            id: 'PixelCow',          x: 526, y: 74,  w: 316, h: 50, parent: 'OutputPlan',    sub: '0-copy Borrowed | Owned + CICP/ICC' },
        { uid: 'ConvertPlan',       id: 'ConvertPlan',       x: 24,  y: 186, w: 832, h: 98, sub: 'ImageView / PlanarView / GainMapView orchestrator' },
        { uid: 'PixelPlan',         id: 'PixelPlan',         x: 40,  y: 222, w: 250, h: 50, parent: 'ConvertPlan',   sub: 'Packed PixelSource plan' },
        { uid: 'RowPlan',           id: 'RowPlan',           x: 306, y: 222, w: 250, h: 50, parent: 'ConvertPlan',   sub: 'Stateless 0-alloc SIMD row kernel' },
        { uid: 'GainMapApplier',    id: 'GainMapApplier',    x: 572, y: 222, w: 268, h: 50, parent: 'ConvertPlan',   sub: 'HDR GainMap & PlanarCapture' },
        { uid: 'RewindStripSource', id: 'RewindStripSource', x: 24,  y: 334, w: 376, h: 98, sub: '2-pass info() + rewind(&mut)' },
        { uid: 'StripSource',       id: 'StripSource',       x: 38,  y: 370, w: 348, h: 50, parent: 'RewindStripSource', sub: '1-pass lending strips + &T fan-out' },
        { uid: 'LazyPipeline',      id: 'LazyPipeline',      x: 416, y: 334, w: 440, h: 98, sub: 'LazyReconstruct | LazyCapture' },
        { uid: 'StreamScratch',     id: 'StreamScratch',     x: 430, y: 370, w: 212, h: 50, parent: 'LazyPipeline',  sub: '0-alloc Windowed halo ring' },
        { uid: 'lp_row',            id: 'RowPlan',           x: 656, y: 370, w: 186, h: 50, parent: 'LazyPipeline',  sub: 'pipe_into PixelSink' },
      ],
      containment: [
        ['ConvertPolicy', 'ColorServices', 'with_color_services()'],
        ['OutputPlan', 'PixelCow', 'EncodeReady::pixels()'],
        ['ConvertPlan', 'PixelPlan', 'packed route'],
        ['ConvertPlan', 'RowPlan', 'inner SIMD kernel'],
        ['ConvertPlan', 'GainMapApplier', 'HDR + YCbCr route'],
        ['RewindStripSource', 'StripSource', 'extends StripSource'],
        ['LazyPipeline', 'StreamScratch', '0-alloc frames 2..N'],
        ['LazyPipeline', 'RowPlan', 'fused row conversion'],
      ],
      edges: [
        ['ConvertPolicy', 'OutputPlan', 'converts', 'adapt_for_encode'],
        ['ConvertPolicy', 'ConvertPlan', 'converts', 'governs ImageView'],
        ['RewindStripSource', 'LazyPipeline', 'flows', 'internal 16-row strips'],
      ],
    },
  ];

  const TYPES = {
    /* ================= TAB 1: COLOR & METADATA ================= */
    SampleLayout: {
      id: 'SampleLayout', name: 'SampleLayout', kind: 'struct', crate: 'zenpixels', homeTab: 'color',
      statusBadge: '0.6 Locked',
      badges: ['Copy + const', '4 B', 'Physical memory only'],
      summary: 'Pure physical memory shape: scalar element type (SampleType), interleaved channel order (ChannelOrder), and bit placement inside storage words (BitPacking). Carries zero color authority.',
      specDelta: 'Unchanged physical descriptor; paired with ColorSpace inside PixelFormat while raw single planes use PlaneFormat + PlaneBuf.',
      anatomy: [
        ['sample() → SampleType', 'U8, U16, U32, U64, I8..I64, F16, F32, F64 (native CPU endianness)'],
        ['order() → ChannelOrder', 'Rgb, Rgba, Bgr, Bgra, Rgbx, Bgrx, Gray, GrayAlpha, Cmyk*, Oklab*, Xyz*, Generic(u8)'],
        ['packing() → BitPacking', 'Full, Lsb { bits }, Msb { bits }, Shifted, Bitfields (U10_LSB, P010, RGB565, RGB10A2)'],
        ['bytes_per_pixel() / min_alignment()', 'Exact pixel byte width and required sample alignment (1/2/4/8 B)'],
      ],
      contracts: [
        'Copy + const value type; every validated PixelBuf and PixelView enforces row pointers and strides are multiples of min_alignment().',
        'BitPacking::Full is required by try_typed_grid() and try_sample_grid(); non-Full words require explicit try_raw_word_grid().',
      ],
      gotchas: [
        'SampleLayout cannot authorize color conversion by itself — pair it with ColorSpace in PixelFormat.',
      ],
      code: `use zenpixels::{BitPacking, ChannelOrder, SampleLayout, SampleType};

let pq10 = SampleLayout::new(SampleType::U16, ChannelOrder::Rgb)
    .try_with_packing(BitPacking::U10_LSB)?;
assert_eq!(pq10.bytes_per_pixel(), 6);
assert_eq!(pq10.min_alignment(), 2);`,
    },
    ColorSpace: {
      id: 'ColorSpace', name: 'ColorSpace', kind: 'enum', crate: 'zenpixels', homeTab: 'color',
      statusBadge: '0.6 Locked',
      badges: ['32 B algebraic enum', 'No public ColorCow', 'Clone + Eq'],
      summary: 'Algebraic enum stating what sample numbers mean right now. Primaries exist only on Rgb/RgbCustom, white point exists on Xyz, ICC bytes exist on Icc/Cmyk, and HLG distinguishes Scene vs Display.',
      specDelta: 'Public ColorCow deleted: ColorSpace is 32 B and already keeps Icc/RgbCustom behind Arc, so views store it cleanly without heap-allocating wrapper Arcs.',
      anatomy: [
        ['Rgb { primaries, transfer, range, alpha, white }', '1-byte Primaries (Bt709/DisplayP3/Bt2020/AdobeRgb/...) + Transfer + SignalRange + AlphaMode + DiffuseWhite'],
        ['RgbCustom { primaries: Arc<CustomPrimaries>, .. }', 'Arbitrary CIE xy chromaticities boxed in Arc so ColorSpace stays 32 B'],
        ['Gray / Oklab / Xyz / Perceptual', 'Single-channel luminance, D65 Oklab, CIE XYZ, and CieLab/Oklch/Jzazbz/HSL/HSV'],
        ['Cmyk / Icc { profile: Arc<[u8]>, intent } / Untagged', 'CMYK inks, active ICC profile with RenderingIntent, or explicitly untagged numeric channels'],
      ],
      contracts: [
        'Impossible combinations (like Primaries on Gray) are unrepresentable at compile time.',
        'Projects losslessly to 4-byte Cicp via project_cicp() when standard primaries + transfer match.',
      ],
      gotchas: [
        'ColorSpace is active meaning NOW; ColorOrigin records what the original container declared on disk.',
        'Relabeling ColorSpace via view.with_format() never converts pixel values; use ConvertPolicy + PixelPlan / ConvertPlan.',
      ],
      code: `use zenpixels::{ColorSpace, DiffuseWhite, Primaries, Transfer};

let p3_hdr = ColorSpace::SRGB
    .with_primaries(Primaries::DisplayP3)
    .with_transfer(Transfer::Linear)
    .with_diffuse_white(DiffuseWhite::BT2408);
assert!(ColorSpace::GRAY_SRGB.try_with_primaries(Primaries::DisplayP3).is_none());`,
    },
    PixelFormat: {
      id: 'PixelFormat', name: 'PixelFormat', kind: 'struct', crate: 'zenpixels', homeTab: 'color',
      statusBadge: '0.6 Locked',
      badges: ['const presets', 'No public FormatCow', 'Checked invariant'],
      summary: 'The complete shipping label for interleaved pixels: pairs physical SampleLayout with active ColorSpace and validates channel count, alpha slot, and active ICC structure at construction.',
      specDelta: 'Public FormatCow deleted: PixelView constructors and with_format() accept PixelFormat or &PixelFormat directly (private FormatSlot borrows from PixelBuf with 0 atomic ops and owns custom formats with 0 heap allocs).',
      anatomy: [
        ['layout() → SampleLayout', 'Physical sample type, channel order, and bit packing'],
        ['color() → &ColorSpace', 'Active primaries, transfer, signal range, alpha mode, and diffuse white'],
        ['PixelFormat::new / new_const', 'Checked constructor usable in const codec capability tables'],
        ['PixelFormat::RGB8_SRGB / &formats::RGB8_SRGB', 'Both owned values and static refs work directly in every view constructor'],
      ],
      contracts: [
        'Private fields guarantee channel count, alpha presence, and active ICC structure always agree.',
        'Constructing a PixelView with a locally-built PixelFormat never ties the view lifetime \'a to the local format variable.',
      ],
      gotchas: [
        'PixelFormat describes interleaved pixels; single/multi-plane buffers use PlaneFormat + PlanarLayout.',
      ],
      code: `use zenpixels::{AlphaMode, PixelFormat, PixelView};

let custom = PixelFormat::RGBA8_DISPLAY_P3.with_alpha(AlphaMode::Premultiplied)?;
// Works directly with owned value or &custom — no FormatCow::from_owned():
let view = PixelView::from_bytes(&rgba_bytes, 4, 4, custom)?;`,
    },
    PlaneFormat: {
      id: 'PlaneFormat', name: 'PlaneFormat', kind: 'struct', crate: 'zenpixels', homeTab: 'color',
      statusBadge: '0.6 Locked',
      badges: ['Copy + const', 'Unified plane layout', 'Subsampling + Packing'],
      summary: 'Checked physical descriptor for any single plane inside PlaneBuf / PlanarBuf: pairs PlaneRole (Y, Cb, Cr, CbCr, R, G, B, A, C, M, K, or Raw/Generic), SampleType, BitPacking, and chroma subsampling divisors.',
      specDelta: 'Unified across both PlanarBuf component planes and standalone color-free numerical PlaneBufs (Depth, Matte, Thermal, Data) — deleting duplicate GridBuf / GridView.',
      anatomy: [
        ['role() → PlaneRole', 'Y, Cb, Cr, CbCr, CrCb, R, G, B, C, M, K, A, or raw numerical plane'],
        ['sample() → SampleType', 'U8, U16, F16, F32, I16..F64 scalar storage type'],
        ['packing() → BitPacking', 'Full, U10_LSB, U12_LSB, P010 (MSB-shifted 10-bit in u16)'],
        ['subsampling() → (u8, u8)', '(1, 1) full, (2, 1) 4:2:2, (2, 2) 4:2:0, (4, 1) 4:1:1'],
        ['components() → u8', '1 for Y/Cb/Cr, 2 for interleaved CbCr/CrCb (NV12 / P010)'],
      ],
      contracts: [
        'PlaneView::from_samples infers tight sample stride as width * usize::from(format.components()), preventing 2x pitch bugs on CbCr.',
        'Presets like PlaneFormat::p010_cbcr() and PlaneFormat::Y_U10_LSB keep video code terse.',
      ],
      gotchas: [
        'For compile-time typed numerical grids (e.g. zenpsy-api f32 diffmaps), use TypedGridBuf<f32> / TypedGridView<\'a, f32>.',
      ],
      code: `use zenpixels::{BitPacking, PlaneFormat, PlaneRole, SampleType};

let p010_uv = PlaneFormat::new(PlaneRole::CbCr, SampleType::U16)
    .with_packing(BitPacking::P010)
    .with_subsampling(2, 2)?;
assert_eq!(p010_uv.components(), 2);`,
    },
    ColorOrigin: {
      id: 'ColorOrigin', name: 'ColorOrigin', kind: 'struct', crate: 'zenpixels', homeTab: 'color',
      statusBadge: '0.6 Locked',
      badges: ['Container provenance', 'Arc<[u8]> ICC', 'Never converts'],
      summary: 'Records what the decoded file container originally declared (raw ICC bytes, CICP code points, PNG gAMA/cHRM, color authority) so OutputPlan can re-emit exact container tags on passthrough encode.',
      specDelta: 'Unchanged provenance contract; accessed via origin.icc() and origin.cicp().',
      anatomy: [
        ['icc() → Option<&Arc<[u8]>>', 'Original embedded ICC profile bytes from the file'],
        ['cicp() → Option<Cicp>', 'Original 4-byte ITU-T H.273 CICP tuple (primaries, transfer, matrix, full_range)'],
        ['kind() → OriginKind', 'Records which tag won decode color resolution (Cicp vs Icc vs Default)'],
      ],
      contracts: [
        'ColorOrigin never overrides active ColorSpace during math or conversion.',
        'OutputPlan uses ColorOrigin only when active ColorSpace still matches the original provenance.',
      ],
      gotchas: [
        'After converting sRGB → Display P3, the old sRGB ColorOrigin is no longer valid for passthrough emission; OutputPlan synthesizes updated signaling.',
      ],
      code: `use std::sync::Arc;
use zenpixels::{Cicp, ColorOrigin};

let origin = ColorOrigin::from_icc_and_cicp(Arc::from(&[0u8; 4][..]), Cicp::SRGB);
assert_eq!(origin.cicp(), Some(Cicp::SRGB));`,
    },
    HdrMetadata: {
      id: 'HdrMetadata', name: 'HdrMetadata', kind: 'struct', crate: 'zenpixels', homeTab: 'color',
      statusBadge: '0.6 Locked',
      badges: ['Copy', 'ST 2086 + CLLI', 'PeakSource::Declared'],
      summary: 'Photometric display and content light metadata: ContentLightLevel (MaxCLL/MaxFALL), MasteringDisplay (ST 2086 primaries & min/max luminance), and DiffuseWhite luminance anchor.',
      specDelta: 'Unchanged photometric contract; borrowed with 0 atomic ops on PixelView and PlanarView.',
      anatomy: [
        ['content_light_level: Option<ContentLightLevel>', 'Max content light level and frame-average light level in nits'],
        ['mastering: Option<MasteringDisplay>', 'SMPTE ST 2086 mastering display primaries, white point, min/max nits'],
        ['DiffuseWhite::BT2408', 'Reference diffuse white anchor (203 nits) for PQ ↔ relative-linear conversions'],
        ['HlgRendering', 'Explicit OOTF system gamma & display peak when rendering HLG to display light'],
      ],
      contracts: [
        'Missing HDR peak is never silently guessed as 1000 nits — PeakSource chooses Declared, Fixed, or Measured.',
        'Carried on PixelBuf, PlanarBuf, ImageBuf, and FrameInfo headers without heap allocation on views.',
      ],
      gotchas: [
        'PQ-to-linear conversion refuses without either a DiffuseWhite anchor on the format or a policy fallback.',
      ],
      code: `use zenpixels::{ContentLightLevel, HdrMetadata};

let hdr = HdrMetadata::new(Some(ContentLightLevel::new(1000, 400)), None);
assert_eq!(hdr.content_light_level.map(|c| c.max_content_light_level), Some(1000));`,
    },
    Orientation: {
      id: 'Orientation', name: 'Orientation', kind: 'enum', crate: 'zenpixels', homeTab: 'color',
      statusBadge: '0.6 Locked',
      badges: ['1 B Copy', 'D4 dihedral group', 'Unified orient::*'],
      summary: 'Pending EXIF display transform (8 variants of the dihedral group D4). Composition via then() and inverse() is O(1) without touching pixel bytes; apply_orientation() handles both single-slab and banded PixelBufs seamlessly.',
      specDelta: 'Intrinsic bands on PixelBuf eliminate all 6 duplicate apply_orientation_banded* / bake_orientation_banded functions; GainMapView inherits base.orientation() automatically.',
      anatomy: [
        ['Identity / Rotate90 / Rotate180 / Rotate270', 'Clockwise display rotations'],
        ['FlipH / FlipV / Transpose / Transverse', 'Reflections and transposed quarter turns'],
        ['then(delta) / inverse()', 'Closed D4 group multiplication and exact inverse'],
        ['output_dimensions(w, h)', 'Swaps (w, h) for quarter-turn/transposed variants'],
      ],
      contracts: [
        'Color conversion (PixelPlan / ConvertPlan / ConvertExt) always preserves pending Orientation; spatial baking is explicit.',
        'display_dimensions() reflects pending Orientation; width()/height() always report stored memory dimensions.',
      ],
      gotchas: [
        'Never emit both physically rotated pixels and a non-Identity EXIF tag; zencodec EncodeOrientation::Bake reconciles both.',
      ],
      code: `use zenpixels::Orientation;

let combined = Orientation::Rotate90.then(Orientation::FlipH);
assert_eq!(combined.then(combined.inverse()), Orientation::Identity);
assert_eq!(Orientation::Rotate90.output_dimensions(1920, 1080), (1080, 1920));`,
    },
    SampleClaims: {
      id: 'SampleClaims', name: 'SampleClaims', kind: 'struct', crate: 'zenpixels', homeTab: 'color',
      statusBadge: '0.6 Locked',
      badges: ['Copy evidence', 'Cleared on &mut', 'Skips full scans'],
      summary: 'Caller- or decoder-proven sample facts attached to a carrier (all_opaque, ExactDepth, FloatClaims finite/0..1). Planners trust claims to skip full-frame alpha or range scans, and any mutable pixel borrow automatically clears them.',
      specDelta: 'Preserved; rows_mut(), bands_mut(), as_view_mut(), and try_reconfigure() all invalidate cached SampleClaims automatically.',
      anatomy: [
        ['all_opaque: bool', 'Proves every alpha sample equals maximum (allows lossless RGBA → RGB)'],
        ['exact_depth: Option<ExactDepth>', 'Proves stored bits fit an exact N-bit grid (e.g. 10-bit inside u16)'],
        ['float_claims: FloatClaims', 'Proves finite and/or [0.0, 1.0] nominal float samples'],
      ],
      contracts: [
        'Every row_mut / rows_mut / bands_mut / as_view_mut / try_reconfigure resets SampleClaims to NONE.',
        'verify_claims() and into_opaque_verified() establish claims with exact pixel-level checking.',
      ],
      gotchas: [
        'assume_claims() is an explicit trust boundary for decoders that know what they wrote; planners will not re-scan.',
      ],
      code: `use zenpixels::{PixelBuf, PixelFormat, SampleClaims};

let mut buf = PixelBuf::new(2, 2, PixelFormat::RGBA8_SRGB)?;
buf.assume_claims(SampleClaims::NONE.with_all_opaque(true));
let _ = buf.rows_mut(); // mutable access automatically invalidates claims
assert!(!buf.attached_claims().all_opaque);`,
    },

    /* ================= TAB 2: INTERLEAVED ================= */
    BufferPool: {
      id: 'BufferPool', name: 'BufferPool', kind: 'struct', crate: 'zenpixels', homeTab: 'interleaved',
      statusBadge: '0.6 Pool / Video',
      badges: ['64B SIMD aligned', '0 Box::new lease', 'no_std compatible'],
      summary: 'Thread-safe bounded pool of 64-byte aligned AlignedSamples slabs for L2-resident streaming strips and video frames. Checked-out slabs return to the pool automatically on Drop without heap-boxing a dyn trait object.',
      specDelta: 'Fixes PR #188 Blocker A where PixelStorage::from_external_mut allocated Box<dyn ExternalMutObj> on every pool checkout. Uses PoisonError::into_inner recovery under std and stateless fallback under no_std.',
      anatomy: [
        ['BufferPool::new(max_pooled_bytes)', 'Caps retained pooled byte footprint cleanly'],
        ['checkout_pixel_buf(w, h, align, fmt) → PixelBuf', 'O(1) 20-bucket LIFO pool hit; 0 heap allocs; private pooled lease inside PixelStorage'],
        ['checkout_pixel_buf / checkout_banded', 'Allocates or reuses single-slab strips or 16 MiB bands directly from the pool'],
        ['checkout_planar_with(w, h, align, fmts, init)', 'One 64B slab split mutably via split_at_mut, then frozen into SharedAlignedSlab'],
      ],
      contracts: [
        'Lock recovery uses .unwrap_or_else(PoisonError::into_inner) (no poisoning panics) under #![forbid(unsafe_code)].',
        'Zero heap allocations per strip/frame in steady state once pool warm-up completes.',
      ],
      gotchas: [
        'Pooled slabs use align=64 deallocation layout, so into_vec_zero_copy::<u8>() cannot take ownership without copying.',
      ],
      code: `use zenpixels::{BufferPool, PixelFormat, RowAlign};

let pool = BufferPool::new(4 * 1024 * 1024);
let mut strip = pool.checkout_pixel_buf(1920, 16, RowAlign::Simd64, PixelFormat::RGBF32_LINEAR)?;
// Tail of 1080p frame has only 8 rows — reuse exact slab capacity in place:
assert!(strip.try_reconfigure(1920, 8, RowAlign::Simd64, PixelFormat::RGBF32_LINEAR)?);
drop(strip); // 64B slab automatically returns to pool`,
    },
    PixelStorage: {
      id: 'PixelStorage', name: 'PixelStorage', kind: 'struct', crate: 'zenpixels', homeTab: 'interleaved',
      statusBadge: '0.6 Opaque Storage',
      badges: ['Opaque struct', 'Alignment-exact', 'Hides Slab::W1..W8'],
      summary: 'Opaque alignment-exact owned byte storage backing PixelBuf, PlaneBuf, and TypedGridBuf. Internally manages 1/2/4/8/64 B word buckets, private pooled leases, SharedAlignedSlab, and External FFI/Allocator owners without leaking Slab/Word8/PooledSamples into public API.',
      specDelta: 'Slab, Word8, WordVec, PooledSamples, ExternalStorage, and ExternalMutStorage are private; adds Rust 1.100+ allocator-api *_in constructors and zero-copy carve_from_bytes / new_leaked_in arena helpers on all 4 mutable views.',
      anatomy: [
        ['adopt_vec<P>(Vec<P>, min_align)', 'Zero-copy adoption preserving exact GlobalAlloc layout alignment'],
        ['into_vec_zero_copy<P>(self)', 'Zero-copy extraction when alignment and capacity divisibility match'],
        ['zeroed_aligned / from_aligned', 'Fallible zeroed allocation via bytemuck::allocation::try_zeroed_vec'],
        ['from_external / from_external_mut', 'Custom FFI / mmap / Arc<[T]> owners with preserved drop glue'],
      ],
      contracts: [
        'Never violates GlobalAlloc deallocation alignment; #![forbid(unsafe_code)] via bytemuck::allocation.',
        'Shared slabs promote via fallible CoW only when mutable access is requested on shared storage.',
      ],
      gotchas: [
        'A Vec<u8> (align 1) can never zero-copy convert to Vec<u16> (align 2), even if its address happens to be even.',
      ],
      code: `use zenpixels::{PixelBuf, PixelFormat};

let buf = PixelBuf::from_typed(vec![255u8; 4 * 4], 2, 2, PixelFormat::RGBA8_SRGB)?;
let parts = buf.into_tight_rows()?.into_parts();
let bytes: Vec<u8> = parts.storage.into_vec_zero_copy::<u8>().map_err(|_| "not u8")?;
assert_eq!(bytes.len(), 16);`,
    },
    RowAlign: {
      id: 'RowAlign', name: 'RowAlign', kind: 'enum', crate: 'zenpixels', homeTab: 'interleaved',
      statusBadge: '0.6 Locked',
      badges: ['Copy + const', 'Simd64 RGB fixed', 'Row stride policy'],
      summary: 'Explicit row stride padding policy for newly allocated buffers: Tight (width * bpp), Align16, Simd32 (AVX2), or Simd64 (AVX-512 / cache line).',
      specDelta: 'Paired with the TypedGridView alignment fix: RowAlign::Simd64 buffers now succeed in try_typed_grid::<[f32; 3]>() and <[u8; 3]>() for 100% of image widths.',
      anatomy: [
        ['Tight', 'stride_bytes == width * bytes_per_pixel (zero padding bytes)'],
        ['Align16 / Simd32 / Simd64', 'Rounds stride_bytes up to 16, 32, or 64 bytes for aligned SIMD loads'],
      ],
      contracts: [
        'Every row start pointer satisfies both sample alignment and the requested RowAlign multiple.',
      ],
      gotchas: [
        'Padded trailing bytes between active row_bytes and stride_bytes are stripped automatically by .rows() / .rows_mut().',
      ],
      code: `use zenpixels::{PixelBuf, PixelFormat, RowAlign};

let buf = PixelBuf::new_aligned(100, 100, PixelFormat::RGBF32_LINEAR, RowAlign::Simd64)?;
let (_bytes, stride) = buf.as_strided().unwrap();
assert_eq!(stride % 64, 0);
// Succeeds even though 1216 % 12 != 0:
let grid = buf.as_view().try_typed_grid::<[f32; 3]>()?;
assert_eq!(grid.width_elements(), 100);`,
    },
    PixelRect: {
      id: 'PixelRect', name: 'PixelRect', kind: 'struct', crate: 'zenpixels', homeTab: 'interleaved',
      statusBadge: '0.6 Locked',
      badges: ['Copy + Eq', 'Zero-copy crops', 'Single & banded'],
      summary: 'Rectangular sub-image region { x, y, width, height } in pixels used by every crop(), crop_view(), and into_crop() method across single-slab, banded, planar, and grouped carriers.',
      specDelta: 'Zero-alloc cropping now works identically on both single-slab and intrinsically banded PixelBuf / PixelView.',
      anatomy: [
        ['x: u32, y: u32', 'Top-left origin in stored pixel coordinates'],
        ['width: u32, height: u32', 'Active region extent (validated non-zero and in bounds at crop time)'],
      ],
      contracts: [
        'Cropping never copies pixel bytes and never allocates heap memory on views.',
        'Planar crops record absolute crop_origin so odd-coordinate chroma phase remains exact.',
      ],
      gotchas: [
        'Coordinates are in stored memory space (before pending Orientation).',
      ],
      code: `use zenpixels::{PixelBuf, PixelFormat, PixelRect};

let buf = PixelBuf::new(64, 64, PixelFormat::RGBA8_SRGB)?;
let tile = buf.crop_view(PixelRect::new(8, 12, 16, 16))?;
assert_eq!(tile.size(), (16, 16));
assert_eq!(tile.rows().count(), 16);`,
    },
    PixelBuf: {
      id: 'PixelBuf', name: 'PixelBuf', kind: 'struct', crate: 'zenpixels', homeTab: 'interleaved',
      statusBadge: '0.6 Concrete Struct',
      badges: ['~136 B concrete struct', 'Intrinsic 16 MiB bands', '.rows() + .bands()'],
      summary: 'Owned, stride-preserving, alignment-exact 2D interleaved color image buffer with intrinsic horizontal band support. Replaces both PR #188\'s Raster<Owned, Interleaved<...>> alias and the separate BandedBuf type with zero struct size overhead.',
      specDelta: 'Locked greenfield core: single-slab and multi-band storage share ONE approachable PixelBuf struct (Banded arm is 24 B vs Single arm 48+ B, adding 0 bytes!).',
      anatomy: [
        ['backing: Single(PixelStorage) | Banded(Box<[OwnedBand]>)', 'Contiguous slab by default; 16 MiB horizontal bands via new_banded()'],
        ['width: u32, height: u32, format: PixelFormat', 'const fn width()/height(); checked SampleLayout + ColorSpace'],
        ['rows() / rows_mut() / bands() / bands_mut()', 'Zero-branch scanlines and infallible BandView slabs across 1..N bands'],
        ['as_strided() → Option<(&[u8], usize)>', 'Couples flat slice + stride when band_count() == 1'],
      ],
      contracts: [
        'as_view() returns a covariant PixelView<\'_> in O(1) with 0 heap allocations even when banded.',
        'Compiler errors and Rustdoc always display PixelBuf — never Raster<Owned, Interleaved<...>>.',
      ],
      gotchas: [
        'into_crop() narrows visible extent without freeing parent storage; call into_tight_rows() to compact.',
      ],
      code: `use zenpixels::{BandSizing, PixelBuf, PixelFormat};

// Normal single-slab image:
let mut buf = PixelBuf::from_typed(vec![[255u8, 0, 0]; 16], 4, 4, PixelFormat::RGB8_SRGB)?;
for row in buf.rows_mut() { row[0] = 128; }

// Gigapixel 16 MiB banded image — SAME PixelBuf type:
let big = PixelBuf::new_banded(8000, 8000, PixelFormat::RGBA8_SRGB, BandSizing::DEFAULT)?;
assert!(big.band_count() >= 16);`,
    },
    BandSizing: {
      id: 'BandSizing', name: 'BandSizing', kind: 'enum', crate: 'zenpixels', homeTab: 'interleaved',
      statusBadge: '0.6 Intrinsic Bands',
      badges: ['Copy + Eq', 'Default 16 MiB', 'Used by PixelBuf & PlanarBuf'],
      summary: 'Controls horizontal band height when allocating bounded-chunk buffers via PixelBuf::new_banded(), PlaneBuf::new_banded(), or PlanarBuf::new_banded(). Avoids giant single allocations under WASM and container cgroup limits.',
      specDelta: 'Feeds intrinsic banding directly on PixelBuf, PlaneBuf, and PlanarBuf (deleting BandedBuf, BandedView, BandedPlanarBuf, BandedPlaneBuf).',
      anatomy: [
        ['BandSizing::DEFAULT (MaxBandBytes(16 MiB))', 'Caps each horizontal band slab at ~16 MiB while guaranteeing >= 1 row'],
        ['BandSizing::MaxBandBytes(usize)', 'Custom byte budget per band slab (e.g. 256 KiB L2 cache bands)'],
        ['BandSizing::RowsPerBand(NonZeroU32)', 'Explicit fixed row height per band (aligned to chroma subsampling on PlanarBuf)'],
      ],
      contracts: [
        'Every band within a banded buffer is a guaranteed contiguous strided slab exposed via .bands() -> BandView.',
      ],
      gotchas: [
        'PlanarBuf rounds band_rows up to a multiple of max vertical subsampling divisor so luma and chroma bands stay co-registered.',
      ],
      code: `use zenpixels::{BandSizing, PixelBuf, PixelFormat};

let big = PixelBuf::new_banded(4096, 4096, PixelFormat::RGB8_SRGB, BandSizing::DEFAULT)?;
for band in big.bands() {
    let (_bytes, _stride) = (band.as_bytes(), band.stride_bytes()); // infallible!
}`,
    },
    TypedGridBuf: {
      id: 'TypedGridBuf', name: 'TypedGridBuf<T>', kind: 'struct', crate: 'zenpixels', homeTab: 'interleaved',
      statusBadge: '0.6 Concrete Struct',
      badges: ['Color-free typed 2D', 'No fake PlaneRole::Y', '32B Copy view'],
      summary: 'Concrete color-agnostic owned 2D buffer of compile-time typed elements T: Pod (e.g. zenpsy-api f32 error heatmaps, filter kernels, or typed depth scratch) without inventing a ColorSpace.',
      specDelta: 'Replaces Grid<Owned, Typed<P>> alias with a concrete struct; general runtime-layout single planes unify into PlaneBuf.',
      anatomy: [
        ['storage: PixelStorage', 'Alignment-exact owned or pooled backing'],
        ['width_elems: u32, height: u32, stride_bytes: usize', 'Stored u32 dimensions (const fn width_elements()/height())'],
        ['as_view() → TypedGridView<\'_, T>', 'Returns the 32-byte Copy covariant kernel view in O(1)'],
      ],
      contracts: [
        'Cannot be accidentally passed to color-converting PixelPlan without explicitly attaching a ColorSpace.',
        'Supports .rows() / .rows_mut() yielding &[T] / &mut [T] directly.',
      ],
      gotchas: [
        'Use PixelBuf for visible color pixels and PlaneBuf for runtime-typed planes (Depth, Matte, Y/Cb/Cr).',
      ],
      code: `use zenpixels::{SampleStride, TypedGridBuf};

// zenpsy-api error heatmap: pure f32 grid, no fake ColorSpace
let diffmap = TypedGridBuf::<f32>::from_slice_strided(
    &vec![0.0f32; 64 * 32], 64, 32, SampleStride(64),
)?;
assert_eq!(diffmap.as_view().row(0).len(), 64);`,
    },
    PixelCow: {
      id: 'PixelCow', name: 'PixelCow<\'a>', kind: 'enum', crate: 'zenpixels', homeTab: 'interleaved',
      statusBadge: '0.6 Covariant Enum',
      badges: ['Covariant in \'a', 'Zero-copy passthrough', 'Used by EncodeReady'],
      summary: 'Borrow-or-own interleaved image carrier returned by OutputPlan::adapt_for_encode: stays Borrowed(PixelView<\'a>) when the encoder already accepts the input format, or Owned(PixelBuf) when conversion was required.',
      specDelta: 'Automatically covariant in \'a because PixelView<\'a> is a concrete covariant struct.',
      anatomy: [
        ['Borrowed(PixelView<\'a>)', 'Zero-copy path when no format/color conversion was needed'],
        ['Owned(PixelBuf)', 'Converted output buffer owned by the caller'],
      ],
      contracts: [
        'as_view() returns PixelView<\'_> uniformly across both variants with 0 allocation.',
      ],
      gotchas: [
        'Match on Borrowed vs Owned when you want to take ownership of an already-allocated PixelBuf.',
      ],
      code: `use zenpixels::{PixelBuf, PixelCow, PixelFormat};

let buf = PixelBuf::new(4, 4, PixelFormat::RGB8_SRGB)?;
let cow: PixelCow<'_> = PixelCow::Borrowed(buf.as_view());
assert_eq!(cow.as_view().width(), 4);`,
    },

    /* ================= TAB 3: PLANAR ================= */
    SharedAlignedSlab: {
      id: 'SharedAlignedSlab', name: 'SharedAlignedSlab / Pooled Planar', kind: 'struct', crate: 'zenpixels', homeTab: 'planar',
      statusBadge: '0.6 Pool / Video',
      badges: ['Arc<PooledSamples>', '64B aligned', 'Returns to BufferPool'],
      summary: 'Reference-counted 64-byte aligned frame allocation designed for video decoders (rav1d-safe, zenav1, zenvp9, heic). BufferPool::checkout_planar_with splits one slab mutably across Y+U+V via split_at_mut, then freezes it into Arc<PooledSamples> so dropping the last plane returns the slab to the pool.',
      specDelta: 'Brings FFmpeg AVBufferRef-grade single-slab video reference pooling to zenpixels under #![forbid(unsafe_code)] with 0 Box::new per plane.',
      anatomy: [
        ['Arc<PooledSamples>', 'O(1) cloneable handle shared across 1..=255 planes (1..=3 inline) and AV1 show_existing clones'],
        ['byte_offset + byte_len per PlaneBuf', '64B-aligned plane offsets and top/left motion-comp borders'],
        ['Drop behavior', 'When last Arc drops, inner AlignedSamples returns directly to its BufferPool'],
      ],
      contracts: [
        'Zero heap allocation per plane checkout in steady state; zero dyn ExternalReadObj vtable dispatch.',
        'Simultaneous mutable fill of Y, U, and V works safely via split_at_mut before freezing to shared.',
      ],
      gotchas: [
        'Shared slabs are immutable while strong_count > 1; mutating a PlaneBuf triggers fallible CoW unless unique.',
      ],
      code: `use zenpixels::{BufferPool, PlaneFormat, RowAlign};

let pool = BufferPool::new(16 * 1024 * 1024);
let yuv = pool.checkout_planar_with(
    w, h, RowAlign::Simd64,
    &[PlaneFormat::Y_U10_LSB, PlaneFormat::CB_U10_LSB, PlaneFormat::CR_U10_LSB],
    |planes| { /* fill planes[0..3] mutably in one shared 64B slab */ Ok(()) },
)?;`,
    },
    SampleStride: {
      id: 'SampleStride', name: 'SampleStride', kind: 'struct', crate: 'zenpixels', homeTab: 'planar',
      statusBadge: '0.6 Locked',
      badges: ['Copy newtype', 'Prevents w/stride swap', 'Element units'],
      summary: 'Explicit newtype SampleStride(pub usize) expressing row pitch in scalar sample elements (not bytes) for strided plane constructors, preventing width/height/stride mixups and semi-planar CbCr 2x pitch mistakes.',
      specDelta: 'Used on PlaneView::from_samples_strided; 4-arg PlaneView::from_samples infers tight pitch w * format.components().',
      anatomy: [
        ['SampleStride(pub usize)', 'Row-to-row distance in scalar elements of S (e.g. u16 words, not bytes)'],
      ],
      contracts: [
        'For semi-planar CbCr (2 components), tight sample stride is width * 2; SampleStride makes padded widths explicit.',
      ],
      gotchas: [
        'Byte-based constructors (PlaneView::new) take stride_bytes: usize; sample-based constructors take SampleStride.',
      ],
      code: `use zenpixels::{PlaneFormat, PlaneView, SampleStride};

// P010 semi-planar UV: width 4 chroma samples = 8 u16 words active, padded to 16 u16 words:
let uv = PlaneView::from_samples_strided(
    &words, 4, 2, SampleStride(16), PlaneFormat::p010_cbcr(),
)?;`,
    },
    PlaneBuf: {
      id: 'PlaneBuf', name: 'PlaneBuf', kind: 'struct', crate: 'zenpixels', homeTab: 'planar',
      statusBadge: '0.6 Concrete Struct',
      badges: ['Unifies Grid* + Plane*', 'Intrinsic bands', '.rows() + .bands()'],
      summary: 'Single owned 2D plane (Y, Cb, Cr, CbCr, R, G, B, A, or raw Depth/Matte/Data) unifying PR #188\'s GridBuf, PlaneBuf, and BandedPlaneBuf into one concrete struct with intrinsic bands, byte_offset motion-comp borders, and Pooled/Shared storage.',
      specDelta: 'Promoted from Grid<Owned, PlaneFormat> alias to a concrete struct with intrinsic bands, 4-arg tight from_samples(), .rows(), .bands(), and .as_strided().',
      anatomy: [
        ['backing: Single(PixelStorage) | Banded(Box<[OwnedBand]>)', 'Contiguous slab, pooled shared slab, or 16 MiB horizontal bands'],
        ['width: u32, height: u32, format: PlaneFormat', 'const fn width()/height(); PlaneRole + SampleType + BitPacking + subsampling'],
        ['rows() / rows_mut() / bands() / as_strided()', 'Same scanline-first zero-cost API as PixelBuf'],
      ],
      contracts: [
        'as_view() returns a Copy covariant PlaneView<\'_> in O(1) with 0 heap allocations.',
        'from_samples(vec, w, h, fmt) infers tight stride w * fmt.components().',
      ],
      gotchas: [
        'A lone PlaneBuf has no MatrixCoefficients or ChromaSiting; assemble planes into PlanarBuf for YCbCr color semantics.',
      ],
      code: `use zenpixels::{PlaneBuf, PlaneFormat};

let y = PlaneBuf::from_samples(vec![128u8; 16 * 16], 16, 16, PlaneFormat::Y_U8)?;
assert_eq!(y.width(), 16);
assert_eq!(y.rows().next().unwrap().len(), 16);`,
    },
    PlanarLayout: {
      id: 'PlanarLayout', name: 'PlanarLayout / Chroma Model', kind: 'struct', crate: 'zenpixels', homeTab: 'planar',
      statusBadge: '0.6 Locked',
      badges: ['Chroma phase exact', 'Matrix + Range', 'crop_origin (x, y)'],
      summary: 'Complete multi-plane geometry and color interpretation shared by PlanarBuf and PlanarView: plane formats, ChromaSiting, MatrixCoefficients, SignalRange, AlphaMode, and absolute crop_origin.',
      specDelta: 'Unchanged semantic honesty; eliminates silent BT.601/BT.709 or Full/Narrow guessing across still and video codecs.',
      anatomy: [
        ['crop_origin: (u32, u32)', 'Absolute luma crop origin preserving odd-row/column chroma phase'],
        ['chroma_siting: ChromaSiting', 'Center (JPEG), Left/Cosited (H.264/AV1/BT.2020), TopLeft, BottomLeft'],
        ['matrix_coefficients: Option<MatrixCoefficients>', 'BT.601, BT.709, BT.2020 NCL/CL, Identity (GBR), ICtCp'],
        ['range: Option<SignalRange> / alpha: Option<AlphaMode>', 'Full (0..255) vs Narrow (16..235 / 64..940) and Straight/Premul alpha'],
      ],
      contracts: [
        'Bilinear reconstruction uses crop_origin and ChromaSiting so cropped strips match full-frame reconstruction bit-for-bit.',
      ],
      gotchas: [
        'Never omit MatrixCoefficients on YCbCr planes — JPEG full-range BT.601 and video narrow-range BT.709 differ visibly.',
      ],
      code: `use zenpixels::{ChromaSiting, MatrixCoefficients, SignalRange};

let jpeg = (ChromaSiting::Center, MatrixCoefficients::Bt601, SignalRange::Full);
let av1  = (ChromaSiting::Left,   MatrixCoefficients::Bt709, SignalRange::Narrow);`,
    },
    PlanarBuf: {
      id: 'PlanarBuf', name: 'PlanarBuf', kind: 'struct', crate: 'zenpixels', homeTab: 'planar',
      statusBadge: '0.6 Concrete Struct',
      badges: ['1..=3 inline (>3 spill)', 'Intrinsic co-bands', '0.5x RGB RAM cache'],
      summary: 'Owned multi-plane primary image holding 1..=255 validated PlaneBufs (1..=3 stack-inline views with 0 alloc; 4..=255 heap-spilled for Hexachrome/multispectral/EXR via PlaneRole::Generic(u16)) with intrinsic co-banded support (PlanarBuf::new_banded).',
      specDelta: 'Folds BandedPlanarBuf directly into PlanarBuf::new_banded() (aligning band_rows to max_subsampling_y); as_view() returns stack-inline PlanarView<\'_> with 0 heap allocation for 1..=3 planes and spills cleanly to Box<[PlaneView]> for 4..=255 planes.',
      anatomy: [
        ['planes: Vec<PlaneBuf>', '1..=255 primary planes (single-slab, shared video slab, or co-banded)'],
        ['width: u32, height: u32, crop_origin: (u32, u32)', 'Luma canvas dimensions and exact chroma phase origin'],
        ['chroma_siting / matrix / range / alpha / color', 'Explicit YCbCr/planar color semantics'],
        ['strips(max_rows) / bands()', 'Lock-free &self concurrent strip fan-out for srcset encoding'],
      ],
      contracts: [
        'Validates every plane\'s subsampled dimensions against luma (width, height) and crop_origin at construction.',
        '(&planar).strips(16) yields native Strip::Planar chunks lock-free across parallel threads.',
      ],
      gotchas: [
        'Auxiliary signals (GainMap, Depth, Matte) never go into PlanarBuf::planes — attach them via GainMapImage or ImageBuf.',
      ],
      code: `use zenpixels::{BandSizing, ChromaSiting, MatrixCoefficients, PlanarBuf, PlaneFormat, SignalRange};

let yuv = PlanarBuf::new_banded(
    8000, 6000,
    &[PlaneFormat::Y_U8, PlaneFormat::CB_U8_420, PlaneFormat::CR_U8_420],
    BandSizing::DEFAULT,
)?
.with_matrix_coefficients(MatrixCoefficients::Bt709)
.with_range_override(SignalRange::Narrow)
.with_chroma_siting(ChromaSiting::Left);`,
    },
    PlaneBandView: {
      id: 'PlaneBandView', name: 'PlaneBandView<\'a> / PlanarBandView<\'a>', kind: 'struct', crate: 'zenpixels', homeTab: 'planar',
      statusBadge: '0.6 Concrete Struct',
      badges: ['Copy + covariant', 'Infallible stride_bytes()', 'Co-registered bands'],
      summary: 'Contiguous single-slab horizontal band borrowed from a PlaneBuf / PlaneView (or co-registered set of plane slabs from PlanarBuf::bands()). Exposes infallible as_bytes(), stride_bytes(), and try_typed_grid().',
      specDelta: 'Replaces BandedPlaneView and BandedPlanarView with lightweight band iteration over unified PlaneView / PlanarView.',
      anatomy: [
        ['start_y() → u32', 'Starting row index within the parent plane/frame'],
        ['as_bytes() → &\'a [u8], stride_bytes() → usize', 'Infallible contiguous slab access for SIMD / video encoders'],
        ['rows() / try_raw_word_grid::<S>()', 'Zero-overhead scanline and typed-kernel narrowing'],
      ],
      contracts: [
        'A normal single-slab PlaneBuf yields exactly 1 PlaneBandView covering 0..height.',
      ],
      gotchas: [
        'Chroma plane band start_y is in chroma coordinates matching the co-registered luma band.',
      ],
      code: `use zenpixels::PlaneView;

fn hash_plane(plane: PlaneView<'_>) -> usize {
    plane.bands().map(|b| b.stride_bytes() * b.height() as usize).sum()
}`,
    },
    CodePlane: {
      id: 'CodePlane', name: 'CodePlane<\'a> / SampleEncoding', kind: 'struct', crate: 'zenpixels', homeTab: 'planar',
      statusBadge: '0.6 Locked',
      badges: ['N-bit integer codes', 'ExactDepth', 'BitPacking aware'],
      summary: 'Checked view for inspecting and validating exact N-bit integer code words (e.g., 10-bit in U10_LSB or P010, 12-bit in U12_LSB) against SampleEncoding nominal/full bounds.',
      specDelta: 'Preserved; complements TypedGridView<\'a, u16> raw-word SIMD loops.',
      anatomy: [
        ['encoding: SampleEncoding', 'Bit depth (8/10/12/16), BitPacking, and Full vs Narrow code limits'],
        ['as_words() / row_words(y)', 'Checked integer code slice access with exact bit-range validation'],
      ],
      contracts: [
        'Never silently shifts or truncates 10-bit/12-bit codes; reports exact out-of-range coordinates on validation errors.',
      ],
      gotchas: [
        'For hot SIMD inner loops after one-shot validation, narrow via plane.try_raw_word_grid::<u16>()?.',
      ],
      code: `use zenpixels::{PlaneFormat, PlaneView};

let plane = PlaneView::from_samples(&u16_words, 8, 4, PlaneFormat::p010_cbcr())?;
let raw_grid = plane.try_raw_word_grid::<u16>()?;
assert_eq!(raw_grid.row(0).len(), 16);`,
    },

    /* ================= TAB 4: GROUPS ================= */
    GainMapMetadata: {
      id: 'GainMapMetadata', name: 'GainMapMetadata', kind: 'struct', crate: 'zenpixels', homeTab: 'groups',
      statusBadge: '0.6 Locked',
      badges: ['Copy', 'Exact rational fractions', 'ISO 21496-1'],
      summary: 'Validated ISO 21496-1 / UltraHDR gain-map reconstruction parameters stored as exact SignedFraction and UnsignedFraction rationals: per-channel or uniform min/max gain stops, gamma, offsets, headrooms, direction, and application space.',
      specDelta: 'Copy eliminates .clone() churn across ultrahdr/heic/jxl.',
      anatomy: [
        ['channels() → GainMapChannels', 'Single(GainMapComponent) or PerChannel([GainMapComponent; 3])'],
        ['base_hdr_headroom() / alternate_hdr_headroom()', 'Exact UnsignedFraction log2 headroom stops (guaranteed H_base != H_alt)'],
        ['application_space() → GainMapColorSpace', 'Base or Alternate color space for gain application'],
        ['sdr_to_hdr_stops(stops)', 'Checked convenience builder for common forward SDR→HDR gain maps'],
      ],
      contracts: [
        'Invalid parameters (NaN, gamma <= 0, min > max, equal headrooms) are rejected at construction.',
      ],
      gotchas: [
        'When application_space() == GainMapColorSpace::Alternate, callers must supply alternate_color.',
      ],
      code: `use zenpixels::GainMapMetadata;

let meta = GainMapMetadata::sdr_to_hdr_stops(3.0).expect("valid headroom");
assert!(meta.alternate_hdr_headroom().to_f64() > 0.0);`,
    },
    GainMapImage: {
      id: 'GainMapImage', name: 'GainMapImage', kind: 'struct', crate: 'zenpixels', homeTab: 'groups',
      statusBadge: '0.6 Concrete Struct',
      badges: ['Static map presence', 'Packed OR Planar', '0-Vec → ImageBuf'],
      summary: 'Owned ISO 21496-1 dual-layer HDR carrier holding packed OR planar ImageSignal layers with static compile-time proof that both base and gain map exist — no Vec<PlaneGroup> allocation needed.',
      specDelta: 'Restores static zero-Vec gain-map presence while supporting packed OR planar base/map layers via ImageSignal.',
      anatomy: [
        ['base: ImageSignal', 'Owned packed PixelBuf or planar PlanarBuf base rendition'],
        ['gain_map: ImageSignal', 'Owned 1- or 3-channel numeric gain map (packed or planar, independent resolution)'],
        ['metadata: GainMapMetadata', 'Exact rational ISO 21496-1 parameters'],
        ['alternate_color: Option<ColorSpace>', 'Required when metadata.application_space() == Alternate'],
      ],
      contracts: [
        'base() and gain_map() are infallible — no .groups()[0].raster().into_pixel_view().unwrap() chains.',
        'as_view() returns GainMapView<\'_> in O(1) with 0 heap allocations; converts infallibly to ImageBuf via From.',
      ],
      gotchas: [
        'Selecting base() alone does NOT apply HDR gain; pass GainMapView to apply_gain_map() or ConvertPlan::convert_gain_map().',
      ],
      code: `use zenpixels::{GainMapImage, GainMapMetadata, ImageBuf};

let hdr_pair = GainMapImage::new(base_yuv, map_u8, GainMapMetadata::sdr_to_hdr_stops(3.0).unwrap(), None)?;
let gm_view = hdr_pair.as_view(); // 0 heap allocs, statically proven base + map
let multi: ImageBuf = hdr_pair.into(); // lossless upgrade when attaching Depth/Matte`,
    },
    GainMapView: {
      id: 'GainMapView', name: 'GainMapView<\'a>', kind: 'struct', crate: 'zenpixels', homeTab: 'groups',
      statusBadge: '0.6 Concrete Struct',
      badges: ['0 Vec / 0 Arc alloc', 'Covariant in \'a', 'Inherits Orientation'],
      summary: 'Zero-allocation stack-borrowed dual-layer HDR pair over packed or planar ImageSignalView<\'a> layers with automatic orientation inheritance from base.',
      specDelta: 'Eliminates PR #188\'s 2 heap allocations on borrow (Vec<PlaneGroup> + Arc::new(alternate)), duplicate .with_orientation(o) calls, and .unwrap() chains.',
      anatomy: [
        ['base() → ImageSignalView<\'a>', 'Infallible borrowed packed or planar base image'],
        ['gain_map() → ImageSignalView<\'a>', 'Infallible borrowed numeric gain map'],
        ['metadata() → GainMapMetadata', 'Copy rational ISO 21496-1 metadata'],
        ['alternate_color() → Option<&ColorSpace>', 'Borrowed alternate color space'],
        ['orientation() → Orientation', 'Inherited from base when gain_map is Identity or matches base'],
      ],
      contracts: [
        'Constructing GainMapView::new(...) performs 0 heap allocations and infers CoSited vs Proportional registration.',
        'Projectable directly out of multi-group ImageView via image.gain_map() -> Option<GainMapView<\'a>>.',
      ],
      gotchas: [
        'Non-Identity mismatched orientations between base and gain_map are still rejected explicitly.',
      ],
      code: `use zenpixels::GainMapView;
use zenpixels_convert::gainmap::{GainMapApplyConfig, apply_gain_map};

// 0 Vec allocs, orientation inherited from base:
let gm = GainMapView::new(base.as_view(), map.as_view(), params, alternate.cloned())?;
let hdr = apply_gain_map(&gm, &GainMapApplyConfig::from_headroom_stops(3.0), None)?;`,
    },
    GroupRole: {
      id: 'GroupRole', name: 'GroupRole', kind: 'enum', crate: 'zenpixels', homeTab: 'groups',
      statusBadge: '0.6 Locked',
      badges: ['GainMap | Depth | Matte', 'SpotColor | Thermal | Data', 'No ColorCow'],
      summary: 'Semantic role of an auxiliary signal inside PlaneGroupBuf / PlaneGroupView. Cleanly distinguishes ISO 21496-1 gain maps, depth/disparity, portrait/segmentation mattes, spot ink plates, thermal maps, and custom data.',
      specDelta: 'Carries Option<ColorSpace> directly on GainMap without ColorCow or nested Arc<ColorSpace> allocation.',
      anatomy: [
        ['GainMap { metadata, alternate_color: Option<ColorSpace> }', 'ISO 21496-1 gain map'],
        ['Depth { kind: DepthKind::Linear | Disparity }', 'Raw numerical depth/disparity plane (no fake Gray ColorSpace)'],
        ['Matte { kind: MatteKind::Foreground | Segmentation }', 'Portrait foreground or semantic segmentation mask'],
        ['SpotColor { linear_rgba: [f32; 4], applied: bool }', 'Named ink plate (TIFF / PSD / JXL)'],
        ['Thermal | Data { id: u16, name: Option<Arc<str>> }', 'Radiance thermal map or application-defined raw data'],
      ],
      contracts: [
        'Depth, Matte, Thermal, and Data payloads carry honest PlaneBuf / PlaneView or untagged PixelBuf.',
      ],
      gotchas: [
        'SpotColor records whether the ink has already been composited into primary (applied: true/false).',
      ],
      code: `use zenpixels::{DepthKind, GridRegistration, MatteKind, PlaneGroupView};

let groups = [
    PlaneGroupView::depth(depth_plane.into(), DepthKind::Disparity, GridRegistration::Proportional),
    PlaneGroupView::matte(matte_plane.into(), MatteKind::Foreground, GridRegistration::Proportional),
];`,
    },
    GridRegistration: {
      id: 'GridRegistration', name: 'GridRegistration', kind: 'enum', crate: 'zenpixels', homeTab: 'groups',
      statusBadge: '0.6 Locked',
      badges: ['Copy + Eq', 'Spatial contract', 'Safe crop & bake'],
      summary: 'Declares how an auxiliary group\'s pixel grid maps onto the primary signal\'s coordinates so crops and orientation bakes never silently misalign auxiliary data.',
      specDelta: 'Unchanged spatial registration contract.',
      anatomy: [
        ['CoSited', 'Identical dimensions and pixel coordinates; crops and bakes apply in 1:1 lockstep'],
        ['Proportional', 'Full-extent pixel-center mapping (e.g. 1/2- or 1/4-resolution gain map or portrait depth)'],
        ['Unregistered', 'Independent dimensions with no spatial mapping; refuses spatial crop or non-Identity bake'],
      ],
      contracts: [
        'Non-trivial ImageView crops refuse Proportional/Unregistered groups unless explicitly handled; orientation bake handles CoSited and Proportional.',
      ],
      gotchas: [
        'GainMapView::new infers CoSited when base.size() == map.size(), else Proportional.',
      ],
      code: `use zenpixels::GridRegistration;

let reg = if map.size() == base.size() {
    GridRegistration::CoSited
} else {
    GridRegistration::Proportional
};`,
    },
    PlaneGroupBuf: {
      id: 'PlaneGroupBuf', name: 'PlaneGroupBuf / PlaneGroupView<\'a>', kind: 'struct', crate: 'zenpixels', homeTab: 'groups',
      statusBadge: '0.6 Concrete Struct',
      badges: ['Owned & Borrowed pair', 'Covariant View', '0-alloc stack slice'],
      summary: 'One auxiliary signal inside ImageBuf (PlaneGroupBuf) or ImageView<\'a> (PlaneGroupView<\'a>): pairs GroupRole, GridRegistration, and an auxiliary ImageSignal / ImageSignalView<\'a>.',
      specDelta: 'Concrete owned/borrowed pair replacing PlaneGroup<B: RasterBacking> so ImageView<\'a> can borrow either &[PlaneGroupBuf] or stack &[PlaneGroupView<\'a>] with 0 allocation.',
      anatomy: [
        ['role() → &GroupRole', 'GainMap, Depth, Matte, SpotColor, Thermal, or Data'],
        ['registration() → GridRegistration', 'CoSited, Proportional, or Unregistered'],
        ['signal() → ImageSignalView<\'_>', 'Auxiliary packed or planar signal'],
      ],
      contracts: [
        'PlaneGroupView<\'a> is covariant in \'a and constructible directly on the stack.',
      ],
      gotchas: [
        'Primary color planes (Y, Cb, Cr, Alpha) belong inside PlanarBuf, not as PlaneGroupBuf entries.',
      ],
      code: `use zenpixels::{DepthKind, GridRegistration, ImageView, PlaneGroupView};

let groups = [PlaneGroupView::depth(depth.as_view().into(), DepthKind::Linear, GridRegistration::CoSited)];
let img = ImageView::with_groups(primary.as_view().into(), &groups)?;`,
    },
    ImageBuf: {
      id: 'ImageBuf', name: 'ImageBuf', kind: 'struct', crate: 'zenpixels', homeTab: 'groups',
      statusBadge: '0.6 Concrete Struct',
      badges: ['Replaces RasterBuf', 'Infallible 0-alloc as_view()', 'Multi-sidecar container'],
      summary: 'Unified dynamic owned container combining one primary ImageSignal (Packed PixelBuf or Planar PlanarBuf, each single-slab or banded) with 0..N registered PlaneGroupBuf auxiliaries.',
      specDelta: 'Deletes Raster<B, S, G> and RasterBuf completely; image_buf.as_view() borrows &[PlaneGroupBuf] in O(1) with 0 heap allocations and never panics (deletes try_as_view()).',
      anatomy: [
        ['primary: ImageSignal', 'Packed(PixelBuf) or Planar(PlanarBuf) — single or banded'],
        ['groups: Vec<PlaneGroupBuf>', '0 allocations when empty; holds registered auxiliary signals'],
        ['as_view() → ImageView<\'_>', 'O(1), infallible, zero-allocation borrow of primary + groups'],
        ['gain_map() → Option<GainMapView<\'_>>', 'Statically typed projection when a GainMap group is attached'],
      ],
      contracts: [
        'ImageBuf::as_view() NEVER allocates heap memory and NEVER panics on OOM.',
        'Cross-codec HEIC → AVIF/JXL pipelines preserve GainMap + Depth + Matte simultaneously in one owner.',
      ],
      gotchas: [
        'Use ConvertPlan for full ImageBuf conversion; PixelPlan accepts packed PixelBuf / PixelView directly.',
      ],
      code: `use zenpixels::{ImageBuf, PixelBuf, PixelFormat};

let img = ImageBuf::from_primary(PixelBuf::new(64, 64, PixelFormat::RGB8_SRGB)?);
let view = img.as_view(); // O(1), infallible, 0 heap allocations!
assert_eq!(view.group_count(), 0);`,
    },

    /* ================= TAB 5: VIEWS ================= */
    PixelView: {
      id: 'PixelView', name: 'PixelView<\'a> / PixelViewMut<\'a>', kind: 'struct', crate: 'zenpixels', homeTab: 'views',
      statusBadge: '0.6 Concrete Struct',
      badges: ['Covariant in \'a', 'Intrinsic bands', '.rows() .bands() .as_strided()'],
      summary: 'Zero-copy borrowed view (immutable or mutable) over single-slab or banded packed color pixels. Real concrete struct — \'long automatically shortens to \'short, and scanline iteration via .rows() / .rows_mut() eliminates manual y * stride math.',
      specDelta: 'Replaces Raster<Slice<\'a>, ...> + BandedView with ONE covariant struct; adds .rows()/.rows_mut(), .bands()/.bands_mut(), .with_format(), and .as_strided() -> Option<(&[u8], usize)>.',
      anatomy: [
        ['rows() / rows_mut() / rows_as::<P>()', 'Primary scanline iterator (strips row padding, crosses bands at 0 div cost)'],
        ['bands() / bands_mut() → BandView<\'a>', 'Infallible contiguous slab + stride_bytes() for streaming push/pull codecs'],
        ['as_strided() → Option<(&\'a [u8], usize)>', 'Couples flat slice + byte stride when band_count() == 1'],
        ['with_format(spec) → Result<Self>', 'Zero-alloc layout-checked color metadata swap preserving bands & stride'],
      ],
      contracts: [
        'PixelView<\'long> coerces automatically to PixelView<\'short>; no manual reborrows.',
        'buf.as_view() and view.crop(rect) allocate 0 heap bytes for both single-slab and banded images.',
      ],
      gotchas: [
        'PixelViewMut<\'a> is necessarily invariant in \'a (&mut [u8]) and clears cached SampleClaims.',
      ],
      code: `use zenpixels::{PixelBuf, PixelView};

fn sum_first_channel<'a>(caller: PixelView<'a>, reduced: Option<PixelBuf>) -> u64 {
    let active: PixelView<'_> = match &reduced {
        Some(buf) => buf.as_view(),
        None => caller,
    };
    active.rows().map(|r| u64::from(r[0])).sum()
}`,
    },
    PlaneView: {
      id: 'PlaneView', name: 'PlaneView<\'a> / PlaneViewMut<\'a>', kind: 'struct', crate: 'zenpixels', homeTab: 'views',
      statusBadge: '0.6 Concrete Struct',
      badges: ['Unifies GridView + PlaneView', '4-arg tight from_samples', 'Covariant in \'a'],
      summary: 'Zero-copy borrowed view of any single 2D plane (Y, Cb, Cr, CbCr, Depth, Matte, or raw numerical plane) with intrinsic bands, 4-arg tight from_samples(slice, w, h, format), .rows(), .bands(), and .as_strided().',
      specDelta: 'Unifies GridView + PlaneView + BandedPlaneView into one concrete covariant struct and restores 4-arg tight from_samples() inferring w * format.components().',
      anatomy: [
        ['from_samples(slice, w, h, format)', '4 args — infers tight stride w * usize::from(format.components())'],
        ['from_samples_strided(slice, w, h, SampleStride(s), format)', 'Explicit SampleStride newtype for padded video/hardware rows'],
        ['rows() / bands() / as_strided()', 'Same scanline-first zero-cost accessors as PixelView'],
        ['try_raw_word_grid::<S>() → TypedGridView<\'a, S>', 'Hoists P010 / U10_LSB raw-word validation once per frame'],
      ],
      contracts: [
        'Covariant in \'a; row(y) returns &\'a [u8]; rows() strips trailing stride padding.',
      ],
      gotchas: [
        'For compile-time typed numerical grids without PlaneFormat, narrow to TypedGridView<\'a, T>.',
      ],
      code: `use zenpixels::{PlaneFormat, PlaneView, SampleStride};

let tight_uv = PlaneView::from_samples(uv_u16, cw, ch, PlaneFormat::p010_cbcr())?;
let padded_uv = PlaneView::from_samples_strided(uv_u16, cw, ch, SampleStride(stride_words), PlaneFormat::p010_cbcr())?;`,
    },
    PlanarView: {
      id: 'PlanarView', name: 'PlanarView<\'a> / PlanarViewMut<\'a>', kind: 'struct', crate: 'zenpixels', homeTab: 'views',
      statusBadge: '0.6 Concrete Struct',
      badges: ['1..=3 inline (>3 spill)', '0 heap alloc', 'Intrinsic co-bands'],
      summary: 'Zero-copy borrowed view of 1..=255 primary planes (1..=3 stored inline on the stack with 0 heap allocation; 4..=255 spill to Box<[PlaneView]> with 0 B struct growth), carrying crop_origin, ChromaSiting, MatrixCoefficients, SignalRange, and color metadata.',
      specDelta: 'Promoted to a concrete covariant struct with intrinsic co-band support (deleting BandedPlanarView), bump-carving (carve_from_bytes), and arena allocation (new_leaked_in).',
      anatomy: [
        ['planes: InlinePlanes<PlaneView<\'a>>', '1..=3 plane views inline on stack (0 alloc); 4..=255 Box<[T]> spill'],
        ['width: u32, height: u32, crop_origin: (u32, u32)', 'Luma extent and absolute chroma crop origin'],
        ['bands() / strips(max_rows)', 'Co-registered contiguous plane bands and native Strip::Planar streaming'],
      ],
      contracts: [
        'Wrapping contiguous planar rows in Strip::Planar(planar) is infallible and zero-copy.',
        'Bridges directly from zencodec::frame::MappedPlanes for video frames.',
      ],
      gotchas: [
        'PlanarView::crop() validates subsampling alignment and updates crop_origin automatically.',
      ],
      code: `use zenpixels::{PlanarView, Strip, StripEntry};

let planar = PlanarView::new(w, h, &[y_view, u_view, v_view])?;
let entry = StripEntry { start_y: 0, strip: Strip::Planar(planar) };`,
    },
    BandView: {
      id: 'BandView', name: 'BandView<\'a> / BandViewMut<\'a>', kind: 'struct', crate: 'zenpixels', homeTab: 'views',
      statusBadge: '0.6 Infallible Slab',
      badges: ['Copy + covariant', 'Infallible stride_bytes()', '1 or N slabs'],
      summary: 'Guaranteed single contiguous strided slab yielded by PixelBuf::bands() / PixelView::bands() (1 item for normal images, N items for banded images). Gives streaming push/pull codecs and SIMD transpose kernels infallible (as_bytes(), stride_bytes()) with zero Option checks.',
      specDelta: 'Zero-cost abstraction that makes intrinsic bands in PixelBuf/PixelView ergonomic for every streaming codec (zenjpeg, zenpng, orient SIMD).',
      anatomy: [
        ['start_y() → u32, width() → u32, height() → u32', 'Global row offset and exact band dimensions'],
        ['as_bytes() → &\'a [u8], stride_bytes() → usize', 'Infallible contiguous slab + byte stride (always single slab!)'],
        ['rows() / rows_mut() / try_typed_grid::<P>()', 'Direct scanline iteration and 32B SIMD kernel narrowing'],
      ],
      contracts: [
        'Every streaming encoder calling for band in view.bands() { enc.push(band.as_bytes(), band.height(), band.stride_bytes())?; } supports 100 MP banded images automatically with 0 alloc.',
      ],
      gotchas: [
        'start_y() is non-zero for bands 1..N; pass it to row-dependent dithering kernels.',
      ],
      code: `use zenpixels::PixelView;

fn push_all_bands(view: PixelView<'_>, mut push: impl FnMut(&[u8], usize, usize)) {
    for band in view.bands() {
        push(band.as_bytes(), band.height() as usize, band.stride_bytes());
    }
}`,
    },
    TypedGridView: {
      id: 'TypedGridView', name: 'TypedGridView<\'a, T> / Mut', kind: 'struct', crate: 'zenpixels', homeTab: 'views',
      statusBadge: '0.6 Unified Kernel View',
      badges: ['32 B (64-bit) Copy', 'Simd64 RGB fixed!', 'const fn + 0 div'],
      summary: 'The single 4-word Copy SIMD kernel view (data: &\'a [u8], stride_bytes: usize, width_elems: u32, height: u32). Unifies PR #188\'s Typed<P>, Samples<S>, and RawWords<S> into one concrete covariant struct and fixes RowAlign::Simd64 rejection on 3-channel RGB.',
      specDelta: 'Checks stride_bytes % align_of::<T>() == 0 (fixing 2/3 of Simd64 RGB widths!), moves % size_of::<T>() exclusively to try_as_imgref(), and stores u32 height (eliminating raw_slice_height division!).',
      anatomy: [
        ['data: &\'a [u8] (16 B) + stride_bytes: usize (8 B)', 'Active trimmed byte extent and byte row pitch'],
        ['width_elems: u32 (4 B) + height: u32 (4 B)', 'Total = 32 B on 64-bit (4 machine words!); const fn, 0 division'],
        ['try_typed_grid::<[f32; 3]>()', 'Checked full-width pixels: row(y) → &\'a [[f32; 3]] (len w)'],
        ['try_sample_grid::<f32>()', 'Checked BitPacking::Full scalars: row(y) → &\'a [f32] (len w * channels)'],
        ['try_raw_word_grid::<u16>()', 'Checked container words (P010 / U10_LSB): row(y) → &\'a [u16] (len w * components)'],
        ['try_as_imgref() → Option<ImgRef<\'a, T>>', 'Checks stride_bytes % size_of::<T>() == 0 only when bridging to imgref'],
      ],
      contracts: [
        'size_of::<TypedGridView<\'_, [f32; 4]>>() == 32 B on 64-bit; Copy + covariant in \'a.',
        '100% of RowAlign::Simd64 buffers succeed in try_typed_grid::<[u8; 3]>() / <[f32; 3]>() for every width.',
      ],
      gotchas: [
        'Requires a single contiguous slab — on potentially banded views iterate for band in view.bands() { let g = band.try_typed_grid::<P>()?; }.',
      ],
      code: `use zenpixels::{PixelView, TypedGridView};

fn sum_red_simd64(view: PixelView<'_>) -> Result<f32, zenpixels::At<zenpixels::BufferError>> {
    let mut sum = 0.0f32;
    for band in view.bands() {
        let grid: TypedGridView<'_, [f32; 3]> = band.try_typed_grid()?;
        for row in grid.rows() { for px in row { sum += px[0]; } }
    }
    Ok(sum)
}`,
    },
    ImageSignalView: {
      id: 'ImageSignalView', name: 'ImageSignalView<\'a> / ImageSignal', kind: 'enum', crate: 'zenpixels', homeTab: 'views',
      statusBadge: '0.6 Covariant Enum',
      badges: ['2-variant pub enum', 'Replaces Raster*', 'Covariant in \'a'],
      summary: 'Clean 2-variant dynamic primary carrier uniting Packed(PixelView<\'a>) and Planar(PlanarView<\'a>) (owned counterpart: ImageSignal { Packed(PixelBuf), Planar(PlanarBuf) }). Because both variants support intrinsic bands, no separate Banded variants exist.',
      specDelta: 'Replaces PR #188\'s 4-variant Raster<AnyRef<\'a>, AnySignal<\'a>> / RasterBuf / RasterView completely.',
      anatomy: [
        ['Packed(PixelView<\'a>)', 'Single-slab or banded packed color pixels'],
        ['Planar(PlanarView<\'a>)', 'Single-slab or co-banded 1..=3 primary planes (YCbCr, NV12, P010, GBR)'],
      ],
      contracts: [
        'Exhaustive 2-arm match with zero associated-type projections; implements From<PixelView> and From<PlanarView>.',
      ],
      gotchas: [
        'For contiguous lending strips, use Strip<\'a> { Packed(BandView), Planar(PlanarView) }.',
      ],
      code: `use zenpixels::ImageSignalView;

fn dims(s: ImageSignalView<'_>) -> (u32, u32) {
    match s {
        ImageSignalView::Packed(px) => px.size(),
        ImageSignalView::Planar(pl) => pl.size(),
    }
}`,
    },
    ImageView: {
      id: 'ImageView', name: 'ImageView<\'a>', kind: 'struct', crate: 'zenpixels', homeTab: 'views',
      statusBadge: '0.6 Concrete Struct',
      badges: ['0 Vec / 0 Arc alloc', 'Infallible borrow', 'Covariant in \'a'],
      summary: 'Zero-allocation borrowed view of a primary ImageSignalView<\'a> plus 0..N registered auxiliary groups. Borrows &[PlaneGroupBuf] from ImageBuf::as_view() OR stack &[PlaneGroupView<\'a>] via ImageView::with_groups().',
      specDelta: 'Eliminates PR #188\'s heap allocation on ImageBuf::as_view() (deletes try_as_view()) and enables stack-borrowed multi-sidecar HEIC → AVIF/JXL handoffs with 0 allocations.',
      anatomy: [
        ['primary() → ImageSignalView<\'a>', 'Primary packed or planar signal (single or banded)'],
        ['group_count() / group(i) → Option<PlaneGroupView<\'a>>', 'O(1) projection over borrowed group slice (0 Vec alloc)'],
        ['gain_map() → Option<GainMapView<\'a>>', 'Statically typed GainMapView projection when a GainMap group exists'],
      ],
      contracts: [
        'Every ImageView constructor and ImageBuf::as_view() is O(1), infallible (on borrow), and performs 0 heap allocations.',
      ],
      gotchas: [
        'Selecting primary() ignores attached GainMap/Depth groups; pass ImageView to ConvertPlan or gain_map().',
      ],
      code: `use zenpixels::{ImageBuf, ImageView};

fn inspect(img: &ImageBuf) {
    let view: ImageView<'_> = img.as_view(); // O(1), infallible, 0 heap allocs
    if let Some(gm) = view.gain_map() {
        let _ = gm.metadata();
    }
}`,
    },
    RowsIter: {
      id: 'RowsIter', name: 'Rows<\'a> / RowsMut<\'a>', kind: 'struct', crate: 'zenpixels', homeTab: 'views',
      statusBadge: '0.6 Scanline-First',
      badges: ['ExactSize + DoubleEnded', '0 per-row div', 'Safe unpadded tail'],
      summary: 'Zero-cost scanline iterators on PixelBuf, PixelView, PixelViewMut, PlaneBuf, PlaneView, and BandView yielding exact active &[u8] / &mut [u8] rows (padding stripped). Uses safe split_at_mut advancement so unpadded final rows never panic and band seams cost 0 divisions per row.',
      specDelta: 'Eliminates ~41 manual y * stride_bytes() loops across ultrahdr, zenavif, zenjpeg, zenwebp, and zenpipe while working identically on 1-band and N-band buffers.',
      anatomy: [
        ['view.rows() → Rows<\'a>', 'Yields exact active &[u8] of length row_bytes() (disjoint, covariant \'a)'],
        ['view_mut.rows_mut() → RowsMut<\'a>', 'Yields disjoint &\'a mut [u8] rows (supports .zip() and multi-row borrows)'],
        ['view.rows_as::<P>() / rows_as_mut::<P>()', 'Checked once at iterator creation; yields exact &[P] / &mut [P] rows'],
      ],
      contracts: [
        '100% #![forbid(unsafe_code)] and handles tight-tail external slices of length (h - 1) * stride + row_bytes.',
        'Band transitions happen once per ~1,000+ rows via a cold path; inner loop is a single contiguous slice cursor.',
      ],
      gotchas: [
        'Mutable rows_mut() invalidates SampleClaims on the parent buffer before yielding the first row.',
      ],
      code: `use zenpixels::{PixelBuf, PixelFormat};

let mut dst = PixelBuf::new(w, h, PixelFormat::RGBA8_SRGB)?;
for (src_row, dst_row) in src.rows().zip(dst.rows_mut()) {
    dst_row.copy_from_slice(src_row);
}`,
    },
    Strip: {
      id: 'Strip', name: 'Strip<\'a>', kind: 'enum', crate: 'zenpixels', homeTab: 'views',
      statusBadge: '0.6 Covariant Enum',
      badges: ['2-variant pub enum', 'Infallible wrap', 'Guaranteed single slab'],
      summary: 'One contiguous borrowed lending strip yielded by decoders and pipelines: either Packed(BandView<\'a>) (guaranteed single-slab with infallible stride_bytes()) or Planar(PlanarView<\'a>).',
      specDelta: 'Replaces Raster<Slice<\'a>, AnySignal<\'a>> alias with a 2-variant covariant enum whose Packed arm is guaranteed contiguous.',
      anatomy: [
        ['Packed(BandView<\'a>)', 'Contiguous strided packed rows with infallible as_bytes() + stride_bytes()'],
        ['Planar(PlanarView<\'a>)', 'Contiguous 1..=3 primary plane rows (native JPEG MCU strip, AV1/VP9 rows)'],
      ],
      contracts: [
        'Constructing Strip::Packed(band) or Strip::Planar(planar) is infallible and 0-cost.',
        'Cross-codec routers match exhaustively on 2 variants.',
      ],
      gotchas: [
        'Borrow lasts only until the producer\'s next next_strip() call; consume or copy into caller pool before advancing.',
      ],
      code: `use zenpixels::Strip;

match entry.strip {
    Strip::Packed(band) => encoder.push_rows(band.as_bytes(), band.height(), band.stride_bytes())?,
    Strip::Planar(planes) => encoder.push_planar(planes)?,
}`,
    },
    StripEntry: {
      id: 'StripEntry', name: 'StripEntry<\'a>', kind: 'struct', crate: 'zenpixels', homeTab: 'views',
      statusBadge: '0.6 Locked',
      badges: ['start_y + Strip<\'a>', 'Global row index', 'Dither-consistent'],
      summary: 'Pairs a contiguous borrowed Strip<\'a> with its global starting luma row start_y relative to the declared frame, ensuring ordered dithering and vertical chroma phase remain identical across strip splits.',
      specDelta: 'Carries the concrete 2-variant Strip<\'a> enum.',
      anatomy: [
        ['pub start_y: u32', 'Zero-based luma row index within the full frame'],
        ['pub strip: Strip<\'a>', 'Contiguous Packed or Planar borrowed rows'],
      ],
      contracts: [
        'Monotonic non-overlapping coverage from 0..height; final strip may be shorter than max_rows.',
      ],
      gotchas: [
        'Global start_y is mandatory for deterministic ordered dithering parity between streaming and eager conversion.',
      ],
      code: `use zenpixels::{Strip, StripEntry};

let entry = StripEntry { start_y: 16, strip: Strip::Packed(band_view) };
assert_eq!(entry.start_y, 16);`,
    },

    /* ================= TAB 6: CONVERSIONS ================= */
    ConvertPolicy: {
      id: 'ConvertPolicy', name: 'ConvertPolicy', kind: 'struct', crate: 'zenpixels-convert', homeTab: 'conversions',
      statusBadge: '0.6 Locked',
      badges: ['lossless() default', 'Explicit opt-in gates', 'Eager + Lazy shared'],
      summary: 'Governs every pixel conversion across PixelPlan, ConvertPlan, RowPlan, OutputPlan, PlanarCapturePlan, and ConvertExt. Defaults to lossless() — refusing silent bit-depth narrowing, alpha discard, gamut clipping, range scaling, or HDR tone mapping until explicitly permitted.',
      specDelta: 'Unchanged semantic rigor; shared identically across eager and streaming pipelines.',
      anatomy: [
        ['ConvertPolicy::lossless() / permissive()', 'Strict default vs explicit lossy opt-in preset'],
        ['depth / alpha / gamut / hdr_tonemap / range', 'Independent orthogonal permission dials (Round, Dither, Matte, Clip, BT.2408)'],
        ['with_color_services(ColorServices)', 'Injects CMS backend (moxcms / lcms2) and custom ToneMapper'],
        ['with_accelerators(Accelerators)', 'Binds SIMD dispatch preset without rooting unused kernels'],
      ],
      contracts: [
        'Silent lossy conversion is impossible under default policy; refusals return exact ConvertError variants.',
      ],
      gotchas: [
        'For HDR → SDR conversion, attach a tone-map policy and resolve PeakSource explicitly.',
      ],
      code: `use zenpixels_convert::{ConvertPolicy, DepthPolicy};

let policy = ConvertPolicy::lossless()
    .with_depth(DepthPolicy::Dither);`,
    },
    ColorServices: {
      id: 'ColorServices', name: 'ColorServices / Accelerators', kind: 'struct', crate: 'zenpixels-convert', homeTab: 'conversions',
      statusBadge: '0.6 Locked',
      badges: ['DI for CMS & Tonemap', 'WASM-friendly presets', 'Cache-keyed'],
      summary: 'Dependency-injection bundle for ICC CMS backends (CmsBinding wrapping moxcms/lcms2 with cache_key), custom ToneMapper, and SIMD Accelerators presets (WEB_SDR, WEB_HDR, ROW_PIPELINE, ALL) that control binary/WASM reachability.',
      specDelta: 'Unchanged DI contract.',
      anatomy: [
        ['CmsBinding (id, revision, backend, quote)', 'Pluggable ICC transform engine without hard-coding one CMS crate'],
        ['ToneMapper', 'Pluggable HDR→SDR curve (BT.2408, BT.2446A, AgX, custom)'],
        ['Accelerators::WEB_SDR / WEB_HDR / ROW_PIPELINE / ALL', 'Fine-grained SIMD function-pointer bundles for tight WASM size'],
      ],
      contracts: [
        'ColorServices::strict_no_icc() refuses ICC transforms explicitly when running in minimal no-CMS builds.',
      ],
      gotchas: [
        'Installing Accelerators::ALL roots every enabled SIMD family; pick narrow presets in WASM.',
      ],
      code: `use zenpixels_convert::accelerators;

accelerators::enable_web_sdr(); // keeps WASM lean while accelerating sRGB/P3 paths`,
    },
    OutputPlan: {
      id: 'OutputPlan', name: 'OutputPlan / Negotiate', kind: 'struct', crate: 'zenpixels-convert', homeTab: 'conversions',
      statusBadge: '0.6 Locked',
      badges: ['Codec negotiation', 'EncodeReady<\'a>', 'ICC/CICP signaling'],
      summary: 'Selects the cheapest encoder-supported PixelFormat (Negotiate::select), converts pixels only when required (returning PixelCow::Borrowed when zero-copy), and produces authoritative ResolvedSignaling (ICC/CICP) + HdrMetadata in EncodeReady<\'a>.',
      specDelta: 'Benefits from covariant PixelView<\'a> inside PixelCow<\'a>.',
      anatomy: [
        ['OutputPlan::adapt_for_encode(view, origin, supported, policy, peak, sig)', 'One-call negotiate + adapt + tag resolution'],
        ['EncodeReady<\'a> → (PixelCow<\'a>, ResolvedSignaling, HdrMetadata)', 'Borrowed or converted pixels paired with exact container tags to write'],
      ],
      contracts: [
        'Guarantees emitted container ICC/CICP matches the actual encoded pixel values (never stale source tags).',
      ],
      gotchas: [
        'Always pass the source ColorOrigin so lossless passthrough can preserve original ICC bytes.',
      ],
      code: `use zenpixels::{ColorOrigin, PixelFormat};
use zenpixels_convert::{ConvertPolicy, OutputPlan, OutputSignaling, PeakSource};

let (_neg, ready) = OutputPlan::adapt_for_encode(
    view, &ColorOrigin::default(), &[PixelFormat::RGB8_SRGB],
    &ConvertPolicy::lossless(), PeakSource::MetadataOnly, OutputSignaling::PreferCicp,
)?;`,
    },
    RowPlan: {
      id: 'RowPlan', name: 'RowPlan', kind: 'struct', crate: 'zenpixels-convert', homeTab: 'conversions',
      statusBadge: '0.6 Locked',
      badges: ['Stateless row kernel', '1 KiB stack tile', 'Direct sink fusion'],
      summary: 'Compiled, reusable row-level conversion kernel (Byte, FastRow, 64-px Strip, or CMS) shared by eager PixelPlan, ConvertPlan, OutputPlan, and bounded streaming ConvertPlan::convert_*_into.',
      specDelta: 'Unchanged fast inner loop (279.4 µs on 1080p RGB8→BGRA8).',
      anatomy: [
        ['convert_row_at(y, src_bytes, dst_bytes)', 'Converts one row using global y for deterministic dithering'],
        ['is_identity() → bool', 'Lets streaming stages skip allocation and forward source pointers verbatim'],
      ],
      contracts: [
        'Uses a 1 KiB stack tile and zero per-row heap allocations; safe to share across threads (&self).',
      ],
      gotchas: [
        'RowPlan operates on already-packed rows; planar inputs reconstruct first via PlanarReconstructionOptions or ConvertPlan::convert_signal.',
      ],
      code: `use zenpixels::PixelFormat;
use zenpixels_convert::{ConvertPolicy, RowPlan};

let plan = RowPlan::build(&PixelFormat::RGB8_SRGB, &PixelFormat::BGRA8_SRGB, &ConvertPolicy::lossless())?;
plan.convert_row_at(0, src_row, dst_row)?;`,
    },
    PixelPlan: {
      id: 'PixelPlan', name: 'PixelPlan', kind: 'struct', crate: 'zenpixels-convert', homeTab: 'conversions',
      statusBadge: '0.6 Renamed',
      badges: ['Packed PixelSource', 'Single & banded', 'Erased dyn loop'],
      summary: 'Whole-frame conversion planner for packed color carriers (PixelBuf / PixelView — both single-slab and banded). Resolves HDR peak requirements, compiles a RowPlan, and runs a shared non-generic row loop with how-far Pulse cancellation.',
      specDelta: 'Renamed from ImagePlan (0.5 compat dropped!) so its name honestly matches its packed PixelBuf/PixelView domain while ConvertPlan handles multi-group ImageView and PlanarView.',
      anatomy: [
        ['PixelPlan::build(src, dst, policy, peak)', 'Validates conversion legality and peak strategy'],
        ['convert(src) → Result<PixelBuf> / convert_into(src, dst, pulse)', 'Executes across single or banded buffers via .rows()/.bands()'],
        ['needs_measured_peak_pass(policy) → bool', 'Checked from header info() before scanning strips'],
      ],
      contracts: [
        'Preserves pending Orientation (never silently rotates pixels); row math is non-generic to avoid monomorphization bloat.',
      ],
      gotchas: [
        'For ImageView / PlanarView inputs, use ConvertPlan.',
      ],
      code: `use zenpixels::PixelFormat;
use zenpixels_convert::{ConvertPolicy, PeakSource, PixelPlan};

let plan = PixelPlan::build(
    &PixelFormat::RGBA16_BT2020_PQ, &PixelFormat::RGB8_SRGB,
    &ConvertPolicy::permissive(), PeakSource::Measured,
)?;
let sdr = plan.convert(&hdr_buf)?;`,
    },
    ConvertPlan: {
      id: 'ConvertPlan', name: 'ConvertPlan', kind: 'struct', crate: 'zenpixels-convert', homeTab: 'conversions',
      statusBadge: '0.6 New Entry Point',
      badges: ['ImageView & Planar', 'GainMap-safe', 'Policy-gated'],
      summary: 'High-level orchestrator for dynamic ImageView<\'_> and ImageSignalView<\'_>: routes packed primary through PixelPlan, planar primary through PlanarReconstructionOptions + PixelPlan, and explicitly handles or refuses unrendered GroupRole::GainMap groups so HDR gain maps are never silently dropped.',
      specDelta: 'NEW in locked 0.6 spec: closes the naming/behavior gap left when ImagePlan only accepted packed PixelSource.',
      anatomy: [
        ['ConvertPlan::convert_signal(signal, dst, policy)', 'Handles Packed(PixelView) or Planar(PlanarView) transparently'],
        ['ConvertPlan::convert_image(img, dst, policy)', 'Converts primary & non-rendering auxiliaries; refuses unrendered GainMap'],
        ['ConvertPlan::convert_image_with_gain_map(img, gm_cfg, dst, policy)', 'Streams ISO 21496-1 GainMap reconstruction when Some(&cfg), refuses None'],
        ['ConvertPlan::convert_gain_map(gm_view, gm_cfg, dst, policy, peak, pulse)', 'Streams directly from static zero-Vec GainMapView'],
      ],
      contracts: [
        'Never silently discards an attached GainMap group when converting an ImageView.',
      ],
      gotchas: [
        'When you already hold a concrete PixelBuf/PixelView, PixelPlan avoids dynamic ImageSignal dispatch.',
      ],
      code: `use zenpixels::PixelFormat;
use zenpixels_convert::{ConvertPlan, ConvertPolicy};

let out = ConvertPlan::convert_signal(
    img.primary(),
    &PixelFormat::RGB8_SRGB,
    &ConvertPolicy::lossless(),
)?;`,
    },
    GainMapApplier: {
      id: 'GainMapApplier', name: 'GainMapApplier & PlanarCapturePlan', kind: 'struct', crate: 'zenpixels-convert', homeTab: 'conversions',
      statusBadge: '0.6 Concrete Structs',
      badges: ['Accepts GainMapView', 'Packed ↔ YCbCr', 'Streaming & Eager'],
      summary: 'Specialized multi-layer & planar engines: GainMapApplier reconstructs ISO 21496-1 HDR from statically proven GainMapView<\'a> (0 Vec alloc), while PlanarCapturePlan + CaptureScratch convert packed RGB ↔ YCbCr/planar with exact chroma siting.',
      specDelta: 'GainMapApplier accepts GainMapView<\'a> directly (0 descriptor heap alloc) and PlanarCapturePlan captures packed rows into subsampled YCbCr planes in O(width) memory.',
      anatomy: [
        ['apply_gain_map_view_with(&gm_view, &cfg, pulse) → Result<PixelBuf>', 'Eager packed-or-planar ISO 21496-1 HDR reconstruction'],
        ['PlanarReconstructionOptions::nearest() / bilinear()', 'Planar → packed chroma upsampling with exact crop phase'],
        ['PlanarCapturePlan::build(...) + CaptureScratch', 'Packed → YCbCr/planar capture with reusable scratch'],
      ],
      contracts: [
        'Streaming and eager bilinear reconstruction and gain-map rendering produce bit-exact identical output across seams.',
      ],
      gotchas: [
        'Base and map must share compatible Orientation; pass GainMapOrientation::Bake when physical rotation is desired.',
      ],
      code: `use zenpixels_convert::gainmap::{GainMapApplyConfig, apply_gain_map};

let cfg = GainMapApplyConfig::from_headroom_stops(3.0);
let hdr = apply_gain_map(&gain_map_view, &cfg, None)?;`,
    },
    StripSource: {
      id: 'StripSource', name: 'StripSource', kind: 'trait', crate: 'zenpixels', homeTab: 'conversions',
      statusBadge: '0.6 Zero-GAT Stream',
      badges: ['1-pass lending', '0 GATs', 'FrameInfo upfront'],
      summary: 'Core one-pass lending strip producer implemented by network/pipe decoders, ResidentStrips<\'a>, and lazy combinators. Declares complete FrameInfo up front before yielding StripEntry<\'_> chunks.',
      specDelta: 'Replaces RasterInfo with FrameInfo (no FormatCow/ColorCow) and pairs with zero-GAT RewindStripSource.',
      anatomy: [
        ['type Error', 'Source-specific located error (IntoConvertError at conversion boundary)'],
        ['fn info(&self) -> FrameInfo<\'_>', 'Complete frame dimensions, signal, orientation, HDR, and origin before reading strips'],
        ['fn next_strip(&mut self) -> Result<Option<StripEntry<\'_>>, Self::Error>', 'Borrows next contiguous Packed(BandView) or Planar strip until next call'],
      ],
      contracts: [
        'One-pass streams never silently buffer a whole frame in RAM; measured HDR peak requires RewindStripSource at compile time.',
      ],
      gotchas: [
        'Returned StripEntry<\'_> borrows &mut self; finish processing or copy before calling next_strip() again.',
      ],
      code: `use zenpixels::{StripEntry, StripSource};

fn count_rows<S: StripSource>(src: &mut S) -> Result<u32, S::Error> {
    let mut rows = 0;
    while let Some(StripEntry { strip, .. }) = src.next_strip()? {
        rows += strip.height();
    }
    Ok(rows)
}`,
    },
    RewindStripSource: {
      id: 'RewindStripSource', name: 'RewindStripSource & Fan-Out', kind: 'trait', crate: 'zenpixels', homeTab: 'conversions',
      statusBadge: '0.6 Zero-GAT Stream',
      badges: ['0 GATs!', '&self fan-out + &mut rewind', 'Supports TempFile / Seek'],
      summary: 'Replaces PR #188\'s GAT OpenStripSource with two orthogonal zero-GAT capabilities: (1) &\'a T: IntoStripSource for lock-free concurrent &self fan-out from resident buffers, and (2) RewindStripSource::rewind(&mut self) for single-owner multi-pass replay (ResidentStrips, TempFileSource, Read+Seek, and scratch-reusing Windowed / internal bounded streaming).',
      specDelta: 'Deletes GAT OpenStripSource and ReplayError; inspects info() first so SDR/Fixed/Declared paths do 0 wasted passes.',
      anatomy: [
        ['&\'a PixelBuf / &\'a PlanarBuf / &\'a ImageBuf: IntoStripSource', 'Lock-free multi-thread fan-out via (&cached).strips(max_rows) — 0 GATs'],
        ['trait RewindStripSource: StripSource', 'Single method: fn rewind(&mut self) -> Result<(), Self::Error>'],
        ['info()-first peak check', 'Inspects self.info() BEFORE reading or rewinding — 0 wasted passes'],
      ],
      contracts: [
        'Rewinding Windowed / ResidentStrips resets cursor indices and reuses existing StreamScratch in place.',
      ],
      gotchas: [
        'Use &self fan-out ((&cache).strips(16)) for parallel threads; use RewindStripSource for sequential two-pass analysis.',
      ],
      code: `use zenpixels::{ImageSignalView, PeakSource};
use zenpixels_convert::{ConvertPlan, ConvertPolicy, PlanarReconstructionOptions};

// Checks info() FIRST; streams bounded 16-row windows (rewinding ONLY if HDR peak scan is needed):
let out = ConvertPlan::convert_signal_with_options(
    ImageSignalView::Planar(cached_planar.as_view()),
    &dst_fmt,
    &policy,
    PeakSource::Measured,
    PlanarReconstructionOptions::bilinear(),
    pulse,
)?;`,
    },
    StreamScratch: {
      id: 'StreamScratch', name: 'Windowed<S> & StreamScratch', kind: 'struct', crate: 'zenpixels', homeTab: 'conversions',
      statusBadge: '0.6 Pool / Video',
      badges: ['Clipped real halo', '0 allocs frames 2..N', 'L2 strip ring'],
      summary: 'Windowed<S> maintains a bounded rolling ring buffer providing symmetric clipped vertical halo context (core_rows + halo_radius) with real-edge clipping. StreamScratch lets callers reuse 64B-aligned strip/window buffers across 60 fps video frames or high-QPS jobs.',
      specDelta: 'Allows Windowed and bounded streaming pipelines to run frame 2..N with zero heap allocations.',
      anatomy: [
        ['WindowedConfig::new(core_rows, halo_radius)', '0 halo for nearest/4:4:4; max_subsampling_y halo for bilinear 4:2:0'],
        ['StreamScratch::new() / with_pool(&BufferPool)', 'Reusable 64B-aligned ring & conversion scratch across frames'],
        ['reset()', 'Clears frame cursor state while retaining allocated backing capacity'],
      ],
      contracts: [
        'Memory stays bounded by width * (core_rows + 2 * halo_radius), independent of frame height.',
        'Real frame edges are clipped, never artificially mirrored or zero-padded.',
      ],
      gotchas: [
        'A producer that hands over the entire frame in a single strip forces frame-sized scratch; emit bounded 8..64-row strips.',
      ],
      code: `use zenpixels::{BufferPool, StreamScratch};

let pool = BufferPool::new(4 * 1024 * 1024);
let mut scratch = StreamScratch::with_pool(pool);
scratch.reset(); // retains allocated 64B capacity for next frame`,
    },
    LazyPipeline: {
      id: 'LazyPipeline', name: 'ConvertExt | ConvertPlan (Bounded Streaming)', kind: 'trait', crate: 'zenpixels-convert', homeTab: 'conversions',
      statusBadge: '0.6 Unified + Bounded Stream',
      badges: ['Unified ConvertExt', '1-pass planar SIMD', '16-row bounded streaming'],
      summary: 'Unified conversion across Pixel*, Planar*, ImageSignal*, and Image* via ConvertExt (.convert_to / .convert_into / .to_rgba8) and ConvertPlan. Automatically selects 1-pass planar SIMD when bit-exact, or internal 16-row bounded streaming into any PixelSink with zero full-frame intermediate.',
      specDelta: 'Unifies packed, planar, signal, and gain-map conversion under ConvertExt / ConvertPlan while keeping internal 16-row streaming machinery private.',
      anatomy: [
        ['ConvertExt::convert_to / convert_into', 'One-shot conversion across packed, planar, ImageSignal, and Image carriers'],
        ['ConvertExt::to_rgba8 / to_bgra8', 'HDR-safe 8-bit sRGB helpers under ConvertPolicy::codec_fit() (PQ + HLG supported)'],
        ['ConvertPlan::convert_signal_into_with_options', '1-pass SIMD or 16-row bounded planar reconstruction + RowPlan fusion into any PixelSink'],
        ['ConvertPlan::convert_image_into_with_options', 'Streams gain-map reconstruction directly into any PixelSink with caller PlanarReconstructionOptions'],
      ],
      contracts: [
        'Matches 2-pass reconstruct_f32 + PixelPlan::convert to 0 bits across odd crops, seams, and ordered dithering.',
        'ImageView / ImageBuf always refuse unacknowledged GroupRole::GainMap.',
      ],
      gotchas: [
        'Streaming gain-map conversion requires Identity or explicit GainMapOrientation::Passthrough.',
      ],
      code: `use zenpixels::{ImageSignalView, PeakSource, PixelFormat};
use zenpixels_convert::{ConvertPlan, ConvertPolicy, PlanarReconstructionOptions};

// Planar frame → direct encoder sink (1-pass SIMD or 16-row bounded streaming, 0 full-frame RGB alloc):
ConvertPlan::convert_signal_into_with_options(
    ImageSignalView::Planar(planar_view),
    &mut encoder_sink,
    &ConvertPolicy::permissive(),
    PeakSource::Measured,
    PlanarReconstructionOptions::bilinear(),
    pulse,
)?;`,
    },
  };

  const ALIASES = {
    SampleType: 'SampleLayout', ChannelOrder: 'SampleLayout', BitPacking: 'SampleLayout',
    Primaries: 'ColorSpace', CustomPrimaries: 'ColorSpace', Transfer: 'ColorSpace',
    AlphaMode: 'ColorSpace', SignalRange: 'ColorSpace', DiffuseWhite: 'HdrMetadata',
    HlgRendering: 'HdrMetadata', ContentLightLevel: 'HdrMetadata', MasteringDisplay: 'HdrMetadata',
    Cicp: 'ColorOrigin', OriginKind: 'ColorOrigin', formats: 'PixelFormat',
    ExactDepth: 'SampleClaims', FloatClaims: 'SampleClaims',
    PooledSamples: 'BufferPool', AlignedSamples: 'BufferPool',
    ByteStorage: 'PixelStorage', ByteStorageMut: 'PixelStorage',
    PlaneRole: 'PlaneFormat', ChromaSiting: 'PlanarLayout', MatrixCoefficients: 'PlanarLayout',
    SampleEncoding: 'CodePlane',
    SignedFraction: 'GainMapMetadata', UnsignedFraction: 'GainMapMetadata',
    GainMapColorSpace: 'GainMapMetadata', GainMapDirection: 'GainMapMetadata',
    DepthKind: 'GroupRole', MatteKind: 'GroupRole', PlaneGroupView: 'PlaneGroupBuf',
    PixelViewMut: 'PixelView', PlaneViewMut: 'PlaneView', PlanarViewMut: 'PlanarView',
    BandViewMut: 'BandView', TypedGridViewMut: 'TypedGridView',
    ImageSignal: 'ImageSignalView', Rows: 'RowsIter', RowsMut: 'RowsIter',
    DepthPolicy: 'ConvertPolicy', CmsBinding: 'ColorServices', ToneMapper: 'ColorServices',
    Accelerators: 'ColorServices', Negotiate: 'OutputPlan', EncodeReady: 'OutputPlan',
    OutputSignaling: 'OutputPlan', PeakSource: 'PixelPlan', PixelSource: 'PixelPlan', PixelSink: 'PixelPlan',
    PlanarReconstructionOptions: 'GainMapApplier', PlanarCapturePlan: 'GainMapApplier', CaptureScratch: 'GainMapApplier',
    GainMapApplyConfig: 'GainMapApplier', apply_gain_map: 'GainMapApplier',
    IntoStripSource: 'RewindStripSource', ResidentStrips: 'RewindStripSource',
    ConvertExt: 'LazyPipeline', MapErr: 'StripSource',
    Windowed: 'StreamScratch', WindowedConfig: 'StreamScratch',
    ConvertPlan: 'LazyPipeline',
    FrameInfo: 'StripSource', Nits: 'HdrMetadata',
  };

  const REFINEMENTS = [
    {
      id: 'L1',
      title: 'Zero 0.5 compat & 5 concrete covariant carrier families',
      issue: 'Public Grid<B, L>, Raster<B, S, G>, FormatCow, ColorCow, Samples<S>, RawWords<S>, and Banded* created associated-type lifetime invariance and steep cognitive load.',
      rec: 'Locked: PixelBuf/PixelView (packed), PlaneBuf/PlaneView (single plane), PlanarBuf/PlanarView (multi-plane), ImageBuf/ImageView + GainMapImage/GainMapView (groups), and 32B Copy TypedGridView<T> (SIMD kernel proof).',
    },
    {
      id: 'L2',
      title: 'Intrinsic 16 MiB bands paired with .rows(), .bands() & .as_strided()',
      issue: 'Auditing all 187 workspace .stride_bytes() sites showed callers only dropped to stride math because .rows()/.rows_mut() and .with_format() did not exist.',
      rec: 'Locked: PixelBuf/PixelView (and Plane*/Planar*) carry bands intrinsically at 0 B struct bloat, with scanline-first .rows()/.rows_mut(), infallible .bands() -> BandView, .with_format(), and coupled .as_strided() -> Option<(&[u8], usize)>.',
    },
    {
      id: 'L3',
      title: 'Honest PixelPlan + ConvertPlan & zero-GAT RewindStripSource',
      issue: 'ImagePlan only converted packed PixelSource (not ImageBuf or PlanarBuf), and GAT OpenStripSource blocked mutable TempFile/Read+Seek replay.',
      rec: 'Locked: rename packed planner to PixelPlan, add ConvertPlan for dynamic ImageView/PlanarView, and replace OpenStripSource with &\'a T: IntoStripSource (fan-out) + RewindStripSource::rewind(&mut self).',
    },
  ];

  const STRUCTURES = {
    PixelFormat: {
      title: 'PixelFormat (checked interleaved descriptor)',
      kind: 'struct',
      items: [
        { label: 'layout: SampleLayout', note: '4 B Copy — SampleType + ChannelOrder + BitPacking' },
        { label: 'color: ColorSpace', note: '32 B enum — Rgb | Gray | Oklab | Xyz | Cmyk | Icc | Untagged' },
      ],
    },
    ColorSpace: {
      title: 'ColorSpace (32 B algebraic enum)',
      kind: 'enum',
      items: [
        { label: 'Rgb / RgbCustom', children: ['Primaries', 'Transfer', 'SignalRange', 'AlphaMode', 'DiffuseWhite'] },
        { label: 'Gray / Oklab / Xyz / Perceptual', note: 'Illegal fields (like Primaries on Gray) unrepresentable' },
        { label: 'Cmyk / Icc / Untagged', note: 'Arc<[u8]> ICC profile + RenderingIntent' },
      ],
    },
    PixelBuf: {
      title: 'PixelBuf (~136 B concrete packed owner)',
      kind: 'struct',
      items: [
        { label: 'storage: PixelStorage', note: 'Single slab | 16 MiB Bands | PooledSamples | External' },
        { label: 'format: PixelFormat', children: ['SampleLayout (4 B)', 'ColorSpace (32 B)'] },
        { label: 'metadata envelope', children: ['SampleClaims', 'ColorOrigin', 'HdrMetadata', 'Orientation'] },
      ],
    },
    PixelStorage: {
      title: 'PixelStorage (opaque aligned backing)',
      kind: 'enum',
      items: [
        { label: 'Owned Vec<T> / AlignedSamples', note: '64 B SIMD alignment; try_reconfigure() in place' },
        { label: 'PooledSamples / SharedAlignedSlab', note: '0-Box lease from BufferPool; Arc refcount return' },
        { label: 'External(Arc<dyn ByteStorage>)', note: 'Zero-copy foreign & accounted StorageBudget buffers' },
      ],
    },
    PixelCow: {
      title: 'PixelCow<\'a> (zero-copy borrow or own)',
      kind: 'enum',
      items: [
        { label: 'Borrowed(PixelView<\'a>)', note: '0-copy fast path when format already matches' },
        { label: 'Owned(PixelBuf)', note: 'Allocated only when conversion or transpose ran' },
      ],
    },
    PlaneBuf: {
      title: 'PlaneBuf (unified single or banded plane)',
      kind: 'struct',
      items: [
        { label: 'storage: PixelStorage', note: 'Single slab, SharedAlignedSlab + byte_offset, or bands' },
        { label: 'format: PlaneFormat', children: ['PlaneRole', 'SampleType', 'BitPacking', 'subsampling (hx, vy)'] },
      ],
    },
    PlanarBuf: {
      title: 'PlanarBuf (1..=3 planes + intrinsic co-bands)',
      kind: 'struct',
      items: [
        { label: 'planes: InlinePlanes<PlaneBuf>', note: '1..=3 planes (Y, Cb, Cr, Alpha, ...); optional single SharedAlignedSlab' },
        { label: 'layout: PlanarLayout', children: ['ChromaSiting', 'MatrixCoefficients', 'crop_origin'] },
        { label: 'metadata envelope', children: ['ColorSpace', 'ColorOrigin', 'HdrMetadata', 'Orientation'] },
      ],
    },
    GainMapImage: {
      title: 'GainMapImage (owned static HDR pair)',
      kind: 'struct',
      items: [
        { label: 'base: ImageSignal', children: ['PixelBuf (Packed)', 'PlanarBuf (Planar)'] },
        { label: 'gain_map: ImageSignal', note: 'Single- or 3-channel map (packed or planar)' },
        { label: 'metadata: GainMapMetadata', note: 'Copy rational ISO 21496-1 fractions + alternate ColorSpace' },
      ],
    },
    GainMapView: {
      title: 'GainMapView<\'a> (0-alloc borrowed HDR pair)',
      kind: 'struct',
      items: [
        { label: 'base: ImageSignalView<\'a>', children: ['PixelView', 'PlanarView'] },
        { label: 'gain_map: ImageSignalView<\'a>', note: 'Borrows full- or quarter-res gain map with 0 Vec allocs' },
        { label: 'metadata: GainMapMetadata', note: 'Copy rational fractions + Option<&ColorSpace>' },
      ],
    },
    ImageBuf: {
      title: 'ImageBuf (primary signal + auxiliary groups)',
      kind: 'struct',
      items: [
        { label: 'primary: ImageSignal', children: ['PixelBuf', 'PlanarBuf'] },
        { label: 'groups: Vec<PlaneGroupBuf>', children: ['GroupRole', 'GridRegistration', 'ImageSignal'] },
      ],
    },
    ImageView: {
      title: 'ImageView<\'a> (0-alloc multi-group borrow)',
      kind: 'struct',
      items: [
        { label: 'primary: ImageSignalView<\'a>', children: ['PixelView', 'PlanarView'] },
        { label: 'groups: &[PlaneGroupBuf | PlaneGroupView]', note: 'O(1) infallible borrow from ImageBuf::as_view()' },
      ],
    },
    ImageSignalView: {
      title: 'ImageSignalView<\'a> (covariant signal enum)',
      kind: 'enum',
      items: [
        { label: 'Packed(PixelView<\'a>)', note: 'Interleaved RGB/RGBA/Gray/CMYK view (136 B)' },
        { label: 'Planar(PlanarView<\'a>)', children: ['PlaneView [1..=3] inline', 'PlanarLayout'] },
      ],
    },
    PixelView: {
      title: 'PixelView<\'a> (136 B covariant borrowed view)',
      kind: 'struct',
      items: [
        { label: 'storage: Single | Banded', note: 'Scanline-first .rows(), infallible .bands() -> BandView, coupled .as_strided()' },
        { label: 'format: Cow<\'a, PixelFormat>', children: ['SampleLayout (4 B)', 'ColorSpace (32 B)'] },
        { label: 'sidecars', children: ['SampleClaims', 'ColorOrigin', 'HdrMetadata', 'Orientation'] },
      ],
    },
    PlanarView: {
      title: 'PlanarView<\'a> (0-alloc inline 1..=3 planes)',
      kind: 'struct',
      items: [
        { label: 'planes: InlinePlanes<PlaneView<\'a>>', note: 'Stack-inline 1..=3 planes — zero Vec allocation' },
        { label: 'interpretation', children: ['PlanarLayout', 'ColorSpace', 'Orientation'] },
      ],
    },
    TypedGridView: {
      title: 'TypedGridView<\'a, T> (32 B Copy SIMD kernel proof)',
      kind: 'struct',
      items: [
        { label: 'data: &\'a [u8]', note: 'Alignment-verified bytes (supports byte-padded Simd64 odd widths)' },
        { label: 'geometry', children: ['width: u32', 'height: u32', 'stride_bytes: usize'] },
      ],
    },
    StripEntry: {
      title: 'StripEntry<\'a> (lending stream unit)',
      kind: 'struct',
      items: [
        { label: 'start_y: u32', note: 'Top scanline coordinate in full frame' },
        { label: 'strip: Strip<\'a>', children: ['Packed(BandView)', 'Planar(PlanarView)'] },
      ],
    },
    ConvertPolicy: {
      title: 'ConvertPolicy (lossless() default gate)',
      kind: 'struct',
      items: [
        { label: 'permission gates', children: ['DepthPolicy', 'AlphaPolicy', 'GamutPolicy', 'RangePolicy'] },
        { label: 'services: ColorServices', children: ['CmsBinding', 'ToneMapper', 'Accelerators'] },
      ],
    },
    ConvertPlan: {
      title: 'ConvertPlan (dynamic ImageView / Planar / GainMap)',
      kind: 'struct',
      items: [
        { label: 'packed route: PixelPlan', children: ['RowPlan', 'Orientation'] },
        { label: 'planar & HDR route: GainMapApplier', children: ['PlanarReconstructionOptions', 'PlanarCapturePlan'] },
      ],
    },
    OutputPlan: {
      title: 'OutputPlan (atomic encoder negotiation)',
      kind: 'struct',
      items: [
        { label: 'negotiation', children: ['ConvertPolicy', 'OutputSignaling'] },
        { label: 'output: EncodeReady<\'a>', children: ['PixelCow', 'Cicp / ICC bytes'] },
      ],
    },
    LazyPipeline: {
      title: 'LazyPipeline (O(width) streaming adapters)',
      kind: 'struct',
      items: [
        { label: 'input', children: ['StripSource (1-pass)', 'RewindStripSource (2-pass)'] },
        { label: 'scratch: StreamScratch', note: 'Reusable Windowed halo ring — 0 alloc on frames 2..N' },
        { label: 'stages', children: ['ConvertPlan', 'PlanarCapturePlan', 'RowPlan'] },
      ],
    },
  };

  for (const [k, s] of Object.entries(STRUCTURES)) {
    if (TYPES[k]) TYPES[k].structure = s;
  }

  window.ZENPIXELS_SPEC = { EDGE_STYLE, TABS, TYPES, ALIASES, REFINEMENTS };
})();
