/* zenpixels 0.6 Swipeable 8-Slide Visual Tour & Interactive Flowcharts */
(function () {
  const CARRIER_IDIOMS = {
    PixelBuf: {
      title: 'PixelBuf — owned packed 2D image (1 slab or 16 MiB intrinsic bands)',
      tab: 'interleaved',
      code: `let pool = BufferPool::new(16 * 1024 * 1024);
let mut buf = pool.checkout_pixel_buf(1920, 1080, RowAlign::Simd64, PixelFormat::RGBA8_SRGB)?;
for row in buf.as_view().rows() { /* exact width * bpp, zero stride math */ }`,
    },
    PlaneBuf: {
      title: 'PlaneBuf — owned single channel plane (Y, Cb, Cr, P010, Depth)',
      tab: 'planar',
      code: `let y_plane = PlaneBuf::from_external_with_byte_offset(
    shared_slab.clone(), y_offset, w, h, y_stride, PlaneFormat::Y8_FULL,
)?;`,
    },
    PlanarBuf: {
      title: 'PlanarBuf — 1..=3 inline planes (>3 spill) on 1 shared slab',
      tab: 'planar',
      code: `let frame = pool.checkout_planar_with(1920, 1080, ChromaSiting::Mpeg2, &[
    PlaneFormat::Y8_LIMITED, PlaneFormat::CB8_LIMITED_420, PlaneFormat::CR8_LIMITED_420,
])?;`,
    },
    GainMapView: {
      title: 'GainMapView / ImageBuf — 0-alloc HDR gain-map pair or multi-auxiliary group',
      tab: 'groups',
      code: `let gm = GainMapView::new(
    base_view.into(), gain_view.into(), GainMapMetadata::default(), None,
)?; // 0 Vec allocs; works on packed OR planar YCbCr base`,
    },
    TypedGridView: {
      title: 'TypedGridView<T> — 32 B Copy SIMD kernel proof (byte-strided, color-free)',
      tab: 'views',
      code: `let grid: TypedGridView<'_, [f32; 4]> = view.try_typed_grid()?;
assert_eq!(std::mem::size_of_val(&grid), 32);
let px = grid.row(y)[x];`,
    },
  };

  function esc(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function buildSlidesHtml(basePrefix) {
    const arch = (tab, type) => `${basePrefix}types.html#tab=${tab}${type ? '&type=' + type : ''}`;

    return [
      // SLIDE 01 — 3D Animated Video & Pixel Pipeline (Claude Opus)
      {
        num: '01',
        pill: '3D Video & Pipeline',
        accent: '#f6c85f',
        html: `
          <div class="slide-head">
            <div class="slide-head-left">
              <span class="slide-tag">01 / 08 · Interactive 3D Animated Pipeline (WebGL / Canvas)</span>
              <h2 class="slide-title">Watch pixels flow: shared YCbCr slabs, 16 MiB bands, O(width) strips &amp; zero-alloc gain maps</h2>
              <p class="slide-sub">Drag to orbit, switch scenes (4:2:0 Video Slab · 16 MiB Bands · HDR Gain Map · Zero-GAT Fan-Out), scrub time or HDR boost, and watch how <code>zenpixels 0.6</code> moves 4K frames without a 99.5 MB (94.9 MiB) F32 intermediate copy.</p>
            </div>
            <a class="slide-deep" href="${arch('interleaved', 'PixelBuf')}">6-Tab Spec →</a>
          </div>
          <div class="zp-3d-shell" id="zp-3d-mount" aria-label="Interactive 3D zenpixels animated video pipeline visualization">
            <div class="zp-3d-fallback">
              <strong>Loading interactive 3D stage…</strong>
              <span>Drag to orbit or switch pipeline scenes once initialized.</span>
            </div>
          </div>
        `,
      },

      // SLIDE 02 — 5 Concrete Carriers in One Nested Map
      {
        num: '02',
        pill: '5 Concrete Carriers',
        accent: '#35d893',
        html: `
          <div class="slide-head">
            <div class="slide-head-left">
              <span class="slide-tag">02 / 08 · Nested Box Architecture · Zero Generics at Rest</span>
              <h2 class="slide-title">Five concrete covariant carriers cover every image, video, and kernel shape</h2>
              <p class="slide-sub">Shared building blocks (<code>PixelStorage</code>, <code>SampleLayout</code>, <code>PlaneFormat</code>) repeat inside each carrier so every type is self-contained. Click any box to view its 3-line Rust idiom.</p>
            </div>
            <a class="slide-deep" href="${arch('interleaved', 'PixelBuf')}">Inspect Carriers →</a>
          </div>
          <div class="nest-grid" id="tour-carrier-grid">
            <button type="button" class="carrier-box active" style="--c:#35d893" data-carrier="PixelBuf">
              <div class="carrier-hdr"><span class="carrier-name">PixelBuf</span><span class="carrier-role">Packed 2D</span></div>
              <div class="carrier-inner">
                <div class="inner-chip" style="--ic:#f6c85f"><strong>PixelFormat</strong><span>SampleLayout (4B) + ColorSpace (32B)</span></div>
                <div class="inner-chip" style="--ic:#35d893"><strong>PixelStorage</strong><span>1 slab OR 16 MiB intrinsic bands · 0-Box Pool</span></div>
                <div class="inner-chip" style="--ic:#c27bff"><strong>Metadata</strong><span>ColorOrigin + HdrMetadata + Orientation</span></div>
              </div>
            </button>
            <button type="button" class="carrier-box" style="--c:#7cd8ff" data-carrier="PlaneBuf">
              <div class="carrier-hdr"><span class="carrier-name">PlaneBuf</span><span class="carrier-role">1 Channel</span></div>
              <div class="carrier-inner">
                <div class="inner-chip" style="--ic:#f6c85f"><strong>PlaneFormat</strong><span>PlaneRole + SampleLayout + (hx, vy)</span></div>
                <div class="inner-chip" style="--ic:#35d893"><strong>PixelStorage</strong><span>byte_offset into SharedAlignedSlab</span></div>
              </div>
            </button>
            <button type="button" class="carrier-box" style="--c:#7cd8ff" data-carrier="PlanarBuf">
              <div class="carrier-hdr"><span class="carrier-name">PlanarBuf</span><span class="carrier-role">1..=3 Inline (&gt;3 Spill)</span></div>
              <div class="carrier-inner">
                <div class="inner-chip" style="--ic:#7cd8ff"><strong>Inline [PlaneBuf; 5]</strong><span>Y + Cb + Cr + A + Aux (0 Vec alloc)</span></div>
                <div class="inner-chip" style="--ic:#f6c85f"><strong>ColorSpace</strong><span>Matrix + ChromaSiting + Transfer</span></div>
              </div>
            </button>
            <button type="button" class="carrier-box" style="--c:#c27bff" data-carrier="GainMapView">
              <div class="carrier-hdr"><span class="carrier-name">GainMapView / ImageBuf</span><span class="carrier-role">HDR Groups</span></div>
              <div class="carrier-inner">
                <div class="inner-chip" style="--ic:#35d893"><strong>ImageSignalView</strong><span>Packed PixelView OR PlanarView</span></div>
                <div class="inner-chip" style="--ic:#c27bff"><strong>GainMapMetadata</strong><span>Copy ISO 21496-1 + optional Aux</span></div>
              </div>
            </button>
            <button type="button" class="carrier-box" style="--c:#ff5a9c" data-carrier="TypedGridView">
              <div class="carrier-hdr"><span class="carrier-name">TypedGridView&lt;T&gt;</span><span class="carrier-role">32B SIMD</span></div>
              <div class="carrier-inner">
                <div class="inner-chip" style="--ic:#ff5a9c"><strong>&amp;[u8] + stride_bytes</strong><span>Alignment-proven, Copy, color-free</span></div>
                <div class="inner-chip" style="--ic:#f6c85f"><strong>TypedGridBuf&lt;T&gt;</strong><span>Owned diffmaps &amp; kernel scratch</span></div>
              </div>
            </button>
          </div>
          <div class="idiom-bar" id="tour-idiom-bar">
            <div class="idiom-head">
              <span class="idiom-lbl" id="tour-idiom-title">${esc(CARRIER_IDIOMS.PixelBuf.title)}</span>
              <a class="slide-deep" id="tour-idiom-link" href="${arch('interleaved', 'PixelBuf')}">Open in Types &amp; Architecture →</a>
            </div>
            <pre class="idiom-code" id="tour-idiom-code">${esc(CARRIER_IDIOMS.PixelBuf.code)}</pre>
          </div>
        `,
      },

      // SLIDE 03 — Decision Flowchart: Which Carrier?
      {
        num: '03',
        pill: 'Flow: Pick Carrier',
        accent: '#f6c85f',
        html: `
          <div class="slide-head">
            <div class="slide-head-left">
              <span class="slide-tag">03 / 08 · Decision Flowchart · Start Here</span>
              <h2 class="slide-title">Which carrier should my function accept or return?</h2>
              <p class="slide-sub">Four binary questions route every codec, filter, video frame, or math kernel to the exact zero-overhead 0.6 type. Click any leaf node to inspect its full contract.</p>
            </div>
            <a class="slide-deep" href="${arch('views', 'PixelView')}">Views Tab →</a>
          </div>
          <div class="fc-diagram">
            <div class="fc-arrow-strip"><b>Q1</b> Color-free raw math/diffmap? <b>→</b> Q2 Multi-layer HDR / auxiliaries? <b>→</b> Q3 Subsampled YCbCr planes? <b>→</b> Q4 Borrow or own?</div>
            <div class="fc-row">
              <a class="fc-node" style="--c:#ff5a9c" href="${arch('views', 'TypedGridView')}">
                <span class="fc-q">Q1 · Yes (color-free)</span>
                <strong>TypedGridView&lt;T&gt; / TypedGridBuf&lt;T&gt;</strong>
                <p>SIMD kernels, SSIM/PSNR diffmaps, convolution scratch. 32 B Copy proof, byte-strided, zero color baggage.</p>
                <div class="fc-branch"><span class="fc-pill">try_typed_grid::&lt;[f32; 4]&gt;()</span></div>
              </a>
              <a class="fc-node" style="--c:#c27bff" href="${arch('groups', 'GainMapView')}">
                <span class="fc-q">Q2 · Yes (gain map / aux)</span>
                <strong>GainMapView / ImageBuf</strong>
                <p>Dual-layer UltraHDR / ISO 21496-1 pair (0 Vec allocs) or multi-auxiliary bundle (Depth, Matte, Thumbnail).</p>
                <div class="fc-branch"><span class="fc-pill">GainMapImage</span><span class="fc-pill">ImageView</span></div>
              </a>
              <a class="fc-node" style="--c:#7cd8ff" href="${arch('planar', 'PlanarBuf')}">
                <span class="fc-q">Q3 · Yes (YCbCr / planes)</span>
                <strong>PlanarBuf / PlanarView</strong>
                <p>1..=3 stack-inline planes (0 alloc) + &gt;3 spill via <code>PlaneRole::Generic(u16)</code>, bump-carving (<code>carve_from_bytes</code>), and chroma siting (4:2:0, 4:2:2, P010).</p>
                <div class="fc-branch"><span class="fc-pill">PlaneBuf</span><span class="fc-pill">CodePlane</span></div>
              </a>
              <a class="fc-node" style="--c:#35d893" href="${arch('interleaved', 'PixelBuf')}">
                <span class="fc-q">Q4 · Packed image</span>
                <strong>PixelView&lt;'a&gt; / PixelBuf / PixelCow</strong>
                <p>Borrow input as PixelView (call .rows()), own/return PixelBuf (intrinsic bands), or borrow-or-own via PixelCow.</p>
                <div class="fc-branch"><span class="fc-pill">.rows()</span><span class="fc-pill">BufferPool</span></div>
              </a>
            </div>
          </div>
        `,
      },

      // SLIDE 04 — Physical Bytes vs Active Color vs Provenance
      {
        num: '04',
        pill: 'Flow: Color & Meta',
        accent: '#f6c85f',
        html: `
          <div class="slide-head">
            <div class="slide-head-left">
              <span class="slide-tag">04 / 08 · Color &amp; Metadata Flowchart</span>
              <h2 class="slide-title">Physical bytes, active color meaning, and file provenance never blur together</h2>
              <p class="slide-sub">A decoder records what the file declared (<code>ColorOrigin</code> + <code>HdrMetadata</code>), tags live pixels with <code>PixelFormat</code>, and lets <code>OutputPlan</code> re-project matching CICP/ICC on save.</p>
            </div>
            <a class="slide-deep" href="${arch('color', 'PixelFormat')}">Color &amp; Meta Tab →</a>
          </div>
          <div class="fc-diagram">
            <div class="fc-row">
              <a class="fc-node" style="--c:#f6c85f" href="${arch('color', 'PixelFormat')}">
                <span class="fc-q">Active Label (36 B)</span>
                <strong>PixelFormat = SampleLayout + ColorSpace</strong>
                <p>SampleLayout (4 B Copy): U8/U16/F16/F32 + order + bit packing. ColorSpace (32 B): Rgb, RgbCustom, Gray, Oklab, Cmyk, Icc.</p>
                <div class="fc-branch"><span class="fc-pill">&amp;formats::RGB8_SRGB (0 alloc)</span></div>
              </a>
              <a class="fc-node" style="--c:#c27bff" href="${arch('color', 'ColorOrigin')}">
                <span class="fc-q">File Evidence (Immutable)</span>
                <strong>ColorOrigin + HdrMetadata</strong>
                <p>Remembers original CICP, ICC, gAMA/cHRM, MaxCLL, MasteringDisplay, and DiffuseWhite separately from working space.</p>
                <div class="fc-branch"><span class="fc-pill">OriginKind</span><span class="fc-pill">BT2408</span></div>
              </a>
              <a class="fc-node" style="--c:#35d893" href="${arch('color', 'SampleClaims')}">
                <span class="fc-q">Measured Proofs</span>
                <strong>SampleClaims + Orientation</strong>
                <p>Opaque alpha, finite/in-range floats, and EXIF Orientation ride alongside pixels so downstream conversions skip redundant scans.</p>
                <div class="fc-branch"><span class="fc-pill">into_opaque_verified()</span></div>
              </a>
            </div>
          </div>
        `,
      },

      // SLIDE 05 — Memory Architecture: Bands, 0-Box Pool, Shared Video Slabs
      {
        num: '05',
        pill: 'Memory & Slabs',
        accent: '#35d893',
        html: `
          <div class="slide-head">
            <div class="slide-head-left">
              <span class="slide-tag">05 / 08 · Memory Model · Zero-Copy &amp; Bounded Allocations</span>
              <h2 class="slide-title">Intrinsic 16 MiB bands, zero-Box buffer pools, and 1-slab planar video frames</h2>
              <p class="slide-sub">No separate <code>BandedBuf</code> type needed: <code>PixelBuf</code> holds 1 contiguous slab for small images and seamless 16 MiB bands for gigapixel rasters. Video planes share one 64 B aligned slab.</p>
            </div>
            <a class="slide-deep" href="${arch('interleaved', 'BufferPool')}">Interleaved Tab →</a>
          </div>
          <div class="mem-grid">
            <div class="mem-card">
              <h4>1 · PixelBuf Intrinsic Bands (Small &amp; Gigapixel)</h4>
              <p>Single-band images return 1 slice; gigapixel images split into ≤16 MiB bands automatically. Callers just iterate <code>.rows()</code> or <code>.bands()</code>.</p>
              <div class="slab-bar" aria-label="Banded PixelBuf memory layout">
                <div class="slab-seg" style="--c:#35d893;--w:1">Band 0 (≤16M)</div>
                <div class="slab-seg" style="--c:#35d893;--w:1">Band 1 (≤16M)</div>
                <div class="slab-seg" style="--c:#f6c85f;--w:1">Band N (tail)</div>
              </div>
              <div class="stat-row"><span class="stat-chip">0 separate BandedBuf</span><span class="stat-chip">stride: Option&lt;usize&gt; = tight default</span></div>
            </div>
            <div class="mem-card">
              <h4>2 · BufferPool (0 Box::new per lease)</h4>
              <p>O(1) 20-bucket LIFO <code>BufferPool</code> embeds private pooled leases inline inside <code>PixelStorage</code>. <code>carve_from_bytes</code> &amp; <code>new_leaked_in</code> support bump arenas.</p>
              <div class="slab-bar" aria-label="BufferPool reuse">
                <div class="slab-seg" style="--c:#f6c85f;--w:1.3">64B Simd64 Slab</div>
                <div class="slab-seg" style="--c:#7cd8ff;--w:1">Drop → Bucket</div>
                <div class="slab-seg" style="--c:#35d893;--w:1">0 allocs steady</div>
              </div>
              <div class="stat-row"><span class="stat-chip">Send + Sync</span><span class="stat-chip">Capped retained bytes</span></div>
            </div>
            <div class="mem-card">
              <h4>3 · Single-Slab Video PlanarBuf (Y + Cb + Cr)</h4>
              <p><code>PlaneBuf::from_external_with_byte_offset</code> slices all 3 planes out of ONE 64 B aligned <code>SharedAlignedSlab</code> — 1 allocation &amp; 1 <code>StorageBudget</code> slot.</p>
              <div class="slab-bar" aria-label="Single shared video slab for Y Cb Cr">
                <div class="slab-seg" style="--c:#f6c85f;--w:4">Y plane @ off 0</div>
                <div class="slab-seg" style="--c:#7cd8ff;--w:1.5">Cb @ 64B</div>
                <div class="slab-seg" style="--c:#ff5a9c;--w:1.5">Cr @ 64B</div>
              </div>
              <div class="stat-row"><span class="stat-chip">1 alloc vs 3</span><span class="stat-chip">67% fewer budget slots</span></div>
            </div>
          </div>
        `,
      },

      // SLIDE 06 — Flowchart: Codec Lifecycle
      {
        num: '06',
        pill: 'Flow: Codec Pipeline',
        accent: '#ff5a9c',
        html: `
          <div class="slide-head">
            <div class="slide-head-left">
              <span class="slide-tag">06 / 08 · End-to-End Codec Flowchart</span>
              <h2 class="slide-title">Decode → Process → Negotiate &amp; Encode with guaranteed matching tags</h2>
              <p class="slide-sub">Codecs declare capabilities as plain <code>const &amp;[PixelFormat]</code> slices. <code>OutputPlan::adapt_for_encode</code> picks the best format and guarantees pixels + CICP/ICC stay in lockstep.</p>
            </div>
            <a class="slide-deep" href="${arch('conversions', 'OutputPlan')}">Conversions Tab →</a>
          </div>
          <div class="fc-diagram">
            <div class="fc-arrow-strip"><b>1. Decode</b> → <b>2. Filter / Crop</b> → <b>3. OutputPlan</b> → <b>4. EncodeReady (0-copy or converted)</b></div>
            <div class="fc-row">
              <a class="fc-node" style="--c:#35d893" href="${arch('interleaved', 'PixelBuf')}">
                <span class="fc-q">Step 1 · Decode</span>
                <strong>PixelBuf / PlanarBuf</strong>
                <p>Lease from BufferPool, tag active PixelFormat, attach ColorOrigin + HdrMetadata + Orientation.</p>
              </a>
              <a class="fc-node" style="--c:#7cd8ff" href="${arch('views', 'TypedGridView')}">
                <span class="fc-q">Step 2 · Filter / Crop</span>
                <strong>PixelView → TypedGridView</strong>
                <p>Zero-copy crop_view(PixelRect), iterate .rows(), or run SIMD kernels on 32 B Copy TypedGridView&lt;T&gt;.</p>
              </a>
              <a class="fc-node" style="--c:#ff5a9c" href="${arch('conversions', 'OutputPlan')}">
                <span class="fc-q">Step 3 · Negotiate</span>
                <strong>OutputPlan::adapt_for_encode</strong>
                <p>Matches caller view against encoder const &amp;[PixelFormat] under ConvertPolicy + OutputSignaling.</p>
              </a>
              <a class="fc-node" style="--c:#f6c85f" href="${arch('interleaved', 'PixelCow')}">
                <span class="fc-q">Step 4 · Emit</span>
                <strong>EncodeReady { PixelCow }</strong>
                <p>Identity path borrows zero-copy (PixelCow::Borrowed); otherwise converts and emits matching CICP + ICC.</p>
              </a>
            </div>
          </div>
        `,
      },

      // SLIDE 07 — Flowchart: ConvertPolicy & Plan Picker
      {
        num: '07',
        pill: 'Flow: ConvertPolicy',
        accent: '#ff5a9c',
        html: `
          <div class="slide-head">
            <div class="slide-head-left">
              <span class="slide-tag">07 / 08 · Conversion Policy &amp; Plan Picker Flowchart</span>
              <h2 class="slide-title">Lossless by default; pick the narrowest compiled plan for your loop</h2>
              <p class="slide-sub"><code>ConvertPolicy::lossless()</code> rejects silent bit-depth truncation, alpha drop, gamut clipping, and unanchored HDR. Opt in explicitly with presets like <code>display_sdr()</code> + <code>ColorServices</code>.</p>
            </div>
            <a class="slide-deep" href="${arch('conversions', 'ConvertPolicy')}">ConvertPolicy Spec →</a>
          </div>
          <div class="fc-diagram">
            <div class="fc-row">
              <a class="fc-node" style="--c:#f6c85f" href="${arch('conversions', 'ConvertPolicy')}">
                <span class="fc-q">Gate · Permissions</span>
                <strong>ConvertPolicy + ColorServices</strong>
                <p>Sets DepthPolicy, AlphaPolicy, GamutPolicy, RangePolicy, ToneMapper (Bt2446A), and CMS (MoxCms / Lcms).</p>
              </a>
              <a class="fc-node" style="--c:#ff5a9c" href="${arch('conversions', 'RowPlan')}">
                <span class="fc-q">Hot Loop · 0 Heap Scratch</span>
                <strong>RowPlan (Send + Sync)</strong>
                <p>Compile once per format pair; call convert_row() in parallel across Rayon threads with zero allocations.</p>
              </a>
              <a class="fc-node" style="--c:#ff5a9c" href="${arch('conversions', 'ConvertPlan')}">
                <span class="fc-q">Full Frame / Group</span>
                <strong>PixelPlan / ConvertPlan</strong>
                <p>Handles whole packed images, planar YCbCr reconstruction, HDR peak scans, and multi-layer ImageView.</p>
              </a>
              <a class="fc-node" style="--c:#7cd8ff" href="${arch('planar', 'PlanarCapturePlan')}">
                <span class="fc-q">Packed → Video YCbCr</span>
                <strong>PlanarCapturePlan</strong>
                <p>Phase-exact siting-aware downsampling (4:2:0 / 4:2:2 / P010) with reusable CaptureScratch.</p>
              </a>
            </div>
          </div>
        `,
      },

      // SLIDE 08 — Flowchart: Zero-GAT Streaming, Rewind & Video Strips
      {
        num: '08',
        pill: 'Flow: Zero-GAT Stream',
        accent: '#c27bff',
        html: `
          <div class="slide-head">
            <div class="slide-head-left">
              <span class="slide-tag">08 / 08 · Zero-GAT Streaming &amp; Video Strip Flowchart</span>
              <h2 class="slide-title">Stream 4K HDR &amp; YCbCr in &lt;1 MiB scratch — zero GATs, lock-free fan-out</h2>
              <p class="slide-sub">Plain object-safe <code>StripSource</code> + <code>RewindStripSource::rewind()</code> replace GAT traits, while <code>Windowed</code> halo rings keep 4K F32 video rendering ~130× smaller than a 99.5 MB (94.9 MiB) full-frame intermediate.</p>
            </div>
            <a class="slide-deep" href="${arch('conversions', 'RewindStripSource')}">Streaming Spec →</a>
          </div>
          <div class="fc-diagram">
            <div class="fc-arrow-strip"><b>Source (&amp;T fan-out or Rewind)</b> → <b>Windowed Halo Ring</b> → <b>ConvertPlan / ConvertExt (16-row bounded streaming)</b> → <b>Direct Sink</b></div>
            <div class="fc-row">
              <a class="fc-node" style="--c:#35d893" href="${arch('conversions', 'RewindStripSource')}">
                <span class="fc-q">1 · Produce Strips</span>
                <strong>StripSource + RewindStripSource</strong>
                <p>(&amp;frame).strips(16) spawns lock-free concurrent srcset cursors; rewind(&amp;mut self) enables 2-pass HDR peak &amp; TempFile replay.</p>
              </a>
              <a class="fc-node" style="--c:#c27bff" href="${arch('views', 'Strip')}">
                <span class="fc-q">2 · Halo Ring (O(width))</span>
                <strong>Windowed + StreamScratch</strong>
                <p>Maintains clipped vertical context rows for chroma upsampling &amp; filters; reuses ring across frames 2..N with 0 heap allocs.</p>
              </a>
              <a class="fc-node" style="--c:#ff5a9c" href="${arch('conversions', 'LazyPipeline')}">
                <span class="fc-q">3 · Fused Execution</span>
                <strong>ConvertPlan / ConvertExt</strong>
                <p>32-row strips use ~0.8 MiB vs 99.5 MB (94.9 MiB) 4K F32 frame! Preserves global y for 0-bit OrderedDither parity.</p>
              </a>
            </div>
          </div>
        `,
      },
    ];
  }

  function mountZenpixelsTour(containerEl, opts) {
    if (!containerEl) return null;
    const basePrefix = (opts && typeof opts.basePrefix === 'string') ? opts.basePrefix : '';
    const slides = buildSlidesHtml(basePrefix);
    const total = slides.length;
    let activeIdx = 0;

    containerEl.innerHTML = `
      <section class="zp-tour" aria-label="zenpixels 0.6 interactive visual tour">
        <div class="zp-tour-top">
          <span class="zp-tour-kicker">Interactive Visual Tour · Swipe or Click through all ${total} views</span>
          <div class="zp-tour-controls">
            <span class="zp-tour-counter" id="zp-tour-counter">01 / 0${total}</span>
            <button type="button" class="zp-tour-navbtn" id="zp-tour-prev" aria-label="Previous visualization slide">← Prev</button>
            <button type="button" class="zp-tour-navbtn" id="zp-tour-next" aria-label="Next visualization slide">Next →</button>
          </div>
        </div>

        <div class="zp-tour-pills" role="tablist" aria-label="Visual tour topics">
          ${slides.map((s, i) => `
            <button type="button" class="zp-tour-pill" role="tab" data-slide="${i}" aria-selected="${i === 0}">
              <span class="pnum">${s.num}</span>
              <span>${esc(s.pill)}</span>
            </button>
          `).join('')}
        </div>

        <div class="zp-tour-track" id="zp-tour-track" tabindex="0" aria-label="Swipeable visualization carousel">
          ${slides.map((s, i) => `
            <article class="tour-slide" data-slide-idx="${i}" style="--s-accent:${s.accent}" aria-label="Slide ${i + 1} of ${total}: ${esc(s.pill)}">
              ${s.html}
            </article>
          `).join('')}
        </div>

        <div class="zp-tour-foot">
          <span>Swipe horizontally on touchscreens, click pills, or press ← / → arrows.</span>
          <div class="zp-tour-dots" role="tablist" aria-label="Slide indicators">
            ${slides.map((s, i) => `<button type="button" class="zp-tour-dot" data-slide="${i}" aria-selected="${i === 0}" aria-label="Go to slide ${i + 1}: ${esc(s.pill)}"></button>`).join('')}
          </div>
        </div>
      </section>
    `;

    const track = containerEl.querySelector('#zp-tour-track');
    const counter = containerEl.querySelector('#zp-tour-counter');
    const prevBtn = containerEl.querySelector('#zp-tour-prev');
    const nextBtn = containerEl.querySelector('#zp-tour-next');
    const pills = Array.from(containerEl.querySelectorAll('.zp-tour-pill'));
    const dots = Array.from(containerEl.querySelectorAll('.zp-tour-dot'));

    function syncUi(idx) {
      activeIdx = Math.max(0, Math.min(total - 1, idx));
      counter.textContent = `${String(activeIdx + 1).padStart(2, '0')} / ${String(total).padStart(2, '0')}`;
      prevBtn.disabled = activeIdx === 0;
      nextBtn.disabled = activeIdx === total - 1;
      pills.forEach((p, i) => p.setAttribute('aria-selected', String(i === activeIdx)));
      dots.forEach((d, i) => d.setAttribute('aria-selected', String(i === activeIdx)));
    }

    function goTo(idx) {
      const clamped = Math.max(0, Math.min(total - 1, idx));
      syncUi(clamped);
      const slideEl = track.children[clamped];
      if (slideEl) {
        track.scrollTo({ left: slideEl.offsetLeft, behavior: 'smooth' });
      }
    }

    prevBtn.addEventListener('click', () => goTo(activeIdx - 1));
    nextBtn.addEventListener('click', () => goTo(activeIdx + 1));
    pills.forEach(p => p.addEventListener('click', () => goTo(Number(p.dataset.slide))));
    dots.forEach(d => d.addEventListener('click', () => goTo(Number(d.dataset.slide))));

    let scrollTimer = null;
    track.addEventListener('scroll', () => {
      if (scrollTimer) clearTimeout(scrollTimer);
      scrollTimer = setTimeout(() => {
        const w = track.clientWidth || 1;
        const idx = Math.round(track.scrollLeft / w);
        if (idx !== activeIdx) syncUi(idx);
      }, 60);
    }, { passive: true });

    track.addEventListener('keydown', e => {
      if (e.key === 'ArrowRight') { e.preventDefault(); goTo(activeIdx + 1); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); goTo(activeIdx - 1); }
      else if (e.key === 'Home') { e.preventDefault(); goTo(0); }
      else if (e.key === 'End') { e.preventDefault(); goTo(total - 1); }
    });

    // Wire Slide 2 interactive carrier idiom bar
    const carrierGrid = containerEl.querySelector('#tour-carrier-grid');
    if (carrierGrid) {
      carrierGrid.querySelectorAll('.carrier-box').forEach(btn => {
        btn.addEventListener('click', () => {
          const key = btn.dataset.carrier;
          const info = CARRIER_IDIOMS[key];
          if (!info) return;
          carrierGrid.querySelectorAll('.carrier-box').forEach(b => b.classList.toggle('active', b === btn));
          const titleEl = containerEl.querySelector('#tour-idiom-title');
          const codeEl = containerEl.querySelector('#tour-idiom-code');
          const linkEl = containerEl.querySelector('#tour-idiom-link');
          if (titleEl) titleEl.textContent = info.title;
          if (codeEl) codeEl.textContent = info.code;
          if (linkEl) linkEl.href = `${basePrefix}types.html#tab=${info.tab}&type=${key}`;
        });
      });
    }

    // Mount Claude Opus 3D Stage on Slide 1
    let stageHandle = null;
    const mount3dEl = containerEl.querySelector('#zp-3d-mount');
    function tryMount3D() {
      if (!mount3dEl || stageHandle) return;
      if (typeof window.mountZenpixels3DStage === 'function') {
        mount3dEl.innerHTML = '';
        stageHandle = window.mountZenpixels3DStage(mount3dEl, { scene: 'slab' });
      }
    }
    tryMount3D();
    // Retry briefly if viz-3d-video.js loads asynchronously after visual-tour.js
    if (!stageHandle) {
      let tries = 0;
      const poll = setInterval(() => {
        tries++;
        tryMount3D();
        if (stageHandle || tries > 20) clearInterval(poll);
      }, 150);
    }

    syncUi(0);
    return {
      goTo,
      getActiveIndex: () => activeIdx,
      destroy: () => { if (stageHandle && typeof stageHandle.destroy === 'function') stageHandle.destroy(); },
    };
  }

  window.mountZenpixelsTour = mountZenpixelsTour;
})();
