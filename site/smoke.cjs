const assert = require('node:assert/strict');
const fs = require('node:fs');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const url = process.argv[2];
if (!url) throw new Error('Pass the served site URL');

(async () => {
  const launchOpts = { headless: true };
  if (process.env.PLAYWRIGHT_EXECUTABLE_PATH) {
    launchOpts.executablePath = process.env.PLAYWRIGHT_EXECUTABLE_PATH;
  }
  const browser = await chromium.launch(launchOpts);
  try {
    const baseUrl = url.endsWith('/') ? url : url + '/';
    const screenshots = process.env.EXPLORER_SCREENSHOTS;
    if (screenshots) fs.mkdirSync(screenshots, { recursive: true });

    // 1. Verify Overview & 3D Page (index.html)
    const home = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    const homeErrors = [];
    home.on('pageerror', e => homeErrors.push(e.message));
    home.on('console', msg => {
      if (msg.type() === 'error') homeErrors.push('console.error: ' + msg.text());
    });
    await home.goto(baseUrl);
    assert.equal(await home.locator('nav.site-nav a').count(), 6, 'index.html expected 6-item nav');
    // Verify 3D WebGL/Canvas stage + 8-slide visual tour mounted cleanly
    await home.waitForSelector('#zp-3d-mount canvas', { timeout: 5000 });
    const canvasRect = await home.locator('#zp-3d-mount canvas').boundingBox();
    assert(canvasRect && canvasRect.width >= 200 && canvasRect.height >= 120, 'index.html 3D stage canvas missing or collapsed');
    assert((await home.locator('.zp-tour .zp-tour-dot').count()) >= 8, 'index.html 8-slide visual tour missing');
    const homeQuickstarts = await home.evaluate(() => window.HOME_QUICKSTARTS || []);
    assert(homeQuickstarts.length >= 8, `index.html expected >=8 quickstart recipes, got ${homeQuickstarts.length}`);
    assert((await home.locator('#recipe-grid .recipe').count()) >= 8, 'index.html recipe cards missing');
    assert((await home.locator('#recipe-grid .tok-kw').count()) >= 10, 'index.html Rust keyword highlighting missing');
    assert((await home.locator('#recipe-grid a.tlink[href^="types.html#"]').count()) >= 15, 'index.html clickable type links missing');
    await home.locator('.cat-btn[data-cat="Transcoding"]').click();
    assert.equal(await home.locator('#recipe-grid .recipe').count(), 1, 'index.html Transcoding filter failed');
    await home.locator('.cat-btn[data-cat="All recipes"]').click();
    assert((await home.locator('#recipe-grid .recipe').count()) >= 8);
    assert.deepEqual(homeErrors, [], 'index.html page errors: ' + homeErrors.join('; '));
    for (const [width, height] of [[320, 844], [390, 844], [768, 1024], [1440, 900]]) {
      await home.setViewportSize({ width, height });
      const extent = await home.evaluate(() => ({ page: document.documentElement.scrollWidth, viewport: innerWidth }));
      assert.equal(extent.page, extent.viewport, 'index.html overflow at ' + width);
    }
    await home.close();

    // 2. Verify Interactive Pixel Byte Explorer (explorer.html) + WASM matrix
    const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', msg => {
      if (msg.type() === 'error') errors.push('console.error: ' + msg.text());
    });
    await page.goto(new URL('explorer.html', baseUrl).href);
    assert.equal(await page.locator('nav.site-nav a').count(), 6, 'explorer.html expected 6-item nav');
    await page.waitForFunction(() => {
      const state = document.getElementById('wasm-status');
      return state.dataset.loaded === 'true' || state.dataset.state === 'unavailable';
    });
    assert.equal(await page.locator('#wasm-status').getAttribute('data-loaded'), 'true', await page.locator('#wasm-status').innerText());
    await page.evaluate(() => document.querySelectorAll('details').forEach(e => e.open = true));
    const select = async (id, value) => page.selectOption('#' + id, value);
    const formats = await page.$$eval('#format option', o => o.map(x => x.value));
    const alignments = await page.$$eval('#align option', o => o.map(x => x.value));
    let combinations = 0;
    assert.deepEqual(
      (await page.evaluate(() => window.formatCatalog.map(f => f.id))).sort(),
      [...formats].sort(),
    );
    const rustExamples = [];
    for (const format of formats) for (const align of alignments) {
      await select('format', format); await select('align', align);
      assert(!await page.locator('body').innerText().then(t => /undefined|NaN/.test(t)), format + '/' + align);
      assert.notEqual(await page.locator('#wasm-status').getAttribute('data-state'), 'error');
      rustExamples.push(await page.locator('#code').innerText());
      combinations++;
    }
    // Unknown declarations must be explicit in the copied 0.6 code too.
    await select('format', 'Rgb8');
    await select('transfer', 'Unknown'); await select('primaries', 'Unknown');
    assert.match(await page.locator('#code').innerText(), /with_transfer\(Transfer::Unknown\)/);
    assert.match(await page.locator('#code').innerText(), /with_primaries\(Primaries::Unknown\)/);
    rustExamples.push(await page.locator('#code').innerText());
    await select('format', 'RgbaI16'); await select('alphamode', 'Opaque');
    assert.match(await page.locator('#code').innerText(), /AlphaMode::Opaque/);
    rustExamples.push(await page.locator('#code').innerText());
    // Exercise every source/destination route through the actual 0.6 WASM boundary.
    const matrix = await page.evaluate(() => {
      const counts = { converted: 0, refused: 0 };
      for (const from of FORMATS) for (const to of FORMATS) {
        const cfg = { ...S, format: from.id, be: false, range: 'Full', transfer: 'Srgb', primaries: 'Bt709', alphaMode: 'Straight', w: 1, h: 1, align: 0 };
        const source = compute(cfg);
        const request = { from: converterDescriptor(cfg), to: converterDescriptor({ ...cfg, format: to.id }), width: 1, rows: 1, stride: pixelBytes(source).length, bytes: pixelBytes(source), luma: 'Bt709' };
        const result = JSON.parse(wasmConvert(JSON.stringify(request)));
        if (result.error) counts.refused++;
        else {
          if (result.bytes.length !== CT[to.ct].bytes * to.chans.length || !result.plan) throw new Error('Malformed output: ' + from.id + '/' + to.id);
          counts.converted++;
        }
      }
      return counts;
    });
    await select('format', 'Rgb8'); await select('transfer', 'Srgb'); await select('primaries', 'Bt709');
    await select('range', 'Full'); await select('to-format', 'Bgr8');
    assert.equal(await page.locator('#wasm-status').getAttribute('data-state'), 'match');
    const swizzle = await page.evaluate(() => window.lastWasmConversion);
    assert.deepEqual(swizzle.result.bytes.slice(0, 3), swizzle.request.bytes.slice(0, 3).reverse());
    await select('format', 'Rgb16'); await select('align', '64');
    await page.locator('#w').fill('3'); await page.locator('#w').dispatchEvent('change');
    await select('to-format', 'Rgba16');
    const strided = await page.evaluate(() => window.lastWasmConversion);
    assert.equal(strided.result.bytes.length, strided.request.width * strided.request.rows * 8);
    for (let y = 0; y < strided.request.rows; y++) {
      assert.deepEqual(strided.result.bytes.slice(y * 24, y * 24 + 6), strided.request.bytes.slice(y * strided.request.stride, y * strided.request.stride + 6));
    }
    await select('format', 'RgbF32'); await select('transfer', 'Linear');
    await select('to-format', 'Rgb16'); await select('to-transfer', 'Pq');
    assert.equal(await page.locator('#wasm-status').getAttribute('data-state'), 'refused');
    assert.match(await page.locator('#wasm-status').innerText(), /MissingHdrAnchor/);
    await page.locator('#sdr-white').fill('10000');
    assert.equal(await page.locator('#wasm-status').getAttribute('data-state'), 'different');
    await select('to-transfer', 'Hlg');
    assert.match(await page.locator('#wasm-status').innerText(), /HlgRenderingRequired/);
    await select('primaries', 'Bt2020'); await select('to-primaries', 'Bt2020');
    await page.locator('#hlg-enabled').check();
    assert.equal(await page.locator('#wasm-status').getAttribute('data-state'), 'rendered');
    const hlg = await page.evaluate(() => window.lastWasmConversion);
    assert(hlg.result.bytes.length > 0 && !hlg.result.error);
    await page.locator('#hlg-gamma').fill('4');
    assert.match(await page.locator('#wasm-status').innerText(), /gamma must be/);
    await page.locator('#hlg-gamma').fill('1.2');
    await page.locator('#hlg-enabled').uncheck();
    await select('storage-case', 'rgba10a1');
    const padded = await page.evaluate(() => window.lastStorageInspection);
    assert.deepEqual(padded.planeCodes[0], ['1023','1023','1023','1']);
    await page.locator('#storage-padding').uncheck();
    const unpadded = await page.evaluate(() => window.lastStorageInspection);
    assert.deepEqual(unpadded.planeCodes, padded.planeCodes);
    assert.notDeepEqual(unpadded.bytes, padded.bytes);
    for (const role of ['p010','crcb']) {
      await select('storage-case', role);
      const result = await page.evaluate(() => window.lastStorageInspection);
      assert.deepEqual(result.planeCodes[0], ['1023','1023']);
    }
    await select('storage-case', 'rgb565');
    const rgb565 = await page.evaluate(() => window.lastStorageInspection);
    assert.deepEqual(rgb565.planeCodes[0], ['31','63','31']);
    assert.deepEqual(rgb565.canonicalBytes.slice(0, 3), [255,255,255]);
    assert.equal(rgb565.typedGridWords, 5);
    assert.equal(rgb565.typedGridBytes, 20); // wasm32: 3 usizes + 2 u32s = 20 bytes (5 words)
    assert.deepEqual(rgb565.typedGridFirst, [0.25, 0.5, 0.75, 1]);
    assert(await page.locator('#storage-padding').isDisabled());
    assert(await page.locator('#storage-canonical').isVisible());
    await select('to-transfer', 'Srgb');
    await select('format', 'Cmyk8');
    assert.equal(await page.locator('#wasm-status').getAttribute('data-state'), 'refused');
    assert.match(await page.locator('#wasm-status').innerText(), /CmsRequired/);
    await select('format', 'RgbaF64');
    for (const width of [320, 360, 390, 768, 1024, 1440]) {
      await page.setViewportSize({ width, height: 844 });
      const extent = await page.evaluate(() => ({page: document.documentElement.scrollWidth, viewport: innerWidth}));
      assert.equal(extent.page, extent.viewport, 'Explorer overflow at ' + width);
      assert(await page.locator('#to-format').isVisible());
    }
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({ homeQuickstarts: homeQuickstarts.length, combinations, formats: formats.length, matrix, pageErrors: errors.length }));

    for (const asset of [
      'public-api/zenpixels.txt',
      'public-api/zenpixels-convert.txt',
      'public-api/zenpixels-convert.features.txt',
      'rustdoc/zenpixels/index.html',
      'rustdoc/zenpixels_convert/index.html',
      'rustdoc/zenpsy_api/index.html',
    ]) {
      const resp = await page.request.get(new URL(asset, baseUrl).href);
      assert(resp.ok(), `Missing exported asset: ${asset} (${resp.status()})`);
    }
    const build = await page.request.get(new URL('build-info.json', baseUrl).href);
    assert.match((await build.json()).revision, /^[a-f0-9]{40}$/);

    // 3. Verify the remaining 3 consolidated interactive pages (types.html, color-hdr.html, kernels.html)
    const extraRustExamples = homeQuickstarts.map(x => x.code);
    for (const teachingPath of ['types.html', 'color-hdr.html', 'kernels.html']) {
      const teaching = await browser.newPage({ viewport: { width: 1440, height: 900 } });
      const pageErrors = [];
      teaching.on('pageerror', e => pageErrors.push(e.message));
      teaching.on('console', msg => {
        if (msg.type() === 'error') pageErrors.push('console.error: ' + msg.text());
      });
      await teaching.goto(new URL(teachingPath, baseUrl).href);
      assert.equal(await teaching.locator('nav.site-nav a').count(), 6, `${teachingPath} expected 6-item nav`);

      if (teachingPath === 'types.html') {
        // View 1: Full-Stack Type Atlas (#atlas-svg)
        assert((await teaching.locator('#atlas-svg .node-g').count()) >= 18, 'types.html SVG nodes missing');
        assert((await teaching.locator('#atlas-svg .edge-path').count()) >= 25, 'types.html SVG edges missing');

        await teaching.locator('#atlas-svg .node-g[data-node="PixelFormat"]').click();
        const pfText = await teaching.locator('#inspector').innerText();
        assert.match(pfText, /ColorSpace/, 'PixelFormat inspector missing ColorSpace');
        assert.match(pfText, /SampleLayout/, 'PixelFormat inspector missing SampleLayout');
        assert.match(pfText, /new_const/, 'PixelFormat inspector missing new_const');

        assert.equal(await teaching.locator('#inspector .callout.contracts').count(), 1, 'types.html missing split Contracts panel');
        assert.equal(await teaching.locator('#inspector .callout.gotchas').count(), 1, 'types.html missing split Gotchas panel');
        assert((await teaching.locator('#inspector pre .tok-kw').count()) >= 1, 'types.html missing Rust keyword highlighting');
        assert((await teaching.locator('#inspector pre .tok-ty').count()) >= 1, 'types.html missing Rust type highlighting');

        await teaching.locator('#inspector .anatomy .tref[data-jump="ColorSpace"]').first().click();
        assert.match(await teaching.locator('#inspector .insp-name').innerText(), /ColorSpace/, 'Clicking anatomy tref did not jump to ColorSpace');

        await teaching.locator('.role-btn[data-role="cms"]').click();
        assert.match(await teaching.locator('#role-flow').innerText(), /ColorServices/);
        assert((await teaching.locator('#atlas-svg .node-g.dim').count()) > 0, 'Role filter should dim unrelated nodes');
        await teaching.locator('#reset-role').click();
        assert.equal(await teaching.locator('#atlas-svg .node-g.dim').count(), 0, 'Show all failed to clear dimmed nodes');
        assert.equal(await teaching.locator('#atlas-svg .edge-path.dim').count(), 0, 'Show all failed to clear dimmed edges');

        await teaching.locator('#dir-q').fill('ColorSpace');
        assert((await teaching.locator('#dir-grid .tcard').count()) >= 1, 'ColorSpace not searchable in directory');
        await teaching.locator('#dir-q').fill('');

        const atlasExamples = await teaching.evaluate(() => window.TYPE_ATLAS_EXAMPLES.map(x => x.code));
        assert(atlasExamples.length >= 30, `types.html expected >=30 examples, got ${atlasExamples.length}`);
        extraRustExamples.push(...atlasExamples);

        // View 2: 6-Tab Domain Architecture Diagrams (#spec-svg)
        const specTabsCount = await teaching.locator('#spec-tabs .spec-tab').count();
        assert.equal(specTabsCount, 6, `types.html expected 6 domain architecture tabs, got ${specTabsCount}`);
        for (const tabId of ['planar', 'conversions', 'views', 'groups', 'interleaved', 'color']) {
          await teaching.locator(`#tab-btn-${tabId}`).click();
          assert.equal(await teaching.locator(`#tab-btn-${tabId}`).getAttribute('aria-selected'), 'true', `Failed to select spec tab ${tabId}`);
          assert((await teaching.locator('#spec-svg .node-g').count()) >= 3, `#spec-svg missing nodes on tab ${tabId}`);
          assert((await teaching.locator('#spec-svg .edge-path').count()) >= 1, `#spec-svg missing edges on tab ${tabId}`);
          assert((await teaching.locator('#spec-inspector .insp-name').innerText()).length > 0, `#spec-inspector empty on tab ${tabId}`);
        }
      }

      if (teachingPath === 'color-hdr.html') {
        // Part A: Transfer curves, bit density, HLG OOTF & transfer Rust codegen
        assert((await teaching.locator('#svg-eotf polyline').count()) >= 5, 'color-hdr.html EOTF polylines missing');
        assert((await teaching.locator('#svg-density polyline').count()) >= 5, 'color-hdr.html density polylines missing');
        assert.equal(await teaching.locator('#hlg-coupled-grid .hlg-cell').count(), 4, 'color-hdr.html HLG coupled grid missing');
        await teaching.locator('#probe-x').fill('0.85');
        await teaching.locator('#probe-x').dispatchEvent('input');
        assert.match(await teaching.locator('#probe-readout').innerText(), /Linear:\s*[1-9]\d{2,3}\./, 'Linear should exceed SDR white (>1.0) when unclamped');
        for (const dir of ['oetf', 'eotf']) {
          await teaching.locator(`.dir-btn[data-dir="${dir}"]`).click();
          assert((await teaching.locator('#svg-eotf polyline').count()) >= 5, `color-hdr.html dir=${dir}`);
        }
        await teaching.locator('#rule-neg').check();
        await teaching.locator('#rule-narrow').check();
        await teaching.locator('#rule-narrow').uncheck();
        await teaching.locator('.hlg-pbtn[data-lw="2000"]').click();
        assert.equal(await teaching.locator('#hlg-peak-val').innerText(), '2000');
        await teaching.locator('.hlg-pbtn[data-lw="1000"]').click();
        const combos = [
          { sf: 'RGB8', stf: 'Srgb', sp: 'Bt709', df: 'RGBF32', dtf: 'Linear', dp: 'Bt709', gp: 'Clip', dpol: 'Round', ap: 'web_sdr' },
          { sf: 'RGB8', stf: 'Srgb', sp: 'DisplayP3', df: 'OKLABF32', dtf: 'Linear', dp: 'Bt709', gp: 'Clip', dpol: 'Round', ap: 'custom' },
          { sf: 'RGBF32', stf: 'Linear', sp: 'Bt2020', df: 'RGB16', dtf: 'Pq', dp: 'Bt2020', gp: 'Clip', dpol: 'Round', ap: 'default' },
          { sf: 'RGB16', stf: 'Pq', sp: 'Bt2020', df: 'RGB8', dtf: 'Srgb', dp: 'Bt709', gp: 'Clip', dpol: 'Round', ap: 'all' },
          { sf: 'RGB16', stf: 'Hlg', sp: 'Bt2020', df: 'RGB8', dtf: 'Srgb', dp: 'Bt709', gp: 'Clip', dpol: 'Round', ap: 'enable_all' },
          { sf: 'RGBA8', stf: 'Gamma22', sp: 'AdobeRgb', df: 'RGB8', dtf: 'Srgb', dp: 'Bt709', gp: 'SoftCompress', dpol: 'Truncate', ap: 'web_sdr' },
        ];
        for (const c of combos) {
          await teaching.selectOption('#src-fmt', c.sf);
          if (c.sf !== 'OKLABF32') { await teaching.selectOption('#src-tf', c.stf); await teaching.selectOption('#src-prim', c.sp); }
          await teaching.selectOption('#dst-fmt', c.df);
          if (c.df !== 'OKLABF32') { await teaching.selectOption('#dst-tf', c.dtf); await teaching.selectOption('#dst-prim', c.dp); }
          await teaching.selectOption('#gamut-pol', c.gp);
          await teaching.selectOption('#depth-pol', c.dpol);
          await teaching.selectOption('#accel-pol', c.ap);
          extraRustExamples.push(await teaching.evaluate(() => window.getTransferRustCode()));
        }
        await teaching.locator('.hlg-pbtn[data-lw="2000"]').click();
        await teaching.selectOption('#src-fmt', 'RGB16');
        await teaching.selectOption('#src-tf', 'Hlg');
        await teaching.selectOption('#dst-fmt', 'RGB16');
        await teaching.selectOption('#dst-tf', 'Pq');
        await teaching.selectOption('#dst-prim', 'Bt2020');
        await teaching.selectOption('#gamut-pol', 'Clip');
        await teaching.selectOption('#depth-pol', 'Round');
        const hlgPqCode = await teaching.evaluate(() => window.getTransferRustCode());
        assert.match(hlgPqCode, /HlgRendering::new\(HlgRenderingParams::new\(Nits::new_positive\(2000\.0\)/);
        extraRustExamples.push(hlgPqCode);

        // Part B: CIE chromaticity, HDR ruler, BT.2446A tone mapping, CICP & HDR scenarios
        assert((await teaching.locator('#svg-cie polygon').count()) >= 5, 'color-hdr.html CIE polygons missing');
        assert((await teaching.locator('#svg-ruler rect').count()) >= 1, 'color-hdr.html HDR ruler missing');
        assert((await teaching.locator('#svg-tm polyline').count()) >= 2, 'color-hdr.html BT.2446A curve missing');
        await teaching.locator('.diag-btn[data-proj="uv"]').click();
        assert((await teaching.locator('#svg-cie polygon').count()) >= 5);
        await teaching.selectOption('#cicp-preset', 'BT2100_PQ');
        assert.match(await teaching.locator('#cicp-detail').innerText(), /NonIdentityMatrix/);
        const scenarios = await teaching.evaluate(() => Object.values(window.HDR_SCENARIOS));
        assert(scenarios.length >= 6);
        extraRustExamples.push(...scenarios);
      }

      if (teachingPath === 'kernels.html') {
        const allCount = await teaching.locator('#klist details.kitem').count();
        assert(allCount >= 140, `kernels.html expected >=140 extracted 0.6 kernels, got ${allCount}`);
        const hasGamut = await teaching.evaluate(() => window.KERNEL_CATALOG.entries.some(e => e.name === 'simd_gamut_3x3_soa'));
        const hasPlanar = await teaching.evaluate(() => window.KERNEL_CATALOG.entries.some(e => e.name === 'planar_capture::PlanarCapturePlan::execute'));
        assert(hasGamut, 'kernels.html missing simd_gamut_3x3_soa');
        assert(hasPlanar, 'kernels.html missing PlanarCapturePlan::execute');
        await teaching.locator('.pbtn[data-preset="WEB_SDR"]').click();
        const webCount = await teaching.locator('#klist details.kitem').count();
        assert(webCount > 40 && webCount < allCount, `WEB_SDR filter expected 40 < ${webCount} < ${allCount}`);
        await teaching.locator('.pbtn[data-preset="WEB_HDR"]').click();
        const webHdrCount = await teaching.locator('#klist details.kitem').count();
        assert(webHdrCount > webCount && webHdrCount < allCount, `WEB_HDR filter expected ${webCount} < ${webHdrCount} < ${allCount}`);
        await teaching.locator('.pbtn[data-preset="ROW_PIPELINE"]').click();
        const rowCount = await teaching.locator('#klist details.kitem').count();
        assert(rowCount > webCount && rowCount < allCount, 'ROW_PIPELINE expected > WEB_SDR');
        await teaching.locator('.pbtn[data-preset="ALL"]').click();
        const allPresetCount = await teaching.locator('#klist details.kitem').count();
        assert(allPresetCount > rowCount, 'ALL expected > ROW_PIPELINE (includes GainMap SIMD)');
        await teaching.locator('.pbtn[data-preset="GAINMAP"]').click();
        assert((await teaching.locator('#klist details.kitem').count()) >= 5, 'GAINMAP filter missing entries');
        await teaching.locator('.pbtn[data-preset="any"]').click();
        assert.match(await teaching.locator('body').innerText(), /wasm32 -Oz \+simd128/);
      }

      assert.deepEqual(pageErrors, [], teachingPath + ' page errors: ' + pageErrors.join('; '));
      for (const [width, height] of [[320, 844], [390, 844], [768, 1024], [1440, 900]]) {
        await teaching.setViewportSize({ width, height });
        const extent = await teaching.evaluate(() => ({page: document.documentElement.scrollWidth, viewport: innerWidth}));
        assert.equal(extent.page, extent.viewport, teachingPath + ' overflow at ' + width);
      }
      await teaching.close();
    }

    // 4. Verify hash-preserving redirect stubs for legacy bookmarks
    const redirectChecks = [
      { from: 'architecture.html#tab=planar', expectPath: '/types.html', expectHash: '#tab=planar', checkSelector: '#tab-btn-planar[aria-selected="true"]' },
      { from: 'transfers.html', expectPath: '/color-hdr.html', expectHash: '#h-charts', checkSelector: '#svg-eotf' },
      { from: 'color-explorer/', expectPath: '/color-hdr.html', expectHash: '#h-signaling', checkSelector: '#cicp-preset' },
      { from: 'guide.html', expectPath: '/index.html', expectHash: '', checkSelector: '#recipe-grid' },
      { from: 'speed-and-size.html', expectPath: '/kernels.html', expectHash: '', checkSelector: '#klist' },
      { from: 'review.html', expectPath: '/explorer.html', expectHash: '', checkSelector: '#chips' },
    ];
    for (const r of redirectChecks) {
      const rp = await browser.newPage({ viewport: { width: 1280, height: 800 } });
      await rp.goto(new URL(r.from, baseUrl).href);
      await rp.waitForURL(u => u.pathname.endsWith(r.expectPath), { timeout: 5000 });
      const finalUrl = new URL(rp.url());
      assert(finalUrl.pathname.endsWith(r.expectPath), `Redirect ${r.from} landed on ${finalUrl.href}, expected ${r.expectPath}`);
      if (r.expectHash) assert.equal(finalUrl.hash, r.expectHash, `Redirect ${r.from} lost hash: got ${finalUrl.hash}`);
      await rp.waitForSelector(r.checkSelector, { timeout: 5000 });
      await rp.close();
    }
    console.log('Redirect stubs verified:', redirectChecks.length);

    if (process.env.EXPLORER_RUST_EXAMPLES) {
      const allExamples = [...rustExamples, ...extraRustExamples];
      fs.writeFileSync(process.env.EXPLORER_RUST_EXAMPLES,
        allExamples.map((s, i) => `## Explorer example ${i}\n\n\`\`\`rust\n# fn main() -> Result<(), Box<dyn std::error::Error>> {\n${s}\n# Ok(())\n# }\n\`\`\`\n`).join('\n'));
    }

    // 5. Offline/asset-free operation remains functional on explorer.html.
    const offlineErrors = [];
    page.on('pageerror', e => offlineErrors.push(e.message));
    await page.route('**/wasm/**', route => route.fulfill({ status: 404, body: '' }));
    await page.reload();
    await page.waitForFunction(() => document.getElementById('wasm-status').dataset.state === 'unavailable');
    await page.evaluate(() => document.querySelectorAll('details').forEach(e => e.open = true));
    await select('format', 'Rgb16');
    assert.match(await page.locator('#code').innerText(), /PixelFormat::RGB16_SRGB/);
    assert.deepEqual(offlineErrors, []);
    console.log('WASM absence fallback passed');
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exit(1); });
