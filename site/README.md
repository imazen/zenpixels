# zenpixels 0.6 Interactive Documentation Site

Five visual-first interactive pages plus generated Rustdoc API docs:

1. **Overview & 3D (`index.html`)** — 4-scene WebGL/Canvas 3D memory & streaming stage (`viz-3d-video.js`), 8-slide interactive visual tour (`visual-tour.js`), filterable compiled Rust quick-start cards, and a 0.6 mental-model & migration cheat-sheet.
2. **Types & Architecture (`types.html`)** — 28-node full-stack SVG Type Atlas with contracts/gotchas/examples, 6-tab Domain Architecture Diagrams (`spec-data.js`, supporting `#tab=<tab>&type=<Type>` routing), searchable Type Directory, and `public-api/*.txt` snapshots.
3. **Pixel Bytes (WASM) (`explorer.html`)** — Live `zenpixels-convert` 0.6 WASM pixel/byte grid, stride padding, narrow range, `RowPlan` converter simulator, and `CodePlane` multi-plane/bitfield inspector (`P010`, `CrCb`, `RGBA10A1`, `RGB565`).
4. **Color, Curves & HDR (`color-hdr.html`)** — EOTF/OETF transfer curve plotter, bit-allocation density chart, BT.2100-3 HLG display OOTF, CIE 1931 `xy` / 1976 `u'v'` gamut triangles, logarithmic HDR luminance ruler, BT.2446A tone-mapping curve, CICP vs ICC inspector, and live Rust codegen.
5. **SIMD Kernels (`kernels.html`)** — Live-extracted 140+ `#[attune]` SIMD/scalar kernel browser, `const Accelerators` preset composition matrix, and dead-stripped WASM/native binary size & Cargo feature budgets.
6. **Rustdoc API (`rustdoc/zenpixels_convert/index.html`)** — Zero-warning HTML docs for `zenpixels`, `zenpixels-convert`, and `zenpsy-api`.

Legacy URLs (`architecture.html`, `transfers.html`, `guide.html`, `eli5.html`, `migration-0.2-to-0.5.html`, `speed-and-size.html`, `types-and-relationships.html`, `format_browser.html`, `review.html`, `color-explorer/`) are emitted as tiny hash-preserving redirect stubs by `site/build.sh`.

## Local Build & Verification

Requires `wasm-bindgen 0.2.130` (set `WASM_BINDGEN` if not on `PATH`), Playwright **1.63.0**, and Chromium:

```sh
./site/build.sh
python3 -m http.server 3116 --bind 127.0.0.1 --directory site/dist &
PLAYWRIGHT_MODULE=/path/to/node_modules/playwright \
  EXPLORER_RUST_EXAMPLES=~/tmp/explorer-examples.md \
  node site/smoke.cjs http://127.0.0.1:3116
TMPDIR=~/tmp python3 scripts/check-guide.py --examples ~/tmp/explorer-examples.md
```

`smoke.cjs` verifies all 5 consolidated pages, legacy redirect stubs, WASM conversion routes, offline fallback, responsive zero-overflow (`320..1440px`), and exports every interactive Rust snippet for `scripts/check-guide.py` to compile and run against the workspace crates.
