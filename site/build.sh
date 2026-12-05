#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$HOME=/build --remap-path-prefix=$PWD=/source"
cargo build --manifest-path site/converter-wasm/Cargo.toml --locked --release --target wasm32-unknown-unknown
BINDGEN="${WASM_BINDGEN:-wasm-bindgen}"
if [ "$("$BINDGEN" --version)" != 'wasm-bindgen 0.2.130' ]; then
  echo 'site/build.sh requires wasm-bindgen-cli 0.2.130; install that exact version or set WASM_BINDGEN to its executable.' >&2
  exit 1
fi
"$BINDGEN" "${CARGO_TARGET_DIR:-site/converter-wasm/target}/wasm32-unknown-unknown/release/pixel_explorer_converter.wasm" --target web --out-dir site/wasm --out-name converter
mkdir -p site/dist/color-explorer site/dist/public-api
cp site/index.html site/explorer.html site/types.html site/review.html site/converter.js site/transfers.html site/color-hdr.html site/kernels.html site/dist/
cp docs/public-api/*.txt site/dist/public-api/
python3 scripts/gen-kernel-catalog.py site/dist/kernels-data.js
for doc in docs/guide.md docs/types-and-relationships.md docs/migration-0.2-to-0.5.md docs/speed-and-size.md docs/eli5.md; do
  cname="$(basename "$doc" .md | tr '.-' '__')"
  rustdoc --edition=2024 --crate-name="$cname" "$doc" -o site/dist --markdown-no-toc --markdown-css guide.css --html-in-header site/guide-head.html --html-before-content site/guide-nav.html
done
cp site/guide.css site/dist/
cp -R site/wasm site/dist/
cp docs/color-explorer/{index.html,model.js,view.js} site/dist/color-explorer/
cp docs/format_browser.html site/dist/

if [ "${SKIP_RUSTDOC:-0}" != "1" ]; then
  RUSTDOC_TARGET="${CARGO_TARGET_DIR:-target}"
  RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --target-dir "$RUSTDOC_TARGET"
  RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path zenpsy-api/Cargo.toml --all-features --no-deps --target-dir "$RUSTDOC_TARGET"
  rm -rf site/dist/rustdoc
  cp -R "$RUSTDOC_TARGET/doc" site/dist/rustdoc
fi

# Rewrite sibling .md links between rendered teaching pages to .html, set
# per-page meta descriptions, add an interactive-diagram banner before raw
# mermaid blocks, and point source-only links at GitHub.
python3 - <<'PY'
from pathlib import Path
import json, re, subprocess
from datetime import datetime, timezone

Path('site/dist/build-info.json').write_text(json.dumps({
    'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
    'builtAt': datetime.now(timezone.utc).isoformat(),
}))

pages = {
    'guide.html': 'A practical 0.6 guide to owning images, borrowing cropped views, describing pixel formats, and converting pixels with zenpixels.',
    'types-and-relationships.html': 'Complete 0.6 Type Atlas & visual drilldown for zenpixels and zenpixels-convert structs, enums, traits, and contracts.',
    'migration-0.2-to-0.5.html': 'Step-by-step migration guide from zenpixels 0.2 and 0.4 through the 0.5 bridge to the 0.6 Grid/Raster API.',
    'speed-and-size.html': 'Balance SIMD speed and light compilation in zenpixels-convert 0.6 using the 64-pixel strip core, accelerators presets, const Accelerators helpers, and Cargo features.',
    'eli5.html': 'Plain-English mental model for zenpixels 0.6, zenpixels-convert, linear-srgb, and garb, covering core types, opt-in SIMD, SampleClaims, Oklab, CMS, and HDR gotchas.',
}
md_link = re.compile(r'href="(guide|types-and-relationships|migration-0\.2-to-0\.5|speed-and-size|eli5)\.md(#[^"]*)?"')
desc_meta = re.compile(r'<meta name="description" content="[^"]*">')
mermaid_block = re.compile(r'<div class="example-wrap"><pre class="language-mermaid"><code>(.*?)</code></pre></div>', re.S)

mermaid_script = """<script type="module">
const nodes = document.querySelectorAll('pre.mermaid');
if (nodes.length) {
  try {
    const { default: mermaid } = await import('https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs');
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'loose',
      theme: 'base',
      themeVariables: {
        darkMode: true,
        background: '#11152c',
        primaryColor: '#181d3a',
        primaryTextColor: '#eef0f8',
        primaryBorderColor: '#4c5ba0',
        lineColor: '#f6c85f',
        secondaryColor: '#1e254c',
        secondaryTextColor: '#eef0f8',
        secondaryBorderColor: '#35d893',
        tertiaryColor: '#131733',
        tertiaryTextColor: '#eef0f8',
        clusterBkg: '#0f1328',
        clusterBorder: '#3b4580',
        edgeLabelBackground: '#0d1020',
        fontFamily: 'system-ui, -apple-system, Segoe UI, sans-serif',
        fontSize: '14px',
      },
      flowchart: { useMaxWidth: true, htmlLabels: true, curve: 'basis' },
    });
    await mermaid.run({ nodes });
    document.documentElement.dataset.mermaidRendered = 'true';
  } catch (err) {
    document.documentElement.dataset.mermaidRendered = 'fallback';
  }
}
</script>
</body>"""

for name, desc in pages.items():
    p = Path('site/dist') / name
    html = p.read_text()
    html = md_link.sub(lambda m: f'href="{m.group(1)}.html{m.group(2) or ""}"', html)
    html = desc_meta.sub(f'<meta name="description" content="{desc}">', html, count=1)
    if mermaid_block.search(html):
        html = mermaid_block.sub(
            lambda m: (
                '<figure class="mermaid-diagram">'
                '<pre class="mermaid">' + m.group(1) + '</pre>'
                '<figcaption class="mermaid-caption">'
                'Rendered Mermaid diagram · '
                '<a href="types.html">Open the interactive clickable Data Structures Atlas →</a>'
                '</figcaption></figure>'
            ),
            html,
        )
        html = html.replace('</body>', mermaid_script, 1)
    p.write_text(html)

p = Path('site/dist/color-explorer/index.html')
p.write_text(p.read_text().replace('../finalization-release-contract.md', 'https://github.com/imazen/zenpixels/blob/main/docs/finalization-release-contract.md'))
PY

# Check embedded inspector destinations against the generated module paths.
if [ "${SKIP_RUSTDOC:-0}" != "1" ]; then
python3 - <<'PYLINKS'
from pathlib import Path
import re
root = Path('site/dist')
for page in root.glob('*.html'):
    for link in re.findall(r'rustdoc/[A-Za-z0-9_/.-]+\.html', page.read_text()):
        if not (root / link).is_file():
            raise SystemExit(f'{page}: missing generated Rustdoc link {link}')
PYLINKS
fi
