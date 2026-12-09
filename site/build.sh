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

rm -rf site/dist
mkdir -p site/dist/color-explorer site/dist/public-api
cp site/index.html site/types.html site/explorer.html site/color-hdr.html site/kernels.html \
   site/converter.js site/spec-data.js site/visual-tour.css site/visual-tour.js site/viz-3d-video.js \
   site/dist/
cp docs/public-api/*.txt site/dist/public-api/
python3 scripts/gen-kernel-catalog.py site/dist/kernels-data.js
cp -R site/wasm site/dist/

if [ "${SKIP_RUSTDOC:-0}" != "1" ]; then
  RUSTDOC_TARGET="${CARGO_TARGET_DIR:-target}"
  RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --target-dir "$RUSTDOC_TARGET"
  RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path zenpsy-api/Cargo.toml --all-features --no-deps --target-dir "$RUSTDOC_TARGET"
  rm -rf site/dist/rustdoc
  cp -R "$RUSTDOC_TARGET/doc" site/dist/rustdoc
fi

# Emit build metadata and hash-preserving redirect stubs for retired legacy paths.
python3 - <<'PY'
from pathlib import Path
import json, subprocess
from datetime import datetime, timezone

dist = Path('site/dist')
(dist / 'build-info.json').write_text(json.dumps({
    'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
    'builtAt': datetime.now(timezone.utc).isoformat(),
}))

redirects = {
    'architecture.html': 'types.html',
    'types-and-relationships.html': 'types.html',
    'transfers.html': 'color-hdr.html#h-charts',
    'color-explorer/index.html': '../color-hdr.html#h-signaling',
    'guide.html': 'index.html',
    'eli5.html': 'index.html',
    'migration-0.2-to-0.5.html': 'index.html',
    'speed-and-size.html': 'kernels.html',
    'format_browser.html': 'explorer.html',
    'review.html': 'explorer.html',
}

for src, target in redirects.items():
    base, sep, default_hash = target.partition('#')
    default_hash_js = json.dumps('#' + default_hash) if sep else '""'
    base_js = json.dumps(base)
    stub = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Redirecting · zenpixels 0.6</title>
<meta http-equiv="refresh" content="0; url={target}">
<link rel="canonical" href="{target}">
<script>
(function () {{
  var base = {base_js};
  var fallbackHash = {default_hash_js};
  var hash = location.hash || fallbackHash;
  location.replace(base + hash);
}})();
</script>
</head>
<body>
<p>Moved to <a href="{target}">{target}</a>.</p>
</body>
</html>
"""
    out = dist / src
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(stub)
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
