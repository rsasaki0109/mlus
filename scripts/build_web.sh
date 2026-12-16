#!/usr/bin/env bash
# Build the browser playground into _site/ (served by GitHub Pages).
#   rustup target add wasm32-unknown-unknown   # once
#   scripts/build_web.sh && python3 -m http.server -d _site 8000
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked -p mlus-web --release --target wasm32-unknown-unknown
rm -rf _site
mkdir -p _site
cp web/site/* _site/
cp target/wasm32-unknown-unknown/release/mlus_web.wasm _site/
touch _site/.nojekyll
echo "built _site/ ($(du -h _site/mlus_web.wasm | cut -f1) wasm)"
