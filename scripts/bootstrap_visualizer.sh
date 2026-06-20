#!/usr/bin/env bash
# Bootstrap the vendored jmerle/imc-prosperity-3-visualizer.
#
# Runs once per developer machine: clones the visualizer source into
# vendor/visualizer/ (as a subtree, not a submodule, so it can be freely
# patched) and builds the static assets into vendor/visualizer/dist/.
#
# After this succeeds, `suite viz` and `suite run` (default viewer=jmerle)
# will serve the dist/ tree on localhost.
#
# Re-run this script to rebuild after upstream updates or local edits.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VIS_DIR="$ROOT/vendor/visualizer"
REPO_URL="https://github.com/jmerle/imc-prosperity-3-visualizer"

if [ ! -d "$VIS_DIR" ]; then
  echo "[bootstrap] cloning $REPO_URL -> $VIS_DIR"
  mkdir -p "$ROOT/vendor"
  git clone --depth 1 "$REPO_URL" "$VIS_DIR"
  # Drop upstream .git so our repo tracks the source as a subtree, not a
  # nested repo. Re-run this script to pick up upstream changes (it will
  # re-clone into a temp dir and rsync).
  rm -rf "$VIS_DIR/.git"
else
  echo "[bootstrap] $VIS_DIR already exists — skipping clone"
fi

cd "$VIS_DIR"

# Patch vite base path: upstream uses '/imc-prosperity-3-visualizer/' for
# GitHub Pages; we serve from root, so need base: '/'.
# Patch base paths: upstream uses '/imc-prosperity-3-visualizer/' for
# GitHub Pages; we serve from root, so need '/'.
if grep -q "base: '/imc-prosperity-3-visualizer/'" vite.config.ts 2>/dev/null; then
  echo "[bootstrap] patching vite base path: '/' (localhost serving)"
  sed -i "s|base: '/imc-prosperity-3-visualizer/'|base: '/'|" vite.config.ts
fi
if grep -q "basename: '/imc-prosperity-3-visualizer/'" src/App.tsx 2>/dev/null; then
  echo "[bootstrap] patching React Router basename: '/' (localhost serving)"
  sed -i "s|basename: '/imc-prosperity-3-visualizer/'|basename: '/'|" src/App.tsx
fi

if ! command -v pnpm >/dev/null 2>&1; then
  echo "error: pnpm not found. Install it first:" >&2
  echo "  npm install -g pnpm" >&2
  echo "  # or see https://pnpm.io/installation" >&2
  exit 1
fi

echo "[bootstrap] pnpm install"
pnpm install

echo "[bootstrap] pnpm build"
pnpm build

if [ ! -f "$VIS_DIR/dist/index.html" ]; then
  echo "error: build finished but dist/index.html is missing" >&2
  exit 1
fi

echo
echo "[bootstrap] done. Visualizer built at:"
echo "  $VIS_DIR/dist/"
echo
echo "Run 'suite viz' (or 'suite run ...' with default --viewer jmerle) to open it."
