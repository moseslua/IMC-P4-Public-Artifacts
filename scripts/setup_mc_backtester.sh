#!/usr/bin/env bash
# Setup the chrispyroberts Monte Carlo backtester.
# Run from the repo root: ./scripts/setup_mc_backtester.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR_DIR="$REPO_ROOT/vendor/imc-prosperity-4"

echo "=== Monte Carlo Backtester Setup ==="

# 1. Clone
if [ -d "$VENDOR_DIR" ]; then
    echo "✓ Already cloned at $VENDOR_DIR"
else
    echo "Cloning chrispyroberts/imc-prosperity-4..."
    git clone https://github.com/chrispyroberts/imc-prosperity-4.git "$VENDOR_DIR"
fi

# 2. Build Rust simulator
echo "Building Rust simulator (release)..."
cd "$VENDOR_DIR/rust_simulator"
cargo build --release
echo "✓ Rust simulator built"

# 3. Install Python package
echo "Installing Python backtester package..."
cd "$REPO_ROOT"
uv pip install -e "$VENDOR_DIR/backtester/"
echo "✓ Python package installed"

# 4. Build Vite dashboard
echo "Building visualizer dashboard..."
cd "$VENDOR_DIR/visualizer"
npm install --silent
npm run build
echo "✓ Dashboard built"

# 5. Verify
echo ""
echo "Verifying installation..."
prosperity4mcbt --version
echo ""
echo "=== Setup complete! ==="
echo "Run: python -m src.cli mc strategies/baseline_mm.py"
