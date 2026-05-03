#!/bin/bash
# Setup script — run once from the finrl/ directory
set -e

# Use Homebrew Python explicitly. /usr/bin/python3 on macOS routes through
# xcode-select and breaks if Command Line Tools aren't fully installed.
PYTHON_BIN="${PYTHON_BIN:-/opt/homebrew/bin/python3.13}"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "Python interpreter not found at $PYTHON_BIN"
  echo "Install with: brew install python@3.13   (or set PYTHON_BIN to another)"
  exit 1
fi

echo "Creating virtual environment with $($PYTHON_BIN --version)..."
"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate

echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "Done. To use:"
echo "  source .venv/bin/activate"
echo "  python train.py      # train PPO agent"
echo "  python backtest.py   # backtest on held-out data"
