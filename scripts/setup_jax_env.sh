#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

echo "=== 1. Creating/activating virtual environment ==="
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
pip install --upgrade pip

echo "=== 2. Installing rl_pads and project dependencies ==="
pip install -e .

echo "=== 3. Installing JAX (auto-detecting NVIDIA GPU vs CPU) ==="
unset LD_LIBRARY_PATH || true
if command -v nvidia-smi &> /dev/null; then
    echo "NVIDIA GPU detected — installing JAX with CUDA support..."
    pip install -U "jax[cuda13]" || pip install -U "jax[cuda12]"
else
    echo "No NVIDIA GPU detected — installing CPU-only JAX..."
    pip install -U jax
fi

echo "=== 4. Verifying rl_pads and JAX devices ==="
python3 -c "import rl_pads, jax; print('Backend:', jax.default_backend(), '| Devices:', jax.devices())"
echo "Setup complete."
