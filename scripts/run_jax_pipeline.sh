#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

if [ ! -d ".venv" ]; then
    echo "Error: .venv not found. Run 'bash scripts/setup_jax_env.sh' first."
    exit 1
fi
source .venv/bin/activate

# Avoid CUDA library conflicts and prevent JAX from preallocating 100% of VRAM
unset LD_LIBRARY_PATH || true
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# ==============================================================================
# USAGE:
#   bash scripts/run_jax_pipeline.sh           # runs BOTH dense and sparse SAC
#   bash scripts/run_jax_pipeline.sh dense     # runs dense SAC only
#   bash scripts/run_jax_pipeline.sh sparse    # runs sparse SAC only
# ==============================================================================
MODE="${1:-both}"
TIMESTEPS=250000000
GAMMA=0.99
SEED=67
SAVE_EVERY=10000000

case "$MODE" in
    dense)  REWARDS=("dense") ;;
    sparse) REWARDS=("sparse") ;;
    both)   REWARDS=("dense" "sparse") ;;
    *)
        echo "Invalid mode '$MODE'. Use: dense, sparse, or both"
        exit 1
        ;;
esac

for REWARD in "${REWARDS[@]}"; do
    RUN_NAME="sac6d_jax_${REWARD}_250m"
    echo "=== Training JAX SAC ($RUN_NAME | reward=$REWARD | steps=$TIMESTEPS | seed=$SEED) ==="
    python3 train_pads_jax.py "$RUN_NAME" \
        --sim 6dof \
        --algorithm SAC \
        --reward "$REWARD" \
        --timesteps "$TIMESTEPS" \
        --gamma "$GAMMA" \
        --seed "$SEED" \
        --save-every "$SAVE_EVERY"
done

echo "=== Running Unified 1,000-Drop JAX Monte Carlo Eval on CPU ==="
# Note: monte_carlo_pads_jax.py evaluates all agents registered in src/rl_pads/padsjaxeval.py.
# Register the new SAC checkpoint(s) there before re-running this eval step to include them.
JAX_PLATFORMS=cpu python3 scripts/evaluation/monte_carlo_pads_jax.py "sac6d_jax_${MODE}_mc1000_cpu" \
    --sim 6dof \
    --drops 1000 \
    --sequential-wind \
    --seed "$SEED"

echo "=============================================================================="
echo "Done! Review outputs with 'git status', then push using YOUR OWN GitHub login:"
echo "  git checkout -b results/sac6d-jax-${MODE}"
echo "  git add results/"
echo "  git commit -m 'Add JAX SAC (${MODE}) 250M training and 1000-drop CPU eval results'"
echo "  git push -u origin results/sac6d-jax-${MODE}"
echo "=============================================================================="
