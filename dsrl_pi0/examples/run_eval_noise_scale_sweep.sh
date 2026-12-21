#!/bin/bash
set -e

# Sweep K-scaled noise eval for one or more DSRL checkpoints.
#
# Usage:
#   bash dsrl_pi0/examples/run_eval_noise_scale_sweep.sh CHECKPOINT_PATH [--task_id N] [extra flags...]
#
# Examples:
#   # Single checkpoint, auto-infer task id:
#   bash dsrl_pi0/examples/run_eval_noise_scale_sweep.sh /path/to/checkpoint_50000
#
#   # Explicit task id, fewer episodes for quick sanity check:
#   bash dsrl_pi0/examples/run_eval_noise_scale_sweep.sh /path/to/checkpoint_50000 --task_id 22 --eval_episodes 10
#
#   # Sweep all checkpoints under a directory:
#   for ckpt in /path/to/exp/checkpoint_*; do
#       bash dsrl_pi0/examples/run_eval_noise_scale_sweep.sh "$ckpt" --eval_episodes 20
#   done

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 CHECKPOINT_PATH [--task_id N] [--eval_episodes N] [extra flags...]"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$SCRIPT_DIR"

CHECKPOINT_PATH="$1"
shift

echo "========================================================"
echo "Noise-Scale Sweep Eval"
echo "  Checkpoint: $CHECKPOINT_PATH"
echo "  Extra args: $@"
echo "========================================================"

python dsrl_pi0/examples/eval_noise_scale.py \
    "$CHECKPOINT_PATH" \
    --sweep \
    "$@"
