#!/bin/bash
# Runs MODE=mixed then MODE=noprefix SEQUENTIALLY on the same GPUs, back to back, so you
# get both curves without needing twice the GPUs at once. Each run is fully self-contained
# (own RUN_DIR, own log file, own checkpoints/exports) -- see run_prefixrl.sh.
#
# Sequential, not concurrent, by design: the task's own guidance prefers running both modes
# concurrently on SEPARATE hardware when you have it ("you need both to claim anything"), but
# on a shared box with only a couple of free GPUs at a time, sequential on the same GPUs is
# the safer default. If you have enough free GPUs to run both at once, just launch
# run_prefixrl.sh twice directly with different GPU_IDS instead of using this script.
#
#   NUM_GPUS=2 GPU_IDS=1,2 bash run_phase_a_comparison.sh
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for MODE in mixed noprefix; do
  echo "=================================================================="
  echo "Starting MODE=${MODE}"
  echo "=================================================================="
  MODE=${MODE} "${SCRIPT_DIR}/run_prefixrl.sh"
done

echo "Both runs finished. Compare with:"
echo "  grep 'eval/all/avg_score' \$PREFIXRL_DATA/runs/prefixrl-mixed-*/run.log"
echo "  grep 'eval/all/avg_score' \$PREFIXRL_DATA/runs/prefixrl-noprefix-*/run.log"
