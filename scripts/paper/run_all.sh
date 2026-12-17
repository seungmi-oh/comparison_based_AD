#!/bin/bash
# Runs twin_vanilla, twin_cca and twin_pca one after another. The output is shown and also saved to a log.
#   bash scripts/paper/run_all.sh                  all datasets
#   bash scripts/paper/run_all.sh chip_side wafer  selected datasets
# The environment variables of common.sh (OUT, STAGES, SEED, ...) can be used.
# Ctrl+C stops the experiments, and so does closing the terminal. Use tmux to keep them running.
set -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."      # the root of this repository

ROOT=${ROOT:-$(dirname "$PWD")}
export OUT=${OUT:-$ROOT/outputs}
mkdir -p "$OUT/logs"
LOG=$OUT/logs/all_$(date +%Y%m%d_%H%M%S).log
echo "log: $LOG"

for method in twin_vanilla twin_cca twin_pca; do
  bash scripts/paper/$method.sh "$@" || { echo "$method failed, stopping"; exit 1; }
done 2>&1 | tee "$LOG"
