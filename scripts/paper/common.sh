#!/bin/bash
# Common part of twin_vanilla.sh, twin_cca.sh and twin_pca.sh, which is not meant to be run directly.
# A method script sets METHOD and then sources this file. For each dataset, the stages below are run in order.
#   stage1  pixel-wise classification
#   stage2  normalizing flows
#   test    test on the same dataset
#   cross   test on the other one of chip_side and ball_side (skipped for wafer)
# The hyperparameters are listed in config.py. GPU 0 is used unless CUDA_VISIBLE_DEVICES is set.
#
# The defaults below can be changed with environment variables.
#   ROOT       parent folder of the datasets, the parent of this repository by default
#   OUT        output folder, $ROOT/outputs by default
#   DATA_ROOT  real images, $ROOT/semi-AD by default
#   SYN_ROOT   stored synthetic sets, $ROOT/semi-AD_syn by default
#   STAGES     stages to run, "stage1 stage2 test cross" by default
#   SEED       one seed for every dataset and stage, SEEDS in config.py by default
#   WORKERS    number of data loading workers, 8 by default
#   SMOKE      any value runs one epoch per stage, for a quick check of the pipeline
#   PY         python executable, python by default
set -e -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."      # the root of this repository

PY=${PY:-python}
ROOT=${ROOT:-$(dirname "$PWD")}
OUT=${OUT:-$ROOT/outputs}
DATA_ROOT=${DATA_ROOT:-$ROOT/semi-AD}
SYN_ROOT=${SYN_ROOT:-$ROOT/semi-AD_syn}
WORKERS=${WORKERS:-8}
STAGES=${STAGES:-"stage1 stage2 test cross"}
if [ $# -gt 0 ]; then DATASETS="$*"; else DATASETS="chip_side ball_side wafer"; fi

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONUNBUFFERED=1                      # show the progress in the logs as it happens
mkdir -p "$OUT/logs"

for data in $DATASETS; do
  # the dataset of the cross-domain test
  case $data in
    chip_side) CROSS_DATA=ball_side ;;
    ball_side) CROSS_DATA=chip_side ;;
    wafer)     CROSS_DATA="" ;;
    *) echo "unknown dataset $data (chip_side | ball_side | wafer)"; exit 1 ;;
  esac

  # arguments shared by all stages
  ARGS="--method $METHOD --data $data ${SEED:+--seed $SEED} --workers $WORKERS
    --out_root $OUT --data_root $DATA_ROOT --syn_root $SYN_ROOT"
  TRAIN_ARGS=""
  if [ -n "$SMOKE" ]; then TRAIN_ARGS="--epochs 1 --eval_every 1"; fi

  for stage in $STAGES; do
    echo "[$(date '+%F %T')] $METHOD $data $stage"
    LOG=$OUT/logs/${METHOD}_${data}_${stage}.log
    case $stage in
      stage1|stage2) $PY main.py $stage $ARGS $TRAIN_ARGS 2>&1 | tee "$LOG" ;;
      test)          $PY main.py test $ARGS 2>&1 | tee "$LOG" ;;
      cross)         if [ -n "$CROSS_DATA" ]; then
                       $PY main.py test $ARGS --test_data $CROSS_DATA 2>&1 | tee "$LOG"
                     fi ;;
      *) echo "unknown stage $stage (stage1 | stage2 | test | cross)"; exit 1 ;;
    esac
  done
done

echo
echo "===== results so far ====="
for results in "$OUT"/*/*/run*/test_*/results.txt; do
  if [ -f "$results" ]; then cat "$results"; fi
done
