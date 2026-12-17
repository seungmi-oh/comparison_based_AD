#!/bin/bash
# Twin-PCA, which uses the proposed projection-based co-attention.
# Runs stage 1, stage 2, the test and the cross-domain test. See common.sh for the options.
#   bash scripts/paper/twin_pca.sh                  all datasets
#   bash scripts/paper/twin_pca.sh chip_side wafer  selected datasets
METHOD=twin_pca
source "$(dirname "$0")/common.sh"
