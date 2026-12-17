#!/bin/bash
# Twin-CCA, which uses channel co-attention.
# Runs stage 1, stage 2, the test and the cross-domain test. See common.sh for the options.
#   bash scripts/paper/twin_cca.sh                  all datasets
#   bash scripts/paper/twin_cca.sh chip_side wafer  selected datasets
METHOD=twin_cca
source "$(dirname "$0")/common.sh"
