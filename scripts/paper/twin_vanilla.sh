#!/bin/bash
# Twin-vanilla, which uses the difference map of the reference and test features without co-attention.
# Runs stage 1, stage 2, the test and the cross-domain test. See common.sh for the options.
#   bash scripts/paper/twin_vanilla.sh                  all datasets
#   bash scripts/paper/twin_vanilla.sh chip_side wafer  selected datasets
METHOD=twin_vanilla
source "$(dirname "$0")/common.sh"
