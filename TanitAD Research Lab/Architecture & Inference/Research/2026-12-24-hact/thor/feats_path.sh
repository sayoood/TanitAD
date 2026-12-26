#!/bin/bash
# H-HACT-PATH-1, step 1: the same frames through the same frozen encoder; 4 x 10 cells (as arm B) and all 26 x 64 patches at 96 numbers, one pass. Resumable; stops itself when YIELD appears.
. /home/nvidia/hact/env.sh
[ -s $H/GO_HACT_PATH_20261224.txt ] || { echo ZZHACT_NO_GO; exit 2; }
gpu_take; echo "$(date -u +%FT%TZ) ZZHACT_PATH_FEATS start (lock held)"
$PY $H/${DEV:-tree_dev}/stack/scripts/hact_data.py feats --work $W --out ${HACT_FEATS_OUT:-$W/p26x64} --grid 4x10 --patches 96 --weights /home/nvidia/tanit-astra-research/models/dinov3_l --yield-file $YF "$@" 2>&1 9>&-
echo "$(date -u +%FT%TZ) ZZHACT_PATH_FEATS_END rc $?"
