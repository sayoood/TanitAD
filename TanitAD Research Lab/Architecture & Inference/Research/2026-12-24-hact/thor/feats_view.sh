#!/bin/bash
# H-HACT-VIEW-1, step 1: the same frames through the same frozen encoder, kept at 8 x 20 cells. Resumable; stops itself when YIELD appears.
. /home/nvidia/hact/env.sh
[ -s $H/GO_HACT_VIEW_20261224.txt ] || { echo ZZHACT_NO_GO; exit 2; }
gpu_take; echo "$(date -u +%FT%TZ) ZZHACT_VIEW_FEATS start (lock held)"
$PY $H/stack/scripts/hact_data.py feats --work $W --out $W/v8x20 --grid 8x20 --weights /home/nvidia/tanit-astra-research/models/dinov3_l --yield-file $YF 2>&1 9>&-
echo "$(date -u +%FT%TZ) ZZHACT_VIEW_FEATS_END rc $?"
