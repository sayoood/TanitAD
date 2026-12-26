#!/bin/bash
# HAct 2, data steps 2 and 3 for X, detached: waits for the plans (fans_x2.sh), makes the image cells beside my training chain, then the pack. Resumable; stops when YIELD_X appears.
. /home/nvidia/hact/env.sh; W2=$H/work2; S=$H/tree_$(cut -c1-12 $H/COMMIT)/stack/scripts; export PYTHONPATH=${S%/scripts} OMP_NUM_THREADS=3
say() { echo "$(date -u +%FT%TZ) $*"; }
until grep -q ZZH2_FANS_DONE $H/fans_x2.out; do grep -q "ZZH2_FAIL" $H/fans_x2.out && { say ZZH2X_FAIL fans; exit 1; }; sleep 10; done
say "ZZH2X plans ready"
$PY $S/hact2_data.py feats --out $W2/px --basis $W2/p1/basis.npz --weights /home/nvidia/tanit-astra-research/models/dinov3_l --tap 14 --yield-file $H/YIELD_X > $W2/log/feats_px.log 2>&1 || { tail -n 3 $W2/log/feats_px.log; say ZZH2X_FAIL feats; exit 1; }
say "$(grep -h ZZH2_FEATS_DONE $W2/log/feats_px.log)"
TREE_H2=$H/tree_dev bash $H/pack2.sh x --workers 6 > $W2/log/pack2_x.log 2>&1 || { tail -n 3 $W2/log/pack2_x.log; say ZZH2X_FAIL pack; exit 1; }
say "$(tail -n 1 $W2/log/pack2_x.log | cut -c1-600)"; say ZZH2X_DONE
