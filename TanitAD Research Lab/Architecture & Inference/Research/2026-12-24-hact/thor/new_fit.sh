#!/bin/bash
# new_fit.sh: new_fit.py with the readings between its steps; processor only, niced; nothing of it touches the graphics card
. /home/nvidia/hact/env.sh; K=$(cd "$(dirname "$0")" && pwd); O=$H/ug/newfit; mkdir -p $O; C12=cd05c178e667; T=$H/tree_$C12; S=$T/stack/scripts; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=5 PYTHONPATH=$T/stack:$S:$PYTHONPATH PYTHONDONTWRITEBYTECODE=1; die() { echo "$(date -u +%FT%TZ) ZZNEWFIT_FAIL $*"; exit 1; }
nice -n 10 $PY $K/new_fit.py cut || die cut
for r in Np0 Tp0; do [ -s $O/look_$r.npz ] || nice -n 10 $PY $S/hact2_free.py look --run $H/runs2/$r --pack $O/pack.npz --cells $H/work2/po/cells.npy --weights $ENC --shapes $H/p/fixed2.npz --out $O/look_$r.npz --device cpu --batch 16 --workers 2 --decoders 2 > $O/look_$r.log 2>&1 & done; wait
for r in Np0 Tp0; do [ -s $O/look_$r.npz ] || die "look $r: $(tail -n 1 $O/look_$r.log | cut -c1-300)"; done; echo "$(date -u +%FT%TZ) ZZNEWFIT_LOOKED"
nice -n 10 $PY $K/new_fit.py picks || die picks; mkdir -p $O/s
nice -n 10 $LPY $S/hact2_free.py score --plans $O/plans.npz --pack $O/pack.npz --metric-cache $H/work2/mc_all --tap $H/pdm_tap --tree $TREE_LAUNCH/stack --out $O/s --workers 8 > $O/score.log 2>&1 || die "score: $(tail -n 1 $O/score.log | cut -c1-300)"
nice -n 10 $PY $K/new_fit.py read > $O/READ_NEW_FIT.txt || die read; cat $O/READ_NEW_FIT.txt; echo "$(date -u +%FT%TZ) ZZNEWFIT_DONE"
