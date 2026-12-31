#!/bin/bash
# new_fit2.sh: takes new_fit.sh up again at its last step. The scoring records of the new moments had been deleted after their labels were made (disk), so they are built again for these 1,000; then the picks are scored and read. Processor only, niced.
. /home/nvidia/hact/env.sh; K=$(cd "$(dirname "$0")" && pwd); O=$H/ug/newfit; C12=cd05c178e667; T=$H/tree_$C12; S=$T/stack/scripts; t0=$SECONDS; die() { echo "$(date -u +%FT%TZ) ZZNEWFIT_FAIL $*"; exit 1; }
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LANE=nf
$PY -c "import json, numpy as np; P = np.load('$O/pack.npz'); t, g = (P[k].astype(str).tolist() for k in ('token', 'log')); json.dump({'status': 'FIXED', 'tokens': t, 'count': len(t), 'token_log': dict(zip(t, g))}, open('$O/sample.json', 'w'))" || die sample
grep -qs ZZMC_DONE $O/mc.out || bash $H/open/new_mc_lane.sh $O/sample.json $O/mc 7 > $O/mc.out 2>&1; grep -q ZZMC_DONE $O/mc.out || die "records: $(tail -n 1 $O/mc.out | cut -c1-300)"; echo "$(tail -n 1 $O/mc.out), $((SECONDS-t0)) s"
export PYTHONPATH=$T/stack:$S:$PYTHONPATH; mkdir -p $O/s
nice -n 10 $LPY $S/hact2_free.py score --plans $O/plans.npz --pack $O/pack.npz --metric-cache $O/mc --tap $H/pdm_tap --tree $TREE_LAUNCH/stack --out $O/s --workers 7 > $O/score.log 2>&1 || die "score: $(tail -n 1 $O/score.log | cut -c1-300)"
$PY -c "import glob, numpy as np; q = [np.load(f) for f in sorted(glob.glob('$O/s/part_*[0-9].npz'))]; r = np.concatenate([z['row'] for z in q]); x = np.concatenate([z['ref'] for z in q])[np.argsort(r)]; p = np.load('$O/pack.npz')['ref']; print('moments whose reference distance is not the pack\'s:', int((np.abs(x - p) >= 1e-3).sum()), 'of', len(p))" || die ref
$PY $K/new_fit.py read > $O/READ_NEW_FIT.txt || die read; cat $O/READ_NEW_FIT.txt; echo "$(date -u +%FT%TZ) ZZNEWFIT_DONE $((SECONDS-t0)) s"
