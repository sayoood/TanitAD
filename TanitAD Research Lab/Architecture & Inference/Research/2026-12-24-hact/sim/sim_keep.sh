#!/bin/bash
# sim_keep.sh NAME WORK KEEP_DIR [clean]: rigs, pack, pictures of one archive (CPU); with "clean" the large intermediate files of WORK go once the kept files are there
. /home/nvidia/hact/env.sh; N=$1; O=$2; K=$3; S=$H/sim; NT_CODE=/home/nvidia/r8ns/code/pkg/code; TR=$H/tree_1b5ed2857ee7; mkdir -p $K; say() { echo "$(date -u +%FT%TZ) $*"; }; no() { tail -n 5 $O/log/$1.out; say "ZZSIM_FAIL $N $1"; exit 1; }; export CUDA_VISIBLE_DEVICES=
[ -s $O/rigs.json ] || $PY $H/nt_rigs.py $O/inputs.json.gz $O/bank $O/data/openscene/navsim_logs/trainval $O/rigs.json > $O/log/rigs.out 2>&1 || no rigs
$PY $S/sim_pics.py keys $O > $O/log/keys.out 2>&1 || no keys
ex=$(ls -d $O/ex/* | paste -sd,)
[ -s $K/$N.pack.json ] || { OMP_NUM_THREADS=1 $PY $TR/stack/scripts/hact2_data.py pack --set sim --work $O/work --site $O/site.json --own-frames --frames $O/keys --extras $ex --out $K/$N.pack.npz --probe-dir $SC --taniteval $TREE_LAUNCH/taniteval --metric-cache $O/exp/metric_cache_sim --workers 4 > $O/log/pack.out 2>&1 || no pack; }
[ -s $K/$N.pics.npz ] || $PY $S/sim_pics.py store $O $K/$N.pics ${Q:-95} > $O/log/pics.out 2>&1 || no pics
cp $O/data/openscene/sample.json $K/$N.sample.json
$PY - $K $N <<'PY' > $O/log/check.out 2>&1 || no check
import json, sys
import numpy as np
K, N = sys.argv[1:]; p, q, s = np.load(f"{K}/{N}.pack.npz"), np.load(f"{K}/{N}.pics.npz"), json.load(open(f"{K}/{N}.sample.json")); n = len(p["token"]); f = p["frames"]; sc = q["scene"]; mo = q["moment"]
assert n >= 0.97 * s["count"], (n, s["count"]); assert (f[:, :2] >= 0).all() and (f[:, 2:] < 0).all(); assert all(sc[f[i, h]] == "sim:" + p["token"][i] and mo[f[i, h]] == h - 1 for i in range(n) for h in (0, 1)); t = p["terms"]; assert np.isfinite(t).all() and t.min() >= 0 and t.max() <= 1
print("ZZSIM_KEPT", n, "of", s["count"], "scenes; mean of the best plan %.3f, of the planner's own pick %.3f" % (t[..., -1].max(1).mean(), t[np.arange(n), p["pick"], -1].mean() if "pick" in p.files else -1))
PY
say "$N $(cat $O/log/check.out)"
[ "${4:-}" = clean ] && { rm -rf "${O:?}/bank" "${O:?}/exp" "${O:?}/data" "${O:?}/fan" "${O:?}/ex"; rm -f "$S/front/${N:?}.tar"; }; exit 0
