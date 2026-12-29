#!/bin/bash
# every_gate_reh.sh (from six_gate_reh.sh): the whole launch check of arm Uf0 on the graphics card ahead of time, on some thousand real training scenes whose side pictures are already in, with their own plans. It answers: do all checks run on real data, are the planted faults caught, how many seconds does a step take.
# Expected verdict: FAIL for the count of scenes alone (the profile wants 75,000 to 90,000). It writes into gate/reh_every only, so the real chain never sees its record, and it can start no training.
# Takes the GPU lock. Without a test record of its commit it is given that of the commit before (SU), and the refusal for it is expected, too. DRY=1 builds the packs and says what it would run.
K=$(cd "$(dirname "$0")" && pwd); . /home/nvidia/hact/env.sh; W2=$H/work2; R=$H/runs2; O=$H/open; A=$O/around; Q=$H/gate/reh_every; X=$W2/reh_every; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; C=$(cat $H/COMMIT.every); C12=${C:0:12}; T=$H/tree_$C12; S=$T/stack/scripts; N=Uf0; MAX=${MAX:-4000}
say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZEVERYREH_FAIL $*"; exit 1; }
lock() { exec 9>"$LOCKF"; flock -w 28800 9 || die lock; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || die token; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
export PYTHONPATH=$T/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1; mkdir -p $Q $X; SU=$H/gate/G-SUITE_$C12.json; [ -s $SU ] || SU=$H/gate/G-SUITE_$(cut -c1-12 $H/COMMIT.tp).json
packs() { # scenes of whole recordings whose side pictures are in a finished archive, at most MAX per pack, and their lists
  $PY - "$A" "$W2" "$X" $MAX <<'PY' || return 1
import glob, json, sys
import numpy as np
A, W, X, top = *sys.argv[1:4], int(sys.argv[4]); have = set()
for f in glob.glob(A + "/*.json"): have |= set(json.load(open(f))["recordings"])
for s in ("train", "x"):
    z, l = np.load(f"{W}/pack2_{s}.npz"), np.load(f"{W}/lev/lev_{s}.npz"); z, l = {k: z[k] for k in z.files}, {k: l[k] for k in l.files}; log = z["log"].astype(str); n = len(log); assert np.array_equal(z["token"], l["token"])
    k, c = [], 0
    for g in np.random.default_rng(0).permutation(np.array(sorted(set(log) & have))):
        if c >= top: break
        k.append(g); c += int((log == g).sum())
    w = np.flatnonzero(np.isin(log, k))
    for name, q in ((f"pack_{s}", z), (f"lev_{s}", l)): np.savez(f"{X}/{name}.npz", **{a: (b[w] if np.ndim(b) and len(b) == n else b) for a, b in q.items()})
    with np.load(f"{W}/free/free_{'01'[s == 'x']}.npz") as f:
        f = {k: f[k] for k in f.files}; assert np.array_equal(f["token"], z["token"]); np.savez(f"{X}/free_{s}.npz", **{a: (b[w] if np.ndim(b) and len(b) == n else b) for a, b in f.items()})
    print("ZZEVERYREH_PACK", s, len(w), "scenes of", len(k), "recordings,", len(have), "recordings are in")
PY
  for s in train x; do $PY $S/hact2_around.py list --pack $X/pack_$s.npz --tars $A --out $X/around_$s.npz --jobs 3 > $X/list_$s.log 2>&1 || { tail -n 2 $X/list_$s.log | cut -c1-400; return 1; }; tail -n 1 $X/list_$s.log | cut -c1-300; done; }
argv() { $PY - "$R/Tf0/config.json" "$X/argv.json" <<PY
import json, sys
v = json.load(open(sys.argv[1]))["argv"]
for k, x in (("--packs", "$X/pack_train.npz,$X/pack_x.npz"), ("--out", "$X/run"), ("--truth", "0"), ("--soft", "0.0"), ("--soft-file", "none"), ("--cams", "0.5"), ("--w-far", "0.05"), ("--w-man", "0.05"), ("--p-goal", "0.0"), ("--own", "0"), ("--levels", "$X/lev_train.npz,$X/lev_x.npz"),
             ("--own-pack", "none"), ("--w-spread", "0.002"), ("--k-free", "48"), ("--free-plans", "$X/free_train.npz,$X/free_x.npz"), ("--yield-file", "$X/yield"), ("--around", "0.7"), ("--back", "20"), ("--hide", "0.5"), ("--around-files", "$X/around_train.npz,$X/around_x.npz")):
    if k in v: v[v.index(k) + 1] = x
    else: v += [k, x]
json.dump(v, open(sys.argv[2], "w"))
PY
}
cmd() { echo "$PY $S/hact2_gate.py run --profile h2-$N --argv-file $X/argv.json --tree $T --commit $C --want-tree $(cat $H/WANT_$C12) --suite $SU --out $Q --tap $(cat $H/TAP_H2) --weights $ENC --held-out $W2/pack2_d.npz,$W2/pack2_r1s0.npz"; }
[ "${DRY:-0}" = 1 ] && { packs || die packs; argv; cmd | cut -c1-600; $PY -c "import sys; sys.path[:0]=['$S','$T/stack']; import json, hact2_gate as G; print('refusals', G.argv_refusals(G.PROFILES['h2-$N'], json.load(open('$X/argv.json')), open('$H/TAP_H2').read().strip()), G.around_refusals('$X/around_train.npz,$X/around_x.npz', '$W2/pack2_d.npz,$W2/pack2_r1s0.npz', '$X/pack_train.npz,$X/pack_x.npz', 20))"; exit 0; }
packs || die packs; argv; lock; say "ZZEVERYREH_RUNS"; t=$(date +%s); $(cmd) > $Q/gate.log 2>&1 9>&-; rel; trap - EXIT; exec 9>&-
say "$(grep ZZHACTGATE $Q/gate.log | tail -n 1 | cut -c1-1500)"; j=$(ls -t $Q/FAIL_*.json $Q/PASS_*.json 2>/dev/null | head -n 1); [ -n "$j" ] || die "no record: $(tail -n 3 $Q/gate.log | cut -c1-600)"
$PY - "$j" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); 
for k, v in c["checks"].items(): print("  ", k, v["status"], str(v["reasons"])[:600])
d = c["checks"]["G-LIVE"].get("details", {}); print("ZZEVERYREH_READ seconds per step", d.get("s_per_step"), "| hours for 5,186 steps", round(5186 * (d.get("s_per_step") or 0) / 3600, 1), "| reasons that are not the count of scenes:", [r for v in c["checks"].values() for r in v["reasons"] if "scenes" not in r])
PY
rm -f "${X:?}"/pack_*.npz "${X:?}"/free_*.npz "${X:?}"/lev_*.npz; say "ZZEVERYREH_DONE after $(( $(date +%s)-t )) s"
