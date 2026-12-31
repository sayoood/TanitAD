#!/bin/bash
# tp_gate_reh.sh: the whole launch check of arm Tp0 on the graphics card ahead of time, on some thousand real training scenes whose own plans are already labelled. Answers: do all checks run on real data, are the planted faults caught, how many seconds does a step take.
# Expected verdict: FAIL for the count of scenes alone. It writes into gate/reh_tp only, so the real chain never sees its record, and it can start no training.
# Waits for two parts of labels per pack and until Ft0 is trained and looked at, then takes the GPU lock. DRY=1 (when the parts are there) builds the packs, checks the plans with their planted faults on the processor and stops.
K=$(cd "$(dirname "$0")" && pwd); . /home/nvidia/hact/env.sh; W2=$H/work2; R=$H/runs2; O=$W2/free; Q=$H/gate/reh_tp; X=$W2/reh_tp; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; C=$(cat $H/COMMIT.tp); C12=${C:0:12}; T=$H/tree_$C12; S=$T/stack/scripts; N=Tp0
say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZTPREH_FAIL $*"; exit 1; }
lock() { exec 9>"$LOCKF"; flock -w 28800 9 || die lock; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || die token; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
export PYTHONPATH=$T/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1; mkdir -p $Q $X
parts() { [ "$(ls $O/s$1/part_*[0-9].npz 2>/dev/null | wc -l)" -ge 2 ]; }
packs() { # the scenes of the first two finished parts of labels, as packs of their own
  $PY - "$O" "$W2" "$X" <<'PY' || return 1
import glob, os, sys
import numpy as np
O, W, X = sys.argv[1:4]
for i, s in enumerate(("train", "x")):
    g = [np.load(f) for f in sorted(glob.glob(f"{O}/s{i}/part_*[0-9].npz"))[:2]]; rows = np.concatenate([q["row"] for q in g]); o = np.argsort(rows); w = rows[o]; os.makedirs(f"{X}/s{i}", exist_ok=True)
    with np.load(f"{W}/pack2_{s}.npz") as z: n = len(z["token"]); np.savez(f"{X}/pack_{s}.npz", **{a: (z[a][w] if z[a].ndim and len(z[a]) == n else z[a]) for a in z.files})
    with np.load(f"{O}/plans_{i}.npz") as z: assert len(z["token"]) == n; np.savez(f"{X}/plans_{i}.npz", **{a: (z[a][w] if z[a].ndim and len(z[a]) == n else z[a]) for a in z.files})
    np.savez(f"{X}/s{i}/part_000000.npz", row=np.arange(len(w)), **{c: np.concatenate([q[c] for q in g])[o] for c in g[0].files if c != "row"}); print("ZZTPREH_PACK", s, len(w), "scenes")
PY
  for i in 0 1; do $PY $S/hact2_free.py join --plans $X/plans_$i.npz --pack $X/pack_$([ $i = 0 ] && echo train || echo x).npz --scores $X/s$i --out $X/free_$i.npz --workers 4 > $X/join_$i.log 2>&1 || { tail -n 1 $X/join_$i.log | cut -c1-400; return 1; }; tail -n 1 $X/join_$i.log | cut -c1-300; done; }
argv() { (eval "$(sed -n '/^argv() {/,/^}/p' $K/chain_tp.sh)"; O=$X; YT=$X/yield; argv $X/argv.json) || return 1
  $PY -c "import json; f='$X/argv.json'; v=json.load(open(f)); v[v.index('--packs')+1]='$X/pack_train.npz,$X/pack_x.npz'; v[v.index('--out')+1]='$X/run'; json.dump(v, open(f,'w'))"; }
cmd() { echo "$PY $S/hact2_gate.py run --profile h2-$N --argv-file $X/argv.json --tree $T --commit $C --want-tree $(cat $H/WANT_$C12) --suite $H/gate/G-SUITE_$C12.json --out $Q --tap $(cat $H/TAP_H2) --weights $ENC"; }
if [ "${DRY:-0}" = 1 ]; then packs || die packs; argv || die argv; CUDA_VISIBLE_DEVICES= $PY - <<PY
import sys, json; sys.path[:0] = ["$S", "$T/stack"]
import hact2_gate as G
print("argv refusals", G.argv_refusals(G.PROFILES["h2-$N"], json.load(open("$X/argv.json")), open("$H/TAP_H2").read().strip()))
f, p, rl = "$X/free_0.npz,$X/free_1.npz", "$X/pack_train.npz,$X/pack_x.npz", G.relabeller()
print("own plans, reasons to refuse:", G.check_free(f, p, rl), flush=True)
for k, c in G.FREE_FAULTS.items(): print("planted:", k, "->", "caught" if G.check_free(f, p, rl, change=c, n=6) else "MISSED", flush=True)
PY
exit 0; fi
say "ZZTPREH_WAITS"; until grep -q "ZZOWN_SPACES\|ZZOWN_DONE\|ZZOWN_FAIL" $H/chain_own.out; do sleep ${NAP:-30}; done; until parts 0 && parts 1; do sleep 30; done
packs || die packs; argv || die argv; lock; say "ZZTPREH_RUNS"; t=$(date +%s); $(cmd) > $Q/gate.log 2>&1 9>&-; rel; trap - EXIT; exec 9>&-
say "$(grep ZZHACTGATE $Q/gate.log | tail -n 1 | cut -c1-1500)"; j=$(ls -t $Q/FAIL_*.json $Q/PASS_*.json 2>/dev/null | head -n 1); [ -n "$j" ] || die "no record: $(tail -n 3 $Q/gate.log | cut -c1-600)"
$PY - "$j" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); 
for k, v in c["checks"].items(): print("  ", k, v["status"], str(v["reasons"])[:600])
d = c["checks"]["G-LIVE"].get("details", {}); print("ZZTPREH_READ seconds per step", d.get("s_per_step"), "| hours for 5,186 steps", round(5186 * (d.get("s_per_step") or 0) / 3600, 1), "| reasons that are not the count of scenes:", [r for v in c["checks"].values() for r in v["reasons"] if "scenes" not in r])
PY
say "ZZTPREH_DONE after $(( $(date +%s)-t )) s"
