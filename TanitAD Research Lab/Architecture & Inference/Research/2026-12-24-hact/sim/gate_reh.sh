#!/bin/bash
# gate_reh.sh COMMIT12 : the launch gate of the arm with simulated scenes, once, on the archives that are ready, before the real one: every check must pass but the count of scenes. Needs the machine's lock (the chain has it). About half an hour. Its pass file could not start a run: the count refuses it, and it lies in a folder of its own.
. /home/nvidia/hact/env.sh; C12=$1; C=$(cat $H/COMMIT.sim); [ "${C:0:12}" = "$C12" ] || { echo "ZZGATEREH_FAIL commit"; exit 2; }; T=$H/tree_$C12; S=$T/stack/scripts; W2=$H/work2; Q=$H/sim/gate_reh; mkdir -p $Q; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l
export PYTHONPATH=$T/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
$PY $S/hact2_data.py join --parts $H/sim/keep --out $Q/s.npz --cells $Q/ps --like $W2/p1/cells.npy --keep-out $W2/pack2_d.npz,$W2/pack2_r1s0.npz --beside $W2/pack2_train.npz,$W2/pack2_x.npz | grep ZZ || exit 1
(unset PYTHONPATH; bash $H/sim/sim_rescore.sh $Q/s.npz $Q/rw $Q/mc) || { echo ZZGATEREH_FAIL caches; exit 1; }
$PY - <<PY
import json
v = json.load(open("$H/gate/argv_h2-Tf0.json")); g = lambda k: v.index(k) + 1
v[g("--packs")] += ",$Q/s.npz"; v[g("--cells")] += ",$Q/ps/cells.npy"; v[g("--out")] = "$H/runs2/Zf0"; json.dump(v, open("$Q/argv.json", "w"))
PY
HACT_METRIC_CACHE=$Q/mc $PY $S/hact2_gate.py run --profile h2-Zf0 --argv-file $Q/argv.json --tree $T --commit $C --want-tree $(cat $H/WANT_$C12) --suite $H/gate/G-SUITE_$C12.json --out $Q --tap $(cat $H/TAP_H2) --weights $ENC > $Q/gate.log 2>&1
$PY - $Q <<'PY'
import glob, json, sys
f = sorted(glob.glob(sys.argv[1] + "/*_h2-Zf0.json")); j = json.load(open(f[-1])) if f else {"checks": {}}; bad = {k: v["reasons"] for k, v in j["checks"].items() if v["status"] != "PASS"}
ok = len(j["checks"]) == 7 and all(k == "G-LIVE" and len(r) == 1 and "are not the profile" in r[0] for k, r in bad.items()) and bool(bad); print("ZZGATEREH", "OK" if ok else "NOT OK", json.dumps(bad)[:900], json.dumps(j["checks"].get("G-LIVE", {}).get("details", {}))[:300])
PY
