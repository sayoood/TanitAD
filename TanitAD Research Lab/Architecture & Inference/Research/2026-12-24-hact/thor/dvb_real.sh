#!/bin/bash
# dvb_real.sh TREE : the lever check of the launch gate for a teacher (Of0) and for the student (If0, made-up beliefs), on the real packs, before the commit that repairs it is landed. One after the other under the machine's lock.
. /home/nvidia/hact/env.sh; T=$H/${1:?}; Q=$H/sim/dvb; mkdir -p $Q; export PYTHONPATH=$T/stack OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
exec 9>"$LOCKF"; flock -w 1800 9 || { echo ZZDVB_FAIL lock; exit 1; }; export R7_GPU_LOCK=$W/gpu_token.lock
for k in 1 2 3 4 5 6; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
[ -n "$TOK" ] && [ "$TOK" != NONE ] || { echo ZZDVB_FAIL token; exit 1; }; export R10RL_GPU_LOCK_TOKEN=$TOK
trap '$PY -c "import sys; sys.path.insert(0,\"$R7CODE\"); import gpu_lock; gpu_lock.release(\"$TOK\")" >/dev/null 2>&1 9>&-' EXIT
$PY - $Q <<'PY'
import json, sys, numpy as np
W = "/home/nvidia/hact/work2/"; Q = sys.argv[1]; v = json.load(open("/home/nvidia/hact/gate/argv_h2-Of0.json")); g = lambda k: v.index(k) + 1
v[g("--packs")] = W + "pack2_train.npz," + W + "pack2_x.npz"; v[g("--truth")] = "0"; v[g("--soft")] = "0.8"; v[g("--soft-file")] = Q + "/soft.npz"; v[g("--out")] = "/home/nvidia/hact/runs2/If0"; json.dump(v, open("/home/nvidia/hact/gate/argv_h2-If0.json", "w"))
t = np.concatenate([np.load(W + f"pack2_{s}.npz")["token"].astype(str) for s in ("train", "x")]); r = np.random.default_rng(0); p = r.random((len(t), 40), np.float32); p /= p.sum(1, keepdims=True)
np.savez(Q + "/soft.npz", token=t, haz=r.normal(-3, 1, (len(t), 149, 8, 4)).astype(np.float16), p_ref=p, by=np.zeros(len(t), int), teachers=np.array(["x", "y"]))
PY
for n in Of0 If0; do $PY $H/sim/dvb_real.py $n $T 9>&- 2>&1 | tail -n 3 | cut -c1-900; done; rm -f $Q/soft.npz; echo ZZDVB_END
