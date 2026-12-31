#!/bin/bash
# rehearsal of the judge on numbers that exist: Bf0's stored look on D and R1 (cards H-HACT2-18 to -20) as the new arm, the same with disturbed scores as the twin. Known: Bf0's P at 1.2 reads 94.51 on 7,943 scenes of D.
. /home/nvidia/hact/env.sh; X=/home/nvidia/hact/x/free; export CODE=$H/x/tree_free FREE_OUT=$X/judge FREE_LOOK=$X/look RUNS=Bf0,Mf0 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 SC=$SC TREE_LAUNCH=$TREE_LAUNCH; export PYTHONPATH=$H/x/tree_free/stack:$H/x/tree_free/stack/scripts:$PYTHONPATH; mkdir -p $X/look; cd $X
[ -s $X/look/Mf0_d.npz ] || $PY - <<'P' || exit 1
import glob, sys, numpy as np
sys.path[:0] = ["/home/nvidia/hact/x/tree_free/stack", "/home/nvidia/hact/x/tree_free/stack/scripts"]
import hact2_data as D2
from tanitad.eval import r10rl_families as RF
rg = np.random.default_rng(0)
for s, g in (("d", "freed_[0-9].npz"), ("r1s0", "freer1_[0-9].npz")):
    fs = [np.load(f) for f in sorted(glob.glob("/home/nvidia/hact/p/" + g))]; o = np.concatenate([f["rows"] for f in fs]).argsort(); S = {k: np.concatenate([f[k] for f in fs])[o] for k in ("goals", "F_score", "F_ok", "PL_score", "PL_ok", "plans")}; P = np.load(f"/home/nvidia/hact/work2/pack2_{s}.npz"); S["goals"] = S["goals"][..., :2]
    off = np.zeros(S["F_score"].shape, np.uint8); w = np.flatnonzero(P["cmd"] != 1); off[w] = [D2.off_command(RF, S["plans"][i], int(P["cmd"][i])) for i in w]
    for run, noise in (("Bf0", 0.0), ("Mf0", 0.25)): np.savez(f"look/{run}_{s}.npz", token=P["token"], F_off=off, **{**S, "F_score": S["F_score"] + noise * rg.normal(size=S["F_score"].shape)})
    print("ZZREHLOOK", s, len(o), flush=True)
P
J="nice -n 9 $PY $X/free_judge.py"; sc() { nice -n 9 $LPY $H/x/tree_free/stack/scripts/hact2_free.py score --plans $X/judge/plans_$1.npz --pack $2 --metric-cache $3 --tap $H/pdm_tap --tree $TREE_LAUNCH/stack --out $X/judge/s_$1 --workers 5 | tail -n 1; }
$J prep r1s0 && sc r1s0 $H/work2/pack2_r1s0.npz $MCS && $J choose && $J prep d && sc d $H/work2/pack2_d.npz $MC && $J read; echo ZZFREEREH_END
