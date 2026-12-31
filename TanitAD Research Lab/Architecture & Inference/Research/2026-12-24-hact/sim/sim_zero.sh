#!/bin/bash
# sim_zero.sh: Mf0 on the first archive of simulated scenes (never trained on such): numbers per patch as published, then its picks. GPU beside my training, about three minutes.
. /home/nvidia/hact/env.sh; S=$H/sim; W2=$H/work2; T=$H/tree_dev8/stack; cd $S; export PYTHONPATH=$T OMP_NUM_THREADS=3
eval "$(sed -n "/^gpu_ok()/,/^  \[ \$((/p" $S/sim_chain.sh)"; until gpu_ok; do sleep 20; done
mkdir -p try/pc; cp try/ps/frames.json try/pc/
[ -s try/pc/state.json ] && grep -q '"done": 1776' try/pc/state.json || $PY $T/scripts/hact2_data.py feats --out $S/try/pc --weights /home/nvidia/tanit-astra-research/models/dinov3_l --tap $(cat $H/TAP_H2) --basis $W2/p1/basis.npz --workers 3 > try/feats.out 2>&1; tail -n 1 try/feats.out
$PY $T/scripts/hact2_read.py infer --run $H/runs2/Mf0 --pack $S/try/s.npz --cells $S/try/pc/cells.npy --out $S/try/Mf0_sim.npz > try/infer.out 2>&1; tail -n 2 try/infer.out; $PY $T/scripts/hact2_read.py wm --run $H/runs2/Mf0 --pack $S/try/s.npz --cells $S/try/pc/cells.npy --out $S/try/wm.json > try/wm.out 2>&1; tail -n 1 try/wm.out | cut -c1-600; echo ZZSIM_ZERO_END
