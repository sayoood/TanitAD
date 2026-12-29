#!/bin/bash
# reh_reads.sh: every reading program of chain_every.sh on an untrained model of the arm's shape, a few real scenes, processor only. Writes into x/reh_uf only.
K=$(cd "$(dirname "$0")" && pwd); . /home/nvidia/hact/env.sh; W2=$H/work2; T=$H/x/tree_uf; S=$T/stack/scripts; X=$H/x/reh_uf; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; mkdir -p $X; export CODE=$T CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=$T/stack PYTHONDONTWRITEBYTECODE=1
run() { local n=$1; shift; local t=$(date +%s); nice -n 15 "$@" > $X/$n.log 2>&1; echo "ZZREH $n rc $? $(( $(date +%s)-t )) s | $(tail -n 1 $X/$n.log | cut -c1-260)"; }
[ -s $X/run/final.pt ] || run shape $PY $K/shape.py $X/run
for s in d r1s0; do [ -s $X/around_$s.npz ] || run list_$s $PY $S/hact2_around.py list --pack $W2/pack2_$s.npz --tars $H/open/around --out $X/around_$s.npz --jobs 2 --partial; done
A="--run $X/run --weights $ENC --device cpu --batch 4 --limit 12"
run alone_six $PY $S/hact2_free.py look $A --pack $W2/pack2_d.npz --cells $W2/p1/cells.npy --shapes $H/p/fixed2.npz --out $X/six_d.npz --cameras six --around-files $X/around_d.npz --workers 2 --decoders 1
run alone_one $PY $S/hact2_free.py look $A --pack $W2/pack2_d.npz --cells $W2/p1/cells.npy --shapes $H/p/fixed2.npz --out $X/one_d.npz --workers 2 --decoders 1
run look_six $PY $S/hact2_read.py look $A --pack $W2/pack2_d.npz --cells $W2/p1/cells.npy --out $X/look_six.npz --cameras six --maps --around-files $X/around_d.npz --workers 1
run look_sets $PY $S/hact2_read.py look $A --pack $W2/pack2_d.npz --cells $W2/p1/cells.npy --out $X/look_sets.npz --cameras one,front3,four,no_F0,no_B0 --around-files $X/around_d.npz --workers 1
run look_r1 $PY $S/hact2_read.py look $A --pack $W2/pack2_r1s0.npz --cells $W2/p_r1/cells.npy --out $X/look_r1.npz --cameras six --around-files $X/around_r1s0.npz --workers 1
run space $PY $K/space_read.py make $X/run $X/space.npz 4 16 cpu
run space_judge $PY $K/space_read.py judge $X/space.npz $W2/space_Tf0.npz $X/space.json
echo ZZREH_END
