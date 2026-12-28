#!/bin/bash
# the reads of Jf0 that are still to come, on 4 scenes on the processor, so that a missing file shows now and not after the queue. Writes only to p/smoke_j.
. /home/nvidia/hact/env.sh; W2=$H/work2; T=$H/tree_8d02b48e6efa; S=$T/stack/scripts; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; O=$H/p/smoke_j; mkdir -p $O
export PYTHONPATH=$T/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
r() { local n=$1; shift; nice -n 8 $PY $S/hact2_read.py "$@" > $O/$n.log 2>&1 && echo "SMOKE $n ok: $(tail -n 1 $O/$n.log | cut -c1-160)" || echo "SMOKE $n FAIL: $(tail -n 1 $O/$n.log | cut -c1-300)"; }
r r1 look --run $H/runs2/Jf0 --pack $W2/pack2_r1s0.npz --cells $W2/p_r1/cells.npy --weights $ENC --out $O/r1.npz --limit 4 --device cpu &
r dc look --run $H/runs2/Jf0 --pack $W2/pack2_d.npz --cells $W2/p1/cells.npy --weights $ENC --out $O/dc.npz --limit 20 --every 5 --cameras two,three,five,narrow,two_of_three,one --device cpu &
r own own --run $H/runs2/Jf0 --pack $W2/own/eval139/own_eval139.npz --weights $ENC --out $O/own.npz --limit 4 --device cpu &
wait; r dx look --run $H/runs2/Tf0 --pack $W2/pack2_d.npz --cells $W2/p1/cells.npy --weights $ENC --out $O/dx.npz --exchange --limit 4 --device cpu
echo SMOKE_END
