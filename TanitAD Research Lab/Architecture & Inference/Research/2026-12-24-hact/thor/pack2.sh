#!/bin/bash
# pack2.sh SET [extra flags]: one packed set of HAct 2 (CPU)
. /home/nvidia/hact/env.sh; W2=$H/work2; T=${TREE_H2:-$H/tree_dev}; s=$1; shift
case $s in r1s0) w=$W; mc=$MCS; ex=$W2/ex/r1s0; fr="--own-frames --frames $W2/p_r1";; train|r2) w=$W; mc=$MC; ex=$W2/ex/$s; fr="--frames $W2/p1";; d|x) w=$W2; mc=$MC; ex=$(ls -d $W2/ex/$s.[0-9]* | paste -sd,); fr="--frames $W2/p1"; [ $s = x ] && fr="--frames $W2/px";; esac
OMP_NUM_THREADS=1 $PY $T/stack/scripts/hact2_data.py pack --set $s --work $w $fr --extras $ex --out $W2/pack2_$s.npz --probe-dir $SC --taniteval $TREE_LAUNCH/taniteval --metric-cache $mc "$@"
