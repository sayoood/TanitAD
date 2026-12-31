#!/bin/bash
# card H-HACT2-22 on the processor: the echo, then the model's reads (4 parts) and the official points (3 parts) side by side, niced below the training
cd /home/nvidia/hact/p; . /home/nvidia/hact/env.sh; export SC HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=; P="nice -n 12 $PY -u ego_copy.py"; mkdir -p ego
OMP_NUM_THREADS=6 $P fit > ego/fit.out 2>&1 || { echo "ZZEGO_FAIL fit"; exit 1; }; tail -n 1 ego/fit.out
for k in 0 1 2 3; do OMP_NUM_THREADS=2 $P run $k 4 > ego/run$k.out 2>&1 & done
for k in 0 1 2; do OMP_NUM_THREADS=1 $P score $k 3 > ego/score$k.out 2>&1 & done; wait
[ $(cat ego/run?.out ego/score?.out | grep -c "ZZEGO_RUN done\|ZZEGO_SCORE done") = 7 ] && echo ZZEGO_READY || echo "ZZEGO_FAIL $(tail -qn 1 ego/run?.out ego/score?.out | cut -c1-200)"
