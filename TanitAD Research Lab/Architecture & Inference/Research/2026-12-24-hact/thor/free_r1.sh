#!/bin/bash
# follow-up of card H-HACT2-16 on R1, processor only: waits for the launch rehearsal, then three parts side by side, then the reading
cd /home/nvidia/hact/p; . /home/nvidia/hact/env.sh; export SC TREE_LAUNCH HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=; P="nice -n 12 $PY -u free_r1.py"
until grep -q ZZAFTER_DONE ../q/after.out; do sleep 5; done
for k in 0 1 2; do OMP_NUM_THREADS=3 $P score $k 3 > freer1_$k.out 2>&1 & done; wait
[ $(grep -l ZZFREER1SCORE freer1_?.out | wc -l) = 3 ] || { echo "ZZFREER1_FAIL score $(tail -qn 1 freer1_?.out | cut -c1-300)"; exit 1; }
OMP_NUM_THREADS=2 $P read && echo ZZFREER1_DONE || echo ZZFREER1_FAIL read
