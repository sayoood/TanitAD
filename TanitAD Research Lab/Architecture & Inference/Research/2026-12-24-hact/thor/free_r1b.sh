#!/bin/bash
# the reading of free_r1.py again (the scores are stored), after a recording's name went to the scorer in a type its older Python cannot read
cd /home/nvidia/hact/p; . /home/nvidia/hact/env.sh; export SC TREE_LAUNCH HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=; P="nice -n 12 $PY -u free_r1.py"
[ $(grep -l ZZFREER1SCORE freer1_?.out | wc -l) = 3 ] || { echo "ZZFREER1_FAIL score"; exit 1; }
OMP_NUM_THREADS=2 $P read && echo ZZFREER1_DONE || echo ZZFREER1_FAIL read
