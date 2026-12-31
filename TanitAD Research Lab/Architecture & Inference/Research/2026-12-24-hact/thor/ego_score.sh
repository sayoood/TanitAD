#!/bin/bash
cd /home/nvidia/hact/p; . /home/nvidia/hact/env.sh; export SC HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
for k in 0 1 2; do nice -n 12 $PY -u ego_copy.py score $k 3 > ego/score$k.out 2>&1 & done; wait; echo "ZZEGO_SCORES $(grep -c 'ZZEGO_SCORE done' ego/score?.out | tr '\n' ' ')"
