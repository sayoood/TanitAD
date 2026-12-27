#!/bin/bash
# card H-HACT2-16 on the processor: three parts side by side, then the reading
cd /home/nvidia/hact/p; . /home/nvidia/hact/env.sh; export SC HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=; P="nice -n 12 $PY -u free.py"
for k in 0 1 2; do OMP_NUM_THREADS=3 $P score $k 3 > free_$k.out 2>&1 & done; wait
[ $(grep -l ZZFREESCORE free_?.out | wc -l) = 3 ] || { echo "ZZFREERUN_FAIL score $(tail -qn 1 free_?.out | cut -c1-300)"; exit 1; }
OMP_NUM_THREADS=3 $P read && echo ZZFREERUN_DONE || echo ZZFREERUN_FAIL read
