#!/bin/bash
# HAct 2 picks from plans built from its own goals: plans and their true scores, two halves of the pictures side by side, reading. CPU, low priority.
cd /home/nvidia/hact/p; . /home/nvidia/hact/env.sh; export SC HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=; P="nice -n 12 $PY -u pickfrom.py"
for k in "fixed.py 240 6" "fixed2.py 6" "goalplans.py look_g.npz 6"; do OMP_NUM_THREADS=2 nice -n 12 $PY -u $k > ${k%%.py*}.out 2>&1 || { echo "ZZPICKRUN_FAIL $k $(tail -n 1 ${k%%.py*}.out | cut -c1-300)"; exit 1; }; done
OMP_NUM_THREADS=2 $P plans || { echo ZZPICKRUN_FAIL plans; exit 1; }
for k in 0 1; do OMP_NUM_THREADS=5 $P score $k 2 > pickscore_$k.out 2>&1 & done; wait
grep -q ZZPICKSCORE pickscore_0.out && grep -q ZZPICKSCORE pickscore_1.out || { echo "ZZPICKRUN_FAIL score $(tail -qn 1 pickscore_?.out | cut -c1-300)"; exit 1; }
OMP_NUM_THREADS=2 $P read && echo ZZPICKRUN_DONE || echo ZZPICKRUN_FAIL read
