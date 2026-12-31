#!/bin/bash
. /home/nvidia/hact/env.sh; T=$H/tree_8f1e751356fe; export PYTHONPATH=$T/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
cd $H/free; nice -n 10 $PY full_check.py plain & nice -n 10 $PY full_check.py names | while read -r k; do nice -n 10 $PY full_check.py "$k" < /dev/null; done; wait; echo ZZFULL_END
