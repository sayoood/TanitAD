#!/bin/bash
# dev7.sh : the changed files into a test tree on Thor (hard links to the shipped tree, changed files replaced), then the HAct 2 tests on the CPU
H=/home/nvidia/hact; F="tanitad/models/hact2.py scripts/hact2_data.py scripts/hact2_train.py scripts/hact2_gate.py scripts/hact2_read.py tests/test_hact2.py tests/test_hact2_gate.py"
cd /f/TanitAD-scratch/hact/stack || exit 1
tar cf - $F | ssh -o ConnectTimeout=20 tanitad-thor "cd $H; [ -d tree_dev7 ] || cp -al tree_daad498deac3 tree_dev7; cd tree_dev7/stack && rm -f $F && tar xf - && . $H/env.sh && export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTHONPATH=$H/tree_dev7/stack:/home/nvidia/gate_fix_2224/pytest_pkgs && nice \$PY -m pytest -q -p no:cacheprovider tests/test_hact2.py tests/test_hact2_gate.py tests/test_vehicle.py $* 2>&1 | tail -n 60"
