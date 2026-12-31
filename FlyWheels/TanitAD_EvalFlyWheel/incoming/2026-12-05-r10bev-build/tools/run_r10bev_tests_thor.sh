#!/bin/bash
# Thor port of run_r10bev_tests.sh. usage: bash run_r10bev_tests_thor.sh <tree dir (has stack/, taniteval/)> <log dir>
set -u
T="${1:?tree}"; L="${2:?logdir}"; mkdir -p "$L" "$L/tmp"
TRAIN_PY=/home/nvidia/venvs/tanitad-train/bin/python
NAVSIM_PY=/home/nvidia/venvs/navsim-cpu/bin/python
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$L/tmp"
export PYTHONPATH="$T/stack:$T/stack/scripts:$T/taniteval:/home/nvidia/refcv8_audit/pyt"
cd "$T/stack"
run() { py="$1"; log="$2"; shift 2; nice -n 19 "$py" -m pytest -q -p no:cacheprovider --basetemp="$L/pt" "$@" > "$L/$log" 2>&1; echo "$log rc=$?" | tee -a "$L/SUMMARY.txt"; rm -rf "$L/pt"; }
PP="$PYTHONPATH"; export PYTHONPATH="$T/stack"                       # the NAVSIM venv is py3.9: it has its own pytest, the side-folder pytest (needs 3.10+) must NOT shadow it
run $NAVSIM_PY pytest_labels.log tests/test_r10_bevsem_labels.py
export PYTHONPATH="$PP"
run $TRAIN_PY pytest_r10bevsem.log tests/test_r10_bevsem.py
run $TRAIN_PY pytest_r10bevgate.log tests/test_r10_bev_gate.py
run $TRAIN_PY pytest_dvb.log tests/test_declared_vs_built.py
for f in test_nt_x4c test_v6_effective_weights test_refcv8_eval_determinism test_refcv8_warm_start test_refcv8_trainer_pin test_refcv8_init_from \
         test_refcv8_ema_guard test_refcv8_launch_profile test_refcv7_eval_loader test_nt_decide test_launch_gate_refcv8 test_launch_gate_pinned_split test_launch_gate test_map_hires_wiring test_map_only_ft; do
  run $TRAIN_PY "pytest_$f.log" "tests/$f.py"
done
