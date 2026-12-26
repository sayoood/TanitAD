#!/bin/bash
# package_v3 (R10-BEV dose controller): run_r10bev_tests_thor.sh + test_r10_bev_dose_ctl + every K2DC / dose / grad-share test file. usage: bash run_k2dc_tests_thor.sh <tree dir (has stack/, taniteval/)> <log dir>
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
run $TRAIN_PY pytest_r10bevdose.log tests/test_r10_bev_dose_ctl.py
run $TRAIN_PY pytest_dvb.log tests/test_declared_vs_built.py
for f in test_nt_x4c test_v6_effective_weights test_refcv8_eval_determinism test_refcv8_warm_start test_refcv8_trainer_pin test_refcv8_init_from \
         test_refcv8_ema_guard test_refcv8_launch_profile test_refcv7_eval_loader test_nt_decide test_launch_gate_refcv8 test_launch_gate_pinned_split test_launch_gate test_map_hires_wiring test_map_only_ft \
         test_map_dose_ctl test_k2dc_replay_builds_controller test_launch_gate_k2dc_final_gate test_launch_gate_sharealarm_a test_r9_e3_make_argv test_r9_fam1_levers \
         test_r9_l2sp_grad_provider test_r9e2_k2dc02_argv test_r9e2_k2dc02cl_argv test_r9e2_kit_k2dc02cl test_r9e2_kit_k2dc02nh test_r9e2_kit_k2dc02s1 \
         test_grad_share_layer2 test_refcv8_grad_share test_refcv8_grad_share_at test_refcv8_grad_share_fp32 test_refcv8_grad_share_keep test_grad_reach_census; do
  run $TRAIN_PY "pytest_$f.log" "tests/$f.py"
done
