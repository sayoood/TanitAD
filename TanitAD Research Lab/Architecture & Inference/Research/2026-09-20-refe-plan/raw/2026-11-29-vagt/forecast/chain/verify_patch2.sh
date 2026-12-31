#!/bin/bash
# full-output run of test_launch_gate --static --no-banked, then the G-SUITE form of the three HF test files (driverl-eval python + the pyt_drl side folder), on the patched export
set -u
V="${1:-C:/Users/Admin/fcstchain_verify}"; S=E:/Projects/TanitAD-artifacts
PK="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
R="$V/tip/$PK/refe"; cd "$R" || exit 9
export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 TMP="$V/tmp" TEMP="$V/tmp" TMPDIR="$V/tmp"
run() { while :; do out=$(C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I $S/mm/commitlog/cgate.py 7000 7200 -- "$@" 2>&1); rc=$?; [ $rc -eq 75 ] || break; sleep 60; done; echo "$out"; echo "RC=$rc"; }
echo "##### test_launch_gate --static --no-banked (tanitad venv)"
PYTHONPATH="$(cygpath -w "$R")" run C:/Users/Admin/venvs/tanitad/Scripts/python.exe test_launch_gate.py --static --no-banked | tail -25
for t in test_forecast_head test_forecast_train test_zg_forecast; do
  echo "##### G-SUITE form: driverl-eval -m pytest tests/$t.py (PYTHONPATH pyt_drl)"
  PYTHONPATH='C:\Users\Admin\pyt_drl' run C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -m pytest -q -p no:cacheprovider "$(cygpath -w "$R/tests/$t.py")" | tail -4
done
