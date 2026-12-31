#!/bin/bash
# verify mintable_hf.patch on a fresh export of 53750965 (this agent ran it 2026-12-02).  usage: bash verify_patch.sh <verify dir holding tip/ and tmp/>
set -u
V="${1:-C:/Users/Admin/fcstchain_verify}"
S=E:/Projects/TanitAD-artifacts
PK="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
R="$V/tip/$PK/refe"; cd "$R" || exit 9
export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$(cygpath -w "$R")" TMP="$V/tmp" TEMP="$V/tmp" TMPDIR="$V/tmp"
for f in tests/test_vagt_gate_forecast tests/test_forecast_train tests/test_forecast_head tests/test_zg_forecast test_launch_gate; do
  args=""; run="-m pytest -q -p no:cacheprovider"; [ $f = test_launch_gate ] && { args="--static --no-banked"; run=""; }
  while :; do
    out=$(C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I $S/mm/commitlog/cgate.py 7000 7200 -- $PY $run $f.py $args 2>&1); rc=$?
    [ $rc -eq 75 ] || break; echo "== $f rc 75 (cgate not run), waiting"; sleep 60
  done
  echo "== $f rc=$rc :: $(echo "$out" | grep -v '^cgate' | tail -3 | tr '\n' '|' | cut -c1-300)"
done
