#!/bin/bash
P="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"; PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 TMP="F:\l3prep_tmp\tt_patched" TEMP="F:\l3prep_tmp\tt_patched"
cd "/f/l3prep_tmp/patched/$P/refe"; L=/f/l3prep_tmp/logs/all_patched
"$PY" -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py 4000 3000 -- "$PY" test_l3.py --fast > $L/test_l3_rerun.log 2>&1
echo "test_l3_rerun rc $? $(grep -ao 'ZZ[A-Z0-9_]*' $L/test_l3_rerun.log | tail -n 1)"
