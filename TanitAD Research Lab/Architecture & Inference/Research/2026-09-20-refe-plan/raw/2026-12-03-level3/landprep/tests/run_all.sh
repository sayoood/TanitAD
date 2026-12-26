#!/bin/bash
# whole-file runs on the patched F: export, one at a time, behind cgate.   usage: run_all.sh <tree>
v=$1; P="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"; PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 TMP="F:\l3prep_tmp\tt_$v" TEMP="F:\l3prep_tmp\tt_$v"
cd "/f/l3prep_tmp/$v/$P/refe"; L=/f/l3prep_tmp/logs/all_$v; mkdir -p $L
run() { n=$1; shift; "$PY" -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py 4000 3000 -- "$PY" "$@" > $L/$n.log 2>&1; echo "$n rc $? $(grep -ao 'ZZ[A-Z0-9_]*' $L/$n.log | tail -n 1)" >> $L/SUMMARY.txt; }
for t in test_div_gate test_dose_gate test_field_p7_profile test_rep_gate test_s1zsm_gate test_scorer1p6_gate test_scorerft_profile test_vdac_gate; do run $t $t.py; done
run test_safehead_ds test_safehead_ds.py --fast
run test_launch_gate test_launch_gate.py --static --no-banked
for t in test_l3_gate test_l3 test_l3_resume test_l2_gate test_l2_data; do run $t $t.py --fast; done
echo ALLDONE >> $L/SUMMARY.txt
