#!/usr/bin/env bash
# MM 2026-11-30: after frz_test.sh. Apply the closure-test edits (vagt_test_edits.py) to the PAT export and re-run the 9 edited tests
# plus test_hnscreen_chain.py (its PAT failure was PROBLEM N: the shared dev-box lock changed mid-suite, ENS -> l3_D9K_s1 handoff at 02:52Z). CPU only.
set -u
W=/e/Projects/TanitAD-artifacts/mm/land/vagtlg
V=/e/Projects/TanitAD-artifacts/vagt
PKR="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
ST=$W/RERUN_STATE.txt
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
export TMP='E:\Projects\TanitAD-artifacts\vagt\tmp\frz_pytmp' TEMP='E:\Projects\TanitAD-artifacts\vagt\tmp\frz_pytmp'
mkdir -p $W/logs_rerun
: > $ST
D="$V/tmp/frz_pat/$PKR/refe"
$PY E:/Projects/TanitAD-artifacts/mm/land/vagtlg/vagt_test_edits.py "E:/Projects/TanitAD-artifacts/vagt/tmp/frz_pat/$PKR/refe" >> $ST 2>&1 || { echo "EDITS_FAIL" >> $ST; date -u +%FT%TZ > $W/RERUN_DONE; exit 2; }
for f in test_div_gate.py test_dose_gate.py test_field_p7_profile.py test_rep_gate.py test_s1zsm_gate.py test_scorer1p6_gate.py test_scorerft_profile.py test_vdac_gate.py test_safehead_ds.py test_hnscreen_chain.py; do
  t0=$(date +%s)
  (cd "$D" && timeout 1800 $PY "$f" > $W/logs_rerun/$f.log 2>&1)
  rc=$?
  echo "pat-edited $f rc=$rc $(( $(date +%s) - t0 ))s $(tail -1 $W/logs_rerun/$f.log | tr -d '\r' | cut -c1-140)" >> $ST
done
date -u +%FT%TZ > $W/RERUN_DONE
