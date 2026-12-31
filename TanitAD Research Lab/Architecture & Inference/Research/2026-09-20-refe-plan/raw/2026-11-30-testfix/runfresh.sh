#!/bin/bash
cd /e/Projects/TanitAD-artifacts/testfix
unset S1_READ_V1
for t in test_vdac_stage0_forward test_s1z_preflight test_s1zsm_preflight test_carve_feed; do
  R=/c/Users/Admin/testfix_exp/fresh; mkdir -p $R/tmp/$t; W=$(cygpath -w $R/tmp/$t)
  ( cd $R/PK/refe && env -u MSYS_NO_PATHCONV CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 TMP="$W" TEMP="$W" TMPDIR="$W" timeout 1500 C:/Users/Admin/venvs/tanitad/Scripts/python.exe $t.py < /dev/null > patch_logs_$t.tmp 2>&1; echo "rc=$?" >> patch_logs_$t.tmp )
  tail -n 60 $R/PK/refe/patch_logs_$t.tmp > /e/Projects/TanitAD-artifacts/testfix/patch_logs/$t.txt
done
echo ALLDONE > /e/Projects/TanitAD-artifacts/testfix/patch_logs/DONE
