#!/usr/bin/env bash
# suite_tail180.sh -- run the v8f test files the tree_a180 suite never reached (it crashed rc 139 at test 1897, before
# test_v8f_oacc.py), then list failures absent from ADD157's pre-existing list (anticopy/ADD157_pre_existing.txt).
# Each such failure is re-run alone; one that passes alone is reported as load-flaky. CPU only.
set -u
T=/f/TanitAD-scratch/v8proof/actcons180/tree_a180/stack; C=/f/TanitAD-scratch/v8proof/actcons180/checks
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
cd $T || exit 2
FILES=$(ls tests/test_v8f_*.py | awk '$0 >= "tests/test_v8f_oacc.py"')
echo "files: $(echo $FILES | wc -w)" > $C/suite_tail180.log
$PY -m pytest -q -p no:cacheprovider -rfE --tb=line $FILES --continue-on-collection-errors --basetemp C:/Users/Admin/pyt180_tail >> $C/suite_tail180.log 2>&1
echo "rc $?" >> $C/suite_tail180.log
grep -E "^(FAILED|ERROR) " $C/suite_tail180.log | sed -E 's/^(FAILED|ERROR) //; s/ - .*//; s#^tests/##; s#\.py::#::#' | sort -u > $C/tail_failed180.txt
sed 's/\r$//' /f/TanitAD-scratch/v8proof/anticopy/ADD157_pre_existing.txt | sed 's#^tests/##; s#\.py::#::#' | sort -u > $C/pre157_norm.txt
comm -23 $C/tail_failed180.txt $C/pre157_norm.txt > $C/tail_only180.txt
echo "tail failures $(wc -l < $C/tail_failed180.txt), not pre-existing $(wc -l < $C/tail_only180.txt)" >> $C/suite_tail180.log
while read -r id; do
  [ -z "$id" ] && continue
  f=${id%%::*}; t=${id#*::}
  $PY -m pytest -q -p no:cacheprovider --tb=line "tests/$f.py::$t" --basetemp C:/Users/Admin/pyt180_one > $C/one180.out 2>&1
  r=$?; echo "ALONE rc $r $id" >> $C/suite_tail180.log
  [ $r = 0 ] || tail -5 $C/one180.out >> $C/suite_tail180.log
done < $C/tail_only180.txt
rm -rf C:/Users/Admin/pyt180_tail C:/Users/Admin/pyt180_one
echo "ZZTAIL180-DONE" >> $C/suite_tail180.log
