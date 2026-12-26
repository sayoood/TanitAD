#!/usr/bin/env bash
# suite_a184.sh -- G-SUITE of the v8f test files on tree_a184 (dev box CPU, OMP 2), compared with ADD157's pre-existing list; each failure outside the list is re-run alone. Own temp: a184/pt_gsuite (deleted by the caller).
set -u
A=/f/TanitAD-scratch/v8proof/a184; T=$A/tree_a184/stack; C=$A/checks
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd $T || exit 2
echo "files: $(ls tests/test_v8f_*.py | wc -l)" > $C/suite_a184.log
$PY -m pytest -q -p no:cacheprovider -rfE --tb=line tests/test_v8f_*.py --continue-on-collection-errors --basetemp F:/TanitAD-scratch/v8proof/a184/pt_gsuite >> $C/suite_a184.log 2>&1
echo "rc $?" >> $C/suite_a184.log
grep -E "^(FAILED|ERROR) " $C/suite_a184.log | sed -E 's/^(FAILED|ERROR) //; s/ - .*//; s#^tests/##; s#\.py::#::#' | sort -u > $C/failed_a184.txt
sed 's/\r$//' /f/TanitAD-scratch/v8proof/anticopy/ADD157_pre_existing.txt | sed 's#^tests/##; s#\.py::#::#' | sort -u > $C/pre157_norm184.txt
comm -23 $C/failed_a184.txt $C/pre157_norm184.txt > $C/only_a184.txt
echo "failures $(wc -l < $C/failed_a184.txt), not pre-existing $(wc -l < $C/only_a184.txt)" >> $C/suite_a184.log
while read -r id; do
  [ -z "$id" ] && continue
  f=${id%%::*}; t=${id#*::}
  $PY -m pytest -q -p no:cacheprovider --tb=line "tests/$f.py::$t" --basetemp F:/TanitAD-scratch/v8proof/a184/pt_gsuite_one > $C/one_a184.out 2>&1
  r=$?; echo "ALONE rc $r $id" >> $C/suite_a184.log
  [ $r = 0 ] || tail -5 $C/one_a184.out >> $C/suite_a184.log
done < $C/only_a184.txt
echo "ZZSUITE184-DONE" >> $C/suite_a184.log
