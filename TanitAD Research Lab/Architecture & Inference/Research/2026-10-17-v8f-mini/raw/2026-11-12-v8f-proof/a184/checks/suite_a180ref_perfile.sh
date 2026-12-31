#!/usr/bin/env bash
# suite_a184_perfile.sh -- the G-SUITE of suite_a184.sh, one test file at a time, each with its own basetemp deleted (literal path) right after,
# because the single-run basetemp reached 3.6 GB at 12 % with F: at 3.4 GB free. Same files, same comparison with ADD157's list, same re-runs.
set -u
A=/f/TanitAD-scratch/v8proof/a184; T=$A/tree_a180_ref/stack; C=$A/checks
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd $T || exit 2
L=$C/suite_a180ref.log
echo "files: $(ls tests/test_v8f_*.py | wc -l) (per-file run)" > $L
for f in tests/test_v8f_*.py; do
  fr=$(df -k /f | awk 'NR==2{print $4}')
  if [ "$fr" -lt 2500000 ]; then echo "ZZSUITE180REF-STOP F: free ${fr} kB < 2.5 GB before $f" >> $L; exit 3; fi
  echo "== $f" >> $L
  $PY -m pytest -q -p no:cacheprovider -rfE --tb=line "$f" --basetemp F:/TanitAD-scratch/v8proof/a184/pt_gs2 >> $L 2>&1
  echo "rc $? $f" >> $L
  rm -rf "F:/TanitAD-scratch/v8proof/a184/pt_gs2"
done
grep -E "^(FAILED|ERROR) " $L | sed -E 's/^(FAILED|ERROR) //; s/ - .*//; s#^tests/##; s#\.py::#::#' | sort -u > $C/failed_a180ref.txt
sed 's/\r$//' /f/TanitAD-scratch/v8proof/anticopy/ADD157_pre_existing.txt | sed 's#^tests/##; s#\.py::#::#' | sort -u > $C/pre157_norm184.txt
comm -23 $C/failed_a180ref.txt $C/pre157_norm184.txt > $C/only_a180ref.txt
echo "failures $(wc -l < $C/failed_a180ref.txt), not pre-existing $(wc -l < $C/only_a180ref.txt)" >> $L
while read -r id; do
  [ -z "$id" ] && continue
  f=${id%%::*}; t=${id#*::}
  $PY -m pytest -q -p no:cacheprovider --tb=line "tests/$f.py::$t" --basetemp F:/TanitAD-scratch/v8proof/a184/pt_gs2 > $C/one_a180ref.out 2>&1
  r=$?; echo "ALONE rc $r $id" >> $L
  [ $r = 0 ] || tail -5 $C/one_a180ref.out >> $L
  rm -rf "F:/TanitAD-scratch/v8proof/a184/pt_gs2"
done < $C/only_a180ref.txt
echo "ZZSUITE180REF-DONE" >> $L
