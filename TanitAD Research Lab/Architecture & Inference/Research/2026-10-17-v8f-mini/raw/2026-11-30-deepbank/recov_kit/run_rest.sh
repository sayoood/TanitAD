#!/bin/bash
cd /f/TanitAD-scratch/rollhist/recov
for t in "$@"; do
  echo "== $t"
  bash run_pytest.sh $t tests/test_$t.py
done
echo FINISHED
