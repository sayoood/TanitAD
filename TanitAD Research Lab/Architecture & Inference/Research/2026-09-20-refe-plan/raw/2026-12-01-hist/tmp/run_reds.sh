#!/bin/bash
cd E:/Projects/TanitAD-artifacts/ttcveto/hist
for m in align drop noshuf id1 id2 ref c; do
  ./tmp/run_smoke.sh E:/Projects/TanitAD-artifacts/ttcveto/hist/smoke/red_$m 60 $m > smoke/red_$m.log 2>&1
  echo "$m rc=$?" >> smoke/reds.status
done
echo ALLDONE >> smoke/reds.status
