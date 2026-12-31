#!/bin/bash
cd E:/Projects/TanitAD-artifacts/ttcveto/hist
for m in ref noshuf drop align id1 id2 c; do
  ./tmp/run_an.sh E:/Projects/TanitAD-artifacts/ttcveto/hist/smoke/red_$m E:/Projects/TanitAD-artifacts/ttcveto/hist/smoke/an_red_$m > smoke/an_red_$m.log 2>&1
  echo "$m rc=$?" >> smoke/red_an.status
done
echo ALLDONE >> smoke/red_an.status
