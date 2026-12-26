#!/bin/bash
# Gated MAP-5 test run. Usage: bash run_tests_gated.sh   (from anywhere). Writes C:/Users/Admin/maskfix_work/tests.log with an RC= line.
# Gate: free commit >= 10 GB (re-check every 2 min, 16 tries = 30 min), then: clean git-archive exports at the tip (unpatched + patched
# + mutated), the 4 test files on patched and unpatched, and the mutation check (mask lines deleted -> the map5 tests must go RED).
W=C:/Users/Admin/maskfix_work; T=e0a76f8831c97d3bcb8db41ffc828d72662f0e37; PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
free(){ powershell.exe -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB" | tr -d '\r' | tr ',' '.'; }
ok=0
for i in $(seq 1 16); do f=$(free); echo "free commit GB: $f ($(date +%T))" >> $W/tests.log
  if awk "BEGIN{exit !($f>=10)}"; then ok=1; break; fi; sleep 120; done
[ $ok = 1 ] || { echo "RC=GATE_NEVER_OPENED" >> $W/tests.log; exit 2; }
rm -rf "$W/tree"; mkdir -p "$W/tree/unpatched" "$W/tree/patched" "$W/tree/mutated"
for v in unpatched patched mutated; do (cd C:/Users/Admin/tanitad-push && git archive $T stack taniteval | tar -x -C "$W/tree/$v"); done
for v in patched mutated; do
  cp "$W/package/stack/tanitad/eval/map_planes.py" "$W/tree/$v/stack/tanitad/eval/map_planes.py"
  cp "$W/package/stack/tests/test_map_planes.py" "$W/tree/$v/stack/tests/test_map_planes.py"; done
# MUTATION: delete the two mask statements (the prob loop and the code.masked_fill) from the mutated copy
$PY -c "
import re,io
p='$W/tree/mutated/stack/tanitad/eval/map_planes.py'
s=open(p,encoding='utf-8',newline='').read()
n=s.count('prob[c] = prob[c].masked_fill(un, 0.0)')+s.count('code = code.masked_fill(un, 0)')
assert n==2,n
s=s.replace('        if c != \"drv\":\n            prob[c] = prob[c].masked_fill(un, 0.0)\n','        pass\n').replace('    code = code.masked_fill(un, 0)\n','')
open(p,'w',encoding='utf-8',newline='').write(s)"
export CUDA_VISIBLE_DEVICES=-1
FILES="stack/tests/test_map_planes.py stack/tests/test_r9_e1_eval_mapprim.py stack/tests/test_r9_map_near20.py stack/tests/test_text_encoding_is_explicit.py"
for v in patched unpatched; do
  cd "$W/tree/$v"; export PYTHONPATH="$(cygpath -w $PWD/stack);$(cygpath -w $PWD/taniteval)"
  echo "== $v ==" >> $W/tests.log
  $PY -m pytest -q -p no:cacheprovider --basetemp="$W/bt_$v" $FILES > "$W/pytest_$v.txt" 2>&1; echo "RC_$v=$?" >> $W/tests.log; tail -15 "$W/pytest_$v.txt" >> $W/tests.log
done
cd "$W/tree/mutated"; export PYTHONPATH="$(cygpath -w $PWD/stack);$(cygpath -w $PWD/taniteval)"
echo "== mutated (mask deleted; map5 tests EXPECTED RED, RC!=0) ==" >> $W/tests.log
$PY -m pytest -q -p no:cacheprovider --basetemp="$W/bt_mutated" stack/tests/test_map_planes.py -k map5 > "$W/pytest_mutated.txt" 2>&1; echo "RC_mutated=$?" >> $W/tests.log; tail -15 "$W/pytest_mutated.txt" >> $W/tests.log
echo "RC=done" >> $W/tests.log
