#!/bin/bash
# k0pod_rescore_chain.sh -- dev box: launch pod_k0_rescore.sh, wait for its end marker, pull + k0pod_check.py (the tail of k0pod_chain.sh).
# exit 0 = K0_POD PASS | 2 = FAIL / no ruling | 4 = pod refusal / died | 5 = timeout | 6 = pull failed
set -u
W=E:/Projects/TanitAD-artifacts/mm/x2pod
KEY="$HOME/.ssh/tanitad_pod"
POD="ssh -n -o ConnectTimeout=20 -i $KEY -p 22056 root@69.30.85.198"
SCP="scp -q -o ConnectTimeout=20 -i $KEY -P 22056"
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
X23=/workspace/r8ns/nt/x2x3
LOG=$W/k0pod_chain.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
deadline=$(( $(date +%s) + 2*3600 ))
$POD "cd $X23; nohup setsid bash /workspace/r8ns/x2x3kit/pod_k0_rescore.sh > pod_k0_rescore.out 2>&1 < /dev/null & echo \$! > pod_k0_rescore.pid; sleep 2; cat pod_k0_rescore.pid" >> "$LOG" 2>&1
say "rescore launched"
while :; do
  sleep 60
  [ "$(date +%s)" -gt "$deadline" ] && { say "TIMEOUT waiting for the rescore"; exit 5; }
  t=$($POD "tail -n 6 $X23/pod_k0_rescore.out; if kill -0 \$(cat $X23/pod_k0_rescore.pid) 2>/dev/null; then echo ALIVE_YES; else echo ALIVE_NO; fi" 2>/dev/null | tr -d '\r')
  [ -n "$t" ] || continue
  if echo "$t" | grep -q "ZZK0POD_DONE"; then break; fi
  if echo "$t" | grep -q "ZZREFUSE\|ZZSCOREFAIL"; then say "RESCORE REFUSAL"; echo "$t" >> "$LOG"; exit 4; fi
  if echo "$t" | grep -q "ALIVE_NO"; then say "rescore DIED without an end marker"; echo "$t" >> "$LOG"; exit 4; fi
done
say "rescore DONE; pulling"
O=$W/pod_a0; mkdir -p "$O"
for a in R8_LEGAL R8_LEGAL_s1; do
  d=$X23/sample/scores/r8sel_a0pod_$a
  timeout 300 $SCP root@69.30.85.198:$d/r8sel_a0pod_$a.csv root@69.30.85.198:$d/r8sel_a0pod_$a.counts.json "$O/" || { say "PULL FAILED $a"; exit 6; }
  timeout 300 $SCP root@69.30.85.198:$X23/sample/a0pod/bridge/seam_$a.manifest.json "$O/" || say "manifest pull failed $a (provenance only)"
done
timeout 300 $SCP root@69.30.85.198:$X23/pod_k0.out root@69.30.85.198:$X23/pod_k0_rescore.out root@69.30.85.198:$X23/sample/a0pod/cuda_controls.json "$O/" || say "provenance pull failed"
"$PY" "$W/k0pod_check.py" "$W/thor_a0" "$O" --out "$W/K0_POD.json" > "$W/k0pod_check.out" 2>&1
rc=$?
say "k0pod_check rc=$rc $(grep -o '"K0_POD": "[A-Z_a-z]*"' "$W/K0_POD.json" 2>/dev/null)"
[ $rc = 0 ] && exit 0 || exit 2
