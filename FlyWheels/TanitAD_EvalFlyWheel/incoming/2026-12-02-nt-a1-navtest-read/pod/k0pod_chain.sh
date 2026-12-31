#!/bin/bash
# k0pod_chain.sh -- dev box, MM 2026-12-02. Waits for transfer groups S1 + S2A + S3 DONE (XFER_STATUS.txt from watch_xfer.sh), launches
# /workspace/r8ns/x2x3kit/pod_k0.sh on the pod (K0-POD, ADDENDUM2 P4), waits for its end marker, pulls A0's two sample score CSVs +
# counts.json + provenance, runs k0pod_check.py.
# exit 0 = K0_POD PASS | 2 = K0_POD FAIL or no ruling | 3 = transfer ATTN | 4 = pod refusal / pod_k0 died | 5 = timeout | 6 = pull failed
set -u
W=E:/Projects/TanitAD-artifacts/mm/x2pod
ST=C:/Users/Admin/qland/pod_b_pod/XFER_STATUS.txt
KEY="$HOME/.ssh/tanitad_pod"
POD="ssh -n -o ConnectTimeout=20 -i $KEY -p 22056 root@69.30.85.198"
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
X23=/workspace/r8ns/nt/x2x3
LOG=$W/k0pod_chain.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
deadline=$(( $(date +%s) + 9*3600 ))

say "wait for S1 S2A S3 DONE"
while :; do
  n=$(grep -E "GROUP (S1|S2A|S3) .* DONE" "$ST" 2>/dev/null | wc -l | tr -d ' ')
  [ "${n:-0}" -ge 3 ] && break
  if grep -q "ATTN" "$ST" 2>/dev/null; then say "XFER ATTN"; cat "$ST" >> "$LOG"; exit 3; fi
  [ "$(date +%s)" -gt "$deadline" ] && { say "TIMEOUT waiting for transfers"; exit 5; }
  sleep 120
done
say "S1 S2A S3 DONE; launching pod_k0.sh (theta_DEC md5 + input presence are asserted inside it)"
$POD "mkdir -p $X23; cd $X23; nohup setsid bash /workspace/r8ns/x2x3kit/pod_k0.sh > pod_k0.out 2>&1 < /dev/null & echo \$! > pod_k0.pid; sleep 2; cat pod_k0.pid" >> "$LOG" 2>&1

while :; do
  sleep 120
  [ "$(date +%s)" -gt "$deadline" ] && { say "TIMEOUT waiting for pod_k0"; exit 5; }
  t=$($POD "tail -n 8 $X23/pod_k0.out; if kill -0 \$(cat $X23/pod_k0.pid) 2>/dev/null; then echo ALIVE_YES; else echo ALIVE_NO; fi" 2>/dev/null | tr -d '\r')
  [ -n "$t" ] || continue
  if echo "$t" | grep -q "ZZK0POD_DONE"; then break; fi
  if echo "$t" | grep -q "ZZREFUSE\|ZZSCOREFAIL"; then say "POD REFUSAL"; echo "$t" >> "$LOG"; exit 4; fi
  if echo "$t" | grep -q "ALIVE_NO"; then say "pod_k0 DIED without an end marker"; echo "$t" >> "$LOG"; exit 4; fi
  [ "$(date +%s)" -gt "$deadline" ] && { say "TIMEOUT waiting for pod_k0"; exit 5; }
done
say "pod_k0 DONE; pulling"
O=$W/pod_a0; mkdir -p "$O"
SCP="scp -q -o ConnectTimeout=20 -i $KEY -P 22056"
for a in R8_LEGAL R8_LEGAL_s1; do
  d=$X23/sample/scores/r8sel_a0pod_$a
  timeout 300 $SCP root@69.30.85.198:$d/r8sel_a0pod_$a.csv root@69.30.85.198:$d/r8sel_a0pod_$a.counts.json "$O/" || { say "PULL FAILED $a"; exit 6; }
  timeout 300 $SCP root@69.30.85.198:$X23/sample/a0pod/bridge/seam_$a.manifest.json "$O/" || say "manifest pull failed $a (provenance only)"
done
timeout 300 $SCP root@69.30.85.198:$X23/pod_k0.out root@69.30.85.198:$X23/sample/a0pod/cuda_controls.json "$O/" || say "provenance pull failed"
"$PY" "$W/k0pod_check.py" "$W/thor_a0" "$O" --out "$W/K0_POD.json" > "$W/k0pod_check.out" 2>&1
rc=$?
say "k0pod_check rc=$rc $(grep -o '"K0_POD": "[A-Z_a-z]*"' "$W/K0_POD.json" 2>/dev/null)"
[ $rc = 0 ] && exit 0 || exit 2
