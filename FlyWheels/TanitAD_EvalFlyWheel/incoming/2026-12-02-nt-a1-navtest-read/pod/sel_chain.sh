#!/bin/bash
# sel_chain.sh -- dev box, MM 2026-12-02. X2 RUNBOOK steps 3-5 on B_POD, unattended:
# waits for K0_POD.json = PASS (k0pod_chain.sh) and transfer group S2B DONE (A1 + refcv8 checkpoints) -> mk_a1_md5.sh --write (Thor md5 ==
# pod md5 for all 13 .pt, else refuse) -> launches pod_sel.sh on the pod -> waits for ZZSEL_ema_DONE -> pulls the 10 EMA sample score CSVs +
# counts.json -> x2_read.py select -> SELECTION.json.  pod_sel.sh goes on with the RAW snapshots (reported beside) after this chain exits.
# exit 0 = SELECTION.json written | 2 = K0-POD not PASS | 3 = transfer ATTN | 4 = pod refusal / died | 5 = timeout | 6 = pull / select failed
set -u
W=E:/Projects/TanitAD-artifacts/mm/x2pod
ST=C:/Users/Admin/qland/pod_b_pod/XFER_STATUS.txt
KEY="$HOME/.ssh/tanitad_pod"
POD="ssh -n -o ConnectTimeout=20 -i $KEY -p 22056 root@69.30.85.198"
SCP="scp -q -o ConnectTimeout=20 -i $KEY -P 22056"
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
KIT=$W/tree/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read
MK=C:/Users/Admin/qland/landed_hold_x2x3_podrun/code/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read/pod/mk_a1_md5.sh
X23=/workspace/r8ns/nt/x2x3
LOG=$W/sel_chain.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
deadline=$(( $(date +%s) + 14*3600 ))

say "wait for K0_POD PASS and S2B DONE"
while :; do
  if [ -s "$W/K0_POD.json" ]; then
    grep -q '"K0_POD": "PASS"' "$W/K0_POD.json" || { say "K0_POD is not PASS -> no selection on B_POD"; exit 2; }
    grep -qE "GROUP S2B .* DONE" "$ST" 2>/dev/null && break
  fi
  if grep -q "ATTN" "$ST" 2>/dev/null; then say "XFER ATTN"; cat "$ST" >> "$LOG"; exit 3; fi
  [ "$(date +%s)" -gt "$deadline" ] && { say "TIMEOUT waiting for K0 PASS + S2B"; exit 5; }
  sleep 120
done
say "K0_POD PASS + S2B DONE; building a1_md5.txt from Thor/pod md5 pairs"
bash "$MK" --write >> "$LOG" 2>&1
grep -q "ZZA1MD5_WRITTEN" "$LOG" || { say "mk_a1_md5 refused"; exit 4; }
$POD "cd $X23; nohup setsid bash /workspace/r8ns/x2x3kit/pod_sel.sh > pod_sel.out 2>&1 < /dev/null & echo \$! > pod_sel.pid; sleep 2; cat pod_sel.pid" >> "$LOG" 2>&1
say "pod_sel launched"
while :; do
  sleep 180
  [ "$(date +%s)" -gt "$deadline" ] && { say "TIMEOUT waiting for pod_sel EMA"; exit 5; }
  t=$($POD "grep -E 'ZZSEL_ema_DONE|ZZREFUSE|ZZSCOREFAIL' $X23/pod_sel.out | tail -n 3; if kill -0 \$(cat $X23/pod_sel.pid) 2>/dev/null; then echo ALIVE_YES; else echo ALIVE_NO; fi" 2>/dev/null | tr -d '\r')
  [ -n "$t" ] || continue
  if echo "$t" | grep -q "ZZREFUSE\|ZZSCOREFAIL"; then say "POD REFUSAL"; echo "$t" >> "$LOG"; exit 4; fi
  if echo "$t" | grep -q "ZZSEL_ema_DONE"; then break; fi
  if echo "$t" | grep -q "ALIVE_NO"; then say "pod_sel DIED before ZZSEL_ema_DONE"; echo "$t" >> "$LOG"; exit 4; fi
done
say "EMA rolls + scores done; pulling"
O=$W/sample/scores
for s in 1560 3120 6239 9359 12478; do
  for a in R8_LEGAL R8_LEGAL_s1; do
    l=r8sel_ema${s}_$a; mkdir -p "$O/$l"
    timeout 300 $SCP root@69.30.85.198:$X23/sample/scores/$l/$l.csv root@69.30.85.198:$X23/sample/scores/$l/$l.counts.json "$O/$l/" || { say "PULL FAILED $l"; exit 6; }
  done
done
"$PY" "$KIT/code/x2_read.py" select --sample-scores "$W/sample" --out "$W/SELECTION.json" > "$W/select.out" 2>&1
rc=$?
say "x2_read select rc=$rc: $(tail -c 400 "$W/select.out" | tr '\n' ' ')"
[ $rc = 0 ] && exit 0 || exit 6
