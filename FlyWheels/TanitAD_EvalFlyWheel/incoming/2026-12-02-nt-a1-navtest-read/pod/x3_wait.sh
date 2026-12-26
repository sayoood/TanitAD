#!/bin/bash
# x3_wait.sh -- dev box, MM 2026-12-03: wake the MM when X3 (pod_x3.sh inside pod_navtest_pipe.sh) ends.
# exit 0 = ZZX3_ALL_DONE | 4 = ZZFAIL / ZZREFUSE / pipe ended without it | 5 = timeout (10 h)
set -u
POD="ssh -n -o ConnectTimeout=20 -i $HOME/.ssh/tanitad_pod -p 22056 root@69.30.85.198"
X23=/workspace/r8ns/nt/x2x3
LOG=E:/Projects/TanitAD-artifacts/mm/x2pod/x3_wait.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
deadline=$(( $(date +%s) + 10*3600 ))
say "waiting for ZZX3_ALL_DONE"
while :; do
  sleep 300; [ "$(date +%s)" -gt "$deadline" ] && { say TIMEOUT; exit 5; }
  t=$($POD "grep -E 'ZZX3_ALL_DONE|ZZFAIL|ZZREFUSE' $X23/pod_x3.out | tail -n 2; grep -E 'ZZPIPE_END|ZZPIPE_X3_RC' $X23/pod_pipe.out | tail -n 2; echo OK" 2>/dev/null | tr -d '\r')
  echo "$t" | grep -q OK || continue
  if echo "$t" | grep -q ZZX3_ALL_DONE; then say "X3 DONE"; echo "$t" >> "$LOG"; exit 0; fi
  if echo "$t" | grep -q "ZZFAIL\|ZZREFUSE"; then say "X3 FAIL/REFUSE"; echo "$t" >> "$LOG"; exit 4; fi
  if echo "$t" | grep -q ZZPIPE_END; then say "pipe ended without ZZX3_ALL_DONE"; echo "$t" >> "$LOG"; exit 4; fi
done
