#!/bin/bash
# fanhead_wait.sh -- dev box, MM 2026-12-03: wake the MM when gatek_chain.sh (E-GATE-K) ends on the pod.
# exit 0 = ZZGKCHAIN_END rc=0 | 4 = chain ended non-zero / ZZFAIL / ZZREFUSE / timeout marker | 5 = this watcher's own 10 h timeout
set -u
POD="ssh -n -o ConnectTimeout=20 -i $HOME/.ssh/tanitad_pod -p 22056 root@69.30.85.198"
X23=/workspace/r8ns/nt/x2x3
LOG=E:/Projects/TanitAD-artifacts/mm/x2pod/gatek_wait.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
deadline=$(( $(date +%s) + 10*3600 ))
say "waiting for ZZGKCHAIN_END"
while :; do
  sleep 300; [ "$(date +%s)" -gt "$deadline" ] && { say TIMEOUT; exit 5; }
  t=$($POD "grep -E 'ZZGKCHAIN_END|ZZGKCHAIN_TIMEOUT' $X23/gatek_chain.out | tail -n 1; grep -E 'ZZFAIL|ZZREFUSE' $X23/pod_gatek.out 2>/dev/null | tail -n 2; echo OK" 2>/dev/null | tr -d '\r')
  echo "$t" | grep -q OK || continue
  if echo "$t" | grep -q "ZZFAIL\|ZZREFUSE\|ZZGKCHAIN_TIMEOUT"; then say "GATEK FAIL/REFUSE"; echo "$t" >> "$LOG"; exit 4; fi
  if echo "$t" | grep -q "ZZGKCHAIN_END rc=0"; then say "GATEK DONE"; echo "$t" >> "$LOG"; exit 0; fi
  if echo "$t" | grep -q "ZZGKCHAIN_END"; then say "GATEK chain ended non-zero"; echo "$t" >> "$LOG"; exit 4; fi
done
