#!/bin/bash
# x2_chain3.sh -- dev box, MM 2026-12-03: after the k2 rescore (pod_nt_rescore.sh) -> x2_pull_read.sh pull + read, unattended.
# exit 0 = pulled + read (review X2/ before quoting) | 4 = rescore refused / failed / died | 5 = timeout | 6 = pull failed
set -u
W=E:/Projects/TanitAD-artifacts/mm/x2pod
POD="ssh -n -o ConnectTimeout=20 -i $HOME/.ssh/tanitad_pod -p 22056 root@69.30.85.198"
X23=/workspace/r8ns/nt/x2x3
LOG=$W/x2_chain3.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
deadline=$(( $(date +%s) + 8*3600 ))
say "wait for the rescore (ZZNT_ALL_DONE in pod_nt.out)"
while :; do
  sleep 300; [ "$(date +%s)" -gt "$deadline" ] && { say TIMEOUT; exit 5; }
  t=$($POD "grep -E 'ZZNT_ALL_DONE' $X23/pod_nt.out | tail -n 1; grep -E 'ZZREFUSE|ZZFAIL|nothing to rescore' $X23/pod_nt_rescore.out | tail -n 2; ps -eo args | grep -v grep | grep -c pod_nt_rescore.sh" 2>/dev/null | tr -d '\r')
  [ -n "$t" ] || continue
  if echo "$t" | grep -q "ZZNT_ALL_DONE"; then break; fi
  if echo "$t" | grep -q "ZZREFUSE\|ZZFAIL"; then say "RESCORE REFUSED/FAILED"; echo "$t" >> "$LOG"; exit 4; fi
  if [ "$(echo "$t" | tail -n 1)" = 0 ]; then say "rescore ended without ZZNT_ALL_DONE"; echo "$t" >> "$LOG"; exit 4; fi
done
say "ZZNT_ALL_DONE -> pull"
bash $W/x2_pull_read.sh pull || { say "pull failed"; exit 6; }
mkdir -p $W/navtest/extra
timeout 300 $POD "cd $X23 && tar cf - pod_nt_rescore.out navtest/pool_pod_nt.out navtest/pool_rescore.out navtest/pool_state_pod_nt.json navtest/pool_state_rescore.json" | tar xf - -C $W/navtest/extra || say "extra pull failed (provenance only)"
say "read"
bash $W/x2_pull_read.sh read
say "read done: $(tail -c 300 $W/X2/x2_read.out | tr '\n' ' ')"
exit 0
