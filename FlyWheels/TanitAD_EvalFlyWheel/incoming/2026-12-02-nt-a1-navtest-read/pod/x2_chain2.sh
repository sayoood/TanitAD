#!/bin/bash
# x2_chain2.sh -- dev box, MM 2026-12-03: X2/X3 on B_POD from SELECTION.json to the end of the X2 navtest scoring, unattended.
#  1. wait for mm/x2pod/SELECTION.json (sel_chain bgl72hnn5) -> chosen_step
#  2. wait until pod_sel's RAW rolls are over (ZZWROLLED_raw12478_R8_LEGAL_s1, or pod_sel ended) and PRIORITY_refcv9 is gone
#     (never two refcv9 GPU holders: each removes the shared priority file on exit)
#  3. pod_ctrl.sh <chosen> under pod_gpu_stage.sh -> ZZCTRL_ALL_PASS
#  4. wait for transfer group S4 DONE -> pod_nt.sh --dry <chosen> must end would_refuse=0
#  5. pod_navtest_pipe.sh <chosen> (pod_nt, then pod_x3 overlapping pod_nt's scoring) -> ZZNT_ALL_DONE -> exit 0 (X3 continues on the pod)
# exit 0 = X2 navtest rolled + scored | 2 = selection failed | 3 = transfer ATTN | 4 = pod refusal / FAIL / died | 5 = timeout
set -u
W=E:/Projects/TanitAD-artifacts/mm/x2pod
ST=C:/Users/Admin/qland/pod_b_pod/XFER_STATUS.txt
SELLOG=$W/sel_chain.log
KEY="$HOME/.ssh/tanitad_pod"
POD="ssh -n -o ConnectTimeout=20 -i $KEY -p 22056 root@69.30.85.198"
PK=/workspace/r8ns/x2x3kit
X23=/workspace/r8ns/nt/x2x3
LOG=$W/x2_chain2.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
deadline=$(( $(date +%s) + 24*3600 ))
tmo() { [ "$(date +%s)" -gt "$deadline" ] && { say "TIMEOUT at: $1"; exit 5; }; return 0; }

say "1. wait for SELECTION.json"
while :; do
  [ -s "$W/SELECTION.json" ] && break
  if grep -qE "x2_read select rc=[1-9]|K0_POD is not PASS|POD REFUSAL|DIED|PULL FAILED|TIMEOUT|mk_a1_md5 refused" "$SELLOG" 2>/dev/null; then say "selection chain failed"; tail -n 3 "$SELLOG" >> "$LOG"; exit 2; fi
  tmo selection; sleep 120
done
CH=$(grep -oE '"chosen_step": *[0-9]+' "$W/SELECTION.json" | head -1 | grep -oE '[0-9]+$')
case "$CH" in 1560|3120|6239|9359|12478) ;; *) say "SELECTION.json has no registered chosen_step ('$CH')"; exit 2;; esac
say "chosen_step=$CH"

say "2. wait for the end of pod_sel's RAW rolls and no PRIORITY_refcv9"
while :; do
  t=$($POD "grep -q ZZWROLLED_raw12478_R8_LEGAL_s1 $X23/pod_sel.out && echo RAWDONE; grep -q ZZREFUSE $X23/pod_sel.out && echo SELREFUSE; kill -0 \$(cat $X23/pod_sel.pid) 2>/dev/null && echo SELALIVE; [ -e /workspace/locks/PRIORITY_refcv9 ] && echo PRION; echo OK" 2>/dev/null | tr -d '\r')
  if echo "$t" | grep -q OK; then
    if { echo "$t" | grep -q RAWDONE || ! echo "$t" | grep -q SELALIVE; } && ! echo "$t" | grep -q PRION; then break; fi
  fi
  tmo raw_rolls; sleep 180
done
echo "$t" | grep -q SELREFUSE && say "NOTE: pod_sel refused during RAW (RAW is reported beside, never chosen; controls go on)"
say "3. launch pod_ctrl $CH under pod_gpu_stage"
$POD "cd $X23; nohup setsid bash $PK/pod_gpu_stage.sh pod_ctrl bash $PK/pod_ctrl.sh $CH > pod_ctrl.out 2>&1 < /dev/null & echo \$! > pod_ctrl.pid; sleep 2; cat pod_ctrl.pid" >> "$LOG" 2>&1
while :; do
  sleep 180; tmo controls
  t=$($POD "grep -E 'ZZCTRL_ALL_PASS|ZZCTRL_FAIL|ZZREFUSE' $X23/pod_ctrl.out | tail -n 3; kill -0 \$(cat $X23/pod_ctrl.pid) 2>/dev/null && echo ALIVE_YES || echo ALIVE_NO" 2>/dev/null | tr -d '\r')
  [ -n "$t" ] || continue
  if echo "$t" | grep -q "ZZCTRL_ALL_PASS"; then break; fi
  if echo "$t" | grep -q "ZZCTRL_FAIL\|ZZREFUSE"; then say "CONTROLS FAIL/REFUSE"; echo "$t" >> "$LOG"; exit 4; fi
  if echo "$t" | grep -q "ALIVE_NO"; then say "pod_ctrl ended without ZZCTRL_ALL_PASS"; echo "$t" >> "$LOG"; exit 4; fi
done
say "ZZCTRL_ALL_PASS"

say "4. wait for S4 DONE"
while :; do
  grep -qE "GROUP S4 .* DONE" "$ST" 2>/dev/null && break
  if grep -q "ATTN" "$ST" 2>/dev/null; then say "XFER ATTN"; cat "$ST" >> "$LOG"; exit 3; fi
  tmo s4; sleep 300
done
d=$($POD "cd $X23; bash $PK/pod_nt.sh --dry $CH 2>&1 | grep -E 'WOULD_REFUSE|ZZDRY_END'" 2>/dev/null | tr -d '\r')
echo "$d" >> "$LOG"
echo "$d" | grep -q "ZZDRY_END would_refuse=0" || { say "pod_nt --dry is not clean"; exit 4; }

say "5. launch pod_navtest_pipe $CH"
$POD "cd $X23; nohup setsid bash $PK/pod_navtest_pipe.sh $CH > pod_pipe.out 2>&1 < /dev/null & echo \$! > pod_pipe.pid; sleep 2; cat pod_pipe.pid" >> "$LOG" 2>&1
while :; do
  sleep 300; tmo navtest
  t=$($POD "grep -E 'ZZNT_ALL_DONE|ZZFAIL|ZZREFUSE' $X23/pod_nt.out 2>/dev/null | tail -n 3; grep -E 'ZZREFUSE' $X23/pod_pipe.out | tail -n 2; kill -0 \$(cat $X23/pod_pipe.pid) 2>/dev/null && echo ALIVE_YES || echo ALIVE_NO" 2>/dev/null | tr -d '\r')
  [ -n "$t" ] || continue
  if echo "$t" | grep -q "ZZNT_ALL_DONE"; then break; fi
  if echo "$t" | grep -q "ZZFAIL\|ZZREFUSE"; then say "NAVTEST FAIL/REFUSE"; echo "$t" >> "$LOG"; exit 4; fi
  if echo "$t" | grep -q "ALIVE_NO"; then say "pipe ended without ZZNT_ALL_DONE"; echo "$t" >> "$LOG"; exit 4; fi
done
say "ZZNT_ALL_DONE (X2 rolled + scored on B_POD); X3 continues in pod_pipe"
exit 0
