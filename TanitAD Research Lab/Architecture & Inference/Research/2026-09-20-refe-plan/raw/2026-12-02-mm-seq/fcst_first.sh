#!/bin/bash
# MM 2026-12-02 ~19:10Z. FORECAST-FIRST ordering rule, COMMITTED BEFORE any D7 or forecast-head number exists.
# Why: the PI go (2026-12-01) for the 3 forecast heads reads "Go, after D7 dumps". The MM had queued them behind all three CPU
# harness confirms (VDAC -> D7 -> VAGT, ~10-14 h with the GPU idle on the path to 94.55). The D7 card names the forecast as the
# next arm if D7 is SHORT, and the ceilings (MEASURED, AMENDMENT_D7) put a0m -> d0m at +1.476 (agg32) / +1.592 (prog).
# Commit is the binding constraint (memory dump-memgate-stalls-on-commit): a training arm (memgate 13,860 MB) and a family-chain
# harness (cgate 5,500 MB) cannot co-run, so ONE of them must go first. The rule picks by the D7 point estimate:
#   WAIT  F:/vagt_run/joint/markers/JREAD.DONE (READ_JOINT.json)  |  D7.FAILED first -> exit 3, no action (the MM decides)
#   RULE  goal_status.reached == false (C1 + J point < 94.55) -> FORECAST-FIRST
#         goal_status.reached == true                          -> HARNESS-FIRST: no change (confirming a win is the critical path)
#   FORECAST-FIRST
#     1 write mm/commitlog/CGATE_BRAKE "5000": every cgate with floor >= 5000 MB waits (family-chain harness runs, 5.5 GB reads);
#       reads/seams/selq/confirm at 3500 MB still run. The forecast and Level 2 chains use their own memgates, not cgate.
#     2 F:/vagt_fcst_run/inputs/SKIP_D7_WAIT   3 remove F:/vagt_fcst_run/inputs/HOLD (post_vagt's brake; its own rm at its end is then a no-op)
#     4 wait: forecast CHAIN.DONE | any forecast *.FAILED | wrapper cmd 52704 gone without CHAIN.DONE -> remove CGATE_BRAKE (harnesses resume)
# Nothing here changes a bar, an arm, a seed or a read; it only orders approved runs.
# Log: mm/seq/fcst_first.log (UTC).  Decision record: mm/seq/FCST_FIRST.decision.json.  Exit 0 done, 3 D7 failed, 4 READ_JOINT unreadable.
S=/e/Projects/TanitAD-artifacts/mm/seq
LOG=$S/fcst_first.log
DEC=$S/FCST_FIRST.decision.json
BRAKE=/e/Projects/TanitAD-artifacts/mm/commitlog/CGATE_BRAKE
JM=/f/vagt_run/joint/markers
RJ=F:/vagt_run/joint/final/read/READ_JOINT.json
FIN=/f/vagt_fcst_run/inputs
FM=/f/vagt_fcst_run/markers
PYE=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
WRAP=52704
say() { echo "[$(date -u +%FT%TZ)] FF $*" >> $LOG; }
alive() { tasklist //FI "PID eq $1" 2>/dev/null | grep -qw "$1"; }
say "start pid $$; waiting for $JM/JREAD.DONE (or D7.FAILED)"
while :; do
  [ -f $JM/JREAD.DONE ] && break
  [ -f $JM/D7.FAILED ] && { say "D7.FAILED before READ_JOINT: no action (MM decides)"; echo '{"decision":"NONE","why":"D7.FAILED before READ_JOINT"}' > $DEC; exit 3; }
  sleep 120
done
OUT=$("$PYE" -I -c "import json,sys; d=json.load(open(sys.argv[1],encoding='utf-8')); g=d['goal_status']; print('%s %.4f %.4f' % (bool(g['reached']), float(g['c1_plus_J']), float(g['goal'])))" "$RJ" 2>&1)
rc=$?
if [ $rc -ne 0 ]; then say "READ_JOINT unreadable: $OUT"; echo '{"decision":"NONE","why":"READ_JOINT unreadable"}' > $DEC; exit 4; fi
set -- $OUT; REACHED=$1; CJ=$2; GOAL=$3
if [ "$REACHED" = True ]; then
  say "HARNESS-FIRST: C1 + J point = $CJ >= goal $GOAL. No change: the D7 confirm harness is the critical path."
  printf '{"decision":"HARNESS-FIRST","c1_plus_J":%s,"goal":%s,"utc":"%s"}\n' "$CJ" "$GOAL" "$(date -u +%FT%TZ)" > $DEC
  exit 0
fi
say "FORECAST-FIRST: C1 + J point = $CJ < goal $GOAL"
printf '{"decision":"FORECAST-FIRST","c1_plus_J":%s,"goal":%s,"utc":"%s"}\n' "$CJ" "$GOAL" "$(date -u +%FT%TZ)" > $DEC
printf '5000 fcst_first.sh pid %s %s: family-chain harness runs wait while the forecast heads train\n' "$$" "$(date -u +%FT%TZ)" > $BRAKE
say "1 CGATE_BRAKE written ($(head -c 80 $BRAKE))"
date -u +%FT%TZ > $FIN/SKIP_D7_WAIT; say "2 SKIP_D7_WAIT written"
if [ -f $FIN/HOLD ]; then say "3 removing HOLD ($(head -c 80 $FIN/HOLD))"; rm -f /f/vagt_fcst_run/inputs/HOLD; else say "3 no HOLD present"; fi
n=0
while :; do
  [ -f $FM/CHAIN.DONE ] && { say "4 forecast CHAIN.DONE"; break; }
  ls $FM/*.FAILED > /dev/null 2>&1 && { say "4 forecast FAILED: $(ls $FM/*.FAILED | tr '\n' ' ')"; break; }
  alive $WRAP || { say "4 wrapper cmd $WRAP gone without CHAIN.DONE"; break; }
  n=$((n+1)); [ $((n % 30)) -eq 0 ] && say "waiting for the forecast chain; brake held"
  sleep 120
done
rm -f /e/Projects/TanitAD-artifacts/mm/commitlog/CGATE_BRAKE
say "CGATE_BRAKE removed; harness runs resume. done"
exit 0
