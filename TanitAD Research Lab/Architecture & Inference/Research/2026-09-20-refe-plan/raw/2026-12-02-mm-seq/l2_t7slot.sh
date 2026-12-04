#!/bin/bash
# MM 2026-12-04: give the v8 MM's DEEPBANK T7 (T7_s0 then T7_s1, ~75 min) the dev-box GPU slot between Level 2 seed 0 and seed 1 (their option (a)).
# Mechanism: chain B's own brake.  F:/l2_run/inputs/HOLD is created at start; chain B's TR() calls hold() BEFORE its memgate and lock, so seed 1
# (and OOF) wait while HOLD exists.  Seed 0 is already past its hold.  HOLD is removed when ANY of:
#   (1) C:/Users/Admin/lever3/runs/T7_s1/ARM_DONE exists
#   (2) C:/Users/Admin/deepbank/t7_chain.rc is newer than this gate's start file (their chain ended, either way)
#   (3) CAP: 4 h after F:/l2_run/markers/TRAIN_s0red.DONE appeared (Level 2 never waits longer for the slot)
#   (4) chain B ended (CHAIN.DONE or CHAIN.FAILED): nothing left to brake
# Log: mm/seq/l2_window_relay.log, tag T7SLOT.
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:$PATH"
SEQ=/e/Projects/TanitAD-artifacts/mm/seq; LOG=$SEQ/l2_window_relay.log; START=$SEQ/t7slot.start
HOLD=/f/l2_run/inputs/HOLD; BM=/f/l2_run/markers
ARM=/c/Users/Admin/lever3/runs/T7_s1/ARM_DONE; RC=/c/Users/Admin/deepbank/t7_chain.rc
say() { echo "[$(date -u +%FT%TZ)] T7SLOT $*" >> $LOG; }
touch $START
[ -e $HOLD ] && { say "REFUSED: $HOLD already exists (someone else's brake?); not taking it over"; exit 3; }
echo "MM 2026-12-04 T7 slot gate (mm/seq/l2_t7slot.sh) pid $$" > $HOLD
say "start pid $$; HOLD created; waiting for T7_s1 ARM_DONE | t7_chain.rc newer than start | 4 h after TRAIN_s0red.DONE | chain B end"
t0=""; n=0
while :; do
  if [ -f $ARM ]; then why="T7_s1 ARM_DONE present"; break; fi
  if [ -f $RC ] && [ $RC -nt $START ]; then why="t7_chain.rc updated ($(head -c 40 $RC | tr -d '\r\n'))"; break; fi
  if [ -f $BM/CHAIN.DONE ] || [ -f $BM/CHAIN.FAILED ]; then why="chain B ended"; break; fi
  if [ -f $BM/TRAIN_s0red.DONE ]; then
    [ -z "$t0" ] && { t0=$(date +%s); say "TRAIN_s0red.DONE seen: seed 1 is braked; cap at +4 h"; }
    [ $(( $(date +%s) - t0 )) -ge 14400 ] && { why="CAP 4 h after TRAIN_s0red.DONE"; break; }
  fi
  n=$((n+1)); [ $((n % 60)) -eq 0 ] && say "waiting (lock holder: $(cat C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock 2>/dev/null | cut -c1-70))"
  sleep 30
done
grep -q "T7 slot gate" $HOLD 2>/dev/null && rm -f /f/l2_run/inputs/HOLD && say "HOLD removed: $why"
say "EVENT t7slot done"
