#!/bin/bash
# MM 2026-12-03 ~19:55Z. REPLACES l2_window_relay.sh (stopped by explicit PID). The v8proof fork (local_d1b9de00) asked at ~19:50Z that
# V8PROOF_TRAIN_WINDOW_DONE be touched only when the window is really over, INCLUDING the navtest block (ADD174 waits on it).
# Sequence, all after the window driver (l2_window_driver.sh, WMI cmd 67548) logs 'EVENT window driver done' (chain B + its diagnostics over):
#   - chain B has no CHAIN.DONE (failed / absent): no navtest is possible -> touch WINDOW_DONE.
#   - else launch the navtest read chain (level2/navtest/run_l2_navtest.cmd; it gates on cv_select_s0 itself, PREREG_LEVEL2 sec 4.1/4.2) and wait:
#       NULL_CV.DONE        -> touch (navtest never opened, no GPU used)
#       SEAM.DONE           -> touch (the GPU stage is over; ARMS / SCORE / READ are CPU, memgated at 6,000 MB, and run on)
#       CHAIN.FAILED        -> touch (no further GPU use by Level 2; the MM decides about a re-run)
#       its cmd gone with none of these -> do NOT touch (a detached seam may still hold the GPU): log, exit 2, the MM decides.
#   - the driver dies WITHOUT its done line -> do NOT touch, exit 2 (as before).
# Log: mm/seq/l2_window_relay.log (UTC), lines tagged RELAY2.
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
SEQ=/e/Projects/TanitAD-artifacts/mm/seq; LOG=$SEQ/l2_window_relay.log; DL=$SEQ/l2_window_driver.log
BM=/f/l2_run/markers; NM=/f/l2_run/navtest/markers
say() { echo "[$(date -u +%FT%TZ)] RELAY2 $*" >> $LOG; }
alive() { powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter 'ProcessId=$1') { exit 0 } else { exit 1 }" > /dev/null 2>&1; }
hand_back() { touch $SEQ/V8PROOF_TRAIN_WINDOW_DONE && say "V8PROOF_TRAIN_WINDOW_DONE touched ($1)"; say "EVENT relay2 done"; exit 0; }
say "start pid $$; waiting for 'EVENT window driver done' in $DL"
until grep -q 'EVENT window driver done' $DL 2>/dev/null; do
  alive 67548 || { sleep 30; grep -q 'EVENT window driver done' $DL 2>/dev/null && break; say "driver cmd 67548 gone WITHOUT 'EVENT window driver done': NOT touching V8PROOF_TRAIN_WINDOW_DONE (MM decides)"; say "EVENT relay2 stopped"; exit 2; }
  sleep 120
done
say "window driver done"
[ -f $BM/CHAIN.DONE ] || hand_back "chain B has no CHAIN.DONE ($(ls $BM 2>/dev/null | grep -E 'CHAIN\.' | tr '\n' ' ')): no navtest read"
[ -f $NM/CHAIN.DONE ] || [ -f $NM/NULL_CV.DONE ] || [ -f $NM/SEAM.DONE ] && hand_back "navtest markers already past the GPU stage"
R=$(CMDFILE='E:\Projects\TanitAD-artifacts\level2\navtest\run_l2_navtest.cmd' powershell -NoProfile -Command - < /e/Projects/TanitAD-artifacts/ttcveto/hist/launch_chain.ps1.txt 2>&1 | tr -d '\r')
say "navtest chain launched: $R"
P=$(echo "$R" | sed -n 's/.*ProcessId=\([0-9][0-9]*\).*/\1/p')
[ -n "$P" ] && [ "$P" != 0 ] || { say "navtest launch gave no pid: NOT touching (MM decides)"; say "EVENT relay2 stopped"; exit 2; }
n=0
while :; do
  [ -f $NM/NULL_CV.DONE ] && hand_back "NULL-CV: L2_s0 not CV-eligible, navtest never opened"
  [ -f $NM/SEAM.DONE ] && hand_back "navtest SEAM.DONE: GPU stage over; CPU stages continue memgated"
  [ -f $NM/CHAIN.FAILED ] && hand_back "navtest CHAIN.FAILED before SEAM.DONE: $(head -c 200 $NM/CHAIN.FAILED)"
  if ! alive $P; then sleep 30
    [ -f $NM/NULL_CV.DONE ] || [ -f $NM/SEAM.DONE ] || [ -f $NM/CHAIN.FAILED ] && continue
    say "navtest cmd $P gone with no NULL_CV/SEAM/FAILED marker: NOT touching (MM decides)"; say "EVENT relay2 stopped"; exit 2
  fi
  n=$((n+1)); [ $((n % 30)) -eq 0 ] && say "waiting on the navtest chain (cmd $P): markers $(ls $NM 2>/dev/null | tr '\n' ' ')"
  sleep 120
done
