#!/bin/bash
# MM 2026-12-02 ~22:12Z. Restores the intended GPU order: the VAGT dump before Level 2's pre (CTRL-REPRO + PASS-CTRL, GPU, ~10.7 GB commit).
# Why: l2_pre.sh step 1 waits for mm/seq/after_shuf_seq.DONE, and the sequencer wrote it at 21:57:03Z although its step 4 (VAGT dump) had FAILED
# (CTRL-CTX dtype defect, fixed). The VAGT dump now runs under vagt_dump_retry.sh (cmd 36228) and is the critical path to the D7 read; Level 2 training
# is held anyway until the forecast dump (l2_after_fdump.sh), so the pre loses nothing by waiting. l2_pre.sh was stopped by the MM while sleeping in
# its memgate (no step half-done; pid file F:/l2_run/pre.running removed by the MM) and relaunched behind inputs/HOLD_PRE (its own brake, hold()).
# Removes HOLD_PRE when: F:/vagt_run/markers/DUMP_ALL.DONE | the retry driver cmd 36228 gone without it (the dump is not progressing, the GPU is free).
# Log: mm/seq/l2pre_after_dumps.log (UTC).
LOG=/e/Projects/TanitAD-artifacts/mm/seq/l2pre_after_dumps.log
say() { echo "[$(date -u +%FT%TZ)] L2PRE $*" >> $LOG; }
alive() { tasklist //FI "PID eq $1" 2>/dev/null | grep -qw "$1"; }
say "start pid $$; HOLD_PRE: $(head -c 80 /f/l2_run/inputs/HOLD_PRE 2>/dev/null)"
n=0
while :; do
  [ -f /f/vagt_run/markers/DUMP_ALL.DONE ] && { say "VAGT DUMP_ALL.DONE"; break; }
  alive 36228 || { say "VAGT retry driver cmd 36228 gone without DUMP_ALL.DONE: $(tail -1 /e/Projects/TanitAD-artifacts/mm/seq/vagt_dump_retry.log | cut -c1-200)"; break; }
  n=$((n+1)); [ $((n % 30)) -eq 0 ] && say "waiting; HOLD_PRE kept"
  sleep 120
done
rm -f /f/l2_run/inputs/HOLD_PRE
say "HOLD_PRE removed; the L2 pre may take the GPU"
