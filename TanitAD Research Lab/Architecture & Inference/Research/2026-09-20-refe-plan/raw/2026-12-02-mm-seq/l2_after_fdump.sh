#!/bin/bash
# MM 2026-12-02 ~19:55Z. GPU order after the forecast heads: the FORECAST DUMP first, then Level 2 training.
# Why: the forecast chain's CHAIN.DONE releases two GPU users at once, l2_train_chain.sh (training) and post_fcst.sh (the forecast dump, whose
# read J_F is the card-named path to 94.55 if D7 is SHORT). Rule 5 of the programme: the lever with the largest measured effect first.
# The ceiling is MEASURED (AMENDMENT_D7: a0m -> d0m +1.476 agg32 / +1.592 prog); Level 2 has no navtest ceiling yet.
# How: F:/l2_run/inputs/HOLD (l2_train_chain.sh `hold`, called right before training, l.57/143/171; the early CPU mint is not braked)
# is written NOW, so there is no race at CHAIN.DONE. It is removed when ANY of these holds:
#   F:/vagt_forecast_run/markers/FDUMP_ALL.DONE | any F:/vagt_forecast_run/markers/*.FAILED | any F:/vagt_fcst_run/markers/*.FAILED (no dump will come)
#   | a post_fcst result stop (F:/vagt_forecast_run/post/markers/{POST_FCST.FAILED,*.STOP}) | the post_fcst driver (cmd 29472, relaunched 22:36Z; first run cmd 68220) gone without FDUMP_ALL.DONE.
# Log: mm/seq/l2_after_fdump.log (UTC).
LOG=/e/Projects/TanitAD-artifacts/mm/seq/l2_after_fdump.log
H=/f/l2_run/inputs/HOLD
FM=/f/vagt_forecast_run/markers
PM=/f/vagt_forecast_run/post/markers
CM=/f/vagt_fcst_run/markers
DRV=29472
say() { echo "[$(date -u +%FT%TZ)] L2HOLD $*" >> $LOG; }
alive() { tasklist //FI "PID eq $1" 2>/dev/null | grep -qw "$1"; }
anyf() { ls $1 > /dev/null 2>&1; }
printf 'mm/seq/l2_after_fdump.sh pid %s %s: Level 2 training waits for the forecast dump (FDUMP_ALL.DONE)\n' "$$" "$(date -u +%FT%TZ)" > $H
say "start pid $$; HOLD written ($(head -c 60 $H))"
n=0
while :; do
  [ -f $FM/FDUMP_ALL.DONE ] && { say "FDUMP_ALL.DONE"; break; }
  anyf "$FM/*.FAILED" && { say "forecast dump FAILED: $(ls $FM/*.FAILED | tr '\n' ' ')"; break; }
  anyf "$CM/*.FAILED" && { say "forecast chain FAILED: $(ls $CM/*.FAILED | tr '\n' ' ')"; break; }
  anyf "$PM/POST_FCST.FAILED" && { say "post_fcst FAILED"; break; }
  anyf "$PM/*.STOP" && { say "post_fcst stop: $(ls $PM/*.STOP | tr '\n' ' ')"; break; }
  alive $DRV || { say "post_fcst driver cmd $DRV gone without FDUMP_ALL.DONE"; break; }
  n=$((n+1)); [ $((n % 30)) -eq 0 ] && say "waiting; HOLD kept"
  sleep 120
done
rm -f /f/l2_run/inputs/HOLD
say "HOLD removed; Level 2 training may take the GPU"
