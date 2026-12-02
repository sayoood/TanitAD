#!/bin/bash
# MM 2026-12-02 ~22:25Z. One watcher for the relaunched set (replaces watch_seq3 / watch_vagtread2 / watch_fpost). Wakes the MM on:
#  VAGT: DUMP_CTRLCTX.DONE (unless SEEN_CC=1) | a DUMP_*.FAILED that is not a MemoryError | CHAIN.FAILED | retry driver cmd 61920 gone without DUMP_ALL.DONE
#  VAGT read (cmd 21680): CALIB.DONE without CALIB_REGISTERED | any *.FAILED / CAL_NULL.STOP | ALL.DONE | driver gone
#  VDAC post (via retry driver cmd 44328): POST.DONE | POST.FAILED | driver gone
#  forecast post (cmd 29472): POST_FCST.FAILED | *.STOP | CALIBF.DONE without CALIB_F_REGISTERED | POST_FCST.DONE | driver gone
alive() { tasklist //FI "PID eq $1" 2>/dev/null | grep -qw "$1"; }
VM=/f/vagt_run/markers; RM=/f/vagt_run/read/markers; DM=/f/vdactrk_run/markers; PM=/f/vagt_forecast_run/post/markers
while true; do
  [ "${SEEN_CC:-0}" = 1 ] || { [ -f $VM/DUMP_CTRLCTX.DONE ] && { echo "EVENT VAGT CTRL-CTX PASS: $(grep -a ZZCTRLCTX /f/vagt_run/logs/ctrlctx.log | tail -1 | cut -c1-400)"; exit 0; }; }
  for f in $VM/DUMP_*.FAILED; do [ -f "$f" ] && ! grep -q MemoryError "$f" && { echo "EVENT $f: $(head -c 400 "$f")"; exit 0; }; done
  [ -f $VM/CHAIN.FAILED ] && { echo "EVENT VAGT CHAIN.FAILED"; exit 0; }
  alive 61920 || [ -f $VM/DUMP_ALL.DONE ] || { echo "EVENT VAGT retry driver 61920 gone"; tail -3 /e/Projects/TanitAD-artifacts/mm/seq/vagt_dump_retry.log; exit 0; }
  for f in $RM/*.FAILED $RM/CAL_NULL.STOP; do [ -e "$f" ] && { echo "EVENT read $(basename $f): $(head -c 300 $f)"; exit 0; }; done
  [ -f $RM/CALIB.DONE ] && [ ! -f /f/vagt_run/read/CALIB_REGISTERED ] && { echo "EVENT VAGT CALIB.DONE: register"; exit 0; }
  [ -f $RM/ALL.DONE ] && { echo "EVENT VAGT read ALL.DONE"; exit 0; }
  alive 21680 || [ -f $RM/ALL.DONE ] || { echo "EVENT VAGT read driver 21680 gone"; tail -2 /f/vagt_run/read/READ_CHAIN.log; exit 0; }
  [ -f $DM/POST.FAILED ] && { echo "EVENT VDAC POST.FAILED: $(head -c 300 $DM/POST.FAILED)"; exit 0; }
  [ -f $DM/POST.DONE ] && [ "${SEEN_VP:-0}" != 1 ] && { echo "EVENT VDAC POST.DONE"; tail -3 /f/vdactrk_run/POST.log; exit 0; }
  alive 44328 || [ -f $DM/POST.DONE ] || { echo "EVENT VDAC retry/post driver 44328 gone"; tail -3 /f/vdactrk_run/POST.log; exit 0; }
  for f in $PM/POST_FCST.FAILED $PM/*.STOP; do [ -e "$f" ] && { echo "EVENT fpost $(basename $f): $(head -c 300 $f)"; exit 0; }; done
  [ -f $PM/CALIBF.DONE ] && [ ! -f /f/vagt_forecast_run/CALIB_F_REGISTERED ] && { echo "EVENT CALIBF.DONE: register fcst"; exit 0; }
  [ -f $PM/POST_FCST.DONE ] && { echo "EVENT POST_FCST.DONE"; exit 0; }
  alive 29472 || [ -f $PM/POST_FCST.DONE ] || { echo "EVENT fpost driver 29472 gone"; tail -2 /f/vagt_forecast_run/post/POST_FCST.log; exit 0; }
  sleep 120
done
