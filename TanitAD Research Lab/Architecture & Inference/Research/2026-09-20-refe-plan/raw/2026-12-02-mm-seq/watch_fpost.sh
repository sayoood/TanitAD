#!/bin/bash
# MM 2026-12-02 ~20:00Z. Wakes the MM on the forecast post driver: CALIBF.DONE without CALIB_F_REGISTERED (register the sha: mm/reg/register_calib.py prepare|finish fcst)
#   | any *.STOP (a result) | POST_FCST.FAILED | POST_FCST.DONE | driver cmd 68220 gone | Level 2 hold driver cmd 66340 gone while HOLD exists.
alive() { tasklist //FI "PID eq $1" 2>/dev/null | grep -qw "$1"; }
M=/f/vagt_forecast_run/post/markers; L=/f/vagt_forecast_run/post/POST_FCST.log
while true; do
  [ -f $M/CALIBF.DONE ] && [ ! -f /f/vagt_forecast_run/CALIB_F_REGISTERED ] && { echo "EVENT FPOST CALIBF.DONE: register $(cat /f/vagt_forecast_run/read/CALIB_F.sha256 2>/dev/null | cut -c1-64)"; tail -3 $L; exit 0; }
  ls $M/*.STOP > /dev/null 2>&1 && { echo "EVENT FPOST stop: $(ls $M/*.STOP | tr '\n' ' ')"; tail -3 $L; exit 0; }
  [ -f $M/POST_FCST.FAILED ] && { echo "EVENT FPOST FAILED: $(head -c 300 $M/POST_FCST.FAILED)"; tail -3 $L; exit 0; }
  [ -f $M/POST_FCST.DONE ] && { echo "EVENT FPOST DONE"; tail -3 $L; exit 0; }
  alive 68220 || { echo "EVENT FPOST driver cmd 68220 gone"; tail -3 $L; exit 0; }
  [ -f /f/l2_run/inputs/HOLD ] && ! alive 66340 && { echo "EVENT L2 HOLD present but its driver cmd 66340 is gone"; exit 0; }
  sleep 300
done
