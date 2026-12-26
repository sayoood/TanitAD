#!/bin/bash
# MM 2026-12-02 ~22:05Z (relaunched read chain cmd 26392). Wakes the MM on: VAGT read CALIB.DONE (sha needs registering) | any *.FAILED / CAL_NULL.STOP | ALL.DONE | driver cmd 26392 gone without ALL.DONE.
alive() { tasklist //FI "PID eq $1" 2>/dev/null | grep -qw "$1"; }
M=/f/vagt_run/read/markers; L=/f/vagt_run/read/READ_CHAIN.log
while true; do
  for f in $M/*.FAILED $M/CAL_NULL.STOP; do [ -e "$f" ] && { echo "EVENT $(basename $f): $(head -c 300 $f)"; tail -3 $L; exit 0; }; done
  [ -f $M/ALL.DONE ] && { echo "EVENT VAGT read ALL.DONE"; tail -3 $L; exit 0; }
  [ -f $M/CALIB.DONE ] && [ ! -f /f/vagt_run/read/CALIB_REGISTERED ] && { echo "EVENT CALIB.DONE: register sha $(cat $M/CALIB.DONE)"; tail -2 $L; exit 0; }
  alive 26392 || [ -f $M/ALL.DONE ] || { echo "EVENT VAGT read driver cmd 26392 gone without ALL.DONE"; tail -3 $L; exit 0; }
  sleep 300
done
