#!/bin/bash
# watch_smoke.sh -- polls the ADD176 smoke on the pod every 5 min; prints ONE line and exits:
#   EVENT SMOKE_DONE | EVENT SMOKE_STOP | DEAD
# DEAD = three polls in a row with no marker and no add176_smoke.py / add176_run.py process, or 30 min of failed ssh. The pod address stays in pssh.sh (not here).
P=/f/TanitAD-scratch/v8proof/pod/pssh.sh
S=/workspace/v8proof/add176/smoke
nodata=0; sshfail=0; t_fail=0
while true; do
  out=$(bash $P "if [ -f $S/SMOKE_DONE.txt ]; then echo MARK_DONE; elif [ -f $S/SMOKE_STOP.txt ]; then echo MARK_STOP; elif ps -eo args | grep -q '[a]dd176_smoke.py'; then echo ALIVE; else echo NOPROC; fi" 2>/dev/null)
  rc=$?
  if [ $rc -ne 0 ] || [ -z "$out" ]; then
    sshfail=$((sshfail+1)); [ $sshfail -ge 6 ] && { echo DEAD; exit 0; }
  else
    sshfail=0
    case "$out" in
      MARK_DONE) echo "EVENT SMOKE_DONE"; exit 0;;
      MARK_STOP) echo "EVENT SMOKE_STOP"; exit 0;;
      ALIVE) nodata=0;;
      NOPROC) nodata=$((nodata+1)); [ $nodata -ge 3 ] && { echo DEAD; exit 0; };;
    esac
  fi
  sleep 300
done
