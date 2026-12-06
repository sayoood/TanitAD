#!/usr/bin/env bash
# watch_acfam.sh : waits for the acfam driver (drive_acfam.sh) to ship, finish its box-2 queue, stop, or die. Prints one EVENT line and exits.
O=/f/TanitAD-scratch/v8proof/anticopy/b2fam/drive_acfam.out
shipped=0
while :; do
  last=$(tail -n 1 "$O")
  if [ $shipped = 0 ] && grep -q "shipped " "$O"; then echo "EVENT ACFAM_SHIPPING $(grep -c 'shipped ' "$O")"; shipped=1; exit 0; fi
  case "$last" in
    *ZZACFAM-STOP*) echo "EVENT ACFAM_STOP $last"; exit 0 ;;
    *queue-end*|*ZZACFAM-DONE*|*acfam_q:*end*) echo "EVENT ACFAM_DONE $last"; exit 0 ;;
  esac
  # the driver's Windows PID (bash.exe running drive_acfam.sh), read 2026-12-06T00:35Z
  tasklist //FI "PID eq 78580" //NH 2>/dev/null | grep -q "bash.exe" || { echo "EVENT ACFAM_DEAD $last"; exit 0; }
  sleep 300
done
