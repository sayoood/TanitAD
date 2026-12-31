#!/usr/bin/env bash
# after_drive_headconst.sh -- waits for drive_headconst.sh's last line (DONE or STOP marker), then runs reads_headconst.sh on DONE. Script polling, no model turns.
CH=/f/TanitAD-scratch/v8proof/rhacc10k/chain
while :; do
  last=$(tail -n 1 "$CH/drive_headconst.out" 2>/dev/null)
  case "$last" in ZZDRIVE-DONE*) break ;; ZZDRIVE-STOP*) echo "DRIVER ENDED: $last"; exit 2 ;; esac
  sleep 120
done
echo "DRIVER ENDED: $last"
bash "$CH/reads_headconst.sh" > "$CH/reads_headconst.out" 2>&1
tail -n 8 "$CH/reads_headconst.out"
