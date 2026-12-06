#!/usr/bin/env bash
# watch_acfam2.sh : watches the relaunched acfam driver (log on C:, msys pid 3759613, started 2026-12-06T05:35Z). Prints one EVENT line and exits.
O=C:/Users/Admin/v8proof_reads/fam/drive_acfam2.out
P=3759613
while :; do
  if grep -q "SHIP-SHA-MISMATCH\|ship failed\|box2 D: free" "$O"; then echo "EVENT ACFAM_SHIPFAIL $(grep -m3 'SHIP-SHA-MISMATCH\|ship failed\|box2 D: free' "$O" | tr '\n' '|')"; exit 0; fi
  if grep -q "acfam_q:" "$O"; then echo "EVENT ACFAM_QUEUE $(grep 'acfam_q:' "$O" | tail -1)"; exit 0; fi
  last=$(tail -n 1 "$O")
  case "$last" in *ZZACFAM-STOP*|*ZZACFAM-DONE*) echo "EVENT ACFAM_END $last"; exit 0 ;; esac
  kill -0 $P 2>/dev/null || { echo "EVENT ACFAM_DEAD $last"; exit 0; }
  sleep 120
done
