#!/usr/bin/env bash
# watch_a181_reads.sh : polls the two ADD181 read jobs (A3/A4 driver, box-2 families) every 5 min; pids from next_arms/a181_reads.pids (written by run_a181_reads.sh).
# Prints one EVENT line and exits when a job fails/stops/dies, or when both are done (EVENT A181READS_STOP / A181READS_DEAD / A181READS_ALLDONE). Run it as a background task so a model turn wakes on the event only. NOT run by the build agent.
R=C:/Users/Admin/v8proof_reads_a181
B=F:/TanitAD-scratch/v8proof/anticopy/b2fam/drive_a181.out
PF=F:/TanitAD-scratch/v8proof/next_arms/a181_reads.pids
pid() { grep "^$1=" "$PF" 2>/dev/null | cut -d= -f2; }
alive() { powershell -NoProfile -Command "if (Get-Process -Id $1 -ErrorAction SilentlyContinue) {'Y'} else {'N'}" 2>/dev/null | tr -d '\r'; }
while :; do
  a=N; f=N
  [ -e "$R/A181_READS_DONE.txt" ] && a=Y
  grep -q "ZZA181-DONE" "$B" 2>/dev/null && f=Y
  if [ -e "$R/STOP.txt" ]; then echo "EVENT A181READS_STOP reads: $(tail -n 1 $R/STOP.txt | cut -c1-200)"; exit 0; fi
  s=$(grep -o "ZZA181-STOP.*" "$B" 2>/dev/null | tail -n 1)
  [ -n "$s" ] && { echo "EVENT A181READS_STOP families: ${s:0:200}"; exit 0; }
  p1=$(pid reads); p3=$(pid fam)
  [ -n "$p1" ] && [ $a = N ] && [ "$(alive $p1)" = N ] && { echo "EVENT A181READS_DEAD reads driver"; exit 0; }
  [ -n "$p3" ] && [ $f = N ] && [ "$(alive $p3)" = N ] && { echo "EVENT A181READS_DEAD families"; exit 0; }
  [ $a$f = YY ] && { echo "EVENT A181READS_ALLDONE"; exit 0; }
  sleep 300
done
