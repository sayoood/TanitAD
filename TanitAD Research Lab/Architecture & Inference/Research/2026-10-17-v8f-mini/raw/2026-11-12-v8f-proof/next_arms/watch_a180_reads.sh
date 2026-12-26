#!/usr/bin/env bash
# watch_a180_reads.sh : polls the two ADD180 read jobs (A3/A4 driver, box-2 families) every 5 min; pids from next_arms/a180_reads.pids (written by run_a180_reads.sh).
# Prints one EVENT line and exits when a job fails/stops/dies, or when both are done (EVENT A180READS_STOP / A180READS_DEAD / A180READS_ALLDONE). Run it as a background task so a model turn wakes on the event only. NOT run by the build agent.
R=C:/Users/Admin/v8proof_reads_a180
B=F:/TanitAD-scratch/v8proof/anticopy/b2fam/drive_a180.out
PF=F:/TanitAD-scratch/v8proof/next_arms/a180_reads.pids
pid() { grep "^$1=" "$PF" 2>/dev/null | cut -d= -f2; }
alive() { powershell -NoProfile -Command "if (Get-Process -Id $1 -ErrorAction SilentlyContinue) {'Y'} else {'N'}" 2>/dev/null | tr -d '\r'; }
while :; do
  a=N; f=N
  [ -e "$R/A180_READS_DONE.txt" ] && a=Y
  grep -q "ZZA180-DONE" "$B" 2>/dev/null && f=Y
  if [ -e "$R/STOP.txt" ]; then echo "EVENT A180READS_STOP reads: $(tail -n 1 $R/STOP.txt | cut -c1-200)"; exit 0; fi
  s=$(grep -o "ZZA180-STOP.*" "$B" 2>/dev/null | tail -n 1)
  [ -n "$s" ] && { echo "EVENT A180READS_STOP families: ${s:0:200}"; exit 0; }
  p1=$(pid reads); p3=$(pid fam)
  [ -n "$p1" ] && [ $a = N ] && [ "$(alive $p1)" = N ] && { echo "EVENT A180READS_DEAD reads driver"; exit 0; }
  [ -n "$p3" ] && [ $f = N ] && [ "$(alive $p3)" = N ] && { echo "EVENT A180READS_DEAD families"; exit 0; }
  [ $a$f = YY ] && { echo "EVENT A180READS_ALLDONE"; exit 0; }
  sleep 300
done
