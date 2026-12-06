#!/usr/bin/env bash
# watch_axc1d_reads.sh : polls the three AXC1D read jobs (A3/A4 driver, head-read, box-2 families) every 5 min; pids from next_arms/axc1d_reads.pids (written by run_axc1d_reads.sh).
# Prints one EVENT line and exits when any job fails/stops/dies, or when all three (and the beside ctx-3 head read) are done. Pattern of watch_axc1_reads.sh. Run it as a background task so a model turn wakes on the event only.
R=C:/Users/Admin/v8proof_reads
H=F:/TanitAD-scratch/v8proof/next_arms/headread
B=F:/TanitAD-scratch/v8proof/anticopy/b2fam/drive_axc1d.out
PF=F:/TanitAD-scratch/v8proof/next_arms/axc1d_reads.pids
pid() { grep "^$1=" "$PF" 2>/dev/null | cut -d= -f2; }
alive() { powershell -NoProfile -Command "if (Get-Process -Id $1 -ErrorAction SilentlyContinue) {'Y'} else {'N'}" 2>/dev/null | tr -d '\r'; }
while :; do
  a=N; h=N; c=N; f=N
  [ -e "$R/AXC1D_READS_DONE.txt" ] && a=Y
  [ -e "$H/HEADREAD_AXC1D.done" ] && h=Y
  [ -e "$H/HEADREAD_AXC1D_CTX3.done" ] && c=Y
  grep -q "ZZAXC1D-DONE" "$B" 2>/dev/null && f=Y
  if [ -e "$R/STOP.txt" ] && grep -q AXC1D "$R/STOP.txt"; then echo "EVENT AXC1DREADS_STOP reads: $(grep AXC1D $R/STOP.txt | tail -n 1 | cut -c1-200)"; exit 0; fi
  [ -e "$H/HEADREAD_AXC1D.STOP" ] && { echo "EVENT AXC1DREADS_STOP headread: $(head -c 200 $H/HEADREAD_AXC1D.STOP)"; exit 0; }
  [ -e "$H/HEADREAD_AXC1D_CTX3.STOP" ] && { echo "EVENT AXC1DREADS_STOP headread ctx3 (beside): $(head -c 200 $H/HEADREAD_AXC1D_CTX3.STOP)"; exit 0; }
  s=$(grep -o "ZZAXC1D-STOP.*" "$B" 2>/dev/null | tail -n 1)
  [ -n "$s" ] && { echo "EVENT AXC1DREADS_STOP families: ${s:0:200}"; exit 0; }
  p1=$(pid reads); p2=$(pid headread); p3=$(pid fam)
  [ -n "$p1" ] && [ $a = N ] && [ "$(alive $p1)" = N ] && { echo "EVENT AXC1DREADS_DEAD reads driver"; exit 0; }
  [ -n "$p2" ] && [ $h$c != YY ] && [ "$(alive $p2)" = N ] && { echo "EVENT AXC1DREADS_DEAD headread"; exit 0; }
  [ -n "$p3" ] && [ $f = N ] && [ "$(alive $p3)" = N ] && { echo "EVENT AXC1DREADS_DEAD families"; exit 0; }
  [ $a$h$c$f = YYYY ] && { echo "EVENT AXC1DREADS_ALLDONE"; exit 0; }
  sleep 300
done
