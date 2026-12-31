#!/bin/bash
# watch_full3.sh -- polls the ADD176 + AM3 FULL stage (driver add176_full3.py) on the pod every 5 min; prints ONE EVENT line and exits on the first of:
#   EVENT BLOCKS <n>/49 ...   a progress milestone: every 10 blocks done (the next multiple of 10 above the count at start)
#   EVENT STOP <why>          full/STOP.txt exists (a STOP rule, a failed control, or the operator stop file)
#   EVENT DONE ...            full/DONE.txt exists (all blocks, 4 runs)
#   EVENT DEAD                the driver is gone with no DONE / STOP marker: 3 polls in a row without an add176_full3.py process, or 30 min of failed ssh
# The pod address stays in pssh.sh (not here). Usage: bash F:/TanitAD-scratch/v8proof/add176/watch_full3.sh
P=/f/TanitAD-scratch/v8proof/pod/pssh.sh
F=/workspace/v8proof/add176/full
REMOTE="if [ -f $F/DONE.txt ]; then echo DONE \$(cat $F/DONE.txt); elif [ -f $F/STOP.txt ]; then echo STOP \$(cat $F/STOP.txt | cut -c1-300); else echo \"RUN \$(ls $F/blocks 2>/dev/null | grep -c done\$) \$(ps -eo args | grep -c '[a]dd176_full3.py') \$(grep -o '\"gpu_s\": [0-9.]*' $F/STATE.json 2>/dev/null | head -1 | cut -d' ' -f2)\"; fi"
n0=-1; nodata=0; sshfail=0
while true; do
  out=$(bash $P "$REMOTE" 2>/dev/null); rc=$?
  if [ $rc -ne 0 ] || [ -z "$out" ]; then
    sshfail=$((sshfail+1)); [ $sshfail -ge 6 ] && { echo "EVENT DEAD (ssh unreachable for 30 min)"; exit 0; }
  else
    sshfail=0
    set -- $out
    case "$1" in
      DONE) echo "EVENT $out"; exit 0;;
      STOP) echo "EVENT $out"; exit 0;;
      RUN)
        n=$2; alive=$3; gpu=$4
        [ $n0 -lt 0 ] && n0=$n
        if [ "$alive" -ge 1 ] 2>/dev/null; then nodata=0; else nodata=$((nodata+1)); [ $nodata -ge 3 ] && { echo "EVENT DEAD (no add176_full3.py process, $n blocks done)"; exit 0; }; fi
        next=$(( (n0/10+1)*10 ))
        if [ "$n" -ge "$next" ]; then echo "EVENT BLOCKS $n/49 done, GPU realised $(awk "BEGIN{printf \"%.2f\", ${gpu:-0}/3600}") h"; exit 0; fi;;
    esac
  fi
  sleep 300
done
