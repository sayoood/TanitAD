#!/bin/bash
# watch_all.sh: ends (and so wakes me) at the next event of the running work on the Thor, or at trouble, or when nothing moves. Only looks.
T=tanitad-thor; H=F:/TanitAD-scratch/mm_1229/home; EV='ZZNEWPLANS_(FAIL|DONE)|ZZMORE_(FAIL|RECIPE|READY|PASS|AGAIN|TRAINED|DONE)|ZZEVERY_(FAIL|DONE)|ZZSWITCH_(FAIL|DONE)|ZZEARLY_(FAIL|six|DONE)'
look() { timeout 60 ssh -o ConnectTimeout=20 $T 'cd /home/nvidia/hact; cat open/new_plans_cpu.out open/new_plans_gpu.out chain_more.out chain_every.out more/switch.out every/early_judge.out | grep -E "'"$EV"'" | cut -c1-600; echo ==
g=$(grep -c ZZNEWPLANS_GPU_DONE open/new_plans_gpu.out); c=$(grep -c ZZNEWPLANS_DONE open/new_plans_cpu.out); m=$(grep -cE "ZZMORE_(DONE|FAIL)" chain_more.out); e=$(grep -cE "ZZEVERY_(DONE|FAIL)" chain_every.out)
[ $g = 1 ] || pgrep -f "^bash open/new_plans.sh gpu" > /dev/null || echo "TROUBLE plan maker gone"; [ $c != 0 ] || pgrep -f "^bash open/new_plans_lanes.sh cpu" > /dev/null || echo "TROUBLE scoring lanes gone"
[ $m != 0 ] || pgrep -f "^bash more/chain_more.sh" > /dev/null || echo "TROUBLE chain_more gone"; [ $e != 0 ] || pgrep -f "^bash every/chain_every.sh" > /dev/null || echo "TROUBLE chain_every gone"
d=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9); [ $d -lt 5 ] && echo "TROUBLE disk $d GB"; a=$(free -g | awk "/Mem/ {print \$7}"); [ $a -lt 4 ] && echo "TROUBLE memory $a GB"
now=$(date +%s); age() { echo $(( now - $(stat -c %Y "$@" 2>/dev/null | sort -n | tail -1) )); }
[ $c != 0 ] || { x=$(age open/new_plans_cpu.out open/new_plans_gpu.out open/keep open/new/g*/*.out open/new/g*/*.npz open/new/g*/s/* open/new/g*/mc.work/*.out open/keep/*.pics.bin open/keep/PART_*); [ $x -gt 2700 ] && echo "TROUBLE preparation has not moved for $((x/60)) min"; }
# a reading writes its file only at its end: what its picture readers have read so far says whether it moves
q=0; for p in $(pgrep -f "scripts/hact2_(read|free).py look"); do q=$((q+$(awk "/rchar/ {print \$2}" /proc/$p/io 2>/dev/null || echo 0))); done; [ "$q" = "$(cat every/moved.txt 2>/dev/null)" ] || echo $q > every/moved.txt
[ $e != 0 ] || { x=$(age every/moved.txt work2/log/look_Uf0.log work2/free/look/* work2/infer/* work2/free/judge_Uf0*/* work2/free/judge_Uf0*/s_*/* chain_every.out work2/*Uf0*); [ $x -gt 1500 ] && echo "TROUBLE reading has not moved for $((x/60)) min"; }
f=$(ls -t runs2/N[pu]0/train.log 2>/dev/null | head -1); [ -n "$f" ] && grep -q ZZMORE_PASS chain_more.out && [ $m = 0 ] && ! grep -q ZZMORE_TRAINED chain_more.out && { x=$(age $f runs2/N[pu]0/metrics.jsonl); [ $x -gt 4500 ] && echo "TROUBLE training has not moved for $((x/60)) min"; }; echo ZZLOOKED' </dev/null; }
n0=""; bad=0; while :; do s=$(look); if ! grep -q ZZLOOKED <<< "$s"; then bad=$((bad+1)); [ $bad -ge 10 ] && { echo "TROUBLE Thor not reached for 30 min"; exit; }; sleep 180; continue; fi; bad=0
  ev=$(sed '/^==$/,$d' <<< "$s"); n=$(grep -c . <<< "$ev"); [ -z "$n0" ] && { n0=$n; ev0=$ev; }
  [ $n -gt $n0 ] && { grep -vxFf <(printf "%s\n" "$ev0") <<< "$ev"; exit; }; grep TROUBLE <<< "$s" && exit
  grep -hE "ZZFEED_FAIL|ZZALLPICS_(FAIL|END)" $H/feed_pics.out $H/all_pics.out 2>/dev/null | grep -vFf $H/seen.txt && exit
  a=$(( $(date +%s) - $(stat -c %Y $H/feed_pics.out) )); f=$(tail -n 8 $H/feed_pics.out | grep -c FULL); [ $f -ge 8 ] && { echo "TROUBLE no room for the pictures for 25 min"; exit; }
  sleep 120; done
