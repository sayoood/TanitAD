#!/bin/bash
# fanhead_chain.sh -- pod, MM 2026-12-03: run E-NS-HEAD (pod_fanhead.sh) AFTER X3 ends, holding PRIORITY_refcv9 only around its GPU rolls.
#   nohup setsid bash /workspace/r8ns/x2x3kit/fanhead/fanhead_chain.sh > /home/nvidia/r8ns/nt/x2x3/fanhead_chain.out 2>&1 < /dev/null &
# Markers: ZZFHCHAIN_X3_ENDED | ZZFHCHAIN_LAUNCHED | ZZFHCHAIN_GPU_RELEASED | ZZFHCHAIN_END rc=<n> | ZZFHCHAIN_TIMEOUT
set -u
X23=/home/nvidia/r8ns/nt/x2x3; SD=$X23/nt_stage; PRI=/workspace/locks/PRIORITY_refcv9; FHK=/workspace/r8ns/x2x3kit/fanhead
echo "fanhead_chain start $(date -u +%FT%TZ)"
ok=0
for i in $(seq 1 480); do                       # <= 8 h
  if grep -q 'ZZX3_ALL_DONE' $X23/pod_x3.out 2>/dev/null; then ok=1; break; fi
  pp=$(cat $X23/pod_pipe.pid 2>/dev/null); if [ -n "$pp" ] && ! kill -0 "$pp" 2>/dev/null; then ok=2; break; fi
  sleep 60
done
[ $ok = 0 ] && { echo "ZZFHCHAIN_TIMEOUT $(date -u +%FT%TZ)"; exit 5; }
echo "ZZFHCHAIN_X3_ENDED how=$ok $(date -u +%FT%TZ)"
echo "refcv9 E-NS-HEAD A1 fan-dump rolls (SMOKE 2x20 + FULL 2x2,089 tokens, ~0.5-1 h GPU) since $(date -u +%FT%TZ)" > $PRI
trap 'rm -f /workspace/locks/PRIORITY_refcv9' EXIT
for i in $(seq 1 90); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && break; sleep 20; done
echo "chain: GPU free check done after $i polls $(date -u +%FT%TZ)"
cd $X23
bash $FHK/pod_fanhead.sh > $X23/pod_fanhead.out 2>&1 < /dev/null &
FH=$!
echo "ZZFHCHAIN_LAUNCHED pid=$FH $(date -u +%FT%TZ)"
rel=0
while kill -0 $FH 2>/dev/null; do
  sleep 30
  if [ $rel = 0 ] && [ -e $SD/pod_fanhead.rolls.done ]; then rm -f $PRI; rel=1; echo "ZZFHCHAIN_GPU_RELEASED $(date -u +%FT%TZ)"; fi
done
wait $FH; rc=$?
echo "ZZFHCHAIN_END rc=$rc $(date -u +%FT%TZ)"
