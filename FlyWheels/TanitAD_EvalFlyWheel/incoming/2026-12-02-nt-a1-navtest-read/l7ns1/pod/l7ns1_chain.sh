#!/bin/bash
# l7ns1_chain.sh [--dry] -- pod, MM: run L7-NS-1's q dump (pod_l7ns1_q.sh) AFTER E-GATE-K's gate-scale rolls are done and no foreign GPU compute app is running, holding
# PRIORITY_refcv9 only around the GPU rolls.  Race-safe both ways (memory pod-priority-file-exit-trap-race), same pattern as gatek_chain.sh:
#   * starts only when $SD/pod_gatek.roll_4.done exists (E-GATE-K's last GPU roll) AND the previous holder's PRIORITY file is gone (gatek_chain releases it itself),
#   * writes a unique token into the file and its own trap removes the file ONLY if the token is still there.
#   nohup setsid bash /workspace/r8ns/x2x3kit/l7ns1/l7ns1_chain.sh > /home/nvidia/r8ns/nt/x2x3/l7ns1_chain.out 2>&1 < /dev/null &
# Markers: ZZL7CHAIN_PREV_ENDED | ZZL7CHAIN_LAUNCHED | ZZL7CHAIN_GPU_RELEASED | ZZL7CHAIN_END rc=<n> | ZZL7CHAIN_TIMEOUT | ZZL7CHAIN_GPU_BUSY
set -u
DRY=0; [ "${1:-}" = "--dry" ] && DRY=1
X23=/home/nvidia/r8ns/nt/x2x3; SD=$X23/nt_stage; PRI=/workspace/locks/PRIORITY_refcv9; L7K=/workspace/r8ns/x2x3kit/l7ns1
TOKEN="l7ns1-$$-$(date +%s)"
echo "l7ns1_chain start $(date -u +%FT%TZ) token=$TOKEN dry=$DRY"
if [ $DRY = 1 ]; then
  echo "DRY: wait for $SD/pod_gatek.roll_4.done and (no $PRI or no live gatek holder), then wait for no GPU compute app (<= 30 min)"
  echo "DRY: echo 'refcv9 L7-NS-1 q-tap rolls ... token=$TOKEN' > $PRI ; trap: release only if token matches"
  echo "DRY: bash $L7K/pod_l7ns1_q.sh > $X23/pod_l7ns1_q.out ; release $PRI when $SD/pod_l7ns1_q.rolls.done exists"
  exit 0
fi
ok=0
for i in $(seq 1 360); do                       # <= 6 h
  if [ -e $SD/pod_gatek.roll_4.done ] && [ "$(ps -eo args | grep -c '[g]atek_chain.sh')" = 0 -o ! -e $PRI ]; then ok=1; break; fi
  sleep 60
done
[ $ok = 0 ] && { echo "ZZL7CHAIN_TIMEOUT $(date -u +%FT%TZ)"; exit 5; }
echo "ZZL7CHAIN_PREV_ENDED $(date -u +%FT%TZ)"
echo "refcv9 L7-NS-1 q-tap fan rolls (SMOKE 20 + FULL 2x2,089 tokens, ~1 h GPU) since $(date -u +%FT%TZ) token=$TOKEN" > $PRI
release() { grep -q "token=$TOKEN" $PRI 2>/dev/null && rm -f $PRI; }
trap release EXIT
free=0
for i in $(seq 1 90); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && { free=1; break; }; sleep 20; done
[ $free = 1 ] || { echo "ZZL7CHAIN_GPU_BUSY a foreign compute app still holds the GPU after 30 min; not launching $(date -u +%FT%TZ)"; exit 6; }
echo "chain: GPU free check done after $i polls $(date -u +%FT%TZ)"
cd $X23
bash $L7K/pod_l7ns1_q.sh > $X23/pod_l7ns1_q.out 2>&1 < /dev/null &
LP=$!
echo "ZZL7CHAIN_LAUNCHED pid=$LP $(date -u +%FT%TZ)"
rel=0
while kill -0 $LP 2>/dev/null; do
  sleep 30
  if [ $rel = 0 ] && [ -e $SD/pod_l7ns1_q.rolls.done ]; then release; rel=1; echo "ZZL7CHAIN_GPU_RELEASED $(date -u +%FT%TZ)"; fi
done
wait $LP; rc=$?
echo "ZZL7CHAIN_END rc=$rc $(date -u +%FT%TZ)"
