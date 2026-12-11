#!/bin/bash
# gatek_chain.sh -- pod, MM 2026-12-03: run E-GATE-K (pod_gatek.sh) AFTER the E-NS-HEAD chain has fully EXITED, holding
# PRIORITY_refcv9 only around the gate-scale GPU rolls.  Race-safe both ways (memory pod-priority-file-exit-trap-race):
#   * waits for fanhead_chain.sh's PROCESS to be gone (its EXIT trap rm's the file), not only for its end marker;
#   * writes a unique token into the file and its own trap removes the file ONLY if the token is still there.
#   nohup setsid bash /workspace/r8ns/x2x3kit/gatek/gatek_chain.sh > /home/nvidia/r8ns/nt/x2x3/gatek_chain.out 2>&1 < /dev/null &
# Markers: ZZGKCHAIN_PREV_ENDED | ZZGKCHAIN_LAUNCHED | ZZGKCHAIN_GPU_RELEASED | ZZGKCHAIN_END rc=<n> | ZZGKCHAIN_TIMEOUT
set -u
X23=/home/nvidia/r8ns/nt/x2x3; SD=$X23/nt_stage; PRI=/workspace/locks/PRIORITY_refcv9; GKK=/workspace/r8ns/x2x3kit/gatek
TOKEN="gatek-$$-$(date +%s)"
echo "gatek_chain start $(date -u +%FT%TZ) token=$TOKEN"
ok=0
for i in $(seq 1 360); do                       # <= 6 h
  if grep -q 'ZZFHCHAIN_END' $X23/fanhead_chain.out 2>/dev/null && [ "$(ps -eo args | grep -c '[f]anhead_chain.sh')" = 0 ]; then ok=1; break; fi
  sleep 60
done
[ $ok = 0 ] && { echo "ZZGKCHAIN_TIMEOUT $(date -u +%FT%TZ)"; exit 5; }
echo "ZZGKCHAIN_PREV_ENDED $(date -u +%FT%TZ) ($(grep ZZFHCHAIN_END $X23/fanhead_chain.out))"
echo "refcv9 E-GATE-K gate-scale rolls (SMOKE + k 0.5/2/4 x 2 seeds x 2,089 tokens, ~1 h GPU) since $(date -u +%FT%TZ) token=$TOKEN" > $PRI
release() { grep -q "token=$TOKEN" $PRI 2>/dev/null && rm -f $PRI; }
trap release EXIT
for i in $(seq 1 90); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && break; sleep 20; done
echo "chain: GPU free check done after $i polls $(date -u +%FT%TZ)"
cd $X23
bash $GKK/pod_gatek.sh > $X23/pod_gatek.out 2>&1 < /dev/null &
GK=$!
echo "ZZGKCHAIN_LAUNCHED pid=$GK $(date -u +%FT%TZ)"
rel=0
while kill -0 $GK 2>/dev/null; do
  sleep 30
  if [ $rel = 0 ] && [ -e $SD/pod_gatek.roll_4.done ]; then release; rel=1; echo "ZZGKCHAIN_GPU_RELEASED $(date -u +%FT%TZ)"; fi
done
wait $GK; rc=$?
echo "ZZGKCHAIN_END rc=$rc $(date -u +%FT%TZ)"
