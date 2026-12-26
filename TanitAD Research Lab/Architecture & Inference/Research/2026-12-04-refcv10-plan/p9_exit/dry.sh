#!/bin/bash
W=/workspace/p9vlm; PY=/workspace/ruled/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
IDS=16,116,300,559,572,721,741,827,867,882,970,1073,1149,1206,1330,1791,1833,1920,1968,2058
while [ -e /workspace/locks/PRIORITY_refcv9 ]; do echo ZZWAIT_priority >> $W/out/dry_driver.txt; sleep 120; done
(
 flock -o 9
 while [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" != 0 ]; do echo ZZWAIT_busy >> $W/out/dry_driver.txt; sleep 60; done
 echo "ZZDRY_start $(date -u +%FT%TZ)" >> $W/out/dry_driver.txt
 (while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $W/out/dry_vram.txt; sleep 2; done) & VP=$!
 cd $W/code && $PY p9vlm_run.py $W/out/events_vlm_LOCAL_ONLY.npz $W/frames $W/out/dry --model $W/qwen3vl8b --arm main --lock none --ids $IDS > $W/out/dry_run.log 2>&1
 echo "ZZDRY_end rc=$? $(date -u +%FT%TZ)" >> $W/out/dry_driver.txt
 kill $VP
) 9>/workspace/locks/gpu.lock
