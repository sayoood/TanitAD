#!/bin/bash
# P9-VLM v2 dry run: 20 sealed dry-run ids (main arm, 4 shifts = 80 passes) + the content-free arm (3 kinds x 4 shifts = 12 passes) under the pod GPU flock. Reads NO bar.
W=/workspace/p9vlm; PY=/workspace/ruled/venv/bin/python; O=$W/out/dry_v2; mkdir -p $O
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
IDS=16,116,300,559,572,721,741,827,867,882,970,1073,1149,1206,1330,1791,1833,1920,1968,2058
while [ -e /workspace/locks/PRIORITY_refcv9 ]; do echo ZZWAIT_priority >> $O/dry_driver.txt; sleep 120; done
(
 flock -o 9
 while [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" != 0 ]; do echo ZZWAIT_busy >> $O/dry_driver.txt; sleep 60; done
 echo "ZZDRYV2_start $(date -u +%FT%TZ)" >> $O/dry_driver.txt
 cd $W/code
 $PY p9vlm_run.py $W/out/events_vlm_LOCAL_ONLY.npz $W/frames $O --model $W/qwen3vl8b --arm cf --design v2 --lock none > $O/run_cf.log 2>&1
 echo "ZZDRYV2_cf_end rc=$? $(date -u +%FT%TZ)" >> $O/dry_driver.txt
 $PY p9vlm_run.py $W/out/events_vlm_LOCAL_ONLY.npz $W/frames $O --model $W/qwen3vl8b --arm main --design v2 --lock none --ids $IDS > $O/run_main.log 2>&1
 echo "ZZDRYV2_end rc=$? $(date -u +%FT%TZ)" >> $O/dry_driver.txt
) 9>/workspace/locks/gpu.lock
