#!/bin/bash
# P9-VLM pod driver: chunks of <= 15 min of passes, each under flock /workspace/locks/gpu.lock, yielding to PRIORITY_refcv9 / STOP. Resumable.
# usage: pod_chunk.sh <events_npz> <frames> <out> <arm> [--ids ...]
W=/workspace/p9vlm; PY=/workspace/ruled/venv/bin/python
EV=$1; FR=$2; OUT=$3; ARM=$4; shift 4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
mkdir -p $OUT; S=$OUT/STATUS_driver_$ARM.txt
while true; do
  [ -e $W/STOP ] && { echo "ZZSTOPPED_by_file $(date -u +%FT%TZ)" >> $S; exit 0; }
  grep -q '"state": "DONE"' $OUT/STATUS_$ARM.json 2>/dev/null && { echo "ZZALLDONE $ARM $(date -u +%FT%TZ)" >> $S; exit 0; }
  if [ -e /workspace/locks/PRIORITY_refcv9 ]; then echo "ZZWAIT_priority $(date -u +%FT%TZ)" >> $S; sleep 120; continue; fi
  (
    flock -o 9
    [ -e /workspace/locks/PRIORITY_refcv9 ] && exit 3
    [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] || { echo "ZZWAIT_gpu_busy" >> $S; exit 4; }
    echo "ZZCHUNK_start $ARM $(date -u +%FT%TZ)" >> $S
    cd $W/code && $PY p9vlm_run.py $EV $FR $OUT --model $W/qwen3vl8b --arm $ARM --lock none --budget-s 900 --yield-file /workspace/locks/PRIORITY_refcv9 "$@" >> $OUT/run_$ARM.log 2>&1
    echo "ZZCHUNK_end $ARM rc=$? $(date -u +%FT%TZ)" >> $S
  ) 9>/workspace/locks/gpu.lock
  rc=$?; [ $rc = 3 ] || [ $rc = 4 ] && sleep 120
  sleep 5
done
