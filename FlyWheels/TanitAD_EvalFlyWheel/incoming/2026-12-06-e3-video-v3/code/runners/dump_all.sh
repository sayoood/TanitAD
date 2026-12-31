#!/bin/bash
# sequential per-episode CPU dumps (one process at a time, CUDA hidden). Log: work/dump_all.log. Resumable: skips an episode whose heads npz exists.
cd C:/Users/Admin/e3video_work/work
for ep in 91 102 0 122 136 100 60 103; do
  OUT=C:/Users/Admin/e3video_work/work/heads_r9/ep$ep
  if [ -f "$OUT/heads_ep$(printf %03d $ep).npz" ]; then echo "skip $ep"; continue; fi
  echo "=== ep $ep start $(date +%T)"
  ./run_dump.sh $OUT $ep > dump_ep$ep.log 2>&1; echo "=== ep $ep rc $? end $(date +%T)"
done
echo ALLDONE
