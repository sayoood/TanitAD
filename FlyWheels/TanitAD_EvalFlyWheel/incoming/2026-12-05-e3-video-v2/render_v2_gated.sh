#!/bin/bash
# MM 2026-12-05: resume the v2 render after a commit-memory OOM (ArrayMemoryError at ep122).
# Waits for >= 4 GB commit headroom, removes partial MP4s (< 1 MB, re-creatable render output), runs render_v2.sh. Up to 4 attempts.
# Last line: ZZRENDER-DONE / ZZRENDER-FAIL / ZZRENDER-NOHEADROOM.
set -u
V=/c/Users/Admin/e3video_work/v2
hr() { powershell -NoProfile -c '$m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory; [math]::Floor(($m.CommitLimit - $m.CommittedBytes)/1GB)' | tr -dc 0-9; }
for attempt in 1 2 3 4; do
  t=0
  while :; do
    h=$(hr); h=${h:-0}
    [ "$h" -ge 4 ] && break
    [ "$t" -ge 7200 ] && { echo "headroom below 4 GB for 2 h (last $h GB)"; echo ZZRENDER-NOHEADROOM; exit 3; }
    sleep 60; t=$((t+60))
  done
  for f in "$V"/videos/E3_ep*.mp4; do
    [ -f "$f" ] || continue
    s=$(stat -c %s "$f")
    if [ "$s" -lt 1000000 ]; then echo "$(date -u +%FT%TZ) deleted partial $f ($s B, re-creatable render output)" >> "$V/deletions.log"; rm -f -- "$f"; fi
  done
  echo "attempt $attempt: headroom $h GB at $(date -u +%FT%TZ)"
  bash "$V/render_v2.sh" >> "$V/render_v2.log" 2>&1
  [ -f "$V/render.done" ] && { tail -2 "$V/render_v2.log"; echo ZZRENDER-DONE; exit 0; }
  echo "attempt $attempt failed: $(tail -1 "$V/render_v2.log" | cut -c1-200)"
done
echo ZZRENDER-FAIL; exit 1
