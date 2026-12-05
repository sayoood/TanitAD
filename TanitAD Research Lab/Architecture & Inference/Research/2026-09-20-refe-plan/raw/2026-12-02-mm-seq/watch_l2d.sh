#!/bin/bash
# MM watcher (2026-12-03): exits (one event) when a NEW non-aside marker appears in F:/l2_run/markers, or l2_pre/l2_train cmd drivers are both gone.
M=/f/l2_run/markers
base=$(ls $M | grep -v aside | sort | tr '\n' ' ')
echo "base: $base"
while :; do
  now=$(ls $M | grep -v aside | sort | tr '\n' ' ')
  if [ "$now" != "$base" ]; then echo "EVENT l2 markers: $now ($(date -u +%FT%TZ))"; exit 0; fi
  a=0; for p in "$@"; do tasklist //FI "PID eq $p" 2>/dev/null | grep -qw "$p" && a=1; done
  [ $a = 0 ] && { echo "EVENT l2 drivers $* gone ($(date -u +%FT%TZ))"; exit 0; }
  sleep 60
done
