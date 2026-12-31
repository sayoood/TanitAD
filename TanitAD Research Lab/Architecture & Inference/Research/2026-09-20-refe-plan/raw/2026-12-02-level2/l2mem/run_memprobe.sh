#!/bin/bash
# MM 2026-12-04: run l2_memprobe.py under the dev-box GPU lock, AFTER the queue ahead of it (t7-smoke, then refcv9's L7-NS-2 dump).
# Order rule: wait until the lock has been held by some job other than t7-smoke-T7_s0 (the next in the queue) and then becomes free.
LOCK=C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock
MARK=C:/Users/Admin/qland/work/refcv7/devbox_gpu.chain_active
D=/e/Projects/TanitAD-artifacts/mm/l2mem
ME="{\"job\": \"refe-l2-memprobe\", \"pid\": $$, \"host\": \"$(hostname)\"}"
REFE="F:/l2_run/tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/refe"
say() { echo "$(date -u +%FT%TZ) $*"; }
seen=${SEEN0:-0}; n=0
while true; do
  h=$(cat "$LOCK" 2>/dev/null)
  if [ -n "$h" ]; then case "$h" in *t7-smoke-T7_s0*|*refe-l2-memprobe*) ;; *) [ $seen = 0 ] && say "queue: next job holds the lock: ${h:0:90}"; seen=1;; esac; fi
  if [ $seen = 1 ] && [ ! -e "$MARK" ] && ( set -o noclobber; printf '%s' "$ME" > "$LOCK" ) 2>/dev/null; then break; fi
  [ $((n % 15)) = 0 ] && say "waiting (seen_next=$seen) holder: ${h:0:90}"; n=$((n+1)); sleep 60
  [ $n -gt 360 ] && { say "STOP: 6 h without the lock"; exit 2; }
done
say "lock taken"
trap '[ "$(cat "$LOCK" 2>/dev/null)" = "$ME" ] && rm -f "$LOCK" && say "lock released"' EXIT
export REFE_BACKBONE_ROOT=E:/Projects/TanitAD/data/backbones PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
cd "$REFE" && C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe E:/Projects/TanitAD-artifacts/mm/l2mem/l2_memprobe.py "$REFE" E:/Projects/TanitAD-artifacts/mm/l2mem/${OUTN:-memprobe}.json $PARGS
say "probe rc $?"
