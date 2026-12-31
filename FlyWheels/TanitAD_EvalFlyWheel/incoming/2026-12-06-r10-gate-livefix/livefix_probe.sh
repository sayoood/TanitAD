#!/bin/bash
# MM 2026-12-06: PROBE (not a token) -- the launch gate's own G-LIVE + G-CKPT on a PATCHED copy of the 20c412c7 launch tree
# (refcv9_perc_rig.r10_exemptions + the guarded scipy import in the navsim bridge), with a COPY of the refused gate's ctx
# re-pointed at the copy. Under the Thor GPU lock, GPU empty. Log: /home/nvidia/r8ns/nt/livefix/probe.log
set -u
NT=/home/nvidia/r8ns/nt
LF=$NT/livefix
TREE=$LF/tree
OUT=$LF/gate
LOG=$LF/probe.log
PY=/home/nvidia/venvs/tanitad-train/bin/python
ev() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
ev "START pid=$$"
exec 9>/home/nvidia/refcv7_post/thor_gpu.lock
flock -w 600 9 || { ev "LOCK-TIMEOUT"; ev "ZZLIVEFIX-ENDZZ"; exit 3; }
n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')
[ "$n" = 0 ] || { ev "GPU-NOT-EMPTY $n"; ev "ZZLIVEFIX-ENDZZ"; exit 4; }
ev "lock held, GPU empty; running check G-LIVE,G-CKPT"
cd "$LF" && "$PY" "$TREE/stack/scripts/launch_gate.py" check --ctx "$LF/ctx_livefix.json" --checks G-LIVE,G-CKPT > "$LF/check.out" 2>&1
ev "check rc=$?"
grep -a -E '\[gate\] (G-LIVE|G-CKPT)' "$LF/check.out" | tail -4 >> "$LOG"
ev "ZZLIVEFIX-ENDZZ"
