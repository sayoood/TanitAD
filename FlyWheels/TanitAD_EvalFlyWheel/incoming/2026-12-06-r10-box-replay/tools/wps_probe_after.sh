#!/bin/bash
# MM 2026-12-06: the A2 G-LIVE head-share probe of PREREG_R10WPS_AMENDMENT1 (w_cal 93.4), run in the Thor GPU gap after the R10-BEV probe.
# Waits for "PROBE END" in post_bind_chain's log, then queues on the Thor GPU lock (V1 may take it first; V1 waits <= 12 h for it, so either
# order is safe). Uses the launch tree at C (295195b6): its nt-r10wps-s0.argv.json still carries PENDING-CALIBRATION, which the sealed
# r10wps_provider replaces in memory by the reading weight 1.0; the probe then sets _w_r10_wps itself (0 and 93.4).
# Usage: nohup setsid bash wps_probe_after.sh < /dev/null > /dev/null 2>&1 &      Log: /home/nvidia/r8ns/nt/r10_headshare/wps.log
set -u
NT=/home/nvidia/r8ns/nt
H=$NT/r10_headshare
LOG=$H/wps.log
LOCKF=/home/nvidia/refcv7_post/thor_gpu.lock
C=295195b6510c649195a9be838e989695e440c674
ev() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
mkdir -p "$H/work_wps"
ev "START pid=$$"
n=0
until grep -q -E 'PROBE END|CHAIN-END' "$H/chain.log" 2>/dev/null; do
  n=$((n+1)); if [ "$n" -gt 2160 ]; then ev "BEV PROBE NOT ENDED after 6 h; nothing run"; ev "WPS-END"; exit 4; fi
  sleep 10
done
if grep -q -E 'BIND-REFUSED|BIND-NOT-ENDED' "$H/chain.log"; then ev "the bind did not pass; WPS probe not run"; ev "WPS-END"; exit 5; fi
ev "BEV probe ended; queueing on the GPU lock"
( exec 8>>"$LOCKF"
  if ! flock -w 14400 8; then ev "WPS GPULOCK not acquired in 14400 s"; exit 7; fi
  ev "WPS PROBE START (lock held)"
  cd "$H" && PYTHONPATH="$NT/launch_tree/stack:$NT/launch_tree/stack/scripts" \
    R10WPS_LABELS=$NT/labels/r10_wps/r10_wps_navtrain_v2.zip R10WPS_LABELS_MD5=a47f58b5a04e81a23cb1480df5814daf \
    R10WPS_CAL_WORKDIR="$H/work_wps" R10WPS_COMMIT=$C \
    /home/nvidia/venvs/tanitad-train/bin/python "$H/r10_headshare_probe.py" --term wps --w 93.4 --ckpt "$NT/runs/nt-a1-s0/ckpt.pt" \
      --argv-json "$NT/launch_tree/stack/ops/runs.d/nt-r10wps-s0.argv.json" --out "$H/headshare_wps.json" --n-batches 3 < /dev/null > "$H/probe_wps.log" 2>&1
  rc=$?
  ev "WPS PROBE END rc=$rc $(grep -a -o 'ZZHEADSHARE-[A-Z]*ZZ.*' "$H/probe_wps.log" | tail -1)"
)
ev "WPS-END"
exit 0
