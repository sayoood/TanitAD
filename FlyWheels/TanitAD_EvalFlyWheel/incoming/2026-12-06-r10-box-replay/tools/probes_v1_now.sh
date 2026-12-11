#!/bin/bash
# MM 2026-12-06 17:4xZ: the R10-BEV bind was REFUSED at the box replay (g_box_overfit builds no R10 head; a fix is being built), so the GPU is idle.
# Run now, each under the Thor GPU lock: (1) the A2 head-share probe for R10-BEV (w 59.3), (2) the same for R10-WPS (w 93.4), (3) V1 (v1_refire.sh all).
# The probes do not depend on the bind: they read the A1 step-12,478 ckpt through the sealed calibration providers at the launch tree (295195b6).
# Usage: nohup setsid bash probes_v1_now.sh < /dev/null > /dev/null 2>&1 &      Log: /home/nvidia/r8ns/nt/r10_headshare/now.log
set -u
NT=/home/nvidia/r8ns/nt
H=$NT/r10_headshare
LOG=$H/now.log
LOCKF=/home/nvidia/refcv7_post/thor_gpu.lock
C=295195b6510c649195a9be838e989695e440c674
PY=/home/nvidia/venvs/tanitad-train/bin/python
ev() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
mkdir -p "$H/work" "$H/work_wps"
ev "START pid=$$"
( exec 8>>"$LOCKF"
  if ! flock -w 7200 8; then ev "PROBE GPULOCK not acquired in 7200 s"; exit 7; fi
  ev "BEV PROBE START (lock held)"
  cd "$H" && PYTHONPATH="$NT/launch_tree/stack:$NT/launch_tree/stack/scripts" \
    R10BEV_LABELS=$NT/labels/r10_bev/r10_bev_navtrain.npz R10BEV_LABELS_MD5=25dad256e424e31b4ec2a27018c793c3 \
    R10BEV_CAL_WORKDIR="$H/work" R10BEV_COMMIT=$C \
    $PY "$H/r10_headshare_probe.py" --term bev --w 59.3 --ckpt "$NT/runs/nt-a1-s0/ckpt.pt" \
      --argv-json "$NT/r10bev_filled/295195b6510c/nt-r10bev-s0.argv.json" --out "$H/headshare_bev.json" --n-batches 3 < /dev/null > "$H/probe.log" 2>&1
  rc=$?; ev "BEV PROBE END rc=$rc $(grep -a -o 'ZZHEADSHARE-[A-Z]*ZZ.*' "$H/probe.log" | tail -1)"
  ev "WPS PROBE START (lock held)"
  cd "$H" && PYTHONPATH="$NT/launch_tree/stack:$NT/launch_tree/stack/scripts" \
    R10WPS_LABELS=$NT/labels/r10_wps/r10_wps_navtrain_v2.zip R10WPS_LABELS_MD5=a47f58b5a04e81a23cb1480df5814daf \
    R10WPS_CAL_WORKDIR="$H/work_wps" R10WPS_COMMIT=$C \
    $PY "$H/r10_headshare_probe.py" --term wps --w 93.4 --ckpt "$NT/runs/nt-a1-s0/ckpt.pt" \
      --argv-json "$NT/launch_tree/stack/ops/runs.d/nt-r10wps-s0.argv.json" --out "$H/headshare_wps.json" --n-batches 3 < /dev/null > "$H/probe_wps.log" 2>&1
  rc=$?; ev "WPS PROBE END rc=$rc $(grep -a -o 'ZZHEADSHARE-[A-Z]*ZZ.*' "$H/probe_wps.log" | tail -1)"
)
sleep 20
ev "V1 START (v1_refire.sh all)"
bash /home/nvidia/r8ns/r9e3/v1_kit/v1_refire.sh
rc=$?
ev "V1 END rc=$rc $(tail -1 /home/nvidia/r8ns/r9e3/runs/E3_READ/V1/V1_STATUS.txt 2>/dev/null)"
ev "CHAIN-END"
exit 0
