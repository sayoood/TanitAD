#!/bin/bash
# MM 2026-12-06: after the R10-BEV bind (nt/r10bev_bind.out ZZNTBIND-OKZZ): (1) the A2 G-LIVE head-share probe of PREREG_R10BEV_AMENDMENT1
# (GPU lock, ~10 min), then (2) V1 of the refcv9 progress residual (v1_refire.sh = preflight, inputs, smoke, roll; it takes the GPU lock itself).
# Order: the gate cannot run before both suite halves PASS (the dev-box half waits on commit memory), so the GPU's idle window goes to these.
# The R10-BEV gate is launched by the MM; it queues on the same lock. Nothing here is killed or deleted.
# Usage: nohup setsid bash post_bind_chain.sh < /dev/null > /dev/null 2>&1 &      Log: /home/nvidia/r8ns/nt/r10_headshare/chain.log
set -u
NT=/home/nvidia/r8ns/nt
H=$NT/r10_headshare
LOG=$H/chain.log
LOCKF=/home/nvidia/refcv7_post/thor_gpu.lock
C=295195b6510c649195a9be838e989695e440c674
ev() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
mkdir -p "$H/work"
ev "START pid=$$"
n=0
until grep -q -E 'ZZNTBIND-OKZZ|ZZNTPRELAUNCH-REFUSEDZZ' "$NT/r10bev_bind.out" 2>/dev/null; do
  n=$((n+1)); if [ "$n" -gt 300 ]; then ev "BIND-NOT-ENDED after 5 h; nothing run"; ev "CHAIN-END"; exit 4; fi
  sleep 60
done
if ! grep -q 'ZZNTBIND-OKZZ' "$NT/r10bev_bind.out"; then ev "BIND-REFUSED; probe and V1 not run (read r10bev_bind.out)"; ev "CHAIN-END"; exit 5; fi
ev "BIND-OK"
sleep 30
( exec 8>>"$LOCKF"
  if ! flock -w 7200 8; then ev "PROBE GPULOCK not acquired in 7200 s"; exit 7; fi
  ev "PROBE START (lock held)"
  cd "$H" && PYTHONPATH="$NT/launch_tree/stack:$NT/launch_tree/stack/scripts" \
    R10BEV_LABELS=$NT/labels/r10_bev/r10_bev_navtrain.npz R10BEV_LABELS_MD5=25dad256e424e31b4ec2a27018c793c3 \
    R10BEV_CAL_WORKDIR="$H/work" R10BEV_COMMIT=$C \
    /home/nvidia/venvs/tanitad-train/bin/python "$H/r10_headshare_probe.py" --term bev --w 59.3 --ckpt "$NT/runs/nt-a1-s0/ckpt.pt" \
      --argv-json "$NT/r10bev_filled/295195b6510c/nt-r10bev-s0.argv.json" --out "$H/headshare_bev.json" --n-batches 3 < /dev/null > "$H/probe.log" 2>&1
  rc=$?
  ev "PROBE END rc=$rc $(grep -a -o 'ZZHEADSHARE-[A-Z]*ZZ.*' "$H/probe.log" | tail -1)"
)
sleep 30
ev "V1 START (v1_refire.sh all)"
bash /home/nvidia/r8ns/r9e3/v1_kit/v1_refire.sh
rc=$?
ev "V1 END rc=$rc $(tail -1 /home/nvidia/r8ns/r9e3/runs/E3_READ/V1/V1_STATUS.txt 2>/dev/null)"
ev "CHAIN-END"
exit 0
