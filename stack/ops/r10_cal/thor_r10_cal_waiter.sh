#!/bin/bash
# thor_r10_cal_waiter.sh -- wait for A1X-C (nt-a1x-cont-s0) to END COMPLETELY on Thor, then run the
# R10-BEV dose calibration and then the R10-WPS dose calibration (each independent; both rc recorded).
#
# END CONDITION (all must hold; an absent marker means WAIT, never an error):
#   1. the supervisor's own completion marker exists: ${RUN_DIR}/summary.json with `"done": true` AND a
#      `"zerograd_gate"` record (stack/ops/sup_refcv7.sh:158 DONE_MARKER, :224-227 the supervisor's own
#      "run is FINISHED" test), OR ${RUN_DIR}/ZEROGRAD_FAIL.json (sup_refcv7.sh:68-75: run complete, gate
#      refused, no done-marker, supervisor exits 6 -- the GPU is free);
#   2. no `refc_v3_train.py` python process and no `sup_refcv7.sh` bash process for nt-a1x-cont-s0 is alive
#      (ps -eo pid,comm,args, matched on comm so this script's own cmdline cannot self-match);
#   3. GPU utilization < 5 % on 3 reads 60 s apart (nvidia-smi, read-only query).
# Nothing here touches the GPU before the end condition holds. Nothing is ever killed.
#
# Usage: nohup setsid thor_r10_cal_waiter.sh < /dev/null > waiter.log 2>&1 &
set -u
WORK="${WORK:-/home/nvidia/r8ns/nt/r10_cal}"
TREE="${TREE:-/home/nvidia/r8ns/nt/launch_tree_34619d278574}"
RUN_DIR="${RUN_DIR:-/home/nvidia/r8ns/nt/runs/nt-a1x-cont-s0}"
PY=/home/nvidia/venvs/tanitad-train/bin/python
CKPT=/home/nvidia/r8ns/nt/runs/nt-a1-s0/ckpt.pt        # stores step 12478 (verified read-only, CPU)
BEV_LABELS=/home/nvidia/r8ns/nt/labels/r10_bev/r10_bev_navtrain.npz
BEV_MD5=25dad256e424e31b4ec2a27018c793c3
WPS_LABELS=/home/nvidia/r8ns/nt/labels/r10_wps/r10_wps_navtrain_v2.zip
WPS_MD5=a47f58b5a04e81a23cb1480df5814daf
POLL_S="${POLL_S:-300}"
MAX_WAIT_S=$((30*3600))
NEED_KB=$((2*1560442521/1024+1))                        # 2 x 1.56 GB
STATUS="$WORK/STATUS"
DRY="${DRY:-0}"
TRAINER_PAT="${TRAINER_PAT:-refc_v3_train.py}"          # DRY only: overridable for the logic test
SUP_PAT="${SUP_PAT:-sup_refcv7.sh}"
RUN_NAME=nt-a1x-cont-s0

mkdir -p "$WORK"
exec 9>"$WORK/waiter.lock"
if ! flock -n 9; then echo "waiter lock held by another copy -- refusing to start"; exit 3; fi
echo $$ > "$WORK/waiter.pid"
if [ "$DRY" != "1" ] && grep -qx 'ALLDONE' "$STATUS" 2>/dev/null; then echo "STATUS already complete -- nothing to do"; exit 0; fi
if [ "$DRY" = "1" ]; then STATUS="$WORK/STATUS.dry"; fi

utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
st() { echo "$(utc) $*" >> "$STATUS"; }
log() { echo "$(utc) [waiter] $*"; }

marker_ok() {
  if [ -f "$RUN_DIR/summary.json" ] && grep -q '"done"[[:space:]]*:[[:space:]]*true' "$RUN_DIR/summary.json" 2>/dev/null \
     && grep -q '"zerograd_gate"' "$RUN_DIR/summary.json" 2>/dev/null; then return 0; fi
  [ -f "$RUN_DIR/ZEROGRAD_FAIL.json" ] && return 0
  return 1
}
procs_alive() {  # prints matching lines; rc 0 if any alive
  ps -eo pid,comm,args | awk -v t="$TRAINER_PAT" -v s="$SUP_PAT" -v n="$RUN_NAME" '
    ($2 ~ /^python/ && index($0,t)>0) || ($2=="bash" && index($0,s)>0 && index($0,n)>0) {print; f=1}
    END{exit f?0:1}'
}
gpu_util() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' %'; }
gpu_idle3() {
  local i u
  for i in 1 2 3; do
    u="$(gpu_util)"; log "gpu util read $i = '${u}'"
    case "$u" in ''|*[!0-9]*) return 1 ;; esac
    [ "$u" -ge 5 ] && return 1
    [ "$i" -lt 3 ] && sleep 60
  done
  return 0
}

T0=$(date +%s)
log "start pid=$$ tree=$TREE run_dir=$RUN_DIR dry=$DRY"
st "WAITER START pid=$$"
while :; do
  now=$(date +%s)
  if [ $((now-T0)) -ge $MAX_WAIT_S ]; then st "TIMEOUT after $((now-T0))s"; log "timeout"; exit 4; fi
  if ! marker_ok; then log "WAIT: no completion marker in $RUN_DIR"
  elif procs_alive >/dev/null; then log "WAIT: marker present but a trainer/supervisor process is still alive"
  elif [ "$DRY" = "1" ] && [ "${DRY_SKIP_GPU:-0}" = "1" ]; then log "END CONDITION HOLDS (dry, gpu check skipped)"; break
  elif gpu_idle3; then log "END CONDITION HOLDS"; break
  else log "WAIT: GPU not idle"; fi
  sleep "$POLL_S"
done

# ---- the shared Thor GPU lock (MM 2026-12-06): A1X-C's supervisor holds it for the whole run, and other sessions' GPU jobs
# (e.g. the V1 roll, r9_pr_v1_thor.sh) queue on it. Hold it across BOTH calibrations; the python children inherit fd 8.
GPU_LOCKF="${GPU_LOCKF:-/home/nvidia/refcv7_post/thor_gpu.lock}"
if [ "$DRY" != "1" ]; then
  exec 8>>"$GPU_LOCKF"
  st "GPULOCK WAIT $GPU_LOCKF"
  if ! flock -w 7200 8; then st "GPULOCK not acquired in 7200 s (another holder); nothing run"; st "ALLDONE"; exit 7; fi
  st "GPULOCK HELD"
fi

# ---- pre-flight (report only; never deletes anything) ----
free_kb=$(df -Pk "$WORK" | awk 'NR==2{print $4}')
shm_used=$(df -Pk /dev/shm | awk 'NR==2{print $3}'); shm_n=$(ls -A /dev/shm 2>/dev/null | wc -l)
memav=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
st "PREFLIGHT free_kb=$free_kb need_kb=$NEED_KB shm_used_kb=$shm_used shm_entries=$shm_n memavail_kb=$memav"
{ echo "== /dev/shm listing (report only; not ours to delete)"; ls -la /dev/shm; } >> "$WORK/preflight_shm.txt" 2>&1
if [ "$free_kb" -lt "$NEED_KB" ]; then st "SKIPPED disk free ${free_kb}KB < ${NEED_KB}KB (nothing run)"; st "ALLDONE"; exit 5; fi

export PYTHONPATH="$TREE/stack:$TREE/stack/scripts:$TREE"
unset CUDA_VISIBLE_DEVICES
COMMIT="$(cat "$TREE/COMMIT")"
cd "$TREE" || exit 6

run_step() {  # $1 = label
  local label="$1" t1 rc
  st "$label START"; t1=$(date +%s)
  if [ "$DRY" = "1" ]; then log "DRY would run $label"; rc=0
  elif [ "$label" = "BEV" ]; then
    R10BEV_LABELS="$BEV_LABELS" R10BEV_LABELS_MD5="$BEV_MD5" R10BEV_CAL_WORKDIR="$WORK/bev_work" R10BEV_COMMIT="$COMMIT" \
    "$PY" stack/scripts/r10bev_calibrate.py --provider r10bev_provider:provide --ckpt "$CKPT" \
      --argv-json stack/ops/runs.d/nt-r10bev-s0.argv.json --out "$WORK/r10bev_cal_record.json" \
      --n-readings 6 > "$WORK/bev_cal.log" 2>&1
    rc=$?
  else
    R10WPS_LABELS="$WPS_LABELS" R10WPS_LABELS_MD5="$WPS_MD5" R10WPS_CAL_WORKDIR="$WORK/wps_work" R10WPS_COMMIT="$COMMIT" \
    "$PY" stack/scripts/r10wps_calibrate.py --provider r10wps_provider:provide --ckpt "$CKPT" \
      --argv-json stack/ops/runs.d/nt-r10wps-s0.argv.json --out "$WORK/r10wps_cal_record.json" \
      --n-readings 6 > "$WORK/wps_cal.log" 2>&1
    rc=$?
  fi
  st "$label rc=$rc wall_s=$(( $(date +%s) - t1 ))"
}
run_step BEV
run_step WPS
st "ALLDONE"
log "finished"
exit 0
