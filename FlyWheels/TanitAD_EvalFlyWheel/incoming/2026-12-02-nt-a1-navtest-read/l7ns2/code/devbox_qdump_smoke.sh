#!/bin/bash
# devbox_qdump_smoke.sh -- L7-NS step-2 stretch: the L7-NS-1 q-tap fan dump (fan_dump_q.py, UNCHANGED) on the dev box 4060 for the smoke tokens, through the
# bridge R8_LEGAL path, exactly as pod/roll_q.sh calls it (same flags), with the SHARED dev-box GPU lock.
#   1. wait_idle (the _rlfan_work/wait_idle.py rule: used VRAM < 3,500 MiB, no PAT job process, 4 polls in a row)  2. gpu_lock.acquire (the suite's own)  3. run  4. release (trap)
# Usage: bash devbox_qdump_smoke.sh <outdir> [tokens_json]   Markers: ZZQSMOKE_DONE s_per_token=.. | ZZQSMOKE_REFUSE_<why>
set -u
B=E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns2_build
G=C:/Users/Admin/l7ns2_work/gpu
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
OUT=${1:?outdir}; TOKF=${2:-$B/smoke_data/smoke_tokens_list.json}
export TANITAD_REPO=$G/lgs_tree; export R8_LAUNCH_TREE=$G/lgs_tree
export R8_BATTERY_CODE=$B/code/r8batt_ef
export FANHEAD_CODE=$B/../fanhead_build/code
export PYTHONDONTWRITEBYTECODE=1
R7CODE=$TANITAD_REPO/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code
CK=$G/ckpt_ema_12478.pt; CFG=$G/config.json
ROAD=E:/Projects/TanitAD/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/raw/inputs/road_plane_navhard_warmup_logs.json
[ "$(md5sum $CK | cut -c1-32)" = 0dcb5056cde01233cb43185d52cb0118 ] || { echo ZZQSMOKE_REFUSE_ckpt_md5; exit 13; }
[ "$(md5sum $CFG | cut -c1-32)" = 4ce2c77230dc4e802e78b39ce05af916 ] || { echo ZZQSMOKE_REFUSE_cfg_md5; exit 13; }
mkdir -p $OUT
DEVICE=${DEVICE:-cuda}                       # DEVICE=cpu: plumbing check only (no CUDA, so no GPU lock); the GPU smoke needs DEVICE=cuda
if [ "$DEVICE" = cuda ]; then
  $PY $B/code/wait_idle_l7ns2.py || { echo ZZQSMOKE_REFUSE_not_idle; exit 14; }
  TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('l7ns2-qdump-smoke',0,log=lambda m:None) or 'NONE')")
  [ "$TOK" != NONE ] && [ -n "$TOK" ] || { echo ZZQSMOKE_REFUSE_lock; exit 14; }
  trap "$PY -c \"import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print('released', gpu_lock.release('$TOK'))\"" EXIT
  LOCKARG="--gpu-lock-token $TOK"
else
  export CUDA_VISIBLE_DEVICES=-1; LOCKARG=""
fi
S=$(date +%s)
$PY $B/../l7ns1_build/code/fan_dump_q.py $G/pkg/code --fan-dump on --expect-n 149 --q-expect-passes 2 --q-expect-parts 117,32 -- \
    --split navtrain --arms R8_LEGAL --inputs $B/smoke_data/inputs/smoke_inputs.json.gz --bank1 $B/smoke_data/frame_bank --bank1-kind navtest \
    --logs-root $B/smoke_data/openscene/navsim_logs/trainval --road-plane $ROAD --ckpt $CK --config $CFG --ckpt-md5 0dcb5056cde01233cb43185d52cb0118 \
    --label "L7-NS-2 devbox q-tap smoke (train tokens; never a result)" --device $DEVICE --precision auto --threads 6 --out $OUT \
    --tokens-file $TOKF $LOCKARG > $OUT/bridge.log 2>&1
RC=$?
echo "rc=$RC wall_s=$(( $(date +%s)-S ))" | tee $OUT/RUN_RC.txt
