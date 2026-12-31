# source me: the environment of every HAct data job on Thor (2026-12-24). The bridge environment is the stage-2 read's own (launch_tree_r10rl_b941030da7dc).
export TREE_LAUNCH=/home/nvidia/r8ns/nt/launch_tree_r10rl_b941030da7dc
. /home/nvidia/r8ns/nt/r10rl_kit/thor_r10rl_pilot_env.sh || { echo ZZHACT_ENV_FAILED; exit 2; }
H=/home/nvidia/hact; W=$H/work; PY=/home/nvidia/venvs/tanitad-train/bin/python; LPY=/home/nvidia/venvs/navsim-cpu/bin/python
SC=$TREE_LAUNCH/stack/scripts; NTT=/home/nvidia/r8ns/nt; NTR=/home/nvidia/r8ns/navtrain
MC=/home/nvidia/r8ns/navtrain_full/metric_cache_navtrain; MCS=$NTR/nsexp/r8sel_navtrain/metric_cache_navtrain_sample
CK=$NTT/runs/nt-r10rl-veto-s0/probe_356/ckpt_ema_356.pt; CFGV=$NTT/r10rl_kit/bridge_config_r10rl_split.json
ROAD=$NTT/r10rl_tree/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/raw/inputs/road_plane_navhard_warmup_logs.json
GO=$H/GO_HACT_20261224.txt; YF=$H/YIELD; LOCKF=/home/nvidia/refcv7_post/thor_gpu.lock
export PYTHONPATH="$TREE_LAUNCH/stack:$SC:$TREE_LAUNCH/taniteval:$PYTHONPATH"
[ -s "$GO" ] || { echo ZZHACT_NO_GO; exit 2; }
mkdir -p $W/fan $W/log
gpu_take() {   # the machine's GPU lock (blocking) + the bridge's own token, as r10rl_stage2.sh does
  exec 9>"$LOCKF"; flock -w 7200 9 || { echo ZZHACT_LOCK_TIMEOUT; exit 14; }
  [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')" = 0 ] || { echo ZZHACT_GPU_BUSY; exit 14; }
  export R7_GPU_LOCK=$W/gpu_token.lock
  TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1)
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || { echo ZZHACT_NO_TOKEN; exit 14; }
  export R10RL_GPU_LOCK_TOKEN=$TOK
  trap '$PY -c "import sys; sys.path.insert(0,\"$R7CODE\"); import gpu_lock; gpu_lock.release(\"$TOK\")" >/dev/null 2>&1 9>&-' EXIT
}
fan() {        # fan <r1s0|r1s1|train|r2> [extra flags]
  local s=$1 arm=R8_LEGAL src; shift; [ $s = r1s1 ] && arm=R8_LEGAL_s1
  case $s in
    r1s*) src=(--inputs $NTR/inputs/navtrain_sample_inputs.json.gz --bank1 $NTR/frame_bank --bank1-kind navtest --logs-root $NTR/navsim_logs/trainval --metric-cache $MCS --tokens-file $W/tokens_r1.json);;
    *) src=(--inputs $NTT/inputs/a1_inputs.json.gz --bank1 $NTT/v2ep_a1 --bank1-kind v2ep --v2ep-manifest $NTT/MANIFEST_A1.jsonl --v2ep-rigs $NTT/RIGS_A1.json --logs-root $NTR/navsim_logs/trainval --metric-cache $MC --tokens-file $W/tokens_$s.json);;
  esac
  $PY $H/stack/scripts/hact_fan.py --probe-dir $SC --yield-file $YF --bridge-code /home/nvidia/r8ns/code/pkg/code --config $CFGV --ckpt $CK --road-plane $ROAD --arm $arm --device cuda \
     --label-backend pdm --label-workers 10 --label-python $LPY --pdm-code-dir $R10RL_IN_PDM_CODE_DIR --go-file $GO --out ${FAN_OUT:-$W/fan/$s} "${src[@]}" "$@" 9>&-
}
pack() { local s=$1 mc=$MC; case $s in r1s*) mc=$MCS;; esac; OMP_NUM_THREADS=1 $PY $H/stack/scripts/hact_data.py pack --work $W --set $s --probe-dir $SC --taniteval $TREE_LAUNCH/taniteval --metric-cache $mc 9>&-; }
