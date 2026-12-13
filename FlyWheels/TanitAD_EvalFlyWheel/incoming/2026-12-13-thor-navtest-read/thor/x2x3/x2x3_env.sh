# x2x3_env.sh -- Thor constants shared by the X2/X3 scripts (SOURCE it; never executed alone).  Every path below was `ls`-checked on Thor 2026-12-02.
R=/home/nvidia/r8ns; C=$R/code; P=$C/pkg; T=$C/thor; NX=$C/navtest_read; N=$R/navtrain; NT=$R/navtest; X=$R/navtest_read
NTD=$R/nt; A1RUN=$NTD/runs/nt-a1-s0; X23=$NTD/x2x3                       # X23 = everything these scripts write (new dir)
GPU_LOCK=/home/nvidia/refcv7_post/thor_gpu.lock
PY=/home/nvidia/venvs/tanitad-train/bin/python
CFG=$R/ckpt/config.json                                                  # the BRIDGE config (A1 keeps the architecture; PREREG K0 note)
THETA_DEC=$R/navtrain_sel/wiseft/ckpt_mod2/ckpt_wiseft_mod2_DEC.pt; THETA_DEC_MD5=dad4cb5b5fb316922b4e9a7e85cee8f8   # A0
R8_EMA=$R/ckpt/ckpt_ema_48852.pt; R8_EMA_MD5=b4364029b68f29a33eeb4aebbbbd002b
SAMPLE=$N/NAVTRAIN_SAMPLE_TOKENS.json; SAMPLE_INP=$N/inputs/navtrain_sample_inputs.json.gz; SAMPLE_BANK=$N/frame_bank; SAMPLE_LOGS=$N/navsim_logs/trainval
E3_SUMMARY=$R/r9e3/runs/r9e3-K2DC02/summary.json                         # E3 done-marker: "done": true, "final_step": 73280
unset REFCV6_KIT REFCV6_REMAP_OVERRIDES REFCV6_REPO REFCV7_KIT REFCV7_REMAP_OVERRIDES REFCV7_REPO R8_MUTATION R7_MUTATION
export TANITAD_REPO=$C/tree R8_LAUNCH_TREE=$C/tree R8_EVAL_KIT=/home/nvidia R8_BATTERY_CODE=$C/batt
export PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=6 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=$C/tree/stack:$C/tree/taniteval:$R/overlay_scipy
R7CODE=$C/tree/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code
R6IN=$C/tree/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/raw/inputs
ROAD=$R6IN/road_plane_navhard_warmup_logs.json; SPEED=$R6IN/speed_limits_navtest.json.gz
# the GPU protocol (MM 2026-10-21): re-exec under a BLOCKING flock -o, assert it is held, refuse unless no compute app is on the GPU.
x2x3_gpu_protocol() {   # usage: x2x3_gpu_protocol "$0" "$@"   (call at the top of a GPU script, after sourcing this file)
  if [ "${X2X3_UNDER_LOCK:-}" != 1 ]; then exec env X2X3_UNDER_LOCK=1 flock -o "$GPU_LOCK" bash "$@"; fi
  if flock -n "$GPU_LOCK" true 200>&-; then echo "ZZREFUSE_gpu_lock_not_held"; exit 15; fi
  [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] || { echo ZZREFUSE_gpu_busy; exit 14; }
}
