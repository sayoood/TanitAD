#!/usr/bin/env bash
# R10-RL stage 2 (offline read) on Thor, MM 4a3d05 2026-12-21, under the PI's go "Run the reads" (go file below).
# usage: bash run_r10rl_s2.sh dry|live      (v3: git ed4b13e1 stage-2 script + the sample set's own scenes + the RL arm on the split bridge config)
set -u
MODE="${1:-dry}"
T=/home/nvidia/r8ns/nt/launch_tree_r10rl_d3e50e9a3666
W=/home/nvidia/r8ns/nt/r10rl_kit/d3e50e9a3666
export TREE_LAUNCH=$T
cd /home/nvidia/r8ns/nt/r10rl_kit || exit 2
. /home/nvidia/r8ns/nt/r10rl_kit/thor_r10rl_pilot_env.sh || { echo "ZZS2RUN env FAILED"; exit 2; }
export R10RL_S2_SAMPLE_TOKENS=/home/nvidia/r8ns/navtrain/NAVTRAIN_SAMPLE_TOKENS.json
export R10RL_S2_HOLD_TOKENS=$W/stage2/inputs/S2_HOLD_TOKENS.json
N=/home/nvidia/r8ns/navtrain   # the sample set's own scenes (stage 0: thor_r10rl_env.sh SAMPLE_INP / SAMPLE_BANK / SAMPLE_LOGS / MCACHE_S)
export R10RL_S2_SAMPLE_INPUTS=$N/inputs/navtrain_sample_inputs.json.gz R10RL_S2_SAMPLE_BANK=$N/frame_bank R10RL_S2_SAMPLE_BANK_KIND=navtest
export R10RL_S2_SAMPLE_LOGS=$N/navsim_logs/trainval R10RL_S2_SAMPLE_METRIC_CACHE=$N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample
S2SH=/home/nvidia/r8ns/nt/r10rl_kit/s2kit_ed4b13e1/r10rl_stage2.sh   # git ed4b13e1 (D-R10RL-S2-INPUTS-1); probe / frame / reader stay the launch tree's
echo "ZZS2RUN env CK=$R10RL_IN_INIT CFG=$R10RL_BRIDGE_CONFIG PCODE=$R10RL_IN_PROBE_CODE R7=$R7CODE MC=$R10RL_IN_METRIC_CACHE"
for f in "$R10RL_IN_INIT" "$R10RL_BRIDGE_CONFIG" "$R10RL_IN_PROBE_CODE/probe_bridge.json" "$R7CODE/gpu_lock.py" "$R10RL_S2_SAMPLE_TOKENS" "$R10RL_S2_HOLD_TOKENS"; do
  [ -s "$f" ] || { echo "ZZS2RUN missing $f"; exit 2; }
done
ARGS=(all --code $T --commit d3e50e9a36669aab680565f91c0c5dd69e46eb94 --run-dir /home/nvidia/r8ns/nt/runs/nt-r10rl-s0
      --rl-ckpt /home/nvidia/r8ns/nt/runs/nt-r10rl-s0/probe_1422/ckpt_ema_1422.pt --frame-n 200 --tol-m 0.10
      --rl-config /home/nvidia/r8ns/nt/r10rl_kit/bridge_config_r10rl_split.json)   # v3 (MM, pre-data for the RL arm): A1X-C bridge config + --r10-rl-split = the in-run probe and stage-3 config; the run config.json refused (agent-join remap)
if [ "$MODE" = live ]; then
  bash $S2SH "${ARGS[@]}" --go-file $W/stage2/PI_GO_R10RL_READS_20261221.txt
else
  bash $S2SH --dry-run "${ARGS[@]}"
fi
echo "ZZS2RUN rc=$?"
