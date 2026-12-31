#!/usr/bin/env bash
# R10-RL stage 2, READ step only (CPU), MM 4a3d05 2026-12-21, under the PI's go "Run the reads" (go file below).
# The eight dumps are complete; the frame check went UNREADABLE (the NAVSIM v1.1 metric cache carries no human trajectory, and its TimePoint is
# `time_us` not `_time_us`).  Distance keeping is REPORT-ONLY (no OFFLINE-PASS clause uses it), so the read runs with the kit's designed fallback
# --no-frame-check, which writes DK_NOT_QUOTABLE.txt next to read.json.  The frame check is fixed separately and its read goes to its own file.
set -u
T=/home/nvidia/r8ns/nt/launch_tree_r10rl_d3e50e9a3666
W=/home/nvidia/r8ns/nt/r10rl_kit/d3e50e9a3666
export TREE_LAUNCH=$T
cd /home/nvidia/r8ns/nt/r10rl_kit || exit 2
. /home/nvidia/r8ns/nt/r10rl_kit/thor_r10rl_pilot_env.sh || { echo "ZZS2READ env FAILED"; exit 2; }
S2SH=/home/nvidia/r8ns/nt/r10rl_kit/s2kit_ed4b13e1/r10rl_stage2.sh
bash $S2SH read --code $T --commit d3e50e9a36669aab680565f91c0c5dd69e46eb94 --run-dir /home/nvidia/r8ns/nt/runs/nt-r10rl-s0 \
  --rl-ckpt /home/nvidia/r8ns/nt/runs/nt-r10rl-s0/probe_1422/ckpt_ema_1422.pt --rl-config /home/nvidia/r8ns/nt/r10rl_kit/bridge_config_r10rl_split.json \
  --no-frame-check --go-file $W/stage2/PI_GO_R10RL_READS_20261221.txt
echo "ZZS2READ rc=$?"
