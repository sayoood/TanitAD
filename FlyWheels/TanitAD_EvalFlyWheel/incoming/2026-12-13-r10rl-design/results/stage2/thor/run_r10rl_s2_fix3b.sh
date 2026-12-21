#!/usr/bin/env bash
# R10-RL stage 2, FRAME + READ re-run with the fixed instruments (CPU only), MM 4a3d05 2026-12-21, under the PI's go "Run the reads" (go file below).
# Why: the first frame check went UNREADABLE (the NAVSIM v1.1 metric cache has no human trajectory; TimePoint = {"time_us"}), and the first read had LONGITUDINAL
# target speed / LATERAL / TACTICAL UNAVAILABLE (no --human-knots: human_present False on every token).  Fix: the frame check reads the human future from the
# sample's NAVSIM logs (--logs-root), the reader reads the human plan from the dump's own gt_future.  The verdict clauses do not read either (report-only).
# The original records stay as written: this run uses its own work dir, whose stage2/dumps is a SYMLINK to the eight finished dumps (no dump is re-run).
set -u
MODE="${1:-dry}"
T=/home/nvidia/r8ns/nt/launch_tree_r10rl_d3e50e9a3666
W0=/home/nvidia/r8ns/nt/r10rl_kit/d3e50e9a3666
W=/home/nvidia/r8ns/nt/r10rl_kit/d3e50e9a3666_fix3b
export TREE_LAUNCH=$T
cd /home/nvidia/r8ns/nt/r10rl_kit || exit 2
. /home/nvidia/r8ns/nt/r10rl_kit/thor_r10rl_pilot_env.sh || { echo "ZZS2FIXB env FAILED"; exit 2; }
N=/home/nvidia/r8ns/navtrain
export R10RL_S2_SAMPLE_LOGS=$N/navsim_logs/trainval R10RL_S2_SAMPLE_METRIC_CACHE=$N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample
mkdir -p $W/stage2
[ -e $W/stage2/dumps ] || ln -s $W0/stage2/dumps $W/stage2/dumps
S2SH=/home/nvidia/r8ns/nt/r10rl_kit/s2kit_fix3b/r10rl_stage2.sh      # its folder holds the fixed r10rl_famext_frame.py and r10rl_read.py (KIT = HERE)
ARGS=(--code $T --commit d3e50e9a36669aab680565f91c0c5dd69e46eb94 --work $W --run-dir /home/nvidia/r8ns/nt/runs/nt-r10rl-s0
      --rl-ckpt /home/nvidia/r8ns/nt/runs/nt-r10rl-s0/probe_1422/ckpt_ema_1422.pt --rl-config /home/nvidia/r8ns/nt/r10rl_kit/bridge_config_r10rl_split.json
      --frame-n 200 --tol-m 0.10)
if [ "$MODE" = live ]; then
  bash $S2SH frame "${ARGS[@]}" --go-file $W0/stage2/PI_GO_R10RL_READS_20261221.txt; rcf=$?
  echo "ZZS2FIXB frame rc=$rcf"
  if [ "$rcf" = 0 ]; then bash $S2SH read "${ARGS[@]}" --go-file $W0/stage2/PI_GO_R10RL_READS_20261221.txt
  else bash $S2SH read "${ARGS[@]}" --no-frame-check --go-file $W0/stage2/PI_GO_R10RL_READS_20261221.txt; fi
  echo "ZZS2FIXB read rc=$?"
else
  bash $S2SH --dry-run frame "${ARGS[@]}"; bash $S2SH --dry-run read "${ARGS[@]}"
fi
echo "ZZS2FIXB done"
