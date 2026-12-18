#!/bin/bash
# MM 4a3d05 2026-12-18: R10-RL launch gate on d3e50e9a, re-run WITH --eval-remap-overrides (stack/ops/refcv8nt_eval_remap_thor.json), the option
# every other NT prelaunch passes and r10rl_prelaunch.sh lacked (first gate 13:14Z: G-EVAL FAIL, the loader refused the 6 NT file names; that gate dir
# is kept as gate_fail_noevalremap_20261218). Same args, GPU lock and verdict read as r10rl_prelaunch.sh st_gate.
# PI gate go: GO_R10RL_GATE_20261216.txt ("Yes up to 8.5"). Last line ZZR10RLREGATE-<PASS|NOPASS|STOP>.
export TREE_LAUNCH=/home/nvidia/r8ns/nt/launch_tree_r10rl_d3e50e9a3666
set +u; . /home/nvidia/r8ns/nt/r10rl_kit/thor_r10rl_pilot_env.sh; rc=$?; set -u
[ "$rc" = 0 ] && [ -n "${R7CODE:-}" ] || { echo "ZZR10RLREGATE-STOP env rc $rc"; exit 2; }
PY=/home/nvidia/venvs/tanitad-train/bin/python
W=/home/nvidia/r8ns/nt/r10rl_kit/a5da9bdec533
NTD=/home/nvidia/r8ns/nt
[ -s "$NTD/GO_R10RL_GATE_20261216.txt" ] || { echo "ZZR10RLREGATE-STOP no gate go"; exit 2; }
[ ! -e "$W/gate" ] || { echo "ZZR10RLREGATE-STOP $W/gate exists (move the earlier gate dir aside first)"; exit 2; }
cd "$NTD" || exit 2
exec 9>/home/nvidia/refcv7_post/thor_gpu.lock; echo "waiting for the Thor GPU lock (<= 2 h)"; flock -w 7200 9 || { echo "ZZR10RLREGATE-STOP lock held 2 h"; exit 4; }
NAPPS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')"
[ "$NAPPS" = 0 ] || { echo "ZZR10RLREGATE-STOP the GPU is not empty under the lock ($NAPPS)"; exit 4; }
export R7_GPU_LOCK="$W/r10rl_gpu_token.lock"
TOK="$("$PY" -c "import sys; sys.path.insert(0, sys.argv[1]); import gpu_lock; print(gpu_lock.acquire('r10rl-kit', 0, log=lambda m: None) or 'NONE')" "$R7CODE" 9>&- 2>/dev/null | tail -n 1)"
[ -n "$TOK" ] && [ "$TOK" != NONE ] || { echo "ZZR10RLREGATE-STOP no gpu_lock token"; exit 4; }
export R10RL_GPU_LOCK_TOKEN="$TOK"
release() { "$PY" -c "import sys; sys.path.insert(0, sys.argv[1]); import gpu_lock; gpu_lock.release(sys.argv[2])" "$R7CODE" "$TOK" >/dev/null 2>&1 9>&-; }
trap release EXIT
mkdir -p "$W/gate"
"$PY" "$TREE_LAUNCH/stack/scripts/launch_gate.py" run --profile r10rl --stage thor --tree "$TREE_LAUNCH" \
  --commit d3e50e9a36669aab680565f91c0c5dd69e46eb94 --argv-file "$W/final/nt-r10rl-s0.argv.json" --out-dir "$W/gate" --eval-kit /home/nvidia \
  --suite-verdict "$NTD/suite_d3e50e9a3666/suite_bound.json" --pi-cost-approval "$NTD/pi_cost_approval_nt-r10rl-s0_20261216.json" \
  --import-evidence "$NTD/devbox_evidence_d3e50e9a3666_nt-r10rl-s0" \
  --eval-remap-overrides "$TREE_LAUNCH/stack/ops/refcv8nt_eval_remap_thor.json" 9>&-
echo "gate rc $?"
ls "$W/gate/PASS_d3e50e9a3666.json" "$W/gate/FAIL_d3e50e9a3666.json" 2>/dev/null
if [ -s "$W/gate/PASS_d3e50e9a3666.json" ]; then echo ZZR10RLREGATE-PASS; else echo ZZR10RLREGATE-NOPASS; fi
