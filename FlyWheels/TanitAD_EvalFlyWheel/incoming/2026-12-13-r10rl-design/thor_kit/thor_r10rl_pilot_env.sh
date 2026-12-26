#!/bin/bash
# R10-RL pilot: the Thor input wiring for stack/scripts/r10rl_prelaunch.sh (MM 2026-12-16).  SET TREE_LAUNCH FIRST, then SOURCE this:
#   TREE_LAUNCH=<shipped tree with FlyWheels suites>; SHA_LAUNCH=<its 40-hex commit>; . thor_r10rl_pilot_env.sh
#   bash $TREE_LAUNCH/stack/scripts/r10rl_prelaunch.sh STAGE --code $TREE_LAUNCH --commit $SHA_LAUNCH --go-file F ...
# The tree must carry the FlyWheels suites boot8.py imports (thor_kit/ship_r10rl_tree.sh ships them; the gate hashes only stack/ + taniteval/).
# ⚠ thor_r10rl_env.sh defines C, N, P, R, IN, CK, CFG, TREE: never name your own commit or tree variable after any of them.
# v2 (D-R10RL-THORWIRE-1), three defects of v1 found before any GPU stage:
#   1. R10RL_IN_POOL was `ls -d $IN/pool/* | head -1` = pool_inputs_20000.json.gz (the stage-0 inputs file), NOT the 91,042-token pool list.
#   2. the bridge env boot8.py needs (TANITAD_REPO, R8_LAUNCH_TREE, R8_EVAL_KIT, R8_BATTERY_CODE, TANITAD_R10_EVAL_RANK) was never set.
#   3. R7CODE pointed into the stage-0 tree; it is now the launch tree's own refcv7 code (gpu_lock.py).
# NO scipy overlay on PYTHONPATH: the label workers (navsim-cpu, py3.9) inherit it and import scipy from their own venv.
[ -n "${TREE_LAUNCH:-}" ] && [ -d "$TREE_LAUNCH/stack" ] || { echo "thor_r10rl_pilot_env.sh: set TREE_LAUNCH (the shipped tree) before sourcing"; return 2 2>/dev/null || exit 2; }
[ -d "$TREE_LAUNCH/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code" ] || { echo "thor_r10rl_pilot_env.sh: $TREE_LAUNCH has no FlyWheels suites (ship it with ship_r10rl_tree.sh)"; return 2 2>/dev/null || exit 2; }
KITDIR=${KITDIR:-/home/nvidia/r8ns/nt/r10rl_kit}              # thor_r10rl_env.sh:85 reads KITDIR (set by thor_r10rl_stage0.sh only): unbound under set -u
. /home/nvidia/r8ns/nt/r10rl_kit/thor_r10rl_env.sh        # stage 0's env: CK (A1X-C ckpt_ema_21837), IN (r10rl_in), CFG (bridge config), R10CODE, BATT
export R10RL_IN_INIT=$CK
export R10RL_IN_POOL=$IN/pool_full/POOL_TOKENS_91042.json                             # 91,042 tokens = refcv10_rl_train.POOL_N
export R10RL_IN_HOLD=$IN/hold/RL_HOLD_LOGS.txt
export R10RL_IN_HUMAN=$IN/human/pool_human_knots_91042.json                           # {token: [8,2]} for all 91,042 pool tokens (sha256 87b43e7a.. = its build report); v1 named the FOLDER and the fill refused
export R10RL_IN_ROW9=$IN/human/pool_human_fail_tokens_91042.json                     # sha256 750b01b4.. = R10RL_ROW9_SHA256
export R10RL_IN_PROBE_TOKENS=/home/nvidia/r8ns/nt/r10rl_probe_in/R10RL_PROBE_TOKENS.json # sha256 69e96913.. (D-R10RL-PROBESET-1)
export R10RL_IN_METRIC_CACHE=/home/nvidia/r8ns/navtrain_full/metric_cache_navtrain
export R10RL_IN_PDM_CODE_DIR=$R10CODE
export R10RL_IN_PROBE_CODE=$TREE_LAUNCH/stack/scripts                                   # r10rl_probe.py + probe_bridge.json (in git)
export R10RL_BRIDGE_CONFIG=$CFG
export R7CODE=$TREE_LAUNCH/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code   # gpu_lock.py
export TANITAD_REPO=$TREE_LAUNCH R8_LAUNCH_TREE=$TREE_LAUNCH R8_EVAL_KIT=/home/nvidia R8_BATTERY_CODE=$BATT          # boot8.py (as stage 0)
export TANITAD_R10_EVAL_RANK=blended                                                      # the probe refuses without it; A1X-C has no R10 heads, so the key is A1X-C's own
export PYTHONPATH=$R7CODE                                                                  # the kit prepends the tree's stack, stack/scripts, taniteval
export PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=6 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
