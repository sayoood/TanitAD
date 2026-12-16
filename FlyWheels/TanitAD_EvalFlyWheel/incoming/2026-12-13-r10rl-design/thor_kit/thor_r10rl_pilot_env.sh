#!/bin/bash
# R10-RL pilot: the Thor input wiring for stack/scripts/r10rl_prelaunch.sh (MM 2026-12-16; verified by a --dry-run of `all` on Thor at 192fa4b2:
# every input resolved, ZZR10RLPRELAUNCH-all-DONEZZ, nothing written).  SOURCE it, then call the kit with the launch tree and commit:
#   . thor_r10rl_pilot_env.sh && bash $TREE_LAUNCH/stack/scripts/r10rl_prelaunch.sh STAGE --code $TREE_LAUNCH --commit $SHA_LAUNCH --go-file F ...
# Set TREE_LAUNCH and SHA_LAUNCH yourself (the pin commit's shipped tree).  ⚠ thor_r10rl_env.sh defines C, N, P, R, IN, CK, CFG, TREE:
# never name your own commit or tree variable after any of them (a dry run on 2026-12-16 handed the kit `C` = a folder as the commit).
. /home/nvidia/r8ns/nt/r10rl_kit/thor_r10rl_env.sh        # stage 0's env: CK (A1X-C ckpt_ema_21837), IN (r10rl_in), CFG (bridge config), R10CODE
export R10RL_IN_INIT=$CK
export R10RL_IN_POOL=$(ls -d $IN/pool/* | head -1)
export R10RL_IN_HOLD=$IN/hold/RL_HOLD_LOGS.txt
export R10RL_IN_HUMAN=$IN/human
export R10RL_IN_ROW9=$IN/human/pool_human_fail_tokens_91042.json                     # sha256 750b01b4.. = R10RL_ROW9_SHA256
export R10RL_IN_PROBE_TOKENS=/home/nvidia/r8ns/nt/r10rl_probe_in/R10RL_PROBE_TOKENS.json # sha256 69e96913.. (D-R10RL-PROBESET-1)
export R10RL_IN_METRIC_CACHE=/home/nvidia/r8ns/navtrain_full/metric_cache_navtrain
export R10RL_IN_PDM_CODE_DIR=$R10CODE
export R10RL_BRIDGE_CONFIG=$CFG
export R7CODE=/home/nvidia/r8ns/nt/r10rl_tree/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code   # gpu_lock.py (the launch tree has no FlyWheels/)
# R10RL_IN_PROBE_CODE: the launch tree's own stack/scripts -- set after TREE_LAUNCH:  export R10RL_IN_PROBE_CODE=$TREE_LAUNCH/stack/scripts
