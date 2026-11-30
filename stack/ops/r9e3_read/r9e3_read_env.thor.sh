#!/usr/bin/env bash
# r9e3_read_env.thor.sh -- concrete Thor env pins for r9e3_roll.sh.  usage:  source r9e3_read_env.thor.sh <commit of the frozen read tree, 12+ hex>
# NEW (E3-READ, 2026-11-29).  Every path marked [OK] was probed over ssh (`ls` / `cat`, read only) on 2026-11-29 while E3 was still training; [BUILD] = made by r9e3_make_read_tree.sh;
# [DECIDE] = a pin the MM must set or confirm; [MISS] = does not exist yet.  Sourcing this file does NOT make a real run startable (the E3 done-marker gates it).
COMMIT="${1:?usage: source r9e3_read_env.thor.sh <read-tree commit, 12+ hex>}"
R=/home/nvidia/r8ns/r9e3; E2=/home/nvidia/r8ns/r9e2
export R9E3_COMMIT="$COMMIT"
export R9E3_R9_RUN="$R/runs/r9e3-K2DC02"                              # [OK] E3's run dir; the done-marker is its summary.json ("done": true, "final_step": 73280); the weights are model_ema.pt
export R9E3_R8_RUN=/home/nvidia/refcv8_run/runs/refcv8-r101-s0        # [OK] refcv8: model_ema.pt (EMA 48,852; summary.json done true), config.json
export R9E3_OUT="${R9E3_OUT:-$R/runs/E3_READ}"                        # created by the roll
export R9E3_TREE="${R9E3_TREE:-$R/read_tree_${COMMIT:0:12}_e3}"      # [BUILD] r9e3_make_read_tree.sh; $R9E3_TREE.commit must start with $COMMIT (the roll checks)
export R9E3_SPLIT=/home/nvidia/r8ns/r9dump/DEV_HOLD_SPLIT.json       # [OK] (the roll checks sha256 ca5af020...)
export R9E3_S2=/home/nvidia/r8ns/perc8/inputs/s2_windows.json         # [OK]
export R9E3_LEAD_BLOCK="$E2/inputs/b1_eval_lead_block_k4_dt0p5_psync.npz"   # [OK] the block on the runs' pose-sync clock (as E2 after 2026-11-12); covers eval139
export R9E3_PF_CODE=/home/nvidia/r8ns/fanceil/code/pf/code            # [OK] roll_seed_r8_pf.py
export PF_R8_CODE=/home/nvidia/r8ns/code/batt                         # [OK] r8_repoint.py
export L1_PF_CODE="$R9E3_PF_CODE" L1_R8_CODE="$PF_R8_CODE"
export R9E3_GATES=/home/nvidia/r8ns/perc8/out/T_nosync/refcv8_det_presence_gates_train.json   # [OK] [DECIDE] ONE P=R gate file for BOTH arms, as the E2 reads did; no refcv9-own gate exists (see E3READ_TRACE.md)
export R9E3_REMAP="$R9E3_TREE/stack/ops/refcv8_eval_remap_a2_thor.json"   # [BUILD] the landed Thor remap, inside the tree
export PF_NF_HOLD="$R9E3_TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-20-refcv8-nav-feed-fix"   # [BUILD]
export R8_EVAL_KIT=/home/nvidia                                       # [OK] Thor's data/ is the kit layout
export R9E3_LIFT_VALID=/home/nvidia/r8ns/r9e1/read_v3/LIFT_VALID_M1.npz   # [OK] 19,662 B, arm-independent
export R9E3_MAP_GT_ROOT="$E2/inputs/sam3_gt_v3_eval"                  # [OK] 141 files, sha-verified at E2
export R9E3_BASE_CWD="$E2/inputs/basecwd"                             # [OK] the three refcv5cmp baseline dumps the battery parent demands (r9e2_roll.sh HAZARD)
export R9E3_FLOOR_TABLE="${R9E3_FLOOR_TABLE:-$R/floor_table/FLOOR_S2_eval139_corrclock.npz}"   # [MISS until copied from the dev box] the CORRECTED-clock ego-only-floor table (hold_r9_w5_floorclock; sha256 d5bc28ed..., pinned in r9e3_roll.sh); the roll builds the floor dump from it and its own R8 dump after the R8 roll
export R9E3_V72_LABELS=/home/nvidia/data/v72/labels/s2_labels_v7.2_eval.jsonl.gz   # [OK] STRATEGIC in full (PI 2026-11-16); sha256 78d908f0... = the banked v7.2 eval release (pinned in r9e3_roll.sh, probed 2026-11-30)
# [DECIDE] unset on purpose (see E3READ_TRACE.md): R9E3_DRV_LEVEL (MAP-4 threshold), R9E3_OWN_PLANES_R8 (R9E3_FLOOR_DUMP_ROOT is an OUTPUT dir now: default $R9E3_OUT/floor_dump)
