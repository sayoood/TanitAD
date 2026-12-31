#!/bin/bash
# thor_s3_d1.sh <h|f> <0|1> [--dry] -- card sec. 6.3 C-D1 on the TRAINED arm at EMA 21,837 (X-TAC's K-CUT_D1 pattern, tac_probe --d1-scale 2 = every tactical-head parameter x2), ON THOR, 20 tokens, both inference seeds.
#   R10-F: the plan must be BIT-IDENTICAL (x3_identity_check --tol 0; ZZX3ID_PASS): its feeds are sealed constants, so no tactical-head parameter can reach the plan (D-1).
#   R10-H: the SAME intervention must MOVE the plan on >= 1 token (ZZX3ID_FAIL) = the positive control that the intervention reaches anything at all.
# Tokens: the first 20 of the registered navtrain sample (PROPOSED_CARD_EDITS: the card says "SMOKE20 tokens", which are NAVTEST tokens; this control touches no navtest).
# HAND-WRITTEN runner over the derived mechanism-check runner's own `--roll` sub-command (thor_s3_mech.sh), so it carries the same GPU lock, K0/KD controls, md5 hold and post-gate.
# Needs $THOR_ACK = $NTD/AMENDMENT_ACK_THOR_R10S3SAMPLE.txt (the MM writes it). Markers: ZZREFUSE_<why> | ZZXTROLLED_<tag> | ZZS3D1_PASS_F | ZZS3D1_MOVES_H | ZZS3D1_MUTATE_RED | ZZS3D1_DONE_<ARM>_S<seed>
set -u
ARG=${1:-}; TS=${2:-}
case "$ARG" in h|f) ;; *) echo "ZZREFUSE_bad_arm '$ARG' (usage: thor_s3_d1.sh <h|f> <0|1> [--dry])"; exit 9;; esac
case "$TS" in 0|1) ;; *) echo "ZZREFUSE_bad_train_seed '$TS' (usage: thor_s3_d1.sh <h|f> <0|1> [--dry])"; exit 9;; esac
export THOR_JOB=r10s3$ARG THOR_TSEED=$TS THOR_SUB=d1 THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit3}; RUNNER=thor_s3_d1_${ARG}${TS}
XK=${XK:-$THOR_KIT/xtac}
. $THOR_KIT/thor_common.sh
. $K/thor_queue.sh; . $K/thor_prep3.sh; . $K/thor_s3_lib.sh
shift 2; pc_args "$@"
SM=$X23/smoke20_tokens.json
echo "thor_s3_d1 start $(date -u +%FT%TZ) arm=$THOR_JOB seed=$THOR_TSEED dry=$DRY"
tq_trainer_check
[ -s $THOR_ACK ] || refuse ZZREFUSE_no_go_ack "$THOR_ACK (the MM writes it; this runner never does)" 10
s3_card_sealed
pc_shim
s3_run_finished
pc_need $THOR_RUN/ckpt_ema_$THOR_STEP.pt ZZREFUSE_missing_ckpt
s3_arm_prep
for f in $SAMPLE $SAMPLE_INP $XK/code/tac_probe.py $K/x2x3/x3_identity_check.py $K/thor_s3_mech.sh $PY; do pc_need "$f" ZZREFUSE_missing_input; done
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || refuse ZZREFUSE_disk_lt15G "" 12
tq_queue_chains; [ $DRY = 1 ] || tq_trainer_check
pc_gpu_info; pc_do "mkdir -p $X23"
if stage_done d1; then echo "SKIP d1"; else
  pc_do "$PY -c \"import json; t=sorted(json.load(open('$SAMPLE'))['tokens'])[:20]; json.dump({'tokens': t}, open('$SM','w'))\""
  pc_do "bash $K/thor_s3_mech.sh --roll OWN d1base $SM > $X23/roll_d1base.out 2>&1"
  pc_assert_grep 'ZZXTROLLED_d1base' $X23/roll_d1base.out ZZFAIL_roll_d1base
  pc_do "bash $K/thor_s3_mech.sh --roll OWN d1x2 $SM --d1-scale 2.0 > $X23/roll_d1x2.out 2>&1"
  pc_assert_grep 'ZZXTROLLED_d1x2' $X23/roll_d1x2.out ZZFAIL_roll_d1x2
  for A in R8_LEGAL R8_LEGAL_s1; do
    pc_do "$PY $K/x2x3/x3_identity_check.py --new $X23/roll_d1x2/bridge/rows_$A.jsonl --banked $X23/roll_d1base/bridge/rows_$A.jsonl --tol 0 --out $X23/D1_$A.json > $X23/D1_$A.log 2>&1"
    if [ "$ARG" = f ]; then pc_assert_grep 'ZZX3ID_PASS' $X23/D1_$A.log ZZFAIL_d1_f_plan_moved
    else pc_assert_grep 'ZZX3ID_FAIL' $X23/D1_$A.log ZZFAIL_d1_h_plan_did_not_move; fi
  done
  if [ "$ARG" = f ]; then pc_emit ZZS3D1_PASS_F; else pc_emit ZZS3D1_MOVES_H; fi
  # the checker's own deliberate-regression arm: a perturbed row must read FAIL (exit 3)
  pc_do "$PY $K/x2x3/x3_identity_check.py --new $X23/roll_d1x2/bridge/rows_R8_LEGAL.jsonl --banked $X23/roll_d1base/bridge/rows_R8_LEGAL.jsonl --tol 0 --out $X23/D1_MUTATE.json --mutate > $X23/D1_mutate.log 2>&1; mrc=\$?; [ \$mrc = 3 ] || { echo ZZFAIL_d1_mutation_arm_not_red; exit 3; }"
  pc_emit ZZS3D1_MUTATE_RED
  stage_mark d1
fi
pc_do "echo \"ZZS3D1_DONE_${THOR_JOBU} backend=thor $(date -u +%FT%TZ)\" | tee -a $THOR_X/THOR_MARKERS.txt"
pc_emit "ZZS3D1_DONE_${THOR_JOBU} backend=thor"
pc_end
