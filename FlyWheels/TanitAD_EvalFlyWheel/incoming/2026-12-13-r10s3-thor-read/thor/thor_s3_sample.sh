#!/bin/bash
# thor_s3_sample.sh <h|f> <0|1> <18717|21837> [--dry] -- the arm's read on the registered navtrain SELECTION SAMPLE (2,089 tokens, 30 logs), ONE EMA snapshot, both inference seeds, ON THOR. NEVER navtest.
# This is the read of the CONVERGENCE GUARD (card sec. 3.2: slope = mean-PDMS(EMA 21,837) - mean-PDMS(EMA 18,717), per training-seed pair; threshold = the S3 reads' own sample F_inf).
# HAND-WRITTEN runner; its roll / score scripts are DERIVED (thor_s3_roll_sample.sh from A1X-C's a1xc_roll_sample.sh, thor_s3_score_sample.sh from a1xc_score_sample.sh: A1's pinned selection reader,
# build_thor_s3_scripts.py). The roll uses the plain bridge wrapper (no tgp export: the guard reads PDMS only), under the arm's OWN tree and config.json.
# Needs, placed by the MM and never written here: $THOR_ACK = $NTD/AMENDMENT_ACK_THOR_R10S3SAMPLE.txt, the sealed card + sha (s3/), the finished run (C-RUN, stop-at-step aware).
#   cd $THOR_ROOT; nohup setsid bash $THOR_KIT/thor_s3_sample.sh h 0 21837 > thor_s3_sample_h0_21837.out 2>&1 < /dev/null &        (or through thor_run_queue3.sh)
# Markers: ZZREFUSE_<why> | ZZWROLLED_<tag>_<arm> | ZZSCORED_r8sel_<tag>_<arm> | ZZFAIL_<stage> | ZZS3SAMPLE_DONE_<ARM>_S<seed> step=<step> backend=thor
set -u
ARG=${1:-}; TS=${2:-}; STEP=${3:-}
case "$ARG" in h|f) ;; *) echo "ZZREFUSE_bad_arm '$ARG' (usage: thor_s3_sample.sh <h|f> <0|1> <18717|21837> [--dry])"; exit 9;; esac
case "$TS" in 0|1) ;; *) echo "ZZREFUSE_bad_train_seed '$TS' (usage: thor_s3_sample.sh <h|f> <0|1> <18717|21837> [--dry])"; exit 9;; esac
case "$STEP" in 18717|21837) ;; *) echo "ZZREFUSE_bad_step '$STEP' (the guard's two snapshots: 18717 | 21837)"; exit 9;; esac
export THOR_JOB=r10s3$ARG THOR_TSEED=$TS THOR_SUB=sample THOR_MD5_STEP=$STEP THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit3}; RUNNER=thor_s3_sample_${ARG}${TS}_$STEP
. $THOR_KIT/thor_common.sh
. $K/thor_queue.sh; . $K/thor_prep3.sh; . $K/thor_s3_lib.sh
shift 3; pc_args "$@"
TAGS=${THOR_TAG}_$STEP; MCACHE=$N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample
echo "thor_s3_sample start $(date -u +%FT%TZ) arm=$THOR_JOB seed=$THOR_TSEED step=$STEP dry=$DRY"
tq_trainer_check
[ -s $THOR_ACK ] || refuse ZZREFUSE_no_go_ack "$THOR_ACK (the MM writes it with the PI's read go; this runner never does)" 10
s3_card_sealed
pc_shim
s3_run_finished
CK=$THOR_RUN/ckpt_ema_$STEP.pt
pc_need $CK ZZREFUSE_missing_ckpt
s3_arm_prep
for f in $SAMPLE $SAMPLE_INP $SAMPLE_BANK/index.json $MCACHE $C/navtrain/navtrain_cache_score.py $C/thor/r8ns_bridge_wrap.py $K/thor_s3_roll_sample.sh $K/thor_s3_score_sample.sh $PY; do
  pc_need "$f" ZZREFUSE_missing_input
done
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || refuse ZZREFUSE_disk_lt15G "" 12
tq_queue_chains; [ $DRY = 1 ] || tq_trainer_check
pc_gpu_info; pc_do "mkdir -p $X23/sample"
if stage_done roll; then echo "SKIP roll"; else
  pc_do "bash $K/thor_s3_roll_sample.sh $TAGS $CK R8_LEGAL,R8_LEGAL_s1 > $X23/sample/roll_$TAGS.out 2>&1"
  for A in R8_LEGAL R8_LEGAL_s1; do pc_assert_grep "ZZWROLLED_${TAGS}_$A" $X23/sample/roll_$TAGS.out ZZFAIL_roll_$A; done
  stage_mark roll
fi
for A in R8_LEGAL R8_LEGAL_s1; do
  if stage_done score_$A; then echo "SKIP score_$A"; continue; fi
  pc_do "bash $K/thor_s3_score_sample.sh $TAGS $A > $X23/sample/score_${TAGS}_$A.out 2>&1"
  pc_assert_grep "ZZSCORED_r8sel_${TAGS}_$A" $X23/sample/score_${TAGS}_$A.out ZZFAIL_score_$A
  pc_assert_grep '"status": *"PASS"' $X23/sample/scores/r8sel_${TAGS}_$A/r8sel_${TAGS}_$A.counts.json ZZFAIL_counts_$A
  pc_emit "ZZSCORED_r8sel_${TAGS}_$A"
  stage_mark score_$A
done
pc_do "echo \"ZZS3SAMPLE_DONE_${THOR_JOBU} step=$STEP backend=thor $(date -u +%FT%TZ)\" | tee -a $THOR_X/THOR_MARKERS.txt"
pc_emit "ZZS3SAMPLE_DONE_${THOR_JOBU} step=$STEP backend=thor"
pc_end
