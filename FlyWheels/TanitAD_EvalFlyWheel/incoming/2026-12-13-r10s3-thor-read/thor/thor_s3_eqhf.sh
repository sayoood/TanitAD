#!/bin/bash
# thor_s3_eqhf.sh <0|1> [--dry] -- card sec. 6.3 C-EQHF, ON THOR (validation only, never quoted): H and F of ONE training-seed pair are paired under ONE eval tree.
#   SAME launch commit  -> nothing to do (SAME_TREE, ZZR10EQHF_SAME_TREE); the dev-box reader (r10_s3.check_eqhf) accepts that without a record.
#   DIFFERENT commits   -> R10-H's own EMA-21,837, with R10-H's OWN config.json, is re-rolled UNDER R10-F's tree on SMOKE20 (the S3 launcher, tgp export on) and code/eq_a1xc.py compares the plan of all 20 tokens,
#                          both seeds, with the rows of R10-H's OWN Thor read (job dir r10s3h_s<seed>, tag r3h_SMOKE20) at <= 1e-4 m. The record is $THOR_ROOT/r10s3f_s<seed>/eqhf/EQ_A1XC.json (schema eq_a1xc-1,
#                          tree_commit = F's), the file r10_read.py pair_hf --eqhf-json takes. Needs H's navtest SMOKE20 roll first (thor_s3_nt.sh h <seed> has run).
# HAND-WRITTEN. Needs NO go file (SMOKE20 is validation only; the launcher waives the go for SMOKE20). Markers: ZZREFUSE_<why> | ZZROLLED_eqhf_<c12>_SMOKE20 | ZZR10EQHF_SAME_TREE | ZZR10EQHF_PASS_S<seed> | ZZR10EQHF_FAIL_S<seed>
set -u
TS=${1:-}
case "$TS" in 0|1) ;; *) echo "ZZREFUSE_bad_train_seed '$TS' (usage: thor_s3_eqhf.sh <0|1> [--dry])"; exit 9;; esac
export THOR_JOB=r10s3f THOR_TSEED=$TS THOR_SUB=eqhf THOR_EQ=2 THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit3}; RUNNER=thor_s3_eqhf_$TS
. $THOR_KIT/thor_common.sh
. $K/thor_queue.sh; . $K/thor_prep3.sh; . $K/thor_s3_lib.sh
shift 1; pc_args "$@"
eval "HC=\${S3_COMMIT_H${TS}:-}"; FC=$THOR_TREE_COMMIT
echo "thor_s3_eqhf start $(date -u +%FT%TZ) seed=$TS h_commit=${HC:0:12} f_commit=${FC:0:12} dry=$DRY"
tq_trainer_check
pc_shim
{ [ -n "$HC" ] && [ -n "$FC" ]; } || refuse ZZREFUSE_no_arm_tree_commit "S3_COMMIT_H$TS / S3_COMMIT_F$TS are not both pinned in s3_pins.env (the MM pins them)" 10
if [ -n "$HC" ] && [ "$HC" = "$FC" ]; then echo "ZZR10EQHF_SAME_TREE seed=$TS commit=$FC (H and F were launched from ONE commit: paired under one tree by construction; nothing rolled)"; pc_end; exit 0; fi
EQSTEP=21837; CK=$THOR_HRUN/ckpt_ema_$EQSTEP.pt
EQTAG=eqhf_${FC:0:12}; RUNNER=${RUNNER}_${FC:0:12}
BANKED=$THOR_ROOT/r10s3h_s$TS/navtest/r3h_SMOKE20/bridge_navtest; NEWD=$X23/navtest/${EQTAG}_SMOKE20/bridge_navtest; EQJ=$X23/EQ_A1XC.json
HMD5L=$THOR_ROOT/r10s3h_s$TS/thor_md5_nt_$EQSTEP.txt
tp_pin
tp_tree
tp_batt
[ -s "$CFG" ] && [ "$CFG" = "$THOR_HRUN/config.json" ] || refuse ZZREFUSE_eqhf_config "C-EQHF re-rolls R10-H with R10-H's OWN config ($THOR_HRUN/config.json), env gives '$CFG'" 10
for a in R8_LEGAL R8_LEGAL_s1; do [ -s $BANKED/rows_$a.jsonl ] || refuse ZZREFUSE_missing_banked_rows "$BANKED/rows_$a.jsonl (R10-H's own SMOKE20 roll: run thor_s3_nt.sh h $TS first)" 10; done
HM5=$(sed -n 's/^\([0-9a-f]\{32\}\)  .*ckpt_ema_21837\.pt$/\1/p' $HMD5L 2>/dev/null | head -1)
[ ${#HM5} = 32 ] || refuse ZZREFUSE_md5_not_in_list "$HMD5L has no md5 line for R10-H's ckpt_ema_21837.pt (its own navtest read records it)" 10
if [ $DRY = 1 ]; then echo "DRY_CHECK md5 of $CK == the md5 R10-H's own read recorded in $HMD5L"; else [ "$(md5sum $CK 2>/dev/null | cut -c1-32)" = "$HM5" ] || refuse ZZREFUSE_md5_pair "$CK md5 != the one R10-H's own read recorded ($HM5)" 10; fi
for f in $PREP/smoke20_tokens.json $PREP/G1_CHECK.json $C/thor/r8ns_bridge_wrap.py $CK $PY $K/eq_a1xc.py $K/thor_s3_navtest_read.sh $K/r10_s3_tgpseam.py; do pc_need "$f" ZZREFUSE_missing_input; done
tq_queue_chains; [ $DRY = 1 ] || tq_trainer_check
pc_gpu_info; pc_do "mkdir -p $X23/navtest"
pc_roll_nt() {
  local tag=$1 ck=$2 md5=$3 knock=$4 mode=$5 out
  out=$X23/nt_${tag}_${mode}.out
  pc_nt_preflight "$ck" "$md5" "$knock" "$mode"
  pc_do "bash $K/thor_s3_navtest_read.sh $tag $ck $md5 $knock $mode > $out 2>&1"
  pc_assert_grep "ZZNAVTESTDONE_$tag" "$out" "ZZFAIL_roll_${tag}_$mode"
  pc_emit "ZZROLLED_${tag}_$mode"
}
if stage_done smoke; then echo "SKIP smoke"; else pc_roll_nt $EQTAG $CK $HM5 none SMOKE20; stage_mark smoke; fi
pc_do "python3 $K/eq_a1xc.py --banked-dir $BANKED --new-dir $NEWD --tree-commit $FC --out $EQJ > $X23/eq_a1xc.out 2>&1"
if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\"verdict\": *\"PASS\"' $EQJ   [else ZZR10EQHF_FAIL_S$TS]"
elif grep -qE '"verdict": *"PASS"' $EQJ 2>/dev/null; then pc_emit "ZZR10EQHF_PASS_S$TS $(date -u +%FT%TZ)"
else echo "ZZR10EQHF_FAIL_S$TS (see $EQJ and $X23/eq_a1xc.out): H and F of this pair are NOT paired under one tree; the H - F pairing is refused (card sec. 6.3 C-EQHF)"; tail -n 5 $X23/eq_a1xc.out 2>/dev/null; exit 21; fi
pc_end
