#!/bin/bash
# DERIVED FOR THE S3 READS ON THOR by code/build_thor_s3_scripts.py from 2026-12-13-thor-navtest-read/thor/thor_r10_eq.sh (git blob 30d58f76d3570ea2ad31e38b2888d8de413a7222; named, counted edits; see EDITS there). Do not hand-edit.
# The source text below is kept as it was except those edits; remaining mentions of the pod / B_POD / R10-BEV / A1 in comments are history, not behaviour.
# thor_r10_eq.sh <r10bev|r10wps> [--dry] -- MM D8(d): the EQ-A1XC equivalence control, ON THOR (validation only, never quoted). Ported from pod_r10_eq.sh.
#   Re-rolls A1X-C's ckpt_ema_21837.pt on the SMOKE20 tokens with A1's BRIDGE config UNDER THE ARM'S TREE, then code/eq_a1xc.py compares the emitted plan of all 20 tokens, both seeds, with the rows of
#   THIS kit's own A1X-C Thor roll (job 1, `$A1XC_THOR/navtest/xc_SMOKE20`: SAME backend, so the 1e-4 m bar is the sealed one, unchanged). PASS -> the arm is paired against the Thor A1X-C read
#   (D2). FAIL -> the code drift fb47a583 -> the arm's commit moves A1X-C's own plan: the arm may NOT be paired; A1X-C must be re-read on the arm's tree first (a new PI go).
# Writes ONLY under $THOR_ROOT/<arm>/eq_a1xc. Needs NO go file (SMOKE20 is validation only; the launcher waives the go for SMOKE20).
# Markers: ZZREFUSE_<why> | ZZROLLED_eq_<c12>_SMOKE20 | ZZR10EQ_PASS_<ARM> | ZZR10EQ_FAIL_<ARM> | ZZFAIL_<stage>
set -u
ARG=${1:-}; TS=${2:-}
case "$ARG" in h|f) ;; *) echo "ZZREFUSE_bad_arm '$ARG' (usage: thor_s3_eq.sh <h|f> <0|1> [--dry])"; exit 9;; esac
case "$TS" in 0|1) ;; *) echo "ZZREFUSE_bad_train_seed '$TS' (usage: thor_s3_eq.sh <h|f> <0|1> [--dry])"; exit 9;; esac
export THOR_JOB=r10s3$ARG THOR_TSEED=$TS THOR_SUB=eq THOR_EQ=1 THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit3}; RUNNER=thor_s3_eq_${ARG}${TS}
. $THOR_KIT/thor_common.sh
. $K/thor_queue.sh; . $K/thor_prep3.sh; . $K/thor_s3_lib.sh
shift 2; pc_args "$@"
echo "thor_r10_eq start $(date -u +%FT%TZ) arm=$THOR_JOB dry=$DRY tree=$THOR_TREE"
tq_trainer_check
pc_shim
EQSTEP=21837; CK=$A1XC_RUN/ckpt_ema_$EQSTEP.pt; MD5=$A1XC_CKPT_MD5
EQTAG=eq_${THOR_TREE_COMMIT:0:12}; RUNNER=${RUNNER}_${THOR_TREE_COMMIT:0:12}      # the tag and the stage marker carry the tree commit: a roll dir from another tree is never resumed
BANKED=$A1XC_THOR/navtest/xc_SMOKE20/bridge_navtest; NEWD=$X23/navtest/${EQTAG}_SMOKE20/bridge_navtest; EQJ=$X23/EQ_A1XC.json
tp_pin
tp_tree
tp_batt
[ "$CFG" = "$THOR_A1_BRIDGE_CFG" ] || refuse ZZREFUSE_eq_config "EQ-A1XC must use A1's bridge config ($THOR_A1_BRIDGE_CFG), env gives $CFG" 10
if grep -q ZZNT_ALL_DONE $A1XC_THOR/THOR_MARKERS.txt 2>/dev/null; then :; else tq_dep ZZREFUSE_a1xc_read_not_done "$A1XC_THOR/THOR_MARKERS.txt has no ZZNT_ALL_DONE (job 1 first)"; fi
for a in R8_LEGAL R8_LEGAL_s1; do [ -s $BANKED/rows_$a.jsonl ] || tq_dep ZZREFUSE_missing_banked_rows "$BANKED/rows_$a.jsonl"; done
md5c=$(md5sum $CK 2>/dev/null | cut -c1-32)
if [ $DRY = 1 ]; then echo "DRY_CHECK md5 of $CK == $A1XC_CKPT_MD5 (the sealed pod read's ckpt_md5; the launcher re-checks it before the roll)"; else [ "$md5c" = "$MD5" ] || refuse ZZREFUSE_md5_pair "$CK md5 '$md5c' != banked $MD5" 10; fi
for f in $PREP/shard_k0of4.json $PREP/smoke20_tokens.json $X/controls/STOP_navtest.csv $C/thor/r8ns_bridge_wrap.py $CK $PY $K/eq_a1xc.py; do pc_need "$f" ZZREFUSE_missing_input; done
tq_queue_chains; [ $DRY = 1 ] || tq_trainer_check
pc_gpu_info; pc_do "mkdir -p $X23/navtest"
if stage_done smoke; then echo "SKIP smoke"; else pc_roll_nt $EQTAG $CK $MD5 none SMOKE20; stage_mark smoke; fi
pc_do "python3 $K/eq_a1xc.py --banked-dir $BANKED --new-dir $NEWD --tree-commit $THOR_TREE_COMMIT --out $EQJ > $X23/eq_a1xc.out 2>&1"
if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\"verdict\": *\"PASS\"' $EQJ   [else ZZR10EQ_FAIL_${THOR_JOBU}]"
elif grep -qE '"verdict": *"PASS"' $EQJ 2>/dev/null; then pc_emit "ZZR10EQ_PASS_${THOR_JOBU} $(date -u +%FT%TZ)"
else echo "ZZR10EQ_FAIL_${THOR_JOBU} (see $EQJ and $X23/eq_a1xc.out): the arm may NOT be paired against the Thor A1X-C read; A1X-C must be re-read on this tree first (a new PI go)"; tail -n 5 $X23/eq_a1xc.out 2>/dev/null; exit 21; fi
pc_end
