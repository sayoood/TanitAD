#!/bin/bash
# DERIVED FOR THE R10-SCR-SELFIX READ by code/build_selfix_scripts.py from the attribution kit's pod/pod_r10_attr_eq.sh (named edits only; see EDITS there). Do not hand-edit.
# DERIVED FOR THE R10-SCR ATTRIBUTION READ by code/build_attr_scripts.py from the arm-read kit's pod/pod_r10_eq.sh (named edits only; see EDITS there). Do not hand-edit.
# pod_r10_eq.sh <arm> [--dry] -- MM RULING D8(d): the EQ-A1XC equivalence control (VALIDATION ONLY, never quoted as a result). Hand-written (not derived), like pod_r10_nt.sh.
#   Re-rolls A1X-C's banked-step EMA (ckpt_ema_21837.pt) on the SMOKE20 tokens with A1's BRIDGE config UNDER THE ARM'S TREE ($R10TREE, R10_EQ_A1XC=1 in pod/r10_env.sh),
#   then code/eq_a1xc.py compares the emitted plan of every one of the 20 tokens, at both inference seeds (R8_LEGAL, R8_LEGAL_s1), with A1X-C's banked
#   x4c/navtest/xc_SMOKE20 rows: PASS = max abs <= 1e-4 m. PASS -> the arm may be paired against A1X-C's banked read as sealed (D2). FAIL -> the code drift
#   fb47a583 -> the arm's commit moves A1X-C's own plan; the arm may NOT be paired against the banked read; A1X-C must be re-read on the arm's tree first (a new PI go).
#   cd $R10X; nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_r10_eq bash /workspace/r8ns/x2x3kit/r10/pod_r10_eq.sh <arm> > pod_r10_eq.out 2>&1 < /dev/null &
# Writes ONLY under $R10X/eq_a1xc (never x2x3, never x4c, never the arm's read dirs). Needs: the arm's tree (pod/r10_tree_install.sh), A1X-C's own read done (ZZNT_ALL_DONE, chosen=21837),
# A1X-C's md5 list (a1xc/a1xc_md5.txt) and A1X-C's EMA checkpoint on the pod. The EQ roll needs NO go file (SMOKE20 is validation only; the launcher waives the go for SMOKE20).
# Markers: ZZREFUSE_<why> | ZZROLLED_eq_<c12>_SMOKE20 | ZZR10EQ_PASS_<ARM> | ZZR10EQ_FAIL_<ARM> | ZZFAIL_<stage>
set -u
SX=${1:-}; case "$SX" in sv|sp) ;; *) echo "ZZREFUSE_bad_selfix_arm '$SX' (usage: pod_r10_selfix_eq.sh <sv|sp> [--dry])"; exit 9;; esac
export SELFIX_ARM=$SX; shift                             # EQ-A1XC runs in THIS arm's mode (A1X-C has no heads: every mode is the identity on it, and the plans must not move)
ARG_ARM=r10scr; export R10_ARM=$ARG_ARM R10_EQ_A1XC=1
RUNNER=pod_r10_selfix_eq_$SX
. /workspace/r8ns/x2x3kit/r10/pod_common_r10selfix.sh
pc_args "$@"
echo "pod_r10_eq start $(date -u +%FT%TZ) arm=$R10_ARM eq=$R10_EQ_A1XC dry=$DRY tree=$R10TREE"
pc_shim
EQSTEP=21837                                           # A1X-C's read step (sealed SELECTION_A1XC.json chosen_step); D8 names this checkpoint
A1XC_RUN=$NTD/runs/nt-a1x-cont-s0; CK=$A1XC_RUN/ckpt_ema_$EQSTEP.pt; MD5L=$PK/a1xc/a1xc_md5.txt
EQTAG=eq_${R10_TREE_COMMIT:0:12}_selfix; RUNNER=${RUNNER}_${R10_TREE_COMMIT:0:12}    # the tag and the stage marker carry the tree commit: a roll dir from another tree is never resumed
BANKED=$A1XC_X4C/navtest/xc_SMOKE20/bridge_navtest; NEWD=$X23/navtest/${EQTAG}_SMOKE20/bridge_navtest; EQJ=$X23/EQ_A1XC.json
[ -n "$R10_TREE_COMMIT" ] || refuse ZZREFUSE_no_arm_tree_commit "$R10_ARM has no pinned launch commit in pod/r10_env.sh (D8)" 10
TC=$(awk 'NR==1{print $1}' $R10TREE/TREE_COMMIT.txt 2>/dev/null)
{ [ -n "$TC" ] && [ "$TC" = "$R10_TREE_COMMIT" ]; } || refuse ZZREFUSE_arm_tree "$R10TREE/TREE_COMMIT.txt first field '$TC' != pinned $R10_TREE_COMMIT" 10
[ "$CFG" = "$A1_BRIDGE_CFG" ] || refuse ZZREFUSE_eq_config "EQ-A1XC must use A1's bridge config ($A1_BRIDGE_CFG), env gives $CFG" 10
grep -q ZZNT_ALL_DONE $A1XC_X4C/pod_a1xc_nt.out 2>/dev/null || refuse ZZREFUSE_a1xc_read_not_done "$A1XC_X4C/pod_a1xc_nt.out has no ZZNT_ALL_DONE" 9
for a in R8_LEGAL R8_LEGAL_s1; do pc_need $BANKED/rows_$a.jsonl ZZREFUSE_missing_banked_rows; done
pc_need $MD5L ZZREFUSE_no_md5_list
MD5=""; [ -s $MD5L ] && MD5=$(grep "ckpt_ema_$EQSTEP.pt" $MD5L | cut -c1-32) || MD5=0000000000000000000000000000dry0
[ ${#MD5} = 32 ] || refuse ZZREFUSE_md5_not_in_list "ckpt_ema_$EQSTEP.pt in $MD5L" 10
for f in $PREP/shard_k0of4.json $PREP/smoke20_tokens.json $X/controls/STOP_navtest.csv $C/thor/r8ns_bridge_wrap.py $CK $PY $K/eq_a1xc.py; do pc_need "$f" ZZREFUSE_missing_input; done
pc_gpu_info; pc_do "mkdir -p $X23/navtest"
if stage_done smoke; then echo "SKIP smoke"; else pc_roll_nt $EQTAG $CK $MD5 none SMOKE20; stage_mark smoke; fi
pc_do "python3 $K/eq_a1xc.py --banked-dir $BANKED --new-dir $NEWD --tree-commit $R10_SELFIX_TREE_ID --out $EQJ > $X23/eq_a1xc.out 2>&1"
if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\"verdict\": *\"PASS\"' $EQJ   [else ZZR10EQ_FAIL_${R10_ARMU}]"
elif grep -qE '"verdict": *"PASS"' $EQJ 2>/dev/null; then pc_emit "ZZR10EQ_PASS_${R10_ARMU} $(date -u +%FT%TZ)"
else echo "ZZR10EQ_FAIL_${R10_ARMU} (see $EQJ and $X23/eq_a1xc.out): the arm may NOT be paired against A1X-C's banked read; A1X-C must be re-read on this tree first (a new PI go)"; tail -n 5 $X23/eq_a1xc.out 2>/dev/null; exit 21; fi
pc_end
