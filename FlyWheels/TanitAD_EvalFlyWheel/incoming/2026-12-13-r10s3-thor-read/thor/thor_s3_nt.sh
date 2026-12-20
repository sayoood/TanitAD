#!/bin/bash
# DERIVED FOR THE S3 READS ON THOR by code/build_thor_s3_scripts.py from 2026-12-13-thor-navtest-read/thor/thor_r10_nt.sh (git blob 76a039e54892b26cef574ab4ffa020ac3a4f2f91; named, counted edits; see EDITS there). Do not hand-edit.
# The source text below is kept as it was except those edits; remaining mentions of the pod / B_POD / R10-BEV / A1 in comments are history, not behaviour.
# thor_r10_nt.sh <r10bev|r10wps> [--dry] -- JOBS 2 and 3: the ONE navtest read of ONE EMA snapshot (21,837) of an R10 arm, ON THOR. Ported from pod_r10_nt.sh; refusals kept by name.
#   R10-BEV: the sealed read (PREREG_R10BEV.md blob f40878bd + AMENDMENT_B_THOR.md once the PI accepts it).   R10-WPS: DIAGNOSTIC only (MM D10): export R10_ADMIT_STOPPED=1 (thor_run_queue.sh does, and prints it).
#   1. SMOKE20 (validation only, never quoted)  GPU     2. FULL: R8_LEGAL + R8_LEGAL_s1, 12,146 tokens  GPU     3. scoring on the Thor CPU (tag rb | rw)  CPU
# The partner is THIS kit's Thor A1X-C read of the SAME step ($A1XC_THOR, job 1), never the pod's banked read (same-backend rule).
# THE GO: the arm's read needs the PI's go. The runner tests `[ -s $THOR_ACK ]` (thor_env.sh: $NTD/AMENDMENT_ACK_THOR_<ARM>.txt = /home/nvidia/r8ns/nt/AMENDMENT_ACK_THOR_R10BEV.txt); it never writes it.
# Markers: ZZREFUSE_<why> | ZZROLLED_<tag>_<mode> | ZZSCORED_r8nt_<tag>_<arm> | ZZFAIL_<stage> | ZZR10NT_ALL_DONE_<ARM>
set -u
ARG=${1:-}; TS=${2:-}
case "$ARG" in h|f) ;; *) echo "ZZREFUSE_bad_arm '$ARG' (usage: thor_s3_nt.sh <h|f> <0|1> [--dry])"; exit 9;; esac
case "$TS" in 0|1) ;; *) echo "ZZREFUSE_bad_train_seed '$TS' (usage: thor_s3_nt.sh <h|f> <0|1> [--dry])"; exit 9;; esac
export THOR_JOB=r10s3$ARG THOR_TSEED=$TS THOR_SUB=nt THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit3}; RUNNER=thor_s3_nt_${ARG}${TS}
. $THOR_KIT/thor_common.sh
. $K/thor_queue.sh; . $K/thor_prep3.sh; . $K/thor_s3_lib.sh
shift 2; pc_args "$@"
CH=$THOR_STEP
echo "thor_r10_nt start $(date -u +%FT%TZ) arm=$THOR_JOB tag=$THOR_TAG step=$CH dry=$DRY admit_stopped=${R10_ADMIT_STOPPED:-0}"
tq_trainer_check
# (1) the PI's go for THIS read (the MM writes it; no script of this kit does)
[ -s $THOR_ACK ] || refuse ZZREFUSE_no_go_ack "$THOR_ACK (the MM writes it with the PI's read go, ONE per read; never this script)" 10
s3_card_sealed
pc_shim
# (2) the arm's run: finished (BEV) or PI-stopped + opt-in (WPS diagnostic, D10); the checkpoint, the metrics, the zero-grad record
s3_run_finished   # card sec. 6.3 C-RUN (thor_s3_lib.sh): a --stop-at-step run AS THE SUPERVISOR RECORDS IT; replaces D1's `final_step == 24956` (every other unfinished run is refused by name)
CK=$THOR_RUN/ckpt_ema_$CH.pt
pc_need $CK ZZREFUSE_missing_ckpt
# (3) MM D1+D2: the control exists, was read at THIS step, ON THIS BACKEND
if grep -q ZZNT_ALL_DONE $A1XC_THOR/THOR_MARKERS.txt 2>/dev/null; then
  XCH=$(grep -oE 'chosen=[0-9]+' $A1XC_THOR/THOR_MARKERS.txt | head -1 | cut -d= -f2)
  [ "$XCH" = "$CH" ] || refuse ZZREFUSE_step_not_the_control_step "arm step $CH != the step the Thor A1X-C read used ('$XCH') (MM D2)" 9
else tq_dep ZZREFUSE_a1xc_read_not_done "$A1XC_THOR/THOR_MARKERS.txt has no ZZNT_ALL_DONE (job 1, the SAME-BACKEND comparator, must be read first)"; fi
# (4) MM D8: the arm's OWN tree (pinned launch commit), config, battery dir, md5 record
tp_pin
tp_tree
tp_batt
[ -s "$CFG" ] || refuse ZZREFUSE_arm_config "$CFG (the arm's own run-dir config.json; never A1's bridge config)" 10
tp_md5; MD5=$THOR_CKPT_MD5
# (4b) D8(e): every file the arm's recorded eval override names exists and is non-empty (this disk: nothing to md5-pair)
s3_d8e_check   # D8(e), bash only (thor_s3_lib.sh): same checks as the first kit's inline block, without starting python
# (5) D8(c) reachability on the BUILT model (CPU, before any roll): r10_reach_thor.py = the pod's r10_reach.py + a check for R10-BEV (which had none). Artifact assertion, never an rc.
pc_do "cd $THOR_X && $PY $K/r10_reach.py --arm $THOR_JOB --pkg-code $P/code --ckpt $CK --config $CFG --expect-tree $THOR_TREE --out $THOR_X/r10_reach.json > $THOR_X/r10_reach.out 2>&1"
if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\"verdict\": *\"PASS\"' $THOR_X/r10_reach.json   [else ZZREFUSE_lever_unreachable]"
else grep -qE '"verdict": *"PASS"' $THOR_X/r10_reach.json 2>/dev/null || refuse ZZREFUSE_lever_unreachable "$THOR_X/r10_reach.json is not a PASS (see $THOR_X/r10_reach.out)" 10; fi
# (6) D8(d): the EQ-A1XC control must have PASSED under THIS tree before the arm's real read opens
EQJ=$THOR_X/eq_a1xc/EQ_A1XC.json
if { grep -qE '"verdict": *"PASS"' $EQJ 2>/dev/null && grep -qE "\"tree_commit\": *\"$THOR_TREE_COMMIT\"" $EQJ 2>/dev/null; }; then :; else tq_dep ZZREFUSE_eq_a1xc_not_pass "$EQJ is missing, not PASS, or from another tree (run thor_r10_eq.sh $THOR_JOB first; D8 d)"; fi
for f in $PREP/shard_k0of4.json $PREP/shard_k1of4.json $PREP/shard_k2of4.json $PREP/shard_k3of4.json $X/controls/STOP_navtest.csv \
         $NX/r8nt_score.py /home/nvidia/navsim-thor/code/thor/thor_pool.py /home/nvidia/navsim-thor/code/thor/finalize_navtest_arm.py \
         $NX/score_navtest8_thor.py $C/thor/r8ns_bridge_wrap.py $NT/nsexp/w3_navtest_v1 $NT/nsdata/maps $NT/nsdata/openscene $CK $PY /home/nvidia/venvs/navsim-cpu/bin/python; do
  pc_need "$f" ZZREFUSE_missing_input
done
tq_queue_chains; [ $DRY = 1 ] || tq_trainer_check
pc_gpu_info; pc_do "mkdir -p $X23/navtest"
# WP15 R10S3-TGPSEAM (S3 arms ONLY): the roll goes through the derived S3 launcher, which wraps the UNEDITED bridge so the seam also carries tgp_xy / tgp_valid (r10_s3_tgpseam.py).
# Same body as thor_common.sh's pc_roll_nt with ONE name changed (thor_navtest_read.sh -> thor_s3_navtest_read.sh); tests/test_s3_kit.py pins that.
pc_roll_nt() {
  local tag=$1 ck=$2 md5=$3 knock=$4 mode=$5 out
  out=$X23/nt_${tag}_${mode}.out
  pc_nt_preflight "$ck" "$md5" "$knock" "$mode"
  pc_do "bash $K/thor_s3_navtest_read.sh $tag $ck $md5 $knock $mode > $out 2>&1"
  pc_assert_grep "ZZNAVTESTDONE_$tag" "$out" "ZZFAIL_roll_${tag}_$mode"
  pc_emit "ZZROLLED_${tag}_$mode"
}
if stage_done smoke; then echo "SKIP smoke"; else pc_roll_nt $THOR_TAG $CK $MD5 none SMOKE20; stage_mark smoke; fi
if stage_done full; then echo "SKIP full"; else pc_roll_nt $THOR_TAG $CK $MD5 none FULL; stage_mark full; fi
pc_assert_grep '^QQTGP \{\}$' $X23/navtest/$THOR_TAG/tgp_export_check.log ZZFAIL_tgp_export   # the FULL roll's seams carry tgp_xy / tgp_valid for every token (the launcher's own artifact assertion, re-read here)
pc_score_all "$THOR_TAG|$THOR_TAG|R8_LEGAL=$X23/navtest/$THOR_TAG/bridge_navtest/seam_R8_LEGAL.npz|R8_LEGAL_s1=$X23/navtest/$THOR_TAG/bridge_navtest/seam_R8_LEGAL_s1.npz"
pc_do "echo \"ZZR10NT_ALL_DONE_${THOR_JOBU} step=$CH backend=thor $(date -u +%FT%TZ)\" | tee -a $THOR_X/THOR_MARKERS.txt"
pc_emit "ZZR10NT_ALL_DONE_${THOR_JOBU} step=$CH backend=thor"
pc_end
