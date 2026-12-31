#!/usr/bin/env python3
"""build_thor_s3_scripts -- derives the Thor runners of the S3 reads from the landed Thor kits' and pod kits' own scripts by NAMED, COUNTED text substitutions.

    python -I build_thor_s3_scripts.py --inc <.../incoming> --out <this kit> [--check]

Every edit states how many occurrences it expects; a different count aborts (the source moved). --check compares the files on disk with a rebuild and prints DIFFERS per mismatch (exit 1).
Derived (source -> file):
  thor_prep3.sh            <- 2026-12-13-thor-navtest-read/thor/thor_prep.sh    edits P1-P3   (blob list per commit; an S3 arm has no banked md5; the md5 step is a parameter)
  thor_s3_navtest_read.sh  <- 2026-12-13-thor-navtest-read/thor/thor_navtest_read.sh   edits L1-L3 = the pod's build_r10_s3_launcher.py EDITS S1-S3 (the TGP export), unchanged in substance
  thor_s3_nt.sh            <- 2026-12-13-thor-navtest-read/thor/thor_r10_nt.sh  edits N1-N6 + the slice edit N7
  thor_s3_eq.sh            <- 2026-12-13-thor-navtest-read/thor/thor_r10_eq.sh  edits Q1-Q2
  thor_s3_mech.sh          <- 2026-12-13-thor-sample-reads/thor/thor_xtac.sh    edits M1-M20   (X-TAC S3 mode, PREREG_XTAC Amendment 4 draft)
  thor_s3_roll_sample.sh   <- 2026-12-06-a1xc-read/pod/a1xc_roll_sample.sh      edits R1-R2
  thor_s3_score_sample.sh  <- 2026-12-06-a1xc-read/pod/a1xc_score_sample.sh     edit  C1
Hand-written: thor/thor_env.sh, s3_pins.env, thor_s3_lib.sh, thor_s3_sample.sh, thor_s3_d1.sh, thor_s3_eqhf.sh, thor_run_queue3.sh, thor_paths_check3.sh.
UNCHANGED copies (same git blob as the source; tests/test_s3_kit.py pins the ids): the first kit's thor_common.sh, thor_queue.sh, thor_navtest_read.sh, x2x3/x2x3_env.sh, r10_reach.py, eq_a1xc.py; the pod kit's
r10_s3_tgpseam.py; the X-TAC kit's code.
"""
import argparse
import hashlib
import os
import sys

T1 = "2026-12-13-thor-navtest-read/thor/"
T2 = "2026-12-13-thor-sample-reads/thor/"
PD = "2026-12-06-a1xc-read/pod/"
SOURCES = {
    "thor/thor_prep3.sh": T1 + "thor_prep.sh",
    "thor/thor_s3_navtest_read.sh": T1 + "thor_navtest_read.sh",
    "thor/thor_s3_nt.sh": T1 + "thor_r10_nt.sh",
    "thor/thor_s3_eq.sh": T1 + "thor_r10_eq.sh",
    "thor/thor_s3_mech.sh": T2 + "thor_xtac.sh",
    "thor/thor_s3_roll_sample.sh": PD + "a1xc_roll_sample.sh",
    "thor/thor_s3_score_sample.sh": PD + "a1xc_score_sample.sh",
}
KIT3 = "${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit3}"

TGP_CHECK_BLOCK = '''# WP15 R10S3-TGPSEAM artifact assertion: both seams carry tgp_xy / tgp_valid (n = the expected token count). Assert on the artifact, never on the wrapper's rc.
$PY $(dirname "$0")/r10_s3_tgpseam.py --check $OUT/bridge_navtest $NEXP > $OUT/tgp_export_check.log 2>&1 || { echo ZZREFUSE_tgp_export; exit 18; }
date -Is > $OUT/navtest_done.txt; echo ZZNAVTESTDONE_$TAG'''

NT_RUN_OLD = '''R10STOPPED=0
if [ "${R10_ADMIT_STOPPED:-}" = 1 ] && [ "$THOR_JOB" = r10wps ] && [ -s $THOR_RUN/STOPPED.json ]; then R10STOPPED=1; fi
if [ "$THOR_JOB" = r10wps ] && [ $R10STOPPED = 0 ]; then refuse ZZREFUSE_run_not_done "R10-WPS was stopped by the PI: only the DIAGNOSTIC read exists (export R10_ADMIT_STOPPED=1, MM D10)" 10; fi
if [ $R10STOPPED = 1 ]; then
  grep -qE '"done": *true' $THOR_RUN/summary.json 2>/dev/null && refuse ZZREFUSE_stopped_and_done "$THOR_RUN has STOPPED.json AND a done summary.json (ambiguous; D10)" 10
  grep -qE '"stopped": *true' $THOR_RUN/STOPPED.json 2>/dev/null || refuse ZZREFUSE_stopped_not_stopped "$THOR_RUN/STOPPED.json does not say stopped: true" 10
  pc_need $THOR_RUN/zerograd_gate_stopped.json ZZREFUSE_missing_zerograd
else
  grep -qE '"done": *true' $THOR_RUN/summary.json 2>/dev/null || refuse ZZREFUSE_run_not_done "$THOR_RUN/summary.json (R10-BEV is still training: it ends at step 24,956)" 10
  grep -qE '"final_step": *24956' $THOR_RUN/summary.json 2>/dev/null || refuse ZZREFUSE_run_not_final "$THOR_RUN/summary.json final_step != 24956" 10
  pc_need $THOR_RUN/zerograd_gate.json ZZREFUSE_missing_zerograd
fi
pc_need $THOR_RUN/metrics.jsonl ZZREFUSE_missing_metrics
'''
NT_RUN_NEW = '''s3_run_finished   # card sec. 6.3 C-RUN (thor_s3_lib.sh): a --stop-at-step run AS THE SUPERVISOR RECORDS IT; replaces D1's `final_step == 24956` (every other unfinished run is refused by name)
'''
NT_ARGS_OLD = '''ARG=${1:-}
case "$ARG" in r10bev|r10wps) ;; *) echo "ZZREFUSE_bad_arm '$ARG' (usage: thor_r10_nt.sh <r10bev|r10wps> [--dry])"; exit 9;; esac
export THOR_JOB=$ARG; RUNNER=thor_r10_nt_$ARG
. "${THOR_KIT:-/home/nvidia/r8ns/nt/r10read_kit}/thor_common.sh"
. $K/thor_queue.sh; . $K/thor_prep.sh
shift; pc_args "$@"
'''
NT_ARGS_NEW = '''ARG=${1:-}; TS=${2:-}
case "$ARG" in h|f) ;; *) echo "ZZREFUSE_bad_arm '$ARG' (usage: thor_s3_nt.sh <h|f> <0|1> [--dry])"; exit 9;; esac
case "$TS" in 0|1) ;; *) echo "ZZREFUSE_bad_train_seed '$TS' (usage: thor_s3_nt.sh <h|f> <0|1> [--dry])"; exit 9;; esac
export THOR_JOB=r10s3$ARG THOR_TSEED=$TS THOR_SUB=nt THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit3}; RUNNER=thor_s3_nt_${ARG}${TS}
. $THOR_KIT/thor_common.sh
. $K/thor_queue.sh; . $K/thor_prep3.sh; . $K/thor_s3_lib.sh
shift 2; pc_args "$@"
'''
NT_ROLL_OLD = '''if stage_done smoke; then echo "SKIP smoke"; else pc_roll_nt $THOR_TAG $CK $MD5 none SMOKE20; stage_mark smoke; fi
'''
NT_ROLL_NEW = '''# WP15 R10S3-TGPSEAM (S3 arms ONLY): the roll goes through the derived S3 launcher, which wraps the UNEDITED bridge so the seam also carries tgp_xy / tgp_valid (r10_s3_tgpseam.py).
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
'''
NT_SCORE_OLD = '''pc_score_all "$THOR_TAG|$THOR_TAG|'''
NT_SCORE_NEW = '''pc_assert_grep '^QQTGP \\{\\}$' $X23/navtest/$THOR_TAG/tgp_export_check.log ZZFAIL_tgp_export   # the FULL roll's seams carry tgp_xy / tgp_valid for every token (the launcher's own artifact assertion, re-read here)
pc_score_all "$THOR_TAG|$THOR_TAG|'''

EQ_ARGS_OLD = '''ARG=${1:-}
case "$ARG" in r10bev|r10wps) ;; *) echo "ZZREFUSE_bad_arm '$ARG' (usage: thor_r10_eq.sh <r10bev|r10wps> [--dry])"; exit 9;; esac
export THOR_JOB=$ARG THOR_EQ=1; RUNNER=thor_r10_eq_$ARG
. "${THOR_KIT:-/home/nvidia/r8ns/nt/r10read_kit}/thor_common.sh"
. $K/thor_queue.sh; . $K/thor_prep.sh
shift; pc_args "$@"
'''
EQ_ARGS_NEW = '''ARG=${1:-}; TS=${2:-}
case "$ARG" in h|f) ;; *) echo "ZZREFUSE_bad_arm '$ARG' (usage: thor_s3_eq.sh <h|f> <0|1> [--dry])"; exit 9;; esac
case "$TS" in 0|1) ;; *) echo "ZZREFUSE_bad_train_seed '$TS' (usage: thor_s3_eq.sh <h|f> <0|1> [--dry])"; exit 9;; esac
export THOR_JOB=r10s3$ARG THOR_TSEED=$TS THOR_SUB=eq THOR_EQ=1 THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit3}; RUNNER=thor_s3_eq_${ARG}${TS}
. $THOR_KIT/thor_common.sh
. $K/thor_queue.sh; . $K/thor_prep3.sh; . $K/thor_s3_lib.sh
shift 2; pc_args "$@"
'''

SMOKE_KCUT_OLD = '''  # K-CUT D-1 smoke: the smoke OWN dump's sample marginal is the table (smoke only)
  pc_do "$PY $XK/code/xtac_read.py mkconst --own-dump $XTD/roll_smokeown/bridge/tac_OWN_s0.npz $XTD/roll_smokeown/bridge/tac_OWN_s1.npz --out $XTD/smoke_const.json"
  roll K-CUT smokekc $SM --hier-const $XTD/smoke_const.json
  roll K-CUT smokekcd1 $SM --hier-const $XTD/smoke_const.json --d1-scale 2.0
  pc_do "$PY $K/x2x3/x3_identity_check.py --new $XTD/roll_smokekcd1/bridge/rows_R8_LEGAL.jsonl --banked $XTD/roll_smokekc/bridge/rows_R8_LEGAL.jsonl --tol 0 --out $XTD/XTACID_D1.json > $XTD/XTACID_d1.log 2>&1"
  pc_assert_grep 'ZZX3ID_PASS' $XTD/XTACID_d1.log ZZFAIL_kcut_d1_identity
'''
SMOKE_KCUT_NEW = '''  # C-D1 POSITIVE control on R10-H (card sec. 6.3): the tactical-head x2 intervention must MOVE R10-H's plan on >= 1 token (a moving plan reads ZZX3ID_FAIL); the TRAINED R10-F's twin (bit-identical) is thor_s3_d1.sh f <seed>
  roll OWN smokeowd1 $SM --gt $GT --d1-scale 2.0
  pc_do "$PY $K/x2x3/x3_identity_check.py --new $XTD/roll_smokeowd1/bridge/rows_R8_LEGAL.jsonl --banked $OFF --tol 0 --out $XTD/XTACID_D1POS.json > $XTD/XTACID_d1pos.log 2>&1"
  pc_assert_grep 'ZZX3ID_FAIL' $XTD/XTACID_d1pos.log ZZFAIL_d1_positive_control_plan_did_not_move
  pc_emit ZZXTACID_D1POS_MOVES
'''
ROLLS_OLD = '''  OWNB=$XTD/roll_OWN/bridge
  if [ -n "$HIER_CONST" ]; then TAB=$HIER_CONST; else
    TAB=$XTD/hier_const_ownsample.json
    pc_do "$PY $XK/code/xtac_read.py mkconst --own-dump $OWNB/tac_OWN_s0.npz $OWNB/tac_OWN_s1.npz --out $TAB"
  fi
  roll K-CUT K-CUT $SAMPLE --hier-const $TAB
  roll K-SHUF K-SHUF $SAMPLE --gt $GT --donor $OWNB
  roll O-SHARP O-SHARP $SAMPLE --donor $OWNB
  roll O-HYP O-HYP $SAMPLE --gt $GT
  roll O-GOAL2 O-GOAL2 $SAMPLE --gt $GT
  roll O-ALL O-ALL $SAMPLE --gt $GT
  roll SELF SELF $TSELF
  roll K-CUT K-CUT_D1 $TSELF --hier-const $TAB --d1-scale 2.0
'''
ROLLS_NEW = '''  OWNB=$XTD/roll_OWN/bridge
  roll K-SHUF K-SHUF $SAMPLE --gt $GT --donor $OWNB           # S3: F1-F5 AND the TGP feed F6, one derangement (Amendment 4 A4.2)
  roll O-TGP4 O-TGP4 $SAMPLE --gt $GT                         # S3: the GT 4 s pose into R10-H's TGP feed (T0, a ceiling)
  roll SELF SELF $TSELF
'''
PREREG_OLD = '''|| refuse ZZREFUSE_prereg_not_sealed "$PREREG vs $PREREG_SHA" 9
'''
PREREG_NEW = '''|| refuse ZZREFUSE_prereg_not_sealed "$PREREG vs $PREREG_SHA" 9
A4=$XK/PREREG_XTAC_AMENDMENT4.md; A4_SHA=$XK/PREREG_XTAC_AMENDMENT4.sha256.txt   # the MM seals Amendment 4 (R10S3-MECH) WITH its Thor text and writes the sha file; this runner never does
[ -s "$A4_SHA" ] && [ -s "$A4" ] && [ "$(sha256sum "$A4" 2>/dev/null | cut -c1-16)" = "$(cut -c1-16 "$A4_SHA" 2>/dev/null)" ] || refuse ZZREFUSE_amendment4_not_sealed "$A4 vs $A4_SHA (the S3 mode of the mechanism check needs Amendment 4 sealed)" 9
s3_card_sealed
s3_run_finished
'''
MD5_OLD = '''if [ -s "$CK" ] && [ $DRY = 0 ]; then [ "$(md5sum $CK | cut -c1-32)" = $A1_MD5 ] || refuse ZZREFUSE_ckpt_md5 "$CK != $A1_MD5" 12; fi   # THOR: DRY never md5s a 400 MB checkpoint (the live run does, and every roll repeats it)
'''
MD5_NEW = '''s3_arm_prep   # pin, tree, battery dir, own config, md5 RECORD (every roll below is held to it), D8(e) override files, reach check (C-REACH); thor_s3_lib.sh
'''

EDITS = {
    "thor/thor_prep3.sh": [
        ("blobs=$THOR_KIT/blobs/${THOR_JOB}_tree_blobs.tsv", "blobs=$THOR_KIT/blobs/${THOR_JOB}_${THOR_TREE_COMMIT:0:12}_tree_blobs.tsv", 1, "P1 the git-blob list is per arm AND commit (H and F of a pair, and the two training seeds, may launch from different commits)"),
        ('if [ "$THOR_JOB" != r10bev ]; then {', 'if [ "$THOR_JOB" != r10bev ] && [ "${THOR_JOB#r10s3}" = "$THOR_JOB" ]; then {', 1,
         "P2 an S3 arm has NO banked md5 (nothing ran before its training): like R10-BEV it is RECORDED, and every later roll is held to the record"),
        ("local ck=$THOR_RUN/ckpt_ema_$THOR_STEP.pt banked=\"\" got cfgm=\"\"", "local ck=$THOR_RUN/ckpt_ema_${THOR_MD5_STEP:-$THOR_STEP}.pt banked=\"\" got cfgm=\"\"", 1, "P3 the sample read md5s EMA 18,717 as well"),
    ],
    "thor/thor_s3_navtest_read.sh": [
        ('case "$KNOCK" in none|on|off) ;; *) echo ZZREFUSE_knock_arg; exit 9;; esac', 'case "$KNOCK" in none) ;; *) echo ZZREFUSE_knock_arg; exit 9;; esac', 1, "L1 an S3 read has no knockout arm (X3 is A1's)"),
        ('$PY $T/r8ns_bridge_wrap.py $P/code --', '$PY $(dirname "$0")/r10_s3_tgpseam.py $T/r8ns_bridge_wrap.py $P/code --', 1,
         "L2 the roll runs through the TGP wrapper (which runs r8ns_bridge_wrap.py unchanged, in the same process, on the patched run_bridge8)"),
        ("date -Is > $OUT/navtest_done.txt; echo ZZNAVTESTDONE_$TAG", TGP_CHECK_BLOCK, 1, "L3 the artifact assertion before the done marker"),
    ],
    "thor/thor_s3_nt.sh": [
        (NT_ARGS_OLD, NT_ARGS_NEW, 1, "N1 the S3 arm = letter + training seed; the kit3 files; the S3 lib"),
        ("[ -s $THOR_ACK ] || refuse ZZREFUSE_no_go_ack \"$THOR_ACK (the MM writes it with the PI's read go; never this script)\" 10\npc_shim\n",
         "[ -s $THOR_ACK ] || refuse ZZREFUSE_no_go_ack \"$THOR_ACK (the MM writes it with the PI's read go, ONE per read; never this script)\" 10\ns3_card_sealed\npc_shim\n", 1,
         "N2 the sealed card (a DRAFT never reads), right after the go"),
        (NT_RUN_OLD, NT_RUN_NEW, 1, "N3 C-RUN for a --stop-at-step run replaces D1's final_step == 24956 and the S2 PI-stop branches"),
        ("$K/r10_reach_thor.py --arm $THOR_JOB", "$K/r10_reach.py --arm $THOR_JOB", 1, "N4 the unchanged r10_reach.py carries check_s3h / check_s3f (r10_reach_thor.py only adds R10-BEV's)"),
        (NT_ROLL_OLD, NT_ROLL_NEW, 1, "N5 the roll goes through the S3 launcher (tgp_xy / tgp_valid exported)"),
        (NT_SCORE_OLD, NT_SCORE_NEW, 1, "N6 the runner re-reads the launcher's tgp export assertion before scoring"),
    ],
    "thor/thor_s3_eq.sh": [
        (EQ_ARGS_OLD, EQ_ARGS_NEW, 1, "Q1 the S3 arm = letter + training seed; the kit3 files"),
    ],
    "thor/thor_s3_mech.sh": [
        ("export THOR_JOB=xtac THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit2}\n",
         "export THOR_JOB=${THOR_JOB:-r10s3h} THOR_TSEED=${THOR_TSEED:-0} THOR_SUB=${THOR_SUB:-mech} THOR_KIT=" + KIT3 + "\n", 1,
         "M1 the S3 mechanism check is R10-H s0's (the defaults); thor_s3_d1.sh re-uses the --roll sub-command for either arm through the exported env"),
        ("  CK=$A1RUN/ckpt_ema_12478.pt\n  XTD=$X23;", "  CK=$THOR_RUN/ckpt_ema_21837.pt\n  XTD=$X23;", 1, "M2 the roll sub-command reads the ARM's EMA 21,837, not A1's"),
        ("  [ \"$MD5\" = 0dcb5056cde01233cb43185d52cb0118 ] || { echo \"ZZREFUSE_ckpt_md5_$TAG\"; exit 12; }\n",
         "  [ \"$MD5\" = \"$(sed -n 's/^\\([0-9a-f]\\{32\\}\\)  .*ckpt_ema_21837\\.pt$/\\1/p' $THOR_MD5L 2>/dev/null | head -1)\" ] || { echo \"ZZREFUSE_ckpt_md5_$TAG\"; exit 12; }   # S3: the md5 the runner RECORDED at its start (no banked md5 exists)\n",
         1, "M3 every roll is held to the recorded md5 of this disk's checkpoint"),
        ("--xtac-arm $ARM \"$@\" --", "--xtac-arm $ARM --s3-tgp \"$@\" --", 1, "M4 tac_probe in its S3 mode (the TGP feed F6 dumped and shuffled; O-TGP4 admitted; K-CUT refused)"),
        ("RUNNER=thor_xtac\n. $THOR_KIT/thor_common.sh\n. $K/thor_queue.sh\n", "RUNNER=thor_s3_mech\n. $THOR_KIT/thor_common.sh\n. $K/thor_queue.sh; . $K/thor_prep3.sh; . $K/thor_s3_lib.sh\n", 1, "M5 this runner's name; the S3 prep and lib"),
        ("A1_MD5=0dcb5056cde01233cb43185d52cb0118          # ckpt_ema_12478.pt (pod_fanhead.sh A1_MD5_PREREG)\n", "", 1, "M6 no A1 md5 pin: the checkpoint is the arm's"),
        ("\nCK=$A1RUN/ckpt_ema_12478.pt\nNV_PY=", "\nCK=$THOR_RUN/ckpt_ema_21837.pt\nNV_PY=", 1, "M7 the checkpoint of this runner is the arm's EMA 21,837"),
        (PREREG_OLD, PREREG_NEW, 1, "M8 Amendment 4 sealed, the S3 card sealed, the run finished (C-RUN)"),
        (MD5_OLD, MD5_NEW, 1, "M9 the arm's pin / tree / battery / config / md5 record / D8(e) / reach instead of A1's md5 pin"),
        ("--out-dir $GTD --tree $C/tree >", "--out-dir $GTD --goal4 --tree $C/tree >", 1, "M10 the GT carries goal4 (human_future_poses[7], 4.0 s) for O-TGP4"),
        (SMOKE_KCUT_OLD, SMOKE_KCUT_NEW, 1, "M11 no K-CUT smoke in S3; the C-D1 positive control on R10-H instead"),
        (ROLLS_OLD, ROLLS_NEW, 1, "M12 the S3 arms: OWN, OWNREP (C1-THOR), K-SHUF, O-TGP4 + SELF on its subset; K-CUT / O-SHARP / O-HYP / O-GOAL2 / O-ALL are not run in S3"),
        ("for A in OWN OWNREP K-CUT K-SHUF O-SHARP O-HYP O-GOAL2 O-ALL; do\n  if stage_done score_$A", "for A in OWN OWNREP K-SHUF O-TGP4; do\n  if stage_done score_$A", 1, "M13 scoring list"),
        ("for A in K-CUT K-SHUF O-SHARP O-HYP O-GOAL2 O-ALL; do\n  for S in", "for A in K-SHUF O-TGP4; do\n  for S in", 1, "M14 families list"),
        ("xtac_read.py read --inputs $SAMPLE_INP", "xtac_read.py read --s3-tgp --inputs $SAMPLE_INP", 1, "M15 the reader in its S3 mode (stop rule, C6c)"),
        ("pc_do \"grep ZZXTACREAD $VD/read.out\"\n",
         "pc_do \"grep ZZXTACREAD $VD/read.out\"\npc_assert_grep '\"S3_stop_rule\"' $VD/XTAC_VERDICT.json ZZFAIL_no_s3_stop_rule\n"
         "pc_do \"grep -A8 '\\\"S3_stop_rule\\\"' $VD/XTAC_VERDICT.json | head -14\"\n"
         "pc_emit \"ZZXTAC_S3_STOP_RULE_WRITTEN $VD/XTAC_VERDICT.json (the MM reads S3_stop_rule.stop; this runner never stops or starts a training)\"\n", 1, "M16 the stop rule's own record is asserted and pointed at"),
        ("ZZXTAC_ALL_DONE backend=thor", "ZZS3MECH_ALL_DONE backend=thor", 2, "M17 the done marker names the S3 check"),
        ("bash $THOR_KIT/thor_xtac.sh --roll", "bash $THOR_KIT/thor_s3_mech.sh --roll", 1, "M18 the roll sub-command re-exec is this script"),
        ("echo \"thor_xtac start", "echo \"thor_s3_mech start", 1, "M19 start line"),
        ("(derived from the pod runner; every pod refusal kept, see build_thor_sample_scripts.py EDITS).", "(S3 mode: derived from the second kit's thor_xtac.sh; every refusal kept, see build_thor_s3_scripts.py EDITS).", 1, "M20 header"),
        ("$XK/code/xtac_read.py $XK/navsim_bars8.py $FAM", "$XK/code/xtac_read.py $K/2026-12-02-nt-a1-navtest-read/code/x2_read.py $K/2026-12-02-nt-a1-navtest-read/code/nt_decide_rules.py $XK/navsim_bars8.py $FAM", 1,
         "M21 xtac_read.py loads <kit>/2026-12-02-nt-a1-navtest-read/code/x2_read.py (+ its sibling nt_decide_rules.py) at step 6, after ~2 h of rolls: the pre-flight refuses before any roll when either is missing (D-S3-KITX2READ-1)"),
    ],
    "thor/thor_s3_roll_sample.sh": [
        ('. "$(dirname "$0")/a1xc_env.sh"', '. "$(dirname "$0")/thor_env.sh"', 1, "R1 the Thor kit3 env (the arm's own tree and config; THOR_JOB / THOR_TSEED exported by the runner)"),
        ("x2x3_gpu_protocol \"$0\" \"$@\"\n", "[ -n \"${THOR_TSEED:-}\" ] || { echo ZZREFUSE_no_thor_job; exit 9; }   # only the S3 sample runner calls this (it exports the job)\nx2x3_gpu_protocol \"$0\" \"$@\"\n", 1, "R2 never run without the runner's checks"),
    ],
    "thor/thor_s3_score_sample.sh": [
        ('. "$(dirname "$0")/a1xc_env.sh"', '. "$(dirname "$0")/thor_env.sh"', 1, "C1 the Thor kit3 env"),
    ],
}


def blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def build(inc):
    out = {}
    for name, src in SOURCES.items():
        raw = open(os.path.join(inc, src), "rb").read()
        t = raw.decode("utf-8").replace("\r\n", "\n")
        for old, new, n, why in EDITS.get(name, []):
            got = t.count(old)
            if got != n:
                raise SystemExit(f"{src}: expected {n} x {old[:80]!r}, found {got} ({why})")
            t = t.replace(old, new)
        if name == "thor/thor_s3_nt.sh":   # N7 (a counted SLICE edit): the first kit's inline D8(e) block (it starts a python3 even in DRY) becomes the lib's bash-only s3_d8e_check
            a, b = "OVJ=$THOR_TREE/$THOR_OVERRIDE_REL; BJ=$THOR_BATT/refcv8_eval_remap_devbox.json\n", 'done <<< "$OVN"\nfi\n'
            if t.count(a) != 1 or t.count(b) != 1 or t.index(a) > t.index(b):
                raise SystemExit(f"{src}: N7 slice markers not found exactly once")
            t = t[:t.index(a)] + "s3_d8e_check   # D8(e), bash only (thor_s3_lib.sh): same checks as the first kit's inline block, without starting python\n" + t[t.index(b) + len(b):]
        head = (f"# DERIVED FOR THE S3 READS ON THOR by code/build_thor_s3_scripts.py from {src} (git blob {blob_id(raw)}; named, counted edits; see EDITS there). Do not hand-edit.\n"
                "# The source text below is kept as it was except those edits; remaining mentions of the pod / B_POD / R10-BEV / A1 in comments are history, not behaviour.\n")
        t = t.replace("#!/bin/bash\n", "#!/bin/bash\n" + head, 1) if t.startswith("#!/bin/bash\n") else head + t
        out[name] = t
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    built = build(a.inc)
    bad = 0
    for name, text in built.items():
        p = os.path.join(a.out, name)
        if a.check:
            cur = open(p, "rb").read().decode("utf-8").replace("\r\n", "\n") if os.path.exists(p) else None
            if cur != text:
                print("DIFFERS", name)
                bad += 1
        else:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(text.encode("utf-8"))
    print("ZZBUILD", "DIFFERS" if bad else "OK", {k: sum(e[2] for e in v) for k, v in EDITS.items()})
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
