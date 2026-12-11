#!/bin/bash
# DERIVED FOR THE R10-SCR ATTRIBUTION READ by code/build_attr_scripts.py from the arm-read kit's pod/pod_r10_nt.sh (named edits only; see EDITS there). Do not hand-edit.
# pod_r10_nt.sh <arm> <step> [--dry] -- the ONE navtest read of ONE EMA snapshot of a refcv10 S2 lever arm on B_POD. Modelled on pod_a1xc_nt.sh (same helpers).
#   1. SMOKE20 on the launcher path (validation only, never quoted)   GPU
#   2. FULL: arms R8_LEGAL + R8_LEGAL_s1, 12,146 tokens                GPU
#   3. scoring on the pod CPU (tag rb | rs | rw)                       CPU
# The partner is A1X-C's banked read of the SAME step (x4c/navtest/xc, same backend, same 12,146 tokens): NOT re-run here. Which step is read is an MM
# decision (HANDOFF D1): this script takes it as an ARGUMENT and has no default; it refuses a step that is not the step A1X-C's own navtest read used.
# Needs, placed by the MM and never written here: $R10ACK (the PI read go), $K/r10_md5_<arm>.txt (dev/mk_r10_md5.sh --write), the arm's run dir + EMA
# checkpoint (thor/<arm>_items.tsv), and A1X-C's ZZNT_ALL_DONE.
#   cd $R10X; nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_r10_nt bash /workspace/r8ns/x2x3kit/r10/pod_r10_nt.sh <arm> <step> > pod_r10_nt.out 2>&1 < /dev/null &
# D8 (MM 2026-12-10): built from the arm's OWN config.json under a code tree at the arm's LAUNCH commit ($R10TREE, installed by pod/r10_tree_install.sh); refuses by name:
#   ZZREFUSE_no_arm_tree_commit | ZZREFUSE_arm_tree | ZZREFUSE_arm_config | ZZREFUSE_arm_batt | ZZREFUSE_arm_eval_override_file | ZZREFUSE_arm_eval_override_md5 (D8e) | ZZREFUSE_lever_unreachable (code/r10_reach.py) | ZZREFUSE_eq_a1xc_not_pass (pod/pod_r10_eq.sh first).
# Markers: ZZREFUSE_<why> | ZZROLLED_<tag>_<mode> | ZZSCORED_r8nt_<tag>_<arm> | ZZFAIL_<stage> | ZZR10NT_ALL_DONE_<ARM>
set -u
ARG_ARM=r10scr; ARG_STEP=${1:-}                          # the attribution read is ONLY ever the R10-SCR arm; usage: pod_r10_attr_nt.sh <step> [--dry]
export R10_ARM=$ARG_ARM
RUNNER=pod_r10_attr_nt
. /workspace/r8ns/x2x3kit/r10/pod_common_r10attr.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
CH=${1:-}
case "$CH" in 15598|18717|21837|24956) ;; *) refuse ZZREFUSE_bad_step "'$CH' (one of 15598 18717 21837 24956; the MM chooses, HANDOFF D1)" 9;; esac
echo "pod_r10_nt start $(date -u +%FT%TZ) arm=$R10_ARM tag=$R10_TAG step=$CH dry=$DRY"
pc_shim
# (1) the matched control exists and was read at THIS step (A1X-C's own navtest read; its ZZNT_ALL_DONE and the 'chosen=' it logged)
grep -q ZZNT_ALL_DONE $A1XC_X4C/pod_a1xc_nt.out 2>/dev/null || refuse ZZREFUSE_a1xc_read_not_done "$A1XC_X4C/pod_a1xc_nt.out has no ZZNT_ALL_DONE (R10's read may only open after A1X-C's: AMENDMENT_ACK_A1XC)" 9
XCH=$(grep -oE 'chosen=[0-9]+' $A1XC_X4C/pod_a1xc_nt.out 2>/dev/null | head -1 | cut -d= -f2)
[ "$XCH" = "$CH" ] || refuse ZZREFUSE_step_not_the_control_step "arm step $CH != the step A1X-C's navtest read used ('$XCH'): the control must be the matched snapshot (HANDOFF D2)" 9
# (2) the backend identity record (K0-POD) is banked
grep -q ZZK0POD_DONE $A1_X23/pod_k0.out 2>/dev/null || refuse ZZREFUSE_no_k0pod "$A1_X23/pod_k0.out has no ZZK0POD_DONE" 9
# (3) the arm's run finished (summary done:true, final step 24956, zerograd gate record present): the read of an unfinished run is refused
grep -qE '"done": *true' $R10RUN/summary.json 2>/dev/null || refuse ZZREFUSE_run_not_done "$R10RUN/summary.json" 10
grep -qE '"final_step": *24956' $R10RUN/summary.json 2>/dev/null || refuse ZZREFUSE_run_not_final "$R10RUN/summary.json final_step != 24956" 10
pc_need $R10RUN/zerograd_gate.json ZZREFUSE_missing_zerograd
pc_need $R10RUN/metrics.jsonl ZZREFUSE_missing_metrics
# (4) the go file and the md5-paired checkpoint
CK=$R10RUN/ckpt_ema_$CH.pt; MD5L=$K/r10_md5_$R10_ARM.txt
[ -s $R10ACK ] || refuse ZZREFUSE_no_go_ack "$R10ACK (the MM writes it with the PI's read go; never this script)" 10
[ -s $MD5L ] || refuse ZZREFUSE_no_md5_list "$MD5L" 10
MD5=""; [ -s $MD5L ] && MD5=$(grep "ckpt_ema_$CH.pt" $MD5L | cut -c1-32) || MD5=0000000000000000000000000000dry0
[ ${#MD5} = 32 ] || refuse ZZREFUSE_md5_not_in_list "ckpt_ema_$CH.pt" 10
# (5) MM RULING D8 (2026-12-10): the arm is read with ITS OWN code tree (pinned launch commit) and ITS OWN config.json; every refusal below is by name and none is retried.
[ -n "$R10_TREE_COMMIT" ] || refuse ZZREFUSE_no_arm_tree_commit "$R10_ARM has no pinned launch commit in pod/r10_env.sh (the MM pins it; D8)" 10
TC=$(awk 'NR==1{print $1}' $R10TREE/TREE_COMMIT.txt 2>/dev/null)
{ [ -n "$TC" ] && [ "$TC" = "$R10_TREE_COMMIT" ]; } || refuse ZZREFUSE_arm_tree "$R10TREE/TREE_COMMIT.txt first field '$TC' != pinned $R10_TREE_COMMIT (install: pod/r10_attr_tree_install.sh after the arm tree)" 10
[ -s "$CFG" ] || refuse ZZREFUSE_arm_config "$CFG (the arm's own run-dir config.json; never A1's bridge config)" 10
CFGMD5=""; [ -s $MD5L ] && CFGMD5=$(grep "nt-$R10_ARM-s0/config.json" $MD5L | cut -c1-32)
[ ${#CFGMD5} = 32 ] || refuse ZZREFUSE_arm_config "no md5 line for nt-$R10_ARM-s0/config.json in $MD5L (dev/mk_r10_md5.sh pairs it with Thor)" 10
if [ ${#CFGMD5} = 32 ] && [ -s "$CFG" ]; then [ "$(md5sum $CFG | cut -c1-32)" = "$CFGMD5" ] || refuse ZZREFUSE_arm_config "md5 of $CFG != Thor-paired $CFGMD5" 10; fi
# (5b) MM RULING D8(e) (2026-12-10): the arm's eval-time path override (its launch gate's G-EVAL recorded it) reaches the build through a PER-ARM battery dir (pod/r10_batt_install.sh); every file it names is md5-paired with Thor.
OVJ=$R10TREE/$R10_OVERRIDE_REL; BJ=$R10_BATT/refcv8_eval_remap_devbox.json
[ $DRY = 1 ] && echo "DRY_CHECK D8(e): arm_batt ($R10_BATT json byte-equal to $OVJ, r8_repoint.py equal to $R10_BATT_BASE's, R8_BATTERY_CODE=$R10_BATT) | arm_eval_override_file (every path the json names exists) | arm_eval_override_md5 (each equals its line in $MD5L)"
{ [ -n "$R10_OVERRIDE_REL" ] && [ -s "$OVJ" ]; } || refuse ZZREFUSE_arm_batt "the arm's recorded eval override '$OVJ' is unset or missing in the tree (R10_OVERRIDE_REL='$R10_OVERRIDE_REL')" 10
[ -d "$R10_BATT" ] || refuse ZZREFUSE_arm_batt "$R10_BATT missing (install: pod/r10_batt_install.sh $R10_ARM)" 10
cmp -s "$BJ" "$OVJ" || refuse ZZREFUSE_arm_batt "$BJ is missing or not byte-equal to the tree's override $OVJ" 10
cmp -s "$R10_BATT/r8_repoint.py" "$R10_BATT_BASE/r8_repoint.py" || refuse ZZREFUSE_arm_batt "$R10_BATT/r8_repoint.py is missing or differs from $R10_BATT_BASE/r8_repoint.py" 10
[ "${R8_BATTERY_CODE:-}" = "$R10_BATT" ] || refuse ZZREFUSE_arm_batt "R8_BATTERY_CODE='${R8_BATTERY_CODE:-}' != $R10_BATT" 10
OVN=""; [ -s "$OVJ" ] && OVN=$(python3 -c 'import json,sys
d=json.load(open(sys.argv[1], encoding="utf-8"))
assert isinstance(d, dict) and d
for k, v in d.items():
    assert isinstance(v, str) and v.startswith("/") and "\n" not in v
    print(v)' "$OVJ" 2>/dev/null)
{ [ ! -s "$OVJ" ] || [ -n "$OVN" ]; } || refuse ZZREFUSE_arm_eval_override_file "$OVJ is not a non-empty JSON object whose values are absolute paths" 10
while IFS= read -r OVF; do
  OVF=${OVF%$'\r'}; [ -n "$OVF" ] || continue
  [ -s "$OVF" ] || { refuse ZZREFUSE_arm_eval_override_file "$OVF" 10; continue; }
  OVW=$(awk -v p="$OVF" '$2==p{print $1}' $MD5L 2>/dev/null | head -1); OVG=$(md5sum "$OVF" | cut -c1-32)
  { [ ${#OVW} = 32 ] && [ "$OVG" = "$OVW" ]; } || refuse ZZREFUSE_arm_eval_override_md5 "$OVF md5 $OVG != list '$OVW' in $MD5L (dev/mk_r10_md5.sh pairs it with Thor)" 10
done <<< "$OVN"
# (6) D8(c) reachability: the model built from THAT config under THAT tree must carry the arm's inference lever (CPU, before any roll). Artifact assertion, never an rc.
pc_do "cd $R10X && $PY $K/r10_reach_attr.py --pkg-code $P/code --ckpt $CK --config $CFG --expect-tree $R10TREE --out $R10X/r10_reach.json --out-attr $R10X/r10_reach_attr.json > $R10X/r10_reach.out 2>&1"
if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\"verdict\": *\"PASS\"' $R10X/r10_reach.json   [else ZZREFUSE_lever_unreachable]"
else grep -qE '"verdict": *"PASS"' $R10X/r10_reach.json 2>/dev/null || refuse ZZREFUSE_lever_unreachable "$R10X/r10_reach.json is not a PASS (see $R10X/r10_reach.out)" 10; fi
# (6b) ATTRIBUTION read: the BUILT model, in eval, must rank by A1X-C's key (`blended`): code/r10_reach_attr.py check `eval_rank_blended` (env_is_blended, model_eval, scorer_is_attr_tree, stamp_says_blended,
#      ranks_by_blended), run with TANITAD_R10_EVAL_RANK as exported by pod/r10_env_attr.sh. Refuses by name; with the variable unset the check is a FAIL (deliberate regression, tests/).
[ "${TANITAD_R10_EVAL_RANK:-}" = blended ] || refuse ZZREFUSE_eval_rank_not_blended "TANITAD_R10_EVAL_RANK='${TANITAD_R10_EVAL_RANK:-}' in the driver environment (pod/r10_env_attr.sh exports blended)" 10
if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\"verdict\": *\"PASS\"' $R10X/r10_reach_attr.json   [else ZZREFUSE_eval_rank_not_blended]"
else grep -qE '"verdict": *"PASS"' $R10X/r10_reach_attr.json 2>/dev/null || refuse ZZREFUSE_eval_rank_not_blended "$R10X/r10_reach_attr.json is not a PASS (see $R10X/r10_reach.out)" 10; fi
# (7) D8(d) the EQ-A1XC control (pod_r10_attr_eq.sh) must have PASSED under THIS (patched) tree before the arm's real read opens (PASS -> paired against A1X-C's banked read as sealed)
EQJ=$R10X/eq_a1xc/EQ_A1XC.json
{ grep -qE '"verdict": *"PASS"' $EQJ 2>/dev/null && grep -qE "\"tree_commit\": *\"$R10_ATTR_TREE_ID\"" $EQJ 2>/dev/null; } || refuse ZZREFUSE_eq_a1xc_not_pass "$EQJ is missing, not PASS, or from another tree (not the patched attr tree) (run pod/pod_r10_attr_eq.sh first; D8 d)" 10
for f in $PREP/shard_k0of4.json $PREP/shard_k1of4.json $PREP/shard_k2of4.json $PREP/shard_k3of4.json $X/controls/STOP_navtest.csv \
         $NX/r8nt_score.py /home/nvidia/navsim-thor/code/thor/thor_pool.py /home/nvidia/navsim-thor/code/thor/finalize_navtest_arm.py \
         $NX/score_navtest8_thor.py $C/thor/r8ns_bridge_wrap.py $NT/nsexp/w3_navtest_v1 $NT/nsdata/maps $NT/nsdata/openscene $CK $PY /home/nvidia/venvs/navsim-cpu/bin/python; do
  pc_need "$f" ZZREFUSE_missing_input
done
pc_gpu_info; pc_do "mkdir -p $X23/navtest"
if stage_done smoke; then echo "SKIP smoke"; else pc_roll_nt $R10_TAG $CK $MD5 none SMOKE20; stage_mark smoke; fi
if stage_done full; then echo "SKIP full"; else pc_roll_nt $R10_TAG $CK $MD5 none FULL; stage_mark full; fi
pc_score_all "$R10_TAG|$R10_TAG|R8_LEGAL=$X23/navtest/$R10_TAG/bridge_navtest/seam_R8_LEGAL.npz|R8_LEGAL_s1=$X23/navtest/$R10_TAG/bridge_navtest/seam_R8_LEGAL_s1.npz"
pc_emit "ZZR10NT_ALL_DONE_${R10_ARMU} step=$CH $(date -u +%FT%TZ)"
pc_end
