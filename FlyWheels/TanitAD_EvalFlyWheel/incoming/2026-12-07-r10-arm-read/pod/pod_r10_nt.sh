#!/bin/bash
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
ARG_ARM=${1:-}; ARG_STEP=${2:-}
case "$ARG_ARM" in r10bev|r10scr|r10wps|r10s3h|r10s3f) ;; *) echo "ZZREFUSE_bad_arm '$ARG_ARM' (usage: pod_r10_nt.sh <r10bev|r10scr|r10wps|r10s3h|r10s3f> <step> [--dry]; an S3 arm also needs R10_TSEED=<0|1> exported)"; exit 9;; esac
export R10_ARM=$ARG_ARM
RUNNER=pod_r10_nt_$ARG_ARM
. /workspace/r8ns/x2x3kit/r10/pod_common_r10.sh
shift; pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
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
# MM ruling D10 (opt-in R10_ADMIT_STOPPED=1; S2 arms only): a PI-STOPPED run (STOPPED.json + zerograd_gate_stopped.json, no done summary) is read for a DIAGNOSTIC. Pod side checks ONLY the shape;
# the dev-box reader (code/r10_read.py, same opt-in) checks the STOPPED.json md5 against this arm's pinned list, the PI-ruling reason, the step and the zero-grad verdict, and stamps the verdict diagnostic_only.
R10STOPPED=0
if [ "${R10_ADMIT_STOPPED:-}" = 1 ] && [ -z "${R10_S3:-}" ] && [ -s $R10RUN/STOPPED.json ]; then R10STOPPED=1; fi
if [ $R10STOPPED = 1 ]; then
  grep -qE '"done": *true' $R10RUN/summary.json 2>/dev/null && refuse ZZREFUSE_stopped_and_done "$R10RUN has STOPPED.json AND a done summary.json (ambiguous; D10)" 10
  grep -qE '"stopped": *true' $R10RUN/STOPPED.json 2>/dev/null || refuse ZZREFUSE_stopped_not_stopped "$R10RUN/STOPPED.json does not say stopped: true" 10
  pc_need $R10RUN/zerograd_gate_stopped.json ZZREFUSE_missing_zerograd
else
grep -qE '"done": *true' $R10RUN/summary.json 2>/dev/null || refuse ZZREFUSE_run_not_done "$R10RUN/summary.json" 10
if [ -n "${R10_S3:-}" ]; then
  # S3 (R10S3-READKIT, card sec. 6.3 C-RUN): the run was stopped by its OWN --stop-at-step K (read from its config.json argv, never typed here): summary final_step (or step) == K and K == the read step
  S3STOP=$(python3 -c 'import json,sys
a=json.load(open(sys.argv[1], encoding="utf-8")).get("argv") or []
v=[str(a[i+1]) for i,t in enumerate(a) if str(t)=="--stop-at-step" and i+1<len(a)]+[str(t).split("=",1)[1] for t in a if str(t).startswith("--stop-at-step=")]
print(v[0] if len(v)==1 else "")' "$R10RUN/config.json" 2>/dev/null)
  case "$S3STOP" in ''|*[!0-9]*) refuse ZZREFUSE_run_no_stop_step "$R10RUN/config.json argv names --stop-at-step zero or several times" 10;; esac
  grep -qE "\"(final_step|step)\": *$S3STOP([^0-9]|$)" $R10RUN/summary.json 2>/dev/null || refuse ZZREFUSE_run_not_final "$R10RUN/summary.json final_step != its --stop-at-step $S3STOP" 10
  [ "$S3STOP" = "$CH" ] || refuse ZZREFUSE_stop_not_the_read_step "the run's own --stop-at-step $S3STOP != the read step $CH" 10
else
grep -qE '"final_step": *24956' $R10RUN/summary.json 2>/dev/null || refuse ZZREFUSE_run_not_final "$R10RUN/summary.json final_step != 24956" 10
fi
pc_need $R10RUN/zerograd_gate.json ZZREFUSE_missing_zerograd
fi
pc_need $R10RUN/metrics.jsonl ZZREFUSE_missing_metrics
# (4) the go file and the md5-paired checkpoint
CK=$R10RUN/ckpt_ema_$CH.pt; MD5L=$K/$R10_MD5_FILE
[ -s $R10ACK ] || refuse ZZREFUSE_no_go_ack "$R10ACK (the MM writes it with the PI's read go; never this script)" 10
[ -s $MD5L ] || refuse ZZREFUSE_no_md5_list "$MD5L" 10
MD5=""; [ -s $MD5L ] && MD5=$(grep "ckpt_ema_$CH.pt" $MD5L | cut -c1-32) || MD5=0000000000000000000000000000dry0
[ ${#MD5} = 32 ] || refuse ZZREFUSE_md5_not_in_list "ckpt_ema_$CH.pt" 10
# (5) MM RULING D8 (2026-12-10): the arm is read with ITS OWN code tree (pinned launch commit) and ITS OWN config.json; every refusal below is by name and none is retried.
[ -n "$R10_TREE_COMMIT" ] || refuse ZZREFUSE_no_arm_tree_commit "$R10_ARM has no pinned launch commit in pod/r10_env.sh (the MM pins it; D8)" 10
TC=$(awk 'NR==1{print $1}' $R10TREE/TREE_COMMIT.txt 2>/dev/null)
{ [ -n "$TC" ] && [ "$TC" = "$R10_TREE_COMMIT" ]; } || refuse ZZREFUSE_arm_tree "$R10TREE/TREE_COMMIT.txt first field '$TC' != pinned $R10_TREE_COMMIT (install: pod/r10_tree_install.sh $R10_ARM <commit>)" 10
[ -s "$CFG" ] || refuse ZZREFUSE_arm_config "$CFG (the arm's own run-dir config.json; never A1's bridge config)" 10
CFGMD5=""; [ -s $MD5L ] && CFGMD5=$(grep "$R10_RUNNAME/config.json" $MD5L | cut -c1-32)
[ ${#CFGMD5} = 32 ] || refuse ZZREFUSE_arm_config "no md5 line for $R10_RUNNAME/config.json in $MD5L (dev/mk_r10_md5.sh pairs it with Thor)" 10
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
pc_do "cd $R10X && $PY $K/r10_reach.py --arm $R10_ARM --pkg-code $P/code --ckpt $CK --config $CFG --expect-tree $R10TREE --out $R10X/r10_reach.json > $R10X/r10_reach.out 2>&1"
if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\"verdict\": *\"PASS\"' $R10X/r10_reach.json   [else ZZREFUSE_lever_unreachable]"
else grep -qE '"verdict": *"PASS"' $R10X/r10_reach.json 2>/dev/null || refuse ZZREFUSE_lever_unreachable "$R10X/r10_reach.json is not a PASS (see $R10X/r10_reach.out)" 10; fi
# (7) D8(d) the EQ-A1XC control (pod_r10_eq.sh) must have PASSED under THIS tree before the arm's real read opens (PASS -> paired against A1X-C's banked read as sealed)
EQJ=$R10X/eq_a1xc/EQ_A1XC.json
{ grep -qE '"verdict": *"PASS"' $EQJ 2>/dev/null && grep -qE "\"tree_commit\": *\"$R10_TREE_COMMIT\"" $EQJ 2>/dev/null; } || refuse ZZREFUSE_eq_a1xc_not_pass "$EQJ is missing, not PASS, or from another tree (run pod/pod_r10_eq.sh $R10_ARM first; D8 d)" 10
for f in $PREP/shard_k0of4.json $PREP/shard_k1of4.json $PREP/shard_k2of4.json $PREP/shard_k3of4.json $X/controls/STOP_navtest.csv \
         $NX/r8nt_score.py /home/nvidia/navsim-thor/code/thor/thor_pool.py /home/nvidia/navsim-thor/code/thor/finalize_navtest_arm.py \
         $NX/score_navtest8_thor.py $C/thor/r8ns_bridge_wrap.py $NT/nsexp/w3_navtest_v1 $NT/nsdata/maps $NT/nsdata/openscene $CK $PY /home/nvidia/venvs/navsim-cpu/bin/python; do
  pc_need "$f" ZZREFUSE_missing_input
done
pc_gpu_info; pc_do "mkdir -p $X23/navtest"
# WP15 R10S3-TGPSEAM (S3 arms ONLY; an S2 arm never enters this block): the roll goes through the derived S3 launcher, which wraps the UNEDITED bridge so the seam also carries tgp_xy / tgp_valid (code/r10_s3_tgpseam.py).
# Same body as pod_common_r10.sh's pc_roll_nt with ONE name changed (r10_navtest_read.sh -> r10_s3_navtest_read.sh); tests/test_s3_tgpseam.py pins that.
if [ -n "${R10_S3:-}" ]; then
pc_roll_nt() {
  local tag=$1 ck=$2 md5=$3 knock=$4 mode=$5 out
  out=$X23/nt_${tag}_${mode}.out
  pc_nt_preflight "$ck" "$md5" "$knock" "$mode"
  pc_do "bash $K/r10_s3_navtest_read.sh $tag $ck $md5 $knock $mode > $out 2>&1"
  pc_assert_grep "ZZNAVTESTDONE_$tag" "$out" "ZZFAIL_roll_${tag}_$mode"
  pc_emit "ZZROLLED_${tag}_$mode"
}
fi
if stage_done smoke; then echo "SKIP smoke"; else pc_roll_nt $R10_TAG $CK $MD5 none SMOKE20; stage_mark smoke; fi
if stage_done full; then echo "SKIP full"; else pc_roll_nt $R10_TAG $CK $MD5 none FULL; stage_mark full; fi
pc_score_all "$R10_TAG|$R10_TAG|R8_LEGAL=$X23/navtest/$R10_TAG/bridge_navtest/seam_R8_LEGAL.npz|R8_LEGAL_s1=$X23/navtest/$R10_TAG/bridge_navtest/seam_R8_LEGAL_s1.npz"
pc_emit "ZZR10NT_ALL_DONE_${R10_ARMU} step=$CH $(date -u +%FT%TZ)"
pc_end
