#!/bin/bash
# pod_x3.sh [--dry] <chosen_step> -- RUNBOOK_X2X3 step 13 (X3: the bev_wp gate knockout) on backend B_POD (ADDENDUM2 P3 + P4 X3-C3):
#   1. C3 identity: the knockout wrapper with the flag OFF (tag r8id) vs B_POD's OWN plain roll (tag r8plain), both refcv8 EMA-48,852, SMOKE20,
#      x3_identity_check.py (<= 1e-3) and its --mutate arm (must exit 3)                                   GPU
#   2. r8off FULL (refcv8, wrapper OFF = the re-rolled unknocked arm, P3), r8knock FULL (ON), a1knock FULL (A1 chosen, ON)   GPU
#   3. scoring: tags r8off / r8knock / a1knock on the pod CPU backend (pod_common.sh pc_score_all)
# The unknocked A1 arm is pod_nt.sh's tag a1 (same chosen snapshot, same backend): run pod_nt.sh first.  Thor-banked rows are never paired.
# The launcher (x2x3_navtest_read.sh) looks for the knockout kit at $C/x2x3 (= /workspace/r8ns/code/x2x3); on the pod the kit lives in
# /workspace/r8ns/x2x3kit/x2x3, so this runner creates the symlink /workspace/r8ns/code/x2x3 -> x2x3kit/x2x3 if (and only if) it is absent.
#   nohup setsid bash /workspace/r8ns/x2x3kit/pod_x3.sh <chosen_step> > /workspace/r8ns/nt/x2x3/pod_x3.out 2>&1 < /dev/null &
# Markers: ZZREFUSE_<why> | ZZX3ID_PASS / ZZX3ID_MUTATE_RED | ZZROLLED_* | ZZSCORED_* | ZZFAIL_<stage> | ZZX3_ALL_DONE.
set -u
RUNNER=pod_x3
. /workspace/r8ns/x2x3kit/pod_common.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
CH=${1:-}
if [ -z "$CH" ] && [ $DRY = 1 ]; then CH=12478; echo "DRY: no <chosen_step> given, printing with 12478 (the real run REFUSES without one)"; fi
case "$CH" in 1560|3120|6239|9359|12478) ;; *) refuse ZZREFUSE_bad_chosen_step "'$CH'" 9;; esac
echo "pod_x3 start $(date -u +%FT%TZ) host=$(hostname) chosen=$CH dry=$DRY"
pc_shim
[ -e $SD/pod_nt.a1full.done ] || refuse ZZREFUSE_no_pod_nt_a1full "$SD/pod_nt.a1full.done missing (X3 pairs with pod_nt tag a1; the A1 FULL roll must be done)" 9
CK=$A1RUN/ckpt_ema_$CH.pt
MD5L=$PK/a1_md5.txt
[ -s $MD5L ] || refuse ZZREFUSE_no_md5_list "$MD5L" 10
MD5=""; if [ -s $MD5L ]; then MD5=$(grep "ckpt_ema_$CH.pt" $MD5L | cut -c1-32); [ ${#MD5} = 32 ] || refuse ZZREFUSE_md5_not_in_list "ckpt_ema_$CH.pt" 10; else MD5=0000000000000000000000000000dry0; fi
[ -s $NTD/AMENDMENT_ACK_X2X3.txt ] || refuse ZZREFUSE_no_go_ack "$NTD/AMENDMENT_ACK_X2X3.txt (MM writes it; never this script)" 10
for f in $R8_EMA $CK $K/gate_knockout.py $K/x3_identity_check.py $PREP/smoke20_tokens.json $PREP/shard_k0of4.json $X/controls/STOP_navtest.csv $PY; do
  pc_need "$f" ZZREFUSE_missing_input
done
pc_gpu_info
# the kit link the launcher needs (idempotent; never replaces anything)
if [ ! -e $C/x2x3 ]; then pc_do "ln -s $K $C/x2x3"; else echo "OK kit link present: $C/x2x3"; fi
pc_do "mkdir -p $X23/navtest"

# ---- 1. C3 identity (P4): wrapper OFF vs B_POD's own plain roll, same checkpoint, SMOKE20 ------------------------------------------------
if stage_done identity; then echo "SKIP identity"; else
  pc_roll_nt r8plain $R8_EMA $R8_EMA_MD5 none SMOKE20
  pc_roll_nt r8id $R8_EMA $R8_EMA_MD5 off SMOKE20
  NEW=$X23/navtest/r8id_SMOKE20/bridge_navtest/rows_R8_LEGAL.jsonl; BAN=$X23/navtest/r8plain_SMOKE20/bridge_navtest/rows_R8_LEGAL.jsonl
  pc_do "$PY $K/x3_identity_check.py --new $NEW --banked $BAN --out $X23/X3_identity.json > $X23/X3_identity.log 2>&1"
  pc_assert_grep 'ZZX3ID_PASS' $X23/X3_identity.log ZZFAIL_x3_identity
  pc_do "$PY $K/x3_identity_check.py --new $NEW --banked $BAN --out $X23/X3_identity_MUTATE.json --mutate > $X23/X3_identity_mutate.log 2>&1; mrc=\$?; echo mutate_rc=\$mrc; [ \$mrc = 3 ] || { echo ZZFAIL_x3_identity_mutation_arm_not_red; exit 3; }"
  pc_emit ZZX3ID_MUTATE_RED
  stage_mark identity
fi
# ---- 2. the three FULL reads (ACK required by the launcher) --------------------------------------------------------------------------
if stage_done r8off; then echo "SKIP r8off"; else pc_roll_nt r8off $R8_EMA $R8_EMA_MD5 off FULL; stage_mark r8off; fi
if stage_done r8knock; then echo "SKIP r8knock"; else pc_roll_nt r8knock $R8_EMA $R8_EMA_MD5 on FULL; stage_mark r8knock; fi
if stage_done a1knock; then echo "SKIP a1knock"; else pc_roll_nt a1knock $CK $MD5 on FULL; stage_mark a1knock; fi
# ---- 3. scoring ----------------------------------------------------------------------------------------------------------------------------------
pc_score_all \
  "r8off|r8off|R8_LEGAL=$X23/navtest/r8off/bridge_navtest/seam_R8_LEGAL.npz|R8_LEGAL_s1=$X23/navtest/r8off/bridge_navtest/seam_R8_LEGAL_s1.npz" \
  "r8knock|r8knock|R8_LEGAL=$X23/navtest/r8knock/bridge_navtest/seam_R8_LEGAL.npz|R8_LEGAL_s1=$X23/navtest/r8knock/bridge_navtest/seam_R8_LEGAL_s1.npz" \
  "a1knock|a1knock|R8_LEGAL=$X23/navtest/a1knock/bridge_navtest/seam_R8_LEGAL.npz|R8_LEGAL_s1=$X23/navtest/a1knock/bridge_navtest/seam_R8_LEGAL_s1.npz"
pc_emit "ZZX3_ALL_DONE $(date -u +%FT%TZ)"
pc_end
