#!/usr/bin/env bash
# FLFORK (MM 4a3d05 / hold_r9_fl_kit, 2026-11-30): a COPY of stack/ops/r9e1_gate3/r9gate3_restart.sh for the FAM-1 FL arms (arm `<V>_fl1_filled` / `<V>_fl2_filled`, study e3). Two differences, every changed line marked FLFORK
# (tests/test_r9e3_kit_k2dc02_fl.py diffs this file against the D1 original and refuses any other difference):
#   1. the kit scripts chain / thor_gate / rec_explore / zg_env are shipped from stack/ops/r9e1_gate3 (blob-verified by fl_restart.sh), r9gate3_study.sh from THIS folder (the fork that maps `*_fl1_filled` to refcv9-full-fl1);
#   2. the dev-box FULL pinned driver (r9gate3_launch_pinned.ps1) is NOT started: the pinned check of a FL arm runs split (fl_pinned_split.sh), and the full driver reported DISK-LOW on D1 and wasted a launch.
# r9gate3_restart.sh <SHA40> -- DEV-BOX one-command re-entry of the E1 gate chain on a NEW tip (after the G-EVAL rig fix is landed).
#   ship tree -> suite plan + files -> kit -> the gate's own record job (OVF records must PASS) -> dev-box pinned driver (WMI) -> Thor explore + chain.
# Stops at the first refusal.  Everything long runs DETACHED; this script itself takes ~2 min.
# STUDY (R9_STUDY, default e1 = the E1 perception rig, exactly as before): R9_STUDY=e2 re-enters the same chain for the FULL-MODEL arm K0 (root r9e2, profile
#   refcv9-e2, argv prefix r9e2, explore arm K0, default arms "K0", dev-box stage F:/refcv9_e2/gate).  The definition lives in r9gate3_study.sh NEXT TO THIS SCRIPT (shipped to
#   $R/kit FIRST); the selector is handed to every child explicitly (ssh'd explore / rec_explore / chain: an env prefix; the WMI pinned driver: -Study / -Stage).
#   An e2 restart needs its REC12 (third argument) -- there is no default record commit -- and a kit already shipped to the e2 root (R9W_ROOT=$R bash r9w_ship.sh kit).
export PATH="/usr/bin:/bin:$PATH"; export MSYS_NO_PATHCONV=1; set -u
SHA="${1:?usage: r9gate3_restart.sh <SHA40> [ARMS quoted, default C0 C1] [REC12 = the records ovf_<ARM>_<c12> suffix]}"; C12="${SHA:0:12}"; GD=C:/Users/Admin/tanitad-push/.git
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; KIT=C:/Users/Admin/refcv8_pf/refcv9_warm/kit; PLANGEN=C:/Users/Admin/refcv8_pf/nt_build/trainer/code/make_thor_suite_plan.py
. "$HERE/r9gate3_study.sh" || { echo "REFUSED: unknown R9_STUDY (r9gate3_study.sh)"; exit 10; }    # R9_ROOT R9_PREFIX R9_PROFILE ... (one definition; refuses an unknown study)
R=$R9_ROOT; SE="R9_STUDY=$R9_STUDY"; DEVSTAGE_W="$(echo "$R9_DEVSTAGE" | sed 's|/|\\|g')"
DEVPY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; TIPBASE=d297ba563d8fddc0ce9cfb8380408878a3778fb2
die() { echo "REFUSED: $*"; exit 10; }
ARMS="${2:-$R9_DEFAULT_ARMS}"; REC12="${3:-$R9_DEFAULT_REC12}"
[ -n "$ARMS" ] || die "study $R9_STUDY has no default arm: name the arms (2nd argument, e.g. 'V' or 'V V_d1' for e3)"
r9_resolve_explore_arm "$ARMS" || die "study $R9_STUDY: ARMS '$ARMS' has no arm to explore"
echo "$REC12" | grep -qx "[0-9a-f]\{12\}" || die "REC12 must be 12 hex chars"
git --git-dir=$GD cat-file -e "$SHA^{commit}" || die "commit $SHA not in the mirror"
[ "$(git --git-dir=$GD ls-remote origin agent/arch-inf-20260803 | cut -c1-40)" = "$SHA" ] || die "$SHA is not the remote tip (git ls-remote)"
(cd $KIT && R9W_ROOT=$R R9W_SHIP_STAGE=$R9_SHIP_STAGE bash r9w_ship.sh tree $SHA) | tail -1 | grep -q ZZR9WSHIP-TREE-OKZZ || die "tree ship"
NS=$R9_DEVSTAGE/nts_$C12; mkdir -p $R9_DEVSTAGE
"$DEVPY" -I $PLANGEN --repo C:/Users/Admin/tanitad-push --tip $TIPBASE --cand $SHA --out $NS > $R9_DEVSTAGE/plan_$C12.log 2>&1 || die "suite plan (see $R9_DEVSTAGE/plan_$C12.log)"
ssh -n tanitad-thor "mkdir -p $R/suite_$C12 $R/kit $R/logs" && scp -q $NS/tree_tip.tar $NS/overlay.tar $NS/plan_thor.json tanitad-thor:$R/suite_$C12/ || die "suite files scp"
W="$(cd $NS && md5sum tree_tip.tar overlay.tar plan_thor.json | cut -c1-32 | tr '\n' ' ')"; G="$(ssh -n tanitad-thor "cd $R/suite_$C12 && md5sum tree_tip.tar overlay.tar plan_thor.json | cut -c1-32 | tr '\n' ' '")"
[ "$W" = "$G" ] || die "suite files md5 differ"
GATE3="$(cd "$HERE/../../../r9e1_gate3" && pwd)" || die "no stack/ops/r9e1_gate3 beside the fork"     # FLFORK
scp -q $HERE/r9gate3_study.sh $GATE3/r9gate3_chain.sh $GATE3/r9gate3_thor_gate.sh $GATE3/r9gate3_rec_explore.sh $GATE3/r9gate3_zg_env.sh tanitad-thor:$R/kit/ && ssh -n tanitad-thor "chmod +x $R/kit/r9gate3_*.sh" || die "kit scp"     # FLFORK: the study from the fork, the rest from the D1 chain folder
ssh -n tanitad-thor "mkdir -p $R/gate3 && echo '$ARMS' > $R/gate3/ARMS && echo $REC12 > $R/gate3/REC_C12 && cat $R/gate3/REC_C12" | grep -qx "$REC12" || die "arms/records stamp"
# a study other than e1 has not had its kit shipped by an earlier restart: the chain's precheck reads $R/kit/r9w_gsuite_precheck.py, so refuse HERE (not 3 h into the chain)
[ "$R9_STUDY" = e1 ] || ssh -n tanitad-thor "test -s $R/kit/r9w_gsuite_precheck.py" || die "no $R/kit/r9w_gsuite_precheck.py on Thor: ship the kit once with  (cd $KIT && R9W_ROOT=$R bash r9w_ship.sh kit)"
# the early record check runs on the arms whose records EXIST now (R9_PRECHECK_ARMS, default = all arms); the chain's own final gate re-reads
# every arm's records before it mints that arm's token, so an arm whose record is still being built only delays its own gate
PRE="${R9_PRECHECK_ARMS:-$ARMS}"
# a refusal names the cause the explore log RECORDS (its first REFUSED / non-PASS OVERFIT line), never an assumed one: B3 was dropped on 2026-11-04 as
# "a module in their closures changed" while its log said the pick found no record in run_box/ (the box-b3 kind defect, MM 2026-11-05)
for A in $PRE; do
  ssh -n tanitad-thor "cd $R && $SE bash kit/r9gate3_rec_explore.sh $A; grep -c 'G-MAP-OVERFIT PASS\|G-BOX-OVERFIT PASS' $R/gate3_explore_rec_${C12}_$A.log" | tail -1 | grep -qx 2 && continue
  why="$(ssh -n tanitad-thor "awk '/REFUSED/ || (/OVERFIT/ && !/PASS/) {print; exit}' $R/gate3_explore_rec_${C12}_$A.log" 2>/dev/null | tr -d '\r' | cut -c1-300)"
  die "OVF records not admissible for $A at $C12 (${why:-no REFUSED / OVERFIT line: read $R/gate3_explore_rec_${C12}_$A.log})"
done
[ -e $R9_DEVSTAGE/pinned_status.txt ] && mv $R9_DEVSTAGE/pinned_status.txt $R9_DEVSTAGE/pinned_status.$(date +%H%M%S).old
# FLFORK: the dev-box full pinned driver (r9gate3_launch_pinned.ps1) is NOT started here: the FL pinned check runs split, driven by fl_pinned_split.sh (chain stage E waits for its evidence)
ssh -n tanitad-thor "cd $R || exit 1; $SE nohup setsid bash kit/r9gate3_thor_gate.sh explore $R9_EXPLORE_ARM > logs/r9gate3_explore_${C12}_${R9_EXPLORE_ARM}.out 2>&1 < /dev/null &" ; sleep 2
ssh -n tanitad-thor "cd $R || exit 1; $SE nohup setsid bash kit/r9gate3_chain.sh >> logs/r9gate3_chain.out 2>&1 < /dev/null &" ; sleep 3
ssh -n tanitad-thor "tail -2 $R/logs/r9gate3_chain.out | cut -c1-160"; echo "ZZR9GATE3-RESTART-OKZZ $C12"
