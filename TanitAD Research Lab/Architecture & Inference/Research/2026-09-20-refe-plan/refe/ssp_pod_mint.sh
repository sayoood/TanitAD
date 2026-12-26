#!/bin/bash
# SSPOOL launch-gate mint ON THE POD (MM 2026-12-06, from Level 3's pod_mint.sh; NOT EXECUTED yet).  Run as root on the pod, after the SSPOOL closure change has landed (after Level 3 ends).
#   usage:  ssp_pod_mint.sh pkg    <landed-40hex>   cut the landed commit into $PKG (refe/ code/ splits/ eval/) + SHIP_MANIFEST.json (commit-bound; ZZSHIP_OK)
#           ssp_pod_mint.sh suite  <ARM>            G-SUITE pre-run (CPU, signed evidence, accepted by `mint` for 12 h iff every binding re-measures equal)
#           ssp_pod_mint.sh mint   <ARM>            REAL MINT.  Needs CONFIRM_MINT=yes.  Writes $RUN/LAUNCH_TOKEN_<ARM>.json, only on PASS
#           ssp_pod_mint.sh verify <ARM>            re-measure the token against the tree + data NOW (what ssp_train.require_token does at every unit launch)
#   ARM in SS_S0RED L2P_S0RED SS_S1 L2P_S1  (profiles refe_ss_s0red refe_l2p_s0red refe_ss_s1 refe_l2p_s1)  |  L2PBCE_S0RED SSBCE_S0RED  (REFe-BCE: profiles refe_l2pbce_s0red refe_ssbce_s0red; gamma 0.0).
#   FAMILY (env; default ssp, or bce when ARM names a *BCE_* arm): ssp = RUN $R/run_ssp, gate dir $R/gate_ssp, PKG $R/ssp/pkg_ssp, clone $R/ssp/landclone (as before);  bce = RUN $R/run_bce, gate dir $R/gate_bce,
#   PKG $R/ssp/pkg_bce, clone $R/ssp/landclone_bce, so nothing under run_ssp / gate_ssp / pkg_ssp is read for writing.  `pkg` has no ARM: run it as  FAMILY=bce ssp_pod_mint.sh pkg <sha>.  FAMILY=bce REFUSES a RUN or G named run_ssp / gate_ssp.  The s1 arms only after the MM writes $RUN/markers/S1_GO (R7; L2P_S1 also COMP_IS_L2P).
# Key: ~/.config/tanitad/launch_gate.key (gate_token.default_key_file), the SAME default path Level 3 uses; never printed, never copied, never inside $PKG.
#   Do NOT export TANITAD_GATE_KEY_FILE: ssp_train.require_token loads the DEFAULT path in the chain's env, so mint and train must use the same path.
# argv: EXACTLY the chain's TRAIN argv, read from the chain's own DRY output (so it cannot drift).  UNIT_STEPS / STATE_EVERY must stay the chain defaults (both are IN the argv).
set -u
R=${R:-/workspace/refe}
FAMILY=${FAMILY:-}; if [ -z "$FAMILY" ]; then case "${2:-}" in *BCE_*) FAMILY=bce;; *) FAMILY=ssp;; esac; fi
case $FAMILY in
  ssp) F=ssp; F_PKG=pkg_ssp; F_CLONE=landclone;;
  bce) F=bce; F_PKG=pkg_bce; F_CLONE=landclone_bce;;
  *) echo "ssp_pod_mint: FAMILY must be ssp or bce, not '$FAMILY'" >&2; exit 2;;
esac
RUN=${RUN:-$R/run_$F}; G=${G:-$R/gate_$F}; PKG=${PKG:-$R/ssp/$F_PKG}; PY=$R/venv/bin/python; CLONE=${CLONE:-$R/ssp/$F_CLONE}; CHAIN=${CHAIN:-$RUN/ssp_chain.sh}
if [ "$FAMILY" = bce ]; then case "${RUN%/}:${G%/}:${PKG%/}" in */run_ssp:*|*:*/gate_ssp:*|*:*/pkg_ssp) echo "ssp_pod_mint: FAMILY=bce must never use run_ssp / gate_ssp / pkg_ssp (RUN=$RUN G=$G PKG=$PKG)" >&2; exit 2;; esac; fi
PK="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
REPO_URL=${REPO_URL:?set REPO_URL to the PUBLIC https clone url of the repo (no credential)}
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$R/gateprep/pyt PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} MKL_NUM_THREADS=${OMP_NUM_THREADS:-16} CUBLAS_WORKSPACE_CONFIG=:4096:8 REFE_BACKBONE_ROOT=$R/smoke/empty_bb
unset TANITAD_GATE_KEY_FILE TANITAD_SS_GATE_TOKEN TANITAD_GATE_ARM
export TMPDIR=$R/gateprep/tmp; mkdir -p $TMPDIR $G
die() { echo "ssp_pod_mint: $*" >&2; exit 1; }
prof_of() {
  case $1 in
    SS_S0RED) [ $FAMILY = ssp ] && echo refe_ss_s0red;; L2P_S0RED) [ $FAMILY = ssp ] && echo refe_l2p_s0red;; SS_S1) [ $FAMILY = ssp ] && echo refe_ss_s1;; L2P_S1) [ $FAMILY = ssp ] && echo refe_l2p_s1;;
    L2PBCE_S0RED) [ $FAMILY = bce ] && echo refe_l2pbce_s0red;; SSBCE_S0RED) [ $FAMILY = bce ] && echo refe_ssbce_s0red;;
    *) die "ARM must be SS_S0RED|L2P_S0RED|SS_S1|L2P_S1 (FAMILY=ssp) or L2PBCE_S0RED|SSBCE_S0RED (FAMILY=bce), not '$1'";;
  esac | grep . || die "ARM '$1' does not belong to FAMILY=$FAMILY"
}
args_of() {   # args_of <ARM>: the chain's DRY TRAIN line for this arm, minus everything up to "ssp_train.py "
  local a=$1 n
  n=$(cd $RUN && FAMILY=$FAMILY RUN=$RUN PKG=$PKG DRY=1 STAGES=TRAIN bash $CHAIN 2>&1 | grep -a "LAUNCH_TOKEN_$a.json" | grep -a -c 'ssp_train.py')
  [ "$n" = 1 ] || die "the chain's DRY output holds $n TRAIN line(s) for $a (expected 1; s1 arms need S1_GO)"
  (cd $RUN && FAMILY=$FAMILY RUN=$RUN PKG=$PKG DRY=1 STAGES=TRAIN bash $CHAIN 2>&1 | grep -a "LAUNCH_TOKEN_$a.json" | grep -a 'ssp_train.py' | sed -E 's/.*ssp_train\.py //')
}
case "${1:-}" in
 pkg)
  C=${2:?landed 40-hex commit}; [[ $C =~ ^[0-9a-f]{40}$ ]] || die "not a 40-hex sha"
  [ -d $CLONE/.git ] || { git clone -q --depth 1 --filter=blob:none --no-checkout $REPO_URL $CLONE || die clone; }
  cd $CLONE && git sparse-checkout init --cone && git sparse-checkout set "$PK/refe" "$PK/code" "$PK/splits" "$PK/eval" || die sparse
  git fetch -q --depth 1 origin $C || die "fetch $C (is it pushed?)"
  git checkout -q --detach $C || die checkout;  [ "$(git rev-parse HEAD)" = "$C" ] || die "HEAD != $C"
  [ -e $PKG ] && die "$PKG exists: refusing to overwrite (move it aside by hand)"
  mkdir -p $(dirname $PKG) && mkdir $PKG && for d in refe code splits eval; do cp -r "$CLONE/$PK/$d" $PKG/$d || die "cp $d"; done
  for f in ssp_train.py ssp_chain.sh ssp_stage_pod.py ssp_judge_align.py ssp_pod_check.py; do [ -f $PKG/refe/$f ] || die "$f is not in the landed refe/ (land the SSPOOL closure change first)"; done
  (cd $PKG/refe && $PY launch_gate.py ship-manifest --pkg $PKG --commit $C --git-dir $CLONE/.git --repo-prefix "$PK/" --out $PKG/SHIP_MANIFEST.json) | tail -n 2 | grep -a ZZSHIP_OK || die "ship-manifest not ZZSHIP_OK"
  $PY -c "import json,sys; sys.exit(0 if json.load(open('$PKG/SHIP_MANIFEST.json'))['commit']=='$C' else 1)" || die "manifest commit != $C"
  cmp -s $PKG/refe/ssp_chain.sh $CHAIN || echo "NOTE: $CHAIN differs from the landed refe/ssp_chain.sh: copy the landed one to $CHAIN before minting (the argv is read from $CHAIN)"
  echo "PKG ready: $PKG @ $C" ;;
 suite)
  A=${2:?ARM}; P=$(prof_of $A) || exit 1; [ -f $PKG/SHIP_MANIFEST.json ] || die "no $PKG/SHIP_MANIFEST.json: run pkg first"
  cd $PKG/refe && $PY launch_gate.py suite-prerun --profile $P --pkg $PKG --out $G/suite_evidence_$P.json ;;
 mint)
  A=${2:?ARM}; P=$(prof_of $A) || exit 1; [ "${CONFIRM_MINT:-}" = yes ] || die "this is a REAL MINT: set CONFIRM_MINT=yes"
  TOK=$RUN/LAUNCH_TOKEN_$A.json
  [ -f $PKG/SHIP_MANIFEST.json ] || die "no SHIP_MANIFEST.json (ssp_pod_mint.sh pkg <commit>)"
  cmp -s $PKG/refe/ssp_chain.sh $CHAIN || die "$CHAIN differs from the landed refe/ssp_chain.sh"
  [ ! -e $TOK ] || die "$TOK exists"
  ARGS=$(args_of $A); [ -n "$ARGS" ] || die "could not read the chain's argv"
  OUT=$(echo "$ARGS" | sed -E 's/.*--out ([^ ]+).*/\1/'); [ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT" 2>/dev/null)" ] || die "--out $OUT exists and is not empty (the gate refuses; a mint must precede the run)"
  EV=""; [ -f $G/suite_evidence_$P.json ] && EV="--suite-evidence $G/suite_evidence_$P.json"
  [ -e $G/$P ] && die "$G/$P exists from an earlier mint attempt: move it aside by hand (this script never deletes)"
  mkdir -p $G/$P
  cd $PKG/refe && $PY launch_gate.py run --profile $P --pkg $PKG --args "$ARGS" --out-dir $G/$P $EV 2>&1 | tee $G/$P.log | grep -aE "G-[A-Z]+ |verdict|ZZGATE|REASON|timing"
  T=$(ls $G/$P/PASS_*.json 2>/dev/null | head -n 1); [ -n "$T" ] || die "no PASS token: $G/$P.log"
  cp $T $TOK && echo "TOKEN $TOK (from $T)"
  stat -c '%a %n' ~/.config/tanitad/launch_gate.key | sed 's/.*launch/key mode: launch/' ;;
 verify)
  A=${2:?ARM}; P=$(prof_of $A) || exit 1; TOK=$RUN/LAUNCH_TOKEN_$A.json
  ARGS=$(args_of $A); cd $PKG/refe && $PY launch_gate.py verify --token $TOK --args "$ARGS" --pkg $PKG --profile $P ;;
 *) sed -n 1,10p "$0"; exit 2;;
esac
