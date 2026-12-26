#!/bin/bash
# LEVEL 3 launch-gate mint ON THE POD (prepared 2026-12-04, NOT EXECUTED).  Run as root on the pod.   The MM runs it; nothing here is run by the prep agent for real.
#   usage:  pod_mint.sh pkg   <landed-40hex>      cut the landed commit into $PKG (refe/ code/ splits/ eval/) and write SHIP_MANIFEST.json (commit-bound; ZZSHIP_OK)
#           pod_mint.sh suite s0red|s1            G-SUITE pre-run (CPU, signed evidence, accepted by `run` for 12 h iff every binding re-measures equal)
#           pod_mint.sh mint  s0red|s1            REAL MINT.  Needs CONFIRM_MINT=yes.  Writes $RUN/LAUNCH_TOKEN.json (s0red) or $RUN/LAUNCH_TOKEN_S1.json (s1), only on PASS
#           pod_mint.sh verify s0red|s1           re-measure the token against the tree + data NOW (what l3_train.require_token does at every unit launch)
# Key: ~/.config/tanitad/launch_gate.key (gate_token.default_key_file).  Created by the FIRST `suite`/`mint` on this host (32 random bytes, mode 0600, never inside $PKG), never printed, never copied.
#   Do NOT export TANITAD_GATE_KEY_FILE here: l3_train.require_token loads the DEFAULT path (create=False) in the chain's env, so mint and train must use the same default path.
set -u
R=/workspace/refe; RUN=$R/run; G=$R/gate_l3; PKG=${PKG:-$R/pkg_l3}; PY=$R/venv/bin/python; CLONE=$R/gateprep/landclone
PK="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
REPO_URL=${REPO_URL:?set REPO_URL to the PUBLIC https clone url of the repo (git remote get-url origin on the dev box, minus any credential)}
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$R/gateprep/pyt PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} MKL_NUM_THREADS=${OMP_NUM_THREADS:-16} CUBLAS_WORKSPACE_CONFIG=:4096:8 REFE_BACKBONE_ROOT=$R/smoke/empty_bb
unset TANITAD_GATE_KEY_FILE TANITAD_L3_GATE_TOKEN TANITAD_GATE_ARM
export TMPDIR=$R/gateprep/tmp; mkdir -p $TMPDIR $G
die() { echo "pod_mint: $*" >&2; exit 1; }
# argv: EXACTLY the chain's TRAIN argv (the token binds it byte for byte, every unit relaunch re-checks it).  Taken from the chain's own DRY output, so it cannot drift.  UNIT_STEPS / STATE_EVERY must stay the chain defaults (20 / 10): both are IN the argv.
args_of() {   # args_of <seed>
  local seed=$1
  (cd $RUN && PKG=$PKG DRY=1 STAGES=TRAIN ${CHAIN:-./l3_chain.sh} 2>&1 | grep -a 'l3_train.py' | sed -n "$((seed+1))p" | sed -E 's/.*l3_train\.py //')
}
case "${1:-}" in
 pkg)
  C=${2:?landed 40-hex commit}; [[ $C =~ ^[0-9a-f]{40}$ ]] || die "not a 40-hex sha"
  [ -d $CLONE/.git ] || { git clone -q --depth 1 --filter=blob:none --no-checkout $REPO_URL $CLONE || die clone; }
  cd $CLONE && git sparse-checkout init --cone && git sparse-checkout set "$PK/refe" "$PK/code" "$PK/splits" "$PK/eval" || die sparse
  git fetch -q --depth 1 origin $C || die "fetch $C (is it pushed?)"
  git checkout -q --detach $C || die checkout;  [ "$(git rev-parse HEAD)" = "$C" ] || die "HEAD != $C"
  [ -e $PKG ] && die "$PKG exists: refusing to overwrite (move it aside by hand)"
  mkdir $PKG && for d in refe code splits eval; do cp -r "$CLONE/$PK/$d" $PKG/$d || die "cp $d"; done
  (cd $PKG/refe && $PY launch_gate.py ship-manifest --pkg $PKG --commit $C --git-dir $CLONE/.git --repo-prefix "$PK/" --out $PKG/SHIP_MANIFEST.json) | tail -n 2 | grep -a ZZSHIP_OK || die "ship-manifest not ZZSHIP_OK"
  $PY -c "import json,sys; sys.exit(0 if json.load(open('$PKG/SHIP_MANIFEST.json'))['commit']=='$C' else 1)" || die "manifest commit != $C"
  echo "PKG ready: $PKG @ $C" ;;
 suite)
  P=${2:?s0red|s1}; [ -f $PKG/SHIP_MANIFEST.json ] || die "no $PKG/SHIP_MANIFEST.json: run pkg first"
  cd $PKG/refe && $PY launch_gate.py suite-prerun --profile refe_level3_$P --pkg $PKG --out $G/suite_evidence_$P.json ;;      # the evidence is bound to the profile name: one per profile; `mint` picks up the matching file
 mint)
  P=${2:?s0red|s1}; [ "${CONFIRM_MINT:-}" = yes ] || die "this is a REAL MINT: set CONFIRM_MINT=yes"
  case $P in s0red) SEED=0; PROF=refe_level3_s0red; TOK=$RUN/LAUNCH_TOKEN.json;; s1) SEED=1; PROF=refe_level3_s1; TOK=$RUN/LAUNCH_TOKEN_S1.json;; *) die "profile";; esac
  [ -f $PKG/SHIP_MANIFEST.json ] || die "no SHIP_MANIFEST.json (pod_mint.sh pkg <commit>)"
  [ ! -e $TOK ] || die "$TOK exists"
  ARGS=$(args_of $SEED); [ -n "$ARGS" ] || die "could not read the chain's argv"
  OUT=$(echo "$ARGS" | sed -E 's/.*--out ([^ ]+).*/\1/'); [ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT" 2>/dev/null)" ] || die "--out $OUT exists and is not empty (the gate refuses; a mint must precede the run)"
  EV=""; [ -f $G/suite_evidence_$P.json ] && EV="--suite-evidence $G/suite_evidence_$P.json"
  rm -rf $G/$P; mkdir -p $G/$P
  cd $PKG/refe && $PY launch_gate.py run --profile $PROF --pkg $PKG --args "$ARGS" --out-dir $G/$P $EV 2>&1 | tee $G/$P.log | grep -aE "G-[A-Z]+ |verdict|ZZGATE|REASON|timing" 
  T=$(ls $G/$P/PASS_*.json 2>/dev/null | head -n 1); [ -n "$T" ] || die "no PASS token: $G/$P.log"
  cp $T $TOK && echo "TOKEN $TOK (from $T)"
  stat -c '%a %n' ~/.config/tanitad/launch_gate.key | sed 's/.*launch/key mode: launch/' ;;
 verify)
  P=${2:?s0red|s1}; case $P in s0red) SEED=0; PROF=refe_level3_s0red; TOK=$RUN/LAUNCH_TOKEN.json;; s1) SEED=1; PROF=refe_level3_s1; TOK=$RUN/LAUNCH_TOKEN_S1.json;; esac
  ARGS=$(args_of $SEED); cd $PKG/refe && $PY launch_gate.py verify --token $TOK --args "$ARGS" --pkg $PKG --profile $PROF ;;
 *) sed -n 1,9p "$0"; exit 2;;
esac
