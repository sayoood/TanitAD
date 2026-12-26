#!/bin/bash
# r10_attr_pull_read.sh <phase> -- dev box (Git Bash). The R10-SCR ATTRIBUTION read (R10-SCR ckpt_ema_21837 ranked by A1X-C's key; tag ra, pod dir r10read/r10scr_attr).
# Phases: pull | diag | families | read | all_read (= diag, families, read).  Pod access = read-only pod.sh tar streams (hook: POD_SH).
#   pull     : the attribution read's scores + seams + manifests, EQ_A1XC.json, r10_reach.json, r10_reach_attr.json and the pod driver out -> $WA
#   diag     : diag_progress_attr.py on the three seam files (attr, heads, A1X-C) -> $WA/diag_progress_attr.json   (beside the verdict; decides nothing)
#   families : paired_families_navsim.py, attr minus A1X-C, both seeds -> $WA/families/families_R10SCR_minus_A1XC_<seed>.json
#   read     : r10_attr_read.py read -> $WA/R10_R10SCR_ATTR_VERDICT.json
# Reuses what the arm read already banked / pulled and never re-pulls it: the heads read's scores (HEADS_SCORES, default the banked 2026-12-10-r10scr-read/scores), A1X-C's control (CW, as r10_pull_read.sh),
# the R10-SCR run record + G-LIVE (ARM_W = the arm read's pull folder), F_INF_A1XC.json (FINF).
# Env: STEP (required, 21837), A1XC_SELECTION (required), READKIT (export of the tip), WA (artifact folder), ARM_W, GLIVE_GATE_DIR / GLIVE_SMOKE_TS (as the arm read; refused by name if unset or @@FILL), POD_SH, MIRROR.
# Never prints the pod address. Nothing here deletes anything.
set -u
PH=${1:?phase}
WA=${WA:-E:/Projects/TanitAD-artifacts/mm/r10read/r10scr_attr}
ARM_W=${ARM_W:-E:/Projects/TanitAD-artifacts/mm/r10read/r10scr}
A1XC_W=${A1XC_W:-E:/Projects/TanitAD-artifacts/mm/a1xc}
CW=${CW:-$A1XC_W/navtest/x4c}
POD_SH=${POD_SH:-C:/Users/Admin/ep23_work/pod.sh}
PY=${PY:-C:/Users/Admin/venvs/tanitad/Scripts/python.exe}
KITDIR=$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)
READKIT=${READKIT:?set READKIT=<export of the tip; see RUNBOOK_ATTR step 0>}
INC=$READKIT/FlyWheels/TanitAD_EvalFlyWheel/incoming
export A1READ_CODE=${A1READ_CODE:-$INC/2026-12-02-nt-a1-navtest-read/code}
export R10_OLD_KIT_CODE=${R10_OLD_KIT_CODE:-$INC/2026-12-07-r10-arm-read/code}
B8=$INC/2026-10-19-refcv8-navsim/code/navsim_bars8.py
CI=$READKIT/taniteval/adapters/navsim_ci.py
FAMSRC=$INC/2026-10-21-refcv8-wiseft/families/code/paired_families_navsim.py
FAM=${FAM:-$READKIT/paired_families_navsim.readkit.py}
CAPL=${CAPL:-$INC/2026-12-04-capscorecard/fixtures}
K0=${K0:-$INC/2026-12-02-nt-a1-navtest-read/results/k0pod/K0_POD.json}
INP=${INP:-E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz}
HEADS_SCORES=${HEADS_SCORES:-$INC/2026-12-10-r10scr-read/scores}
HEADS_VERDICT=${HEADS_VERDICT:-$INC/2026-12-10-r10scr-read/R10_R10SCR_VERDICT.json}
FINF=${FINF:-$INC/2026-12-10-r10scr-read/F_INF_A1XC.json}
HEADS_SEAM_DIR=${HEADS_SEAM_DIR:-$ARM_W/r10read/r10scr/navtest/rs/bridge_navtest}
TREE_ID=${TREE_ID:-3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e_attr_426dfd7e}
export PYTHONPATH="$(cygpath -w $READKIT/taniteval 2>/dev/null || echo $READKIT/taniteval);${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=-1
mkdir -p "$WA"
say() { echo "$(date -u +%FT%TZ) [attr $PH] $*" | tee -a "$WA/r10_attr_pull_read.log"; }
STEP=${STEP:-}
need_step() { [ -n "$STEP" ] || { echo "ZZREFUSE_no_STEP set STEP=21837 (A1X-C's read step; MM rulings D1+D2)"; exit 9; }; [ "$STEP" = 21837 ] || { echo "ZZREFUSE_bad_STEP '$STEP' (the attribution read is of the step-21,837 checkpoint only)"; exit 9; }; }
need_sel() { [ -n "${A1XC_SELECTION:-}" ] || { echo "ZZREFUSE_no_A1XC_SELECTION set A1XC_SELECTION=<the sealed SELECTION_A1XC.json>"; exit 9; }
  [ -f "$A1XC_SELECTION" ] || { echo "ZZREFUSE_A1XC_SELECTION_not_a_file: $A1XC_SELECTION"; exit 9; }; }
need_glive() { for v in GLIVE_GATE_DIR GLIVE_SMOKE_TS; do eval "x=\${$v:-}"; case "$x" in ""|*@@FILL*) echo "ZZREFUSE_no_$v set $v=<the R10-SCR gate dir / smoke ts of the arm read's pull>"; exit 9;; esac; done; }
ctrl_csv() { echo "$CW/navtest/xc/scores_navtest/r8nt_xc_$1/r8nt_xc_$1.csv"; }
attr_csv() { echo "$WA/r10read/r10scr_attr/navtest/ra/scores_navtest/r8nt_ra_$1/r8nt_ra_$1.csv"; }
heads_csv() { echo "$HEADS_SCORES/r8nt_rs_$1.csv"; }
attr_seam() { echo "$WA/r10read/r10scr_attr/navtest/ra/bridge_navtest/seam_$1.npz"; }
case $PH in
pull)
  need_step
  bash $POD_SH "cd /workspace/r8ns/nt && tar cf - r10read/r10scr_attr/navtest/ra/scores_navtest r10read/r10scr_attr/navtest/ra/bridge_navtest/seam_R8_LEGAL.npz r10read/r10scr_attr/navtest/ra/bridge_navtest/seam_R8_LEGAL_s1.npz r10read/r10scr_attr/navtest/ra/bridge_navtest/seam_R8_LEGAL.manifest.json r10read/r10scr_attr/navtest/ra/bridge_navtest/seam_R8_LEGAL_s1.manifest.json r10read/r10scr_attr/eq_a1xc/EQ_A1XC.json r10read/r10scr_attr/r10_reach.json r10read/r10scr_attr/r10_reach_attr.json r10read/r10scr_attr/pod_r10_attr_nt.out" | tar xf - -C "$WA" || { say "pull failed"; exit 6; }
  say "pulled the attribution read (step $STEP) into $WA";;
diag)
  need_step
  $PY -I $KITDIR/code/diag_progress_attr.py "$(attr_seam R8_LEGAL)" "$HEADS_SEAM_DIR/seam_R8_LEGAL.npz" "$CW/navtest/xc/bridge_navtest/seam_R8_LEGAL.npz" "$WA/diag_progress_attr.json" > "$WA/diag_progress_attr.out" 2>&1
  $PY -I $KITDIR/code/diag_progress_attr.py "$(attr_seam R8_LEGAL_s1)" "$HEADS_SEAM_DIR/seam_R8_LEGAL_s1.npz" "$CW/navtest/xc/bridge_navtest/seam_R8_LEGAL_s1.npz" "$WA/diag_progress_attr_s1.json" >> "$WA/diag_progress_attr.out" 2>&1
  say "diag rc=$? $(tail -c 300 $WA/diag_progress_attr.out | tr '\n' ' ')";;
families)
  need_step
  [ -f "$FAM" ] || sed "s#^D = \"D:/Projects/TanitAD\"#D = \"$READKIT\"#" "$FAMSRC" > "$FAM"
  mkdir -p "$WA/families"
  for s in R8_LEGAL R8_LEGAL_s1; do   # seam-a = A1X-C (baseline), seam-b = the attribution read  =>  attr minus A1X-C (files named as r10_read.families_block expects for arm r10scr)
    $PY "$FAM" --inputs "$INP" --seam-a "$CW/navtest/xc/bridge_navtest/seam_$s.npz" --seam-b "$(attr_seam $s)" \
      --name-a "A1XC_$s" --name-b "R10SCRATTR_$s" --label "R10-SCR (A1X-C rank key) minus A1X-C navtest $s step $STEP (B_POD)" --out "$WA/families/families_R10SCR_minus_A1XC_$s.json" > "$WA/families/families_R10SCR_minus_A1XC_$s.log" 2>&1
    say "families $s rc=$?"
  done;;
read)
  need_step; need_sel; need_glive
  DJ=""; [ -f "$WA/diag_progress_attr.json" ] && DJ="--diag-json $WA/diag_progress_attr.json"
  FD=""; [ -d "$WA/families" ] && FD="--families-dir $WA/families"
  $PY $KITDIR/code/r10_attr_read.py read --inputs "$INP" --attr-s0 "$(attr_csv R8_LEGAL)" --attr-s1 "$(attr_csv R8_LEGAL_s1)" --heads-s0 "$(heads_csv R8_LEGAL)" --heads-s1 "$(heads_csv R8_LEGAL_s1)" \
    --ctrl-s0 "$(ctrl_csv R8_LEGAL)" --ctrl-s1 "$(ctrl_csv R8_LEGAL_s1)" --arm-step $STEP --ctrl-step $STEP --f-inf-file "$FINF" --a1xc-selection "$A1XC_SELECTION" \
    --run-dir "$ARM_W/runs/nt-r10scr-s0" --glive-json "$ARM_W/$GLIVE_GATE_DIR/evidence/G-LIVE.json" --glive-metrics "$ARM_W/$GLIVE_GATE_DIR/smoke/$GLIVE_SMOKE_TS/metrics.jsonl" \
    --cap-labels-dir "$CAPL" --k0pod-json "$K0" --heads-verdict "$HEADS_VERDICT" --eq-json "$WA/r10read/r10scr_attr/eq_a1xc/EQ_A1XC.json" \
    --reach-json "$WA/r10read/r10scr_attr/r10_reach.json" --reach-attr-json "$WA/r10read/r10scr_attr/r10_reach_attr.json" --tree-id "$TREE_ID" $FD $DJ --out-dir "$WA" \
    --a1read-code "$A1READ_CODE" --bars8-path "$B8" --ci-path "$CI" > "$WA/attr.read.out" 2> "$WA/attr.read.err"
  say "read rc=$? $(tail -c 300 $WA/attr.read.out | tr '\n' ' ') $(tail -c 300 $WA/attr.read.err | tr '\n' ' ')";;
all_read) for p in diag families read; do bash "$0" $p || exit $?; done;;
*) echo "phase pull|diag|families|read|all_read"; exit 2;;
esac
