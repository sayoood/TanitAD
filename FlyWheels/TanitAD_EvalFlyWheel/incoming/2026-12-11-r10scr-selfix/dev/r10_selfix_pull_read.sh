#!/bin/bash
# r10_selfix_pull_read.sh <phase> [sv|sp] -- dev box (Git Bash). The R10-SCR-SELFIX read (R10-SCR ckpt_ema_21837 ranked by `veto` (sv) and `ep_geom` (sp); pod dirs r10read/r10scr_selfix_<arm>, tags sv / sp).
# Phases: pull <arm> | diag <arm> | families <arm> | read | all_read (= for each arm: diag, families; then read).  Pod access = read-only pod.sh tar streams (hook: POD_SH).
#   pull <arm>     : the arm's scores + seams + manifests, EQ_A1XC.json, r10_reach.json, r10_reach_selfix.json, progress_threshold.json (sp), selfix_stats.json (FULL roll) and the pod driver out -> $WA/<arm>
#   diag <arm>     : diag_progress_selfix.py on the three seam files (arm, attr, A1X-C), both seeds -> $WA/<arm>/diag_progress_selfix.json (+ _s1)   (beside the verdict; carries switch_reached_the_roll)
#   families <arm> : paired_families_navsim.py, arm minus A1X-C (read as the arm-read machinery names it, FAMILIES `R10SCR`) and arm minus attr (`<ARM>` minus `ATTR`), both seeds
#   read           : r10_selfix_read.py read (both arms) -> $WA/R10_R10SCR_SELFIX_VERDICT.json
# The comparator is NEVER re-rolled: attr = the banked attribution read (ATTR_SCORES = its banked scores, ATTR_VERDICT = its banked verdict, ATTR_W = its pulled folder for the seams).
# Reuses what the earlier reads banked and never re-pulls it: A1X-C's control (CW), the R10-SCR run record + G-LIVE (ARM_W), F_INF_A1XC.json (FINF).
# Env: STEP (required, 21837), A1XC_SELECTION (required), READKIT (export of the tip), WA (artifact folder), ARM_W, ATTR_W, GLIVE_GATE_DIR / GLIVE_SMOKE_TS (refused by name if unset or @@FILL), POD_SH, MIRROR.
# Never prints the pod address. Nothing here deletes anything.
set -u
PH=${1:?phase}
ARM=${2:-}
WA=${WA:-E:/Projects/TanitAD-artifacts/mm/r10read/r10scr_selfix}
ARM_W=${ARM_W:-E:/Projects/TanitAD-artifacts/mm/r10read/r10scr}
ATTR_W=${ATTR_W:-E:/Projects/TanitAD-artifacts/mm/r10read/r10scr_attr}
A1XC_W=${A1XC_W:-E:/Projects/TanitAD-artifacts/mm/a1xc}
CW=${CW:-$A1XC_W/navtest/x4c}
POD_SH=${POD_SH:-C:/Users/Admin/ep23_work/pod.sh}
PY=${PY:-C:/Users/Admin/venvs/tanitad/Scripts/python.exe}
KITDIR=$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)
READKIT=${READKIT:?set READKIT=<export of the tip; see RUNBOOK_SELFIX step 0>}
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
ATTR_SCORES=${ATTR_SCORES:-$INC/2026-12-10-r10scr-attr/results/read/scores}
ATTR_VERDICT=${ATTR_VERDICT:-$INC/2026-12-10-r10scr-attr/results/read/R10_R10SCR_ATTR_VERDICT.json}
FINF=${FINF:-$INC/2026-12-10-r10scr-read/F_INF_A1XC.json}
ATTR_SEAM_DIR=${ATTR_SEAM_DIR:-$ATTR_W/r10read/r10scr_attr/navtest/ra/bridge_navtest}
TREE_ID=${TREE_ID:-3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e_selfix_3417666a}
export PYTHONPATH="$(cygpath -w $READKIT/taniteval 2>/dev/null || echo $READKIT/taniteval);${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=-1
mkdir -p "$WA"
say() { echo "$(date -u +%FT%TZ) [selfix $PH $ARM] $*" | tee -a "$WA/r10_selfix_pull_read.log"; }
STEP=${STEP:-}
need_step() { [ -n "$STEP" ] || { echo "ZZREFUSE_no_STEP set STEP=21837 (A1X-C's read step; MM rulings D1+D2)"; exit 9; }; [ "$STEP" = 21837 ] || { echo "ZZREFUSE_bad_STEP '$STEP' (the selfix read is of the step-21,837 checkpoint only)"; exit 9; }; }
need_arm() { case "$ARM" in sv|sp) ;; *) echo "ZZREFUSE_bad_arm '$ARM' (sv|sp)"; exit 9;; esac; }
need_sel() { [ -n "${A1XC_SELECTION:-}" ] || { echo "ZZREFUSE_no_A1XC_SELECTION set A1XC_SELECTION=<the sealed SELECTION_A1XC.json>"; exit 9; }
  [ -f "$A1XC_SELECTION" ] || { echo "ZZREFUSE_A1XC_SELECTION_not_a_file: $A1XC_SELECTION"; exit 9; }; }
need_glive() { for v in GLIVE_GATE_DIR GLIVE_SMOKE_TS; do eval "x=\${$v:-}"; case "$x" in ""|*@@FILL*) echo "ZZREFUSE_no_$v set $v=<the R10-SCR gate dir / smoke ts of the arm read's pull>"; exit 9;; esac; done; }
ctrl_csv() { echo "$CW/navtest/xc/scores_navtest/r8nt_xc_$1/r8nt_xc_$1.csv"; }
attr_csv() { echo "$ATTR_SCORES/r8nt_ra_$1.csv"; }
x_dir() { echo "$WA/$1/r10read/r10scr_selfix_$1/navtest/$1"; }
x_csv() { echo "$(x_dir $1)/scores_navtest/r8nt_$1_$2/r8nt_$1_$2.csv"; }
x_seam() { echo "$(x_dir $1)/bridge_navtest/seam_$2.npz"; }
ctrl_seam() { echo "$CW/navtest/xc/bridge_navtest/seam_$1.npz"; }
attr_seam() { echo "$ATTR_SEAM_DIR/seam_$1.npz"; }
case $PH in
pull)
  need_step; need_arm
  mkdir -p "$WA/$ARM"
  R=r10read/r10scr_selfix_$ARM
  bash $POD_SH "cd /workspace/r8ns/nt && tar cf - $R/navtest/$ARM/scores_navtest $R/navtest/$ARM/bridge_navtest/seam_R8_LEGAL.npz $R/navtest/$ARM/bridge_navtest/seam_R8_LEGAL_s1.npz $R/navtest/$ARM/bridge_navtest/seam_R8_LEGAL.manifest.json $R/navtest/$ARM/bridge_navtest/seam_R8_LEGAL_s1.manifest.json $R/navtest/$ARM/selfix_stats.json $R/eq_a1xc/EQ_A1XC.json $R/r10_reach.json $R/r10_reach_selfix.json $R/progress_threshold.json $R/pod_r10_selfix_nt.out" | tar xf - -C "$WA/$ARM" || { say "pull failed"; exit 6; }
  say "pulled the $ARM read (step $STEP) into $WA/$ARM";;
diag)
  need_step; need_arm
  D=$WA/$ARM
  $PY -I $KITDIR/code/diag_progress_selfix.py "$(x_seam $ARM R8_LEGAL)" "$(attr_seam R8_LEGAL)" "$(ctrl_seam R8_LEGAL)" "$D/diag_progress_selfix.json" > "$D/diag_progress_selfix.out" 2>&1
  $PY -I $KITDIR/code/diag_progress_selfix.py "$(x_seam $ARM R8_LEGAL_s1)" "$(attr_seam R8_LEGAL_s1)" "$(ctrl_seam R8_LEGAL_s1)" "$D/diag_progress_selfix_s1.json" >> "$D/diag_progress_selfix.out" 2>&1
  say "diag rc=$? $(tail -c 300 $D/diag_progress_selfix.out | tr '\n' ' ')";;
families)
  need_step; need_arm
  [ -f "$FAM" ] || sed "s#^D = \"D:/Projects/TanitAD\"#D = \"$READKIT\"#" "$FAMSRC" > "$FAM"
  UP=$(echo $ARM | tr a-z A-Z)
  mkdir -p "$WA/$ARM/families_a1xc" "$WA/$ARM/families_attr"
  for s in R8_LEGAL R8_LEGAL_s1; do
    # arm minus A1X-C (the file name the arm-read machinery expects for arm r10scr): seam-a = A1X-C (baseline), seam-b = the arm's read
    $PY "$FAM" --inputs "$INP" --seam-a "$(ctrl_seam $s)" --seam-b "$(x_seam $ARM $s)" --name-a "A1XC_$s" --name-b "R10SCR${UP}_$s" \
      --label "R10-SCR ($ARM) minus A1X-C navtest $s step $STEP (B_POD)" --out "$WA/$ARM/families_a1xc/families_R10SCR_minus_A1XC_$s.json" > "$WA/$ARM/families_a1xc/families_R10SCR_minus_A1XC_$s.log" 2>&1
    say "families (vs A1X-C) $s rc=$?"
    # arm minus attr: seam-a = attr (the banked comparator), seam-b = the arm's read  =>  files families_<ARM>_minus_ATTR_<seed>.json (read by r10_selfix_read.families_block_vs)
    $PY "$FAM" --inputs "$INP" --seam-a "$(attr_seam $s)" --seam-b "$(x_seam $ARM $s)" --name-a "ATTR_$s" --name-b "${UP}_$s" \
      --label "R10-SCR ($ARM) minus attr (blended) navtest $s step $STEP (B_POD)" --out "$WA/$ARM/families_attr/families_${UP}_minus_ATTR_$s.json" > "$WA/$ARM/families_attr/families_${UP}_minus_ATTR_$s.log" 2>&1
    say "families (vs attr) $s rc=$?"
  done;;
read)
  need_step; need_sel; need_glive
  ARGS=""
  for a in sv sp; do
    D=$WA/$a
    ARGS="$ARGS --$a-s0 $(x_csv $a R8_LEGAL) --$a-s1 $(x_csv $a R8_LEGAL_s1) --$a-eq-json $D/r10read/r10scr_selfix_$a/eq_a1xc/EQ_A1XC.json --$a-reach-json $D/r10read/r10scr_selfix_$a/r10_reach.json"
    ARGS="$ARGS --$a-reach-selfix-json $D/r10read/r10scr_selfix_$a/r10_reach_selfix.json --$a-diag-json $D/diag_progress_selfix.json --$a-stats-json $D/r10read/r10scr_selfix_$a/navtest/$a/selfix_stats.json"
    ARGS="$ARGS --$a-fam-a1xc-dir $D/families_a1xc --$a-fam-attr-dir $D/families_attr"
  done
  $PY $KITDIR/code/r10_selfix_read.py read --inputs "$INP" --attr-s0 "$(attr_csv R8_LEGAL)" --attr-s1 "$(attr_csv R8_LEGAL_s1)" --ctrl-s0 "$(ctrl_csv R8_LEGAL)" --ctrl-s1 "$(ctrl_csv R8_LEGAL_s1)" \
    --arm-step $STEP --ctrl-step $STEP --f-inf-file "$FINF" --a1xc-selection "$A1XC_SELECTION" --run-dir "$ARM_W/runs/nt-r10scr-s0" \
    --glive-json "$ARM_W/$GLIVE_GATE_DIR/evidence/G-LIVE.json" --glive-metrics "$ARM_W/$GLIVE_GATE_DIR/smoke/$GLIVE_SMOKE_TS/metrics.jsonl" --cap-labels-dir "$CAPL" --k0pod-json "$K0" \
    --attr-verdict "$ATTR_VERDICT" --tree-id "$TREE_ID" $ARGS --out-dir "$WA" --a1read-code "$A1READ_CODE" --bars8-path "$B8" --ci-path "$CI" > "$WA/selfix.read.out" 2> "$WA/selfix.read.err"
  say "read rc=$? $(tail -c 300 $WA/selfix.read.out | tr '\n' ' ') $(tail -c 300 $WA/selfix.read.err | tr '\n' ' ')";;
all_read) for a in sv sp; do for p in diag families; do bash "$0" $p $a || exit $?; done; done; bash "$0" read;;
*) echo "phase pull <arm>|diag <arm>|families <arm>|read|all_read"; exit 2;;
esac
