#!/bin/bash
# r10_pull_read.sh <arm> <phase> -- dev box (Git Bash). arm = r10bev | r10scr | r10wps (r10bev and r10scr have their sealed rules encoded in r10_read.py).
# Phases: pull_ctrl | pull | f_inf | read | families | all_read (= f_inf then read then families).  Pod access = read-only pod.sh tar streams.
#   pull_ctrl : A1X-C's matched navtest read (CSVs, seams, manifests) from the pod's x4c -> $CW   (skip if $A1XC_W already holds the a1xc pull_nt output)
#   pull      : the arm's navtest scores + seams + manifests, and its run record (metrics.jsonl summary.json zerograd_gate.json) -> $W/<arm>
#   f_inf     : r10_read.py f_inf -> $W/F_INF_A1XC.json  (A1X-C's own two reads only; never R10 data)
#   read      : r10_read.py read -> $W/<arm>/R10_<ARM>_VERDICT.json (needs STEP=<the step read, same for arm and control>; refuses on a mismatch)
#   families  : paired_families_navsim.py, A1's step-11 command form, arm minus A1X-C, both seeds -> $W/<arm>/families/families_<ARM>_minus_A1XC_<seed>.json
# Env: STEP (required for read/f_inf/pull*; the A1X-C read step, MM D1+D2), A1XC_SELECTION (required for f_inf/read, refused by name if unset: the sealed SELECTION_A1XC.json), READKIT (export of the tip: stack, taniteval, FlyWheels/...incoming/2026-10-19-refcv8-navsim, 2026-12-02-nt-a1-navtest-read,
#      the families tool), W (artifact folder), A1XC_W (where the a1xc kit's pull_nt put the control), KO_GO / KO_RESULT (optional knockout go file / result).
#      GLIVE_GATE_DIR / GLIVE_SMOKE_TS (required for pull/read, refused by name if unset or still an @@FILL placeholder; MM ruling D6): the arm's minting gate dir
#      (gate_<commit12>_nt-<arm>-s0) and the smoke timestamp it cites; the pull brings <gate>/evidence/G-LIVE.json and <gate>/smoke/<ts>/metrics.jsonl, and `read` passes them as
#      --glive-json / --glive-metrics (FAIL-BUILD clause 1 is read on that G-LIVE reading, not on every training row).
#      R10_ADMIT_STOPPED=1 (MM ruling D10, OPT-IN, off by default): the arm's run was STOPPED by the PI. `pull` then brings STOPPED.json + zerograd_gate_stopped.json in place of summary.json +
#      zerograd_gate.json, plus the kit's pod md5 list r10_md5_<arm>.txt (the EMA md5 pin STOPPED.json is checked against); `read` passes --admit-stopped --md5-list. The verdict is DIAGNOSTIC ONLY (not presentable).
# Never prints the pod address. Nothing here deletes anything.
set -u
ARM=${1:?arm r10bev|r10scr|r10wps}; PH=${2:?phase}
case "$ARM" in r10bev) TAG=rb; UP=R10BEV;; r10scr) TAG=rs; UP=R10SCR;; r10wps) TAG=rw; UP=R10WPS;; *) echo "bad arm $ARM"; exit 2;; esac
W=${W:-E:/Projects/TanitAD-artifacts/mm/r10read}
A1XC_W=${A1XC_W:-E:/Projects/TanitAD-artifacts/mm/a1xc}
CW=${CW:-$A1XC_W/navtest/x4c}
POD_SH=${POD_SH:-C:/Users/Admin/ep23_work/pod.sh}
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
KITDIR=$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)
READKIT=${READKIT:?set READKIT=<export of the tip; see RUNBOOK step 0>}
INC=$READKIT/FlyWheels/TanitAD_EvalFlyWheel/incoming
export A1READ_CODE=${A1READ_CODE:-$INC/2026-12-02-nt-a1-navtest-read/code}
B8=$INC/2026-10-19-refcv8-navsim/code/navsim_bars8.py
CI=$READKIT/taniteval/adapters/navsim_ci.py
FAMSRC=$INC/2026-10-21-refcv8-wiseft/families/code/paired_families_navsim.py
FAM=$READKIT/paired_families_navsim.readkit.py
CAPL=${CAPL:-$INC/2026-12-04-capscorecard/fixtures}      # cap_labels_navtest.shard*of2.jsonl.gz: arm independent slice labels (CAP-0)
K0=${K0:-$KITDIR/../2026-12-02-nt-a1-navtest-read/results/k0pod/K0_POD.json}
INP=${INP:-E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz}
export PYTHONPATH="$(cygpath -w $READKIT/taniteval);${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=-1
say() { echo "$(date -u +%FT%TZ) [$ARM $PH] $*" | tee -a "$W/r10_pull_read.log"; }
mkdir -p "$W" "$W/$ARM"
STEP=${STEP:-}
RUNREC="runs/nt-$ARM-s0/summary.json runs/nt-$ARM-s0/zerograd_gate.json"; ADMIT=()
if [ "${R10_ADMIT_STOPPED:-}" = 1 ]; then RUNREC="runs/nt-$ARM-s0/STOPPED.json runs/nt-$ARM-s0/zerograd_gate_stopped.json"; ADMIT=(--admit-stopped --md5-list "$W/$ARM/r10_md5_$ARM.txt"); fi
need_step() { [ -n "$STEP" ] || { echo "ZZREFUSE_no_STEP set STEP=<the A1X-C read step = chosen_step of SELECTION_A1XC.json, 21837> (MM rulings D1+D2)"; exit 9; }; }
need_sel() { [ -n "${A1XC_SELECTION:-}" ] || { echo "ZZREFUSE_no_A1XC_SELECTION set A1XC_SELECTION=<the sealed SELECTION_A1XC.json> (MM rulings D1+D2)"; exit 9; }
  [ -f "$A1XC_SELECTION" ] || { echo "ZZREFUSE_A1XC_SELECTION_not_a_file: $A1XC_SELECTION"; exit 9; }; }
need_glive() { for v in GLIVE_GATE_DIR GLIVE_SMOKE_TS; do eval "x=\${$v:-}"; case "$x" in ""|*@@FILL*) echo "ZZREFUSE_no_$v set $v=<the arm's gate dir / smoke ts; no @@FILL placeholder> (MM ruling D6)"; exit 9;; esac; done; }
ctrl_csv() { echo "$CW/navtest/xc/scores_navtest/r8nt_xc_$1/r8nt_xc_$1.csv"; }
arm_csv()  { echo "$W/$ARM/r10read/$ARM/navtest/$TAG/scores_navtest/r8nt_${TAG}_$1/r8nt_${TAG}_$1.csv"; }
case $PH in
pull_ctrl)
  mkdir -p "$CW"
  bash $POD_SH "cd /workspace/r8ns/nt && tar cf - x4c/navtest/xc/scores_navtest x4c/navtest/xc/bridge_navtest/seam_R8_LEGAL.npz x4c/navtest/xc/bridge_navtest/seam_R8_LEGAL_s1.npz x4c/navtest/xc/bridge_navtest/seam_R8_LEGAL.manifest.json x4c/navtest/xc/bridge_navtest/seam_R8_LEGAL_s1.manifest.json x4c/pod_a1xc_nt.out" | tar xf - -C "$(dirname "$CW")" || { say "pull failed"; exit 6; }
  say "pulled the A1X-C control into $CW";;
pull)
  need_step; need_glive
  bash $POD_SH "cd /workspace/r8ns/nt && tar cf - r10read/$ARM/navtest/$TAG/scores_navtest r10read/$ARM/navtest/$TAG/bridge_navtest/seam_R8_LEGAL.npz r10read/$ARM/navtest/$TAG/bridge_navtest/seam_R8_LEGAL_s1.npz r10read/$ARM/navtest/$TAG/bridge_navtest/seam_R8_LEGAL.manifest.json r10read/$ARM/navtest/$TAG/bridge_navtest/seam_R8_LEGAL_s1.manifest.json r10read/$ARM/pod_r10_nt.out runs/nt-$ARM-s0/metrics.jsonl $RUNREC $GLIVE_GATE_DIR/evidence/G-LIVE.json $GLIVE_GATE_DIR/smoke/$GLIVE_SMOKE_TS/metrics.jsonl" | tar xf - -C "$W/$ARM" || { say "pull failed"; exit 6; }
  if [ "${R10_ADMIT_STOPPED:-}" = 1 ]; then bash $POD_SH "cat /workspace/r8ns/x2x3kit/r10/r10_md5_$ARM.txt" > "$W/$ARM/r10_md5_$ARM.txt" || { say "md5 list pull failed"; exit 6; }; fi
  say "pulled the $ARM read (step $STEP) into $W/$ARM";;
f_inf)
  need_step; need_sel
  $PY $KITDIR/code/r10_read.py f_inf --inputs "$INP" --ctrl-s0 "$(ctrl_csv R8_LEGAL)" --ctrl-s1 "$(ctrl_csv R8_LEGAL_s1)" --ctrl-step $STEP --a1xc-selection "$A1XC_SELECTION" --out "$W/F_INF_A1XC.json" --bars8-path "$B8" --ci-path "$CI"
  say "f_inf rc=$? $(tr -d '\n ' < $W/F_INF_A1XC.json | head -c 300)";;
read)
  need_step; need_sel; need_glive
  KO=(); [ -n "${KO_GO:-}" ] && KO+=(--ko-go-file "$KO_GO"); [ -n "${KO_RESULT:-}" ] && KO+=(--ko-result "$KO_RESULT")
  FD=""; [ -d "$W/$ARM/families" ] && FD="--families-dir $W/$ARM/families"
  $PY $KITDIR/code/r10_read.py read --arm $ARM --inputs "$INP" --arm-s0 "$(arm_csv R8_LEGAL)" --arm-s1 "$(arm_csv R8_LEGAL_s1)" \
    --ctrl-s0 "$(ctrl_csv R8_LEGAL)" --ctrl-s1 "$(ctrl_csv R8_LEGAL_s1)" --arm-step $STEP --ctrl-step $STEP --f-inf-file "$W/F_INF_A1XC.json" --a1xc-selection "$A1XC_SELECTION" \
    --run-dir "$W/$ARM/runs/nt-$ARM-s0" --glive-json "$W/$ARM/$GLIVE_GATE_DIR/evidence/G-LIVE.json" --glive-metrics "$W/$ARM/$GLIVE_GATE_DIR/smoke/$GLIVE_SMOKE_TS/metrics.jsonl" --cap-labels-dir "$CAPL" --k0pod-json "$K0" $FD "${KO[@]}" "${ADMIT[@]}" --out-dir "$W/$ARM" \
    --a1read-code "$A1READ_CODE" --bars8-path "$B8" --ci-path "$CI" > "$W/$ARM.read.out" 2> "$W/$ARM.read.err"
  say "read rc=$? $(tail -c 300 $W/$ARM.read.out | tr '\n' ' ') $(tail -c 300 $W/$ARM.read.err | tr '\n' ' ')";;
families)
  need_step
  [ -f "$FAM" ] || sed "s#^D = \"D:/Projects/TanitAD\"#D = \"$READKIT\"#" "$FAMSRC" > "$FAM"
  mkdir -p "$W/$ARM/families"
  for s in R8_LEGAL R8_LEGAL_s1; do   # seam-a = A1X-C (baseline), seam-b = the arm  =>  arm minus A1X-C
    $PY "$FAM" --inputs "$INP" --seam-a "$CW/navtest/xc/bridge_navtest/seam_$s.npz" --seam-b "$W/$ARM/r10read/$ARM/navtest/$TAG/bridge_navtest/seam_$s.npz" \
      --name-a "A1XC_$s" --name-b "${UP}_$s" --label "$UP minus A1X-C navtest $s step $STEP (B_POD)" --out "$W/$ARM/families/families_${UP}_minus_A1XC_$s.json" > "$W/$ARM/families/families_${UP}_minus_A1XC_$s.log" 2>&1
    say "families $s rc=$?"
  done;;
all_read) for p in f_inf families read; do bash "$0" $ARM $p || exit $?; done;;
*) echo "phase pull_ctrl|pull|f_inf|read|families|all_read"; exit 2;;
esac
