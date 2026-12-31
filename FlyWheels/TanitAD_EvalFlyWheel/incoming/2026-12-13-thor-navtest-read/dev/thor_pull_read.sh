#!/bin/bash
# thor_pull_read.sh <job> <phase> -- dev box (Git Bash). job = a1xc | r10bev | r10wps. Ported from dev/r10_pull_read.sh: the pod.sh tar streams become `ssh tanitad-thor` tar streams, the reader is
# code/thor_read.py (r10_read.py with the Thor tier string), and every pairing is Thor arm minus THOR A1X-C (never the banked pod read).
# Phases: pull | backend | f_inf | families | read | all_read (= f_inf, families, read)
#   pull a1xc  : the Thor A1X-C read (CSVs, seams, manifests, markers, cuda_controls) -> $CW
#   pull <arm> : the arm's scores + seams + manifests + reach / EQ records + its run record (metrics.jsonl, summary.json | STOPPED.json, zerograd) + its minting gate's G-LIVE files -> $W/<arm>
#   backend    : code/thor_backend_check.py: Thor A1X-C vs the BANKED pod A1X-C, per seed (decides no delta) -> $W/THOR_BACKEND_CHECK.json
#   f_inf      : F_inf from THIS kit's Thor A1X-C two seeds (same rule as the card: A1X-C's own two reads)    read: the verdict   families: paired families, arm minus Thor A1X-C
# Env: READKIT (export with stack, taniteval and the incoming dirs named in RUNBOOK_THOR.md), A1XC_SELECTION (the sealed SELECTION_A1XC.json; refused by name if unset), W (work dir, default on C:),
#      GLIVE_GATE_DIR / GLIVE_SMOKE_TS (pull/read of an arm; no @@FILL), R10_ADMIT_STOPPED=1 for r10wps (D10; the verdict is diagnostic_only).
# Never prints a pod address (there is none). Nothing here deletes anything. Needs: ssh alias tanitad-thor; CUDA_VISIBLE_DEVICES=-1 is set.
set -u
JOB=${1:?job a1xc|r10bev|r10wps}; PH=${2:?phase}
case "$JOB" in a1xc) TAG=xc; UP=A1XC;; r10bev) TAG=rb; UP=R10BEV;; r10wps) TAG=rw; UP=R10WPS;; *) echo "bad job $JOB"; exit 2;; esac
ARM=$JOB
W=${W:-C:/Users/Admin/thorport/work}; CW=${CW:-$W/thor_a1xc}
THOR=${THOR_SSH:-tanitad-thor}; SSH_BIN=${SSH_BIN:-ssh}; TR=/home/nvidia/r8ns/nt/thor_read; NT=/home/nvidia/r8ns/nt
PY=${PYX:-C:/Users/Admin/venvs/tanitad/Scripts/python.exe}
KITDIR=$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)
READKIT=${READKIT:?set READKIT=<export; see RUNBOOK_THOR.md>}
INC=$READKIT/FlyWheels/TanitAD_EvalFlyWheel/incoming
export R10_CODE=${R10_CODE:-$INC/2026-12-07-r10-arm-read/code}
export A1READ_CODE=${A1READ_CODE:-$INC/2026-12-02-nt-a1-navtest-read/code}
B8=$INC/2026-10-19-refcv8-navsim/code/navsim_bars8.py; CI=$READKIT/taniteval/adapters/navsim_ci.py
FAMSRC=$INC/2026-10-21-refcv8-wiseft/families/code/paired_families_navsim.py; FAM=$READKIT/paired_families_navsim.readkit.py
CAPL=${CAPL:-$INC/2026-12-04-capscorecard/fixtures}
POD_BANKED=${POD_BANKED:-$INC/2026-12-06-a1xc-read/results/read}
INP=${INP:?set INP=<navtest_inputs.json.gz of the programme (the same file the pod-era reads used)>}
export PYTHONPATH="$(cygpath -w $READKIT/taniteval);${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=-1
say() { echo "$(date -u +%FT%TZ) [$JOB $PH] $*" | tee -a "$W/thor_pull_read.log"; }
mkdir -p "$W" "$W/$ARM" "$CW"
STEP=21837
RUNREC="runs/nt-$ARM-s0/summary.json runs/nt-$ARM-s0/zerograd_gate.json"; ADMIT=()
if [ "${R10_ADMIT_STOPPED:-}" = 1 ] && [ "$JOB" = r10wps ]; then RUNREC="runs/nt-$ARM-s0/STOPPED.json runs/nt-$ARM-s0/zerograd_gate_stopped.json"; ADMIT=(--admit-stopped --md5-list "$W/$ARM/thor_md5_$ARM.txt"); fi
need_sel() { [ -n "${A1XC_SELECTION:-}" ] && [ -f "$A1XC_SELECTION" ] || { echo "ZZREFUSE_no_A1XC_SELECTION set A1XC_SELECTION=<the sealed SELECTION_A1XC.json> (MM rulings D1+D2)"; exit 9; }; }
need_glive() { for v in GLIVE_GATE_DIR GLIVE_SMOKE_TS; do eval "x=\${$v:-}"; case "$x" in ""|*@@FILL*) echo "ZZREFUSE_no_$v set $v=<the arm's gate dir / smoke ts> (MM ruling D6)"; exit 9;; esac; done; }
ctrl_csv() { echo "$CW/navtest/xc/scores_navtest/r8nt_xc_$1/r8nt_xc_$1.csv"; }
arm_csv()  { echo "$W/$ARM/navtest/$TAG/scores_navtest/r8nt_${TAG}_$1/r8nt_${TAG}_$1.csv"; }
case $PH in
pull)
  if [ "$JOB" = a1xc ]; then
    $SSH_BIN -n -o ConnectTimeout=20 $THOR "cd $TR/a1xc && tar cf - navtest/xc/scores_navtest navtest/xc/bridge_navtest/seam_R8_LEGAL.npz navtest/xc/bridge_navtest/seam_R8_LEGAL_s1.npz navtest/xc/bridge_navtest/seam_R8_LEGAL.manifest.json navtest/xc/bridge_navtest/seam_R8_LEGAL_s1.manifest.json navtest/xc/cuda_controls.json THOR_MARKERS.txt thor_md5_a1xc.txt" | tar xf - -C "$CW" || { say "pull failed"; exit 6; }
    mkdir -p "$CW/navtest_seams" "$CW/navtest_scores"
    cp "$CW"/navtest/xc/bridge_navtest/seam_R8_LEGAL*.npz "$CW"/navtest/xc/bridge_navtest/seam_R8_LEGAL*.manifest.json "$CW/navtest_seams/"
    for s in R8_LEGAL R8_LEGAL_s1; do mkdir -p "$CW/navtest_scores/r8nt_xc_$s"; cp "$CW/navtest/xc/scores_navtest/r8nt_xc_$s/r8nt_xc_$s.csv" "$CW/navtest_scores/r8nt_xc_$s/"; done
    say "pulled the Thor A1X-C read into $CW"
  else
    need_glive
    $SSH_BIN -n -o ConnectTimeout=20 $THOR "cd $TR/$ARM && tar cf - navtest/$TAG/scores_navtest navtest/$TAG/bridge_navtest/seam_R8_LEGAL.npz navtest/$TAG/bridge_navtest/seam_R8_LEGAL_s1.npz navtest/$TAG/bridge_navtest/seam_R8_LEGAL.manifest.json navtest/$TAG/bridge_navtest/seam_R8_LEGAL_s1.manifest.json r10_reach.json eq_a1xc/EQ_A1XC.json THOR_MARKERS.txt thor_md5_$ARM.txt" | tar xf - -C "$W/$ARM" || { say "pull failed"; exit 6; }
    $SSH_BIN -n -o ConnectTimeout=20 $THOR "cd $NT && tar cf - runs/nt-$ARM-s0/metrics.jsonl $RUNREC $GLIVE_GATE_DIR/evidence/G-LIVE.json $GLIVE_GATE_DIR/smoke/$GLIVE_SMOKE_TS/metrics.jsonl" | tar xf - -C "$W/$ARM" || { say "run-record pull failed"; exit 6; }
    say "pulled the $ARM read (step $STEP) into $W/$ARM"
  fi;;
backend)
  [ "$JOB" = a1xc ] || { echo "backend is a job a1xc phase"; exit 2; }
  $PY -I $KITDIR/code/thor_backend_check.py --thor-dir "$CW" --pod-dir "$POD_BANKED" --out "$W/THOR_BACKEND_CHECK.json"; say "backend rc=$? $(tr -d '\n ' < $W/THOR_BACKEND_CHECK.json | head -c 400)";;
f_inf)
  need_sel
  $PY $R10_CODE/r10_read.py f_inf --inputs "$INP" --ctrl-s0 "$(ctrl_csv R8_LEGAL)" --ctrl-s1 "$(ctrl_csv R8_LEGAL_s1)" --ctrl-step $STEP --a1xc-selection "$A1XC_SELECTION" --out "$W/F_INF_A1XC_THOR.json" --bars8-path "$B8" --ci-path "$CI"
  say "f_inf rc=$? $(tr -d '\n ' < $W/F_INF_A1XC_THOR.json | head -c 300)";;
families)
  [ -f "$FAM" ] || sed "s#^D = \"D:/Projects/TanitAD\"#D = \"$READKIT\"#" "$FAMSRC" > "$FAM"
  mkdir -p "$W/$ARM/families"
  for s in R8_LEGAL R8_LEGAL_s1; do
    $PY "$FAM" --inputs "$INP" --seam-a "$CW/navtest/xc/bridge_navtest/seam_$s.npz" --seam-b "$W/$ARM/navtest/$TAG/bridge_navtest/seam_$s.npz" \
      --name-a "A1XC_THOR_$s" --name-b "${UP}_$s" --label "$UP minus A1X-C navtest $s step $STEP (Thor, same backend)" --out "$W/$ARM/families/families_${UP}_minus_A1XC_$s.json" > "$W/$ARM/families/families_${UP}_minus_A1XC_$s.log" 2>&1
    say "families $s rc=$?"
  done;;
read)
  need_sel; need_glive
  [ "$JOB" != a1xc ] || { echo "read is an arm phase"; exit 2; }
  [ -f "$W/F_INF_A1XC_THOR.json" ] || { echo "ZZREFUSE_no_f_inf run the f_inf phase first"; exit 9; }
  FD=""; [ -d "$W/$ARM/families" ] && FD="--families-dir $W/$ARM/families"
  $PY -I $KITDIR/code/thor_read.py read --arm $ARM --inputs "$INP" --arm-s0 "$(arm_csv R8_LEGAL)" --arm-s1 "$(arm_csv R8_LEGAL_s1)" \
    --ctrl-s0 "$(ctrl_csv R8_LEGAL)" --ctrl-s1 "$(ctrl_csv R8_LEGAL_s1)" --arm-step $STEP --ctrl-step $STEP --f-inf-file "$W/F_INF_A1XC_THOR.json" --a1xc-selection "$A1XC_SELECTION" \
    --run-dir "$W/$ARM/runs/nt-$ARM-s0" --glive-json "$W/$ARM/$GLIVE_GATE_DIR/evidence/G-LIVE.json" --glive-metrics "$W/$ARM/$GLIVE_GATE_DIR/smoke/$GLIVE_SMOKE_TS/metrics.jsonl" --cap-labels-dir "$CAPL" $FD "${ADMIT[@]}" --out-dir "$W/$ARM" \
    --a1read-code "$A1READ_CODE" --bars8-path "$B8" --ci-path "$CI" > "$W/$ARM.read.out" 2> "$W/$ARM.read.err"
  say "read rc=$? $(tail -c 300 $W/$ARM.read.out | tr '\n' ' ') $(tail -c 300 $W/$ARM.read.err | tr '\n' ' ')";;
all_read) for p in f_inf families read; do bash "$0" $JOB $p || exit $?; done;;
*) echo "phase pull|backend|f_inf|families|read|all_read"; exit 2;;
esac
