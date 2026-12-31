#!/bin/bash
# run_read_r10rl.sh -- DEV BOX (git-bash), CPU only: the stage-3 read of R10-RL against A1X-C on the Thor backend.  Port of R10-H's results/navtest_r10s3h_s0_2026-12-20/run_read.sh
# (same instruments, same flags); the changes are named in RUNBOOK_S3.md sec. 5.  PREP: never run on data by its author.
# Phases:  export | pull | f_inf | families | read      (each prints rc=)
#   export   read-only `git archive` of the kit folders + taniteval + stack at the pinned commit from the MIRROR into $R/tree (never writes the mirror)
#   pull     ssh tar streams from Thor (read only): the RL arm's scores + seams + manifests, the A1X-C control's, the run record, stage 2's read.json
set -u
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
COMMIT=${KIT_COMMIT:-ed4b13e1011ba173b31dbec103e08c04b3f63b9b}      # the reader kit as read for this prep; replace by the landed tip that carries the r10rl_s3_read.py fix list
MIRROR=C:/Users/Admin/tanitad-push
R=${R:-C:/Users/Admin/r10rl_s3_read_1221}                         # a NEW work dir (the R10-H read's r10hread_1220 belongs to another session: never touched)
READKIT=$R/tree; INC=$READKIT/FlyWheels/TanitAD_EvalFlyWheel/incoming; KIT=$INC/2026-12-07-r10-arm-read
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
export A1READ_CODE=$INC/2026-12-02-nt-a1-navtest-read/code
B8=$INC/2026-10-19-refcv8-navsim/code/navsim_bars8.py
CI=$READKIT/taniteval/adapters/navsim_ci.py
FAMSRC=$INC/2026-10-21-refcv8-wiseft/families/code/paired_families_navsim.py
FAM=$R/paired_families_navsim.readkit.py
CAPL=$INC/2026-12-04-capscorecard/fixtures
K0=E:/Projects/TanitAD-artifacts/mm/x2pod/K0_POD.json
INP=E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz
SEL=${SEL:-$R/inp/SELECTION_A1XC.json}                            # copy of the sealed selection (chosen_step 21837, status OK); R10-H's copy: C:/Users/Admin/r10hread_1220/inp/SELECTION_A1XC.json (read-only source)
S2READ=${S2READ:-$R/pull/rl/stage2_read.json}                     # stage 2's read.json (Thor: /home/nvidia/r8ns/nt/r10rl_kit/d3e50e9a3666/stage2/read.json)
export PYTHONPATH="$(cygpath -w $READKIT/taniteval);${PYTHONPATH:-}"
STEP=21837; RLU=1422
THOR=${THOR_SSH:-tanitad-thor-wifi}; NT=/home/nvidia/r8ns/nt; TR=$NT/thor_read
XC=$R/pull/a1xc/xc; RL=$R/pull/rl/navtest/rrl; OUT=$R/out
ccsv() { echo "$XC/scores_navtest/r8nt_xc_$1/r8nt_xc_$1.csv"; }
acsv() { echo "$RL/scores_navtest/r8nt_rrl_$1/r8nt_rrl_$1.csv"; }
mkdir -p $R/pull/a1xc $R/pull/rl $OUT $OUT/families $R/inp
case ${1:-} in
export)
  [ ! -e $READKIT ] || { echo "ZZREFUSE_tree_exists $READKIT"; exit 9; }
  mkdir -p $READKIT && git -C $MIRROR archive $COMMIT FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-07-r10-arm-read FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read \
     FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-19-refcv8-navsim FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-21-refcv8-wiseft FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-04-capscorecard taniteval stack | tar -x -C $READKIT; echo "rc=$?";;
pull)
  # the A1X-C control (Thor job 1): scores + seams of the R10-H read are the same files; pull them once
  ssh -n -o BatchMode=yes -o ConnectTimeout=20 $THOR "cd $TR/a1xc/navtest && tar cf - xc/scores_navtest xc/bridge_navtest" | tar xf - -C $R/pull/a1xc; echo "pull a1xc rc=$?"
  ssh -n -o BatchMode=yes -o ConnectTimeout=20 $THOR "cd $TR/r10rl_s0 && tar cf - navtest/rrl/scores_navtest navtest/rrl/bridge_navtest navtest/rrl/post_gate.log navtest/rrl/cuda_controls.json EQ_A1XC.json THOR_MARKERS.txt" | tar xf - -C $R/pull/rl; echo "pull rl rc=$?"
  mkdir -p $R/pull/rl/runs/nt-r10rl-s0; ssh -n -o BatchMode=yes -o ConnectTimeout=20 $THOR "cd $NT/runs/nt-r10rl-s0 && tar cf - halt_status.json summary.json DOSE.json zerograd_gate.json metrics.jsonl" | tar xf - -C $R/pull/rl/runs/nt-r10rl-s0; echo "pull run rc=$?"
  ssh -n -o BatchMode=yes -o ConnectTimeout=20 $THOR "cat $NT/r10rl_kit/d3e50e9a3666/stage2/read.json" > $S2READ; echo "pull s2 rc=$?";;
f_inf)
  $PY -I $KIT/code/r10_read.py f_inf --inputs "$INP" --ctrl-s0 "$(ccsv R8_LEGAL)" --ctrl-s1 "$(ccsv R8_LEGAL_s1)" --ctrl-step $STEP --a1xc-selection "$SEL" --out "$OUT/F_INF_A1XC_THOR.json" --bars8-path "$B8" --ci-path "$CI"; echo "rc=$?";;
families)
  sed "s#^D = \"D:/Projects/TanitAD\"#D = \"$READKIT\"#" "$FAMSRC" > "$FAM"
  for s in R8_LEGAL R8_LEGAL_s1; do
    $PY -I "$FAM" --inputs "$INP" --seam-a "$XC/bridge_navtest/seam_$s.npz" --seam-b "$RL/bridge_navtest/seam_$s.npz" --name-a "A1XC_$s" --name-b "R10RL_$s" \
      --label "R10RL minus A1X-C navtest $s (RL update $RLU vs A1X-C EMA $STEP, B_THOR)" --out "$OUT/families/families_R10RL_minus_A1XC_$s.json"; echo "families $s rc=$?"
  done;;
read)
  $PY -I $R/r10rl_s3_read.py --kit-code $KIT/code --rl-update $RLU --s2-read "$S2READ" -- --inputs "$INP" --arm-s0 "$(acsv R8_LEGAL)" --arm-s1 "$(acsv R8_LEGAL_s1)" \
    --ctrl-s0 "$(ccsv R8_LEGAL)" --ctrl-s1 "$(ccsv R8_LEGAL_s1)" --arm-step $STEP --ctrl-step $STEP --f-inf-file "$OUT/F_INF_A1XC_THOR.json" --a1xc-selection "$SEL" \
    --run-dir "$R/pull/rl/runs/nt-r10rl-s0" --cap-labels-dir "$CAPL" --k0pod-json "$K0" --families-dir "$OUT/families" --out-dir "$OUT" \
    --a1read-code "$A1READ_CODE" --bars8-path "$B8" --ci-path "$CI"; echo "rc=$?";;
*) echo "usage: run_read_r10rl.sh export|pull|f_inf|families|read"; exit 2;;
esac
