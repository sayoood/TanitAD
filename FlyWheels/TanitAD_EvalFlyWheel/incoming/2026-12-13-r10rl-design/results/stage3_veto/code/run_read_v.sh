#!/bin/bash
# run_read_v.sh <known|f_inf|families|read|navfam> -- the navtest verdict of nt-r10rl-veto-s0 against A1X-C on Thor's CPU (nice 19).  MM 4a3d05, 2026-12-23.
# A port of stage3/run_read_r10rl.sh (dev box) to Thor's own paths, as r10wps/thor_verdict.sh did: same programs, same arguments; nothing is pulled, the PC stays free.
#   known     CONTROL: the shared reader on R10-H s0's banked Thor scores must reproduce the LANDED verdict's numbers (R10_R10S3H_S0_VERDICT.json)
#   navfam    the four families from the stage-2 reader's own cells (navfam.py): frame check, dumps, families at both seeds
set -u
NT=/home/nvidia/r8ns/nt; K=$NT/r10rl_kit/s3read_01ea14c6; RK=$K/tree; INC=$RK/FlyWheels/TanitAD_EvalFlyWheel/incoming; TR=$NT/thor_read
T=$NT/launch_tree_r10rl_b941030da7dc; PY=/home/nvidia/venvs/tanitad-train/bin/python; NS=/home/nvidia/r8ns/navtest
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 PYTHONPATH=$RK/taniteval
INP=$NS/inputs/navtest_inputs.json.gz; STEP=21837; RLU=356; OUT=$K/out
export A1READ_CODE=$INC/2026-12-02-nt-a1-navtest-read/code
KIT=$INC/2026-12-07-r10-arm-read/code; B8=$INC/2026-10-19-refcv8-navsim/code/navsim_bars8.py; CI=$RK/taniteval/adapters/navsim_ci.py
SEL=$INC/2026-12-06-a1xc-read/results/read/SELECTION_A1XC.json; CAPL=$INC/2026-12-04-capscorecard/fixtures
XC=$TR/a1xc/navtest/xc; RL=$TR/r10rlv_s0/navtest/rrv; S2=$NT/r10rl_kit/b941030da7dc/stage2/read.json
mkdir -p $OUT/families
ccsv() { echo $XC/scores_navtest/r8nt_xc_$1/r8nt_xc_$1.csv; }
acsv() { echo $RL/scores_navtest/r8nt_rrv_$1/r8nt_rrv_$1.csv; }
case ${1:-} in
f_inf) nice -n 19 $PY $KIT/r10_read.py f_inf --inputs $INP --ctrl-s0 $(ccsv R8_LEGAL) --ctrl-s1 $(ccsv R8_LEGAL_s1) --ctrl-step $STEP --a1xc-selection $SEL --out $OUT/F_INF_A1XC_THOR.json --bars8-path $B8 --ci-path $CI; echo "rc=$?";;
known)
  H=$TR/r10s3h_s0/navtest/r3h/scores_navtest; LV=$INC/2026-12-13-r10s3-thor-read/results/navtest_r10s3h_s0_2026-12-20
  mkdir -p $K/known
  nice -n 19 $PY $KIT/r10_read.py read --arm r10s3h --train-seed 0 --inputs $INP --arm-s0 $H/r8nt_r3h_R8_LEGAL/r8nt_r3h_R8_LEGAL.csv --arm-s1 $H/r8nt_r3h_R8_LEGAL_s1/r8nt_r3h_R8_LEGAL_s1.csv \
    --ctrl-s0 $(ccsv R8_LEGAL) --ctrl-s1 $(ccsv R8_LEGAL_s1) --arm-step $STEP --ctrl-step $STEP --f-inf-file $OUT/F_INF_A1XC_THOR.json --a1xc-selection $SEL --run-dir $NT/runs/nt-r10s3h-s0 \
    --cap-labels-dir $CAPL --families-dir $LV/families --out-dir $K/known --a1read-code $A1READ_CODE --bars8-path $B8 --ci-path $CI; echo "rc=$?"
  nice -n 19 $PY $K/known_check.py $K/known/R10_R10S3H_S0_VERDICT.json $LV/R10_R10S3H_S0_VERDICT.json;;
families)
  sed "s#^D = \"D:/Projects/TanitAD\"#D = \"$RK\"#" $INC/2026-10-21-refcv8-wiseft/families/code/paired_families_navsim.py > $K/pf.py
  for s in R8_LEGAL R8_LEGAL_s1; do
    nice -n 19 $PY $K/pf.py --inputs $INP --seam-a $XC/bridge_navtest/seam_$s.npz --seam-b $RL/bridge_navtest/seam_$s.npz --name-a A1XC_$s --name-b R10RLV_$s \
      --label "R10-RL veto-only minus A1X-C navtest $s (RL update $RLU vs A1X-C EMA $STEP, Thor)" --out $OUT/families/families_R10RLV_minus_A1XC_$s.json > $OUT/families_$s.log 2>&1; echo "families $s rc=$?"
  done;;
read) nice -n 19 $PY $K/r10rlv_s3_read.py --kit-code $KIT --rl-update $RLU --s2-read $S2 -- --inputs $INP --arm-s0 $(acsv R8_LEGAL) --arm-s1 $(acsv R8_LEGAL_s1) --ctrl-s0 $(ccsv R8_LEGAL) --ctrl-s1 $(ccsv R8_LEGAL_s1) \
    --arm-step $STEP --ctrl-step $STEP --f-inf-file $OUT/F_INF_A1XC_THOR.json --a1xc-selection $SEL --run-dir $NT/runs/nt-r10rl-veto-s0 --cap-labels-dir $CAPL --families-dir $OUT/families --out-dir $OUT \
    --a1read-code $A1READ_CODE --bars8-path $B8 --ci-path $CI; echo "rc=$?";;
navfam)
  V="nice -n 19 $PY -u $K/navfam.py --tree $T"; unset PYTHONPATH
  for x in "base_s0 $XC R8_LEGAL" "base_s1 $XC R8_LEGAL_s1" "rl_s0 $RL R8_LEGAL" "rl_s1 $RL R8_LEGAL_s1"; do set -- $x; [ -e $K/nav/dumps/$1 ] || $V dumps --nav $K/nav --seam $2/bridge_navtest/seam_$3.npz --name $1; done
  [ -e $OUT/frame_navtest.json ] || $V frame --base $K/nav/dumps/base_s0 --cache $NS/nsexp/w3_navtest_v1/metric_cache_navtest --inputs $NS/nsdata/openscene/navsim_logs/test --out $OUT/frame_navtest.json
  for s in 0 1; do $V families --base $K/nav/dumps/base_s$s --rl $K/nav/dumps/rl_s$s --out $OUT/navfam_s$s.json; done;;
*) echo "usage: run_read_v.sh f_inf|known|families|read|navfam"; exit 2;;
esac
