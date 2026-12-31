#!/bin/bash
# DRY rehearsal of ssp_navtest_chain.sh on the 20-token fixture (CPU, no GPU, ~1 min).  usage: bash dry/run_dry.sh <scratch root> [--null-cv|--comp-c1]
# Builds the fixture world under <root>, lays it out the way the chain expects ($RUN/pod, $L2RUN/{cv_select_*,navtest/out/read_L2.json}), runs the chain with DRY=1 DRY_STUB=seam,score.
set -u
ROOT=${1:?scratch root}; FLAG=${2:-}
NAVD=E:/Projects/TanitAD-artifacts/simscale/read
PYD=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
rm -rf "${ROOT:?}/world" "${ROOT:?}/chainrun"; mkdir -p "$ROOT/world"
$PYD -I $NAVD/dry/dry_fixture.py build --root $ROOT/world $FLAG || exit 1
mkdir -p $ROOT/chainrun/pod/markers $ROOT/l2run/navtest/out
cp -r $ROOT/world/run/. $ROOT/chainrun/pod/
echo fixture > $ROOT/chainrun/pod/markers/DONE_S0
cp $ROOT/world/l2/cv_select_s0.json $ROOT/world/l2/cv_select_s1.json $ROOT/l2run/; cp $ROOT/world/l2/read_L2.json $ROOT/l2run/navtest/out/
export DRY=1 DRY_STUB=seam,score SSP_RUN_DRY=$ROOT/chainrun SSP_L2_RUN=$ROOT/l2run L2N_DATA=$ROOT/world/data L2N_CONFIG=$ROOT/world/config.json L2N_EXPECT_N=20 L2N_FX=$ROOT/world/fx SSP_JUDGE_INDEX=$ROOT/world/index_l2_unused.csv
bash $NAVD/ssp_navtest_chain.sh
echo "chain rc $?"
ls $ROOT/chainrun/navtest/out $ROOT/chainrun/navtest/markers
