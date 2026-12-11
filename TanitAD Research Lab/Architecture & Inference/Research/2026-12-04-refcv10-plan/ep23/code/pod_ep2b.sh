#!/bin/bash
# pod_ep2b.sh -- E-P2 SENSITIVITY (does not decide the pre-committed reading): the same oracle boxes at presence 0.3 (A1's own learned presence scale), seed 0.
# Starts only after the main arms (full0, full1) are rolled, so the main reading is never delayed by it.
set -u
EK=/workspace/ep23/code; E=/workspace/ep23/out; M=$E/markers
. /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh
export PATH=/workspace/r8ns/syspy/bin:$PATH PYTHONPATH=/workspace/r8ns/x2x3kit/x2x3:$PYTHONPATH
GT=$E/gt_agents_navtest.npz
until [ -e $M/full1.done ]; do sleep 120; done
n=0
while [ $n -lt 8 ]; do
  bash $EK/roll_oracle.sh sens R8_LEGAL on_p03 ALL $GT >> $E/roll_sens.out 2>&1; rc=$?
  grep -q ZZOROLLED_sens $E/roll_sens.out && break
  if [ $rc = 18 ]; then sleep 180; else n=$((n+1)); sleep 30; fi
done
grep -q ZZOROLLED_sens $E/roll_sens.out || { echo ZZFAIL_sens; exit 26; }
echo ZZSENS_ROLLED
until [ -e $M/score.done ]; do sleep 60; done          # one CPU scoring pool at a time
nice -n 10 bash -c '
RUNNER=ep2b; . /workspace/r8ns/x2x3kit/pod_common.sh
X23=/workspace/ep23/x23; SD=$X23/nt_stage; mkdir -p $X23/navtest $SD; export POD_MAXJOBS=2
pc_shim
pc_score_all "ep2sens|ep2sens|R8_LEGAL=/workspace/ep23/out/roll_sens/bridge/seam_R8_LEGAL.npz"
echo ZZEP2B_SCORED' > $E/ep2b_score.out 2>&1
grep -q ZZEP2B_SCORED $E/ep2b_score.out || { echo ZZFAIL_sens_score; exit 27; }
$PY $EK/ep2b_read.py $E/EP2B_RESULT.json
echo "ZZEP2B_ALL_DONE $(date -u +%FT%TZ)"
