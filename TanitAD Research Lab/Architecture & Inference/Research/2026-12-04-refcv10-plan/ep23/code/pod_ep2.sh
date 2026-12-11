#!/bin/bash
# pod_ep2.sh -- E-P2 chain, detached on the shared A5000 pod.  Stages (resumable, markers in $M): gt -> smoke x4 -> smoke check -> full s0 -> full s1 -> score (CPU, nice) -> read.
# GPU units: every roll takes /workspace/locks/gpu.lock itself (roll_oracle.sh re-execs under flock) and yields to PRIORITY_refcv9 (rc 18 -> wait + retry).
set -u
EK=/workspace/ep23/code; E=/workspace/ep23/out; M=$E/markers; mkdir -p $M
. /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh
export PATH=/workspace/r8ns/syspy/bin:$PATH PYTHONPATH=/workspace/r8ns/x2x3kit/x2x3:$PYTHONPATH
PREP=$X/prep; GT=$E/gt_agents_navtest.npz; BANKED=$NTD/x2x3/navtest/a1/bridge_navtest/rows_R8_LEGAL.jsonl
echo "pod_ep2 start $(date -u +%FT%TZ)"
roll() {   # roll <tag> <arms> <mode> <tokens|ALL>   : retry on priority (18) and on a partial post gate (17: resumable rows)
  local n=0 rc
  while [ $n -lt 8 ]; do
    bash $EK/roll_oracle.sh "$1" "$2" "$3" "$4" $GT >> $E/roll_$1.out 2>&1; rc=$?
    if grep -q "ZZOROLLED_$1" $E/roll_$1.out; then return 0; fi
    echo "roll $1 attempt $n rc=$rc $(tail -n 1 $E/roll_$1.out)"
    if [ $rc = 18 ]; then sleep 180; else n=$((n+1)); sleep 30; fi
  done; return 1
}
[ -s $GT ] || { echo ZZFAIL_no_gt; exit 20; }
if [ ! -e $M/smoke.done ]; then
  for m in off on shuffle empty; do
    [ -e $M/smoke_$m.done ] || { roll smoke_$m R8_LEGAL $m $PREP/smoke20_tokens.json || { echo ZZFAIL_smoke_$m; exit 21; }; date -Is > $M/smoke_$m.done; }
  done
  $PY $EK/ep2_smoke_check.py $E $BANKED $E/SMOKE_CHECK.json > $E/smoke_check.out 2>&1; tail -n 3 $E/smoke_check.out
  grep -q ZZSMOKE_PASS $E/smoke_check.out || { echo ZZFAIL_smoke_gate; exit 22; }
  date -Is > $M/smoke.done
fi
[ -e $M/full0.done ] || { roll full0 R8_LEGAL on ALL || { echo ZZFAIL_full0; exit 23; }; date -Is > $M/full0.done; echo ZZFULL0_DONE; }
[ -e $M/full1.done ] || { roll full1 R8_LEGAL_s1 on ALL || { echo ZZFAIL_full1; exit 24; }; date -Is > $M/full1.done; echo ZZFULL1_DONE; }
if [ ! -e $M/score.done ]; then
  nice -n 10 bash $EK/ep2_score.sh > $E/ep2_score.out 2>&1; tail -n 3 $E/ep2_score.out
  grep -q ZZEP2_SCORED $E/ep2_score.out || { echo ZZFAIL_score; exit 25; }
  date -Is > $M/score.done
fi
$PY $EK/ep2_read.py /workspace/ep23/x23/navtest/ep2or/scores_navtest $E/EP2_RESULT.json 2>&1 | tail -n 5
echo "ZZEP2_ALL_DONE $(date -u +%FT%TZ)"; date -Is > $M/all.done
