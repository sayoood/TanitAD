#!/bin/bash
# pod_nt_finish_floors.sh -- MM 2026-12-03 (pod side): the floors part of pod_nt_rescore.sh, re-run after an MM argument bug in it
# (floors flags lacked the leading space -> "--tag pod--arm STOP=STOP" -> r8nt_score.py usage error; the six re-run k2 jobs are fine and
# a1 / a0 already finalized with counts PASS). Same finalize call and asserts as pod_common.sh pc_score_all; then pod_nt's stage mark
# and ZZNT_ALL_DONE.
set -u
K=/workspace/r8ns/x2x3kit/x2x3
. $K/x2x3_env.sh
export PATH=/workspace/r8ns/syspy/bin:$PATH
[ "$(command -v python3)" = /workspace/r8ns/syspy/bin/python3 ] || { echo ZZREFUSE_syspy_shim_not_first; exit 9; }
X23=/home/nvidia/r8ns/nt/x2x3; NV=$X23/navtest; SD=$X23/nt_stage; NX=/home/nvidia/r8ns/code/navtest_read; X=/home/nvidia/r8ns/navtest_read
for d in a1 a0; do [ -e $SD/pod_nt.score_$d.done ] || { echo "ZZREFUSE_no_score_mark_$d"; exit 9; }; done
O=$NV/floors; S=$O/scores_navtest
python3 $NX/r8nt_score.py finalize --prep $X/prep --scores $S --tag pod --arm STOP=STOP --arm CV=CV \
  --arm PRIOR_ha0p=$NV/prior/bridge_navtest/seam_PRIOR_ha0p.npz --order-ref $X/controls/STOP_navtest.csv > $O/finalize.out 2>&1
echo "finalize rc=$?"
for a in STOP CV PRIOR_ha0p; do
  c=$S/r8nt_pod_$a/r8nt_pod_$a.counts.json
  grep -qE '"status": *"PASS"' $c 2>/dev/null || { echo "ZZFAIL_counts_floors_$a"; exit 21; }
  grep -qE '"rows_jsonl_tokens": *12146' $c 2>/dev/null || { echo "ZZFAIL_rows12146_floors_$a"; exit 21; }
  echo "ZZSCORED_r8nt_pod_$a"
done
mkdir -p $SD && date -Is > $SD/pod_nt.score_floors.done
echo "ZZNT_ALL_DONE (rescored 6 failed k2 jobs after the metric-cache fix; floors finalized by pod_nt_finish_floors.sh; rolls unchanged) $(date -u +%FT%TZ)" | tee -a $X23/pod_nt.out
