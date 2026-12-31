#!/bin/bash
# pod_nt_rescore.sh -- MM 2026-12-03 (pod side): finish pod_nt.sh's scoring stage after a DATA defect, re-running ONLY the failed jobs.
# Defect: the pod copy of navtest metric_cache.pkl for token 2fd327a8eff250ba was a 32,768-B partial (Thor: 212,184 B, md5 dc9080f7);
# every shard k2of4 job hit EOFError on that one token (C2 successful 3035 != 3036) -> rc 1. Fixed 13:41Z (md5 = Thor's, xz decodes).
# A size audit of every transferred file (xfer_size_audit.sh) found no other mismatch.
# This script: waits for pod_nt.sh to end (it exits ZZFAIL_pool_job_failed before finalizing), moves each FAILED job's shard output
# aside (*.failed_eof, kept as evidence), re-runs exactly those jobs from pod_nt's own jobs file (same argv) under thor_pool.py in the
# runner's clean env, then runs pc_score_all's finalize + counts asserts for a1 / a0 / floors and marks pod_nt's score_<dir> stages.
# Nothing else changes: no roll is redone, no seam touched, the same scorer and the same --order-ref.
# Markers: ZZREFUSE_<why> | ZZRESCORE_JOBS=<n> | ZZSCORED_r8nt_<tag>_<arm> | ZZNT_ALL_DONE (rescored) | ZZFAIL_<why>
set -u
K=/workspace/r8ns/x2x3kit/x2x3
. $K/x2x3_env.sh
export PATH=/workspace/r8ns/syspy/bin:$PATH
[ "$(command -v python3)" = /workspace/r8ns/syspy/bin/python3 ] || { echo ZZREFUSE_syspy_shim_not_first; exit 9; }
X23=/home/nvidia/r8ns/nt/x2x3; NV=$X23/navtest; SD=$X23/nt_stage; NX=/home/nvidia/r8ns/code/navtest_read; X=/home/nvidia/r8ns/navtest_read
F=/home/nvidia/r8ns/navtest/nsexp/w3_navtest_v1/metric_cache_navtest/2021.09.09.18.29.25_veh-39_00969_01184/unknown/2fd327a8eff250ba/metric_cache.pkl
[ "$(md5sum $F | cut -c1-32)" = dc9080f7cc2a87b1d0041d2db2b21527 ] || { echo ZZREFUSE_metric_cache_not_fixed; exit 9; }
NTPID=$(grep -oE 'ZZPIPE_NT_LAUNCHED pid=[0-9]+' $X23/pod_pipe.out | grep -oE '[0-9]+$')
echo "rescore waiting for pod_nt pid=$NTPID to end $(date -u +%FT%TZ)"
while kill -0 $NTPID 2>/dev/null; do sleep 30; done
grep -q ZZNT_ALL_DONE $X23/pod_nt.out && { echo "pod_nt ended with ZZNT_ALL_DONE: nothing to rescore"; exit 0; }
grep -q ZZFAIL_pool_job_failed $X23/pod_nt.out || { echo "ZZREFUSE_unexpected_pod_nt_end $(grep -E 'ZZ' $X23/pod_nt.out | tail -n 2 | tr '\n' ' ')"; exit 9; }
FAILED=$(python3 -c "
import json; d=json.load(open('$NV/pool_state_pod_nt.json'))['done']
print(' '.join(k for k,v in d.items() if not (v.get('rc')==0 and v.get('status')=='EXITED')))")
N=$(echo $FAILED | wc -w); echo "ZZRESCORE_JOBS=$N $FAILED"
[ "$N" -ge 1 ] || { echo ZZREFUSE_no_failed_jobs; exit 9; }
J=$NV/score_jobs_rescore.jsonl; : > $J
for j in $FAILED; do
  case $j in *_k2of4) ;; *) echo "ZZREFUSE_failed_job_not_k2 $j"; exit 9;; esac
  line=$(grep "\"name\": \"$j\"" $NV/score_jobs_pod_nt.jsonl); [ -n "$line" ] || { echo "ZZREFUSE_no_job_line $j"; exit 9; }
  echo "$line" >> $J
  out=$(echo "$line" | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); a=d['argv']; print(a[a.index('--out')+1])")
  [ -d "$out/$j" ] && mv "$out/$j" "$out/$j.failed_eof"
  [ -e "$out/$j.driver.txt" ] && mv "$out/$j.driver.txt" "$out/$j.driver.txt.failed_eof"
done
[ ! -e /home/nvidia/NAVSIM_YIELD ] || { echo ZZREFUSE_navsim_yield_marker; exit 9; }
env -u PYTHONPATH -u TANITAD_REPO -u R8_LAUNCH_TREE -u R8_EVAL_KIT -u R8_BATTERY_CODE OMP_NUM_THREADS=6 python3 /home/nvidia/navsim-thor/code/thor/thor_pool.py --jobs $J --state $NV/pool_state_rescore.json --max-jobs 3 > $NV/pool_rescore.out 2>&1
grep -q ZZPOOLENDZZ $NV/pool_rescore.out || { echo ZZFAIL_rescore_pool_not_ended; exit 20; }
! grep -qE '^ZZ[0-9]+-[1-9][0-9]*-' $NV/pool_rescore.out || { echo ZZFAIL_rescore_job_failed; exit 20; }
for e in "a1|a1|R8_LEGAL|R8_LEGAL_s1" "a0|a0|R8_LEGAL|R8_LEGAL_s1" "floors|pod|STOP|CV|PRIOR_ha0p"; do
  dir=${e%%|*}; rest=${e#*|}; tag=${rest%%|*}; names=${rest#*|}
  O=$NV/$dir; S=$O/scores_navtest; flags=""
  case $dir in
    a1|a0) for a in ${names//|/ }; do flags="$flags --arm $a=$NV/$dir/bridge_navtest/seam_$a.npz"; done ;;
    floors) flags="--arm STOP=STOP --arm CV=CV --arm PRIOR_ha0p=$NV/prior/bridge_navtest/seam_PRIOR_ha0p.npz" ;;
  esac
  python3 $NX/r8nt_score.py finalize --prep $X/prep --scores $S --tag $tag$flags --order-ref $X/controls/STOP_navtest.csv > $O/finalize.out 2>&1
  for a in ${names//|/ }; do
    c=$S/r8nt_${tag}_$a/r8nt_${tag}_$a.counts.json
    grep -qE '"status": *"PASS"' $c 2>/dev/null || { echo "ZZFAIL_counts_${dir}_$a"; exit 21; }
    grep -qE '"rows_jsonl_tokens": *12146' $c 2>/dev/null || { echo "ZZFAIL_rows12146_${dir}_$a"; exit 21; }
    echo "ZZSCORED_r8nt_${tag}_$a"
  done
  mkdir -p $SD && date -Is > $SD/pod_nt.score_$dir.done
done
echo "ZZNT_ALL_DONE (rescored $N failed k2 jobs after the metric-cache fix; rolls unchanged) $(date -u +%FT%TZ)" | tee -a $X23/pod_nt.out
