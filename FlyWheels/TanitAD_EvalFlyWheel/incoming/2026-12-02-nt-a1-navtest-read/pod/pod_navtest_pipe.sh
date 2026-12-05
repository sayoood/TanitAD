#!/bin/bash
# pod_navtest_pipe.sh <chosen_step> -- MM 2026-12-03 (pod side): RUNBOOK_X2X3 steps 7-9 (pod_nt.sh = X2) and step 13 (pod_x3.sh = X3) as ONE
# GPU stage under the SHARING.md priority protocol, with X3's GPU rolls overlapping X2's CPU scoring:
#   PRIORITY_refcv9 on -> wait (<= 30 min) for a compute-app-free GPU -> pod_nt.sh in the background -> when pod_nt marks a0full (its LAST GPU
#   roll; a1full is marked before it, which is all pod_x3 requires) -> pod_x3.sh in the background (its rolls queue on gpu.lock) ->
#   PRIORITY_refcv9 off once pod_x3 marks a1knock (its last GPU roll) or a runner ends early -> wait for both.
# Both runners are UNCHANGED (landed 0ecf3a32); outputs where the RUNBOOK expects them ($X23/pod_nt.out, $X23/pod_x3.out). Only the
# start time of pod_x3 changes (after pod_nt's rolls instead of after pod_nt's scoring); no input, flag or assertion changes.
#   nohup setsid bash /workspace/r8ns/x2x3kit/pod_navtest_pipe.sh <chosen> > /workspace/r8ns/nt/x2x3/pod_pipe.out 2>&1 < /dev/null &
# Markers: ZZREFUSE_<why> | ZZPIPE_NT_LAUNCHED | ZZPIPE_X3_LAUNCHED | ZZPIPE_GPU_RELEASED | ZZPIPE_NT_RC=<rc> | ZZPIPE_X3_RC=<rc> | ZZPIPE_END
set -u
CH=${1:-}
case "$CH" in 1560|3120|6239|9359|12478) ;; *) echo "ZZREFUSE_bad_chosen_step '$CH'"; exit 9;; esac
PK=/workspace/r8ns/x2x3kit
X23=/home/nvidia/r8ns/nt/x2x3
SD=$X23/nt_stage
PRI=/workspace/locks/PRIORITY_refcv9
[ -e $SD/pod_nt.a0full.done ] && { echo "ZZREFUSE_stale_a0full_marker $SD/pod_nt.a0full.done (a relaunch: start pod_x3 by hand)"; exit 9; }
echo "refcv9 X2+X3 navtest rolls (pod_nt then pod_x3; ~8 h GPU) waiting since $(date -u +%FT%TZ)" > $PRI
trap 'rm -f /workspace/locks/PRIORITY_refcv9' EXIT
for i in $(seq 1 90); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && break; sleep 20; done
echo "pipe: GPU free check done after $i polls $(date -u +%FT%TZ)"
cd $X23
bash $PK/pod_nt.sh $CH > $X23/pod_nt.out 2>&1 < /dev/null &
NT=$!
echo "ZZPIPE_NT_LAUNCHED pid=$NT chosen=$CH $(date -u +%FT%TZ)"
X3=""; rel=0
while :; do
  sleep 60
  ntalive=0; kill -0 $NT 2>/dev/null && ntalive=1
  if [ -z "$X3" ] && [ -e $SD/pod_nt.a0full.done ]; then
    bash $PK/pod_x3.sh $CH > $X23/pod_x3.out 2>&1 < /dev/null &
    X3=$!
    echo "ZZPIPE_X3_LAUNCHED pid=$X3 $(date -u +%FT%TZ)"
  fi
  x3alive=0; if [ -n "$X3" ] && kill -0 $X3 2>/dev/null; then x3alive=1; fi
  if [ $rel = 0 ]; then
    if [ -e $SD/pod_x3.a1knock.done ] || { [ -n "$X3" ] && [ $x3alive = 0 ]; } || { [ -z "$X3" ] && [ $ntalive = 0 ]; }; then
      rm -f $PRI; rel=1; echo "ZZPIPE_GPU_RELEASED $(date -u +%FT%TZ)"
    fi
  fi
  if [ $ntalive = 0 ] && { [ -z "$X3" ] || [ $x3alive = 0 ]; }; then break; fi
done
wait $NT; echo "ZZPIPE_NT_RC=$? $(date -u +%FT%TZ)"
if [ -n "$X3" ]; then wait $X3; echo "ZZPIPE_X3_RC=$? $(date -u +%FT%TZ)"; else echo "ZZPIPE_X3_RC=not_launched"; fi
echo "ZZPIPE_END $(date -u +%FT%TZ)"
