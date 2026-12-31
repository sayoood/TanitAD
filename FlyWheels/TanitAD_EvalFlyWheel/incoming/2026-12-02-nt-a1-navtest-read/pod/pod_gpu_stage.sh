#!/bin/bash
# pod_gpu_stage.sh <label> <command...> -- the SHARING.md GPU priority protocol around a whole runner (pod_ctrl.sh / pod_nt.sh / pod_x3.sh):
# create /workspace/locks/PRIORITY_refcv9, wait up to 30 min for other streams to leave the GPU (the kit refuses while any compute app is
# present), run the command, remove the file on exit.  The command's own refusals and markers are unchanged; its rc is returned.
#   nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_nt bash /workspace/r8ns/x2x3kit/pod_nt.sh 6239 > pod_nt.out 2>&1 < /dev/null &
set -u
LBL=${1:?label}; shift
[ $# -gt 0 ] || { echo "usage: pod_gpu_stage.sh <label> <command...>"; exit 2; }
PRI=/workspace/locks/PRIORITY_refcv9
echo "refcv9 $LBL waiting since $(date -u +%FT%TZ)" > $PRI
trap 'rm -f /workspace/locks/PRIORITY_refcv9' EXIT
for i in $(seq 1 90); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && break; sleep 20; done
echo "pod_gpu_stage $LBL: GPU free check done after $i polls $(date -u +%FT%TZ)"
"$@"
rc=$?
echo "pod_gpu_stage $LBL: command rc=$rc $(date -u +%FT%TZ)"
exit $rc
