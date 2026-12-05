#!/bin/bash
# pod_fanhead_presmoke.sh -- MM 2026-12-03: CPU-only pre-smoke of E-NS-HEAD's SCORING path, runnable while the GPU is busy.
# Stand-in fan = A1 EMA-12,478's own emitted knots on the selection sample (mk_seamfan.py), 8 tokens, 2 workers, nice 10.
# Checks: knots_to_navsim(seam knots) == seam poses; NAVSIM v1.1 import; MetricCache layout + parts; score_plans PDMS of the own
# candidate == the harness per-token PDMS (K2-lite).  Never a headroom number (all 149 candidates identical).
#   nohup setsid bash /workspace/r8ns/x2x3kit/fanhead/pod_fanhead_presmoke.sh > /home/nvidia/r8ns/nt/x2x3/fanhead_pre.out 2>&1 < /dev/null &
set -u
. /workspace/r8ns/x2x3kit/pod_common.sh
FHK=/workspace/r8ns/x2x3kit/fanhead; FHD=$X23/fanhead_pre; mkdir -p $FHD
SEAM=$X23/sample/ema12478/bridge/seam_R8_LEGAL.npz
HAR0=$X23/sample/scores/r8sel_ema12478_R8_LEGAL/r8sel_ema12478_R8_LEGAL.csv
BRIDGE_PY=$C/tree/taniteval/taniteval/bench/navsim/bridge.py
MCACHE=$N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample
echo "presmoke start $(date -u +%FT%TZ) python3=$(command -v python3)"
for f in $SEAM $HAR0 $BRIDGE_PY $MCACHE $FHK/refe/navsim_pdm_targets.py; do [ -e "$f" ] || { echo "ZZPRE_MISSING $f"; exit 9; }; done
env PYTHONPATH= python3 $FHK/mk_seamfan.py --seam $SEAM --bridge-py $BRIDGE_PY --out $FHD/seamfan.npz --limit 8 || { echo ZZPRE_FAIL_seamfan; exit 3; }
env PYTHONPATH=/home/nvidia/navsim-thor/src/navsim-v11:/home/nvidia/navsim-thor/code/stubs OMP_NUM_THREADS=1 nice -n 10 /home/nvidia/venvs/navsim-cpu/bin/python $FHK/fan_headroom.py score --fan-npz $FHD/seamfan.npz --cache-dir $MCACHE \
  --refe-dir $FHK/refe --bridge-py $BRIDGE_PY --out $FHD/scores --limit 8 --workers 2 --harness-csv $HAR0
echo "ZZPRE_END rc=$? $(date -u +%FT%TZ)"
