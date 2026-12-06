#!/bin/bash
# ep2_score.sh -- scoring of the oracle-agent arms with the kit's own chain (r8nt_score.py jobs -> thor_pool.py -> finalize), outputs under /workspace/ep23/x23 (nothing written into r8ns).
set -u
RUNNER=ep2
. /workspace/r8ns/x2x3kit/pod_common.sh
X23=/workspace/ep23/x23; SD=$X23/nt_stage; mkdir -p $X23/navtest $SD
export POD_MAXJOBS=${POD_MAXJOBS:-2}
E=/workspace/ep23/out
pc_shim
pc_score_all "ep2or|ep2or|R8_LEGAL=$E/roll_full0/bridge/seam_R8_LEGAL.npz|R8_LEGAL_s1=$E/roll_full1/bridge/seam_R8_LEGAL_s1.npz"
echo "ZZEP2_SCORED $(date -u +%FT%TZ)"
