#!/bin/bash
# DERIVED FOR THE S3 READS ON THOR by code/build_thor_s3_scripts.py from 2026-12-06-a1xc-read/pod/a1xc_score_sample.sh (git blob 70e11a103cc66d6cb1f6ff7ab34235d3029a1c8f; named, counted edits; see EDITS there). Do not hand-edit.
# The source text below is kept as it was except those edits; remaining mentions of the pod / B_POD / R10-BEV / A1 in comments are history, not behaviour.
# DERIVED FOR A1X-C by code/build_kit_scripts.py from A1's code/x2x3_score_sample.sh (named edits only; see the EDITS table there). Do not hand-edit.
# x2x3_score_sample.sh <TAG> <ARM>  -- CPU score one sample seam (the wiseft score-loop body, unchanged apart from the paths).
# Output: $X23/sample/scores/r8sel_<TAG>_<ARM>/*.csv + counts.json (assert status PASS on counts.json, never on rc).  Marker ZZSCORED_/ZZSCOREFAIL_.
set -u
. "$(dirname "$0")/thor_env.sh"
TAG=${1:?tag}; A=${2:?arm}; OUT=$X23/sample; LBL=r8sel_${TAG}_$A
[ -e $OUT/$TAG/bridge/READY_$A ] || { echo "ZZREFUSE_no_seam_$LBL"; exit 11; }
nice -n 19 ionice -c3 env CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=1 OMP_NUM_THREADS=6 python3 $C/navtrain/navtrain_cache_score.py score --profile thor \
    --sample $SAMPLE --out $OUT --label $LBL --seam $OUT/$TAG/bridge/seam_$A.npz \
    --exp $N/nsexp/r8sel_navtrain --data $N/nsdata/openscene --maps $N/nsdata/maps > $OUT/score_$LBL.log 2>&1
grep -q '"status": *"PASS"' $OUT/scores/$LBL/$LBL.counts.json 2>/dev/null && echo "ZZSCORED_$LBL" || echo "ZZSCOREFAIL_$LBL"
