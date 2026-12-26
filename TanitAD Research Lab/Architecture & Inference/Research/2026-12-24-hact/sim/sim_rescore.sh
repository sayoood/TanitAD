#!/bin/bash
# sim_rescore.sh PACK WORK ROOT: records -> caches (CPU, about two minutes) -> links; then HACT_METRIC_CACHE=ROOT for the gate
set -e; S=/home/nvidia/hact/sim; NV=/home/nvidia/venvs/navsim-cpu/bin/python; O=$2; D=$O/data/openscene
$NV $S/sim_rescore.py $1 $O $3
(cd /home/nvidia/r8ns/code/navtrain && python3 $S/sim_cache.py cache --profile thor --sample $D/sample.json --out $O/rec --label r8sel_simr --cache-name sim --exp $O/exp --data $D --maps /home/nvidia/r8ns/navtrain/nsdata/maps) > $O/cache.out 2>&1; grep ZZCACHE $O/cache.out; $NV $S/sim_rescore.py $1 $O $3 link
