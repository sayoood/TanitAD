#!/bin/bash
# card H-HACT2-18 on the processor: waits for the choice of the price on R1, then three parts side by side on D, then the reading
cd /home/nvidia/hact/p; . /home/nvidia/hact/env.sh; export SC HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=; P="nice -n 12 $PY -u free_d.py"
until grep -q "ZZFREER1_DONE\|ZZFREER1_FAIL" freer1.out; do sleep 5; done
grep -q "ZZFREER1READ controls fine" freer1.out || { echo "ZZFREED_FAIL no price was chosen"; exit 1; }
[ "$($PY -c 'import json; print(json.load(open("freer1_read.json"))["price chosen for F"])')" = 0.0 ] && { echo "ZZFREED_DONE the price chosen on R1 is 0: D is not read"; exit 0; }
for k in 0 1 2; do OMP_NUM_THREADS=3 $P score $k 3 > freed_$k.out 2>&1 & done; wait
[ $(grep -l ZZFREER1SCORE freed_?.out | wc -l) = 3 ] || { echo "ZZFREED_FAIL score $(tail -qn 1 freed_?.out | cut -c1-300)"; exit 1; }
OMP_NUM_THREADS=3 $P read && echo ZZFREED_DONE || echo ZZFREED_FAIL read
