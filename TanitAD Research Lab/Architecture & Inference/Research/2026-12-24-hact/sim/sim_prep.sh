#!/bin/bash
# sim_prep.sh NAME WORK [LIMIT]: one cut SimScale archive -> planner inputs, stitched pictures, scoring caches (CPU only). Each step is skipped when its result is there.
set -u
N=$1; O=$2; L=${3:-0}; S=/home/nvidia/hact/sim; R=/home/nvidia/r8ns; C=$R/code; X=$C/navtrain; NV=/home/nvidia/venvs/navsim-cpu/bin/python; TP=/home/nvidia/venvs/tanitad-train/bin/python
V11=/home/nvidia/navsim-thor/src/navsim-v11; W3=/home/nvidia/navsim-thor/code/w3; YAML=$V11/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml; export PYTHONDONTWRITEBYTECODE=1
D=$O/data/openscene; mkdir -p $D $O/log; T=${FRONT:-$S/front/$N.tar}; Z=${ZIP:-$S/meta/z/$N.zip}; say() { echo "$(date -u +%FT%TZ) $*"; }; no() { say "ZZSIM_FAIL $N $1"; tail -n 6 $O/log/$1.out; exit 1; }
[ -s $D/sample.json ] || $NV $S/sim_logs.py logs $Z $T $D $L > $O/log/logs.out 2>&1 || no logs; say "$(grep ZZSIM_LOGS $O/log/logs.out)"
[ -s $O/inputs.json.gz ] || (cd $X && PYTHONPATH=$V11:/home/nvidia/navsim-thor/code/stubs $NV export_navtrain_inputs.py --sample $D/sample.json --logs-root $D/navsim_logs/trainval --navsim-tree $V11 --w3-code $W3 --filter-yaml $YAML --out $O/inputs.json.gz --manifest $O/inputs_manifest.json) > $O/log/export.out 2>&1; grep -q ZZEXPORT_DONE $O/log/export.out || no export; say "$(grep ZZEXPORT $O/log/export.out | cut -c1-60)"
bank() { [ -s $O/bank/DONE.json ] || (cd $X && TANITAD_REPO=$C/tree PYTHONPATH=$C/tree/stack:$C/tree/taniteval OMP_NUM_THREADS=3 $TP build_navtrain_frames.py --sample $D/sample.json --inputs $O/inputs.json.gz --shard $T --logs-root $D/navsim_logs/trainval --bank $O/bank --threads 3 --frames416 $C/tree/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/code/frames416.py) > $O/log/bank.out 2>&1; }
cache() { grep -q ZZCACHE_DONE $O/log/cache.out 2>/dev/null && return; local i r=0   # four parts side by side, each checked by the builder's own count, then one folder
  python3 - $D <<'PY'
import hashlib, json, sys
d = sys.argv[1]; s = json.load(open(d + "/sample.json"))
for i in range(4): t = s["tokens"][i::4]; json.dump({"status": "FIXED", "tokens": t, "count": len(t), "token_log": {k: s["token_log"][k] for k in t}, "sha256_sorted_tokens": hashlib.sha256("\n".join(sorted(t)).encode()).hexdigest()}, open(f"{d}/sample.{i}.json", "w"))
PY
  for i in 0 1 2 3; do (cd $X && python3 $S/sim_cache.py cache --profile thor --sample $D/sample.$i.json --out $O/cache_rec.$i --label r8sel_sim$i --cache-name sim.$i --exp $O/exp.$i --data $D --maps $R/navtrain/nsdata/maps) > $O/log/cache.$i.out 2>&1 & done; for i in $(jobs -p); do wait $i; done
  for i in 0 1 2 3; do grep -q ZZCACHE_DONE $O/log/cache.$i.out || { tail -n 4 $O/log/cache.$i.out > $O/log/cache.out; return; }; done
  mkdir -p $O/exp/metric_cache_sim; for i in 0 1 2 3; do mv $O/exp.$i/metric_cache_sim.$i/*-*-* $O/exp/metric_cache_sim/ && rm -rf "${O:?}/exp.$i"; done
  r=$(find $O/exp/metric_cache_sim -name metric_cache.pkl | wc -l); [ "$r" = "$(python3 -c "import json; print(json.load(open('$D/sample.json'))['count'])")" ] && echo "ZZCACHE_DONE rows=$r in 4 parts" > $O/log/cache.out || echo "count $r" > $O/log/cache.out; }
bank & a=$!; cache & b=$!; wait $a; wait $b
grep -q ZZBANK_DONE $O/log/bank.out || no bank; say "$(grep ZZBANK $O/log/bank.out)"; grep -q ZZCACHE_DONE $O/log/cache.out || no cache; say "$(grep ZZCACHE $O/log/cache.out)"; say "ZZSIM_PREP_DONE $N"
