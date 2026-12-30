#!/bin/bash
# new_mc.sh SAMPLE.json OUT_DIR PROCS: NAVSIM's scoring records of these recorded moments, built from the recordings that lie on this machine (no download), processor only -> OUT_DIR/<recording>/<kind>/<token>/metric_cache.pkl
. /home/nvidia/hact/env.sh > /dev/null 2>&1; J=$(readlink -f $1); O=$2; N=${3:-2}; R=/home/nvidia/r8ns; X=$R/code/navtrain; S=/home/nvidia/hact/sim; export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
W=$O.work; mkdir -p $W/data/openscene/navsim_logs $O; O=$(readlink -f $O); W=$(readlink -f $W); D=$W/data/openscene; [ -e $D/navsim_logs/trainval ] || ln -s $R/navtrain/navsim_logs/trainval $D/navsim_logs/trainval
python3 - $J $D $N <<'PY'
import hashlib, json, sys
j, d, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); s = json.load(open(j)); T = sorted(s["tokens"], key=lambda t: (s["token_log"][t], t))
for i in range(n): t = T[len(T) * i // n:len(T) * (i + 1) // n]; json.dump({"status": "FIXED", "tokens": t, "count": len(t), "token_log": {k: s["token_log"][k] for k in t}, "sha256_sorted_tokens": hashlib.sha256("\n".join(sorted(t)).encode()).hexdigest()}, open(f"{d}/sample.{i}.json", "w"))
PY
for ((i = 0; i < N; i++)); do (cd $X && nice -n 12 python3 $S/sim_cache.py cache --profile thor --sample $D/sample.$i.json --out $W/rec.$i --label r8sel_new${LANE:-}$i --cache-name sim.$i --exp $W/exp.$i --data $D --maps $R/navtrain/nsdata/maps) > $W/cache.$i.out 2>&1 & done; wait
for ((i = 0; i < N; i++)); do grep -q ZZCACHE_DONE $W/cache.$i.out || { echo "ZZMC_FAIL $i $(tail -n 2 $W/cache.$i.out | cut -c1-300)"; exit 1; }; (cd $W/exp.$i/metric_cache_sim.$i && for g in */; do g=${g%/}; [ "$g" = metadata ] && continue; mkdir -p $O/$g && cp -al "$g/." $O/$g/ || exit 1; done) || exit 1; done
r=$(find $O -name metric_cache.pkl | wc -l); n=$(python3 -c "import json; print(json.load(open('$J'))['count'])"); [ $r -ge $n ] && echo "ZZMC_DONE $r records, $(du -sm $O | cut -f1) MB" || echo "ZZMC_FAIL $r of $n"
