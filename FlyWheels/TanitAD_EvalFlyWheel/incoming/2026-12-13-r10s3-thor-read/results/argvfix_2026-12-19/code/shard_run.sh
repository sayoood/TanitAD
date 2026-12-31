#!/usr/bin/env bash
# MM 4a3d05 2026-12-19: run a kit's whole pytest suite as N disjoint shards in parallel (no xdist in the venv).
# Usage: shard_run.sh <kit dir> <N> <out dir>. Collects node ids once, deals them round-robin, runs each shard with its own basetemp,
# then prints per-shard tails and ZZSHARDS rc=<max rc> collected=<n> ran=<sum of passed+failed+errors+skipped>.
set -u
KIT=${1:?kit}; N=${2:?n}; OUT=${3:?out}; PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
mkdir -p "$OUT"; cd "$KIT" || exit 9
"$PY" -I -m pytest -p no:cacheprovider --collect-only -q 2>/dev/null | grep "::" > "$OUT/ids.txt"
T=$(grep -c . "$OUT/ids.txt"); echo "collected $T"
for k in $(seq 0 $((N-1))); do awk -v n=$N -v k=$k 'NR%n==k' "$OUT/ids.txt" > "$OUT/ids_$k.txt"; done
pids=()
for k in $(seq 0 $((N-1))); do
  ( mapfile -t ids < "$OUT/ids_$k.txt"; "$PY" -I -m pytest -p no:cacheprovider -q -rfE --basetemp="C:/Users/Admin/r10s3_gate/argvfix/bt_shard_$k" "${ids[@]}" > "$OUT/shard_$k.out" 2>&1; echo $? > "$OUT/shard_$k.rc" ) &
  pids+=($!)
done
wait "${pids[@]}"
mx=0; ran=0
for k in $(seq 0 $((N-1))); do
  rc=$(cat "$OUT/shard_$k.rc"); [ "$rc" -gt "$mx" ] && mx=$rc
  echo "== shard $k rc=$rc: $(tail -1 "$OUT/shard_$k.out")"; grep -E "^(FAILED|ERROR)" "$OUT/shard_$k.out" | head -5
  r=$(tail -1 "$OUT/shard_$k.out" | grep -oE "[0-9]+ (passed|failed|error|errors|skipped)" | awk '{s+=$1} END {print s+0}'); ran=$((ran+${r:-0}))
done
echo "ZZSHARDS rc=$mx collected=$T ran=$ran"
