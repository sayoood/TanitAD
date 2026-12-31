#!/usr/bin/env bash
# reads_headconst.sh -- card ADD154 amendment 1: after ZZDRIVE-DONE. Builds the partner sha lists ("<sha> <key>/<path>") from the box-2 lists, runs the grid141 read and
# the four age reads (VK, VM, HE, HV), then combine_headconst.py. CPU only. Markers: ZZREADS-DONE / ZZREADS-STOP <why>.
set -u
HK=/f/TanitAD-scratch/v8proof/rulefc/hk
HC=/f/TanitAD-scratch/v8proof/rulefc/hc
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
TR=F:/TanitAD-scratch/v8proof/rhacc10k/inputs/tracks/native_tracks.pt
export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
stop() { echo "ZZREADS-STOP $1 $(ts)"; exit 2; }
mklist() {  # $1 out, $2 dir, $3 arm
  : > "$1"
  for m in 0 1 2; do k="$3_s$m"; [ -s "$2/$k.box2sha.txt" ] || stop "no list $k"; sed "s| | $k/|" "$2/$k.box2sha.txt" >> "$1"; done
}
mkdir -p "$HK/sha"
mklist "$HK/sha/P30_KKH.txt" "$HK/pullp30" H_RQ50KKH_P30
mklist "$HK/sha/P30_KM1.txt" "$HK/pullp30" H_RQ50KM1_P30
mklist "$HK/sha/P30_V1.txt" "$HK/pullp30" H_RQ50KV1_P30
cd "$HK" || stop cd
"$PY" -I -B read_headconst10k.py --pull "$HK/pull" --read-dir "$HK/read" --out "$HK/read/READ_GRID.json" --partners-sha "$HC/PARTNERS_RQ50KE1_BOX2_SHA.txt" --tracks "$TR" > "$HK/read_grid.log" 2>&1
echo "$(ts) grid rc $?"
for P in VK VM HE HV; do
  case $P in VK) S="$HK/sha/P30_KKH.txt" ;; VM) S="$HK/sha/P30_KM1.txt" ;; HE) S="$HC/PARTNERS_RQ50KE1_P30_BOX2_SHA.txt" ;; HV) S="$HK/sha/P30_V1.txt" ;; esac
  "$PY" -I -B read_headconst10k_p30.py --pair $P --pull "$HK/pullp30" --read-dir "$HK/readp30_$P" --out "$HK/readp30_$P/READ_$P.json" --partners-sha "$S" --tracks "$TR" > "$HK/read_p30_$P.log" 2>&1
  echo "$(ts) p30 $P rc $?"
done
"$PY" -I -B combine_headconst.py --grid "$HK/read/READ_GRID.json" --p30-vk "$HK/readp30_VK/READ_VK.json" --p30-vm "$HK/readp30_VM/READ_VM.json" \
  --p30-he "$HK/readp30_HE/READ_HE.json" --p30-hv "$HK/readp30_HV/READ_HV.json" --out "$HK/HEADCONST10K_RESULT.json" > "$HK/combine.log" 2>&1
echo "$(ts) combine rc $?"
find "$HK" -name __pycache__ -type d -prune -print
echo "ZZREADS-DONE $(ts)"
