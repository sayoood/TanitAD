#!/usr/bin/env bash
# reads_debiasclose.sh -- card ADD159: after ZZDC-DONE. Builds the partner sha lists ("<sha> <key>/<path>") from the box-2 lists, runs the grid141 read and the
# four age reads (DX, RV, RB, DO), then combine_debiasclose.py (control d0 against row 220's HV). CPU only. Markers: ZZDCREADS-DONE / ZZDCREADS-STOP <why>.
set -u
HK=/f/TanitAD-scratch/v8proof/rulefc/hk
HC=/f/TanitAD-scratch/v8proof/rulefc/hc
DC=/f/TanitAD-scratch/v8proof/rulefc/dc
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
TR=F:/TanitAD-scratch/v8proof/rhacc10k/inputs/tracks/native_tracks.pt
export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
stop() { echo "ZZDCREADS-STOP $1 $(ts)"; exit 2; }
mklist() {  # $1 out, $2 dir, $3 arm
  : > "$1"
  for m in 0 1 2; do k="$3_s$m"; [ -s "$2/$k.box2sha.txt" ] || stop "no list $k"; sed "s| | $k/|" "$2/$k.box2sha.txt" >> "$1"; done
}
mkdir -p "$DC/sha"
mklist "$DC/sha/P30_V1X.txt" "$HK/pullp30" H_RQ50KV1X_P30
mklist "$DC/sha/P30_HB.txt" "$HK/pullp30" H_RQ50KHB_P30
cd "$DC" || stop cd
"$PY" -I -B read_debiasclose10k.py --pull "$HK/pull" --read-dir "$DC/read" --out "$DC/read/READ_GRID.json" --partners-sha "$HC/PARTNERS_RQ50KE1_BOX2_SHA.txt" --tracks "$TR" > "$DC/read_grid.log" 2>&1
echo "$(ts) grid rc $?"
for P in DX RV RB DO; do
  case $P in DX) S="$DC/sha/P30_V1X.txt" ;; RV) S="$HK/sha/P30_V1.txt" ;; RB) S="$DC/sha/P30_HB.txt" ;; DO) S="$HK/sha/P30_V1.txt" ;; esac
  "$PY" -I -B read_debiasclose10k_p30.py --pair $P --pull "$HK/pullp30" --read-dir "$DC/readp30_$P" --out "$DC/readp30_$P/READ_$P.json" --partners-sha "$S" --tracks "$TR" > "$DC/read_p30_$P.log" 2>&1
  echo "$(ts) p30 $P rc $?"
done
"$PY" -I -B combine_debiasclose.py --grid "$DC/read/READ_GRID.json" --p30-dx "$DC/readp30_DX/READ_DX.json" --p30-rv "$DC/readp30_RV/READ_RV.json" \
  --p30-rb "$DC/readp30_RB/READ_RB.json" --p30-do "$DC/readp30_DO/READ_DO.json" --hk-result "$HK/HEADCONST10K_RESULT.json" --out "$DC/DEBIASCLOSE10K_RESULT.json" > "$DC/combine.log" 2>&1
echo "$(ts) combine rc $?"
find "$DC" "$HK" -name __pycache__ -type d -prune -print
echo "ZZDCREADS-DONE $(ts)"
