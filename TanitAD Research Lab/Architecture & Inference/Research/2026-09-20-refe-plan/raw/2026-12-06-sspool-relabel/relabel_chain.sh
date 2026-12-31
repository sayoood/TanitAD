#!/usr/bin/env bash
# MM 2026-12-06: AMENDMENT_1_SSPOOL (sha d4ed4a12) execution.  label (2 shards) -> CTRL-RELABEL-DET (50 spread tokens, second run) -> write -> check.
# Markers in $M; log $L.  CPU only; never deletes; resumable per log (label skips finished logs).
set -o pipefail
export HOME=/c/Users/Admin
export PATH="/usr/bin:/mingw64/bin:$PATH"
B=/e/Projects/TanitAD-artifacts/simscale/relabel
M=$B/markers; L=$B/relabel_chain.log
mkdir -p "$M" "$B/logs"
say() { echo "[$(date -u +%FT%TZ)] $*" >> "$L"; }
mark() { : > "$M/$1"; say "MARK $1"; }
PKW="F:/TanitAD_p5cread_tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
NAV=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896
SSPREFE=E:/Projects/TanitAD-artifacts/simscale/build/work/refe
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$NAV;$SSPREFE;$PKW/refe;$PKW/eval/instruments"
export TANITAD_NAVSIM_ROOT=F:/Archive/devbox-C/navsim NUPLAN_MAPS_ROOT=F:/Archive/devbox-C/navsim/data/maps SSP_ROUTE_DIR=E:/Projects/TanitAD-artifacts/simscale/route
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
PY=C:/Users/Admin/navsim-crun/venv/Scripts/python.exe
TPY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
CG=E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py
S=E:/Projects/TanitAD-artifacts/simscale/relabel/ssp_relabel_real.py
I=E:/Projects/TanitAD-artifacts/level2/build/index_l2/index_l2.csv
META=C:/Users/Admin/ss_label/real_meta
RR=C:/Users/Admin/ss_label/relabel
LID=E:/Projects/TanitAD-artifacts/simscale/labelrun/labelid
say "relabel chain start pid $$"

if [ ! -f "$M/LABEL.DONE" ]; then
  for i in 0 1; do
    "$TPY" -I "$CG" 3000 7200 -- "$PY" "$S" label --index "$I" --meta-dir "$META" --work "$RR/work" --out-dir "$RR/chunks" --shard "$i/2" \
      > "$B/logs/label_$i.log" 2>&1 < /dev/null &
    eval "P$i=\$!"
    sleep 30
  done
  wait "$P0"; r0=$?; wait "$P1"; r1=$?
  n=$(ls "$RR/chunks" | grep -c '^relabel_.*\.npz$')
  say "label workers rc $r0 / $r1; $n chunk npz (107 logs expected)"
  if [ "$r0" = 0 ] && [ "$r1" = 0 ] && [ "$n" = 107 ]; then mark LABEL.DONE; else mark LABEL.FAILED; exit 3; fi
fi

if [ ! -f "$M/DET.DONE" ]; then
  toks=$("$TPY" -I -c "
import csv
t=sorted(r['token'] for r in csv.DictReader(open('$I')))
print(','.join(t[int(k*len(t)/50)] for k in range(50)))")
  "$PY" "$S" label --index "$I" --meta-dir "$META" --work "$RR/work_det" --out-dir "$RR/chunks_det" --tokens "$toks" > "$B/logs/label_det.log" 2>&1 < /dev/null
  rd=$?
  "$TPY" -I -c "
import glob, numpy as np, sys, json
K=['tr_nc','tr_dac','tr_ddc','tr_ttc','tr_ep','tr_c']
ref={}
for f in glob.glob('$RR/chunks/relabel_*.npz'):
    z=np.load(f)
    for j,t in enumerate(z['token']): ref[str(t)]=(bool(z['ok'][j]),[z[k][j] for k in K])
n=bad=0
for f in glob.glob('$RR/chunks_det/relabel_*.npz'):
    z=np.load(f)
    for j,t in enumerate(z['token']):
        n+=1; ok,a=ref[str(t)]
        same = ok==bool(z['ok'][j]) and all(np.array_equal(a[i], z[k][j]) for i,k in enumerate(K))
        bad += (not same)
r={'ctrl':'CTRL-RELABEL-DET','tokens':n,'mismatch':bad,'pass':bool(n==50 and bad==0)}
json.dump(r, open('E:/Projects/TanitAD-artifacts/simscale/relabel/ctrl_relabel_det.json','w'), indent=1); print('ZZDET', json.dumps(r)); sys.exit(0 if r['pass'] else 4)
" >> "$L" 2>&1
  rc=$?
  say "DET label rc $rd, compare rc $rc"
  if [ "$rd" = 0 ] && [ "$rc" = 0 ]; then mark DET.DONE; else mark DET.FAILED; exit 4; fi
fi

if [ ! -f "$M/WRITE.DONE" ]; then
  "$PY" "$S" write --index "$I" --relabel-dir "$RR/chunks" --out-dir C:/Users/Admin/ss_label/index_l2md > "$B/logs/write.log" 2>&1 < /dev/null
  rc=$?; say "write rc $rc"
  [ "$rc" = 0 ] && mark WRITE.DONE || { mark WRITE.FAILED; exit 5; }
fi

if [ ! -f "$M/CHECK.DONE" ]; then
  "$PY" "$S" check --index "$I" --md C:/Users/Admin/ss_label/index_l2md/index_l2md.csv --ref-arrays "$LID/labelid_arrays.npz" \
    --ref-tokens "$LID/report_full425_diag.json" --out "$B/check_index_l2md.json" > "$B/logs/check.log" 2>&1 < /dev/null
  rc=$?; say "check rc $rc: $(grep ZZRELABEL_CHECK "$B/logs/check.log" | tail -1 | cut -c1-300)"
  [ "$rc" = 0 ] && mark CHECK.DONE || { mark CHECK.FAILED; exit 6; }
fi
say "relabel chain end"
