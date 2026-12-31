#!/usr/bin/env bash
# run_add170_resume.sh -- resumes card ADD170's chain at the synthetic step after ZZ170-STOP synthetic (16:55Z, 2026-12-01: a float64 draw of
# 5.1 GiB in probe170.synthetic failed 17 s after its gate opened while another process moved ~9.5 GB of commit). Same gates as run_add170.sh
# (synthetic 12000 MiB; probe max(12000, synthetic peak + 1907)); the gate now needs two consecutive open reads 60 s apart. Markers ZZ170-DONE / ZZ170-STOP.
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
D=/f/TanitAD-scratch/v8proof/wua/add170
OUT=/c/Users/Admin/wua_work/add170
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
fm() { powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB)" | tr -d '\r'; }
gate() {
  local ok=0
  while true; do
    f=$(fm)
    if [ -n "$f" ] && [ "$f" -ge "$1" ]; then ok=$((ok+1)); else ok=0; fi
    if [ $ok -ge 2 ]; then echo "$(ts) gate open $f MiB (2 reads): $2"; return; fi
    echo "$(ts) gate read $f MiB (need $1, open reads $ok): $2"; sleep 60
  done
}
step() {
  local n=$1 g=$2; shift 2
  gate "$g" "$n"
  echo "$(ts) $n start"
  "$PY" -I "$D/$1" "${@:2}" > "$OUT/logs/$n.log" 2>&1
  local rc=$?
  grep -v "Loading weights" "$OUT/logs/$n.log" | tail -5
  if [ $rc -ne 0 ]; then echo "ZZ170-STOP $n rc $rc $(ts)"; exit 1; fi
  echo "$(ts) $n done"
}
echo "$(ts) resume"
mv "$OUT/logs/synthetic.log" "$OUT/logs/synthetic_stop1.log"
step synthetic 12000 probe170.py --synthetic
sp=$("$PY" -I -c "import json,sys; print(int(json.loads([l for l in open(sys.argv[1]) if l.startswith('{')][-1])['peak_wset_MB']))" "$OUT/logs/synthetic.log" | tr -d '\r')
pg=$(( sp + 1907 > 12000 ? sp + 1907 : 12000 ))
echo "$(ts) synthetic peak $sp MiB -> probe gate $pg MiB"
step probe "$pg" probe170.py
echo "ZZ170-DONE $(ts)"
