#!/usr/bin/env bash
# run_add169.sh -- card ADD169 chain: rows -> kA (stop on failure) -> crop encode (resumable) -> probe. Each step waits for free commit >= its gate
# (max(5.5 GiB, measured need + 2 GB)): rows/kA/encode 5632 MiB, probe 6900 MiB. Markers ZZ169-DONE / ZZ169-STOP <step>.
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
D=/f/TanitAD-scratch/v8proof/wua/add169
OUT=/c/Users/Admin/wua_work/add169
mkdir -p "$OUT/logs"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
gate() {
  while true; do
    fm=$(powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB)" | tr -d '\r')
    if [ -n "$fm" ] && [ "$fm" -ge "$1" ]; then echo "$(ts) gate open $fm MiB: $2"; return; fi
    echo "$(ts) gate pause $fm MiB (need $1): $2"; sleep 60
  done
}
step() {  # name gate args...
  local n=$1 g=$2; shift 2
  gate "$g" "$n"
  echo "$(ts) $n start"
  "$PY" -I "$D/$1" "${@:2}" > "$OUT/logs/$n.log" 2>&1
  local rc=$?
  grep -v "Loading weights" "$OUT/logs/$n.log" | tail -5
  if [ $rc -ne 0 ]; then echo "ZZ169-STOP $n rc $rc $(ts)"; exit 1; fi
  echo "$(ts) $n done"
}
echo "$(ts) start"
step rows 5632 crop169.py --rows
step ka 5632 crop169.py --ka
step encode 5632 crop169.py --encode
step probe 6900 probe169.py
echo "ZZ169-DONE $(ts)"
