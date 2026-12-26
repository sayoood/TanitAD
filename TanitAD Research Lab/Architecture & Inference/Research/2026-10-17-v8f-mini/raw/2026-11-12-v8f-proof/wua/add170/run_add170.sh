#!/usr/bin/env bash
# run_add170.sh -- card ADD170 chain: rows -> crop encode (resumable) -> wait for box 2 (BOX2_BUSY absent) -> DEP pull (md5 vs manifest) -> kA (stop on
# failure) -> probe170 --synthetic (sets the probe gate) -> probe. Each step waits for free commit >= its gate = max(5.5 GiB, measured need + 2 GB):
# rows, pull, kA 5632 MiB; encode 8710 MiB (ADD169 encode peak 6,802 MiB + 1,907); synthetic 12000 MiB (ADD169 probe peak 10,087 MiB + 1,907, rounded
# up); probe max(12000, synthetic peak + 1907) MiB. Markers ZZ170-DONE / ZZ170-STOP <step>.
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
D=/f/TanitAD-scratch/v8proof/wua/add170
OUT=/c/Users/Admin/wua_work/add170
B2=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
mkdir -p "$OUT/logs"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
gate() {
  while true; do
    fm=$(powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB)" | tr -d '\r')
    if [ -n "$fm" ] && [ "$fm" -ge "$1" ]; then echo "$(ts) gate open $fm MiB: $2"; return; fi
    echo "$(ts) gate pause $fm MiB (need $1): $2"; sleep 60
  done
}
step() {  # name gate script args...
  local n=$1 g=$2; shift 2
  gate "$g" "$n"
  echo "$(ts) $n start"
  "$PY" -I "$D/$1" "${@:2}" > "$OUT/logs/$n.log" 2>&1
  local rc=$?
  grep -v "Loading weights" "$OUT/logs/$n.log" | tail -5
  if [ $rc -ne 0 ]; then echo "ZZ170-STOP $n rc $rc $(ts)"; exit 1; fi
  echo "$(ts) $n done"
}
echo "$(ts) start"
step rows 5632 crop170.py --rows
step encode 8710 crop170.py --encode
while [ -e "$B2" ]; do echo "$(ts) box 2 busy (marker present): pull waits"; sleep 300; done
echo "$(ts) box 2 marker absent"
step pull 5632 crop170.py --pull
step ka 5632 crop170.py --ka
step synthetic 12000 probe170.py --synthetic
sp=$("$PY" -I -c "import json,sys; print(int(json.loads([l for l in open(sys.argv[1]) if l.startswith('{')][-1])['peak_wset_MB']))" "$OUT/logs/synthetic.log" | tr -d '\r')
pg=$(( sp + 1907 > 12000 ? sp + 1907 : 12000 ))
echo "$(ts) synthetic peak $sp MiB -> probe gate $pg MiB"
step probe "$pg" probe170.py
echo "ZZ170-DONE $(ts)"
