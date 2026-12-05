#!/usr/bin/env bash
# run_add171.sh -- card ADD171 chain: crop170.py (ADD170, unedited) --rows -> --encode (resumable) -> wait for box 2 (BOX2_BUSY absent) ->
# --pull -> --ka -> train171.py --synthetic (sets the arm gate) -> --arm x4 (resumable) -> --assemble. Each step waits for free commit >= its gate
# (two consecutive open reads 60 s apart): rows, pull, kA 5632 MiB; encode 11122 (ADD170 encode peak 9,215 + 1,907); synthetic 9796 (ADD170 probe
# peak 7,889 + 1,907); each arm max(9796, synthetic peak + 1907). Markers ZZ171-DONE / ZZ171-STOP <step>.
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
D0=/f/TanitAD-scratch/v8proof/wua/add170
D=/f/TanitAD-scratch/v8proof/wua/add171
OUT=/c/Users/Admin/wua_work/add171
B2=/c/Users/Admin/box2_ship/BOX2_BUSY.txt
mkdir -p "$OUT/logs" /c/Users/Admin/wua_work/add170/logs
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
step() {  # name gate script args...
  local n=$1 g=$2; shift 2
  gate "$g" "$n"
  echo "$(ts) $n start"
  "$PY" -I "$@" > "$OUT/logs/$n.log" 2>&1
  local rc=$?
  grep -v "Loading weights" "$OUT/logs/$n.log" | tail -4
  if [ $rc -ne 0 ]; then echo "ZZ171-STOP $n rc $rc $(ts)"; exit 1; fi
  echo "$(ts) $n done"
}
echo "$(ts) start"
step rows 5632 "$D0/crop170.py" --rows
step encode 11122 "$D0/crop170.py" --encode
while [ -e "$B2" ]; do echo "$(ts) box 2 busy (marker present): pull waits"; sleep 300; done
echo "$(ts) box 2 marker absent"
step pull 5632 "$D0/crop170.py" --pull
step ka 5632 "$D0/crop170.py" --ka
step synthetic 9796 "$D/train171.py" --synthetic
sp=$("$PY" -I -c "import json,sys; print(int(json.loads([l for l in open(sys.argv[1]) if l.startswith('{')][-1])['peak_wset_MB']))" "$OUT/logs/synthetic.log" | tr -d '\r')
pg=$(( sp + 1907 > 9796 ? sp + 1907 : 9796 ))
echo "$(ts) synthetic peak $sp MiB -> arm gate $pg MiB"
for a in MID-DEP-8x20 MID-CROP-8x20 FAR-DEP-8x20 FAR-CROP-16x40; do
  step "arm_$a" "$pg" "$D/train171.py" --arm "$a"
done
step assemble 5632 "$D/train171.py" --assemble
echo "ZZ171-DONE $(ts)"
