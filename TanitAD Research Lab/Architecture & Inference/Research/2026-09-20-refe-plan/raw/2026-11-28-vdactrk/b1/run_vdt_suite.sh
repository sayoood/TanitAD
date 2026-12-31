#!/bin/bash
# B1 verification chain (detached): test_vdt.py, then the FULL launch_gate test files, on the tip export + the B1 overlay.
# usage: run_vdt_suite.sh <work refe dir> <log dir> <tmp dir>   -> <log dir>/<test>.log, <test>.rc, and <log dir>/DONE (rc summary) at the very end.
export PATH=/usr/bin:/mingw64/bin:$PATH
W="$1"; L="$2"; T="$3"
mkdir -p "$L" "$T"
export TEMP="$(cygpath -w "$T")" TMP="$(cygpath -w "$T")" TMPDIR="$T" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 MSYS_NO_PATHCONV=1
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
free_mb() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB,0)" | tr -d '\r\n ,.'; }
wait_commit() {            # gate on >= 5.5 GB free commit (box rule); at most ~3 h
  local n=0
  while true; do
    local f; f=$(free_mb)
    if [ -n "$f" ] && [ "$f" -ge 5632 ] 2>/dev/null; then echo "commit free ${f} MB: go ($1)" >> "$L/chain.log"; return 0; fi
    n=$((n+1)); if [ $n -gt 360 ]; then echo "commit free ${f} MB after 3 h: running $1 anyway" >> "$L/chain.log"; return 0; fi
    echo "commit free ${f} MB < 5632: waiting ($1) $n" >> "$L/chain.log"; sleep 30
  done
}
run_one() {                # run_one <file> [args...]
  local f="$1"; shift
  wait_commit "$f"
  echo "START $f $* $(date +%H:%M:%S)" >> "$L/chain.log"
  ( cd "$W" && "$PY" "$f" "$@" ) > "$L/${f%.py}.log" 2>&1 < /dev/null
  echo $? > "$L/${f%.py}.rc"
  echo "END   $f rc $(cat "$L/${f%.py}.rc") $(date +%H:%M:%S)" >> "$L/chain.log"
}
B2=E:/Projects/TanitAD-artifacts/vdactrk/build/b23/raw/2026-11-28-vdactrk
B45=E:/Projects/TanitAD-artifacts/vdactrk/build/b45/raw/2026-11-28-vdactrk
run_b2() {                 # B2: test_vdt_dump.py (whole file) on the tip's refe modules
  wait_commit b2
  echo "START b2 $(date +%H:%M:%S)" >> "$L/chain.log"
  ( cd "$B2" && TANITAD_REFE_PKG="$(dirname "$W")" VDT_READ_DIR="$B45" "$PY" -m pytest -q -p no:cacheprovider --basetemp "$T/b2_basetemp" test_vdt_dump.py ) > "$L/test_vdt_dump.log" 2>&1 < /dev/null
  echo $? > "$L/test_vdt_dump.rc"
  echo "END   b2 rc $(cat "$L/test_vdt_dump.rc") $(date +%H:%M:%S)" >> "$L/chain.log"
}
run_b2
run_one test_vdt.py
run_one test_launch_gate.py
for f in test_vdac_gate.py test_scorer1p6_gate.py test_safehead_ds.py test_safehead.py test_div_gate.py test_dose_gate.py test_field_p7_profile.py test_rep_gate.py test_scorerft_profile.py test_s1zsm_gate.py test_gate_suite_prerun.py test_gsuite_tail.py; do
  run_one "$f"
done
( cd "$L" && for r in *.rc; do echo "$r $(cat "$r")"; done ) > "$L/DONE.tmp"
mv "$L/DONE.tmp" "$L/DONE"
