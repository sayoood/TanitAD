#!/bin/bash
# B1 suite re-run, SUITE ONLY (MM 2026-11-29). run_suite2.sh steps 1-3 are DONE and not repeated:
#   index F:/vdactrk_meta/frame_index_564.json sha256 eddf3284..., parity 23,628/23,628 on all 252 DB logs, pinned at vdt_gate.py:52.
# Why a re-run: run_suite2.sh's wait_commit() assigned a GLOBAL `f` (the commit-free MB), which overwrote run_one's `f` (the test file),
# so every file after test_vdt_dump ran as `python <number>` and exited rc 2. Those 14 results are VOID (never ran), not failures.
# Fix: `local` in both functions. A file PASSES only with rc 0 AND its own pass line (ZZTEST_PASS for the script-style gate tests,
# the main()'s summary for the others), never by rc alone. Output: F:/vdactrk_meta/suite/logs3/ (+ DONE).
export PATH=/usr/bin:/mingw64/bin:$PATH
M=F:/vdactrk_meta
S=$M/suite
W=$S/w/refe
L=$S/logs3
T=$S/tmp3
B1=E:/Projects/TanitAD-artifacts/vdactrk/build/b1/refe
PYT=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
PYE=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
mkdir -p "$L" "$T"
export TEMP="$(cygpath -w $T)" TMP="$(cygpath -w $T)" TMPDIR="$T" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 MSYS_NO_PATHCONV=1
say() { echo "[$(date -u +%H:%M:%SZ)] $*" >> "$L/chain.log"; }
free_mb() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1KB,0)" < /dev/null | tr -d '\r\n ,.'; }
wait_commit() {
  local fm
  while true; do
    fm=$(free_mb)
    if [ -n "$fm" ] && [ "$fm" -ge 5632 ] 2>/dev/null; then say "commit free ${fm} MB: go ($1)"; return 0; fi
    say "commit free ${fm} MB < 5632: waiting ($1)"; sleep 30
  done
}
run_one() {                # run_one <interpreter> <file>
  local py="$1" tf="$2" rc verdict
  wait_commit "$tf"
  say "START $tf ($py)"
  ( cd "$W" && "$py" "$tf" ) > "$L/${tf%.py}.log" 2>&1 < /dev/null
  rc=$?
  echo "$rc" > "$L/${tf%.py}.rc"
  verdict=FAIL
  if [ "$rc" = 0 ]; then
    if grep -aq "ZZTEST_PASS\|[0-9]\+ passed\|ALL PASS""$L/${tf%.py}.log"; then verdict=PASS; else verdict="NO-PASS-LINE"; fi
  fi
  say "END   $tf rc $rc $verdict | $(grep -av '^\s*$' "$L/${tf%.py}.log" | tail -n 1 | cut -c1-200)"
}
cp "$B1"/*.py "$W"/
grep -c "eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674" "$W/vdt_gate.py" >> "$L/chain.log"
run_one "$PYE" test_vdt.py
run_one "$PYT" test_launch_gate.py
for tf in test_vdac_gate.py test_scorer1p6_gate.py test_safehead_ds.py test_safehead.py test_div_gate.py test_dose_gate.py test_field_p7_profile.py test_rep_gate.py test_scorerft_profile.py test_s1zsm_gate.py test_gate_suite_prerun.py test_gsuite_tail.py; do
  run_one "$PYT" "$tf"
done
grep -a "END " "$L/chain.log" > "$L/DONE.tmp"; mv "$L/DONE.tmp" "$L/DONE"
say "DONE"
