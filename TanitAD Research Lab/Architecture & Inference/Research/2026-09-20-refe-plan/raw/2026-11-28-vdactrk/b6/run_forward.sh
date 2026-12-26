#!/bin/bash
# B6 detached chain: <mode>=gfwd | hc40.  Launched by WMI Win32_Process.Create (CreateFlags 0x08000200) on run_forward_<mode>.cmd -> bash this-script <mode>.
export PATH=/usr/bin:/mingw64/bin:$PATH
PY="C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe"
B6="E:/Projects/TanitAD-artifacts/vdactrk/build/b6"
OUT="F:/vdactrk_hc40_c1"
mode="$1"
if [ "$mode" = "gfwd" ]; then
  "$PY" "$B6/b6_forward.py" navtest20 --out-dir "$OUT/gfwd" --device cuda
  rc=$?
  if [ $rc -eq 0 ]; then "$PY" "$B6/b6_gate_fwd.py" "$OUT/gfwd"; rc=$?; fi
  echo "rc=$rc" > "$OUT/gfwd/DONE_gfwd"
elif [ "$mode" = "hc40" ]; then
  "$PY" "$B6/b6_forward.py" hc40 --out-dir "$OUT" --device cuda
  rc=$?
  if [ $rc -eq 0 ]; then "$PY" "$B6/b6_forward.py" assemble --out-dir "$OUT"; rc=$?; fi
  echo "rc=$rc" > "$OUT/DONE_chain"
fi
if [ "$mode" = "chain" ]; then
  # G-FWD first; the HC40 forward starts ONLY if G-FWD wrote verdict PASS (G-IN PASS is a prerequisite already recorded in gate_in/g_in.json)
  bash "$B6/run_forward.sh" gfwd
  if grep -q '"verdict": "PASS"' "$OUT/gfwd/g_fwd.json" 2>/dev/null && grep -q '"verdict": "PASS"' "$OUT/gate_in/g_in.json"; then
    bash "$B6/run_forward.sh" hc40; rc=$?
  else
    echo "G-FWD not PASS: HC40 forward NOT started" > "$OUT/DONE_chain"; rc=3
  fi
fi
exit $rc
