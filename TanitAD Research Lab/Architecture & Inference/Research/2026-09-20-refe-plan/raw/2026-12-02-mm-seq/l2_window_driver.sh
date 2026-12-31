#!/bin/bash
# MM 2026-12-03 ~13:05Z. Level 2 training window (controls PASSED under Amendment 3 at 12:40Z; setting b; landed 4b4b952a).
# Waits for the window grant: mm/seq/V8PROOF_TRAIN_WINDOW_OK (written by the v8proof fork) OR mm/seq/L2_WINDOW_GO (the MM's own go).
# Then: chain B (run_l2_train.cmd: START gate -> mint s0red/s1 (CPU, memgate 8,800) -> train s0red, s1 (GPU, memgate ~11,770) -> OOF -> CV select).
# After chain B ends: the two attribution diagnostics that did not fit the gap (pos3d_poison, ctrl_pass det; each cgate 11000; reported, decide nothing).
# Then touches mm/seq/L2_WINDOW_DONE.  The navtest read (level2/navtest) is NOT launched here: the MM launches it only if cv_select_s0 is eligible.
# Log: mm/seq/l2_window_driver.log (UTC).
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 REFE_BACKBONE_ROOT=E:/Projects/TanitAD/data/backbones
unset CUBLAS_WORKSPACE_CONFIG
SEQ=/e/Projects/TanitAD-artifacts/mm/seq; LOG=$SEQ/l2_window_driver.log
DG=E:/Projects/TanitAD-artifacts/level2/diag_route
PY=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe; CG=E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py
M=/f/l2_run/markers
say() { echo "[$(date -u +%FT%TZ)] WIN $*" >> $LOG; }
launch() { CMDFILE="$1" powershell -NoProfile -Command - < /e/Projects/TanitAD-artifacts/ttcveto/hist/launch_chain.ps1.txt 2>&1 | tr -d '\r'; }
say "start pid $$; waiting for $SEQ/V8PROOF_TRAIN_WINDOW_OK or $SEQ/L2_WINDOW_GO"
n=0
until [ -f $SEQ/V8PROOF_TRAIN_WINDOW_OK ] || [ -f $SEQ/L2_WINDOW_GO ]; do n=$((n+1)); [ $((n % 30)) -eq 0 ] && say "waiting for the window"; sleep 60; done
say "WINDOW OPEN ($(ls $SEQ | grep -E '^(V8PROOF_TRAIN_WINDOW_OK|L2_WINDOW_GO)$' | tr '\n' ' '))"
for f in PASS_CTRL.DONE REPRO.DONE; do [ -f $M/$f ] || { say "$f missing: STOP (MM)"; exit 2; }; done
[ -f $M/CHAIN.DONE ] || [ -f $M/CHAIN.FAILED ] && { say "chain B already ended earlier: STOP (MM)"; exit 2; }
say "chain B (l2_train): $(launch 'E:\Projects\TanitAD-artifacts\level2\chain\run_l2_train.cmd')"
sleep 120
n=0
until [ -f $M/CHAIN.DONE ] || [ -f $M/CHAIN.FAILED ]; do
  n=$((n+1)); [ $((n % 30)) -eq 0 ] && say "chain B: $(tail -1 /f/l2_run/CHAIN.log 2>/dev/null | cut -c1-160)"
  sleep 60
done
say "chain B ended: $(ls $M | grep -E '^CHAIN\.(DONE|FAILED)$')"
say "start pos3d_poison"; $PY -I $CG 11000 1800 -- $PY -I $DG/pos3d_poison.py --out $DG/POS3D_POISON.json >> $DG/pos3d_poison_run.log 2>&1; say "pos3d_poison rc $?"
say "start ctrl_pass det"; env CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -I $CG 11000 1800 -- $PY -I $DG/ctrl_pass_diag.py --mode det --out $DG/CTRL_PASS_DIAG_det.json >> $DG/ctrl_pass_diag_run.log 2>&1; say "ctrl_pass det rc $?"
touch $SEQ/L2_WINDOW_DONE && say "L2_WINDOW_DONE touched"
say "EVENT window driver done"
