#!/bin/bash
# MM 2026-12-03: CTRL-PASS determinism diagnostic, AFTER pos3d_poison (one GPU job at a time): asrun (as ctrl_pass_real ran), then det
# (CUBLAS_WORKSPACE_CONFIG=:4096:8 + deterministic algorithms).  Each behind cgate 11000 MB + the dev-box GPU lock (taken inside the script).
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:$PATH"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 REFE_BACKBONE_ROOT=E:/Projects/TanitAD/data/backbones
unset CUBLAS_WORKSPACE_CONFIG
D=E:/Projects/TanitAD-artifacts/level2/diag_route; L=$D/ctrl_pass_diag_run.log
PY=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
CG=E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py
echo "[$(date -u +%FT%TZ)] start pid $$; waiting for pos3d_poison" >> $L
until grep -q 'EVENT pos3d_poison done' $D/pos3d_poison_run.log 2>/dev/null; do sleep 60; done
for mode in asrun det; do
  while :; do
    if [ $mode = det ]; then
      CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -I $CG 11000 3600 -- $PY -I $D/ctrl_pass_diag.py --mode det --out $D/CTRL_PASS_DIAG_det.json >> $L 2>&1; rc=$?
    else
      $PY -I $CG 11000 3600 -- $PY -I $D/ctrl_pass_diag.py --mode asrun --out $D/CTRL_PASS_DIAG_asrun.json >> $L 2>&1; rc=$?
    fi
    [ $rc -ne 75 ] && break; echo "[$(date -u +%FT%TZ)] cgate wait again ($mode)" >> $L
  done
  echo "[$(date -u +%FT%TZ)] $mode rc $rc" >> $L
done
echo "[$(date -u +%FT%TZ)] EVENT ctrl_pass_diag done" | tee -a $L
