#!/bin/bash
# MM 2026-12-03: full HC40 run of diag_velrank.py (DIAGNOSTIC, reported not deciding), behind cgate 6000 MB; then the read.
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:$PATH"
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export VAGT_HC40_MC=F:/vagt_run/hc40_mc/cache PYTHONPATH="F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896;C:/Users/Admin/navsim-crun/nuplan-devkit"
D=E:/Projects/TanitAD-artifacts/vagt/read/diag; O=F:/vagt_run/read/diag_velrank; L=$D/diag_velrank_run.log
PY=C:/Users/Admin/navsim-crun/venv/Scripts/python.exe
echo "[$(date -u +%FT%TZ)] start pid $$" >> $L
while :; do C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py 6000 3600 -- $PY $D/diag_velrank.py bits $O 0/1 >> $L 2>&1; rc=$?; [ $rc -ne 75 ] && break; echo "[$(date -u +%FT%TZ)] cgate wait again" >> $L; done
echo "[$(date -u +%FT%TZ)] bits rc $rc" >> $L
[ $rc -eq 0 ] && $PY $D/diag_velrank.py read $O F:/vagt_run/read/bits_hc40 $D/diag_velrank_read.json >> $L 2>&1
echo "[$(date -u +%FT%TZ)] EVENT diag_velrank done rc $? (bits rc $rc)" | tee -a $L
