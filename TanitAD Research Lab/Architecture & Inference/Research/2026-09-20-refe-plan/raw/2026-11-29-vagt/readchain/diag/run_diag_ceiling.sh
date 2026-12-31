#!/bin/bash
# MM 2026-12-03: navtest oracle-ceiling diagnostic (label-side arms only), AFTER diag_velrank (one NAVSIM process at a time), behind cgate 4000 MB (MM 07:20Z: ~0.7-1 GB CPU job, run BEFORE the v8proof gap so it cannot take the gap from the Level 2 controls).
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:$PATH"
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export VAGT_HC40_MC=F:/vagt_run/hc40_mc/cache PYTHONPATH="F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896;C:/Users/Admin/navsim-crun/nuplan-devkit"
D=E:/Projects/TanitAD-artifacts/vagt/read/diag; O=F:/vagt_run/read/diag_ceiling_nt; L=$D/diag_ceiling_run.log
PY=C:/Users/Admin/navsim-crun/venv/Scripts/python.exe
echo "[$(date -u +%FT%TZ)] start pid $$; waiting for diag_velrank" >> $L
until grep -q 'EVENT diag_velrank done' $D/diag_velrank_run.log 2>/dev/null; do sleep 60; done
while :; do C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py 4000 3600 -- $PY $D/diag_ceiling_nt.py bits $O 0/1 >> $L 2>&1; rc=$?; [ $rc -ne 75 ] && break; echo "[$(date -u +%FT%TZ)] cgate wait again" >> $L; done
echo "[$(date -u +%FT%TZ)] bits rc $rc" >> $L
[ $rc -eq 0 ] && $PY $D/diag_ceiling_nt.py read $O $D/diag_ceiling_nt_read.json >> $L 2>&1
echo "[$(date -u +%FT%TZ)] EVENT diag_ceiling done rc $? (bits rc $rc)" | tee -a $L
