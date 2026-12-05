#!/bin/bash
# MM 2026-12-03: the pre-registered pos3d cache-poisoning test (replaces route_probe v4, whose R7 rung never runs autocast in-process and so cannot discriminate).
# Behind cgate 11000 MB (one C1 instance on cuda held ~8.1 GB commit in l2_repro; + the v8proof chain's shard-shed line 1.5 GiB + 1 GB margin) + the dev-box GPU lock (taken inside the script).
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:$PATH"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 REFE_BACKBONE_ROOT=E:/Projects/TanitAD/data/backbones
D=E:/Projects/TanitAD-artifacts/level2/diag_route; L=$D/pos3d_poison_run.log
PY=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
echo "[$(date -u +%FT%TZ)] start pid $$" >> $L
while :; do $PY -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py 11000 3600 -- $PY -I $D/pos3d_poison.py --out $D/POS3D_POISON.json >> $L 2>&1; rc=$?; [ $rc -ne 75 ] && break; echo "[$(date -u +%FT%TZ)] cgate wait again" >> $L; done
echo "[$(date -u +%FT%TZ)] EVENT pos3d_poison done rc $rc" | tee -a $L
