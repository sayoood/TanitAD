#!/bin/bash
# MM 2026-12-03: route_probe v4 (adds R1_tf32on + R7 = l2repro.score_tokens verbatim) at/after 07:00Z (commit window for TanitADRuled), behind cgate 9000 + the probe's own GPU lock.
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:$PATH"
D=E:/Projects/TanitAD-artifacts/level2/diag_route; L=$D/probe_v4_run.log
until [ "$(date -u +%Y%m%d%H%M)" -ge 202612030700 ]; do sleep 30; done
echo "[$(date -u +%FT%TZ)] start" >> $L
while :; do C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py 9000 3600 -- C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe -I $D/route_probe.py --n 20 --n-spread 24 --out $D/ROUTE_PROBE_v4.json >> $L 2>&1; rc=$?; [ $rc -ne 75 ] && break; echo "[$(date -u +%FT%TZ)] cgate wait again" >> $L; done
echo "[$(date -u +%FT%TZ)] EVENT probe_v4 done rc $rc" | tee -a $L
