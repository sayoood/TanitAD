#!/bin/bash
cd C:/Users/Admin/e3video_work/v3
rm -rf work/smoke_ep60
C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I analysis/memwatch.py work/smoke_peak.json 0.8 -- "C:/Program Files/Git/bin/bash.exe" code/runners/run_dump3.sh C:/Users/Admin/e3video_work/v3/work/smoke_ep60 60 --all-rows --max-windows 2 > work/smoke.log 2>&1
echo "SMOKE_DONE rc=$?" >> work/smoke.log
