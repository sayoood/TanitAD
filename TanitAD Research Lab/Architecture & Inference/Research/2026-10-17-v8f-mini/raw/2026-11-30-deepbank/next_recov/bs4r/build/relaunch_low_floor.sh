#!/bin/bash
# wait for the running rollout (pid 1272, mine) to end, then restart my read driver (24012 / 45376 / 2392, mine) with --start-gib 8.5 --kill-gib 3.5; finished steps are skipped
N=/f/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r; PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
while powershell.exe -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter 'ProcessId=1272' | ? { \$_.CommandLine -match 'bs4_roll.py' }) { exit 0 } else { exit 1 }"; do sleep 10; done
sleep 5
powershell.exe -NoProfile -Command "foreach (\$i in 24012,45376,2392) { \$p=Get-CimInstance Win32_Process -Filter \"ProcessId=\$i\"; if (\$p -and \$p.CommandLine -match 'run_bs4_read') { Stop-Process -Id \$i -Force; \"stopped \$i\" } else { \"\$i gone\" } }"
rm -f $N/run_bs4_read.rc
sed -i 's#run_bs4_read.py < NUL#run_bs4_read.py --start-gib 8.5 --kill-gib 3.5 < NUL#' $N/run_bs4_read.cmd; grep -c "start-gib 8.5 --kill-gib 3.5" $N/run_bs4_read.cmd; file $N/run_bs4_read.cmd
date -u; $PY -I $N/../../kit13/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/run_bs4_read.cmd
for i in $(seq 1 30); do tail -1 $N/run_bs4_read.out | grep -q "BS4_s0 aged" || break; sleep 10; done; sleep 150; tail -4 $N/run_bs4_read.out | cut -c1-230
