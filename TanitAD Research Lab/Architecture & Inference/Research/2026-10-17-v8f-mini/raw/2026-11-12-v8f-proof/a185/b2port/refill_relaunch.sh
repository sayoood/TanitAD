#!/usr/bin/env bash
# refill clips 125..499 (markers b0000..b0004 came from the 25-clip speed test), check all 14,512 sizes on box 2, then relaunch the chain
set -u
cd /f/TanitAD-scratch/v8proof/a185/b2port
for i in 0 1 2 3 4; do [ -f copy_state/b000$i.done ] && grep -q '"n": 25' copy_state/b000$i.done && mv copy_state/b000$i.done copy_state/b000$i.done_test25; done
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; [ -x "$PY" ] || PY=$(sed -n 's/^PY=//p' stage2_copy.sh | head -1 | tr -d '"')
"$PY" -I copy_cache_b2.py --batch-size 100 || { echo "REFILL FAIL"; exit 2; }
o=$(ssh -o BatchMode=yes tanitad-box2 'D:\tanitad\venv\Scripts\python.exe -I D:\tanitad\a185b2\cc_check.py' 2>/dev/null | tr -d '\r'); echo "$o"
echo "$o" | head -1 | grep -q "('10k', 'ok'): 10000}" && ! echo "$o" | head -1 | grep -q missing || { echo "REFILL FAIL sizes"; exit 3; }
ssh -o BatchMode=yes tanitad-box2 'if exist D:\tanitad\a185b2\run_a185b2\STOP.txt ren D:\tanitad\a185b2\run_a185b2\STOP.txt STOP_try1_missing375.txt' 2>/dev/null
echo "REFILL OK $(date -u +%FT%TZ)"
until [ ! -f /c/Users/Admin/box2_ship/BOX2_BUSY.txt ]; do sleep 20; done
mv drive_b2port.out drive_b2port_try2.out; bash code/drive_b2port2.sh > drive_b2port.out 2>&1; tail -2 drive_b2port.out
