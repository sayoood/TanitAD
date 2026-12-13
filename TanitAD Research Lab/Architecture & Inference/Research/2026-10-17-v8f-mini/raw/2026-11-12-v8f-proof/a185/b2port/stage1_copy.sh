#!/bin/bash
# stage1_copy.sh -- DEV BOX: the part of the copy that fits without any deletion: inputs/code/tree (2.5 GB) then ~13 GB of clips. Holds the dev-box busy lock.
M=/c/Users/Admin/box2_ship/BOX2_BUSY.txt; D=/f/TanitAD-scratch/v8proof/a185/b2port; PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
( set -C; echo "v8proof fork card ADD185 AM2: copy to box 2 since $(ts) (stage1_copy.sh)" > $M ) 2>/dev/null || { echo "ZZSTAGE1 busy-held $(cat $M)"; exit 1; }
trap 'rm -f /c/Users/Admin/box2_ship/BOX2_BUSY.txt' EXIT
cd $D/code && $PY -I ship_b2.py; rc=$?; echo "$(ts) ship rc $rc"; [ $rc = 0 ] || { echo "ZZSTAGE1 FAIL ship"; exit 2; }
cd $D && $PY -I copy_cache_b2.py --batch-size 100 --max-bytes 13000000000; rc=$?; echo "$(ts) copy rc $rc"; [ $rc = 0 ] || { echo "ZZSTAGE1 FAIL copy"; exit 3; }
echo "ZZSTAGE1 DONE $(ts)"
