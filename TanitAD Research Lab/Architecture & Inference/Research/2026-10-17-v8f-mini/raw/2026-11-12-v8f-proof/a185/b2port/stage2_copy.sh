#!/bin/bash
# stage2_copy.sh -- DEV BOX: waits for stage 1 to release the busy lock, copies the remaining clips, hardlinks the corpus clips, runs the chain preflight. Launches no training.
M=/c/Users/Admin/box2_ship/BOX2_BUSY.txt; D=/f/TanitAD-scratch/v8proof/a185/b2port; PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
until grep -qE "^ZZSTAGE1" $D/stage1.out; do sleep 10; done
grep -q "^ZZSTAGE1 DONE" $D/stage1.out || { echo "ZZSTAGE2 stage1 not done"; exit 1; }
sleep 3
( set -C; echo "v8proof fork card ADD185 AM2: copy to box 2 since $(ts) (stage2_copy.sh)" > $M ) 2>/dev/null || { echo "ZZSTAGE2 busy-held $(cat $M)"; exit 1; }
trap 'rm -f /c/Users/Admin/box2_ship/BOX2_BUSY.txt' EXIT
cd $D && $PY -I copy_cache_b2.py --batch-size 100; rc=$?; echo "$(ts) copy rc $rc"; [ $rc = 0 ] || { echo "ZZSTAGE2 FAIL copy"; exit 3; }
ssh -o BatchMode=yes -o ServerAliveInterval=30 tanitad-box2 'D:\tanitad\venv\Scripts\python.exe D:\tanitad\a185b2\code\link_corpus_b2.py --md5' < /dev/null; rc=$?; echo "$(ts) link rc $rc"; [ $rc = 0 ] || { echo "ZZSTAGE2 FAIL link"; exit 4; }
ssh -o BatchMode=yes -o ServerAliveInterval=30 tanitad-box2 'D:\tanitad\venv\Scripts\python.exe D:\tanitad\a185b2\code\b2_a185_chain.py --preflight' < /dev/null; rc=$?; echo "$(ts) preflight rc $rc"
echo "ZZSTAGE2 DONE $(ts) preflight rc $rc"
