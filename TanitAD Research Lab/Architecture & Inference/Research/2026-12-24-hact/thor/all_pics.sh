#!/bin/bash
# all_pics.sh: once the plans of all new moments are made and the joined run is trained (its readings do not use them), the stored numbers of pack x (work2/px/cells.npy, 17.6 GB, re-creatable in an hour) go,
# and all pictures of the new moments come back to the Thor for the training; checked by sha256; ends with open/keep/PICS_ALL.ok
T=tanitad-thor; say() { echo "$(date -u +%FT%TZ) $*"; }; far() { timeout ${TL:-60} ssh -o ConnectTimeout=20 $T "$1" </dev/null; }
until far 'cd /home/nvidia/hact; grep -q "ZZEVERY_TRAINED\|ZZEVERY_FAIL\|ZZEVERY_DONE" chain_every.out && grep -q ZZNEWPLANS_GPU_DONE open/new_plans_gpu.out'; do sleep 120; done; say ZZALLPICS_BEGIN
far 'cd /home/nvidia/hact/work2/px; if [ -e cells.npy ]; then ps -eo args | grep -q "[h]act2_gate.py exec.*Uf0" && exit 3; s=$(stat -c %s cells.npy); cp state.json state.stored.json; rm -- /home/nvidia/hact/work2/px/cells.npy && python3 -c "
import json, os; d=json.load(open(\"state.stored.json\")); d[\"only_pictures\"]=True; json.dump(d, open(\"state.json.t\",\"w\")); os.replace(\"state.json.t\",\"state.json\")" && echo "$(date -u +%FT%TZ) /home/nvidia/hact/work2/px/cells.npy $s bytes, own numbers of pack x, re-creatable with hact2_data.py feats --basis p1/basis.npz" >> /home/nvidia/hact/sim/DELETIONS.log; fi; cat state.json; df --output=avail -BG /home | tail -n 1' || { say "ZZALLPICS_FAIL px"; exit 1; }
for k in 0 1 2 3 4 5 6 7; do for q in 1 2 3 4 5 6 7 8 9 10; do bash F:/TanitAD-scratch/mm_1229/home/back_pics.sh $k && break; [ $q = 10 ] && { say "ZZALLPICS_FAIL part $k"; exit 1; }; sleep 300; done; done
n=$(far 'ls /home/nvidia/hact/open/keep/*.pics.bin | wc -l'); [ "$n" = 178 ] && far 'touch /home/nvidia/hact/open/keep/PICS_ALL.ok' && say "ZZALLPICS_END $n" || say "ZZALLPICS_FAIL $n of 178"
