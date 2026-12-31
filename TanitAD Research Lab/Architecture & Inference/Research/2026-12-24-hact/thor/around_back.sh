#!/bin/bash
# around_back.sh: the archives that went through before the download kept six cameras (cam_000 to cam_029), fetched once more for the side and rear pictures only. One at a time, only while the disk has room (more than the main download asks for). Resumable: around/NAME.json.
. /home/nvidia/hact/env.sh; O=$H/open; export NTR; URL=https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main; cd $O && mkdir -p around back || exit 1; say() { echo "$(date -u +%FT%TZ) $*"; }; free() { df --output=avail -BG /home | tail -n 1 | tr -dc 0-9; }
exec 8> back/lock; flock -n 8 || { say "ZZBACK_FAIL another one runs"; exit 1; }; [ -s $H/GO_SIXCAM_20261228.txt ] || { say ZZBACK_NO_GO; exit 2; }; echo '{}' > back/none.json; FLOOR=${FLOOR:-15}; say "ZZBACK_START"
mapfile -t A < <(python3 -c "import json; [print(*x) for x in json.load(open('open_list.json'))]")
for a in "${A[@]}"; do read -r n p h z <<< "$a"; [ -s around/$n.json ] && continue; [[ ${n#cam_} > 029 ]] && break
  w=0; until [ "$(free)" -ge $FLOOR ]; do [ $w = 0 ] && say "ZZBACK_WAIT disk $(free) GB"; w=1; sleep 60; done
  for k in 1 2 3 4; do nice -n 6 $PY -u open_cut2.py $URL/$p $h $z back $n back/none.json --jobs 8 --around around.json --around-dir around > back/$n.out 2>&1 8>&- && break; say "ZZBACK_AGAIN $n $k: $(tail -n 1 back/$n.out | cut -c1-160)"; sleep $((k*120)); done
  rm -f back/$n.tar back/$n.json; [ -s around/$n.json ] && say "$(grep ZZOPEN_AROUND back/$n.out | tail -n 1), $(grep -oE 'in [0-9]+ s' back/$n.out | tail -n 1), free $(free) GB" || say "ZZBACK_FAIL $n"; done
say "ZZBACK_DONE $(ls around/*.json | wc -l) archives with side and rear pictures"
