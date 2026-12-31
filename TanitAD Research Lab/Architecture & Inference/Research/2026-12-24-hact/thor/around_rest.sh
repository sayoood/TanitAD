#!/bin/bash
# around_rest.sh: the main download (open_chain2.sh) ends as soon as the 417 recordings of the NEW moments are found, so archives at the end of the list may never be read; the six-camera arm needs the side and rear pictures of all recordings of its packs.
# Since 2026-12-29 it also stops waiting as soon as every archive of the list has its side pictures, whoever read them (the main download goes on for the new moments alone).
# Waits until the main download has fetched its last archive (front/ALL) and around_back.sh has ended, then fetches every archive of the list that has no around/NAME.json, side and rear pictures only. Resumable. Ends with ZZREST_DONE, or ZZREST_FAIL when an archive is still missing.
. /home/nvidia/hact/env.sh; O=$H/open; export NTR; URL=https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main; cd $O && mkdir -p around back || exit 1; say() { echo "$(date -u +%FT%TZ) $*"; }; free() { df --output=avail -BG /home | tail -n 1 | tr -dc 0-9; }
exec 8> back/rest.lock; flock -w 180 8 || { say "ZZREST_FAIL another one runs"; exit 1; }; [ -s $H/GO_SIXCAM_20261228.txt ] || { say ZZREST_NO_GO; exit 2; }; echo '{}' > back/none.json; FLOOR=${FLOOR:-12}
mapfile -t A < <(python3 -c "import json; [print(*x) for x in json.load(open('open_list.json'))]"); lack() { local a n; for a in "${A[@]}"; do n=${a%% *}; [ -s around/$n.json ] || echo "$a"; done; }
[ "${DRY:-0}" = 1 ] && { say "DRY: ${#A[@]} archives, $(lack | wc -l) without side pictures now, first $(lack | head -n 1 | cut -d' ' -f1)"; exit 0; }; say "ZZREST_START waits for the two downloads"
ended() { [ -e front/ALL ] || grep -q "ZZOPEN_DONE" chain.out || ! pgrep -f "^bash $O/open_chain2.sh" > /dev/null; }; until { ended && { grep -q ZZBACK_DONE around_back.out || ! pgrep -f "bash .*around_back.sh" > /dev/null; }; } || [ "$(lack | wc -l)" = 0 ]; do sleep ${NAP:-60}; done
say "ZZREST_BEGINS $(lack | wc -l) archives without side pictures"
for r in 1 2 3; do mapfile -t L < <(lack); [ ${#L[@]} = 0 ] && break
  for a in "${L[@]}"; do read -r n p h z <<< "$a"; w=0; until [ "$(free)" -ge $FLOOR ]; do [ $w = 0 ] && say "ZZREST_WAIT disk $(free) GB"; w=1; sleep 60; done
    nice -n 6 $PY -u open_cut2.py $URL/$p $h $z back $n back/none.json --jobs 8 --around around.json --around-dir around > back/$n.out 2>&1 8>&-; rm -f back/$n.tar back/$n.json back/$n.tar.part
    [ -s around/$n.json ] && say "$(grep ZZOPEN_AROUND back/$n.out | tail -n 1), free $(free) GB" || { say "ZZREST_AGAIN $n round $r: $(tail -n 1 back/$n.out | cut -c1-160)"; sleep $((r*60)); }; done; done
m=$(lack | wc -l); [ $m = 0 ] && say "ZZREST_DONE ${#A[@]} archives, all with side pictures" || { say "ZZREST_FAIL $m archives without side pictures: $(lack | cut -d' ' -f1 | tr '\n' ' ' | cut -c1-300)"; exit 1; }
