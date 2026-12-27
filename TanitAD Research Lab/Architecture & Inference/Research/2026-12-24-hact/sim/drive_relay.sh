#!/bin/bash
# drive_relay.sh [FOLDER] [COMMAND]: runs on the dev box, whose Google Drive is mounted: hands the archives that the Colab notebook has put there over to Thor, one at a time and only when Thor's chain asks. Reads only, keeps nothing. The Drive client caches what is read on C:, so it starts an archive only with 6 GB free there and stops one under 3 GB; Thor then takes that archive from Hugging Face. Ends with the chain.
G=${1:-/g/Meine Ablage/TanitAD_SimScale/front}; T=${2:-ssh -o ConnectTimeout=20 -o ServerAliveInterval=15 tanitad-thor bash /home/nvidia/hact/sim/drive_in.sh}; END=${3:-ssh -o ConnectTimeout=20 tanitad-thor grep -E ZZSIM_CHAIN_DONE.*of.66 /home/nvidia/hact/sim/chain0.out}; P=${4:-40}
say() { echo "$(date -u +%FT%TZ) $*"; }; room() { df -m /c | tail -n 1 | awk '{print $4}'; }; say ZZRELAY_START; old=
while :; do
  L=$(cd "$G" 2>/dev/null && for j in pdm*.json; do n=${j%.json}; [ -s "$n.tar" ] && echo $n; done | tr '\n' ' '); [ "$L" = "$old" ] || { say "ZZRELAY_HAS $(wc -w <<< "$L") archives"; old=$L; }
  [ "$(room)" -ge ${MIN:-6000} ] && S=$L || { S=; [ -n "$L" ] && say "ZZRELAY_WAIT C: has $(room) MB"; }
  n=$($T beat $S < /dev/null 2>/dev/null)
  if [[ "$n" =~ ^pdm[01]_[0-9]+$ ]] && [[ " $S " = *" $n "* ]]; then t=$(date +%s)
    ( cat "$G/$n.tar" | $T tar $n ) & k=$!; stop=; while kill -0 $k 2>/dev/null; do sleep 5; $T beat $S < /dev/null > /dev/null 2>&1; [ "$(room)" -ge ${LOW:-3000} ] || { stop=1; for c in $(ps -ef | awk -v p=$k '$3==p{print $2}') $k; do kill $c 2>/dev/null; done; say "ZZRELAY_STOP $n: C: has $(room) MB"; break; }; done; wait $k 2>/dev/null
    r=; [ -z "$stop" ] && r=$(cat "$G/$n.json" | $T json $n); [ "$r" = TAKEN ] && say "ZZRELAY_GAVE $n $(( $(date +%s) - t )) s, C: $(room) MB" || { $T no $n < /dev/null; say "ZZRELAY_FAILED $n ${r:-stopped}"; }
  else $END < /dev/null > /dev/null 2>&1 && { say ZZRELAY_END; exit 0; }; sleep $P; fi
done
