#!/bin/bash
# sim_chain.sh ROUND QUALITY: every SimScale picture archive of a round, one after the other, to packed training scenes in sim/keep. Detached, resumable (NAME.done). Fetching runs ahead on its own (AHEAD archives at most, and only while the disk has room), so that the line is used while the planner step waits for the machine.
# Source: the Google Drive copy when Thor can read it (rclone remote "sim", the archive's .json there), else Hugging Face directly. Planner step only beside a training of mine with 15 minutes left, or with the machine's lock when my chain is gone.
S=/home/nvidia/hact/sim; H=/home/nvidia/hact; RND=$1; export Q=${2:-95}; cd $S; mkdir -p keep run front; say() { echo "$(date -u +%FT%TZ) $*"; }
exec 8> $S/chain.lock; flock -n 8 || { say "ZZSIM_CHAIN another one runs"; exit 1; }
free() { df --output=avail -BG / | tail -1 | tr -dc 0-9; }
fetch() { local n=$1 p=$2 h=$3 z=$4 r; [ -s front/$n.json ] && [ -s front/$n.tar ] && return 0
  if [ -x $S/rclone ] && [ -s $S/rclone.conf ] && $S/rclone --config $S/rclone.conf copyto sim:front/$n.json front/$n.json.d 2>/dev/null; then
    $S/rclone --config $S/rclone.conf copyto sim:front/$n.tar front/$n.tar.d --multi-thread-streams 4 && r=$(python3 -c "import json;print(json.load(open('front/$n.json.d'))['sha256'])") && [ "$(sha256sum front/$n.tar.d | cut -c1-64)" = "$r" ] && mv front/$n.tar.d front/$n.tar && mv front/$n.json.d front/$n.json && { say "ZZSIM_FROM_DRIVE $n"; return 0; }; rm -f front/$n.tar.d front/$n.json.d; fi
  nice -n 5 python3 sim_cut.py https://huggingface.co/datasets/OpenDriveLab/SimScale/resolve/main/$p $h $z front $n --jobs 8 > run/$n.cut.out 2>&1; }
gpu_ok() { local p a s; [ -e $H/YIELD_SIM ] && return 1; pgrep -f "^bash /home/nvidia/hact/chain_h2i.sh" > /dev/null || return 0
  a=$(pgrep -af "hact2_train.py.* --out $H/runs2/[A-Za-z0-9]+( |$)" | grep -oE "runs2/[A-Za-z0-9]+" | head -n 1); [ -n "$a" ] && [ -s $H/$a/metrics.jsonl ] || return 1
  [ $(( $(date +%s) - $(stat -c %Y $H/$a/metrics.jsonl) )) -lt 900 ] || return 1; s=$(tail -n 1 $H/$a/metrics.jsonl | sed -E 's/.*"step": ([0-9]+).*/\1/'); [ "$s" -ge 50 ] && [ "$s" -le $((5186 - 200)) ]; }
work() { local n=$1 o=$S/run/$1 t0=$(date +%s); mkdir -p $o
  nice -n 10 bash sim_prep.sh $n $o || return 1; local t1=$(date +%s)
  until gpu_ok; do sleep 30; done; local t2=$(date +%s); nice -n 5 bash sim_fan.sh $o 3 || return 1; local t3=$(date +%s)
  nice -n 10 bash sim_keep.sh $n $o $S/keep clean || return 1; touch keep/$n.done; rm -f front/$n.json; say "ZZSIM_ARCHIVE $n prep $((t1-t0)) s, waited $((t2-t1)) s, planner $((t3-t2)) s, kept $(( $(date +%s)-t3 )) s; done $(ls keep/*.done | wc -l), free $(free) GB"; }
mapfile -t A < <(python3 -c "import json; [print(*x) for x in json.load(open('sim_list.json')) if x[0].startswith('pdm$RND') and not x[0].endswith('meta')]"); say "ZZSIM_CHAIN start, ${#A[@]} archives"; bad=0; AHEAD=${AHEAD:-5}
ready() { [ -s front/$1.json ] && [ -s front/$1.tar ]; }
waiting() { ls front/*.json 2>/dev/null | wc -l; }
ahead() { local a n p h z k w; for a in "${A[@]}"; do read -r n p h z <<< "$a"; [ -e keep/$n.done ] && continue; ready $n && continue
    w=0; until k=$(waiting); [ $k -lt $AHEAD ] && [ "$(free)" -ge $([ $k = 0 ] && echo 16 || echo 26) ]; do [ $k = 0 ] && [ $w = 0 ] && { say "ZZSIM_WAIT disk $(free) GB"; w=1; }; sleep 20; done
    for k in 1 2 3; do fetch $n $p $h $z && break; say "ZZSIM_AGAIN $n fetch $k: $(tail -n 1 run/$n.cut.out | cut -c1-160)"; sleep $((k*120)); done; ready $n || touch front/$n.bad; done; }
rm -f front/*.bad; ahead 8>&- & F=$!; trap 'kill $F 2>/dev/null; pkill -P $F 2>/dev/null' EXIT
for a in "${A[@]}"; do read -r n p h z <<< "$a"; [ -e keep/$n.done ] && continue
  until ready $n || [ -e front/$n.bad ]; do kill -0 $F 2>/dev/null || ready $n || { say "ZZSIM_FAIL fetching has ended without $n"; say ZZSIM_CHAIN_STOPPED; exit 1; }; sleep 5; done
  if ready $n && work $n; then bad=0; else say "ZZSIM_FAIL $n$([ -e front/$n.bad ] && echo ' fetch')"; bad=$((bad+1)); [ $bad -ge 3 ] && { say ZZSIM_CHAIN_STOPPED; exit 1; }; fi
done; say "ZZSIM_CHAIN_DONE $(ls keep/pdm${RND}_*.done | wc -l) of ${#A[@]}"
