#!/bin/bash
# sim_chain.sh ROUND QUALITY: every SimScale picture archive of a round, one after the other, to packed training scenes in sim/keep. Detached, resumable (NAME.done). Fetching runs ahead on its own (AHEAD archives at most, and only while the disk has room), so that the line is used while the planner step waits for the machine.
# Source: the Google Drive copy when the dev box hands it over (drive_relay.sh there, drive_in.sh here; those archives come first, they are a third of the size), or when Thor can read the Drive itself (rclone remote "sim"), else Hugging Face directly. Archives are worked on in any order. Planner step only beside a training of mine with 15 minutes left, or with the machine's lock when my chain is gone.
S=/home/nvidia/hact/sim; H=/home/nvidia/hact; RND=$1; export Q=${2:-95}; cd $S; mkdir -p keep run front; say() { echo "$(date -u +%FT%TZ) $*"; }
exec 8> $S/chain.lock; flock -n 8 || { say "ZZSIM_CHAIN another one runs"; exit 1; }
free() { df --output=avail -BG / | tail -1 | tr -dc 0-9; }
relay() { [ -e drive.beat ] && [ $(( $(date +%s) - $(stat -c %Y drive.beat) )) -lt 300 ]; }
handed() { local n=$1 t=$(date +%s); relay && grep -qx $n drive.list 2>/dev/null && [ ! -e front/$n.no ] || return 1; echo $n > drive.want.tmp; mv drive.want.tmp drive.want
  while ! ready $n; do sleep 5; [ -e front/$n.no ] && break; relay || [ -n "$(find front/$n.tar.d -mmin -3 2>/dev/null)" ] || break; [ $(( $(date +%s) - t )) -lt 5400 ] || break; done; rm -f drive.want; ready $n && { say "ZZSIM_FROM_DRIVE $n $(( $(date +%s) - t )) s"; return 0; }; say "ZZSIM_NOT_HANDED $n"; touch front/$n.no; return 1; }
fetch() { local n=$1 p=$2 h=$3 z=$4 r; [ -s front/$n.json ] && [ -s front/$n.tar ] && return 0; handed $n && return 0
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
need() { local a; for a in "${A[@]}"; do a=${a%% *}; [ -e keep/$a.done ] || ready $a || [ -e front/$a.bad ] || echo $a; done; }
next() { local q=$(need) n=; [ -n "$q" ] || return 1; relay && n=$(grep -xF "$q" drive.list 2>/dev/null | while read -r x; do [ -e front/$x.no ] || { echo $x; break; }; done); echo ${n:-$(head -n 1 <<< "$q")}; }
row() { local a; for a in "${A[@]}"; do [ "${a%% *}" = $1 ] && echo "$a"; done; }
ahead() { local n p h z k w; while n=$(next); do
    w=0; until k=$(waiting); [ $k -lt $AHEAD ] && [ "$(free)" -ge $([ $k = 0 ] && echo 10 || echo 14) ]; do [ $k = 0 ] && [ $w = 0 ] && { say "ZZSIM_WAIT disk $(free) GB"; w=1; }; sleep 20; done
    n=$(next) || break; read -r n p h z <<< "$(row $n)"
    for k in 1 2 3; do fetch $n $p $h $z && break; say "ZZSIM_AGAIN $n fetch $k: $(tail -n 1 run/$n.cut.out | cut -c1-160)"; sleep $((k*120)); done; ready $n || touch front/$n.bad; done; }
rm -f front/*.bad front/*.no front/*.d drive.want; ahead 8>&- & F=$!; trap 'kill $F 2>/dev/null; pkill -P $F 2>/dev/null' EXIT; seen=" "
while :; do n=; left=0; for a in "${A[@]}"; do x=${a%% *}; [ -e keep/$x.done ] || [[ $seen = *" $x "* ]] && continue; left=1; { ready $x || [ -e front/$x.bad ]; } && { n=$x; break; }; done
  [ $left = 0 ] && break; [ -n "$n" ] || { kill -0 $F 2>/dev/null || { ls front/*.json > /dev/null 2>&1 || { say "ZZSIM_FAIL fetching has ended with archives missing"; say ZZSIM_CHAIN_STOPPED; exit 1; }; }; sleep 5; continue; }
  seen="$seen$n "; if ready $n && work $n; then bad=0; else say "ZZSIM_FAIL $n$([ -e front/$n.bad ] && echo ' fetch')"; touch front/$n.bad; rm -f front/$n.tar front/$n.json; bad=$((bad+1)); [ $bad -ge 3 ] && { say ZZSIM_CHAIN_STOPPED; exit 1; }; fi
done; say "ZZSIM_CHAIN_DONE $(ls keep/pdm${RND}_*.done | wc -l) of ${#A[@]}"
