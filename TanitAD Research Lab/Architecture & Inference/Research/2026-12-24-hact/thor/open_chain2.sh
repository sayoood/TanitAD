#!/bin/bash
# open_chain2.sh: open_chain.sh with its three kinds of work side by side: fetching (network), preparing (CPU) and the planner step (GPU). The raw pictures of an archive go as soon as it is prepared, so the disk holds
# more archives while a training has the GPU. The planner step goes in batches: at once when the machine's lock is free, else, when enough is prepared or the disk is full, it leaves the file WANT_OPEN and waits for the lock;
# chain_own2.sh then pauses its training (own yield file, exact restart) until WANT_OPEN is gone. The condition of the PI's go, the fetching, the preparing, the planner step and the keeping are those of open_chain.sh.
# Detached, resumable: run/NAME/PREPPED, keep/NAME.done, keep/NAME.empty. OC_*, LOCKT, TEST=1 are for the rehearsal only.
. /home/nvidia/hact/env.sh; O=${WORK_DIR:-$H/open}; S=$H/open; export NTR Q=95; URL=${URL:-https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main}; WO=${WO:-$H/WANT_OPEN}; OC_FF=${OC_FF:-13}; OC_FP=${OC_FP:-9}; OC_MIN=${OC_MIN:-4000}; LOCKT=${LOCKT:-$LOCKF}
OC_CUT=${OC_CUT:-"$PY $S/open_cut.py"}; OC_SAMPLE=${OC_SAMPLE:-"$PY $S/open_sample.py"}; OC_PREP=${OC_PREP:-"bash $S/open_prep.sh"}; OC_FAN=${OC_FAN:-"bash $S/open_fan.sh"}; OC_KEEPER=${OC_KEEPER:-"bash $H/sim/sim_keep.sh"}; OC_NAP=${OC_NAP:-20}
cd $O && mkdir -p keep run front || exit 1; say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZOPEN_FAIL $*"; exit 1; }
exec 8> $O/chain.lock; flock -n 8 || die "another one runs"; free() { df --output=avail -BG /home | tail -n 1 | tr -dc 0-9; }; PICK=${PICK:-$S/pick.json}; WANT=${WANT:-$S/want.json}
if [ "${TEST:-0}" != 1 ]; then [ -s $H/GO_OPENSCENE_20261227.txt ] || die "no go"; r=$(grep -E "ZZTHINREAD|ZZTHIN_FAIL" $H/chain_thin.out | tail -n 1)
  case "$r" in *"ZZTHINREAD MOMENTS COUNT |"*) ;; *) say "ZZOPEN_NOT_STARTED $r"; exit 0;; esac
  python3 -c 'import json, sys; m = json.load(open(sys.argv[1]))["d|all|MOMENTS full3 - Sa0"]["PDMS"]; sys.exit(not (m[0] >= .4 and m[1] > 0))' $H/work2/READ_THIN.json || die "the test's numbers do not reach the mark"
  grep -q "ZZOPEN_TRIAL OK" $S/trial.out || die "STOPPED the trial of the planner step"; say "ZZOPEN_START2 $r"; fi
mapfile -t A < <(python3 -c "import json,sys; [print(*x) for x in json.load(open(sys.argv[1]))]" ${LIST:-$S/open_list.json})
ready() { [ -s front/$1.json ] && [ -s front/$1.tar ]; }; past() { [ -e keep/$1.done ] || [ -e keep/$1.empty ] || [ -e run/$1.bad ]; }; prepped() { [ -s run/$1/PREPPED ]; }
found() { python3 - "$WANT" $1 found.json <<'PY'
import json, os, sys
w, j, f = set(json.load(open(sys.argv[1]))), json.load(open(sys.argv[2])), sys.argv[3]; g = json.load(open(f)) if os.path.exists(f) else {}
g.update({r: j["name"] for r in j["recordings"] if r in w}); json.dump(g, open(f + ".t", "w")); os.replace(f + ".t", f); print("ZZOPEN_FOUND %d of %d recordings" % (len(g), len(w))); sys.exit(len(g) < len(w))
PY
}
room() { local w=0; until [ "$(free)" -ge $1 ]; do [ $w = 0 ] && say "ZZOPEN_WAIT disk $(free) GB, $2"; w=1; touch run/FULL.$2; sleep $OC_NAP; done; rm -f run/FULL.$2; }      # FULL.* tells the planner line that the others wait for it
ahead() { local a n p h z k; for a in "${A[@]}"; do read -r n p h z <<< "$a"; past $n || prepped $n && continue; ready $n || { room $OC_FF fetch
    for k in 1 2 3 4 5 6; do nice -n 5 $OC_CUT $URL/$p $h $z front $n $WANT --jobs 8 > run/$n.cut.out 2>&1 && break; say "ZZOPEN_AGAIN $n $k: $(tail -n 1 run/$n.cut.out | cut -c1-160)"; [ "${TEST:-0}" = 1 ] && break; sleep $((k*120)); done; }
    ready $n || { touch front/$n.bad; continue; }; say "$(tail -n 1 run/$n.cut.out)"; found front/$n.json > run/found.out && { tail -n 1 run/found.out; touch front/ALL; return; }; done; touch front/ALL; }
prepare() { local a n o t0 c bad=0; for a in "${A[@]}"; do n=${a%% *}; past $n || prepped $n && continue
    until ready $n || [ -e front/$n.bad ] || [ -e front/ALL ] || ! kill -0 $F 2>/dev/null; do sleep 5; done; ready $n || { [ -e front/$n.bad ] && { say "ZZOPEN_FAIL $n was not fetched"; continue; }; ready $n || { [ -e front/ALL ] && continue; say "ZZOPEN_FAIL STOPPED the fetching ended"; break; }; }
    room $OC_FP prepare; o=$O/run/$n; t0=$(date +%s); mkdir -p $o/data/openscene $o/log
    if $OC_SAMPLE front/$n.tar $PICK $o/data/openscene > $o/log/logs.out 2>&1; then c=$(python3 -c "import json; print(json.load(open('$o/data/openscene/sample.json'))['count'])"); [ "$c" = 0 ] && { touch keep/$n.empty; rm -f front/$n.tar front/$n.json; say "ZZOPEN_NONE $n"; continue; }
      if FRONT=$O/front/$n.tar nice -n 10 $OC_PREP $n $o; then echo $c > $o/PREPPED; rm -f front/$n.tar front/$n.json; bad=0; say "ZZOPEN_PREPPED $n $c moments in $(( $(date +%s)-t0 )) s, free $(free) GB"; continue; fi; fi
    tail -n 2 $o/log/logs.out; touch run/$n.bad; mv front/$n.tar front/$n.tar.bad; bad=$((bad+1)); say "ZZOPEN_FAIL $n preparing"; [ $bad -ge 3 ] && { say "ZZOPEN_FAIL STOPPED three in a row"; break; }; done; touch run/PREP_END; }
rm -f front/*.bad front/ALL run/FULL.* run/PREP_END "$WO"; ahead 8>&- & F=$!; prepare 8>&- & P=$!; trap 'rm -f "$WO"; kill $F $P 2>/dev/null; pkill -P $F 2>/dev/null; pkill -P $P 2>/dev/null' EXIT; bad=0
batch() { B=(); M=0; local a n; for a in "${A[@]}"; do n=${a%% *}; past $n || { prepped $n && { B+=($n); M=$((M+$(cat run/$n/PREPPED))); }; }; done; }
kept() { local n=$1 t=$(date +%s); if nice -n 10 $OC_KEEPER $n $O/run/$n $O/keep clean 8>&-; then touch keep/$n.done; say "ZZOPEN_ARCHIVE $n $(cat run/$n/PREPPED) moments; planner $2 s, kept $(( $(date +%s)-t )) s; done $(ls keep/*.done | wc -l), free $(free) GB"; else touch run/$n.bad; say "ZZOPEN_FAIL $n keeping"; fi; }
while :; do batch; e=0; { [ -e run/PREP_END ] || ! kill -0 $P 2>/dev/null; } && e=1; [ $e = 1 ] && { batch; [ ${#B[@]} = 0 ] && break; }; [ ${#B[@]} = 0 ] && { sleep $OC_NAP; continue; }
  if ! flock -n $LOCKT true; then full=0; ls run/FULL.* > /dev/null 2>&1 && ! compgen -G "front/*.tar" > /dev/null && full=1; [ -e run/FULL.prepare ] && full=1; [ $M -ge $OC_MIN ] || [ $full = 1 ] || [ $e = 1 ] || { sleep $OC_NAP; continue; }; [ -e "$WO" ] || say "ZZOPEN_ASKS for the GPU: ${#B[@]} archives, $M moments"; fi
  echo "$$ $M" > "$WO"; K=""
  for n in "${B[@]}"; do t=$(date +%s); if nice -n 5 $OC_FAN $O/run/$n 3 8>&-; then bad=0; [ -n "$K" ] && wait $K; kept $n $(( $(date +%s)-t )) & K=$!; else touch run/$n.bad; bad=$((bad+1)); say "ZZOPEN_FAIL $n planner"; [ $bad -ge 3 ] && die STOPPED; fi; done
  rm -f "$WO"; [ -n "$K" ] && wait $K; say "ZZOPEN_BATCH_END ${#B[@]} archives, $M moments"; done
[ "${TEST:-0}" = 1 ] && { say ZZOPEN_TEST_END; exit 0; }; say "ZZOPEN_DONE $(ls keep/*.done 2>/dev/null | wc -l) archives with chosen moments, $(ls keep/*.empty 2>/dev/null | wc -l) without, $(ls run/*.bad front/*.bad 2>/dev/null | wc -l) missing"
