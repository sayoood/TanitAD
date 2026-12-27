#!/bin/bash
# open_chain.sh: further recorded moments (pick.json) from the 200 public OpenScene camera archives to packed training scenes in open/keep. Starts only when the night's test says MOMENTS COUNT (the PI's condition of 2026-12-27, GO_OPENSCENE_20261227.txt); any other outcome ends it without a download.
# Detached, resumable (keep/NAME.done, or .empty when an archive holds none of the chosen recordings). Fetching runs ahead while the disk has room. LIST, URL and TEST=1 (no condition, no planner step) are for the rehearsal only.
. /home/nvidia/hact/env.sh; O=${WORK_DIR:-$H/open}; S=$H/open; export NTR Q=95; URL=${URL:-https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main}; mkdir -p $O && cd $O && mkdir -p keep run front; say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZOPEN_FAIL $*"; exit 1; }
exec 8> $O/chain.lock; flock -n 8 || die "another one runs"; free() { df --output=avail -BG /home | tail -n 1 | tr -dc 0-9; }; PICK=${PICK:-$S/pick.json}; WANT=${WANT:-$S/want.json}
TOUT=${TOUT:-$H/chain_thin.out}; TJ=${TJ:-$H/work2/READ_THIN.json}
if [ "${TEST:-0}" != 1 ]; then [ -s $H/GO_OPENSCENE_20261227.txt ] || die "no go"; say "ZZOPEN_ARMED waits for the test"
  until grep -qE "ZZTHINREAD|ZZTHIN_FAIL" $TOUT; do pgrep -f "^bash $H/chain_thin.sh" > /dev/null || { sleep 20; grep -qE "ZZTHINREAD|ZZTHIN_FAIL" $TOUT || die "the test's chain is gone"; }; sleep 30; done; r=$(grep -E "ZZTHINREAD|ZZTHIN_FAIL" $TOUT | tail -n 1)
  case "$r" in *"ZZTHINREAD MOMENTS COUNT |"*) ;; *) say "ZZOPEN_NOT_STARTED $r"; exit 0;; esac
  $PY - $TJ <<'PY' || die "the test's numbers do not reach the mark"
import json, sys
m = json.load(open(sys.argv[1]))["d|all|MOMENTS full3 - Sa0"]["PDMS"]; sys.exit(not (m[0] >= .4 and m[1] > 0))
PY
  say "ZZOPEN_START $r"; [ "${GATE_ONLY:-0}" = 1 ] && exit 0; fi
mapfile -t A < <(python3 -c "import json,sys; [print(*x) for x in json.load(open(sys.argv[1]))]" ${LIST:-$S/open_list.json}); ready() { [ -s front/$1.json ] && [ -s front/$1.tar ]; }; past() { [ -e keep/$1.done ] || [ -e keep/$1.empty ]; }
found() { python3 - "$WANT" $1 found.json <<'PY'
import json, os, sys
w, j, f = set(json.load(open(sys.argv[1]))), json.load(open(sys.argv[2])), sys.argv[3]; g = json.load(open(f)) if os.path.exists(f) else {}
g.update({r: j["name"] for r in j["recordings"] if r in w}); json.dump(g, open(f + ".t", "w")); os.replace(f + ".t", f); print("ZZOPEN_FOUND %d of %d recordings" % (len(g), len(w))); sys.exit(len(g) < len(w))
PY
}
ahead() { local a n p h z k w; for a in "${A[@]}"; do read -r n p h z <<< "$a"; past $n && continue; ready $n || { w=0; until [ "$(free)" -ge 14 ]; do [ $w = 0 ] && say "ZZOPEN_WAIT disk $(free) GB"; w=1; sleep 30; done
    for k in 1 2 3 4 5 6; do nice -n 5 $PY $S/open_cut.py $URL/$p $h $z front $n $WANT --jobs 8 > run/$n.cut.out 2>&1 && break; say "ZZOPEN_AGAIN $n $k: $(tail -n 1 run/$n.cut.out | cut -c1-160)"; [ "${TEST:-0}" = 1 ] && break; sleep $((k*120)); done; }
    ready $n || { touch front/$n.bad; continue; }; say "$(tail -n 1 run/$n.cut.out)"; found front/$n.json > run/found.out && { tail -n 1 run/found.out; touch front/ALL; return; }; done; }
work() { local n=$1 o=$O/run/$1 t0=$(date +%s) t1 t2 c w=0; mkdir -p $o/data/openscene $o/log; until [ "$(free)" -ge 9 ]; do [ $w = 0 ] && say "ZZOPEN_WAIT disk $(free) GB before $n"; w=1; sleep 30; done
  $PY $S/open_sample.py front/$n.tar $PICK $o/data/openscene > $o/log/logs.out 2>&1 || { tail -n 3 $o/log/logs.out; return 1; }; c=$(python3 -c "import json; print(json.load(open('$o/data/openscene/sample.json'))['count'])"); [ "$c" = 0 ] && { touch keep/$n.empty; rm -rf "${o:?}"; rm -f front/$n.tar front/$n.json; say "ZZOPEN_NONE $n"; return 0; }
  FRONT=$O/front/$n.tar nice -n 10 bash $S/open_prep.sh $n $o || return 1; t1=$(date +%s); [ "${TEST:-0}" = 1 ] && { say "ZZOPEN_TEST_PREP $n $c moments in $((t1-t0)) s"; return 0; }
  until grep -q "ZZOPEN_TRIAL" $S/trial.out; do sleep 20; done; grep -q "ZZOPEN_TRIAL OK" $S/trial.out || die "STOPPED the trial of the planner step: $(tail -n 1 $S/trial.out | cut -c1-200)"
  nice -n 5 bash $S/open_fan.sh $o 3 || return 1; t2=$(date +%s); nice -n 10 bash $H/sim/sim_keep.sh $n $o $O/keep clean || return 1
  touch keep/$n.done; rm -f front/$n.tar front/$n.json; say "ZZOPEN_ARCHIVE $n $c moments; prep $((t1-t0)) s, planner $((t2-t1)) s, kept $(( $(date +%s)-t2 )) s; done $(ls keep/*.done | wc -l), free $(free) GB"; }
rm -f front/*.bad front/ALL; ahead 8>&- & F=$!; trap 'kill $F 2>/dev/null; pkill -P $F 2>/dev/null' EXIT; bad=0; miss=0
for a in "${A[@]}"; do n=${a%% *}; past $n && continue; until ready $n || [ -e front/$n.bad ] || [ -e front/ALL ] || ! kill -0 $F 2>/dev/null; do sleep 5; done; ready $n || { [ -e front/ALL ] && break; say "ZZOPEN_FAIL $n was not fetched"; miss=$((miss+1)); [ $miss -ge 5 ] && die STOPPED; continue; }
  if work $n; then bad=0; else say "ZZOPEN_FAIL $n"; miss=$((miss+1)); bad=$((bad+1)); mv front/$n.tar front/$n.tar.bad 2>/dev/null; rm -f front/$n.json; [ $bad -ge 3 ] && die STOPPED; fi; done
[ "${TEST:-0}" = 1 ] && { say ZZOPEN_TEST_END; exit 0; }; say "ZZOPEN_DONE $(ls keep/*.done 2>/dev/null | wc -l) archives with chosen moments, $(ls keep/*.empty 2>/dev/null | wc -l) without, $miss missing"
