#!/bin/bash
# H-HACT2-10, detached (PREREG_HACT2J.md). 1: when chain_h2i.sh has ended and its encoder was taken up, the second training seed owed there (Tf1), while the simulated scenes are still being made. 2: the join of all archives. 3: Zf0 or Af0. 4: the read, bar 3, navtest once if it holds. DRY=1 with FAKE1="T together|T alone|M alone", FAKE2="TAKEN together|TAKEN alone|LEFT alone", BAR3=0|1: says what it would do.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; X=$H/sim; HOLD=pdm0_064,pdm0_065; NEW=$H/COMMIT.sim; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l
say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZSIMRUN_FAIL $*"; exit 1; }
do_() { if [ "${DRY:-0}" = 1 ]; then say "DRY $*"; else "$@"; fi; }
lock() { [ "${DRY:-0}" = 1 ] && return 0; exec 9>"$LOCKF"; flock -w 14400 9 || die lock; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || die token; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
free() { [ "${DRY:-0}" = 1 ] && return 0; rel; trap - EXIT; exec 9>&-; }
use() { do_ cp $1 $H/COMMIT.tmp && do_ mv $H/COMMIT.tmp $H/COMMIT; C12=$(cut -c1-12 $1); S=$H/tree_$C12/stack/scripts; [ -d $S ] || die "no tree $C12"; }
infer() { [ "${DRY:-0}" = 1 ] && { say "DRY infer $1 on $2 with $4"; return 0; }; [ -s $I/$1_$2.npz ] || do_ $PY $S/hact2_read.py infer --run $H/runs2/$1 --pack $3 --cells $4 --out $I/$1_$2.npz >> $W2/log/infer_h2.log 2>&1 || die "infer $1 $2"; }
room() { local d; for d in "$@"; do d=$H/${d:?}; case $d in $W2/p1_[TZ]f[01]|$W2/p_r1_[TZ]f[01]|$W2/pheld_[a-zA-Z0-9]*|$H/work_nt/p2|$H/work_nt/p2_[TZ]f[01]) ;; *) die "room $d";; esac      # numbers per patch, made again by run_h2.sh or nt2_prep.sh; the list of pictures goes with them, so that a half folder is never taken for a whole one
  [ -e "$d/cells.npy" ] || continue; say "ZZSIMRUN_ROOM $d $(du -sh "$d" | cut -f1)"; [ "${DRY:-0}" = 1 ] || { echo "$(date -u +%FT%TZ) deleted $d ($(du -sh "$d" | cut -f1), made again by run_h2.sh or nt2_prep.sh)" >> $X/DELETIONS.log; rm -f "$d/state.json" "$d/cells.npy"; }; done; }
seed() { # seed <arm> [last]: the second training seed. It steps back (its state saved, YIELD) as soon as all scenes are there, unless it is the last thing to do
  local x=$1 rc=0 w=; use $H/COMMIT.enc; lock; [ -n "${2:-}" ] || [ "${DRY:-0}" = 1 ] || { ( until grep -qE "ZZSIM_CHAIN_(DONE|STOPPED)" $X/chain0.out; do sleep 30; done; touch $YF ) 9>&- & w=$!; }
  do_ bash $H/run_h2.sh $x 9>&- || rc=$?; [ -z "$w" ] || { kill $w 2>/dev/null; wait $w 2>/dev/null; }; [ "${DRY:-0}" = 1 ] || rm -f $YF; free
  case $rc in 0) [ $x = Bf1 ] || room work2/p1_Tf1 work2/p_r1_Tf1; say "ZZSIMRUN_SEED $x";; 7) say "ZZSIMRUN_ASIDE $x at $(tail -n 1 $H/runs2/$x/train.log | cut -c1-120)";; *) die "run $x";; esac; }
rest() { [ -s $H/runs2/Tf1/ckpt.pt ] && [ ! -e $H/runs2/Tf1/final.pt ] && { need 12; seed Tf1 last; }; return 0; }      # after the long run and its reads
need() { [ "${DRY:-0}" = 1 ] && return 0; local k=0; until [ "$(df --output=avail -BG /home | tail -n 1 | tr -dc 0-9)" -ge $1 ]; do [ $k = 0 ] && say "ZZSIMRUN_WAIT disk: $1 GB needed"; k=1; sleep 60; done; }
[ -s $NEW ] && [ -s $H/COMMIT.enc ] && [ -s $H/run_h2.sim.sh ] && [ -s $H/nt2_bar3.sim.py ] || die "something of the new code is not there"; say "ZZSIMRUN_START new code $(cut -c1-12 $NEW)"
if [ "${DRY:-0}" != 1 ]; then while pgrep -f "^bash $H/chain_(h2i|dose).sh" > /dev/null; do grep -qs "ZZHACT2J_ARM Tf0" $H/switch_h2i.out && room work2/p1_Tf0 work2/p_r1_Tf0; sleep 30; done; fi
if [ "${DRY:-0}" = 1 ]; then r="ZZEYES_READ $FAKE1 |"; else [ -s $W2/READ_EYES.json ] && [ $W2/READ_EYES.json -nt $H/runs2/Bf0/final.pt ] || die "the encoder's read is not there or older than its arms"; r=$(tail -n 1 $W2/READ_EYES.txt); fi
read -r _ f w _ <<< "$r"; case "$f $w" in "T together") n=Zf0 t=Tf0 form="Tf0+Mf0";; "T alone") n=Zf0 t=Tf0 form=Tf0;; "M "*) n=Af0 t=Bf0; [ "${DRY:-0}" = 1 ] || [ -e $H/runs2/Mf1/final.pt ] || die "the second full run is not there"
    if [ "${DRY:-0}" = 1 ]; then form="Mf0+Mf1"; else form=$($PY $H/nt2_bar3.py $H/tree_$(cut -c1-12 $H/COMMIT)/stack/scripts Mf0 Mf1 2>/dev/null | sed -n 's/^ZZNT2_BAR3 [A-Z ]* \([JS]\) .*/\1/p'); case $form in J) form="Mf0+Mf1";; S) form="Mf0|Mf1";; *) die "no form of the full runs";; esac; fi;; *) die "the encoder's read: $r";; esac
say "ZZSIMRUN_ARM $n, twin $t, form before $form"
room work2/p1_Tf0 work2/p_r1_Tf0 work_nt/p2 work_nt/p2_Tf0
do_ cp $H/run_h2.sim.sh $H/run_h2.sh.tmp && do_ mv $H/run_h2.sh.tmp $H/run_h2.sh; do_ cp $H/nt2_bar3.sim.py $H/nt2_bar3.py.tmp && do_ mv $H/nt2_bar3.py.tmp $H/nt2_bar3.py
if [ $n = Zf0 ] && [ ! -s $X/gate_reh/OK ] && ! grep -q ZZSIM_CHAIN_DONE $X/chain0.out; then lock; q=$(do_ bash $X/gate_reh.sh $(cut -c1-12 $NEW) 2>&1 9>&- | tail -n 1); say "$(echo "$q" | cut -c1-900)"; case $q in "ZZGATEREH OK"*) echo "$q" > $X/gate_reh/OK;; esac; free; fi      # a fault of the new arm's gate shows now and not in the morning; the second seed runs either way. When all scenes are there the gate itself comes next and a rehearsal would only cost half an hour
# the second seed of the learning encoder (8 h) or of its twin (1.5 h), whichever ends before the scenes are ready: 21 minutes an archive from Hugging Face, 12 from the Drive
m=$(( (66 - $(ls $X/keep/pdm0_*.done | wc -l)) * $(tail -n 40 $X/chain0.out | grep -q ZZSIM_FROM_DRIVE && echo 12 || echo 21) )); x=; [ $m -ge 420 ] && x=Tf1; [ -z "$x" ] && [ $m -ge 60 ] && x=Bf1; [ -s $H/runs2/Tf1/ckpt.pt ] && [ ! -e $H/runs2/Tf1/final.pt ] && { x=; [ $m -ge 30 ] && x=Tf1; }; say "ZZSIMRUN_LEFT about $m minutes of scenes, meanwhile ${x:-nothing}"
if [ $n = Zf0 ] && [ -n "$x" ] && [ ! -e $H/runs2/$x/final.pt ]; then seed $x; fi
if [ "${DRY:-0}" != 1 ]; then until grep -q "ZZSIM_CHAIN_DONE" $X/chain0.out; do grep -q ZZSIM_CHAIN_STOPPED $X/chain0.out && die "the scenes' chain stopped"; sleep 60; done; fi
use $NEW; grep -qs '"status": "PASS"' $H/gate/G-SUITE_$C12.json || die "suite record $C12"; export PYTHONPATH=$H/tree_$C12/stack
join() { do_ $PY $S/hact2_data.py join --parts $X/keep --out $1 --cells $2 $3 $HOLD --like $W2/p1/cells.npy --keep-out $W2/pack2_d.npz,$W2/pack2_r1s0.npz --beside $W2/pack2_train.npz,$W2/pack2_x.npz; }
[ -s $W2/pack2_s.npz ] || join $W2/pack2_s.npz $W2/ps --without || die join; [ -s $W2/pack2_held.npz ] || join $W2/pack2_held.npz $W2/pheld --only || die "join held back"
[ -d $W2/mc_s ] || (unset PYTHONPATH; do_ bash $X/sim_rescore.sh $W2/pack2_s.npz $W2/rescore_s $W2/mc_s) || die "scoring caches"
lock; pics() { [ "${DRY:-0}" = 1 ] && { say "DRY pictures $*"; return 0; }; [ -s $2/cells.npy ] && $PY -c "import json,sys; s=json.load(open('$2/state.json')); sys.exit(s['n']!=s['done'])" && return 0; mkdir -p $2; cp $1/frames.json $2/; $PY $S/hact2_data.py feats --out $2 --weights $ENC --tap $(cat $H/TAP_H2) "${@:3}" > $W2/log/feats_$(basename $2).log 2>&1 9>&- || die "pictures $2"; }
[ $n = Zf0 ] && need 18 || need 40; [ $n = Zf0 ] || pics $W2/ps $W2/psc --basis $W2/p1/basis.npz
do_ bash $H/run_h2.sh $n 9>&- || die "run $n"; say "ZZSIMRUN_TRAINED $n"
infer $n tr4k $W2/pack2_tr4k.npz $([ $n = Zf0 ] && echo $W2/p1_$n || echo $W2/p1)/cells.npy
pics $W2/pheld $W2/pheld_c --basis $W2/p1/basis.npz; infer Mf0 held $W2/pack2_held.npz $W2/pheld_c/cells.npy
for m in $n $t; do c=$W2/pheld_c; [ $n = Zf0 ] && { c=$W2/pheld_$m; pics $W2/pheld $c --eyes $H/runs2/$m/final.pt; }; infer $m held $W2/pack2_held.npz $c/cells.npy; done; free
if [ "${DRY:-0}" = 1 ]; then r="ZZSIMREAD $FAKE2 |"; else $PY $H/sim_read.py $n $t "$form" $W2/pack2_held.npz $W2/READ_SIM.json > $W2/READ_SIM.txt 2>&1 || { tail -n 3 $W2/READ_SIM.txt; die read; }; r=$(tail -n 1 $W2/READ_SIM.txt); say "ZZSIMRUN_BY_HEART $($PY $H/gapgen.py $t $n 2>&1 | tr '\n' '|' | cut -c1-1500)"; fi
say "ZZSIMRUN_READ $r"; read -r _ k w _ <<< "$r"; [ "$k" = TAKEN ] || { say "ZZSIMRUN_NO_NAVTEST bar 2 does not hold"; rest; exit 0; }
if [ "${DRY:-0}" = 1 ]; then rc=${BAR3:-1}; else q=$($PY $H/nt2_bar3.py $S $n $t 2>&1); rc=$?; say "$(echo "$q" | tail -n 1 | cut -c1-900)"; fi
[ $rc = 0 ] || { say "ZZSIMRUN_NO_NAVTEST bar 3 does not hold (rc $rc)"; rest; exit 0; }
[ $n = Af0 ] || room work2/p1_$n work2/p_r1_$n; room work2/pheld_c work2/pheld_$n work2/pheld_$t; need 26; lock; prep=cells; [ $n = Zf0 ] && prep="cells eyes:Zf0 eyes:Tf0"; do_ bash $H/nt2_prep.sh $prep packs 9>&- && do_ bash $H/nt2_read.sh $n $t 9>&- && say ZZSIMRUN_NAVTEST_READ || { say ZZSIMRUN_NAVTEST_STOPPED; exit 1; }; free; rest
