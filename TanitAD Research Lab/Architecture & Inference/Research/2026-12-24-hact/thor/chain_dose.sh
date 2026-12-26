#!/bin/bash
# H-HACT2-11, detached (PREREG_HACT2K.md): Xf0 = Bf0 with the first twenty archives of simulated scenes (pdm0_000 to 019; 020 and 021 held back), while the others are still being made. After chain_h2i.sh; before chain_sim.sh, which waits for this one.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; X=$H/sim; NEW=$H/COMMIT.sim; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; A=$(for i in $(seq 0 19); do printf ',pdm0_%03d' $i; done); A=${A:1}
say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZDOSE_FAIL $*"; exit 1; }
do_() { "$@"; }
lock() { [ "${DRY:-0}" = 1 ] && return 0; exec 9>"$LOCKF"; flock -w 14400 9 || die lock; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || die token; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
free() { [ "${DRY:-0}" = 1 ] && return 0; rel; trap - EXIT; exec 9>&-; }
room() { local d; for d in "$@"; do d=$H/${d:?}; case $d in $W2/p1_[TZ]f[01]|$W2/p_r1_[TZ]f[01]|$W2/pheld_[a-zA-Z0-9]*|$W2/pec|$W2/pheldx_c|$H/work_nt/p2|$H/work_nt/p2_[TZ]f[01]) ;; *) die "room $d";; esac      # numbers per patch, made again by run_h2.sh or nt2_prep.sh; the list of pictures goes with them, so that a half folder is never taken for a whole one
  [ -e "$d/cells.npy" ] || continue; say "ZZDOSE_ROOM $d $(du -sh "$d" | cut -f1)"; [ "${DRY:-0}" = 1 ] || { echo "$(date -u +%FT%TZ) deleted $d ($(du -sh "$d" | cut -f1), made again by run_h2.sh or nt2_prep.sh)" >> $X/DELETIONS.log; rm -f "$d/state.json" "$d/cells.npy"; }; done; }
need() { [ "${DRY:-0}" = 1 ] && return 0; local k=0; until [ "$(df --output=avail -BG /home | tail -n 1 | tr -dc 0-9)" -ge $1 ]; do [ $k = 0 ] && say "ZZDOSE_WAIT disk: $1 GB needed"; k=1; sleep 60; done; }
[ -s $NEW ] && [ -s $H/run_h2.sim.sh ] && grep -q pack2_e.npz $H/run_h2.sim.sh || die "something of the new code is not there"; C12=$(cut -c1-12 $NEW); S=$H/tree_$C12/stack/scripts; export PYTHONPATH=$H/tree_$C12/stack; say "ZZDOSE_START new code $C12"
join() { $PY $S/hact2_data.py join --parts $X/keep --out $1 --cells $2 --only $3 --like $W2/p1/cells.npy --keep-out $W2/pack2_d.npz,$W2/pack2_r1s0.npz --beside $W2/pack2_train.npz,$W2/pack2_x.npz; }
[ -s $W2/pack2_e.npz ] || join $W2/pack2_e.npz $W2/pe $A || die join; [ -s $W2/pack2_heldx.npz ] || join $W2/pack2_heldx.npz $W2/pheldx pdm0_020,pdm0_021 || die "join held back"
[ -d $W2/mc_e ] || (unset PYTHONPATH; bash $X/sim_rescore.sh $W2/pack2_e.npz $W2/rescore_e $W2/mc_e) || die "scoring caches"
until [ -s $H/gate/G-SUITE_$C12.json ]; do grep -qs "ZZHACT_SUITE_END rc [^0]" $H/suite_sim.out && die suite; sleep 20; done; grep -qs '"status": "PASS"' $H/gate/G-SUITE_$C12.json || die "suite record $C12"; say ZZDOSE_READY
while pgrep -f "^bash $H/chain_h2i.sh" > /dev/null; do sleep 30; done
grep -qE "ZZHACT2J_NAVTEST_READ|ZZHACT2J_NAVTEST_STOPPED|ZZHACT2J_NO_NAVTEST" $H/switch_h2i.out || die "the chain before has ended without a word"; grep -q ZZHACT2J_NAVTEST_STOPPED $H/switch_h2i.out || room work_nt/p2 work_nt/p2_Tf0
pics() { [ "${DRY:-0}" = 1 ] && { say "DRY pictures $*"; return 0; }; [ -s $2/cells.npy ] && $PY -c "import json,sys; s=json.load(open('$2/state.json')); sys.exit(s['n']!=s['done'])" && return 0; mkdir -p $2; cp $1/frames.json $2/; $PY $S/hact2_data.py feats --out $2 --weights $ENC --tap $(cat $H/TAP_H2) "${@:3}" > $W2/log/feats_$(basename $2).log 2>&1 9>&- || die "pictures $2"; }
need 20; lock; pics $W2/pe $W2/pec --basis $W2/p1/basis.npz; pics $W2/pheldx $W2/pheldx_c --basis $W2/p1/basis.npz; say "ZZDOSE_PICTURES $(tail -n 1 $W2/log/feats_pec.log)"; free; sleep 5      # the scenes' planner step may take its turn here; beside the training it needs no turn
cp $H/COMMIT.sim $H/COMMIT.tmp && mv $H/COMMIT.tmp $H/COMMIT; cp $H/run_h2.sim.sh $H/run_h2.sh.tmp && mv $H/run_h2.sh.tmp $H/run_h2.sh
lock; bash $H/run_h2.sh Xf0 9>&- || die "run Xf0"; say "ZZDOSE_TRAINED Xf0"
inf() { [ -s $I/$1_$2.npz ] || $PY $S/hact2_read.py infer --run $H/runs2/$1 --pack $W2/pack2_$2.npz --cells $3 --out $I/$1_$2.npz >> $W2/log/infer_h2.log 2>&1 || die "infer $1 $2"; }
inf Xf0 tr4k $W2/p1/cells.npy; for m in Xf0 Bf0 Mf0; do inf $m heldx $W2/pheldx_c/cells.npy; done; free
$PY $H/dose_read.py Xf0 Bf0 Tf0 $W2/pack2_heldx.npz $W2/READ_DOSE.json > $W2/READ_DOSE.txt 2>&1 || { tail -n 3 $W2/READ_DOSE.txt; die read; }
say "ZZDOSE_BY_HEART $($PY $H/gapgen.py Bf0 Xf0 2>&1 | tr '\n' '|' | cut -c1-1500)"; room work2/pec; say "ZZDOSE_READ $(tail -n 1 $W2/READ_DOSE.txt)"
