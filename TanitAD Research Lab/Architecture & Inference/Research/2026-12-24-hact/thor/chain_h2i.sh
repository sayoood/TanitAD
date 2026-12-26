#!/bin/bash
# H-HACT2-9, detached (PREREG_HACT2I.md): Tf0 (goes on from the full run after three passes, the picture encoder learns, too), its twin Bf0, the read against the twin and against the full run Mf0; if it is taken up: together with Mf0 or alone, bar 3, navtest once if that holds; else Mf1 as before. DRY=1 with FAKE="T together|T alone|M alone" and BAR3=0|1: says what it would do.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; C12=$(cut -c1-12 $H/COMMIT); S=$H/tree_$C12/stack/scripts
say() { echo "$(date -u +%FT%TZ) $*"; }
do_() { if [ "${DRY:-0}" = 1 ]; then say "DRY $*"; else "$@"; fi; }
lock() { [ "${DRY:-0}" = 1 ] && return 0; exec 9>"$LOCKF"; flock -w 7200 9 || { say "ZZHACT2J_FAIL lock"; exit 14; }; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || { say "ZZHACT2J_FAIL token"; exit 14; }; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
free() { [ "${DRY:-0}" = 1 ] && return 0; rel; trap - EXIT; exec 9>&-; }
grep -q '"T", {"eye-rank"' $S/hact2_gate.py || { say "ZZHACT2J_FAIL tree $C12 does not know an encoder that learns"; exit 2; }
[ "$(sha256sum $H/runs2/young_Mf0_7779.pt | cut -c1-16)" = 8c01f5a718fb17e8 ] && [ -e $H/runs2/Mf0/final.pt -o "${DRY:-0}" = 1 ] || { say "ZZHACT2J_FAIL the start or the full run is not there"; exit 2; }
until [ -s $H/gate/G-SUITE_$C12.json ]; do grep -qs "ZZHACT_SUITE_END rc [^0]" $H/suite_h2.out && { say "ZZHACT2J_FAIL suite"; exit 1; }; sleep 5; done
grep -q '"status": "PASS"' $H/gate/G-SUITE_$C12.json || { say "ZZHACT2J_FAIL suite record"; exit 1; }
say "ZZHACT2J_START commit $C12"; lock
for n in Tf0 Bf0; do do_ bash $H/run_h2.sh $n 9>&- || { say "ZZHACT2J_FAIL run $n"; exit 1; }; [ $n = Tf0 ] && c=$W2/p1_Tf0 || c=$W2/p1
  [ -s $I/${n}_tr4k.npz ] || do_ $PY $S/hact2_read.py infer --run $H/runs2/$n --pack $W2/pack2_tr4k.npz --cells $c/cells.npy --out $I/${n}_tr4k.npz >> $W2/log/infer_h2.log 2>&1 || { say "ZZHACT2J_FAIL infer ${n}_tr4k"; exit 1; }; say "ZZHACT2J_ARM $n"; done
[ -s $I/Mf0_tr4k.npz ] || do_ $PY $S/hact2_read.py infer --run $H/runs2/Mf0 --pack $W2/pack2_tr4k.npz --cells $W2/p1/cells.npy --out $I/Mf0_tr4k.npz >> $W2/log/infer_h2.log 2>&1 || { say "ZZHACT2J_FAIL infer Mf0_tr4k"; exit 1; }
if [ "${DRY:-0}" = 1 ]; then r="ZZEYES_READ ${FAKE:-M alone} |"; else
  $PY $H/eyes_read.py Tf0 Bf0 Mf0 $W2/READ_EYES.json > $W2/READ_EYES.txt 2>&1 || { tail -n 3 $W2/READ_EYES.txt; say "ZZHACT2J_FAIL read"; exit 1; }; r=$(tail -n 1 $W2/READ_EYES.txt)
  A=""; for n in Mf0 Bf0 Tf0; do A="$A $n=$I/${n}_d.npz"; done; for k in offO offT offS copy swap; do A="$A Tf0_$k=$I/Tf0_d_$k.npz"; done
  $PY $S/hact2_read.py table --pack $W2/pack2_d.npz --arms PL=$I/PL0_d.npz+$I/PL1_d.npz $A --against planner PL Mf0 Bf0 Tf0 --by-city --out $W2/READ_S9.json > $W2/READ_S9.txt 2>&1 || { say "ZZHACT2J_FAIL table"; exit 1; }
  say "ZZHACT2J_BY_HEART $($PY $H/gapgen.py Mf0 Bf0 Tf0 2>&1 | tr '\n' '|' | cut -c1-1900)"; fi
say "ZZHACT2J_EYES $r"; read -r _ f w _ <<< "$r"; [[ "$f $w" = "T together" || "$f $w" = "T alone" || "$f" = M ]] || { say "ZZHACT2J_FAIL no recipe"; exit 1; }
free
if [ $f = M ]; then do_ cp $H/COMMIT.d6e325d1e70c $H/COMMIT; do_ bash $H/chain_full.sh Mf0 Mf1 || { say "ZZHACT2J_FAIL full seed 1"; exit 1; }; two="Mf0 Mf1"; prep="cells packs"
else two="Tf0 Mf0"; prep="cells eyes:Tf0 packs"; fi
say "ZZHACT2J_RECIPE $f $w: $two"; S=$H/tree_$(cut -c1-12 $H/COMMIT)/stack/scripts
if [ "${DRY:-0}" = 1 ]; then rc=${BAR3:-1}; else q=$($PY $H/nt2_bar3.py $S $two 2>&1); rc=$?; say "$(echo "$q" | tail -n 1 | cut -c1-900)"; fi
[ $rc = 0 ] || { say "ZZHACT2J_NO_NAVTEST bar 3 does not hold (rc $rc)"; exit 0; }
lock; [ "$(df --output=avail -BG /home | tail -n 1 | tr -dc 0-9)" -ge 22 ] || { do_ rm -f $W2/p1_Tf0/cells.npy; say "made room: the D pictures of Tf0's encoder are gone (made again by run_h2.sh)"; }
do_ bash $H/nt2_prep.sh $prep 9>&- && do_ bash $H/nt2_read.sh $two 9>&- && say "ZZHACT2J_NAVTEST_READ" || { say "ZZHACT2J_NAVTEST_STOPPED"; exit 1; }
