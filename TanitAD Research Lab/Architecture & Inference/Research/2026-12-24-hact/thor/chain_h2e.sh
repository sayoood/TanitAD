#!/bin/bash
# After the first full run, detached: seed 1 of the same arm (a full arm is the mean of two training seeds, PREREG_HACT2.md section 2), bar 3 from the stored picks, navtest only if it holds, and after that seed 1 of Ma and Na, which the cards ask for before any word on imagination.
# DRY=1: says what it would do.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; O=${OUT_D:-$H/chain_h2d.out}
say() { echo "$(date -u +%FT%TZ) $*"; }
do_() { if [ "${DRY:-0}" = 1 ]; then say "DRY $*"; else "$@"; fi; }
until grep -q ZZHACT2F_READ $O; do grep -qE "ZZHACT2F_FAIL|ZZHACT2D_FAIL|ZZHACT2D_END" $O && { say "ZZHACT2E_END the full run did not come: $(tail -n 1 $O | cut -c1-200)"; exit 1; }; sleep 20; done
f=$(sed -n 's/.*ZZHACT2D_FULL \([A-Z]\)f0.*/\1/p' $O | tail -n 1); [ -n "$f" ] || { say "ZZHACT2E_FAIL no full arm named"; exit 1; }
say "ZZHACT2E_START ${f}f0 is read; ${f}f1 follows"
do_ bash $H/chain_full.sh ${f}f0 ${f}f1 || { say "ZZHACT2E_FAIL seed 1"; exit 1; }
S=$H/tree_$(cut -c1-12 $H/COMMIT)/stack/scripts
if [ "${DRY:-0}" = 1 ] && [ -n "${BAR3:-}" ]; then rc=$BAR3; else r=$($PY $H/nt2_bar3.py $S ${f}f0 ${f}f1 2>&1); rc=$?; say "$(echo "$r" | tail -n 1 | cut -c1-600)"; fi
lock() { exec 9>"$LOCKF"; flock -w 7200 9 || { say "ZZHACT2E_FAIL lock"; exit 14; }; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || { say "ZZHACT2E_FAIL token"; exit 14; }; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
[ "${DRY:-0}" = 1 ] || lock
if [ $rc = 0 ]; then do_ bash $H/nt2_prep.sh cells packs 9>&- && do_ bash $H/nt2_read.sh ${f}f0 ${f}f1 9>&- && say "ZZHACT2E_NAVTEST_READ" || say "ZZHACT2E_NAVTEST_STOPPED"
else say "ZZHACT2E_NO_NAVTEST bar 3 does not hold (rc $rc)"; fi
do_ bash $H/run_h2.sh Ma1 Na1 9>&- || { say "ZZHACT2E_FAIL seed 1 of Ma and Na"; exit 1; }
do_ $PY $S/hact2_read.py table --pack $W2/pack2_d.npz --arms PL=$I/PL0_d.npz+$I/PL1_d.npz Ma=$I/Ma0_d.npz+$I/Ma1_d.npz Na=$I/Na0_d.npz+$I/Na1_d.npz --against planner PL Na --by-city --out $W2/READ_S4.json > $W2/READ_S4.txt 2>&1 || { say "ZZHACT2E_FAIL table"; exit 1; }
say "ZZHACT2E_DONE imagined against control, two seeds each: work2/READ_S4.txt"
