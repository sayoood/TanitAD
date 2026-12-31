#!/bin/bash
# L2_BCE on the dev box (PREREG_REFE_BCE + AMENDMENT_1): Level 2's seed-0 run with --gamma 0.0.  Markers under $RUN/markers; a relaunch skips finished stages; stops at the first failure (CHAIN.FAILED).
# v2 (2026-12-14): training resumes from <out>/state after a memory failure (l2bce_retry.sh; trainer of a8458193) or after a relaunch.  After a PC restart: remove chain.running and this chain's own stale GPU lock, then relaunch.
# 1 EXPORT + SHIP  2 MINT refe_l2bce_s0red (CPU)  3 wait for the v8f bs4 chain  4 TRAIN (GPU lock)  5 OOF (GPU lock)  6 CV s0, red  7 READ (l2bce_read.py)
export L2_RUN=C:/Users/Admin/l2bce L2_JOB=refe-l2bce L2_MINT_COMMIT_MB=${L2_MINT_COMMIT_MB:-11000}
source E:/Projects/TanitAD-artifacts/level2/chain/l2_env.sh
set -u; M=$RUN/markers; HERE=$RUN/kit; R=$PKG/refe
ME="{\"job\": \"$L2_JOB\", \"pid\": $$, \"host\": \"$(hostname)\"}"
export PYTORCH_NO_CUDA_MEMORY_CACHING=1                # Level 2's setting on this GPU (no WDDM spill)
die() { echo "$1 $(date -u +%FT%TZ)" > $M/CHAIN.FAILED; say "CHAIN FAILED: $1"; exit 1; }
source $HERE/l2bce_retry.sh
done_() { date -u +%FT%TZ > $M/$1.DONE; say "$1 DONE"; }
( set -o noclobber; echo $$ > "$RUN/chain.running" ) 2> /dev/null || { echo "chain.running exists: $(cat $RUN/chain.running)"; exit 9; }
trap 'release_lock; rm -f "$RUN/chain.running"' EXIT
[ -f $M/CHAIN.FAILED ] && { echo "CHAIN.FAILED present"; exit 1; }
say "L2_BCE chain start pid $$"
export_tip || die "export"; COMMIT=$(cat $RUN/tip.commit)
[ "$(sha256sum "$IDX" | cut -d' ' -f1)" = "$IDX_SHA" ] || die "index sha256"
[ "$(sha256sum "$C1" | cut -d' ' -f1)" = "$C1_SHA" ] || die "C1 sha256"
$PYD -I $CH/l2_argv_tool.py paths "$IDX" 2>&1 | grep -q ZZL2_PATHS_OK || die "index paths"
ARGS=$($PYD -I $HERE/l2bce_argv.py train $RUN) || die "train argv"; OARGS=$($PYD -I $HERE/l2bce_argv.py oof $RUN) || die "oof argv"
if [ ! -f $M/SHIP.DONE ]; then
  (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py ship-manifest --pkg "$PKG" --commit $COMMIT --git-dir $MIRROR/.git --repo-prefix "$PKR/" --out "$PKG/SHIP_MANIFEST.json") > $RUN/logs/ship.log 2>&1
  grep -aq ZZSHIP_OK $RUN/logs/ship.log || die "ship-manifest"; done_ SHIP
fi
G=$RUN/gate; P=refe_l2bce_s0red
if [ ! -f $M/MINT.DONE ]; then
  (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py refusals --profile $P --args "$ARGS") > $RUN/logs/refusals.log 2>&1 || die "refusals"
  memgate mint_x; say "MINT start (CPU)"
  (cd "$R" && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$(cygpath -w "$PYT_SIDE")" $PYD launch_gate.py run --profile $P --pkg "$PKG" --args "$ARGS" --out-dir "$G" > $RUN/logs/gate.log 2>&1); rc=$?
  ls $G/PASS_*.json > /dev/null 2>&1 || die "MINT not PASS rc $rc (logs/gate.log)"
  (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py verify --token $(ls $G/PASS_*.json) --args "$ARGS" --pkg "$PKG" --profile $P) > $RUN/logs/verify.log 2>&1 || die "VERIFY rc $?"; done_ MINT
fi
TOK=$(ls $G/PASS_*.json); NPY() { powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*run_bs_chain.py*' }).Count" < /dev/null | tr -dc 0-9; }
if [ ! -f $M/TRAIN.DONE ]; then
  n=0; while [ ! -f $RUN/inputs/SKIP_WAIT ] && [ "$(NPY)" != 0 ]; do [ $((n % 30)) -eq 0 ] && say "waiting for the v8f bs4 chain to finish its two arms"; n=$((n+1)); sleep 60; done
  OD=$RUN/runs/l2bce_seed0; [ -e $OD ] && [ -n "$(ls -A $OD)" ] && [ "$(last_state $OD)" = 0 ] && die "$OD is not empty and holds no state to resume from: move it aside"; [ "$(last_state $OD)" = 0 ] || say "resuming from step $(last_state $OD)"
  train_once() {
    memgate train_x; take_lock train; memgate train_x; say "TRAIN start: $ARGS"
    (cd "$R" && TANITAD_L2_GATE_TOKEN="$TOK" $PYD l2_train.py $ARGS > $RUN/logs/train.log 2>&1); local r=$?; release_lock; return $r
  }
  train_retry $OD $RUN/logs/train.log train_once; rc=$?
  [ $rc -eq 0 ] || die "TRAIN rc $rc: $(tail -2 $RUN/logs/train.log | tr '\n' ' ' | cut -c1-300)"
  $PYD -I $CH/l2_argv_tool.py assert_train $OD s0,red 2000 > $RUN/logs/assert_train.log 2>&1 || die "TRAIN assert"; done_ TRAIN
fi
if [ ! -f $M/OOF.DONE ]; then
  [ -e $RUN/oof ] && [ -n "$(ls -A $RUN/oof)" ] && die "$RUN/oof is not empty"
  oof_once() {
    memgate oof; take_lock oof; memgate oof; say "OOF start: $OARGS"
    (cd "$R" && $PYD l2_train.py $OARGS > $RUN/logs/oof.log 2>&1); local r=$?; release_lock; return $r
  }
  oof_retry $RUN/oof $RUN/logs/oof.log $RUN/aside oof_once; rc=$?
  [ $rc -eq 0 ] || die "OOF rc $rc: $(tail -2 $RUN/logs/oof.log | tr '\n' ' ' | cut -c1-300)"
  $PYD -I $CH/l2_argv_tool.py assert_oof $RUN/oof s0,red 0,250,500,1000,2000 > $RUN/logs/assert_oof.log 2>&1 || die "OOF assert"; done_ OOF
fi
for A in s0 red; do
  [ -f $M/CV_$A.DONE ] && continue
  memgate cv; (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD l2_cv.py --index $IDX --oof-dir $RUN/oof --arm $A --out $RUN/cv_select_$A.json > $RUN/logs/cv_$A.log 2>&1) || die "CV $A"
  $PYD -I $CH/l2_argv_tool.py assert_cv $RUN/cv_select_$A.json | grep -q ZZL2_CV_OK || die "CV $A assert"; done_ CV_$A
done
$PYD -I $HERE/l2bce_read.py $RUN F:/l2_run $RUN/l2bce_read.json > $RUN/logs/read.log 2>&1 || die "READ"; done_ CHAIN
