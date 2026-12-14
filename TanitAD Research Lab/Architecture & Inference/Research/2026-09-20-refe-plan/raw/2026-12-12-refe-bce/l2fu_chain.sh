#!/bin/bash
# The AMENDMENT_2_REFE_BCE arms on the dev box: l2fu_chain.sh lr|s1.  Same stages as l2bce_chain.sh (markers, relaunch skips finished stages, CHAIN.FAILED stops it).
# After a crash or a PC restart: remove chain.running and this chain's own stale GPU lock, then relaunch; training continues from <out>/state (l2_train.STATE_EVERY).
# 1 EXPORT + SHIP  2 MINT (CPU, before the trigger is known)  3 wait for L2_BCE's read; train only if l2fu_trigger.py says GO (else markers/NOT_TRIGGERED)  4 TRAIN  5 OOF (both under the GPU lock)  6 CV  7 READ
ARM=$1; BCE=C:/Users/Admin/l2bce
case "$ARM" in lr) P=refe_l2bcelr_s0red; SD=l2bcelr_seed0; AA=s0,red; CVS="s0 red"; CMP=$BCE;; s1) P=refe_l2bce_s1; SD=l2bce_seed1; AA=s1; CVS=s1; CMP=F:/l2_run;; *) echo "usage: l2fu_chain.sh lr|s1"; exit 2;; esac
export L2_RUN=C:/Users/Admin/l2fu_$ARM L2_JOB=refe-l2fu-$ARM
source E:/Projects/TanitAD-artifacts/level2/chain/l2_env.sh
set -u; M=$RUN/markers; HERE=$RUN/kit; R=$PKG/refe
ME="{\"job\": \"$L2_JOB\", \"pid\": $$, \"host\": \"$(hostname)\"}"
export PYTORCH_NO_CUDA_MEMORY_CACHING=1                # Level 2's setting on this GPU (no WDDM spill)
die() { echo "$1 $(date -u +%FT%TZ)" > $M/CHAIN.FAILED; say "CHAIN FAILED: $1"; exit 1; }
source $HERE/l2bce_retry.sh; mkdir -p $RUN/aside      # a memory failure resumes training from <out>/state
done_() { date -u +%FT%TZ > $M/$1.DONE; say "$1 DONE"; }
( set -o noclobber; echo $$ > "$RUN/chain.running" ) 2> /dev/null || { echo "chain.running exists: $(cat $RUN/chain.running)"; exit 9; }
trap 'release_lock; rm -f "$RUN/chain.running"' EXIT
[ -f $M/CHAIN.FAILED ] && { echo "CHAIN.FAILED present"; exit 1; }
say "L2 follow-up chain $ARM ($P) start pid $$"
export_tip || die "export"; COMMIT=$(cat $RUN/tip.commit)
[ "$(sha256sum "$IDX" | cut -d' ' -f1)" = "$IDX_SHA" ] || die "index sha256"
[ "$(sha256sum "$C1" | cut -d' ' -f1)" = "$C1_SHA" ] || die "C1 sha256"
$PYD -I $CH/l2_argv_tool.py paths "$IDX" 2>&1 | grep -q ZZL2_PATHS_OK || die "index paths"
ARGS=$($PYD -I $HERE/l2fu_argv.py train $RUN $ARM) || die "train argv"; OARGS=$($PYD -I $HERE/l2fu_argv.py oof $RUN $ARM) || die "oof argv"
if [ ! -f $M/SHIP.DONE ]; then
  (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py ship-manifest --pkg "$PKG" --commit $COMMIT --git-dir $MIRROR/.git --repo-prefix "$PKR/" --out "$PKG/SHIP_MANIFEST.json") > $RUN/logs/ship.log 2>&1
  grep -aq ZZSHIP_OK $RUN/logs/ship.log || die "ship-manifest"; done_ SHIP
fi
G=$RUN/gate
if [ ! -f $M/MINT.DONE ]; then
  (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py refusals --profile $P --args "$ARGS") > $RUN/logs/refusals.log 2>&1 || die "refusals"
  memgate mint_x; say "MINT start (CPU)"
  (cd "$R" && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$(cygpath -w "$PYT_SIDE")" $PYD launch_gate.py run --profile $P --pkg "$PKG" --args "$ARGS" --out-dir "$G" > $RUN/logs/gate.log 2>&1); rc=$?
  ls $G/PASS_*.json > /dev/null 2>&1 || die "MINT not PASS rc $rc (logs/gate.log)"
  (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py verify --token $(ls $G/PASS_*.json) --args "$ARGS" --pkg "$PKG" --profile $P) > $RUN/logs/verify.log 2>&1 || die "VERIFY rc $?"; done_ MINT
fi
TOK=$(ls $G/PASS_*.json)
if [ ! -f $M/TRAIN.DONE ]; then
  n=0; while :; do
    V=$($PYD -I $HERE/l2fu_trigger.py $BCE/l2bce_read.json $ARM) || die "trigger"
    case "$V" in GO) [ -f $BCE/markers/CHAIN.DONE ] && break;; NO*) echo "$V" > $M/NOT_TRIGGERED; say "not triggered: $V"; exit 0;; WAIT) ;; *) die "trigger said: $V";; esac
    [ $((n % 60)) -eq 0 ] && say "waiting for L2_BCE's read"; n=$((n+1)); sleep 60; done
  say "trigger: $V"
  OD=$RUN/runs/$SD; ls $OD/state/state_*.json > /dev/null 2>&1 && say "resuming $SD from $(ls $OD/state/state_*.json | tail -1 | grep -oE '[0-9]{5}')"
  [ -e $OD ] && [ -n "$(ls -A $OD)" ] && ! ls $OD/state/state_*.json > /dev/null 2>&1 && die "$OD is not empty and holds no state to resume from: move it aside"
  train_once() {
    memgate train_x; take_lock train; memgate train_x; say "TRAIN start: $ARGS"
    (cd "$R" && TANITAD_L2_GATE_TOKEN="$TOK" $PYD l2_train.py $ARGS > $RUN/logs/train.log 2>&1); local r=$?; release_lock; return $r
  }
  train_retry $OD $RUN/logs/train.log train_once; rc=$?
  [ $rc -eq 0 ] || die "TRAIN rc $rc: $(tail -2 $RUN/logs/train.log | tr '\n' ' ' | cut -c1-300)"
  $PYD -I $CH/l2_argv_tool.py assert_train $OD $AA 2000 > $RUN/logs/assert_train.log 2>&1 || die "TRAIN assert"; done_ TRAIN
fi
if [ ! -f $M/OOF.DONE ]; then
  [ -e $RUN/oof ] && [ -n "$(ls -A $RUN/oof)" ] && die "$RUN/oof is not empty"
  oof_once() {
    memgate oof; take_lock oof; memgate oof; say "OOF start: $OARGS"
    (cd "$R" && $PYD l2_train.py $OARGS > $RUN/logs/oof.log 2>&1); local r=$?; release_lock; return $r
  }
  oof_retry $RUN/oof $RUN/logs/oof.log $RUN/aside oof_once; rc=$?
  [ $rc -eq 0 ] || die "OOF rc $rc: $(tail -2 $RUN/logs/oof.log | tr '\n' ' ' | cut -c1-300)"
  $PYD -I $CH/l2_argv_tool.py assert_oof $RUN/oof $AA 0,250,500,1000,2000 > $RUN/logs/assert_oof.log 2>&1 || die "OOF assert"; done_ OOF
fi
for A in $CVS; do
  [ -f $M/CV_$A.DONE ] && continue
  memgate cv; (cd "$R" && CUDA_VISIBLE_DEVICES=-1 $PYD l2_cv.py --index $IDX --oof-dir $RUN/oof --arm $A --out $RUN/cv_select_$A.json > $RUN/logs/cv_$A.log 2>&1) || die "CV $A"
  $PYD -I $CH/l2_argv_tool.py assert_cv $RUN/cv_select_$A.json | grep -q ZZL2_CV_OK || die "CV $A assert"; done_ CV_$A
done
$PYD -I $HERE/l2fu_read.py $ARM $RUN $CMP F:/l2_run $RUN/l2fu_read.json > $RUN/logs/read.log 2>&1 || die "READ"; done_ CHAIN
