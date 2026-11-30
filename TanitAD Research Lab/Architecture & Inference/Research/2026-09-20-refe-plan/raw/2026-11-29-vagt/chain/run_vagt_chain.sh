#!/bin/bash
# VAGT-TRK GPU chain (MM build agent 2026-11-29), modelled on vdactrk/chain/run_vdt_chain.sh. Resumable by markers in $RUN/markers (F:/vagt_run). Log: $RUN/CHAIN.log (UTC).
# Order: 1 START GATE (TIP_COMMIT -> export -> (a) card sha, (b) three profiles mintable, (c) build files identical -> ship-manifest -> argv cross-check)
#        2 MINT three launch-gate PASS tokens (s0, s1, shuf; GPU lock held for G-LIVE) -> 3 wait for VDAC-TRK to release the GPU for good -> per arm s0, s1, shuf: memgate + GPU lock +
#        train (own PASS token) + post-train zero-grad gate -> CHAIN.DONE.  Dumps / the read are NOT here (a later driver).
# Markers: START_GATE.DONE | MINT_<arm>.DONE/.FAILED | MINT.DONE | TRAIN_<arm>.DONE/.FAILED | ZG_<arm>.DONE/.FAILED | CHAIN.DONE | CHAIN.FAILED
# DRY=1 (also: DRY_STUB=b,c,argv to stub those checks): runs every check, PRINTS (never runs) the mint / lock / train commands, RUN = chain/dry/run.
source E:/Projects/TanitAD-artifacts/vagt/chain/vagt_env.sh
set -u
M=$RUN/markers
STUB=${DRY_STUB:-}
stubbed() { [ "$DRY" = 1 ] || return 1; case ",$STUB," in *",$1,"*) return 0;; esac; return 1; }
die() { echo "$1 $(date -u +%FT%TZ)" > $M/CHAIN.FAILED; say "CHAIN FAILED: $1"; echo "CHAIN FAILED: $1"; exit 1; }
if [ "$DRY" != 1 ]; then
  ( set -o noclobber; echo $$ > "$RUN/chain.running" ) 2> /dev/null || { echo "another VAGT chain is running or died without cleanup ($RUN/chain.running = $(cat $RUN/chain.running 2>/dev/null)); verify with Get-CimInstance Win32_Process, then delete that file"; exit 9; }
  trap 'release_lock; rm -f "$RUN/chain.running"' EXIT
fi
say "CHAIN start pid $$ DRY=$DRY RUN=$RUN"
[ -f $M/CHAIN.FAILED ] && { echo "CHAIN.FAILED present: $(cat $M/CHAIN.FAILED). Inspect, then delete it to resume."; exit 1; }

# ============================================================ 1. START GATE
if [ ! -f $M/START_GATE.DONE ]; then
  TC=$RUN/inputs/TIP_COMMIT
  if [ ! -f $TC ]; then
    if [ "$DRY" = 1 ]; then say "DRY: $TC absent -> the real chain would poll every 60 s"; echo "DRY: no TIP_COMMIT"; exit 3; fi
    say "waiting for $TC (the MM writes it after landing the launch_gate patch)"
    until [ -f $TC ]; do sleep 60; done
    sleep 5
  fi
  COMMIT=$(grep -m1 -oE '^[0-9a-f]{40}' $TC); [ -n "$COMMIT" ] || die "TIP_COMMIT has no 40-hex commit on its first line"
  VDIR=$(grep -m1 '^VAGT_DIR=' $TC | cut -d= -f2- | tr -d '\r'); VDIR=${VDIR:-$PKR/refe}      # repo-relative dir the VAGT build files were landed in (default: next to launch_gate.py)
  say "START GATE: commit $COMMIT, VAGT dir '$VDIR'"
  [ "$(git -C $MIRROR cat-file -t $COMMIT 2>/dev/null)" = commit ] || die "commit $COMMIT is not a commit object in the mirror $MIRROR (git fetch it first)"
  if [ -f $RUN/tip.commit ] && [ "$(cat $RUN/tip.commit)" != "$COMMIT" ]; then die "export in $TIP is of $(cat $RUN/tip.commit), TIP_COMMIT says $COMMIT: move $TIP aside (it is this chain's own scratch)"; fi
  if [ ! -f "$PKG/SHIP_MANIFEST.json" ] && [ ! -f $RUN/tip.commit ]; then
    memgate export
    [ -e "$TIP" ] && rm -rf "${TIP:?}"      # a partial export of this chain's own earlier attempt (no tip.commit): its own scratch
    mkdir -p "$TIP"
    git -C $MIRROR -c core.autocrlf=false archive $COMMIT "$PKR/refe" "$PKR/splits" "$PKR/code" "$PKR/eval" "$VDIR" "stack/tanitad" | tar -x -C "$TIP" || die "export of $COMMIT failed"
    echo $COMMIT > $RUN/tip.commit
  fi
  FAILS=""
  # (a) the frozen card
  got=$(sha256sum "$CARD" | cut -d' ' -f1); filesha=$(cut -d' ' -f1 "$ART/vagt/card/PREREG_VAGT_TRK.sha256")
  if [ "$got" = "$CARD_SHA" ] && [ "$filesha" = "$CARD_SHA" ]; then say "check (a) PASS: card sha256 $got"; else FAILS="$FAILS (a) card sha256 $got / file $filesha != frozen $CARD_SHA;"; fi
  # (b) the exported launch_gate registers the three profiles as mintable
  vagt_env
  if stubbed b; then say "check (b) STUBBED (DRY_STUB)"; else
    rb=$(cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD $CH/check_b.py 2>&1 | grep -a ZZVAGT_B_ | tail -1)
    case "$rb" in ZZVAGT_B_OK*) say "check (b) PASS: ${rb:0:200}";; *) FAILS="$FAILS (b) ${rb:-launch_gate import produced no verdict};";; esac
  fi
  # (c) the VAGT build files in the export are identical to the landed source
  if stubbed c; then say "check (c) STUBBED (DRY_STUB)"; else
    rc=$(CUDA_VISIBLE_DEVICES=-1 $PYD -I $CH/check_c.py "$BUILD" "$TIP/$VDIR" 2>&1 | grep -a "ZZVAGT_C_\|^WARN" | tr '\n' ' ')
    case "$rc" in *ZZVAGT_C_OK*) say "check (c) PASS: ${rc:0:200}";; *) FAILS="$FAILS (c) ${rc:-no verdict};";; esac
  fi
  [ -n "$FAILS" ] && die "START GATE: $FAILS"
  # the two data lists the argv names, from the VDAC-TRK sources, verified by sha256 (the trainer and the token pin them again)
  stage_input() {   # name src pinned-sha256
    local have; have=$(sha256sum "$2" | cut -d' ' -f1)
    [ "$have" = "$3" ] || die "$2 sha256 $have != pinned $3"
    if [ "$DRY" = 1 ]; then dry "cp $2 $RUN/inputs/$1"; else cp "$2" "$RUN/inputs/$1"; fi
  }
  stage_input HC40.txt "$HC40_SRC" $HC40_SHA
  stage_input POOL50_logs.txt "$POOL_SRC" $POOL_SHA
  [ -f "$C1" ] || die "C1 checkpoint $C1 is absent"
  # ship manifest (as the VDAC-TRK mint): binds the exported tree to the commit
  if [ "$DRY" = 1 ]; then dry "(cd $PKG/refe && $PYD launch_gate.py ship-manifest --pkg $PKG --commit $COMMIT --git-dir $MIRROR/.git --repo-prefix \"$PKR/\" --out $PKG/SHIP_MANIFEST.json)  # must print ZZSHIP_OK"
  elif [ ! -f "$PKG/SHIP_MANIFEST.json" ]; then
    memgate ship
    (cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py ship-manifest --pkg "$PKG" --commit $COMMIT --git-dir $MIRROR/.git --repo-prefix "$PKR/" --out "$PKG/SHIP_MANIFEST.json") > $RUN/logs/ship.log 2>&1
    grep -aq ZZSHIP_OK $RUN/logs/ship.log || die "ship-manifest not ZZSHIP_OK: $(tail -2 $RUN/logs/ship.log | tr '\n' ' ' | cut -c1-300)"
  fi
  # the registered argv against the EXPORTED vagt_gate (exact flag set, pinned values) and the card's numbers
  if stubbed argv; then say "argv check against the exported gate STUBBED; running it against the local build instead"; AV=$BUILD; else AV="$TIP/$VDIR"; fi
  ra=$(cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 VAGT_DIR="$AV" $PYD $CH/argv_tool.py check 2>&1 | tr '\n' ' ')
  case "$ra" in *ZZVAGT_ARGV_OK*) say "argv check PASS: ${ra:0:200}";; *) die "argv cross-check FAILED: ${ra:0:400}";; esac
  if [ "$DRY" = 1 ]; then say "DRY: START GATE would write START_GATE.DONE"; else date -u +%FT%TZ > $M/START_GATE.DONE; say "START GATE DONE (commit $COMMIT)"; fi
fi
vagt_env
COMMIT=${COMMIT:-$(cat $RUN/tip.commit 2>/dev/null)}
VDIR=${VDIR:-$(grep -m1 '^VAGT_DIR=' $RUN/inputs/TIP_COMMIT 2>/dev/null | cut -d= -f2- | tr -d '\r')}; VDIR=${VDIR:-$PKR/refe}
VAGT_ABS="$TIP/$VDIR"

# ============================================================ 2. MINT (one launch-gate run per arm; GPU lock for G-LIVE; MINT_CPU=1 -> CPU, no lock)
if [ ! -f $M/MINT.DONE ]; then
  rc_all=0
  for arm in $ARMS; do
    P=$(prof_for $arm); G=$RUN/gate_$arm; ARGS=$(args_for $arm)
    [ -f $M/MINT_$arm.FAILED ] && die "MINT_$arm.FAILED present from an earlier run: $(cat $M/MINT_$arm.FAILED)"
    [ -f $M/MINT_$arm.DONE ] && { say "MINT $arm: DONE marker, skip"; continue; }
    if ls $G/PASS_*.json > /dev/null 2>&1; then say "MINT $arm: token exists, skip"; date -u +%FT%TZ > $M/MINT_$arm.DONE; continue; fi
    if [ "$DRY" = 1 ]; then
      memgate mint_$arm
      dry "(cd $PKG/refe && $PYD launch_gate.py refusals --profile $P --args \"<argv/$arm.json>\" > $G.refusals.log)"
      dry "take_lock mint_$arm   # unless MINT_CPU=1; holder $(cat "$LOCK" 2>/dev/null | cut -c1-80); chain_active mark $( [ -e "$MARK" ] && echo PRESENT || echo absent)"
      dry "(cd $PKG/refe && $PYD launch_gate.py run --profile $P --pkg $PKG --args \"<argv/$arm.json>\" --out-dir $G > $G.log)  # then require $G/PASS_*.json -> MINT_$arm.DONE"
      dry "release_lock"
      continue
    fi
    memgate mint_$arm
    (cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py refusals --profile $P --args "$ARGS" > $G.refusals.log 2>&1); say "MINT $arm refusals rc $?"
    if [ "${MINT_CPU:-0}" = 1 ]; then GENV="-1"; else take_lock "mint_$arm"; GENV=""; fi
    say "MINT $arm gate run start (CUDA_VISIBLE_DEVICES='${GENV}')"
    if [ -n "$GENV" ]; then export CUDA_VISIBLE_DEVICES=$GENV; else unset CUDA_VISIBLE_DEVICES; fi
    # G-SUITE runs `sys.executable -m pytest` and driverl-eval has no pytest (MINT s0 2026-11-30: "No module named pytest"): a pure-python
    # side folder (pytest 9.1.1, pluggy 1.6.0, iniconfig 2.3.0 copied from the tanitad venv) on PYTHONPATH, never an install into driverl-eval.
    [ -f "C:/Users/Admin/pyt_drl/pytest/__init__.py" ] || die "pytest side folder C:/Users/Admin/pyt_drl missing (G-SUITE needs it)"
    (cd "$PKG/refe" && PYTHONPATH='C:\Users\Admin\pyt_drl' $PYD launch_gate.py run --profile $P --pkg "$PKG" --args "$ARGS" --out-dir "$G" > $G.log 2>&1)
    rc=$?
    unset CUDA_VISIBLE_DEVICES; [ "${MINT_CPU:-0}" = 1 ] || release_lock
    if ls $G/PASS_*.json > /dev/null 2>&1; then
      say "MINT $arm PASS: $(ls $G/PASS_*.json | head -1) (run rc $rc)"; date -u +%FT%TZ > $M/MINT_$arm.DONE
    else
      say "MINT $arm NOT PASS (rc $rc): see $G.log"; echo "rc $rc" > $M/MINT_$arm.FAILED; rc_all=1
    fi
  done
  [ $rc_all -eq 0 ] || die "a launch gate is not PASS: $(ls $M/MINT_*.FAILED 2>/dev/null | tr '\n' ' ')"
  [ "$DRY" = 1 ] || { date -u +%FT%TZ > $M/MINT.DONE; say "MINT DONE: three tokens"; }
fi

# ============================================================ 3. wait for VDAC-TRK to release the GPU for good (its CHAIN.DONE or CHAIN.FAILED; read only)
# NOTE: the brief names TRAIN_shuf.DONE; VDAC-TRK trains s0, shuf, s1 and then dumps on the GPU, so TRAIN_shuf.DONE is NOT its last GPU use. CHAIN.DONE/CHAIN.FAILED is.
# inputs/SKIP_VDAC_WAIT (written by the MM) overrides.
vdac_free() { [ -f $VDAC_MARK/CHAIN.DONE ] || [ -f $VDAC_MARK/CHAIN.FAILED ] || [ -f $RUN/inputs/SKIP_VDAC_WAIT ]; }
if [ "$DRY" = 1 ]; then
  say "VDAC-TRK markers: $(ls $VDAC_MARK 2>/dev/null | tr '\n' ' ') -> GPU released for good: $(vdac_free && echo YES || echo NO, the real chain would wait)"
  say "GPU lock now: $(cat "$LOCK" 2>/dev/null | cut -c1-100) | chain_active mark: $( [ -e "$MARK" ] && echo PRESENT || echo absent)"
else
  [ -d $VDAC_MARK ] || [ -f $RUN/inputs/SKIP_VDAC_WAIT ] || die "VDAC-TRK marker dir $VDAC_MARK does not exist (write $RUN/inputs/SKIP_VDAC_WAIT to override)"
  until vdac_free; do say "waiting for VDAC-TRK to release the GPU (CHAIN.DONE / CHAIN.FAILED in $VDAC_MARK): markers $(ls $VDAC_MARK | tr '\n' ' ' | cut -c1-200)"; sleep 300; done
  say "VDAC-TRK released the GPU"
fi
if [ -f $VDAC_MARK/FRAMES_VERIFY.DONE ]; then say "frames verified by the VDAC-TRK chain (FRAMES_VERIFY.DONE)"; elif [ "$DRY" = 1 ] || [ -f $RUN/inputs/SKIP_VDAC_WAIT ]; then say "NOTE: no FRAMES_VERIFY.DONE (DRY or SKIP override)"; else die "POOL50 frames were never verified (no $VDAC_MARK/FRAMES_VERIFY.DONE): the head would train on unchecked frames"; fi

# ============================================================ 4. train + zero-grad gate per arm
for arm in $ARMS; do
  P=$(prof_for $arm); ARGS=$(args_for $arm)
  if [ ! -f $M/TRAIN_$arm.DONE ]; then
    [ -f $M/TRAIN_$arm.FAILED ] && die "TRAIN_$arm.FAILED present from an earlier run"
    [ -e $RUN/train_$arm ] && [ -n "$(ls -A $RUN/train_$arm 2>/dev/null)" ] && die "$RUN/train_$arm is not empty and has no DONE marker (a run never writes over another): inspect it"
    if [ "$DRY" = 1 ]; then
      TOKN=$(ls $RUN/gate_$arm/PASS_*.json 2>/dev/null | head -1)
      memgate train_$arm
      dry "take_lock train_$arm"
      dry "(cd $VAGT_ABS && TANITAD_REFE_PKG=$PKG/refe TANITAD_STACK=$TIP/stack TANITAD_VAGT_GATE_TOKEN=${TOKN:-$RUN/gate_$arm/PASS_<sha>.json} $PYD vagt_train.py $ARGS > $RUN/logs/train_$arm.log)"
      dry "release_lock; require rc 0 and $RUN/train_$arm/done.json with trunk_unchanged true -> TRAIN_$arm.DONE"
      dry "CUDA_VISIBLE_DEVICES=-1 $PYD $CH/vagt_zerograd.py --train-dir $RUN/train_$arm --out $RUN/train_$arm/zerograd.json  -> ZG_$arm.DONE"
      continue
    fi
    TOK=$(ls $RUN/gate_$arm/PASS_*.json 2>/dev/null | head -1); [ -n "$TOK" ] || die "no PASS token for $arm"
    memgate train_$arm
    take_lock "train_$arm"
    memgate train_$arm
    say "TRAIN $arm start (token $TOK)"
    ( cd "$VAGT_ABS" && TANITAD_VAGT_GATE_TOKEN="$TOK" $PYD vagt_train.py $ARGS > $RUN/logs/train_$arm.log 2>&1 )
    rc=$?
    release_lock
    if [ $rc -ne 0 ] || [ ! -f $RUN/train_$arm/done.json ]; then echo "rc $rc" > $M/TRAIN_$arm.FAILED; die "TRAIN $arm rc $rc: $(tail -2 $RUN/logs/train_$arm.log | tr '\n' ' ' | cut -c1-300)"; fi
    grep -aq '"trunk_unchanged": true' $RUN/train_$arm/done.json || { echo "trunk changed" > $M/TRAIN_$arm.FAILED; die "TRAIN $arm: done.json does not say trunk_unchanged true"; }
    date -u +%FT%TZ > $M/TRAIN_$arm.DONE; say "TRAIN $arm DONE: $(grep -a ZZVAGT_TRAIN_DONE $RUN/logs/train_$arm.log | tail -1)"
  fi
  if [ ! -f $M/ZG_$arm.DONE ]; then
    CUDA_VISIBLE_DEVICES=-1 $PYD $CH/vagt_zerograd.py --train-dir $RUN/train_$arm --out $RUN/train_$arm/zerograd.json > $RUN/logs/zg_$arm.log 2>&1
    if [ $? -ne 0 ]; then echo "see zg_$arm.log" > $M/ZG_$arm.FAILED; die "ZEROGRAD gate FAILED for $arm: $(grep -a ZZVAGTZG $RUN/logs/zg_$arm.log | cut -c1-300)"; fi
    date -u +%FT%TZ > $M/ZG_$arm.DONE; say "ZEROGRAD $arm: $(grep -a ZZVAGTZG $RUN/logs/zg_$arm.log | cut -c1-200)"
  fi
done
if [ "$DRY" = 1 ]; then say "DRY complete: nothing minted, locked or trained"; exit 0; fi
date -u +%FT%TZ > $M/CHAIN.DONE; say "CHAIN DONE (three heads trained + zero-grad PASS: $RUN/train_{s0,s1,shuf}/vagt_head.pt; dumps and the read are a later driver)"
