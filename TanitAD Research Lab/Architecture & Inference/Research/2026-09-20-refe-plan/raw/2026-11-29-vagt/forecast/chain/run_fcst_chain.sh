#!/bin/bash
# VAGT-FORECAST (HF) GPU chain (MM build agent 2026-12-02), modelled on vagt/chain/run_vagt_chain.sh.  Resumable by markers in $RUN/markers (F:/vagt_fcst_run).  Log: $RUN/CHAIN.log (UTC).
# Order: 1 START GATE (TIP_COMMIT -> export -> (a) three cards' sha, (b) the three HF profiles registered AND mintable, (c) forecast build files identical -> data paths -> ship-manifest -> argv cross-check)
#        2 MINT three launch-gate PASS tokens (s0, s1, rep; MINT_CPU=1 default: CPU, no lock; MINT_CPU=0: GPU lock held for G-LIVE)
#        3 wait for the GPU dump sequencer (mm/seq/after_shuf_seq.DONE)
#        4 per arm: memgate + GPU lock + train (own PASS token) + post-train asserts + ZG gate (zg_forecast + new-parameter non-zero-gradient assert) -> CHAIN.DONE.  Dumps / the read are NOT here.
# Markers: START_GATE.DONE | MINT_<arm>.DONE/.FAILED | MINT.DONE | SEQ_WAIT.DONE | TRAIN_<arm>.DONE/.FAILED | ZG_<arm>.DONE/.FAILED | CHAIN.DONE | CHAIN.FAILED
# DRY=1 (also DRY_TIP=<existing export dir>, DRY_STUB=b,c,argv): runs every check, runs the python steps with --help / refusals, PRINTS (never runs) the mint / lock / train commands, RUN = chain/dry/run.
source E:/Projects/TanitAD-artifacts/vagt/forecast/chain/fcst_env.sh
set -u
M=$RUN/markers
STUB=${DRY_STUB:-}
MINT_CPU=${MINT_CPU:-1}
stubbed() { [ "$DRY" = 1 ] || return 1; case ",$STUB," in *",$1,"*) return 0;; esac; return 1; }
die() { echo "$1 $(date -u +%FT%TZ)" > $M/CHAIN.FAILED; say "CHAIN FAILED: $1"; echo "CHAIN FAILED: $1"; exit 1; }
if [ "$DRY" != 1 ]; then
  ( set -o noclobber; echo $$ > "$RUN/chain.running" ) 2> /dev/null || { echo "another forecast chain is running or died without cleanup ($RUN/chain.running = $(cat $RUN/chain.running 2>/dev/null)); verify with Get-CimInstance Win32_Process, then delete that file"; exit 9; }
  trap 'release_lock; rm -f "$RUN/chain.running"' EXIT
fi
say "CHAIN start pid $$ DRY=$DRY RUN=$RUN MINT_CPU=$MINT_CPU ARMS='$ARMS'"
[ -f $M/CHAIN.FAILED ] && { echo "CHAIN.FAILED present: $(cat $M/CHAIN.FAILED). Inspect, then delete it to resume."; exit 1; }

# ============================================================ 1. START GATE
if [ ! -f $M/START_GATE.DONE ]; then
  TC=$RUN/inputs/TIP_COMMIT
  if [ ! -f $TC ]; then
    if [ "$DRY" = 1 ]; then say "DRY: $TC absent -> the real chain would poll every 60 s"; echo "DRY: no TIP_COMMIT"; exit 3; fi
    say "waiting for $TC (the MM writes it after landing mintable_hf.patch)"
    until [ -f $TC ]; do sleep 60; done
    sleep 5
  fi
  COMMIT=$(grep -m1 -oE '^[0-9a-f]{40}' $TC); [ -n "$COMMIT" ] || die "TIP_COMMIT has no 40-hex commit on its first line"
  say "START GATE: commit $COMMIT"
  [ "$(git -C $MIRROR cat-file -t $COMMIT 2>/dev/null)" = commit ] || die "commit $COMMIT is not a commit object in the mirror $MIRROR (git fetch it first)"
  if [ "$DRY" != 1 ] && [ -f $RUN/tip.commit ] && [ "$(cat $RUN/tip.commit)" != "$COMMIT" ]; then die "export in $TIP is of $(cat $RUN/tip.commit), TIP_COMMIT says $COMMIT: move $TIP aside (it is this chain's own scratch)"; fi
  if [ "$DRY" = 1 ]; then
    [ -n "${DRY_TIP:-}" ] && say "DRY: rehearsing on the existing export $TIP (no export, no tip.commit)" || dry "git -C $MIRROR -c core.autocrlf=false archive $COMMIT <refe splits code eval stack/tanitad> | tar -x -C $TIP"
  elif [ ! -f "$PKG/SHIP_MANIFEST.json" ] && [ ! -f $RUN/tip.commit ]; then
    memgate export
    [ -e "$TIP" ] && rm -rf "${TIP:?}"      # a partial export of this chain's own earlier attempt (no tip.commit): its own scratch
    mkdir -p "$TIP"
    git -C $MIRROR -c core.autocrlf=false archive $COMMIT "$PKR/refe" "$PKR/splits" "$PKR/code" "$PKR/eval" "stack/tanitad" | tar -x -C "$TIP" || die "export of $COMMIT failed"
    echo $COMMIT > $RUN/tip.commit
  fi
  [ -d "$PKG/refe" ] || die "no refe/ in the export $PKG"
  FAILS=""
  # (a) the three frozen cards (file sha256 = the pinned value = the .sha256 next to each)
  for pair in "PREREG_VAGT_FORECAST:$CARD_SHA" "ERRATUM_1_FORECAST:$ERR1_SHA" "ERRATUM_2_FORECAST:$ERR2_SHA"; do
    nm=${pair%%:*}; want=${pair##*:}
    got=$(sha256sum "$FCARD_DIR/$nm.md" | cut -d' ' -f1); filesha=$(head -1 "$FCARD_DIR/$nm.sha256" | cut -d" " -f1)
    if [ "$got" = "$want" ] && [ "$filesha" = "$want" ]; then say "check (a) PASS: $nm sha256 ${got:0:16}"; else FAILS="$FAILS (a) $nm sha256 $got / file $filesha != frozen $want;"; fi
  done
  fcst_env
  # (b) the exported launch_gate.py registers the three HF profiles as mintable
  if stubbed b; then say "check (b) STUBBED (DRY_STUB)"; else
    rb=$(cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD $CH/check_b.py 2>&1 | grep -a ZZFCST_B_ | tail -1)
    case "$rb" in ZZFCST_B_OK*) say "check (b) PASS: ${rb:0:200}";; *) FAILS="$FAILS (b) ${rb:-launch_gate import produced no verdict};";; esac
  fi
  # (c) the forecast build files in the export are identical to the landed source
  if stubbed c; then say "check (c) STUBBED (DRY_STUB)"; else
    rc=$(CUDA_VISIBLE_DEVICES=-1 $PYD -I $CH/check_c.py "$FBUILD" "$ART/vagt/chain" "$PKG/refe" 2>&1 | grep -a "ZZFCST_C_\|^WARN" | tr '\n' ' ')
    case "$rc" in *ZZFCST_C_OK*) say "check (c) PASS: ${rc:0:200}";; *) FAILS="$FAILS (c) ${rc:-no verdict};";; esac
  fi
  # (d) data paths (absence at one path is not absence: the message names the path; the MM probes a second before concluding)
  chk() { [ -e "$1" ] || FAILS="$FAILS (d) missing $2: $1;"; }
  chk "$C1" "C1 checkpoint"; chk "$FIDX" "frame index"; chk "F:/vdactrk_meta/calib_table_564.json" "calib table"; chk "F:/vdactrk_frames" "POOL50 frame store"
  chk "$ART/agentlab/label_store" "label store"; chk "$ART/agentlab/hc40/label_store" "HC40 pickle label store (history ego of the 27 no-DB logs)"
  chk "F:/vdactrk_frames/_fetch/logs_nodb.txt" "no-DB log list"; chk "F:/vdactrk_frames/_fetch/meta" "no-DB pickle order meta"; chk "E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits" "nuPlan DB root (history ego)"
  chk "$HC40_SRC" "HC40 list"; chk "$POOL_SRC" "POOL50 list"; chk "$PKG/refe/HF_POOL_KEYS.txt" "HF_POOL_KEYS in the export"; chk "$PYT_SIDE/pytest/__init__.py" "pytest side folder (G-SUITE)"
  chk "$PKG/refe/tests/test_forecast_train.py" "forecast tests in the export (G-SUITE)"; chk "$REFE_BACKBONE_ROOT" "backbone root"
  fsha=$(sha256sum "$FIDX" 2>/dev/null | cut -d' ' -f1); [ "$fsha" = "eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674" ] || FAILS="$FAILS (d) frame index sha256 $fsha;"
  ksha=$(sha256sum "$PKG/refe/HF_POOL_KEYS.txt" 2>/dev/null | cut -d' ' -f1); [ "$ksha" = "$HFKEYS_SHA" ] || FAILS="$FAILS (d) exported HF_POOL_KEYS.txt sha256 $ksha != $HFKEYS_SHA;"
  [ "$DRY" = 1 ] || { csha=$(sha256sum "$C1" | cut -d' ' -f1); [ "$csha" = "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4" ] || FAILS="$FAILS (d) C1 sha256 $csha;"; }
  [ -n "$FAILS" ] && die "START GATE: $FAILS"
  say "check (d) PASS: data paths present, frame index and HF_POOL_KEYS sha256 match"
  # the three data lists the argv names, staged into inputs/ and verified by sha256 (the trainer and the token pin them again)
  stage_input() {   # name src pinned-sha256
    local have; have=$(sha256sum "$2" | cut -d' ' -f1)
    [ "$have" = "$3" ] || die "$2 sha256 $have != pinned $3"
    if [ "$DRY" = 1 ]; then dry "cp $2 $RUN/inputs/$1"; else cp "$2" "$RUN/inputs/$1"; fi
  }
  stage_input HC40.txt "$HC40_SRC" $HC40_SHA
  stage_input POOL50_logs.txt "$POOL_SRC" $POOL_SHA
  stage_input HF_POOL_KEYS.txt "$PKG/refe/HF_POOL_KEYS.txt" $HFKEYS_SHA
  # ship manifest (binds the exported tree to the commit)
  if [ "$DRY" = 1 ]; then
    dry "(cd $PKG/refe && $PYD launch_gate.py ship-manifest --pkg $PKG --commit $COMMIT --git-dir $MIRROR/.git --repo-prefix \"$PKR/\" --out $PKG/SHIP_MANIFEST.json)  # must print ZZSHIP_OK"
    (cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py ship-manifest --help > $RUN/logs/dry_ship_help.log 2>&1); say "DRY: launch_gate.py ship-manifest --help rc $?"
  elif [ ! -f "$PKG/SHIP_MANIFEST.json" ]; then
    memgate ship
    (cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py ship-manifest --pkg "$PKG" --commit $COMMIT --git-dir $MIRROR/.git --repo-prefix "$PKR/" --out "$PKG/SHIP_MANIFEST.json") > $RUN/logs/ship.log 2>&1
    grep -aq ZZSHIP_OK $RUN/logs/ship.log || die "ship-manifest not ZZSHIP_OK: $(tail -2 $RUN/logs/ship.log | tr '\n' ' ' | cut -c1-300)"
  fi
  # the registered argv against the EXPORTED vagt_gate (exact flag set, pinned values, mintable) and the card's numbers; the three arms differ in one lever each
  if stubbed argv; then say "argv check against the exported gate STUBBED; running it against the rehearsal export instead"; AV="$PKG/refe"; else AV="$PKG/refe"; fi
  ra=$(cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 VAGT_DIR="$AV" $PYD -I $CH/fcst_argv_tool.py check 2>&1 | tr '\n' ' ')
  case "$ra" in *ZZFCST_ARGV_OK*) say "argv check PASS: ${ra:0:200}";; *) die "argv cross-check FAILED: ${ra:0:400}";; esac
  if [ "$DRY" = 1 ]; then say "DRY: START GATE would write START_GATE.DONE"; else date -u +%FT%TZ > $M/START_GATE.DONE; say "START GATE DONE (commit $COMMIT)"; fi
fi
fcst_env
COMMIT=${COMMIT:-$(cat $RUN/tip.commit 2>/dev/null)}

# ============================================================ 2. MINT (one launch-gate run per arm; MINT_CPU=1 -> CPU, no lock; MINT_CPU=0 -> GPU lock for G-LIVE)
if [ ! -f $M/MINT.DONE ]; then
  rc_all=0
  for arm in $ARMS; do
    P=$(prof_for $arm); G=$RUN/gate_$arm; ARGS=$(args_for $arm)
    [ -f $M/MINT_$arm.FAILED ] && die "MINT_$arm.FAILED present from an earlier run: $(cat $M/MINT_$arm.FAILED)"
    [ -f $M/MINT_$arm.DONE ] && { say "MINT $arm: DONE marker, skip"; continue; }
    if ls $G/PASS_*.json > /dev/null 2>&1; then say "MINT $arm: token exists, skip"; date -u +%FT%TZ > $M/MINT_$arm.DONE; continue; fi
    if [ "$DRY" = 1 ]; then
      memgate mint_$arm
      (cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py refusals --profile $P --args "$ARGS" > $G.refusals.log 2>&1); say "DRY: MINT $arm refusals (REAL, CPU, read-only) rc $?: $(tail -c 200 $G.refusals.log | tr '\n' ' ')"
      (cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py run --help > $RUN/logs/dry_run_help.log 2>&1); say "DRY: launch_gate.py run --help rc $?"
      dry "take_lock mint_$arm   # only if MINT_CPU=0 (now $MINT_CPU); holder $(cat "$LOCK" 2>/dev/null | cut -c1-80); chain_active mark $( [ -e "$MARK" ] && echo PRESENT || echo absent)"
      dry "(cd $PKG/refe && PYTHONPATH=$PYT_SIDE CUDA_VISIBLE_DEVICES=$([ "$MINT_CPU" = 1 ] && echo -1 || echo '<unset>') $PYD launch_gate.py run --profile $P --pkg $PKG --args \"<argv/$arm.json>\" --out-dir $G > $G.log)  # then require $G/PASS_*.json -> MINT_$arm.DONE"
      dry "release_lock (MINT_CPU=0 only)"
      continue
    fi
    memgate mint_$arm
    (cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD launch_gate.py refusals --profile $P --args "$ARGS" > $G.refusals.log 2>&1); say "MINT $arm refusals rc $?"
    if [ "$MINT_CPU" = 1 ]; then GENV="-1"; else take_lock "mint_$arm"; GENV=""; fi
    say "MINT $arm gate run start (CUDA_VISIBLE_DEVICES='${GENV}')"
    if [ -n "$GENV" ]; then export CUDA_VISIBLE_DEVICES=$GENV; else unset CUDA_VISIBLE_DEVICES; fi
    # G-SUITE runs `sys.executable -m pytest` and driverl-eval has no pytest: the pure-python side folder on PYTHONPATH, never an install into driverl-eval (VAGT MINT s0 2026-11-30)
    [ -f "$PYT_SIDE/pytest/__init__.py" ] || die "pytest side folder $PYT_SIDE missing (G-SUITE needs it)"
    (cd "$PKG/refe" && PYTHONPATH="$(cygpath -w "$PYT_SIDE")" $PYD launch_gate.py run --profile $P --pkg "$PKG" --args "$ARGS" --out-dir "$G" > $G.log 2>&1)
    rc=$?
    unset CUDA_VISIBLE_DEVICES; [ "$MINT_CPU" = 1 ] || release_lock
    if ls $G/PASS_*.json > /dev/null 2>&1; then
      say "MINT $arm PASS: $(ls $G/PASS_*.json | head -1) (run rc $rc)"; date -u +%FT%TZ > $M/MINT_$arm.DONE
    else
      say "MINT $arm NOT PASS (rc $rc): see $G.log"; echo "rc $rc" > $M/MINT_$arm.FAILED; rc_all=1
    fi
  done
  [ $rc_all -eq 0 ] || die "a launch gate is not PASS: $(ls $M/MINT_*.FAILED 2>/dev/null | tr '\n' ' ')"
  [ "$DRY" = 1 ] || { date -u +%FT%TZ > $M/MINT.DONE; say "MINT DONE: tokens for $ARMS"; }
fi

# ============================================================ 3. wait for the GPU dump sequencer (mm/seq/after_shuf_seq.sh writes after_shuf_seq.DONE as its last line)
# inputs/SKIP_SEQ_WAIT (an empty file the MM creates) skips the wait.  The GPU lock still decides who runs: ENS keeps priority through the chain_active mark.
if [ ! -f $M/SEQ_WAIT.DONE ]; then
  if [ "$DRY" = 1 ]; then
    say "sequencer marker $SEQ_DONE: $( [ -f $SEQ_DONE ] && echo PRESENT || echo 'absent -> the real chain would wait (poll 120 s)')"
    say "GPU lock now: $(cat "$LOCK" 2>/dev/null | cut -c1-100) | chain_active mark: $( [ -e "$MARK" ] && echo PRESENT || echo absent)"
  else
    until [ -f $SEQ_DONE ] || [ -f $RUN/inputs/SKIP_SEQ_WAIT ]; do say "waiting for the dump sequencer ($SEQ_DONE); tail: $(tail -1 $ART/mm/seq/after_shuf_seq.log 2>/dev/null | cut -c1-160)"; sleep 120; done
    say "dump sequencer finished (or SKIP_SEQ_WAIT)"; date -u +%FT%TZ > $M/SEQ_WAIT.DONE
  fi
fi

# ============================================================ 4. train + zero-grad gate per arm
for arm in $ARMS; do
  P=$(prof_for $arm); ARGS=$(args_for $arm); MODE=$([ "$arm" = rep ] && echo repeat || echo true)
  if [ ! -f $M/TRAIN_$arm.DONE ]; then
    [ -f $M/TRAIN_$arm.FAILED ] && die "TRAIN_$arm.FAILED present from an earlier run"
    [ -e $RUN/train_$arm ] && [ -n "$(ls -A $RUN/train_$arm 2>/dev/null)" ] && die "$RUN/train_$arm is not empty and has no DONE marker (a run never writes over another): inspect it"
    if [ "$DRY" = 1 ]; then
      TOKN=$(ls $RUN/gate_$arm/PASS_*.json 2>/dev/null | head -1)
      memgate train_$arm
      (cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD forecast_train.py --help > $RUN/logs/dry_train_help_$arm.log 2>&1); say "DRY: forecast_train.py --help rc $? ($(grep -c -- '--vagt-hist' $RUN/logs/dry_train_help_$arm.log) lines name a --vagt-hist flag)"
      dry "take_lock train_$arm"
      dry "(cd $PKG/refe && TANITAD_REFE_PKG=$PKG/refe TANITAD_STACK=$TIP/stack TANITAD_VAGT_GATE_TOKEN=${TOKN:-$RUN/gate_$arm/PASS_<sha>.json} $PYD forecast_train.py $ARGS > $RUN/logs/train_$arm.log)"
      dry "release_lock; require rc 0, done.json, then train_assert.py $RUN/train_$arm $MODE (levers as BUILT, 3,892 updates, trunk_unchanged) -> TRAIN_$arm.DONE"
      dry "(cd $PKG/refe && CUDA_VISIBLE_DEVICES=-1 $PYD zg_forecast.py --train-dir $RUN/train_$arm --out $RUN/train_$arm/zerograd.json) then $PYD -I $CH/zg_assert.py (e_time, w_ego.weight, w_ego.bias non-zero exp_avg)  -> ZG_$arm.DONE"
      continue
    fi
    TOK=$(ls $RUN/gate_$arm/PASS_*.json 2>/dev/null | head -1); [ -n "$TOK" ] || die "no PASS token for $arm"
    memgate train_$arm
    take_lock "train_$arm"
    memgate train_$arm
    say "TRAIN $arm start (token $TOK)"
    ( cd "$PKG/refe" && TANITAD_VAGT_GATE_TOKEN="$TOK" $PYD forecast_train.py $ARGS > $RUN/logs/train_$arm.log 2>&1 )
    rc=$?
    release_lock
    if [ $rc -ne 0 ] || [ ! -f $RUN/train_$arm/done.json ]; then echo "rc $rc" > $M/TRAIN_$arm.FAILED; die "TRAIN $arm rc $rc: $(tail -2 $RUN/logs/train_$arm.log | tr '\n' ' ' | cut -c1-300)"; fi
    ta=$($PYD -I $CH/train_assert.py $RUN/train_$arm $MODE 2>&1 | tr '\n' ' ')
    case "$ta" in *ZZFCST_TRAIN_OK*) ;; *) echo "assert: $ta" > $M/TRAIN_$arm.FAILED; die "TRAIN $arm post-train assert: ${ta:0:400}";; esac
    date -u +%FT%TZ > $M/TRAIN_$arm.DONE; say "TRAIN $arm DONE: $(grep -a ZZVAGT_TRAIN_DONE $RUN/logs/train_$arm.log | tail -1) | ${ta:0:200}"
  fi
  if [ ! -f $M/ZG_$arm.DONE ]; then
    (cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD zg_forecast.py --train-dir $RUN/train_$arm --out $RUN/train_$arm/zerograd.json > $RUN/logs/zg_$arm.log 2>&1)
    zrc=$?
    za=$($PYD -I $CH/zg_assert.py $RUN/train_$arm/zerograd.json 2>&1 | tr '\n' ' ')
    if [ $zrc -ne 0 ]; then echo "see zg_$arm.log" > $M/ZG_$arm.FAILED; die "ZEROGRAD gate FAILED for $arm: $(grep -a ZZFORECASTZG $RUN/logs/zg_$arm.log | cut -c1-300)"; fi
    case "$za" in *ZZFCST_ZGA_OK*) ;; *) echo "assert: $za" > $M/ZG_$arm.FAILED; die "ZEROGRAD assert FAILED for $arm: ${za:0:400}";; esac
    date -u +%FT%TZ > $M/ZG_$arm.DONE; say "ZEROGRAD $arm: $(grep -a ZZFORECASTZG $RUN/logs/zg_$arm.log | cut -c1-200) | ${za:0:200}"
  fi
done
if [ "$DRY" = 1 ]; then
  (cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD zg_forecast.py --help > $RUN/logs/dry_zg_help.log 2>&1); say "DRY: zg_forecast.py --help rc $?"
  (cd "$PKG/refe" && CUDA_VISIBLE_DEVICES=-1 $PYD zg_forecast.py --selftest > $RUN/logs/dry_zg_selftest.log 2>&1); say "DRY: zg_forecast.py --selftest (REAL, CPU, tiny) rc $?: $(tail -1 $RUN/logs/dry_zg_selftest.log)"
  say "DRY complete: nothing minted, locked or trained"; exit 0
fi
date -u +%FT%TZ > $M/CHAIN.DONE; say "CHAIN DONE (heads trained + zero-grad PASS: $RUN/train_{s0,s1,rep}/vagt_head.pt; dumps and the read are a later driver)"
