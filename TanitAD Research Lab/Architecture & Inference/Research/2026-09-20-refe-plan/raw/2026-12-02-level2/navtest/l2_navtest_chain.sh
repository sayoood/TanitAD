#!/bin/bash
# LEVEL 2 NAVTEST READ chain (PREREG_LEVEL2.md 4.2 / 5 / 6; AMENDMENT_1 sec 2.6).  Build agent 2026-12-03.  NOT LAUNCHED on real data by its author.  Run dir $RUN (= F:/l2_run); this chain's own dir $RUN/navtest.
# Order: 0 WAIT   chain B's CHAIN.DONE (train + OOF + cv_select_{s0,s1,red}.json); REFUSES on CHAIN.FAILED
#        1 GATE   l2_nav_arms.py gate: is L2_s0 CV-eligible?  NO  -> NULL_CV.DONE + the reader's NULL-CV verdict, EXIT 0, NAVTEST IS NEVER OPENED (no seam, no table, no frame).
#        2 START  checks: sealed pins (C1 ckpt, banked C1 seam / proposals / CSV / tables), the two chosen step files, PRECISION.json, this build's CODE.sha256, no HOLD / GAP
#        3 SEAM   (GPU, memgate + the dev-box GPU lock INSIDE l2_nav_seam.py as ens_run_seam does) ONE C1 forward per navtest token + id / L2_s0 / L2_s1 scorers on the same set   -> SEAM.DONE
#        4 ARMS   (CPU) CTRL-DET (bit equality with the banked C1 seam), identity control, picks (float32 argmax of agg32), arm seams stage2_l2_s0 / l2_s1   -> ARMS.DONE | ARMS.FAILED (stage FAILS = INVALID)
#        5 SCORE  (CPU) the pinned harness on each arm seam (eval/stage2_sft.py, which only scores when the seam exists)                                  -> SCORE_s0.DONE SCORE_s1.DONE
#        6 READ   (CPU) convert -> tactical -> strategic -> pass-1 -> identity (CTRL-T b) -> p5c_families for L2_s0 vs C1, then l2_navtest_read.py       -> READ.DONE ; CHAIN.DONE
# Markers $W/markers.  Knobs: $RUN/inputs/HOLD (brake: waits before each stage that loads the box) | mm/seq/V8PROOF_GAP_OK without V8PROOF_GAP_DONE (the MM's GPU-control window: STARTS NOTHING) | DRY=1.
# DRY=1: checks run; state-changing / GPU / long commands are PRINTED; DRY_STUB=<csv of seam,score>: run the fixture's fake seam / fake harness instead (CPU, 20 tokens).  L2N_CONFIG / L2N_DATA / L2N_EXPECT_N redirect paths for the fixture.
# Compute (ESTIMATED unless marked): seam = C1 forward over 12,146 tokens.  MEASURED banked C1 seam: 17,658 s = 4.9 h (stage2_p5c_c1.report.json "seconds"); the card's "~3.5 GPU-h" is ESTIMATED and looks LOW against it.
#   The three small scorers add ~0.01 s/token (ESTIMATED).  Plan 5 GPU-h.  Commit for the seam process 7,000 MB ESTIMATED (ENS chain's 6 GB gate x 1.1; one model, no member).  Harness scoring + pass-1 + families: CPU, ~2-3 h wall (ESTIMATED).
set -u
DRY=${DRY:-0}
if [ "$DRY" = 1 ]; then export L2_RUN=${L2_RUN:-E:/Projects/TanitAD-artifacts/level2/navtest/dry/run}; fi
NAVD=E:/Projects/TanitAD-artifacts/level2/navtest
source E:/Projects/TanitAD-artifacts/level2/chain/l2_env.sh            # RUN, PYD, C1, C1_SHA, LOCK, ART, L2DIR, memgate, fm, say, dry (read-only reuse)
L2_JOB=l2-navtest
need_mb() { case "$1" in seam) echo 7700;; score*) echo 6400;; read*|arms) echo 6000;; *) echo 4000;; esac; }   # score: MEASURED peak ~3,385 MB (stage2_sft harness, ENS1 + ENS-MIN 12-01, 2-min commit log) + 3,000 (v8proof fork, 12-03)
export PYTHONDONTWRITEBYTECODE=1 L2_BUILD=$L2DIR/build
W=$RUN/navtest; M=$W/markers; OUT=$W/out; LG=$W/logs; SD=$W/seam_c1pass
mkdir -p "$M" "$OUT" "$LG" "$SD" "$RUN/tmp"
DATA=${L2N_DATA:-E:/Projects/TanitAD/data/refe_navtest}
EXPECT_N=${L2N_EXPECT_N:-12146}
CFG=${L2N_CONFIG:-}
TIPX=${L2N_TIPX:-F:/TanitAD_p5cread_tip}                                # the READ tip of the ENS / C1r reads (planner + seam + harness pins): the banked C1 seam was made by this code family
PKX="$TIPX/$PKR"; EVX="$PKX/eval"
PYT=C:/Users/Admin/venvs/tanitad/Scripts/python.exe; NAV=C:/Users/Admin/navsim-crun/venv/Scripts/python.exe
GATE_CPU="$PYD -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py"
YAW=E:/Projects/TanitAD-artifacts/yawrate_wp/tables/ego_yaw_navtest.json.gz; TOK=$DATA/navtest_full_tokens.json; FX=${L2N_FX:-$NAVD/dry/fx}
BS=$DATA/seams/stage2_p5c_c1; BS_NPZ_SHA=8df306ff940e50d6699942b9e61836c8193b4ed5ef21c32ec0d755859d349995; BS_PROPS_SHA=b258e50a722101c090861c6f1f0c26d05b38de966fffeb84f0ea17c3dce95007
C0S=$DATA/seams/stage2_p5c_c0
GAPOK=$ART/mm/seq/V8PROOF_GAP_OK; GAPDONE=$ART/mm/seq/V8PROOF_GAP_DONE
die() { echo "$1 $(date -u +%FT%TZ)" > $M/CHAIN.FAILED; say "CHAIN FAILED: $1"; echo "CHAIN FAILED: $1"; exit 1; }
STUB=${DRY_STUB:-}; stubbed() { [ "$DRY" = 1 ] || return 1; case ",$STUB," in *",$1,"*) return 0;; esac; return 1; }
hold() {   # the MM's brake and the GAP window: start nothing while either holds
  [ "$DRY" = 1 ] && { say "hold check: HOLD $( [ -f $RUN/inputs/HOLD ] && echo PRESENT || echo absent); GAP window $( [ -f $GAPOK ] && [ ! -f $GAPDONE ] && echo OPEN-start-nothing || echo closed)"; return 0; }
  local n=0
  while [ -f $RUN/inputs/HOLD ] || { [ -f $GAPOK ] && [ ! -f $GAPDONE ]; }; do [ $((n % 30)) -eq 0 ] && say "HOLD / V8PROOF_GAP window: waiting (starts nothing)"; n=$((n+1)); sleep 60; done
}
if [ "$DRY" != 1 ]; then
  ( set -o noclobber; echo $$ > "$W/chain.running" ) 2> /dev/null || { echo "another navtest chain is running or died without cleanup ($W/chain.running); verify, then delete it"; exit 1; }
  trap 'rm -f "$W/chain.running"' EXIT
fi
say "NAVTEST CHAIN start pid $$ DRY=$DRY RUN=$RUN DATA=$DATA"
[ -f $M/CHAIN.FAILED ] && { echo "CHAIN.FAILED present: $(cat $M/CHAIN.FAILED). Inspect, then delete it to resume."; exit 1; }
[ -f $M/CHAIN.DONE ] && { say "CHAIN.DONE present: nothing to do"; exit 0; }
[ -f $M/NULL_CV.DONE ] && { say "NULL_CV.DONE present: L2_s0 was not CV-eligible; navtest never opened"; exit 0; }

# ---------------------------------------------------------------- 0 WAIT (chain B)
if [ ! -f $M/WAIT.DONE ]; then
  if [ "$DRY" = 1 ]; then say "chain B markers: CHAIN.DONE $( [ -f $RUN/markers/CHAIN.DONE ] && echo yes || echo no) CHAIN.FAILED $( [ -f $RUN/markers/CHAIN.FAILED ] && echo YES-REFUSE || echo no)"; [ -f $RUN/markers/CHAIN.FAILED ] && die "chain B failed"
  else
    n=0; until [ -f $RUN/markers/CHAIN.DONE ]; do
      [ -f $RUN/markers/CHAIN.FAILED ] && die "chain B (train/OOF/selection) FAILED ($(cat $RUN/markers/CHAIN.FAILED | cut -c1-120)): no cv_select to gate on"
      [ $((n % 30)) -eq 0 ] && say "waiting for chain B's CHAIN.DONE"; n=$((n+1)); sleep 120
    done
  fi
  date -u +%FT%TZ > $M/WAIT.DONE
fi
for f in cv_select_s0.json cv_select_s1.json cv_select_red.json; do [ -f $RUN/$f ] || die "missing $RUN/$f"; done

# ---------------------------------------------------------------- 1 GATE: NULL-CV never opens navtest
$PYD -I $NAVD/l2_nav_arms.py gate --cv-s0 $RUN/cv_select_s0.json --cv-s1 $RUN/cv_select_s1.json --cv-red $RUN/cv_select_red.json --out $OUT/gate.json > $LG/gate.log 2>&1; grc=$?
say "gate rc $grc: $(tail -1 $LG/gate.log | cut -c1-260)"
if [ $grc -eq 10 ]; then
  date -u +%FT%TZ > $M/NULL_CV.DONE
  $PYD -I $NAVD/l2_navtest_read.py --p5c-dir "$EVX/p5c" --out-dir $OUT ${CFG:+--config $CFG} > $LG/read_nullcv.log 2>&1; say "NULL-CV verdict: $(tail -1 $LG/read_nullcv.log | cut -c1-240)"
  say "NULL-CV: L2_s0 is not CV-eligible. Navtest was NOT opened. CHAIN ends here (rc 0)."; exit 0
fi
[ $grc -eq 0 ] || die "gate rc $grc (see $LG/gate.log)"
S0=$($PYD -I -c "import json;print(json.load(open('$OUT/gate.json'))['s0']['step'])"); S1=$($PYD -I -c "import json;print(json.load(open('$OUT/gate.json'))['s1']['step'])")
CK0=$RUN/runs/l2_seed0/ckpt/$(printf 'step%05d.pt' $S0); CK1=$RUN/runs/l2_seed1/ckpt/$(printf 'step%05d.pt' $S1)

# ---------------------------------------------------------------- 2 START checks
if [ ! -f $M/START.DONE ]; then
  FAILS=""
  chk() { [ -e "$1" ] || FAILS="$FAILS missing $2: $1;"; }
  chk "$CK0" "L2_s0 step file"; chk "$CK1" "L2_s1 step file"; chk "$RUN/inputs/PRECISION.json" "PRECISION.json"; chk "$C1" "C1 ckpt"; chk "$YAW" "yaw table"; chk "$TOK" "navtest tokens"
  chk "$BS.npz" "banked C1 seam"; chk "$BS.proposals.npz" "banked C1 proposals"; chk "$BS.report.json" "banked C1 seam report"; chk "$C0S.npz" "banked C0 seam"; chk "$PKX/eval/stage2_sft.py" "stage2_sft (read tip)"
  [ "$(sha256sum "$C1" | cut -d' ' -f1)" = "$C1_SHA" ] || FAILS="$FAILS C1 sha256 differs;"
  if [ "$DRY" != 1 ]; then
    [ "$(sha256sum "$BS.npz" | cut -d' ' -f1)" = "$BS_NPZ_SHA" ] || FAILS="$FAILS banked C1 seam sha256 differs;"
    [ "$(sha256sum "$BS.proposals.npz" | cut -d' ' -f1)" = "$BS_PROPS_SHA" ] || FAILS="$FAILS banked C1 proposals sha256 differs;"
  else say "DRY: banked-seam sha pins skipped (fixture)"; fi
  ( cd $NAVD && sha256sum -c CODE.sha256 > $LG/code_check.log 2>&1 ) || FAILS="$FAILS this build's CODE.sha256 does not verify (see $LG/code_check.log);"
  [ -n "$FAILS" ] && die "START checks failed:$FAILS"
  TP=$($PYD -I -c "import json;print(json.load(open('$RUN/inputs/PRECISION.json'))['chosen']['trunk_precision'])"); SP=$($PYD -I -c "import json;print(json.load(open('$RUN/inputs/PRECISION.json'))['chosen']['scorer_precision'])")
  TF=$($PYD -I -c "import json;j=json.load(open('$RUN/inputs/PRECISION.json'));print(j['chosen'].get('tf32') or j.get('declared_in_run',{}).get('tf32') or 'on')")
  echo "trunk=$TP scorer=$SP tf32=$TF s0_step=$S0 s1_step=$S1" > $M/START.DONE; say "START checks PASS: $(cat $M/START.DONE)"
fi
SP=$(sed -n 's/.*scorer=\([a-z0-9]*\).*/\1/p' $M/START.DONE); TF=$(sed -n 's/.*tf32=\([a-z]*\).*/\1/p' $M/START.DONE)

# ---------------------------------------------------------------- 3 SEAM
if [ ! -f $M/SEAM.DONE ]; then
  hold
  SEAM_ARGS="--ckpt $C1 --expect-sha256 $C1_SHA --pkg $PKX --scorer s0=$CK0::s0 --scorer s1=$CK1::s1 --scorer-precision $SP --tf32 $TF --tokens $TOK --yaw-table $YAW --seam-out $SD/seam.npz --props-out $SD/seam.proposals.npz --dump $SD/l2_dump.npz --log $SD/seam.log"
  if stubbed seam; then
    say "DRY_STUB seam: the fixture's fake planner runs the REAL l2_select.install on the fixture tokens"
    $PYD -I $NAVD/dry/dry_fixture.py seam --fx $FX --out $SD --scorer s0=$CK0::s0 --scorer s1=$CK1::s1 --scorer-precision $SP > $LG/seam.log 2>&1 || die "fixture seam failed ($LG/seam.log)"
  elif [ "$DRY" = 1 ]; then
    memgate seam; dry "$PYD $NAVD/l2_nav_seam.py $SEAM_ARGS   # takes the dev-box GPU lock inside (stage2_sft.take_lock), GPU, ~4.9 h MEASURED for the C1 seam"
    $PYD -I $NAVD/l2_nav_seam.py $SEAM_ARGS --dry 2>&1 | head -3 | cut -c1-300; say "DRY complete at SEAM: nothing locked or run"; exit 0
  else
    for att in 1 2 3; do
      memgate seam; hold
      $PYD $NAVD/l2_nav_seam.py $SEAM_ARGS > $LG/seam_$att.log 2>&1; rc=$?; say "seam attempt $att rc $rc: $(grep -a ZZL2NAV $LG/seam_$att.log | tail -2 | tr '\n' ' ' | cut -c1-260)"
      [ -f $SD/l2_dump.npz ] && [ -f $SD/seam.npz ] && [ -f $SD/seam.proposals.npz ] && break
      for f in $SD/seam.npz $SD/seam.proposals.npz $SD/seam.report.json $SD/l2_dump.npz; do [ -e "$f" ] && mv "$f" "$f.partial_aside_$att"; done   # a partial attempt: moved aside, never reused
      [ $att -eq 3 ] && die "seam: 3 attempts without the three artifacts"
    done
  fi
  echo "ok $(date -u +%FT%TZ)" > $M/SEAM.DONE
fi
[ -f $SD/seam.report.json ] || [ -f $SD/seam.npz ] || die "no seam artifacts in $SD"
REP=$SD/seam.report.json; [ -f $REP ] || REP=$BS.report.json     # the seam writes <out>.report.json beside its npz (seam.npz -> seam.report.json)

# ---------------------------------------------------------------- 4 ARMS (CTRL-DET + identity + arm seams)
if [ ! -f $M/ARMS.DONE ]; then
  ARMS_ARGS="arms --banked-seam $BS.npz --banked-props $BS.proposals.npz --new-seam $SD/seam.npz --new-props $SD/seam.proposals.npz --dump $SD/l2_dump.npz --labels s0,s1 --names l2_s0,l2_s1 --seams-dir $DATA/seams --out-dir $OUT --report-src $BS.report.json --expect-n $EXPECT_N"
  for nm in l2_s0 l2_s1; do for e in .npz .proposals.npz .report.json; do [ -e "$DATA/seams/stage2_$nm$e" ] && die "$DATA/seams/stage2_$nm$e exists without ARMS.DONE (an earlier partial build: move it aside by hand)"; done; done
  memgate arms
  $GATE_CPU 6000 3600 -- $PYD -I $NAVD/l2_nav_arms.py $ARMS_ARGS > $LG/arms.log 2>&1; rc=$?
  if [ $rc -ne 0 ]; then echo "rc $rc: $(tail -1 $LG/arms.log | cut -c1-300)" > $M/ARMS.FAILED; die "ARMS rc $rc: CTRL-DET / identity / count FAILED (stage FAILS = INVALID; nothing scored): $(tail -1 $LG/arms.log | cut -c1-200)"; fi
  date -u +%FT%TZ > $M/ARMS.DONE; say "ARMS DONE: $(grep -a ZZL2NAV_ARMS $LG/arms.log | tail -1 | cut -c1-300)"
fi

# ---------------------------------------------------------------- 5 SCORE (pinned harness, the seam exists so stage2_sft only scores)
export TANITAD_NAVSIM_ROOT=F:/Archive/devbox-C/navsim REFE_NAVTEST_DIR="$DATA" TANITAD_REPO="$TIPX" REFE_EVAL_DIR="$EVX" P5C_REFE_DIR="$PKX/refe"
export PYTHONPATH="$TIPX/stack;$TIPX/taniteval;$EVX;$EVX/p5c" TMP="$W/tmp" TEMP="$W/tmp" PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$W/tmp"
for A in s0 s1; do
  [ -f $M/SCORE_$A.DONE ] && continue
  NAME=l2_$A; CSV=$DATA/score/refe_stage2_$NAME/refe_stage2_$NAME.csv
  if stubbed score; then $PYD -I $NAVD/dry/dry_fixture.py score --fx $FX --name $NAME --data $DATA --picks $OUT/picks.npz > $LG/score_$A.log 2>&1 || die "fixture score $A failed"
  elif [ "$DRY" = 1 ]; then dry "memgate score_$A; $PYT $EVX/stage2_sft.py --ckpt $C1 --name $NAME --rule navsim_v1 --tokens $TOK --dump-proposals --ego-yaw-table $YAW   # CPU harness, scores only (seam exists)"; continue
  else
    memgate score_$A; hold
    "$PYT" "$EVX/stage2_sft.py" --ckpt "$C1" --name $NAME --rule navsim_v1 --tokens "$TOK" --dump-proposals --ego-yaw-table "$YAW" > $LG/score_$A.log 2>&1 < /dev/null; say "score $A rc $?"
  fi
  [ -f "$CSV" ] && [ "$(wc -l < "$CSV")" = $((EXPECT_N + 2)) ] || die "score $A: harness CSV absent or incomplete ($CSV)"
  date -u +%FT%TZ > $M/SCORE_$A.DONE
done

# ---------------------------------------------------------------- 6 READ (L2_s0 vs C1: p5c convert/tactical/strategic/pass-1/identity/families, then the reader)
NEWSEAM=$DATA/seams/stage2_l2_s0; NEW=L2s0; LOW=l2s0; CMP=C1
step() { n=$1; fl=$2; shift 2; [ -f "$M/read_$n.DONE" ] && { say "skip $n"; return 0; }
  if [ "$DRY" = 1 ]; then dry "$GATE_CPU $fl 21600 -- $*   > $LG/read_$n.log"; return 0; fi
  hold; say "RUN $n"; $GATE_CPU $fl 21600 -- "$@" > "$LG/read_$n.log" 2>&1 && touch "$M/read_$n.DONE" || { say "FAIL $n (see $LG/read_$n.log)"; touch "$M/read_$n.FAILED"; die "read step $n failed"; }; }
P1=$OUT/pass1_$LOW; mkdir -p "$P1"
NEWCSV=$DATA/score/refe_stage2_l2_s0/refe_stage2_l2_s0.csv; CMPCSV=$DATA/score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv
step convert 3000 $PYT "$EVX/p5c/p5c_read_prep.py" convert --arm "$NEW=$NEWSEAM.npz,$NEWSEAM.proposals.npz" "$CMP=$BS.npz,$BS.proposals.npz" --outdir "$OUT/plans_$LOW"
step tactical 3000 $PYT "$EVX/p5c/p5c_tactical.py" --seam C1=$NEWSEAM.npz C0=$BS.npz base=$C0S.npz --dump C1=$NEWSEAM.proposals.npz --out "$OUT/tactical_$LOW.json"
step strat 3000 $PYT "$EVX/instruments/strategic_family.py" read --arm $NEW=$NEWSEAM.npz --base $CMP=$BS.npz --out "$OUT/strategic_${NEW}_vs_$CMP.json"
step strat0 3000 $PYT "$EVX/instruments/strategic_family.py" read --arm $NEW=$NEWSEAM.npz --base C0=$C0S.npz --out "$OUT/strategic_${NEW}_vs_C0.json"
step score1 7000 $PYT "$EVX/p5c/p5c_read_prep.py" score --plans-dir "$OUT/plans_$LOW" --out-dir "$P1" --procs 2 --python $NAV
step id_$NEW 3000 $PYT "$EVX/p5c/p5c_read_prep.py" identity --rows "$P1/rows_s*.jsonl" --arm $NEW --csv "$NEWCSV" --plans "$OUT/plans_$LOW/plans_$NEW.npz" --out "$OUT/identity_$NEW.json"
step id_$CMP 3000 $PYT "$EVX/p5c/p5c_read_prep.py" identity --rows "$P1/rows_s*.jsonl" --arm $CMP --csv "$CMPCSV" --plans "$OUT/plans_$LOW/plans_$CMP.npz" --out "$OUT/identity_$CMP.json"
step families 4000 $PYT "$EVX/p5c/p5c_families.py" --rows "$P1/rows_s*.jsonl" --arms $NEW $CMP --pairs $NEW:$CMP --out-dir "$OUT/families_$LOW" --python $NAV --repo $TIPX
say "RUN reader (always; cheap)"
if [ "$DRY" = 1 ]; then
  $PYD -I $NAVD/l2_navtest_read.py --p5c-dir "$EVX/p5c" --out-dir $OUT ${CFG:+--config $CFG} > $LG/read.log 2>&1; say "DRY reader rc $?: $(tail -1 $LG/read.log | cut -c1-420)"
  say "DRY complete: seam / harness were fixture stubs or printed; pass-1 / families printed (reader shows them PENDING)"; exit 0
fi
$GATE_CPU 4000 3600 -- $PYD -I $NAVD/l2_navtest_read.py --p5c-dir "$EVX/p5c" --out-dir $OUT > $LG/read.log 2>&1 && say "read ok: $(tail -1 $LG/read.log | cut -c1-300)" || die "reader failed ($LG/read.log)"
date -u +%FT%TZ > $M/READ.DONE; date -u +%FT%TZ > $M/CHAIN.DONE; say "CHAIN DONE: $OUT/VERDICT_L2.txt"
