#!/bin/bash
# LEVEL 2 NAVTEST READ chain (PREREG_LEVEL2.md 4.2 / 5 / 6; AMENDMENT_1 sec 2.6).  Build agent 2026-12-03.  NOT LAUNCHED on real data by its author.  Run dir $RUN (= F:/l2_run); this chain's own dir $RUN/navtest.
# LEVEL 3 NAVTEST READ chain (PREREG_LEVEL3.md 4.2 / 5 / 6; AMENDMENT_1_LEVEL3 sec 3 / 4).  Adapted from level2/navtest/l2_navtest_chain.sh (copied; level2/ untouched).  NOT LAUNCHED on real data by its author.
# Run dir $RUN (= $L3_RUN, default F:/l3_run: UNVERIFIED layout = chain l3_chain.v3.sh: l3_seed{0,1}/ckpt/stepNNNNN.pt, cv_select_l3_{s0,s1,red}.json, markers/DONE_S0 | DONE); this chain's own dir $RUN/navtest.
# Order: 0 WAIT   markers/DONE_S0 (L3_s0 + L3_red trained, OOF + cv5m written); REFUSES on markers/CHAIN.FAILED
#        1 GATE   l3_nav_arms.py gate: is L3_s0 CV-eligible?  NO -> NULL_CV.DONE + the reader's NULL-CV verdict, EXIT 0, NAVTEST IS NEVER OPENED.  s1 'NOT TRAINED' / no step file -> an s0-only pass (F, P2, R PENDING).
#        2 START  checks: sealed pins (C1 ckpt, banked C1 seam / proposals / CSV), the chosen step files, this build's CODE.sha256, no HOLD / GAP.  PRECISION: setting (b) fp32 / fp32 / tf32 on unless inputs/PRECISION.json says otherwise (fp32 trunk only)
#        3 SEAM   (GPU, memgate + the dev-box GPU lock INSIDE l3_nav_seam.py) ONE C1 forward + id + one LoRA-trunk pass per Level 3 model per token, in CHUNKS (resumable)  -> SEAM_<pass>.DONE
#        4 ARMS   (CPU) CTRL-DET + CTRL-ID (devbox) | CTRL-ID-X (L3N_DEVICE=pod), CTRL-PATH, CTRL-SWAP-FROZEN, picks, arm seams stage2_l3_s0 / l3_s1  -> ARMS_<pass>.DONE | ARMS.FAILED
#        5 SCORE  (CPU) the pinned harness on each arm seam                                                                                         -> SCORE_s0.DONE SCORE_s1.DONE
#        6 READ   (CPU) convert -> tactical -> strategic -> pass-1 -> identity (CTRL-T b) -> p5c_families for L3_s0 vs C1 (Level 2's stages), then l3_navtest_read.py: bars, controls, OUTCOME 7 (paired L3_s0 - L2_s0 from $L2N_OUT) + the deployment-cost line
# s1 LATE: if s1 trains after the s0-only read, set L3N_LATE_S1=1 and re-run: a pass with ONLY s1 (+ identity) in seam_pass_s1, then SCORE_s1 and the reader again (CHAIN_S0ONLY.DONE is then superseded).
# Markers $W/markers.  Knobs: $RUN/inputs/HOLD (brake) | mm/seq/V8PROOF_GAP_OK without V8PROOF_GAP_DONE (starts NOTHING) | DRY=1 | L3N_CHUNK (tokens per chunk, default 500) | L3N_DEVICE devbox|pod | L2N_OUT (Level 2's navtest out dir, outcome 7).
# DRY=1: checks run; state-changing / GPU / long commands are PRINTED; DRY_STUB=<csv of seam,score>: run the fixture's fake seam / fake harness (CPU, 20 tokens).  L3N_CONFIG / L3N_DATA / L3N_EXPECT_N / L3N_FX redirect paths for the fixture.
# Compute (ESTIMATED unless marked): MEASURED banked C1 seam 17,658 s = 4.9 h (stage2_p5c_c1.report.json).  This pass adds one ViT-L trunk forward per Level 3 model per token (UNMEASURED), so ~3 trunk passes ~ 15 GPU-h for s0+s1
#   (~10 h s0-only), against the card's ESTIMATED 10-12 h.  Commit for the seam process 8,000 MB ESTIMATED (L2's 7,700 + two LoRA members).
set -u
DRY=${DRY:-0}
if [ "$DRY" = 1 ]; then export L2_RUN=${L3_RUN:-E:/Projects/TanitAD-artifacts/level3/navtest/dry/run}; else export L2_RUN=${L3_RUN:-F:/l3_run}; fi   # l2_env.sh names the run dir L2_RUN
NAVD=E:/Projects/TanitAD-artifacts/level3/navtest
source E:/Projects/TanitAD-artifacts/level2/chain/l2_env.sh            # RUN, PYD, C1, C1_SHA, LOCK, ART, L2DIR, memgate, fm, say, dry (read-only reuse)
L2_JOB=l3-navtest
need_mb() { case "$1" in seam) echo 7700;; score*) echo 6400;; read*|arms) echo 6000;; *) echo 4000;; esac; }   # score: MEASURED peak ~3,385 MB (stage2_sft harness, ENS1 + ENS-MIN 12-01, 2-min commit log) + 3,000 (v8proof fork, 12-03)
export L3_RUN=$RUN PYTHONDONTWRITEBYTECODE=1 L3_BUILD="$NAVD/tip/$PKR/refe" L2_BUILD="$NAVD/tip/$PKR/refe" L2N_OUT=${L2N_OUT:-F:/l2_run/navtest/out}
W=$RUN/navtest; M=$W/markers; OUT=$W/out; LG=$W/logs; SD=$W/seam_c1pass
mkdir -p "$M" "$OUT" "$LG" "$SD" "$RUN/tmp"
DATA=${L3N_DATA:-E:/Projects/TanitAD/data/refe_navtest}
EXPECT_N=${L3N_EXPECT_N:-12146}
CFG=${L3N_CONFIG:-}
TIPX=${L3N_TIPX:-F:/TanitAD_p5cread_tip}                                # the READ tip of the ENS / C1r reads (planner + seam + harness pins): the banked C1 seam was made by this code family
PKX="$TIPX/$PKR"; EVX="$PKX/eval"
PYT=C:/Users/Admin/venvs/tanitad/Scripts/python.exe; NAV=C:/Users/Admin/navsim-crun/venv/Scripts/python.exe
GATE_CPU="$PYD -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py"
YAW=E:/Projects/TanitAD-artifacts/yawrate_wp/tables/ego_yaw_navtest.json.gz; TOK=$DATA/navtest_full_tokens.json; FX=${L3N_FX:-$NAVD/dry/fx}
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
[ -f $M/NULL_CV.DONE ] && { say "NULL_CV.DONE present: L3_s0 was not CV-eligible; navtest never opened"; exit 0; }
[ -f $M/CHAIN_S0ONLY.DONE ] && [ "${L3N_LATE_S1:-0}" != 1 ] && { say "CHAIN_S0ONLY.DONE present: the s0-only read is done; set L3N_LATE_S1=1 once L3_s1 has trained to add it"; exit 0; }

# ---------------------------------------------------------------- 0 WAIT (the Level 3 train / OOF / CV chain)
if [ ! -f $M/WAIT.DONE ]; then
  if [ "$DRY" = 1 ]; then say "train chain markers: DONE_S0 $( [ -f $RUN/markers/DONE_S0 ] && echo yes || echo no) CHAIN.FAILED $( [ -f $RUN/markers/CHAIN.FAILED ] && echo YES-REFUSE || echo no)"; [ -f $RUN/markers/CHAIN.FAILED ] && die "train chain failed"
  else
    n=0; until [ -f $RUN/markers/DONE_S0 ]; do
      [ -f $RUN/markers/CHAIN.FAILED ] && die "Level 3 chain (train/OOF/selection) FAILED ($(cat $RUN/markers/CHAIN.FAILED | cut -c1-120)): no cv_select to gate on"
      [ $((n % 30)) -eq 0 ] && say "waiting for the Level 3 chain's markers/DONE_S0"; n=$((n+1)); sleep 120
    done
  fi
  date -u +%FT%TZ > $M/WAIT.DONE
fi
for f in cv_select_l3_s0.json cv_select_l3_red.json; do [ -f $RUN/$f ] || die "missing $RUN/$f"; done
CVS1=""; [ -f $RUN/cv_select_l3_s1.json ] && CVS1="--cv-s1 $RUN/cv_select_l3_s1.json"

# ---------------------------------------------------------------- 1 GATE: NULL-CV never opens navtest
$PYD -I $NAVD/l3_nav_arms.py gate --cv-s0 $RUN/cv_select_l3_s0.json $CVS1 --cv-red $RUN/cv_select_l3_red.json --out $OUT/gate.json > $LG/gate.log 2>&1; grc=$?
say "gate rc $grc: $(tail -1 $LG/gate.log | cut -c1-260)"
if [ $grc -eq 10 ]; then
  date -u +%FT%TZ > $M/NULL_CV.DONE
  $PYD -I $NAVD/l3_navtest_read.py --p5c-dir "$EVX/p5c" --out-dir $OUT ${CFG:+--config $CFG} > $LG/read_nullcv.log 2>&1; say "NULL-CV verdict: $(tail -1 $LG/read_nullcv.log | cut -c1-240)"
  say "NULL-CV: L3_s0 is not CV-eligible. Navtest was NOT opened. CHAIN ends here (rc 0)."; exit 0
fi
[ $grc -eq 0 ] || die "gate rc $grc (see $LG/gate.log)"
gj() { $PYD -I -c "import json;print(json.load(open('$OUT/gate.json'))$1)"; }
S0=$(gj "['s0']['step']"); S1_NT=$(gj "['s1']['not_trained']"); S1_EL=$(gj "['s1']['eligible']"); S1=$(gj "['s1']['step']")
CK0=$RUN/l3_seed0/ckpt/$(printf 'step%05d.pt' $S0); CK1=""
# s1 is IN this run only if it trained (not 'NOT TRAINED'), its chosen step is > 0 and its step file exists (L3_s1 serves F and R: an s1 at step 0 IS C1, so it is read as the arm it is only if chosen > 0)
if [ "$S1_NT" = False ] && [ "$S1" != None ] && [ "$S1" != 0 ]; then CK1=$RUN/l3_seed1/ckpt/$(printf 'step%05d.pt' $S1); [ -f "$CK1" ] || die "cv_select_l3_s1 chose step $S1 but $CK1 is absent"; fi
if [ -f $M/ARMS_s0.DONE ] && [ ! -f $M/ARMS_s0_s1.DONE ] && [ -n "$CK1" ] && [ "${L3N_LATE_S1:-0}" = 1 ]; then PASSES="s1"
elif [ -n "$CK1" ]; then PASSES="s0,s1"; else PASSES="s0"; fi
[ -f $M/ARMS_s0.DONE ] && [ "$PASSES" = "s0" ] && PASSES=""           # nothing new to run (the reader below still runs)
say "passes: '$PASSES' (s0 step $S0, s1 $( [ -n "$CK1" ] && echo "step $S1" || echo ABSENT))"

# ---------------------------------------------------------------- 2 START checks
if [ ! -f $M/START.DONE ]; then
  FAILS=""
  chk() { [ -e "$1" ] || FAILS="$FAILS missing $2: $1;"; }
  chk "$CK0" "L3_s0 step file"; chk "$C1" "C1 ckpt"; chk "$YAW" "yaw table"; chk "$TOK" "navtest tokens"
  chk "$BS.npz" "banked C1 seam"; chk "$BS.proposals.npz" "banked C1 proposals"; chk "$BS.report.json" "banked C1 seam report"; chk "$C0S.npz" "banked C0 seam"; chk "$PKX/eval/stage2_sft.py" "stage2_sft (read tip)"
  [ "$(sha256sum "$C1" | cut -d' ' -f1)" = "$C1_SHA" ] || FAILS="$FAILS C1 sha256 differs;"
  if [ "$DRY" != 1 ]; then
    [ "$(sha256sum "$BS.npz" | cut -d' ' -f1)" = "$BS_NPZ_SHA" ] || FAILS="$FAILS banked C1 seam sha256 differs;"
    [ "$(sha256sum "$BS.proposals.npz" | cut -d' ' -f1)" = "$BS_PROPS_SHA" ] || FAILS="$FAILS banked C1 proposals sha256 differs;"
  else say "DRY: banked-seam sha pins skipped (fixture)"; fi
  ( cd $NAVD && sha256sum -c CODE.sha256 > $LG/code_check.log 2>&1 ) || FAILS="$FAILS this build's CODE.sha256 does not verify (see $LG/code_check.log);"
  [ -n "$FAILS" ] && die "START checks failed:$FAILS"
  TP=fp32; SP=fp32; TF=on                                         # Level 2/3 numeric setting (b): fp32 trunk, fp32 scorer, --tf32 on (Amendment 1 sec 2)
  if [ -f $RUN/inputs/PRECISION.json ]; then
    TP=$($PYD -I -c "import json;print(json.load(open('$RUN/inputs/PRECISION.json'))['chosen']['trunk_precision'])"); SP=$($PYD -I -c "import json;print(json.load(open('$RUN/inputs/PRECISION.json'))['chosen']['scorer_precision'])")
    TF=$($PYD -I -c "import json;j=json.load(open('$RUN/inputs/PRECISION.json'));print(j['chosen'].get('tf32') or j.get('declared_in_run',{}).get('tf32') or 'on')")
  else say "no inputs/PRECISION.json: setting (b) fp32 / fp32 / tf32 on assumed (UNVERIFIED against the Level 3 run's argv)"; fi
  [ "$TP" = fp32 ] || die "trunk precision $TP: the navtest seam runs the fp32 trunk only (C1's own forward is the planner's fp32)"
  echo "trunk=$TP scorer=$SP tf32=$TF s0_step=$S0 s1_step=$S1" > $M/START.DONE; say "START checks PASS: $(cat $M/START.DONE)"
fi
SP=$(sed -n 's/.*scorer=\([a-z0-9]*\).*/\1/p' $M/START.DONE); TF=$(sed -n 's/.*tf32=\([a-z]*\).*/\1/p' $M/START.DONE)

# ---------------------------------------------------------------- 3 SEAM + 4 ARMS, per pass (a pass = one label set: s0,s1 | s0 | s1 late)
DEV=${L3N_DEVICE:-devbox}
for PL in $PASSES; do
  KEY=$(echo $PL | tr ',' '_'); SD=$W/seam_pass_$KEY; mkdir -p "$SD"
  MODELS=""; NAMES=""
  case ",$PL," in *,s0,*) MODELS="$MODELS --model s0=$CK0::s0"; NAMES="$NAMES,l3_s0";; esac
  case ",$PL," in *,s1,*) MODELS="$MODELS --model s1=$CK1::s1"; NAMES="$NAMES,l3_s1";; esac
  NAMES=${NAMES#,}
  if [ ! -f $M/SEAM_$KEY.DONE ]; then
    hold
    SEAM_ARGS="--ckpt $C1 --expect-sha256 $C1_SHA --pkg $PKX $MODELS --scorer-precision $SP --tf32 $TF --tokens $TOK --yaw-table $YAW --work $SD/work --chunk ${L3N_CHUNK:-500} --order-from $BS.npz --seam-out $SD/seam.npz --props-out $SD/seam.proposals.npz --dump $SD/l3_dump.npz"
    if stubbed seam; then
      say "DRY_STUB seam [$PL]: the fixture's fake planner runs the REAL l3_select.install on the fixture tokens"
      $PYD -I $NAVD/dry/l3_fixture.py seam --fx $FX --out $SD $MODELS --scorer-precision $SP > $LG/seam_$KEY.log 2>&1 || die "fixture seam failed ($LG/seam_$KEY.log)"
    elif [ "$DRY" = 1 ]; then
      memgate seam; dry "$PYD $NAVD/l3_nav_seam.py $SEAM_ARGS   # chunked + resumable; takes the dev-box GPU lock inside (stage2_sft.take_lock); GPU; ~5 h per trunk pass MEASURED for the C1 seam, x ~(1 + n_models) ESTIMATED"
      $PYD -I $NAVD/l3_nav_seam.py $SEAM_ARGS --dry 2>&1 | head -3 | cut -c1-300; say "DRY complete at SEAM [$PL]: nothing locked or run"; continue
    else
      for att in 1 2 3 4 5 6; do                                  # a failed / killed attempt resumes at the first unfinished chunk (verified chunks are skipped)
        memgate seam; hold
        $PYD $NAVD/l3_nav_seam.py $SEAM_ARGS > $LG/seam_${KEY}_$att.log 2>&1; rc=$?; say "seam [$PL] attempt $att rc $rc: $(grep -a 'ZZL3NAV\|chunk ' $LG/seam_${KEY}_$att.log | tail -2 | tr '\n' ' ' | cut -c1-260)"
        [ -f $SD/l3_dump.npz ] && [ -f $SD/seam.npz ] && [ -f $SD/seam.proposals.npz ] && break
        [ $att -eq 6 ] && die "seam [$PL]: 6 attempts without the merged artifacts (rc $rc; chunks in $SD/work/chunks are kept for the resume)"
      done
    fi
    echo "ok $(date -u +%FT%TZ)" > $M/SEAM_$KEY.DONE
  fi
  if [ ! -f $M/ARMS_$KEY.DONE ]; then
    [ -f $SD/seam.npz ] || die "no seam artifacts in $SD"
    ARMS_ARGS="arms --banked-seam $BS.npz --banked-props $BS.proposals.npz --new-seam $SD/seam.npz --new-props $SD/seam.proposals.npz --dump $SD/l3_dump.npz --labels $PL --names $NAMES --seams-dir $DATA/seams --out-dir $OUT --report-src $BS.report.json --expect-n $EXPECT_N --device $DEV"
    for nm in $(echo $NAMES | tr ',' ' '); do for e in .npz .proposals.npz .report.json; do [ -e "$DATA/seams/stage2_$nm$e" ] && die "$DATA/seams/stage2_$nm$e exists without ARMS_$KEY.DONE (an earlier partial build: move it aside by hand)"; done; done
    memgate arms
    $GATE_CPU 6000 3600 -- $PYD -I $NAVD/l3_nav_arms.py $ARMS_ARGS > $LG/arms_$KEY.log 2>&1; rc=$?
    if [ $rc -ne 0 ]; then echo "rc $rc: $(tail -1 $LG/arms_$KEY.log | cut -c1-300)" > $M/ARMS.FAILED; die "ARMS [$PL] rc $rc: a binding control FAILED (CTRL-DET / CTRL-ID[-X] / CTRL-PATH / CTRL-SWAP-FROZEN / count; stage FAILS = INVALID; nothing scored): $(tail -1 $LG/arms_$KEY.log | cut -c1-200)"; fi
    date -u +%FT%TZ > $M/ARMS_$KEY.DONE; say "ARMS [$PL] DONE: $(grep -a ZZL3NAV_ARMS $LG/arms_$KEY.log | tail -1 | cut -c1-300)"
  fi
done
[ "$DRY" = 1 ] && [ -n "$PASSES" ] && ! stubbed seam && exit 0

# ---------------------------------------------------------------- 5 SCORE (pinned harness, the seam exists so stage2_sft only scores)
export TANITAD_NAVSIM_ROOT=F:/Archive/devbox-C/navsim REFE_NAVTEST_DIR="$DATA" TANITAD_REPO="$TIPX" REFE_EVAL_DIR="$EVX" P5C_REFE_DIR="$PKX/refe"
export PYTHONPATH="$TIPX/stack;$TIPX/taniteval;$EVX;$EVX/p5c" TMP="$W/tmp" TEMP="$W/tmp" PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$W/tmp"
HAVE_S1=0; { [ -f $M/ARMS_s0_s1.DONE ] || [ -f $M/ARMS_s1.DONE ]; } && HAVE_S1=1
for A in s0 s1; do
  [ -f $M/SCORE_$A.DONE ] && continue
  [ "$A" = s1 ] && [ $HAVE_S1 = 0 ] && { say "s1 absent: no s1 score stage"; continue; }
  PICKF=$OUT/picks_$A.npz; [ -f $PICKF ] || PICKF=$OUT/picks_s0_s1.npz
  NAME=l3_$A; CSV=$DATA/score/refe_stage2_$NAME/refe_stage2_$NAME.csv
  if stubbed score; then $PYD -I $NAVD/dry/l3_fixture.py score --fx $FX --name $NAME --data $DATA --picks $PICKF > $LG/score_$A.log 2>&1 || die "fixture score $A failed"
  elif [ "$DRY" = 1 ]; then dry "memgate score_$A; $PYT $EVX/stage2_sft.py --ckpt $C1 --name $NAME --rule navsim_v1 --tokens $TOK --dump-proposals --ego-yaw-table $YAW   # CPU harness, scores only (seam exists)"; continue
  else
    memgate score_$A; hold
    "$PYT" "$EVX/stage2_sft.py" --ckpt "$C1" --name $NAME --rule navsim_v1 --tokens "$TOK" --dump-proposals --ego-yaw-table "$YAW" > $LG/score_$A.log 2>&1 < /dev/null; say "score $A rc $?"
  fi
  [ -f "$CSV" ] && [ "$(wc -l < "$CSV")" = $((EXPECT_N + 2)) ] || die "score $A: harness CSV absent or incomplete ($CSV)"
  date -u +%FT%TZ > $M/SCORE_$A.DONE
done

# ---------------------------------------------------------------- 6 READ (L3_s0 vs C1: p5c convert/tactical/strategic/pass-1/identity/families, then the reader)
NEWSEAM=$DATA/seams/stage2_l3_s0; NEW=L3s0; LOW=l3s0; CMP=C1
step() { n=$1; fl=$2; shift 2; [ -f "$M/read_$n.DONE" ] && { say "skip $n"; return 0; }
  if [ "$DRY" = 1 ]; then dry "$GATE_CPU $fl 21600 -- $*   > $LG/read_$n.log"; return 0; fi
  hold; say "RUN $n"; $GATE_CPU $fl 21600 -- "$@" > "$LG/read_$n.log" 2>&1 && touch "$M/read_$n.DONE" || { say "FAIL $n (see $LG/read_$n.log)"; touch "$M/read_$n.FAILED"; die "read step $n failed"; }; }
P1=$OUT/pass1_$LOW; mkdir -p "$P1"
NEWCSV=$DATA/score/refe_stage2_l3_s0/refe_stage2_l3_s0.csv; CMPCSV=$DATA/score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv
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
  $PYD -I $NAVD/l3_navtest_read.py --p5c-dir "$EVX/p5c" --out-dir $OUT ${CFG:+--config $CFG} > $LG/read.log 2>&1; say "DRY reader rc $?: $(tail -1 $LG/read.log | cut -c1-420)"
  say "DRY complete: seam / harness were fixture stubs or printed; pass-1 / families printed (reader shows them PENDING)"; exit 0
fi
$GATE_CPU 4000 3600 -- $PYD -I $NAVD/l3_navtest_read.py --p5c-dir "$EVX/p5c" --out-dir $OUT > $LG/read.log 2>&1 && say "read ok: $(tail -1 $LG/read.log | cut -c1-300)" || die "reader failed ($LG/read.log)"
date -u +%FT%TZ > $M/READ.DONE
if [ $HAVE_S1 = 1 ]; then date -u +%FT%TZ > $M/CHAIN.DONE; say "CHAIN DONE: $OUT/VERDICT_L3.txt"
else date -u +%FT%TZ > $M/CHAIN_S0ONLY.DONE; say "CHAIN_S0ONLY DONE (L3_s1 absent: F / P2 / R PENDING, outcome withheld): $OUT/VERDICT_L3.txt; when s1 has trained: L3N_LATE_S1=1 bash $NAVD/l3_navtest_chain.sh"; fi
