#!/bin/bash
# SSPOOL NAVTEST READ chain (PREREG_SSPOOL.md 4.3 / 5 / 6; AMENDMENT_1_SSPOOL).  Build agent 2026-12-06, ADAPTED from level2/navtest/l2_navtest_chain.sh.  NOT LAUNCHED on real data by its author.
# Run dir $RUN (= $SSP_RUN, default F:/ssp_run); the pod chain's outputs are PULLED to $POD (= $RUN/pod): cv_select_*.json, ctrl_*.json, pre_check_*.json, run_*/ctrl_frozen.json, oof_*/ (OOF dirs), and the chosen-step
# checkpoints $POD/run_<arm>/ckpt/stepNNNNN.pt (only the steps the gate names).  This chain's own dir: $RUN/navtest.
# Order: 0 WAIT    $POD/markers/DONE_S0 (pod chain: SS and L2p s0 trained, OOF + CV read); REFUSES on CHAIN.FAILED
#        1 PAIRED  (CPU) ssp_oof_paired.py: the R8 paired OOF table SS_s0 - L2p_s0 (+ red, + s1 pair if both trained), D_dev POOL form from Level 2's OOF.  Printed BEFORE the seam; never decides.   -> PAIRED.DONE
#        2 GATE    ssp_nav_arms.py gate: is SS_s0 CV-eligible?  NO -> NULL_CV.DONE + the reader's NULL-CV verdict, EXIT 0, NAVTEST IS NEVER OPENED.  Also fixes comp_0 / comp_1 (L2p's own cv outcome) and D_dev's form.
#        3 START   checks: sealed pins (C1 ckpt, banked C1 seam / proposals / CSV / tables), the chosen step files, this build's CODE.sha256, no HOLD / GAP
#        4 SEAM    (GPU) ONE C1 forward per navtest token + id / ss_s0 / ss_s1 / l2p_s0 / l2p_s1 (+ l2_s0 / l2_s1 only if the gate says D_dev takes its navtest form) on the same set     -> SEAM.DONE
#        5 ARMS    (CPU) CTRL-DET, identity, CTRL-SCORER-SET, CTRL-COMP, picks, arm seams stage2_<label>                                              -> ARMS.DONE | ARMS.FAILED
#        6 SCORE   (CPU) the pinned harness on each built arm seam                                                                                     -> SCORE_<label>.DONE
#        7 READ    (CPU) convert -> tactical -> strategic -> pass-1 -> identity (CTRL-T b) -> p5c_families for SS_s0 vs comp_0, then ssp_navtest_read.py   -> READ.DONE ; CHAIN.DONE
# DEVICE (MM resolution Q5): SS_s0 and L2p_s0 are read on the SAME device: the dev box here by default (the pod only if the navtest frames are there; then run this seam stage there and set SSP_COMP_SAME_DEVICE accordingly).
# Knobs: $RUN/inputs/HOLD (brake) | mm/seq/V8PROOF_GAP_OK without V8PROOF_GAP_DONE (starts nothing) | DRY=1 (checks run; state-changing / GPU / long commands PRINTED) | DRY_STUB=<csv of seam,score> (fixture seam / harness)
#        SSP_JUDGE_INDEX (index_l2.csv, DB-route) | SSP_UNION_INDEX (index_ss.csv) | SSP_L2_RUN (default F:/l2_run) | SSP_COMP_SAME_DEVICE=1 | L2N_CONFIG / L2N_DATA / L2N_EXPECT_N redirect paths for the fixture.
# Compute (ESTIMATED unless marked): seam = C1 forward over 12,146 tokens, MEASURED banked C1 seam 17,658 s = 4.9 h (stage2_p5c_c1.report.json); up to 4-6 small scorers add ~0.01 s/token each (ESTIMATED).  Plan 5 GPU-h.
#   Paired OOF table: CPU, minutes (7,760 x 64 x 6 float32 per OOF file; < 6 GB commit ESTIMATED).  Harness scoring x (3-4 arms) + pass-1 + families: CPU, ~3-5 h wall (ESTIMATED: Level 2's 2-3 h for 2 arms).
set -u
DRY=${DRY:-0}
NAVD=E:/Projects/TanitAD-artifacts/simscale/read
SSP_RUN=${SSP_RUN:-F:/ssp_run}
if [ "$DRY" = 1 ]; then SSP_RUN=${SSP_RUN_DRY:-$NAVD/dry/run}; fi
export L2_RUN=$SSP_RUN
source E:/Projects/TanitAD-artifacts/level2/chain/l2_env.sh            # RUN (= $SSP_RUN), PYD, C1, C1_SHA, LOCK, ART, memgate, fm, say, dry (read-only reuse; it mkdirs $RUN/{tmp,logs,markers,inputs,controls})
L2_JOB=ss-navtest
need_mb() { case "$1" in seam) echo 7700;; score*) echo 6400;; read*|arms|paired) echo 6000;; *) echo 4000;; esac; }
export PYTHONDONTWRITEBYTECODE=1 SS_BUILD=${SS_BUILD:-E:/Projects/TanitAD-artifacts/simscale/build/work/refe}
POD=$RUN/pod; W=$RUN/navtest; M=$W/markers; OUT=$W/out; LG=$W/logs; SD=$W/seam_c1pass
mkdir -p "$M" "$OUT" "$LG" "$SD" "$RUN/tmp"
DATA=${L2N_DATA:-E:/Projects/TanitAD/data/refe_navtest}
EXPECT_N=${L2N_EXPECT_N:-12146}
CFG=${L2N_CONFIG:-}
TIPX=${L2N_TIPX:-F:/TanitAD_p5cread_tip}                                # the READ tip of the ENS / C1r / L2 reads (planner + seam + harness pins): the banked C1 seam was made by this code family
PKX="$TIPX/$PKR"; EVX="$PKX/eval"
PYT=C:/Users/Admin/venvs/tanitad/Scripts/python.exe; NAV=C:/Users/Admin/navsim-crun/venv/Scripts/python.exe
GATE_CPU="$PYD -I E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py"
YAW=E:/Projects/TanitAD-artifacts/yawrate_wp/tables/ego_yaw_navtest.json.gz; TOK=$DATA/navtest_full_tokens.json; FX=${L2N_FX:-$NAVD/dry/fx}
BS=$DATA/seams/stage2_p5c_c1; BS_NPZ_SHA=8df306ff940e50d6699942b9e61836c8193b4ed5ef21c32ec0d755859d349995; BS_PROPS_SHA=b258e50a722101c090861c6f1f0c26d05b38de966fffeb84f0ea17c3dce95007
C0S=$DATA/seams/stage2_p5c_c0
GAPOK=$ART/mm/seq/V8PROOF_GAP_OK; GAPDONE=$ART/mm/seq/V8PROOF_GAP_DONE
JUDGE=${SSP_JUDGE_INDEX:-$ART/level2/build/index_l2/index_l2.csv}; UNION=${SSP_UNION_INDEX:-}
L2RUN=${SSP_L2_RUN:-F:/l2_run}
die() { echo "$1 $(date -u +%FT%TZ)" > $M/CHAIN.FAILED; say "CHAIN FAILED: $1"; echo "CHAIN FAILED: $1"; exit 1; }
reader() { $PYD -I $NAVD/ssp_navtest_read.py --p5c-dir "$EVX/p5c" --out-dir $OUT ${CFG:+--config $CFG}; }       # $EVX has spaces: quoted
STUB=${DRY_STUB:-}; stubbed() { [ "$DRY" = 1 ] || return 1; case ",$STUB," in *",$1,"*) return 0;; esac; return 1; }
hold() {
  [ "$DRY" = 1 ] && { say "hold check: HOLD $( [ -f $RUN/inputs/HOLD ] && echo PRESENT || echo absent); GAP window $( [ -f $GAPOK ] && [ ! -f $GAPDONE ] && echo OPEN-start-nothing || echo closed)"; return 0; }
  local n=0
  while [ -f $RUN/inputs/HOLD ] || { [ -f $GAPOK ] && [ ! -f $GAPDONE ]; }; do [ $((n % 30)) -eq 0 ] && say "HOLD / V8PROOF_GAP window: waiting (starts nothing)"; n=$((n+1)); sleep 60; done
}
if [ "$DRY" != 1 ]; then
  ( set -o noclobber; echo $$ > "$W/chain.running" ) 2> /dev/null || { echo "another SSPOOL navtest chain is running or died without cleanup ($W/chain.running); verify, then delete it"; exit 1; }
  trap 'rm -f "$W/chain.running"' EXIT
fi
say "SSPOOL NAVTEST CHAIN start pid $$ DRY=$DRY RUN=$RUN DATA=$DATA"
[ -f $M/CHAIN.FAILED ] && { echo "CHAIN.FAILED present: $(cat $M/CHAIN.FAILED). Inspect, then delete it to resume."; exit 1; }
[ -f $M/CHAIN.DONE ] && { say "CHAIN.DONE present: nothing to do"; exit 0; }
[ -f $M/NULL_CV.DONE ] && { say "NULL_CV.DONE present: SS_s0 was not CV-eligible; navtest never opened"; exit 0; }

# ---------------------------------------------------------------- 0 WAIT (the pod chain's DONE_S0, pulled to $POD)
if [ ! -f $M/WAIT.DONE ]; then
  if [ "$DRY" = 1 ]; then say "pod markers: DONE_S0 $( [ -f $POD/markers/DONE_S0 ] && echo yes || echo no) CHAIN.FAILED $( [ -f $POD/markers/CHAIN.FAILED ] && echo YES-REFUSE || echo no)"; [ -f $POD/markers/CHAIN.FAILED ] && die "pod chain failed"
  else
    n=0; until [ -f $POD/markers/DONE_S0 ]; do
      [ -f $POD/markers/CHAIN.FAILED ] && die "the pod chain FAILED ($(cut -c1-120 $POD/markers/CHAIN.FAILED)): no cv_select to gate on"
      [ $((n % 30)) -eq 0 ] && say "waiting for $POD/markers/DONE_S0 (the MM pulls the pod outputs there)"; n=$((n+1)); sleep 120
    done
  fi
  date -u +%FT%TZ > $M/WAIT.DONE
fi
CVS0=$POD/cv_select_ss_s0red_s0.json; CVL0=$POD/cv_select_l2p_s0red_s0.json
for f in $CVS0 $CVL0 $POD/cv_select_ss_s0red_red.json $POD/cv_select_l2p_s0red_red.json; do [ -f $f ] || die "missing $f"; done
CVS1=$POD/cv_select_ss_s1_s1.json; CVL1=$POD/cv_select_l2p_s1_s1.json                      # absent or 'NOT TRAINED (R7)' => not trained

# ---------------------------------------------------------------- 1 PAIRED (R8: before the seam; descriptive, never deciding)
if [ ! -f $M/PAIRED.DONE ]; then
  PA="--index $JUDGE --pair s0 $POD/oof_ss_s0red s0 $CVS0 $POD/oof_l2p_s0red s0 $CVL0 --pair red $POD/oof_ss_s0red red $POD/cv_select_ss_s0red_red.json $POD/oof_l2p_s0red red $POD/cv_select_l2p_s0red_red.json"
  [ -n "$UNION" ] && PA="$PA --union-index $UNION"
  if [ -f $CVS1 ] && ! grep -aqi '^NOT TRAINED' $CVS1 && [ -f $CVL1 ] && ! grep -aqi '^NOT TRAINED' $CVL1; then PA="$PA --pair s1 $POD/oof_ss_s1 s1 $CVS1 $POD/oof_l2p_s1 s1 $CVL1"; fi
  [ -f $L2RUN/cv_select_s0.json ] && PA="$PA --d-dev-pool $POD/oof_l2p_s0red s0 $CVL0 $L2RUN/oof s0 $L2RUN/cv_select_s0.json"
  PA="$PA --expect-index-sha-prefix ${SSP_JUDGE_SHA_PREFIX:-55b07a8e} --out-dir $OUT"
  if [ "$DRY" = 1 ]; then dry "$GATE_CPU 6000 3600 -- $PYD -I $NAVD/ssp_oof_paired.py $PA   # CPU; REFUSES (rc 2) a row-misaligned / SimScale-contaminated OOF"
  else memgate paired; $GATE_CPU 6000 3600 -- $PYD -I $NAVD/ssp_oof_paired.py $PA > $LG/paired.log 2>&1 || die "paired OOF table refused / failed (see $LG/paired.log): $(tail -1 $LG/paired.log | cut -c1-240)"; say "PAIRED: $(tail -1 $LG/paired.log | cut -c1-260)"; date -u +%FT%TZ > $M/PAIRED.DONE; fi
fi

# ---------------------------------------------------------------- 2 GATE: NULL-CV never opens navtest
GA="--arm ss_s0,$POD/run_ss_s0red,s0,$CVS0 --arm l2p_s0,$POD/run_l2p_s0red,s0,$CVL0 --cv-ss-red $POD/cv_select_ss_s0red_red.json --cv-l2p-red $POD/cv_select_l2p_s0red_red.json --l2-read $L2RUN/navtest/out/read_L2.json"
[ -f $CVS1 ] && GA="$GA --arm ss_s1,$POD/run_ss_s1,s1,$CVS1"; [ -f $CVL1 ] && GA="$GA --arm l2p_s1,$POD/run_l2p_s1,s1,$CVL1"
# Level 2's own scorers join the seam pass only when the gate finds a VALID Level 2 navtest read (D_dev navtest form): the MM adds --arm l2_s0,<L2 run dir>,s0,<cv> (and l2_s1) via SSP_L2_ARMS in that case
GA="$GA ${SSP_L2_ARMS:-}"
$PYD -I $NAVD/ssp_nav_arms.py gate $GA --out $OUT/gate.json > $LG/gate.log 2>&1; grc=$?
say "gate rc $grc: $(tail -1 $LG/gate.log | cut -c1-300)"
if [ $grc -eq 10 ]; then
  date -u +%FT%TZ > $M/NULL_CV.DONE
  reader > $LG/read_nullcv.log 2>&1; say "NULL-CV verdict: $(tail -1 $LG/read_nullcv.log | cut -c1-300)"
  say "NULL-CV: SS_s0 is not CV-eligible. Navtest was NOT opened; s1 is not trained (R7). CHAIN ends here (rc 0)."; exit 0
fi
[ $grc -eq 0 ] || die "gate rc $grc (see $LG/gate.log; 12 = inconsistent s1 / comparator inputs)"
gq() { $PYD -I -c "import json,sys;g=json.load(open('$OUT/gate.json'));print($1)"; }
SCORER_ARGS=$($PYD -I -c "import json;g=json.load(open('$OUT/gate.json'));print(' '.join('--scorer %s=%s::%s'%(l,s['ckpt'],s['arm']) for l,s in sorted(g['scorers'].items())))")
SCORER_FILES=$($PYD -I -c "import json;g=json.load(open('$OUT/gate.json'));print(' '.join(s['ckpt'] for s in g['scorers'].values()))")
BUILT=$($PYD -I -c "import json;g=json.load(open('$OUT/gate.json'));print(' '.join(l for l in ('ss_s0','ss_s1','l2p_s0','l2p_s1') if l in g['scorers']))")
COMP0=$(gq "g['comp0']"); say "gate: comp0=$COMP0 d_dev_form=$(gq "g['d_dev_form']") scorers: $SCORER_ARGS"

# ---------------------------------------------------------------- 3 START checks
if [ ! -f $M/START.DONE ]; then
  FAILS=""
  chk() { [ -e "$1" ] || FAILS="$FAILS missing $2: $1;"; }
  for f in $SCORER_FILES; do chk "$f" "scorer step file"; done
  chk "$C1" "C1 ckpt"; chk "$YAW" "yaw table"; chk "$TOK" "navtest tokens"; chk "$BS.npz" "banked C1 seam"; chk "$BS.proposals.npz" "banked C1 proposals"; chk "$BS.report.json" "banked C1 seam report"; chk "$C0S.npz" "banked C0 seam"; chk "$PKX/eval/stage2_sft.py" "stage2_sft (read tip)"
  [ "$(sha256sum "$C1" | cut -d' ' -f1)" = "$C1_SHA" ] || FAILS="$FAILS C1 sha256 differs;"
  if [ "$DRY" != 1 ]; then
    [ "$(sha256sum "$BS.npz" | cut -d' ' -f1)" = "$BS_NPZ_SHA" ] || FAILS="$FAILS banked C1 seam sha256 differs;"
    [ "$(sha256sum "$BS.proposals.npz" | cut -d' ' -f1)" = "$BS_PROPS_SHA" ] || FAILS="$FAILS banked C1 proposals sha256 differs;"
  else say "DRY: banked-seam sha pins skipped (fixture)"; fi
  ( cd $NAVD && sha256sum -c CODE.sha256 > $LG/code_check.log 2>&1 ) || FAILS="$FAILS this build's CODE.sha256 does not verify (see $LG/code_check.log);"
  [ -n "$FAILS" ] && die "START checks failed:$FAILS"
  echo "trunk=fp32 scorer=fp32 tf32=on (card 3: setting (b), pinned, no sweep) comp0=$COMP0" > $M/START.DONE; say "START checks PASS: $(cat $M/START.DONE)"
fi
SP=fp32; TF=on

# ---------------------------------------------------------------- 4 SEAM
if [ ! -f $M/SEAM.DONE ]; then
  hold
  SEAM_ARGS="--ckpt $C1 --expect-sha256 $C1_SHA --pkg $PKX $SCORER_ARGS --scorer-precision $SP --tf32 $TF --tokens $TOK --yaw-table $YAW --seam-out $SD/seam.npz --props-out $SD/seam.proposals.npz --dump $SD/l2_dump.npz --log $SD/seam.log"
  if stubbed seam; then
    say "DRY_STUB seam: the fixture's fake planner runs the REAL ssp_select.install on the fixture tokens"
    $PYD -I $NAVD/dry/dry_fixture.py seam --fx $FX --out $SD $SCORER_ARGS --scorer-precision $SP > $LG/seam.log 2>&1 || die "fixture seam failed ($LG/seam.log)"
  elif [ "$DRY" = 1 ]; then
    memgate seam; dry "$PYD $NAVD/ssp_nav_seam.py $SEAM_ARGS   # takes the dev-box GPU lock inside (stage2_sft.take_lock), GPU, ~4.9 h MEASURED for the C1 seam"
    $PYD -I $NAVD/ssp_nav_seam.py $SEAM_ARGS --dry 2>&1 | head -3 | cut -c1-300; say "DRY complete at SEAM: nothing locked or run"; exit 0
  else
    for att in 1 2 3; do
      memgate seam; hold
      $PYD $NAVD/ssp_nav_seam.py $SEAM_ARGS > $LG/seam_$att.log 2>&1; rc=$?; say "seam attempt $att rc $rc: $(grep -a ZZSSNAV $LG/seam_$att.log | tail -2 | tr '\n' ' ' | cut -c1-260)"
      [ -f $SD/l2_dump.npz ] && [ -f $SD/seam.npz ] && [ -f $SD/seam.proposals.npz ] && break
      for f in $SD/seam.npz $SD/seam.proposals.npz $SD/seam.report.json $SD/l2_dump.npz; do [ -e "$f" ] && mv "$f" "$f.partial_aside_$att"; done
      [ $att -eq 3 ] && die "seam: 3 attempts without the three artifacts"
    done
  fi
  echo "ok $(date -u +%FT%TZ)" > $M/SEAM.DONE
fi
[ -f $SD/seam.report.json ] || [ -f $SD/seam.npz ] || die "no seam artifacts in $SD"

# ---------------------------------------------------------------- 5 ARMS
if [ ! -f $M/ARMS.DONE ]; then
  ARMS_ARGS="arms --banked-seam $BS.npz --banked-props $BS.proposals.npz --new-seam $SD/seam.npz --new-props $SD/seam.proposals.npz --dump $SD/l2_dump.npz --gate $OUT/gate.json --seams-dir $DATA/seams --out-dir $OUT --report-src $BS.report.json --expect-n $EXPECT_N"
  [ -f $L2RUN/navtest/out/picks.npz ] && ARMS_ARGS="$ARMS_ARGS --l2-picks $L2RUN/navtest/out/picks.npz"; [ "${SSP_COMP_SAME_DEVICE:-0}" = 1 ] && ARMS_ARGS="$ARMS_ARGS --comp-same-device"
  for nm in $BUILT; do for e in .npz .proposals.npz .report.json; do [ -e "$DATA/seams/stage2_$nm$e" ] && die "$DATA/seams/stage2_$nm$e exists without ARMS.DONE (an earlier partial build: move it aside by hand)"; done; done
  memgate arms
  $GATE_CPU 6000 3600 -- $PYD -I $NAVD/ssp_nav_arms.py $ARMS_ARGS > $LG/arms.log 2>&1; rc=$?
  if [ $rc -ne 0 ]; then echo "rc $rc: $(tail -1 $LG/arms.log | cut -c1-300)" > $M/ARMS.FAILED; die "ARMS rc $rc: CTRL-DET / identity / scorer-set / CTRL-COMP FAILED (stage FAILS = INVALID; nothing scored): $(tail -1 $LG/arms.log | cut -c1-200)"; fi
  date -u +%FT%TZ > $M/ARMS.DONE; say "ARMS DONE: $(grep -a ZZSSNAV_ARMS $LG/arms.log | tail -1 | cut -c1-300)"
fi

# ---------------------------------------------------------------- 6 SCORE (pinned harness; the seam exists so stage2_sft only scores)
export TANITAD_NAVSIM_ROOT=F:/Archive/devbox-C/navsim REFE_NAVTEST_DIR="$DATA" TANITAD_REPO="$TIPX" REFE_EVAL_DIR="$EVX" P5C_REFE_DIR="$PKX/refe"
export PYTHONPATH="$TIPX/stack;$TIPX/taniteval;$EVX;$EVX/p5c" TMP="$W/tmp" TEMP="$W/tmp" PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$W/tmp"
for NAME in $BUILT; do
  [ -f $M/SCORE_$NAME.DONE ] && continue
  CSV=$DATA/score/refe_stage2_$NAME/refe_stage2_$NAME.csv
  if stubbed score; then $PYD -I $NAVD/dry/dry_fixture.py score --fx $FX --name $NAME --data $DATA --picks $OUT/picks.npz > $LG/score_$NAME.log 2>&1 || die "fixture score $NAME failed"
  elif [ "$DRY" = 1 ]; then dry "memgate score_$NAME; $PYT $EVX/stage2_sft.py --ckpt $C1 --name $NAME --rule navsim_v1 --tokens $TOK --dump-proposals --ego-yaw-table $YAW   # CPU harness, scores only (seam exists)"; continue
  else
    memgate score_$NAME; hold
    "$PYT" "$EVX/stage2_sft.py" --ckpt "$C1" --name $NAME --rule navsim_v1 --tokens "$TOK" --dump-proposals --ego-yaw-table "$YAW" > $LG/score_$NAME.log 2>&1 < /dev/null; say "score $NAME rc $?"
  fi
  [ -f "$CSV" ] && [ "$(wc -l < "$CSV")" = $((EXPECT_N + 2)) ] || die "score $NAME: harness CSV absent or incomplete ($CSV)"
  date -u +%FT%TZ > $M/SCORE_$NAME.DONE
done

# ---------------------------------------------------------------- 7 READ (SS_s0 vs comp_0: p5c convert / tactical / strategic / pass-1 / identity / families, then the reader)
NEWSEAM=$DATA/seams/stage2_ss_s0; NEW=SSs0; LOW=ss_s0
if [ "$COMP0" = l2p_s0 ]; then CMPSEAM=$DATA/seams/stage2_l2p_s0; CMP=L2ps0; CMPCSV=$DATA/score/refe_stage2_l2p_s0/refe_stage2_l2p_s0.csv
else CMPSEAM=$BS; CMP=C1; CMPCSV=$DATA/score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv; fi
NEWCSV=$DATA/score/refe_stage2_ss_s0/refe_stage2_ss_s0.csv
step() { n=$1; fl=$2; shift 2; [ -f "$M/read_$n.DONE" ] && { say "skip $n"; return 0; }
  if [ "$DRY" = 1 ]; then dry "$GATE_CPU $fl 21600 -- $*   > $LG/read_$n.log"; return 0; fi
  hold; say "RUN $n"; $GATE_CPU $fl 21600 -- "$@" > "$LG/read_$n.log" 2>&1 && touch "$M/read_$n.DONE" || { say "FAIL $n (see $LG/read_$n.log)"; touch "$M/read_$n.FAILED"; die "read step $n failed"; }; }
P1=$OUT/pass1_$LOW; mkdir -p "$P1"
step convert 3000 $PYT "$EVX/p5c/p5c_read_prep.py" convert --arm "$NEW=$NEWSEAM.npz,$NEWSEAM.proposals.npz" "$CMP=$CMPSEAM.npz,$CMPSEAM.proposals.npz" --outdir "$OUT/plans_$LOW"
step tactical 3000 $PYT "$EVX/p5c/p5c_tactical.py" --seam C1=$NEWSEAM.npz C0=$CMPSEAM.npz base=$C0S.npz --dump C1=$NEWSEAM.proposals.npz --out "$OUT/tactical_$LOW.json"     # p5c_tactical's C1 = the arm under test, C0 = the comparator
step strat 3000 $PYT "$EVX/instruments/strategic_family.py" read --arm $NEW=$NEWSEAM.npz --base $CMP=$CMPSEAM.npz --out "$OUT/strategic_${NEW}_vs_$CMP.json"
step score1 7000 $PYT "$EVX/p5c/p5c_read_prep.py" score --plans-dir "$OUT/plans_$LOW" --out-dir "$P1" --procs 2 --python $NAV
step id_$NEW 3000 $PYT "$EVX/p5c/p5c_read_prep.py" identity --rows "$P1/rows_s*.jsonl" --arm $NEW --csv "$NEWCSV" --plans "$OUT/plans_$LOW/plans_$NEW.npz" --out "$OUT/identity_$NEW.json"
step id_$CMP 3000 $PYT "$EVX/p5c/p5c_read_prep.py" identity --rows "$P1/rows_s*.jsonl" --arm $CMP --csv "$CMPCSV" --plans "$OUT/plans_$LOW/plans_$CMP.npz" --out "$OUT/identity_$CMP.json"
step families 4000 $PYT "$EVX/p5c/p5c_families.py" --rows "$P1/rows_s*.jsonl" --arms $NEW $CMP --pairs $NEW:$CMP --out-dir "$OUT/families_$LOW" --python $NAV --repo $TIPX
say "RUN reader (always; cheap)"
if [ "$DRY" = 1 ]; then
  reader > $LG/read.log 2>&1; say "DRY reader rc $?: $(tail -1 $LG/read.log | cut -c1-420)"
  say "DRY complete: seam / harness were fixture stubs or printed; pass-1 / families printed (reader shows them PENDING)"; exit 0
fi
$GATE_CPU 4000 3600 -- $PYD -I $NAVD/ssp_navtest_read.py --p5c-dir "$EVX/p5c" --out-dir $OUT ${CFG:+--config $CFG} > $LG/read.log 2>&1 && say "read ok: $(tail -1 $LG/read.log | cut -c1-300)" || die "reader failed ($LG/read.log)"
date -u +%FT%TZ > $M/READ.DONE; date -u +%FT%TZ > $M/CHAIN.DONE; say "CHAIN DONE: $OUT/VERDICT_SS.txt"
