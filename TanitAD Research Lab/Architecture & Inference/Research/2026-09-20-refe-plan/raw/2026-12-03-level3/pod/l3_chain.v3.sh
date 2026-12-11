#!/bin/bash
# LEVEL 3 pod chain (build agent 2026-12-03).  Runs ON THE POD: /workspace/refe/run/l3_chain.sh  (DRY=1 prints every command and changes nothing).
# Stages, markers in $RUN/markers:  PRE -> REPRO -> GATE -> TRAIN (units) -> OOF -> DONE.  Re-running is idempotent: a stage with its marker is skipped; TRAIN auto-resumes from the newest COMPLETE state.
#   PRE.DONE | PRE.FAILED          label table sha256 + pod-index assertions (pre_check.py)
#   REPRO.DONE | REPRO.FAILED      CTRL-REPRO (PREREG_LEVEL3 sec 6), setting (b) fp32/fp32/tf32 on/batch 4 as recorded in PRECISION.json, NO sweep.  FAILED = a RESULT: the chain STOPS, the MM decides (Amendment 2/3).
#   GATE.OK                        $RUN/LAUNCH_TOKEN.json exists (the MM writes it from a real launch_gate mint; this script NEVER writes or edits it).  Refuses to start TRAIN without it.
#   TRAIN_SEED0.DONE | TRAIN_SEED1.DONE   (seed 0 = arms s0,red; seed 1 = arm s1)      OOF_STEP<S>.DONE (S in 0 250 500 1000 2000)      CV.DONE      DONE
# GPU protocol (/workspace/SHARING.md): every GPU process runs under `flock /workspace/locks/gpu.lock`, only while /workspace/locks/PRIORITY_refcv9 does not exist and nvidia-smi shows no compute app (both
# re-checked INSIDE the lock).  A refused unit waits and retries; a unit that returned rc!=0 STOPS the chain (marker CHAIN.FAILED).  Never run two copies: $RUN/chain.lock.
# Env knobs: STAGES="PRE REPRO" (default all), UNIT_STEPS (default 20 = ~41 min at the MEASURED 124 s/step of the fp32+TF32 smoke, 12 models; the bf16 33.1 s/step is NOT the certified setting), STATE_EVERY (default 10), MAX_UNITS.
R=${R:-/workspace/refe}; RUN=$R/run; M=$RUN/markers; LOGS=$R/logs
# v2 (land prep 2026-12-04): the trainer MUST run from <PKG>/refe so that its token check (HERE.parent = PKG) measures the SAME tree the gate minted over (refe/ code/ splits/).  PKG = the landed commit, cut by pod_mint.sh pkg.
PKG=${PKG:-$R/l3/pkg_l3}; CODE=${CODE:-$PKG/refe}
PY=$R/venv/bin/python; LOCK=/workspace/locks/gpu.lock; PRIO=/workspace/locks/PRIORITY_refcv9
DRY=${DRY:-0}; STAGES=${STAGES:-"PRE REPRO GATE TRAIN OOF DONE"}
UNIT_STEPS=${UNIT_STEPS:-20}; STATE_EVERY=${STATE_EVERY:-10}; MAX_UNITS=${MAX_UNITS:-200}
C1=$R/ckpt/p5c/c1/model_final.pt; C1_SHA=f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4
CALIB=$R/smoke/calib_table_564.json
TAB=$R/labels/labels7760.npz; TAB_SHA=874263af2b8bdd61813a8b4afed03a20c4c338592510e9a5cd3edf54ed80008a
IDX=$R/index_l3_pod.csv; IDX_AGENT=$R/index_l2_pod.csv; IDX_ORIG=$R/index_l2.csv
TOKEN=$RUN/LAUNCH_TOKEN.json        # seed 0 (profile refe_level3_s0red)
TOKEN_S1=$RUN/LAUNCH_TOKEN_S1.json   # seed 1 (profile refe_level3_s1): a DIFFERENT profile, so a DIFFERENT token (verify_token refuses a token of another profile)
# setting (b) of Level 2's PRECISION.json (chosen: fp32 / fp32 / tf32 on / batch 4); REPRO certifies it on this pod, TRAIN and OOF use it.
TRUNK_P=fp32; SCORER_P=fp32; TF32=on
[ "$DRY" = 1 ] || mkdir -p $M $LOGS $RUN
log() { if [ "$DRY" = 1 ]; then echo "$(date -u +%FT%TZ) $*"; else echo "$(date -u +%FT%TZ) $*" | tee -a $LOGS/l3_chain.log; fi; }
run() { if [ "$DRY" = 1 ]; then echo "DRY> $*"; return 0; fi; "$@"; }
want() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
export PYTHONPATH=$CODE REFE_BACKBONE_ROOT=$R/smoke/empty_bb PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [ "$DRY" != 1 ]; then exec 9>$RUN/chain.lock; flock -n 9 || { echo "another chain holds $RUN/chain.lock"; exit 9; }; fi
fail() { log "CHAIN FAILED: $1"; [ "$DRY" = 1 ] || echo "$1 $(date -u +%FT%TZ)" > $M/CHAIN.FAILED; exit 1; }
[ "$DRY" = 1 ] || { [ -f $M/CHAIN.FAILED ] && { echo "CHAIN.FAILED present: $(cat $M/CHAIN.FAILED). Inspect, delete it to resume."; exit 1; }; }

# one GPU process under the protocol.  rc 75 = PRIORITY_refcv9 appeared, 76 = another compute app, 77 = lock wait timeout -> caller retries; any other rc = the job's own.
gpu_run() {      # gpu_run <logfile> cmd...   (stdout+stderr APPENDED to the logfile; nothing is opened in DRY)
  local lf=$1; shift
  if [ "$DRY" = 1 ]; then echo "DRY> [flock $LOCK; refuse if $PRIO exists or nvidia-smi compute apps non-empty] $* >> $lf"; return 0; fi
  flock -E 77 -w 600 $LOCK bash -c 'if [ -e "$1" ]; then exit 75; fi; if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then exit 76; fi; lf=$2; shift 2; exec "$@" >> "$lf" 2>&1' _ $PRIO "$lf" "$@"
}
gpu_retry() {      # gpu_run until it is not a protocol refusal; waits (poll 60 s) while PRIORITY_refcv9 exists
  local rc
  while :; do
    [ "$DRY" = 1 ] || while [ -e $PRIO ]; do sleep 60; done
    gpu_run "$@"; rc=$?
    case $rc in 75|76|77) log "GPU protocol refusal rc $rc: wait 120 s"; [ "$DRY" = 1 ] && return 0; sleep 120;; *) return $rc;; esac
  done
}

# ------------------------------------------------------------------ PRE
if want PRE && [ ! -f $M/PRE.DONE ]; then
  log "PRE: sha256 of the label table + pod index"
  if [ "$DRY" = 1 ]; then echo "DRY> sha256sum $TAB must equal $TAB_SHA; $PY $R/labels/make_pod_index.py $IDX_ORIG $TAB $IDX; $PY $RUN/pre_check.py $TAB $TAB_SHA $IDX $IDX_AGENT $IDX_ORIG"
  else
    [ -f $TAB ] || { echo "table missing ($TAB.part is the unfinished upload)" > $M/PRE.FAILED; fail "PRE: $TAB absent"; }
    [ "$(sha256sum $TAB | cut -d' ' -f1)" = "$TAB_SHA" ] || { echo "table sha256 mismatch" > $M/PRE.FAILED; fail "PRE: table sha256 mismatch"; }
    $PY $R/labels/make_pod_index.py $IDX_ORIG $TAB $IDX >> $LOGS/pre.log 2>&1 || fail "PRE: make_pod_index failed"
    $PY $RUN/pre_check.py $TAB $TAB_SHA $IDX $IDX_AGENT $IDX_ORIG > $RUN/pre_check.out 2>&1; rc=$?
    cat $RUN/pre_check.out | tee -a $LOGS/l3_chain.log
    if [ $rc -ne 0 ]; then date -u +%FT%TZ > $M/PRE.FAILED; fail "PRE: index assertions failed (see $RUN/pre_check.out)"; fi
    date -u +%FT%TZ > $M/PRE.DONE
  fi
fi

# ------------------------------------------------------------------ REPRO  (<= 15 GPU-min: 300 tokens x 1 setting)
if want REPRO && [ ! -f $M/REPRO.DONE ] && [ ! -f $M/REPRO.FAILED ]; then
  [ "$DRY" = 1 ] || [ -f $M/PRE.DONE ] || fail "REPRO needs PRE.DONE"
  log "REPRO: setting (b) $TRUNK_P/$SCORER_P/tf32 $TF32/b4, first 300 sorted pool tokens, no sweep"
  gpu_retry $LOGS/repro.log $PY $CODE/l2_repro.py --index $IDX --ckpt $C1 --ckpt-sha256 $C1_SHA --calib-table $CALIB --calib table --trunk-precision $TRUNK_P --scorer-precision $SCORER_P --tf32 $TF32 \
      --n-tokens 300 --batch 4 --device cuda --out $RUN/ctrl_repro_pod.json
  rc=$?
  if [ "$DRY" != 1 ]; then
    tail -2 $LOGS/repro.log | tee -a $LOGS/l3_chain.log
    if [ $rc -eq 0 ]; then date -u +%FT%TZ > $M/REPRO.DONE; elif [ $rc -eq 3 ]; then date -u +%FT%TZ > $M/REPRO.FAILED; fail "REPRO FAILED the bar (a RESULT: no other setting is tried here; the MM decides under Amendment 2/3)"; else fail "REPRO crashed rc $rc"; fi
  fi
fi
[ -f $M/REPRO.FAILED ] && [ "$DRY" != 1 ] && { log "REPRO.FAILED present: stop"; exit 1; }

# ------------------------------------------------------------------ GATE
if want GATE && [ ! -f $M/GATE.OK ]; then
  if [ "$DRY" = 1 ]; then echo "DRY> refuse unless $TOKEN exists ($( [ -f $TOKEN ] && echo PRESENT || echo absent)); never written by this script"
  else
    [ -f $TOKEN ] || { log "GATE: no $TOKEN: the MM writes it from a real launch-gate mint.  TRAIN does not start."; exit 4; }
    date -u +%FT%TZ > $M/GATE.OK
  fi
fi

# ------------------------------------------------------------------ TRAIN (units)
targv() {   # seed arms out  (the SAME argv in every unit: the token binds it; --unit-steps is the only lever a unit length may change)
  echo --index $IDX --ckpt $C1 --ckpt-sha256 $C1_SHA --calib-table $CALIB --calib table --out $3 --seed $1 --arms $2 --steps 2000 --lr 5e-05 --lora-lr 5e-05 --warmup 50 --weight-decay 0.01 \
       --lora-weight-decay 0.0 --train-scene-proj 0 --batch 8 --micro-batch 1 --grad-ckpt 0 --gamma 2.0 --save-steps 0,250,500,1000,2000 --red-seed 20261127 --trunk-precision $TRUNK_P \
       --scorer-precision $SCORER_P --tf32 $TF32 --io-threads 6 --device cuda --state-every $STATE_EVERY --unit-steps $UNIT_STEPS
}
tok_of() { if [ "$1" = 1 ]; then echo $TOKEN_S1; else echo $TOKEN; fi; }
train_seed() {  # seed arms name
  [ "$DRY" = 1 ] || [ -f "$(tok_of $1)" ] || fail "TRAIN seed $1: no $(tok_of $1) (mint it with pod_mint.sh mint s$1)"
  local out=$RUN/l3_seed$1 n=0 rc
  [ -f $M/TRAIN_SEED$1.DONE ] && return 0
  while [ $n -lt $MAX_UNITS ]; do
    n=$((n+1)); log "TRAIN seed $1 arms $2 unit $n"
    if [ "$DRY" = 1 ]; then echo "DRY> TANITAD_L3_GATE_TOKEN=$(tok_of $1) [gpu_retry] $PY $CODE/l3_train.py $(targv $1 $2 $out)"; return 0; fi
    TANITAD_L3_GATE_TOKEN=$(tok_of $1) gpu_retry $LOGS/train_seed$1.log $PY $CODE/l3_train.py $(targv $1 $2 $out); rc=$?
    [ $rc -eq 0 ] || fail "TRAIN seed $1 unit $n rc $rc (tail: $(tail -c 300 $LOGS/train_seed$1.log | tr '\n' ' '))"
    if grep -q '"complete": true' $out/unit_status.json 2>/dev/null; then date -u +%FT%TZ > $M/TRAIN_SEED$1.DONE; log "TRAIN seed $1 COMPLETE after $n unit(s)"; return 0; fi
    log "unit $n done: $(cat $out/unit_status.json)"
  done
  fail "TRAIN seed $1: MAX_UNITS $MAX_UNITS reached"
}
# v3 (MM 2026-12-04, AMENDMENT_1_LEVEL3 sec 3): seed 1 trains ONLY after the MM writes $M/S1_GO (L3_s0 CV-eligible).  Without it the chain
# runs OOF + CV for s0,red and stops at DONE_S0; re-running the chain after S1_GO trains s1, runs its OOF + CV and writes DONE.
if want TRAIN; then
  [ "$DRY" = 1 ] || [ -f $M/GATE.OK ] || fail "TRAIN needs GATE.OK"
  train_seed 0 s0,red
  if [ -f $M/S1_GO ] || [ "$DRY" = 1 ]; then train_seed 1 s1; else log "TRAIN seed 1 NOT started: no $M/S1_GO (Amendment 1 sec 3)"; fi
fi

# ------------------------------------------------------------------ OOF (one invocation per saved step: each is its own unit under the GPU protocol) + CV (CPU)
if want OOF; then
  [ "$DRY" = 1 ] || [ -f $M/TRAIN_SEED0.DONE ] || fail "OOF needs TRAIN_SEED0.DONE"
  for K in 0 1; do
   [ $K = 1 ] && { [ -f $M/TRAIN_SEED1.DONE ] || [ "$DRY" = 1 ]; } || [ $K = 0 ] || continue
   P=""; [ $K = 1 ] && P=S1_
   for S in 0 250 500 1000 2000; do
    [ -f $M/OOF_${P}STEP$S.DONE ] && continue
    log "OOF seed $K step $S"
    gpu_retry $LOGS/oof.log $PY $CODE/l3_train.py oof --runs $RUN/l3_seed$K --index $IDX --ckpt $C1 --ckpt-sha256 $C1_SHA --calib-table $CALIB --calib table --oof-batch 4 --oof-steps $S \
        --trunk-precision $TRUNK_P --scorer-precision $SCORER_P --tf32 $TF32 --io-threads 6 --device cuda --out $RUN/oof; rc=$?
    [ "$DRY" = 1 ] || { [ $rc -eq 0 ] || fail "OOF seed $K step $S rc $rc"; date -u +%FT%TZ > $M/OOF_${P}STEP$S.DONE; }
   done
  done
  if [ ! -f $M/CV_S0.DONE ]; then
    for A in s0 red; do run $PY $CODE/l2_cv.py --index $IDX --oof-dir $RUN/oof --arm $A --out $RUN/cv_select_l3_$A.json || fail "CV $A"; done
    [ "$DRY" = 1 ] || date -u +%FT%TZ > $M/CV_S0.DONE
  fi
  if { [ -f $M/OOF_S1_STEP2000.DONE ] || [ "$DRY" = 1 ]; } && [ ! -f $M/CV.DONE ]; then
    run $PY $CODE/l2_cv.py --index $IDX --oof-dir $RUN/oof --arm s1 --out $RUN/cv_select_l3_s1.json || fail "CV s1"
    [ "$DRY" = 1 ] || date -u +%FT%TZ > $M/CV.DONE
  fi
fi
if want DONE; then
  if [ "$DRY" = 1 ]; then echo "DRY> write $M/DONE_S0 (and $M/DONE once CV.DONE)"
  elif [ -f $M/CV.DONE ]; then date -u +%FT%TZ > $M/DONE; log "DONE"
  elif [ -f $M/CV_S0.DONE ]; then date -u +%FT%TZ > $M/DONE_S0; log "DONE_S0: s0 + red trained, OOF + CV read; the MM decides S1_GO (Amendment 1 sec 3)"; fi
fi
