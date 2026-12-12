#!/bin/bash
# SSPOOL pod chain (build agent 2026-12-04; modelled on Level 3's l3_chain.v3.sh).  Runs ON THE POD: /workspace/refe/run_ssp/ssp_chain.sh   (DRY=1 prints every command and changes nothing).
# Stages, markers in $RUN/markers:  PRE -> REPRO -> PACE -> GATE -> TRAIN (units) -> OOF -> CV -> DONE.  Re-running is idempotent: a stage with its marker is skipped; TRAIN auto-resumes from the newest COMPLETE state.
#   PRE.DONE | PRE.FAILED        ssp_pod_check.py on the SS pod index and the L2p pod index (MM resolution Q7): rows == the dev-box index row for row except the frame root, every frame and data file exists + sha256,
#                                the fold rule, the SS real rows == the L2p index byte for byte; BOTH index sha256 are written to $RUN/pre_check_*.out
#   REPRO.DONE | REPRO.FAILED    CTRL-REPRO (card section 6) at setting (b) on the pod: the first 300 sorted REAL tokens (L2p pod index) AND CTRL-REPRO-SS on the first 300 sorted SimScale tokens (ss-only index);
#                                BEFORE the device's first training step.  FAILED = a RESULT: the chain STOPS, the MM decides (an amendment), no other setting is tried here.
#   PACE.DONE                    a 20-step GPU smoke of each arm (gate-mode flags, no token): the measured s/step replaces the card's 0.55-1.0 guess (card section 8, UNVERIFIED there)
#   GATE.OK                      the launch tokens exist (the MM mints them with launch_gate.py run from the landed pkg; this script NEVER writes or edits one)
#   TRAIN_<ARM>.DONE             <ARM> in SS_S0RED L2P_S0RED (seed 0, arms s0,red) and, ONLY after the MM writes $M/S1_GO (R7), SS_S1 and L2P_S1 (Q3: L2P_S1 also needs $M/COMP_IS_L2P)
#   OOF_<ARM>_STEP<S>.DONE       ssp_train.py oof on the JUDGE pod index only (the trainer REFUSES an index with a SimScale row)
#                                AMENDMENT_1_SSPOOL (MM 2026-12-06): IDX_L2P = index_l2md (metadata-route labels) TRAINS; IDX_JUDGE = the DB-route index_l2 pod index (ssp_stage_pod.py, over labels7760.npz) is what OOF and CV
#                                read (l2_cv.py takes its labels from --index), checked in PRE by ssp_pod_check (vs index_l2.csv) and ssp_judge_align (CTRL-JUDGE-ALIGN)
#   CV_<ARM>.DONE                l2_cv.py on the JUDGE index; CTRL-OOFREAL: the SS OOF tokens_sha256 == the L2p OOF tokens_sha256
# GPU protocol (card section 8, /workspace/SHARING.md): every GPU process runs under `flock /workspace/locks/gpu.lock`, only while /workspace/locks/PRIORITY_refcv9 does not exist and nvidia-smi shows no compute app
# (both re-checked INSIDE the lock).  A refused unit waits and retries; a unit that returned rc != 0 STOPS the chain (marker CHAIN.FAILED).  Never run two copies: $RUN/chain.lock.
# FAMILY (default ssp): ssp = the SSPOOL arms exactly as before (RUN $R/run_ssp, gamma 2.0, order "ss l2p"); bce = REFe-BCE (PREREG_REFE_BCE, 2026-12-12): arms L2PBCE_S0RED then SSBCE_S0RED (profiles refe_l2pbce_s0red / refe_ssbce_s0red),
#            gamma 0.0, RUN $R/run_bce, LOGS $R/logs_bce, the ss-only index under $RUN (nothing under run_ssp, logs or $R/ssp is written), no S1 arms (seed 1 is a later card step).  GAMMA is the --gamma of every TRAIN/PACE argv (default 2.0 / 0.0 by family);
#            the profile's pin refuses any other value at the mint.  PKG defaults to $R/ssp/pkg_ssp (ssp) / $R/ssp/pkg_bce (bce).  RUN may be set, but FAMILY=bce REFUSES a RUN named run_ssp (it holds the only copy of the gamma-2 OOF arrays).
# OOF_ONEPASS (default 0): 1 = ONE ssp_train.py oof call per arm scoring every step in OOF_STEPS (one frozen-trunk pass instead of one per step); refused unless $M/OOF_ONEPASS.OK exists (written by ssp_oof_onepass_check.py after the
#            64-token bit-equal check passes on the GPU) and unless no per-step OOF marker of the arm exists.  OOF_STEPS (default "0 250 500 1000 2000").
# Env knobs: STAGES (default all), ORDER ("ss l2p"), UNIT_STEPS (default 40, state saved every STATE_EVERY=20 and at the unit end; the argv carries both, ONE token covers every unit: never change them after the mint),
#            MAX_UNITS.  The unit length is a pace choice: aim for <= ~1 h per unit from PACE's measured s/step (units x steps x s/step, 12 models share one trunk pass).
R=${R:-/workspace/refe}; FAMILY=${FAMILY:-ssp}
case $FAMILY in
  ssp) F_RUN=$R/run_ssp; F_GAMMA=2.0; F_ORDER="ss l2p"; F_SFX=""; F_LOGS=$R/logs; F_PKG=$R/ssp/pkg_ssp;;
  bce) F_RUN=$R/run_bce; F_GAMMA=0.0; F_ORDER="l2p ss"; F_SFX="BCE"; F_LOGS=$R/logs_bce; F_PKG=$R/ssp/pkg_bce;;
  *) echo "REFUSED: FAMILY must be ssp or bce, not '$FAMILY'"; exit 2;;
esac
RUN=${RUN:-$F_RUN}; M=$RUN/markers; LOGS=${LOGS:-$F_LOGS}; GAMMA=${GAMMA:-$F_GAMMA}
if [ "$FAMILY" != ssp ]; then case "${RUN%/}" in */run_ssp) echo "REFUSED: FAMILY=$FAMILY must never use $RUN (it holds the gamma-2 SSPOOL run, the only copy of its OOF arrays)"; exit 2;; esac; fi
# the trainer MUST run from <PKG>/refe so that its token check (HERE.parent = PKG) measures the tree the gate minted over (refe/ code/ splits/); PKG = the landed commit cut by the pod mint script
PKG=${PKG:-$F_PKG}; CODE=${CODE:-$PKG/refe}
PY=${PY:-$R/venv/bin/python}; LOCK=${LOCK:-/workspace/locks/gpu.lock}; PRIO=${PRIO:-/workspace/locks/PRIORITY_refcv9}
DRY=${DRY:-0}; STAGES=${STAGES:-"PRE REPRO PACE GATE TRAIN OOF CV DONE"}; ORDER=${ORDER:-"$F_ORDER"}; OOF_ONEPASS=${OOF_ONEPASS:-0}; OOF_STEPS=${OOF_STEPS:-"0 250 500 1000 2000"}
UNIT_STEPS=${UNIT_STEPS:-40}; STATE_EVERY=${STATE_EVERY:-20}; MAX_UNITS=${MAX_UNITS:-400}
C1=${C1:-$R/ckpt/p5c/c1/model_final.pt}; C1_SHA=f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4
CALIB=${CALIB:-$R/smoke/calib_table_564.json}
IDX_SS=${IDX_SS:-$R/ssp/index_ss_pod.csv}; IDX_L2P=${IDX_L2P:-$R/ssp/index_l2p_pod.csv}; if [ "$FAMILY" = ssp ]; then IDX_SSONLY=${IDX_SSONLY:-$R/ssp/index_ss_only_pod.csv}; else IDX_SSONLY=${IDX_SSONLY:-$RUN/index_ss_only_pod.csv}; fi
DEV_SS=${DEV_SS:-$R/ssp/dev/index_ss.csv}; DEV_L2=${DEV_L2:-$R/ssp/dev/index_l2md.csv}
IDX_JUDGE=${IDX_JUDGE:-$R/ssp/index_judge_pod.csv}; DEV_JUDGE=${DEV_JUDGE:-$R/ssp/dev/index_l2.csv}   # AMENDMENT_1: the judge reads DB-route labels only
TRUNK_P=fp32; SCORER_P=fp32; TF32=on; CALIBM=table                    # setting (b): pinned by the profiles (card section 3), no sweep
export PYTHONPATH=$CODE REFE_BACKBONE_ROOT=$R/smoke/empty_bb PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_NO_CUDA_MEMORY_CACHING=1
[ "$DRY" = 1 ] || mkdir -p $M $LOGS $RUN
log() { if [ "$DRY" = 1 ]; then echo "$(date -u +%FT%TZ) $*"; else echo "$(date -u +%FT%TZ) $*" | tee -a $LOGS/ssp_chain.log; fi; }
run() { if [ "$DRY" = 1 ]; then echo "DRY> $*"; return 0; fi; "$@"; }
want() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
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

# arm table: name -> profile, pool, seed, arms, token file, index.  (ARM = SS_S0RED | L2P_S0RED | SS_S1 | L2P_S1; FAMILY=bce: SSBCE_S0RED | L2PBCE_S0RED)
pool_of() { case $1 in SS_*|SSBCE_*) echo union;; L2P_*|L2PBCE_*) echo real;; esac; }
seed_of() { case $1 in *_S1) echo 1;; *) echo 0;; esac; }
arms_of() { case $1 in *_S1) echo s1;; *) echo s0,red;; esac; }
idx_of()  { case $1 in SS_*|SSBCE_*) echo $IDX_SS;; L2P_*|L2PBCE_*) echo $IDX_L2P;; esac; }
arm_name() { echo $(echo $1 | tr 'a-z' 'A-Z')${F_SFX}_S0RED; }   # arm_name ss | l2p  ->  SS_S0RED | L2P_S0RED  (bce: SSBCE_S0RED | L2PBCE_S0RED)
tok_of()  { echo $RUN/LAUNCH_TOKEN_$1.json; }
out_of()  { echo $RUN/run_$(echo $1 | tr 'A-Z' 'a-z'); }
oof_of()  { echo $RUN/oof_$(echo $1 | tr 'A-Z' 'a-z'); }
targv() {   # ARM out  (the SAME argv in every unit: the token binds it; --unit-steps is the only lever a unit length may change, and it is IN the argv)
  echo --index $(idx_of $1) --pool $(pool_of $1) --ckpt $C1 --ckpt-sha256 $C1_SHA --calib-table $CALIB --calib $CALIBM --out $2 --seed $(seed_of $1) --arms $(arms_of $1) --steps 2000 --lr 5e-05 --warmup 50 \
       --weight-decay 0.01 --batch 8 --gamma $GAMMA --save-steps 0,250,500,1000,2000 --red-seed 20261127 --trunk-precision $TRUNK_P --scorer-precision $SCORER_P --tf32 $TF32 --io-threads 6 --device cuda \
       --state-every $STATE_EVERY --unit-steps $UNIT_STEPS
}
arm_list() {  # the arms this chain runs now, in ORDER; the s1 arms only after the MM's go (R7 / Q3)
  local o a
  for o in $ORDER; do
    arm_name $o
  done
  [ -z "$F_SFX" ] || return 0                                                    # REFe-BCE has no s1 arms (seed 1 is trained only after the card's outcome, with its own profile and go)
  for o in $ORDER; do
    a=$(echo $o | tr 'a-z' 'A-Z')
    if [ "$DRY" = 1 ] || { [ -f $M/S1_GO ] && { [ "$a" = SS ] || [ -f $M/COMP_IS_L2P ]; }; }; then echo ${a}_S1; fi
  done
}

# ------------------------------------------------------------------ PRE (Q7)
if want PRE && [ ! -f $M/PRE.DONE ]; then
  log "PRE: ssp_pod_check.py on the SS pod index and the L2p pod index"
  if [ "$DRY" = 1 ]; then
    echo "DRY> $PY $CODE/ssp_pod_check.py --pod-index $IDX_L2P --dev-index $DEV_L2 --out $RUN/pre_check_l2p.json"
    echo "DRY> $PY $CODE/ssp_pod_check.py --pod-index $IDX_SS --dev-index $DEV_SS --l2p-pod-index $IDX_L2P --out $RUN/pre_check_ss.json"
    echo "DRY> $PY $CODE/ssp_union.py --ss-only-from $IDX_SS --out $IDX_SSONLY"
    echo "DRY> $PY $CODE/ssp_pod_check.py --pod-index $IDX_JUDGE --dev-index $DEV_JUDGE --out $RUN/pre_check_judge.json"
    echo "DRY> $PY $CODE/ssp_judge_align.py --judge $IDX_JUDGE --train $IDX_L2P --out $RUN/ctrl_judge_align.json"
  else
    $PY $CODE/ssp_pod_check.py --pod-index $IDX_L2P --dev-index $DEV_L2 --out $RUN/pre_check_l2p.json > $RUN/pre_check_l2p.out 2>&1; rc1=$?
    $PY $CODE/ssp_pod_check.py --pod-index $IDX_SS --dev-index $DEV_SS --l2p-pod-index $IDX_L2P --out $RUN/pre_check_ss.json > $RUN/pre_check_ss.out 2>&1; rc2=$?
    $PY $CODE/ssp_pod_check.py --pod-index $IDX_JUDGE --dev-index $DEV_JUDGE --out $RUN/pre_check_judge.json > $RUN/pre_check_judge.out 2>&1; rc3=$?
    $PY $CODE/ssp_judge_align.py --judge $IDX_JUDGE --train $IDX_L2P --out $RUN/ctrl_judge_align.json > $RUN/ctrl_judge_align.out 2>&1; rc4=$?
    cat $RUN/pre_check_l2p.out $RUN/pre_check_ss.out $RUN/pre_check_judge.out $RUN/ctrl_judge_align.out | tee -a $LOGS/ssp_chain.log
    if [ $rc1 -ne 0 ] || [ $rc2 -ne 0 ] || [ $rc3 -ne 0 ] || [ $rc4 -ne 0 ]; then date -u +%FT%TZ > $M/PRE.FAILED; fail "PRE: pod index assertions failed (see $RUN/pre_check_*.out)"; fi
    $PY $CODE/ssp_union.py --ss-only-from $IDX_SS --out $IDX_SSONLY >> $LOGS/ssp_chain.log 2>&1 || fail "PRE: ss-only index"
    date -u +%FT%TZ > $M/PRE.DONE
  fi
fi

# ------------------------------------------------------------------ REPRO (<= 20 GPU-min: 2 x 300 tokens x 1 setting)
repro_one() {   # name index out
  gpu_retry $LOGS/repro_$1.log $PY $CODE/l2_repro.py --index $2 --ckpt $C1 --ckpt-sha256 $C1_SHA --calib-table $CALIB --calib $CALIBM --trunk-precision $TRUNK_P --scorer-precision $SCORER_P --tf32 $TF32 \
      --n-tokens 300 --batch 4 --device cuda --out $3
}
if want REPRO && [ ! -f $M/REPRO.DONE ] && [ ! -f $M/REPRO.FAILED ]; then
  [ "$DRY" = 1 ] || [ -f $M/PRE.DONE ] || fail "REPRO needs PRE.DONE"
  log "REPRO: setting (b) $TRUNK_P/$SCORER_P/tf32 $TF32/b4: real tokens (L2p index) then CTRL-REPRO-SS (ss-only index); no sweep"
  repro_one real $IDX_L2P $RUN/ctrl_repro_pod.json; rc=$?
  if [ "$DRY" != 1 ] && [ $rc -ne 0 ]; then if [ $rc -eq 3 ]; then date -u +%FT%TZ > $M/REPRO.FAILED; fail "REPRO FAILED the bar (a RESULT: the MM decides under an amendment)"; else fail "REPRO crashed rc $rc"; fi; fi
  repro_one ss $IDX_SSONLY $RUN/ctrl_repro_ss_pod.json; rc=$?
  if [ "$DRY" != 1 ]; then
    tail -2 $LOGS/repro_real.log $LOGS/repro_ss.log | tee -a $LOGS/ssp_chain.log
    if [ $rc -eq 0 ]; then date -u +%FT%TZ > $M/REPRO.DONE; elif [ $rc -eq 3 ]; then date -u +%FT%TZ > $M/REPRO.FAILED; fail "CTRL-REPRO-SS FAILED the bar (INVALID: the MM decides)"; else fail "REPRO-SS crashed rc $rc"; fi
  fi
fi
[ -f $M/REPRO.FAILED ] && [ "$DRY" != 1 ] && { log "REPRO.FAILED present: stop"; exit 1; }

# ------------------------------------------------------------------ PACE (20 gate-mode GPU steps per pool kind: the measured s/step; no token, no checkpoint kept)
if want PACE && [ ! -f $M/PACE.DONE ]; then
  [ "$DRY" = 1 ] || [ -f $M/REPRO.DONE ] || fail "PACE needs REPRO.DONE"
  for A in $(arm_name ss) $(arm_name l2p); do
    O=$RUN/pace_$(echo $A | tr 'A-Z' 'a-z')
    [ "$DRY" = 1 ] || rm -rf "${O:?}"
    log "PACE $A"
    gpu_retry $LOGS/pace.log $PY $CODE/ssp_train.py $(targv $A $O | sed -E 's/--save-steps [^ ]+/--save-steps 0,20/') --smoke-steps 20; rc=$?
    [ "$DRY" = 1 ] || { [ $rc -eq 0 ] || fail "PACE $A rc $rc"; cp $O/step_times.jsonl $RUN/pace_$(echo $A | tr 'A-Z' 'a-z')_step_times.jsonl; rm -rf "${O:?}"; }     # keep the timing, delete the smoke's own checkpoints
  done
  [ "$DRY" = 1 ] || { date -u +%FT%TZ > $M/PACE.DONE; log "PACE: s/step in $RUN/pace_*/step_times.jsonl (the first 3 steps are warm-up)"; }
fi

# ------------------------------------------------------------------ GATE
if want GATE && [ ! -f $M/GATE.OK ]; then
  for A in $(arm_list); do
    if [ "$DRY" = 1 ]; then echo "DRY> refuse unless $(tok_of $A) exists ($( [ -f $(tok_of $A) ] && echo PRESENT || echo absent)); never written by this script"
    else [ -f $(tok_of $A) ] || { log "GATE: no $(tok_of $A): the MM mints it with launch_gate.py run --profile <refe_ss_s0red|refe_l2p_s0red|refe_ss_s1|refe_l2p_s1|refe_l2pbce_s0red|refe_ssbce_s0red> (ssp_pod_mint.sh).  TRAIN does not start."; exit 4; }; fi
  done
  [ "$DRY" = 1 ] || date -u +%FT%TZ > $M/GATE.OK
fi

# ------------------------------------------------------------------ TRAIN (units)
train_arm() {  # ARM
  local A=$1 out n=0 rc
  out=$(out_of $A)
  [ "$DRY" = 1 ] || [ -f "$(tok_of $A)" ] || fail "TRAIN $A: no $(tok_of $A)"
  [ -f $M/TRAIN_$A.DONE ] && return 0
  while [ $n -lt $MAX_UNITS ]; do
    n=$((n+1)); log "TRAIN $A unit $n"
    if [ "$DRY" = 1 ]; then echo "DRY> TANITAD_SS_GATE_TOKEN=$(tok_of $A) [gpu_retry] $PY $CODE/ssp_train.py $(targv $A $out)"; return 0; fi
    TANITAD_SS_GATE_TOKEN=$(tok_of $A) gpu_retry $LOGS/train_$A.log $PY $CODE/ssp_train.py $(targv $A $out); rc=$?
    [ $rc -eq 0 ] || fail "TRAIN $A unit $n rc $rc (tail: $(tail -c 300 $LOGS/train_$A.log | tr '\n' ' '))"
    if grep -q '"complete": true' $out/unit_status.json 2>/dev/null; then date -u +%FT%TZ > $M/TRAIN_$A.DONE; log "TRAIN $A COMPLETE after $n unit(s)"; return 0; fi
    log "unit $n done: $(cat $out/unit_status.json)"
  done
  fail "TRAIN $A: MAX_UNITS $MAX_UNITS reached"
}
if want TRAIN; then
  [ "$DRY" = 1 ] || [ -f $M/GATE.OK ] || fail "TRAIN needs GATE.OK"
  for A in $(arm_list); do train_arm $A; done
fi

# ------------------------------------------------------------------ OOF (JUDGE pod index only, AMENDMENT_1; one invocation per saved step) + CV (CPU) + CTRL-OOFREAL
if want OOF; then
  [ "$OOF_ONEPASS" != 1 ] || [ "$DRY" = 1 ] || [ -f $M/OOF_ONEPASS.OK ] || fail "OOF_ONEPASS=1 needs $M/OOF_ONEPASS.OK (ssp_oof_onepass_check.py --marker, after its 64-token bit-equal check passed on the GPU)"
  for A in $(arm_list); do
    [ "$DRY" = 1 ] || [ -f $M/TRAIN_$A.DONE ] || continue
    if [ "$OOF_ONEPASS" = 1 ]; then      # ONE call, one frozen-trunk pass, every step of OOF_STEPS (the logits equal one call per step: ssp_oof_onepass_check.py)
      n_done=0; for S in $OOF_STEPS; do [ -f $M/OOF_${A}_STEP$S.DONE ] && n_done=$((n_done+1)); done
      n_all=$(echo $OOF_STEPS | wc -w)
      [ $n_done -eq $n_all ] && continue
      [ $n_done -eq 0 ] || fail "OOF_ONEPASS=1 but $n_done of $n_all per-step OOF markers of $A exist: finish this arm with OOF_ONEPASS=0"
      log "OOF $A steps $OOF_STEPS (one pass)"
      gpu_retry $LOGS/oof_$A.log $PY $CODE/ssp_train.py oof --runs $(out_of $A) --index $IDX_JUDGE --ckpt $C1 --ckpt-sha256 $C1_SHA --calib-table $CALIB --calib $CALIBM --oof-batch 4 --oof-steps $(echo $OOF_STEPS | tr ' ' ',') \
          --trunk-precision $TRUNK_P --scorer-precision $SCORER_P --tf32 $TF32 --io-threads 6 --device cuda --out $(oof_of $A); rc=$?
      [ "$DRY" = 1 ] || { [ $rc -eq 0 ] || fail "OOF $A (one pass) rc $rc"; for S in $OOF_STEPS; do date -u +%FT%TZ > $M/OOF_${A}_STEP$S.DONE; done; }
      continue
    fi
    for S in $OOF_STEPS; do
      [ -f $M/OOF_${A}_STEP$S.DONE ] && continue
      log "OOF $A step $S"
      gpu_retry $LOGS/oof_$A.log $PY $CODE/ssp_train.py oof --runs $(out_of $A) --index $IDX_JUDGE --ckpt $C1 --ckpt-sha256 $C1_SHA --calib-table $CALIB --calib $CALIBM --oof-batch 4 --oof-steps $S \
          --trunk-precision $TRUNK_P --scorer-precision $SCORER_P --tf32 $TF32 --io-threads 6 --device cuda --out $(oof_of $A); rc=$?
      [ "$DRY" = 1 ] || { [ $rc -eq 0 ] || fail "OOF $A step $S rc $rc"; date -u +%FT%TZ > $M/OOF_${A}_STEP$S.DONE; }
    done
  done
fi
if want CV; then
  for A in $(arm_list); do
    [ "$DRY" = 1 ] || [ -f $M/OOF_${A}_STEP2000.DONE ] || continue
    [ -f $M/CV_$A.DONE ] && continue
    for X in $(arms_of $A | tr ',' ' '); do run $PY $CODE/l2_cv.py --index $IDX_JUDGE --oof-dir $(oof_of $A) --arm $X --out $RUN/cv_select_$(echo $A | tr 'A-Z' 'a-z')_$X.json || fail "CV $A $X"; done
    [ "$DRY" = 1 ] || date -u +%FT%TZ > $M/CV_$A.DONE
  done
  # CTRL-OOFREAL: the two OOFs score the SAME real tokens in the same order (the SS OOF must not carry a SimScale row); S1 arms are read against the s0 OOF of their own pool
  run $PY $CODE/ssp_controls.py oofreal --meta $(oof_of $(arm_name ss))/oof_meta.json --l2-meta $(oof_of $(arm_name l2p))/oof_meta.json
fi
if want DONE; then
  if [ "$DRY" = 1 ]; then echo "DRY> write $M/DONE_S0 once CV_$(arm_name ss) and CV_$(arm_name l2p) exist (the MM then decides S1_GO / the navtest seam); $M/DONE after the s1 arms"
  elif [ -f $M/CV_$(arm_name ss).DONE ] && [ -f $M/CV_$(arm_name l2p).DONE ]; then
    if [ -f $M/CV_SS_S1.DONE ] && { [ -f $M/CV_L2P_S1.DONE ] || [ ! -f $M/COMP_IS_L2P ]; }; then date -u +%FT%TZ > $M/DONE; log "DONE"
    else date -u +%FT%TZ > $M/DONE_S0; log "DONE_S0: SS_s0/SS_red and L2p_s0/L2p_red trained, OOF + CV read; the MM decides S1_GO (R7) and the navtest seam"; fi
  fi
fi
