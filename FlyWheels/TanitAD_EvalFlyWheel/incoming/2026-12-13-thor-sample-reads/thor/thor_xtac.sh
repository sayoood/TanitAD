#!/bin/bash
# DERIVED FOR THE THOR SAMPLE READS by code/build_thor_sample_scripts.py from 2026-12-11-xtac/pod/xtac_chain.sh (git blob 616fd2c5b7c5baa1130e4d6248eb2bd4016f2e42; named, counted edits; see EDITS there). Do not hand-edit.
# The pod text below is kept as it was except those edits; remaining mentions of the pod / B_POD in comments are history, not behaviour.
# xtac_chain.sh [--dry]  -- X-TACK / X-TACO (SPEC_REFCV10_S3 sec. 3; PREREG_XTAC.md) on backend THOR (derived from the pod runner; every pod refusal kept, see build_thor_sample_scripts.py EDITS).  NOT RUN: it waits on the PI's read go (MM Q5) and on the MM sealing the prereg.
#   Mirrors pod_fanhead.sh (same pod_common.sh helpers, refusals, markers, GPU protocol).  A1 EMA-12,478, the registered navtrain sample (2,089 tokens, 30 logs), seeds 0 and 1.
#   0. refusals: sealed prereg sha, A1 md5, the go file, kit files, GPU / disk, NAVSIM v1.1 importable
#   1. GT: build_xtac_gt.py (CPU)
#   2. SMOKE (20 tokens): OWN vs SELF (bit identity, x3_identity_check --tol 0 + its mutation arm), K-CUT vs K-CUT --d1-scale 2 (C4 D-1, bit identity)
#   3. FULL rolls (GPU, ~17 min per arm per the plan's pace, ESTIMATED): OWN first (it dumps the donor + the fallback const table), then K-CUT, K-SHUF, O-SHARP,
#      O-HYP, O-GOAL2, O-ALL on all 2,089 tokens; SELF + K-CUT_D1 on the every-10th-log subset
#   4. scoring (CPU, harness scorer) of every seam;  5. families (CPU, per arm vs OWN, both seeds);  6. xtac_read.py -> XTAC_VERDICT.json
# Launch (GPU priority protocol around the whole runner, like pod_fanhead):
#   THOR: nohup setsid bash /home/nvidia/r8ns/nt/thor_kit2/thor_xtac.sh > /home/nvidia/r8ns/nt/thor_read/xtac/thor_xtac.out 2>&1 < /dev/null &   (or through thor_run_queue2.sh; each roll takes Thor's GPU lock itself)
# Markers: ZZREFUSE_<why> | ZZXTACID_PASS / ZZXTACID_MUTATE_RED | ZZXTROLLED_<arm> | ZZXTSCORED_<arm> | ZZXTAC (verdict line) | ZZFAIL_<stage> | ZZXTAC_ALL_DONE.
# Sub-command (internal, re-exec'd under the GPU flock):  xtac_chain.sh --roll <ARM> <TAG> <TOKENS_FILE> [extra tac_probe head args...]
set -u
export THOR_JOB=xtac THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit2}
XK=${XK:-$THOR_KIT/xtac}
XTD_ROOT=${XTD_ROOT:-}

if [ "${1:-}" = "--roll" ]; then
  shift
  . $THOR_KIT/thor_env.sh
  x2x3_gpu_protocol "$0" --roll "$@"
  ARM=${1:?arm}; TAG=${2:?tag}; TOKF=${3:?tokens}; shift 3
  CK=$A1RUN/ckpt_ema_12478.pt
  XTD=$X23; D=$XTD/roll_$TAG; mkdir -p $D/bridge; cd $D
  export R7_GPU_LOCK=$D/xtac_gpu_token.lock
  MD5=$(md5sum $CK | cut -c1-32)
  [ "$MD5" = 0dcb5056cde01233cb43185d52cb0118 ] || { echo "ZZREFUSE_ckpt_md5_$TAG"; exit 12; }
  CC=$XTD/cuda_controls_$MD5.json
  if [ ! -s $CC ]; then
    R8_TEST_CKPT=$CK R8_TEST_CONFIG=$CFG R8_TEST_DEVICE=cuda $PY $T/r8ns_cuda_controls.py $P $CC > $D/cuda_controls.log 2>&1
  fi
  [ "$($PY -c "import json;print(json.load(open('$CC')).get('K0_pass'))")" = True ] || { echo "ZZREFUSE_K0_$TAG"; exit 13; }
  DEDUP=""; [ "$($PY -c "import json;print(json.load(open('$CC')).get('KD_pass'))")" = True ] && DEDUP="--exact-dedup"
  TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('xtac-$TAG',0,log=lambda m:None) or 'NONE')")
  [ "$TOK" != NONE ] || { echo "ZZREFUSE_token_$TAG"; exit 14; }
  $PY $XK/code/tac_probe.py $P/code --xtac-arm $ARM "$@" -- --split navtrain --arms R8_LEGAL,R8_LEGAL_s1 --inputs $SAMPLE_INP --bank1 $SAMPLE_BANK \
      --bank1-kind navtest --logs-root $SAMPLE_LOGS --road-plane $ROAD --ckpt $CK --config $CFG --ckpt-md5 $MD5 \
      --label "X-TAC $ARM roll, $TAG (navtrain sample; never a navtest number)" --device cuda --precision auto --threads 6 --out $D/bridge \
      --tokens-file $TOKF --gpu-lock-token $TOK $DEDUP > $D/bridge.log 2>&1
  $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')"
  EXP=$($PY -c "import json; print(len(json.load(open('$TOKF'))['tokens']))")
  for A in R8_LEGAL R8_LEGAL_s1; do
    $PY -c "
import json, os, sys
d, arm, exp, xarm = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
m = json.load(open(os.path.join(d, 'seam_%s.manifest.json' % arm)))
assert m.get('partial') is False and m.get('n_cv_standin_rows', 0) == 0 and m.get('n_missing', 1) == 0 and m.get('n_rows') == exp, m
r = json.load(open(os.path.join(d, 'xtac_record.json')))
assert r['rc'] == 0 and r['counts']['tokens'] >= exp, r['counts']
" $D/bridge $A $EXP $ARM || { echo "ZZREFUSE_post_gate_${TAG}_$A"; exit 17; }
    touch $D/bridge/READY_$A
  done
  echo "ZZXTROLLED_$TAG"
  exit 0
fi

RUNNER=thor_xtac
. $THOR_KIT/thor_common.sh
. $K/thor_queue.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
XTD=$X23; GTD=$XTD/gt; VD=$XTD/verdict; SCD=$XTD/scores; FAMD=$XTD/families
A1_MD5=0dcb5056cde01233cb43185d52cb0118          # ckpt_ema_12478.pt (pod_fanhead.sh A1_MD5_PREREG)
PREREG=$XK/PREREG_XTAC.md; PREREG_SHA=$XK/PREREG_XTAC.sha256.txt   # the MM seals: writes the sha256 file; this runner never does
CK=$A1RUN/ckpt_ema_12478.pt
NV_PY=${NV_PY:-/home/nvidia/venvs/navsim-cpu/bin/python}
FAM=$XK/paired_families_navsim.py                # shipped with the kit (from 2026-10-21-refcv8-wiseft/families/code/); its D = ... line is rewritten to $C/tree below
HIER_CONST=${HIER_CONST:-}                       # WP3's sealed const table if it exists; else the OWN-sample-marginal fallback is built (and stamped) below
echo "thor_xtac start $(date -u +%FT%TZ) host=$(hostname) dry=$DRY"
tq_trainer_check
[ -s $THOR_ACK ] || refuse ZZREFUSE_no_go_ack "$THOR_ACK (the MM writes it with the PI's acceptance of the backend amendment; this runner never does)" 10
pc_shim
[ -s "$PREREG_SHA" ] && [ "$(sha256sum "$PREREG" 2>/dev/null | cut -c1-16)" = "$(cut -c1-16 "$PREREG_SHA" 2>/dev/null)" ] || refuse ZZREFUSE_prereg_not_sealed "$PREREG vs $PREREG_SHA" 9
# THOR: the pod-era GO_XTAC.txt is replaced by $THOR_ACK (AMENDMENT_ACK_THOR_XTAC.txt), checked at the top of this runner (ZZREFUSE_no_go_ack)
for f in $CK $XK/code/tac_probe.py $XK/code/build_xtac_gt.py $XK/code/xtac_read.py $XK/navsim_bars8.py $FAM $K/x2x3/x3_identity_check.py $SAMPLE $SAMPLE_INP; do pc_need "$f" ZZREFUSE_missing_input; done
if [ -s "$CK" ] && [ $DRY = 0 ]; then [ "$(md5sum $CK | cut -c1-32)" = $A1_MD5 ] || refuse ZZREFUSE_ckpt_md5 "$CK != $A1_MD5" 12; fi   # THOR: DRY never md5s a 400 MB checkpoint (the live run does, and every roll repeats it)
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || refuse ZZREFUSE_disk_lt15G "" 12
tq_queue_chains; [ $DRY = 1 ] || tq_trainer_check
pc_gpu_info
pc_do "mkdir -p $GTD $VD $SCD $FAMD"

# ---- 1. GT ------------------------------------------------------------------------------------------------------------------------------------
if stage_done gt; then echo "SKIP gt"; else
  pc_do "$PY $XK/code/build_xtac_gt.py --inputs $SAMPLE_INP --tokens-file $SAMPLE --out-dir $GTD --tree $C/tree > $GTD/build.out 2>&1"
  pc_assert_grep 'ZZXTACGT ' $GTD/build.out ZZFAIL_gt
  stage_mark gt
fi
GT=$GTD/xtac_gt.npz; TSELF=$GTD/tokens_self.json

# ---- 2. SMOKE (20 tokens) ---------------------------------------------------------------------------------------------------------------------
SM=$XTD/smoke20_tokens.json
roll() {   # roll <ARM> <TAG> <TOKENS> [extra head args]
  pc_do "bash $THOR_KIT/thor_xtac.sh --roll $1 $2 $3 ${*:4} > $XTD/roll_$2.out 2>&1"
  pc_assert_grep "ZZXTROLLED_$2" $XTD/roll_$2.out ZZFAIL_roll_$2
}
if stage_done smoke; then echo "SKIP smoke"; else
  pc_do "$PY -c \"import json; t=sorted(json.load(open('$SAMPLE'))['tokens'])[:20]; json.dump({'tokens': t}, open('$SM','w'))\""
  roll OWN smokeown $SM --gt $GT
  roll SELF smokeself $SM
  OFF=$XTD/roll_smokeown/bridge/rows_R8_LEGAL.jsonl; ON=$XTD/roll_smokeself/bridge/rows_R8_LEGAL.jsonl
  pc_do "$PY $K/x2x3/x3_identity_check.py --new $ON --banked $OFF --tol 0 --out $XTD/XTACID_SELF.json > $XTD/XTACID_self.log 2>&1"
  pc_assert_grep 'ZZX3ID_PASS' $XTD/XTACID_self.log ZZFAIL_self_identity
  pc_emit ZZXTACID_PASS
  pc_do "$PY $K/x2x3/x3_identity_check.py --new $ON --banked $OFF --tol 0 --out $XTD/XTACID_MUTATE.json --mutate > $XTD/XTACID_mutate.log 2>&1; mrc=\$?; [ \$mrc = 3 ] || { echo ZZFAIL_identity_mutation_arm_not_red; exit 3; }"
  pc_emit ZZXTACID_MUTATE_RED
  # K-CUT D-1 smoke: the smoke OWN dump's sample marginal is the table (smoke only)
  pc_do "$PY $XK/code/xtac_read.py mkconst --own-dump $XTD/roll_smokeown/bridge/tac_OWN_s0.npz $XTD/roll_smokeown/bridge/tac_OWN_s1.npz --out $XTD/smoke_const.json"
  roll K-CUT smokekc $SM --hier-const $XTD/smoke_const.json
  roll K-CUT smokekcd1 $SM --hier-const $XTD/smoke_const.json --d1-scale 2.0
  pc_do "$PY $K/x2x3/x3_identity_check.py --new $XTD/roll_smokekcd1/bridge/rows_R8_LEGAL.jsonl --banked $XTD/roll_smokekc/bridge/rows_R8_LEGAL.jsonl --tol 0 --out $XTD/XTACID_D1.json > $XTD/XTACID_d1.log 2>&1"
  pc_assert_grep 'ZZX3ID_PASS' $XTD/XTACID_d1.log ZZFAIL_kcut_d1_identity
  stage_mark smoke
fi

# ---- 3. FULL rolls (GPU) ----------------------------------------------------------------------------------------------------------------------
if stage_done rolls; then echo "SKIP rolls"; else
  roll OWN OWN $SAMPLE --gt $GT
  roll OWN OWNREP $SAMPLE --gt $GT          # THOR C1 replacement: OWN rolled a SECOND time on this backend (amendment sec. C1); stands in for A1's banked POD sample rows, which are not on Thor
  OWNB=$XTD/roll_OWN/bridge
  if [ -n "$HIER_CONST" ]; then TAB=$HIER_CONST; else
    TAB=$XTD/hier_const_ownsample.json
    pc_do "$PY $XK/code/xtac_read.py mkconst --own-dump $OWNB/tac_OWN_s0.npz $OWNB/tac_OWN_s1.npz --out $TAB"
  fi
  roll K-CUT K-CUT $SAMPLE --hier-const $TAB
  roll K-SHUF K-SHUF $SAMPLE --gt $GT --donor $OWNB
  roll O-SHARP O-SHARP $SAMPLE --donor $OWNB
  roll O-HYP O-HYP $SAMPLE --gt $GT
  roll O-GOAL2 O-GOAL2 $SAMPLE --gt $GT
  roll O-ALL O-ALL $SAMPLE --gt $GT
  roll SELF SELF $TSELF
  roll K-CUT K-CUT_D1 $TSELF --hier-const $TAB --d1-scale 2.0
  stage_mark rolls
fi

# ---- 4. scoring (CPU) -------------------------------------------------------------------------------------------------------------------------
score_one() {   # score_one <ARM> <R8ARM>   (the x2x3_score_sample.sh body)
  local lbl=r8sel_xt${1//-/}_$2
  pc_do "nice -n 19 ionice -c3 env CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=1 OMP_NUM_THREADS=6 python3 $C/navtrain/navtrain_cache_score.py score --profile thor --sample $SAMPLE --out $SCD --label $lbl --seam $XTD/roll_$1/bridge/seam_$2.npz --exp $N/nsexp/r8sel_navtrain --data $N/nsdata/openscene --maps $N/nsdata/maps > $SCD/score_$lbl.log 2>&1"
  pc_assert_grep '"status": *"PASS"' $SCD/scores/$lbl/$lbl.counts.json ZZFAIL_score_$lbl
}
for A in OWN OWNREP K-CUT K-SHUF O-SHARP O-HYP O-GOAL2 O-ALL; do
  if stage_done score_$A; then echo "SKIP score_$A"; continue; fi
  score_one $A R8_LEGAL; score_one $A R8_LEGAL_s1
  pc_emit ZZXTSCORED_$A
  stage_mark score_$A
done

# ---- 5. families (BESIDE the PDMS rows, every arm vs OWN, both seeds) -----------------------------------------------------------------------------
mk_fam() {
  local tgt=$FAMD/paired_families_navsim.xt.py
  if [ $DRY = 1 ]; then echo "DRY_CMD: sed -e \"s#^D = .*#D = '$C/tree'#\" $FAM > $tgt"; return 0; fi
  sed -e "s#^D = .*#D = '$C/tree'#" $FAM > $tgt
  grep -q "^D = '$C/tree'" $tgt || { echo ZZFAIL_families_root_rewrite; exit 20; }
}
mk_fam
for A in K-CUT K-SHUF O-SHARP O-HYP O-GOAL2 O-ALL; do
  for S in s0:R8_LEGAL s1:R8_LEGAL_s1; do
    sd=${S%%:*}; arm=${S#*:}
    pc_do "$PY $FAMD/paired_families_navsim.xt.py --inputs $SAMPLE_INP --seam-a $XTD/roll_OWN/bridge/seam_$arm.npz --seam-b $XTD/roll_$A/bridge/seam_$arm.npz --name-a OWN_$sd --name-b ${A//-/}_$sd --label 'X-TAC $A minus OWN, $sd (navtrain sample)' --out $FAMD/families_${A}_minus_OWN_$sd.json > $FAMD/families_${A}_$sd.log 2>&1 || echo ZZFAMILIES_FAILED_${A}_$sd"
  done
done

# ---- 6. read ----------------------------------------------------------------------------------------------------------------------------------
pc_emit "ZZXTAC_C1_BACKEND thor_own_replicate (the xtac_read --harness csvs below are the Thor OWNREP rolls, NOT A1's banked pod rows; amendment sec. C1)"
pc_do "$PY $XK/code/xtac_read.py read --inputs $SAMPLE_INP --scores-root $SCD/scores --roll-root $XTD --gt $GT --out-dir $VD \
 --harness-s0 $SCD/scores/r8sel_xtOWNREP_R8_LEGAL/r8sel_xtOWNREP_R8_LEGAL.csv --harness-s1 $SCD/scores/r8sel_xtOWNREP_R8_LEGAL_s1/r8sel_xtOWNREP_R8_LEGAL_s1.csv \
 --families-dir $FAMD --bars8-path $XK/navsim_bars8.py \
 --ci-path $C/tree/taniteval/adapters/navsim_ci.py > $VD/read.out 2>&1"
pc_assert_grep 'ZZXTACREAD ' $VD/read.out ZZFAIL_read
pc_do "grep ZZXTACREAD $VD/read.out"
pc_do "echo \"ZZXTAC_ALL_DONE backend=thor $(date -u +%FT%TZ)\" | tee -a $THOR_X/THOR_MARKERS.txt"
pc_emit "ZZXTAC_ALL_DONE backend=thor"
pc_end
