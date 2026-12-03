#!/bin/bash
# pod_fanhead.sh [--dry]  -- E-NS-HEAD (PREREG_A1_FAN_HEADROOM.md, sha256 713edb4c...) on backend B_POD.  Mirrors pod_x3.sh / pod_common.sh.
#   0. refusals: the sealed prereg's sha256, A1 EMA-12,478 md5 e3190a46..., the MM's go file, kit files, GPU/disk, NAVSIM v1.1 importable
#   1. SMOKE (20 tokens, seed arm R8_LEGAL):  dump OFF roll vs dump ON roll -> x3_identity_check.py --tol 0 (bit identity) + its --mutate arm (must exit 3);
#      then fan_headroom.py score --limit 5 with K2-lite against the harness CSV (the scorer path reproduces the baseline BEFORE the long run)
#   2. FULL rolls, A1 EMA-12,478, 2,089 tokens, arms R8_LEGAL + R8_LEGAL_s1, dump ON                                   GPU   (x2x3_roll-equivalent)
#   3. scoring: 149 candidates x 2,089 tokens x 2 seeds in the NAVSIM v1.1 venv, <= 6 workers, resumable per token      CPU
#   4. read: statistics + controls K1..K5 + outcome + oracle seams -> $FHD/verdict/FANHEAD_VERDICT.json; families (beside) best effort
# Launch (GPU priority protocol around the whole runner, like pod_x3):
#   nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_fanhead bash /workspace/r8ns/x2x3kit/fanhead/pod_fanhead.sh > $X23/pod_fanhead.out 2>&1 < /dev/null &
# Markers: ZZREFUSE_<why> | ZZFANID_PASS / ZZFANID_MUTATE_RED | ZZFROLLED_* | ZZK2LITE_PASS | ZZFANSCORED_s0/s1 | ZZFANHEAD (verdict line) | ZZFAIL_<stage> | ZZFANHEAD_ALL_DONE.
# Time (ESTIMATED, not measured): the two rolls ~1-1.5 h GPU each (the X2 selection rolls took that per checkpoint x 2 seeds); scoring is
# cpu-s/token x 4,178 tokens / 6 workers -- the SMOKE prints the measured cpu-s/token; read it before committing the pod to the long step.
set -u
RUNNER=pod_fanhead
. /workspace/r8ns/x2x3kit/pod_common.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
FHK=${FHK:-$PK/fanhead}; FHD=$X23/fanhead; CH=12478
A1_MD5_PREREG=0dcb5056cde01233cb43185d52cb0118   # ckpt_ema_12478.pt, PREREG AMENDMENT-1 (the sealed body carried the RAW ckpt_12478.pt md5); pinned by tests/test_md5_pin.py to the X2 seam manifest
PREREG=$FHK/PREREG_A1_FAN_HEADROOM.md          # MM 2026-12-03: shipped with the kit (the pod tree predates the prereg); sha-checked below
NV_PY=${NV_PY:-/home/nvidia/venvs/navsim-cpu/bin/python}   # MM 2026-12-03: the harness scorer venv (score_navtest8_thor.py NV_PY); NAVSIM v1.1 via NV_PP
NV_PP=/home/nvidia/navsim-thor/src/navsim-v11:/home/nvidia/navsim-thor/code/stubs   # the harness scorer PYTHONPATH (V11_TREE + STUBS)
CK=$A1RUN/ckpt_ema_$CH.pt
HAR0=$X23/sample/scores/r8sel_ema${CH}_R8_LEGAL/r8sel_ema${CH}_R8_LEGAL.csv        # the X2 selection scores, seed for seed (K2)
HAR1=$X23/sample/scores/r8sel_ema${CH}_R8_LEGAL_s1/r8sel_ema${CH}_R8_LEGAL_s1.csv
MCACHE=$N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample
REFE_SRC=$FHK/refe                               # MM 2026-12-03: git-exported subset of REFe refe/ (navsim_pdm_targets.py, navsim_dac.py, navsim_pdm/); the pod tree has no refe/
REFE=$FHD/refe_link                              # a space-free, ampersand-free link to REFE_SRC (the '&' in the real path breaks sed/eval)
BRIDGE_PY=$C/tree/taniteval/taniteval/bench/navsim/bridge.py
CI_PY=$C/tree/taniteval/adapters/navsim_ci.py
echo "pod_fanhead start $(date -u +%FT%TZ) host=$(hostname) dry=$DRY"
pc_shim
[ "$(sha256sum "$PREREG" 2>/dev/null | cut -c1-8)" = 713edb4c ] || refuse ZZREFUSE_prereg_sha "$PREREG (sha256 must start 713edb4c)" 9
[ -s $NTD/GO_FANHEAD.txt ] || refuse ZZREFUSE_no_go "$NTD/GO_FANHEAD.txt (the MM writes it; this runner never does)" 10
for f in $CK $FHK/fan_dump.py $FHK/fan_headroom.py $FHK/roll_fan.sh $K/x3_identity_check.py $SAMPLE $SAMPLE_INP $HAR0 $HAR1 $BRIDGE_PY $CI_PY $MCACHE; do
  pc_need "$f" ZZREFUSE_missing_input
done
[ -d "$REFE_SRC" ] || refuse ZZREFUSE_missing_refe_dir "$REFE_SRC" 11
if [ -s "$CK" ]; then [ "$(md5sum $CK | cut -c1-32)" = $A1_MD5_PREREG ] || refuse ZZREFUSE_ckpt_md5 "$CK != $A1_MD5_PREREG (PREREG sec. 2)" 12; fi
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || refuse ZZREFUSE_disk_lt15G "" 12
env PYTHONPATH=$NV_PP $NV_PY -c "import navsim, nuplan; from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex as W; assert 'COMFORTABLE' in {m.name for m in W}" 2>/dev/null \
  || refuse ZZREFUSE_navsim_v11_not_importable "$NV_PY" 11
pc_gpu_info
pc_do "mkdir -p $FHD/verdict && ln -sfn \"$REFE_SRC\" $REFE"
if [ $DRY = 0 ]; then ls $REFE/navsim_pdm_targets.py >/dev/null 2>&1 || { echo ZZREFUSE_refe_link_broken; exit 11; }; fi

# ---- 1. SMOKE ---------------------------------------------------------------------------------------------------------------------------
SM=$FHD/smoke20_tokens.json
if stage_done smoke; then echo "SKIP smoke"; else
  pc_do "$PY -c \"import json; t=sorted(json.load(open('$SAMPLE'))['tokens'])[:20]; json.dump({'tokens': t}, open('$SM','w'))\""
  pc_do "bash $FHK/roll_fan.sh fhoff20 $CK R8_LEGAL off $SM > $FHD/roll_fhoff20.out 2>&1"
  pc_assert_grep 'ZZFROLLED_fhoff20_R8_LEGAL' $FHD/roll_fhoff20.out ZZFAIL_smoke_roll_off
  pc_do "bash $FHK/roll_fan.sh fhon20 $CK R8_LEGAL on $SM > $FHD/roll_fhon20.out 2>&1"
  pc_assert_grep 'ZZFROLLED_fhon20_R8_LEGAL' $FHD/roll_fhon20.out ZZFAIL_smoke_roll_on
  OFF=$FHD/roll_fhoff20/bridge/rows_R8_LEGAL.jsonl; ON=$FHD/roll_fhon20/bridge/rows_R8_LEGAL.jsonl
  pc_do "$PY $K/x3_identity_check.py --new $ON --banked $OFF --tol 0 --out $FHD/FANID.json > $FHD/FANID.log 2>&1"
  pc_assert_grep 'ZZX3ID_PASS' $FHD/FANID.log ZZFAIL_fan_identity
  pc_emit ZZFANID_PASS
  pc_do "$PY $K/x3_identity_check.py --new $ON --banked $OFF --tol 0 --out $FHD/FANID_MUTATE.json --mutate > $FHD/FANID_mutate.log 2>&1; mrc=\$?; [ \$mrc = 3 ] || { echo ZZFAIL_fan_identity_mutation_arm_not_red; exit 3; }"
  pc_emit ZZFANID_MUTATE_RED
  # the dumped smoke fan scored in the NAVSIM v1.1 venv: K2-lite (own candidate vs the harness) + the measured cpu-s/token
  pc_do "env PYTHONPATH=$NV_PP OMP_NUM_THREADS=1 $NV_PY $FHK/fan_headroom.py score --fan-npz $FHD/roll_fhon20/bridge/fan_R8_LEGAL.npz --cache-dir $MCACHE --refe-dir $REFE --bridge-py $BRIDGE_PY --out $FHD/smoke_scores --limit 5 --workers 2 --harness-csv $HAR0 > $FHD/smoke_score.out 2>&1"
  pc_assert_grep 'ZZFANSCORE done=5/5 errors=0 rc=0' $FHD/smoke_score.out ZZFAIL_smoke_score
  pc_assert_grep 'ZZK2LITE .*"pass": true' $FHD/smoke_score.out ZZFAIL_k2lite
  pc_emit ZZK2LITE_PASS
  stage_mark smoke
fi

# ---- 2. FULL rolls (GPU) ----------------------------------------------------------------------------------------------------------------
if stage_done rolls; then echo "SKIP rolls"; else
  pc_do "bash $FHK/roll_fan.sh fh$CH $CK R8_LEGAL,R8_LEGAL_s1 on > $FHD/roll_fh$CH.out 2>&1"
  for A in R8_LEGAL R8_LEGAL_s1; do pc_assert_grep "ZZFROLLED_fh${CH}_$A" $FHD/roll_fh$CH.out ZZFAIL_roll_$A; done
  stage_mark rolls
fi
RB=$FHD/roll_fh$CH/bridge

# ---- 3. scoring (CPU, NAVSIM v1.1 venv); resumable: re-running skips every token already on disk ----------------------------------------
for S in s0:R8_LEGAL s1:R8_LEGAL_s1; do
  sd=${S%%:*}; arm=${S#*:}
  if stage_done score_$sd; then echo "SKIP score_$sd"; continue; fi
  pc_do "env PYTHONPATH=$NV_PP OMP_NUM_THREADS=1 $NV_PY $FHK/fan_headroom.py score --fan-npz $RB/fan_$arm.npz --cache-dir $MCACHE --refe-dir $REFE --bridge-py $BRIDGE_PY --out $FHD/scores_$sd --workers 6 > $FHD/score_$sd.out 2>&1"
  pc_assert_grep 'ZZFANSCORE done=2089/2089 errors=0 rc=0' $FHD/score_$sd.out ZZFAIL_score_$sd
  pc_emit ZZFANSCORED_$sd
  stage_mark score_$sd
done

# ---- 4. read -----------------------------------------------------------------------------------------------------------------------------
pc_do "$PY $FHK/fan_headroom.py read --sample-inputs $SAMPLE_INP --fan-s0 $RB/fan_R8_LEGAL.npz --fan-s1 $RB/fan_R8_LEGAL_s1.npz \
 --seam-s0 $RB/seam_R8_LEGAL.npz --seam-s1 $RB/seam_R8_LEGAL_s1.npz --scores-s0 $FHD/scores_s0 --scores-s1 $FHD/scores_s1 \
 --harness-s0 $HAR0 --harness-s1 $HAR1 --navsim-ci $CI_PY --bridge-py $BRIDGE_PY --out-json $FHD/verdict/FANHEAD_VERDICT.json \
 --oracle-seam-dir $FHD/verdict > $FHD/verdict/read.out 2>&1"
pc_assert_grep 'ZZFANHEAD ' $FHD/verdict/read.out ZZFAIL_read
pc_do "grep ZZFANHEAD $FHD/verdict/read.out"
# families (BESIDE, never deciding): own seam (a) vs oracle seam (b), both seeds.  The tool hard-codes D = D:/Projects/TanitAD; rewrite it to the tree
# (the readkit pattern of x2_pull_read.sh).  Best effort: a failure here prints a marker and never touches the verdict.
FAM=$FHK/paired_families_navsim.py   # MM 2026-12-03: shipped with the kit (the pod tree has no refcv8-wiseft families code); D is rewritten to $C/tree below
mk_fam() {
  local tgt=$FHD/verdict/paired_families_navsim.fh.py
  if [ $DRY = 1 ]; then echo "DRY_CMD: sed -e \"s#^D = .*#D = '$C/tree'#\" $FAM > $tgt"; return 0; fi
  sed -e "s#^D = .*#D = '$C/tree'#" $FAM > $tgt
  grep -q "^D = '$C/tree'" $tgt || { echo ZZFAIL_families_root_rewrite; exit 20; }
}
mk_fam
for S in s0:R8_LEGAL s1:R8_LEGAL_s1; do
  sd=${S%%:*}; arm=${S#*:}
  pc_do "$PY $FHD/verdict/paired_families_navsim.fh.py --inputs $SAMPLE_INP --seam-a $RB/seam_$arm.npz --seam-b $FHD/verdict/seam_ORACLE_$arm.npz --name-a OWN_$sd --name-b ORACLE_$sd --label 'E-NS-HEAD oracle minus own, $sd (navtrain sample; a ceiling, not a capability)' --out $FHD/verdict/families_oracle_minus_own_$sd.json > $FHD/verdict/families_$sd.log 2>&1 || echo ZZFAMILIES_FAILED_$sd"
done
pc_emit "ZZFANHEAD_ALL_DONE $(date -u +%FT%TZ)"
pc_end
