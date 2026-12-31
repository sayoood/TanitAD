#!/bin/bash
# DERIVED FOR THE THOR SAMPLE READS by code/build_thor_sample_scripts.py from 2026-12-13-scr-reweight/pod/pod_scr_dump.sh (git blob e4588e596f2ae1e14390c831288017439f8e89e4; named, counted edits; see EDITS there). Do not hand-edit.
# The pod text below is kept as it was except those edits; remaining mentions of the pod / B_POD in comments are history, not behaviour.
# pod_scr_dump.sh [--dry]  -- SCR-REWEIGHT stage A (PREREG_SCR_REWEIGHT.md): dump + score R10-SCR EMA 21,837's 149-candidate fans on the registered navtrain
#   selection sample (2,089 tokens, 30 logs, held out of R10-SCR's training by nt_heldout.json). MODELLED ON fanhead/pod/pod_fanhead.sh (same stages, same helpers),
#   under the R10-SCR ATTRIBUTION env (rank key at eval = `blended`, heads still run, so `sel_score_v3` AND `r10_term_logits` are in the tapped output).
#   0. refusals: sealed card sha, the MM's go file, ckpt md5, banked attribution-read PASS records, kit files, NAVSIM v1.1 importable, GPU/disk
#   1. SMOKE (20 tokens): dump OFF vs ON bit identity (x3_identity_check.py --tol 0) + its --mutate arm (must exit 3); then fan_headroom.py score --limit 5
#   2. FULL rolls, 2,089 tokens, arms R8_LEGAL + R8_LEGAL_s1, dump ON                                                       GPU
#   3. scoring: 149 candidates x 2,089 tokens x 2 seeds in the NAVSIM v1.1 venv, <= 6 workers, resumable                    CPU
#   NO stage 4: the fit / eval / controls run on the dev box (scr_core.py fit-eval), CPU, after a pull (RUNBOOK_SCR.md).
# THOR launch: nohup setsid bash /home/nvidia/r8ns/nt/thor_kit2/thor_scrrw_dump.sh > /home/nvidia/r8ns/nt/thor_read/scrrw/thor_scrrw_dump.out 2>&1 < /dev/null &   (each roll takes Thor's GPU lock itself) -- the pod text below is history:
#   nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_scr_dump bash /workspace/r8ns/x2x3kit/scrrw/pod_scr_dump.sh > $NTD/r10read/scr_reweight/pod_scr_dump.out 2>&1 < /dev/null &
# DRY: `bash pod_scr_dump.sh --dry` prints every command and every refusal it WOULD make and ends with `ZZDRY_END would_refuse=<n>` (0 = launchable).
# Markers: ZZREFUSE_<why> | ZZSCRID_PASS / ZZSCRID_MUTATE_RED | ZZSROLLED_* | ZZSCRSCORED_s0/s1 | ZZFAIL_<stage> | ZZSCR_DUMP_ALL_DONE.
set -u
export THOR_JOB=scrrw THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit2}
RUNNER=thor_scrrw_dump
. $THOR_KIT/thor_common.sh
. $K/thor_queue.sh; . $K/thor_prep.sh; . $K/thor_prep2.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
FHK=${FHK:-$PK/scrrw}; SCRD=$THOR_X; X23=$SCRD; FHD=$SCRD/dump; SD=$SCRD/stage; CH=21837
R10_MD5_PIN=d82a1befde0d9ffe67092ed1aaefc850           # ckpt_ema_21837.pt (MEASURED on the pod 2026-12-13: grep r10_md5_r10scr.txt; Thor-paired list)
FH_SHA_PIN=b7916b4352ac44187f26                         # sha256 prefix of fanhead/code/fan_headroom.py, the scoring path K2-validated on A1 (2.98e-08)
SCR_GO=$NTD/GO_SCRRW.txt                                # the MM writes it; this runner never does
CARD=$FHK/PREREG_SCR_REWEIGHT.md; CARDSHA=$FHK/PREREG_SCR_REWEIGHT.sha256.txt   # the sha file is written by the MM when the card is SEALED
NV_PY=${NV_PY:-/home/nvidia/venvs/navsim-cpu/bin/python}
NV_PP=/home/nvidia/navsim-thor/src/navsim-v11:/home/nvidia/navsim-thor/code/stubs
CK=$THOR_RUN/ckpt_ema_$CH.pt; MD5L=$THOR_MD5L   # THOR: the md5 list is written on THIS disk by ts_md5_list (the pod's r10_md5_r10scr.txt was a pod-side file)
MCACHE=$N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample
REFE_SRC=$REFE_SRC_THOR; REFE=$FHD/refe_link   # THOR: the REFe subset already on Thor (r10_code); blob-checked by ts_refe_check
BRIDGE_PY=$C/tree/taniteval/taniteval/bench/navsim/bridge.py
CI_PY=$C/tree/taniteval/adapters/navsim_ci.py
echo "thor_scrrw_dump start $(date -u +%FT%TZ) host=$(hostname) dry=$DRY"
tq_trainer_check
[ -s $SCR_GO ] || refuse ZZREFUSE_no_go "$SCR_GO (the MM writes it with the PI's answer to the stage-A question; this runner never does)" 10
pc_shim
tp_pin; tp_tree; tp_batt; ts_tree_sha256   # THOR: the attribution tree is rebuilt from the kit tarball (git blobs) and verified against the landed sha256 list; the arm battery dir (D8e)
[ -s "$CARDSHA" ] && [ "$(sha256sum "$CARD" 2>/dev/null | cut -c1-8)" = "$(cut -c1-8 "$CARDSHA" 2>/dev/null)" ] || refuse ZZREFUSE_card_not_sealed "$CARD sha256 must start with the first 8 chars of $CARDSHA (the MM seals the card; DRAFT cards never run)" 9
# THOR: the go check moved to the top of the runner (S5)
[ "${TANITAD_R10_EVAL_RANK:-}" = blended ] || refuse ZZREFUSE_eval_rank_not_blended "TANITAD_R10_EVAL_RANK='${TANITAD_R10_EVAL_RANK:-}' (r10_env_attr.sh exports blended)" 10
for f in $CK $FHK/fan_dump_scr.py $FHK/scr_core.py $FHK/fan_headroom.py $FHK/roll_scr.sh $PK/x2x3/x3_identity_check.py $SAMPLE $SAMPLE_INP $BRIDGE_PY $CI_PY $MCACHE; do
  pc_need "$f" ZZREFUSE_missing_input
done
[ "${TP_PLANNED:-0}" = 1 ] || pc_need $R10TREE/TREE_COMMIT.txt ZZREFUSE_missing_input
[ -d "$REFE_SRC" ] || refuse ZZREFUSE_missing_refe_dir "$REFE_SRC" 11
ts_refe_check
{ [ -s "$FHK/fan_headroom.py" ] && [ "$(sha256sum "$FHK/fan_headroom.py" | cut -c1-20)" = "$FH_SHA_PIN" ]; } || refuse ZZREFUSE_scoring_path_changed "$FHK/fan_headroom.py sha256 prefix != $FH_SHA_PIN (the K2-validated scoring path)" 11
if [ -s "$CK" ] && [ $DRY = 0 ]; then   # THOR: DRY never md5s a 400 MB checkpoint
  [ "$(md5sum $CK | cut -c1-32)" = "$R10_MD5_PIN" ] || refuse ZZREFUSE_ckpt_md5 "$CK != $R10_MD5_PIN" 12
  ts_md5_list "$CK" "$CH"
  grep -q "^$R10_MD5_PIN .*ckpt_ema_$CH.pt" $MD5L 2>/dev/null || refuse ZZREFUSE_md5_not_in_list "ckpt_ema_$CH.pt in $MD5L" 12
fi
# THOR: the pod's attribution-read records (r10_reach_attr.json, eq_a1xc/EQ_A1XC.json) are pod files; the reach checks are re-run HERE on the rebuilt tree (CPU, no GPU). The EQ-A1XC record is not carried: its pairing
# purpose (A1X-C vs the arm tree) does not exist in stage A, and it reads navtest smoke tokens (amendment sec. S3).
ts_reach_attr
ts_attr_assert
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || refuse ZZREFUSE_disk_lt15G "" 12
env PYTHONPATH=$NV_PP $NV_PY -c "import navsim, nuplan; from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex as W; assert 'COMFORTABLE' in {m.name for m in W}" 2>/dev/null \
  || refuse ZZREFUSE_navsim_v11_not_importable "$NV_PY" 11
tq_queue_chains; [ $DRY = 1 ] || tq_trainer_check
pc_gpu_info
pc_do "mkdir -p $FHD/verdict $SD && ln -sfn \"$REFE_SRC\" $REFE"
if [ $DRY = 0 ]; then ls $REFE/navsim_pdm_targets.py >/dev/null 2>&1 || { echo ZZREFUSE_refe_link_broken; exit 11; }; fi

# ---- 1. SMOKE -----------------------------------------------------------------------------------------------------------------------------
SM=$FHD/smoke20_tokens.json
if stage_done smoke; then echo "SKIP smoke"; else
  pc_do "$PY -c \"import json; t=sorted(json.load(open('$SAMPLE'))['tokens'])[:20]; json.dump({'tokens': t}, open('$SM','w'))\""
  pc_do "bash $FHK/roll_scr.sh sroff20 $CK R8_LEGAL off $SM > $FHD/roll_sroff20.out 2>&1"
  pc_assert_grep 'ZZSROLLED_sroff20_R8_LEGAL' $FHD/roll_sroff20.out ZZFAIL_smoke_roll_off
  pc_do "bash $FHK/roll_scr.sh sron20 $CK R8_LEGAL on $SM > $FHD/roll_sron20.out 2>&1"
  pc_assert_grep 'ZZSROLLED_sron20_R8_LEGAL' $FHD/roll_sron20.out ZZFAIL_smoke_roll_on
  OFF=$FHD/roll_sroff20/bridge/rows_R8_LEGAL.jsonl; ON=$FHD/roll_sron20/bridge/rows_R8_LEGAL.jsonl
  pc_do "$PY $PK/x2x3/x3_identity_check.py --new $ON --banked $OFF --tol 0 --out $FHD/SCRID.json > $FHD/SCRID.log 2>&1"
  pc_assert_grep 'ZZX3ID_PASS' $FHD/SCRID.log ZZFAIL_scr_identity
  pc_emit ZZSCRID_PASS
  pc_do "$PY $PK/x2x3/x3_identity_check.py --new $ON --banked $OFF --tol 0 --out $FHD/SCRID_MUTATE.json --mutate > $FHD/SCRID_mutate.log 2>&1; mrc=\$?; [ \$mrc = 3 ] || { echo ZZFAIL_scr_identity_mutation_arm_not_red; exit 3; }"
  pc_emit ZZSCRID_MUTATE_RED
  # the 20-token dump carries every key the fit needs, and its blended pick is reproduced by scr_core (C1 in miniature) BEFORE the long roll
  pc_do "$PY $FHK/scr_core.py dump-check --fan $FHD/roll_sron20/bridge/fan_R8_LEGAL.npz > $FHD/dump_check20.out 2>&1"
  pc_assert_grep 'ZZSCRDUMPCHECK .*"pass": true' $FHD/dump_check20.out ZZFAIL_dump_check
  pc_emit ZZSCRDUMPCHECK_PASS
  pc_do "env PYTHONPATH=$NV_PP OMP_NUM_THREADS=1 $NV_PY $FHK/fan_headroom.py score --fan-npz $FHD/roll_sron20/bridge/fan_R8_LEGAL.npz --cache-dir $MCACHE --refe-dir $REFE --bridge-py $BRIDGE_PY --out $FHD/smoke_scores --limit 5 --workers 2 > $FHD/smoke_score.out 2>&1"
  pc_assert_grep 'ZZFANSCORE done=5/5 errors=0 rc=0' $FHD/smoke_score.out ZZFAIL_smoke_score
  stage_mark smoke
fi

# ---- 2. FULL rolls (GPU) --------------------------------------------------------------------------------------------------------------------
if stage_done rolls; then echo "SKIP rolls"; else
  pc_do "bash $FHK/roll_scr.sh sr$CH $CK R8_LEGAL,R8_LEGAL_s1 on > $FHD/roll_sr$CH.out 2>&1"
  for A in R8_LEGAL R8_LEGAL_s1; do pc_assert_grep "ZZSROLLED_sr${CH}_$A" $FHD/roll_sr$CH.out ZZFAIL_roll_$A; done
  stage_mark rolls
fi
RB=$FHD/roll_sr$CH/bridge

# ---- 3. scoring (CPU, NAVSIM v1.1 venv); resumable per token --------------------------------------------------------------------------------
for S in s0:R8_LEGAL s1:R8_LEGAL_s1; do
  sd=${S%%:*}; arm=${S#*:}
  if stage_done score_$sd; then echo "SKIP score_$sd"; continue; fi
  pc_do "env PYTHONPATH=$NV_PP OMP_NUM_THREADS=1 $NV_PY $FHK/fan_headroom.py score --fan-npz $RB/fan_$arm.npz --cache-dir $MCACHE --refe-dir $REFE --bridge-py $BRIDGE_PY --out $FHD/scores_$sd --workers 6 > $FHD/score_$sd.out 2>&1"
  pc_assert_grep 'ZZFANSCORE done=2089/2089 errors=0 rc=0' $FHD/score_$sd.out ZZFAIL_score_$sd
  pc_emit ZZSCRSCORED_$sd
  stage_mark score_$sd
done
pc_do "echo \"ZZSCR_DUMP_ALL_DONE backend=thor $(date -u +%FT%TZ)\" | tee -a $THOR_X/THOR_MARKERS.txt"
pc_emit "ZZSCR_DUMP_ALL_DONE backend=thor"
pc_end
