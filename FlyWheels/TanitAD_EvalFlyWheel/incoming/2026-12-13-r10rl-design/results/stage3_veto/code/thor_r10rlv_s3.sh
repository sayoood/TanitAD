#!/bin/bash
# DERIVED 2026-12-23 from stage3/thor_r10rl_s3.sh (git blob e7f80ae7e2e156f59102a82a1d8b13f426fe4f08) by derive_s3v.py: 15 named, counted edits (V1-V14). The arm is nt-r10rl-veto-s0, update 356.
# The source text below is kept; remaining mentions of update 1,422 / nt-r10rl-s0 / d3e50e9a in comments are history.
# (source) thor_r10rl_s3.sh -- R10-RL STAGE 3 (navtest) read on Thor.  PREP ONLY: written 2026-12-21 by a build agent; NEVER RUN LIVE by its author.
#
#   thor_r10rl_s3.sh [--dry-run] STAGE [--go-file F]
#   STAGE: check | eq | smoke | roll | score | all
#     check  bash-only: every input exists, every refusal is evaluated (the only stage a dry run differs from a live one in: nothing is launched)
#     eq     GPU  EQ-A1XC: A1X-C EMA 21,837 re-rolled on SMOKE20 under THIS tree + A1's bridge config; eq_a1xc.py vs the banked Thor SMOKE20 rows (<= 1e-4 m, both seeds)
#     smoke  GPU  the RL checkpoint on SMOKE20 (validation only, never quoted): K0/KD cuda controls, post-gate on 20 rows
#     roll   GPU  the RL checkpoint on FULL navtest: 12,146 tokens x {R8_LEGAL, R8_LEGAL_s1}, post-gate (n_rows 12146, KPR PASS, LEGAL feed)
#     score  CPU  r8nt_score.py jobs -> thor_pool.py -> finalize, counts asserts (tag rrl); needs no GPU lock
#     all    check, eq, smoke, roll, score in that order, stopping at the first refusal
#
# PATTERN (not invented): a port of thor_kit3's R10-H navtest read -- thor_s3_nt.sh (runner), thor_navtest_read.sh (roll body, K0/KD/token/bridge/post-gate),
# x2x3_env.sh:x2x3_gpu_protocol (lock), thor_common.sh:pc_score_all (scoring), thor_s3_eq.sh + eq_a1xc.py (EQ-A1XC).  The named differences from R10-H's read:
#   D1  the arm is the RL run's final EMA (update 1,422, SPLIT layout), config = r10rl_kit/bridge_config_r10rl_split.json (A1's bridge config + --r10-rl-split), not <run>/config.json
#   D2  the tree is the RL launch tree launch_tree_r10rl_d3e50e9a3666 (the tree stage 0 / the in-run probes / stage 2 run under), battery dir = $C/batt (thor_r10rl_pilot_env.sh)
#   D3  no hierarchy tgp-seam wrapper (r10_s3_tgpseam.py): the plain r8ns_bridge_wrap.py, exactly as A1X-C's own read (thor_navtest_read.sh:37)
#   D4  no --stop-at-step run check (an RL run is --steps 1422): the gate is halt_status.json {"halted": false} + summary.json done / final_step 1422
#   D5  the stage-2 gate: <work>/stage2/read.json must carry OFFLINE-PASS and no stage-2 process may be alive (card sec. 6: stage 3 runs only after OFFLINE-PASS)
#   D6  a go file is required for EVERY live stage (also eq / smoke), not only FULL: no GPU launch without the PI's go (memory: pi-ruling-break-after-r10rl)
#
# GPU PROTOCOL = x2x3_env.sh:x2x3_gpu_protocol, unchanged: re-exec under a BLOCKING `flock -o /home/nvidia/refcv7_post/thor_gpu.lock`, assert it is held, refuse unless the GPU
# has no compute app.  The stage-2 job (run_r10rl_s2.sh) waits on the SAME flock: flock is not FIFO, so fire stage 3 only after stage 2 has ENDED (D5 refuses otherwise).
# This script deletes nothing, kills nothing, overwrites nothing (an existing roll dir is refused; a stage marker resumes a finished stage).  --dry-run: bash only, no python,
# no lock, no md5 of a checkpoint, no write at all; it prints DRY_CMD lines and ends `ZZDRY_END would_refuse=<n>`.
set -u
export MSYS_NO_PATHCONV=1
DRY=0; if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
STAGE="${1:-}"; shift || true
GO=""
while [ $# -gt 0 ]; do case "$1" in --go-file) GO="$2"; shift 2;; *) echo "ZZREFUSE_unknown_argument $1"; exit 9;; esac; done
case "$STAGE" in check|eq|smoke|roll|score|all|_inner_eq|_inner_smoke|_inner_roll) ;; *) echo "usage: thor_r10rl_s3.sh [--dry-run] check|eq|smoke|roll|score|all [--go-file F]"; exit 9;; esac
SELF="$(readlink -f "$0" 2>/dev/null || echo "$0")"

# ----------------------------------------------------------------------------------------------------------------- constants (every path listed on Thor 2026-12-21)
R=/home/nvidia/r8ns; NT=$R/nt; C=$R/code; P=$C/pkg; T=$C/thor; NX=$C/navtest_read; X=$R/navtest_read; NTR=$R/navtest
PY=/home/nvidia/venvs/tanitad-train/bin/python
GPU_LOCK=/home/nvidia/refcv7_post/thor_gpu.lock
COMMIT=b941030da7dcb55e6b51c880ff1147dc34fa0c50; C12=${COMMIT:0:12}
TREE=$NT/launch_tree_r10rl_b941030da7dc                       # D2 (stage 2's own tree: run_r10rl_s2.sh:T)
WORK=$NT/r10rl_kit/$C12                                       # stage 2's work dir: stage2/read.json is the OFFLINE-PASS record
RUN=$NT/runs/nt-r10rl-veto-s0
CK=$RUN/probe_356/ckpt_ema_356.pt                           # final EMA, update 356 (summary.json final_step 356)
CK_MD5=7e6498ce1ac9390d46c0590174f52e24                       # MEASURED 2026-12-23 (md5sum on Thor); the roll re-checks it before use
CFG=$NT/r10rl_kit/bridge_config_r10rl_split.json              # D1
CFG_SHA=68bbf9b31604d476be5cbb09448706ac11f287b3152398dd9022326f06679c19   # MEASURED 2026-12-21 (sha256sum); = probe_bridge.json note "68bbf9b3..."
A1CFG=$R/ckpt/config.json                                     # A1's bridge config (A1X-C's own reads; pinned sha 796fc415..., thor_r10rl_env.sh CFG_SHA_PIN)
A1CK=$NT/runs/nt-a1x-cont-s0/ckpt_ema_21837.pt; A1CK_MD5=d5401cb34d28b39d70a5f5bfb3658a7f   # thor_kit3/thor_env.sh A1XC_CKPT_MD5
A1X=$NT/thor_read/a1xc                                        # the same-backend control (job 1): read here, never written
OUT=$NT/thor_read/r10rlv_s0                                    # everything this script writes lives here, in a NEW dir
TAG=rrv                                                       # score / roll tag (r8nt_<tag>_<arm>)
INC=$TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming
R7CODE=$INC/2026-09-28-refcv7-standard-tests/navsim/code      # gpu_lock.py
R6IN=$INC/2026-09-23-refcv6-standard-tests/navsim/raw/inputs
ROAD=$R6IN/road_plane_navhard_warmup_logs.json; SPEED=$R6IN/speed_limits_navtest.json.gz
INP=$NTR/inputs/navtest_inputs.json.gz; BANK=$NTR/frame_bank; LOGS=$NTR/nsdata/openscene/navsim_logs/test; PREP=$X/prep
EQPY=$NT/thor_kit3/eq_a1xc.py                                 # stdlib comparator, read-only use
S2READ=$WORK/stage2/read.json
WOULD=0
refuse() { if [ $DRY = 1 ]; then echo "DRY_WOULD_REFUSE $1 $2"; WOULD=$((WOULD + 1)); return 0; fi; echo "$1 $2"; exit "${3:-9}"; }
need() { { [ -s "$1" ] || [ -d "$1" ]; } || refuse "$2" "$1" 10; }
run() { if [ $DRY = 1 ]; then echo "DRY_CMD: $*"; return 0; fi; eval "$*"; }
assert_grep() { if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '$1' $2   [else $3]"; return 0; fi; grep -qE -- "$1" "$2" 2>/dev/null || { echo "$3 (pattern '$1' not in $2)"; tail -n 5 "$2" 2>/dev/null; exit 20; }; }
mark_done() { [ -e "$OUT/stage_$1.done" ]; }
mark_set() { if [ $DRY = 1 ]; then echo "DRY_MARK: $OUT/stage_$1.done"; else mkdir -p "$OUT" && date -Is > "$OUT/stage_$1.done"; fi; }

# the bridge environment: thor_r10rl_pilot_env.sh (the env stage 0 / the in-run probes / stage 2 use on this tree), plus x2x3_env.sh's thread / hub settings.
bridge_env() {
  unset REFCV6_KIT REFCV6_REMAP_OVERRIDES REFCV6_REPO REFCV7_KIT REFCV7_REMAP_OVERRIDES REFCV7_REPO R8_MUTATION R7_MUTATION
  export TANITAD_REPO=$TREE R8_LAUNCH_TREE=$TREE R8_EVAL_KIT=/home/nvidia R8_BATTERY_CODE=$C/batt
  export TANITAD_R10_EVAL_RANK=blended          # HYPOTHESIS: inert on the plain bridge (no R10 scorer heads); set because the pilot env sets it and stage 0 / the probes ran under it
  export PYTHONPATH=$TREE/stack:$TREE/taniteval:$R/overlay_scipy
  export PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=6 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
}

# ----------------------------------------------------------------------------------------------------------------- the refusals (bash only; dry run lists them all)
preflight() {
  echo "thor_r10rl_s3 start $(date -u +%FT%TZ) stage=$STAGE dry=$DRY tree=$C12 ckpt=veto_update_356 out=$OUT"
  if [ $DRY = 0 ]; then [ -n "$GO" ] && [ -s "$GO" ] || refuse ZZREFUSE_no_go_file "--go-file F: an existing non-empty file the MASTER MIND writes with the PI's go for THIS Thor step (never this script)" 10
  else [ -n "$GO" ] && [ -s "$GO" ] || refuse ZZREFUSE_no_go_file "--go-file F (live only; none given or empty)" 10; fi
  # D5: stage 2 must have finished with OFFLINE-PASS, and nothing of it may be alive
  [ -s "$S2READ" ] || refuse ZZREFUSE_stage2_read_missing "$S2READ (stage 2's read.json: stage 3 runs only after OFFLINE-PASS, card sec. 6)" 10
  if [ -s "$S2READ" ]; then tr -d ' \n' < "$S2READ" | grep -q '"outcome":{"row":"OFFLINE-PASS"' || refuse ZZREFUSE_stage2_not_offline_pass "$S2READ has no OFFLINE-PASS outcome" 10; fi
  local n; n=$(ps -u nvidia -o args= | awk '{for(i=1;i<=3&&i<=NF;i++){k=split($i,a,"/"); if(a[k]=="r10rl_stage2.sh"||a[k]=="run_r10rl_s2.sh"||a[k]=="run_r10rlv_s2.sh"||a[k]=="r10rl_probe.py")c++}} END{print c+0}')
  [ "$n" = 0 ] || refuse ZZREFUSE_stage2_alive "$n stage-2 process(es) alive (r10rl_stage2.sh / run_r10rl_s2.sh / r10rl_probe.py): wait for it to end; the GPU flock is not FIFO" 12
  # the run: finished clean, at update 1,422 (D4)
  need $RUN/halt_status.json ZZREFUSE_no_halt_status; need $RUN/summary.json ZZREFUSE_no_summary; need $RUN/zerograd_gate.json ZZREFUSE_no_zerograd; need $RUN/DOSE.json ZZREFUSE_no_dose
  if [ -s $RUN/halt_status.json ]; then tr -d ' \n' < $RUN/halt_status.json | grep -q '"halted":false' || refuse ZZREFUSE_run_halted "$RUN/halt_status.json does not say halted:false" 10; fi
  if [ -s $RUN/summary.json ]; then
    tr -d ' \n' < $RUN/summary.json | grep -q '"done":true' || refuse ZZREFUSE_run_not_done "$RUN/summary.json done != true" 10
    tr -d ' \n' < $RUN/summary.json | grep -q '"final_step":356,' || refuse ZZREFUSE_run_not_356 "$RUN/summary.json final_step != 356" 10
  fi
  need $CK ZZREFUSE_missing_ckpt; need $CFG ZZREFUSE_missing_split_cfg
  if [ -s $CFG ]; then
    grep -q -- '--r10-rl-split' $CFG || refuse ZZREFUSE_cfg_not_split "$CFG does not carry --r10-rl-split (the split checkpoint could not be rebuilt)" 10
    if [ $DRY = 1 ]; then echo "DRY_CHECK sha256 of $CFG == $CFG_SHA"; else [ "$(sha256sum $CFG | cut -c1-64)" = "$CFG_SHA" ] || refuse ZZREFUSE_cfg_sha "$CFG sha256 != $CFG_SHA" 10; fi
  fi
  # same-backend control must be complete (job 1) and at the A1X-C read step
  grep -q 'ZZNT_ALL_DONE chosen=21837' $A1X/THOR_MARKERS.txt 2>/dev/null || refuse ZZREFUSE_a1xc_read_not_done "$A1X/THOR_MARKERS.txt has no 'ZZNT_ALL_DONE chosen=21837'" 10
  local s
  for s in R8_LEGAL R8_LEGAL_s1; do
    need $A1X/navtest/xc/scores_navtest/r8nt_xc_$s/r8nt_xc_$s.csv ZZREFUSE_missing_ctrl_csv
    need $A1X/navtest/xc/bridge_navtest/seam_$s.npz ZZREFUSE_missing_ctrl_seam
    need $A1X/navtest/xc_SMOKE20/bridge_navtest/rows_$s.jsonl ZZREFUSE_missing_banked_smoke_rows
  done
  # the bridge's inputs (thor_navtest_read.sh:25-26 + thor_s3_nt.sh:45-50)
  local f
  for f in $INP $SPEED $ROAD $BANK/index.json $PREP/G1_CHECK.json $PREP/smoke20_tokens.json $PREP/shard_k0of4.json $PREP/shard_k1of4.json $PREP/shard_k2of4.json $PREP/shard_k3of4.json \
           $X/controls/STOP_navtest.csv $NX/r8nt_score.py $T/r8ns_bridge_wrap.py $T/r8ns_cuda_controls.py $P/code $C/batt $R7CODE/gpu_lock.py $TREE/stack $NTR/nsexp/w3_navtest_v1 $NTR/nsdata/maps $NTR/nsdata/openscene \
           /home/nvidia/navsim-thor/code/thor/thor_pool.py /home/nvidia/navsim-thor/code/thor/finalize_navtest_arm.py /home/nvidia/venvs/navsim-cpu/bin/python $PY $A1CK $A1CFG $EQPY; do
    need "$f" ZZREFUSE_missing_input
  done
  if [ -s $PREP/G1_CHECK.json ]; then grep -qE '"verdict": *"PASS"' $PREP/G1_CHECK.json && grep -qE '"n_tokens_inputs": *12146' $PREP/G1_CHECK.json || refuse ZZREFUSE_G1 "$PREP/G1_CHECK.json" 11; fi
  [ ! -e /home/nvidia/NAVSIM_YIELD ] || refuse ZZREFUSE_navsim_yield_marker "/home/nvidia/NAVSIM_YIELD exists" 9
  [ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || refuse ZZREFUSE_disk_lt15G "" 12
  [ ! -e "$OUT/navtest/$TAG" ] || mark_done roll || refuse ZZREFUSE_roll_dir_exists_unfinished "$OUT/navtest/$TAG exists without stage_roll.done (never overwritten; inspect, then the PI/MM decides)" 12
  # python3 must be the apt python (scoring), bash-only check as thor_common.sh:pc_shim
  [ "$(command -v python3)" = /usr/bin/python3 ] || refuse ZZREFUSE_syspy_not_first "$(command -v python3)" 9
  # NO trainer / chain / other queue may be running (thor_queue.sh tq_trainer_check pattern, basenames only)
  n=$(ps -u nvidia -o args= | awk '{for(i=1;i<=3&&i<=NF;i++){k=split($i,a,"/"); b=a[k]; if(b=="refc_v3_train.py"||b=="refcv10_rl_train.py"||b=="v8f_mini_train.py"||b=="refcv8_train.py"||b=="sup_refcv7.sh"||b=="supervise_run.sh"||b=="thor_run_queue3.sh"||b=="thor_run_queue2.sh"||b=="thor_run_queue.sh")c++}} END{print c+0}')
  [ "$n" = 0 ] || refuse ZZREFUSE_trainer_or_queue_alive "$n trainer / queue process(es) alive" 12
}

# ----------------------------------------------------------------------------------------------------------------- GPU bodies (run INSIDE the flock)
gpu_guard() {
  if flock -n "$GPU_LOCK" true 200>&-; then echo ZZREFUSE_gpu_lock_not_held; exit 15; fi
  [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] || { echo ZZREFUSE_gpu_busy; exit 14; }
}
# roll TAG CKPT MD5 CONFIG MODE LABEL  -- thor_navtest_read.sh:20-62 for KNOCK=none (D3: the plain wrapper). Writes $OUT/navtest/<TAG>[_SMOKE20]/bridge_navtest
roll() {
  local tag=$1 ck=$2 md5=$3 cfg=$4 mode=$5 lab=$6 o tf nexp tok dedup
  if [ "$mode" = SMOKE20 ]; then o=$OUT/navtest/${tag}_SMOKE20; tf="--tokens-file $PREP/smoke20_tokens.json"; nexp=20; else o=$OUT/navtest/$tag; tf=""; nexp=12146; fi
  [ ! -e "$o/navtest_done.txt" ] || { echo "ZZREFUSE_roll_dir_done $o"; exit 12; }
  [ "$(md5sum $ck | cut -c1-32)" = "$md5" ] || { echo "ZZREFUSE_md5 $ck"; exit 10; }
  mkdir -p $o; cd $o || exit 2; export R7_GPU_LOCK=$o/x2x3_gpu_token.lock; date -Is > $o/started.txt
  [ "$(ps -u nvidia -o comm= | awk '$1 ~ /^python/' | wc -l)" = 0 ] || { echo ZZREFUSE_python_busy; exit 12; }
  R8_TEST_CKPT=$ck R8_TEST_CONFIG=$cfg R8_TEST_DEVICE=cuda $PY $T/r8ns_cuda_controls.py $P $o/cuda_controls.json > $o/cuda_controls.log 2>&1
  [ "$($PY -c "import json;print(json.load(open('$o/cuda_controls.json')).get('K0_pass'))")" = True ] || { echo "ZZREFUSE_K0 (see $o/cuda_controls.json)"; exit 13; }
  dedup=""; [ "$($PY -c "import json;print(json.load(open('$o/cuda_controls.json')).get('KD_pass'))")" = True ] && dedup="--exact-dedup"
  tok=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('r10rl-s3-$tag',0,log=lambda m:None) or 'NONE')")
  [ "$tok" != NONE ] || { echo ZZREFUSE_token; exit 14; }
  local BARGS=(--split navtest --arms R8_LEGAL,R8_LEGAL_s1 --inputs $INP --speed $SPEED --bank1 $BANK --bank1-kind navtest --logs-root $LOGS --road-plane $ROAD
    --ckpt $ck --config $cfg --ckpt-md5 $md5 --label "$lab" --device cuda --precision auto --threads 6 --out $o/bridge_navtest $tf --gpu-lock-token $tok $dedup)
  $PY $T/r8ns_bridge_wrap.py $P/code -- "${BARGS[@]}" > $o/bridge_navtest.log 2>&1
  $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$tok')"
  $PY - $o/bridge_navtest $nexp > $o/post_gate.log 2>&1 <<'PYEOF' || { echo "ZZREFUSE_post_gate (see $o/post_gate.log)"; exit 17; }
import json, os, sys
d, n = sys.argv[1], int(sys.argv[2]); bad = []
for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
    m = json.load(open(os.path.join(d, f"seam_{arm}.manifest.json")))
    if m.get("partial") is not False or m.get("n_missing") != 0 or m.get("n_cv_standin_rows") != 0 or m.get("n_rows") != n:
        bad.append(f"{arm}: {m.get('n_rows')} rows partial={m.get('partial')}")
    if (m.get("KPR") or {}).get("verdict") != "PASS":
        bad.append(f"{arm}: KPR {m.get('KPR')}")
    nz = vv = 0
    for ln in open(os.path.join(d, f"rows_{arm}.jsonl")):
        r = json.loads(ln)
        if r.get("source") == "refcv8":
            nz += any(abs(x) > 0 for x in r["r8_nav"]); vv += float((r.get("vmax") or {}).get("v_max_valid", 0.0)) > 0
    if nz or vv:
        bad.append(f"{arm}: LEGAL feed violated r8_nav_nonzero={nz} v_max_valid={vv}")
print("QQPOST", json.dumps(bad)); sys.exit(1 if bad else 0)
PYEOF
  date -Is > $o/navtest_done.txt; echo ZZNAVTESTDONE_$tag
}
inner_eq() {    # EQ-A1XC (thor_s3_eq.sh): A1X-C under THIS tree, A1's bridge config, SMOKE20; <= 1e-4 m vs the banked Thor SMOKE20 rows
  bridge_env; gpu_guard
  roll eq_$C12 $A1CK $A1CK_MD5 $A1CFG SMOKE20 "VALIDATION ONLY (r10rl s3 EQ-A1XC, tree $C12)" || exit $?
  python3 $EQPY --banked-dir $A1X/navtest/xc_SMOKE20/bridge_navtest --new-dir $OUT/navtest/eq_${C12}_SMOKE20/bridge_navtest --tree-commit $COMMIT --out $OUT/EQ_A1XC.json > $OUT/eq_a1xc.out 2>&1
  grep -qE '"verdict": *"PASS"' $OUT/EQ_A1XC.json 2>/dev/null && echo "ZZR10RLS3_EQ_PASS $(date -u +%FT%TZ)" || { echo "ZZR10RLS3_EQ_FAIL (see $OUT/EQ_A1XC.json): A1X-C is moved by the tree; the control must be re-read on this tree first (a new PI go)"; exit 21; }
}
inner_smoke() { bridge_env; gpu_guard; roll $TAG $CK $CK_MD5 $CFG SMOKE20 "VALIDATION ONLY (r10rl-veto s3 smoke20, update 356)" ; }
inner_roll()  { bridge_env; gpu_guard; roll $TAG $CK $CK_MD5 $CFG FULL "RESULT (r10rl-veto s3 navtest read, update 356, Thor CUDA)"; }
case "$STAGE" in _inner_eq) inner_eq; exit $?;; _inner_smoke) inner_smoke; exit $?;; _inner_roll) inner_roll; exit $?;; esac

gpu_stage() {   # gpu_stage <name>: re-exec the inner body under the BLOCKING flock -o (x2x3_gpu_protocol)
  if mark_done "$1"; then echo "SKIP $1 (stage marker present)"; return 0; fi
  if [ $DRY = 1 ]; then echo "DRY_CMD: flock -o $GPU_LOCK env R10RL_S3_UNDER_LOCK=1 bash $SELF _inner_$1 --go-file ${GO:-<go-file>}   # blocking; GPU must have no compute app under it"; mark_set "$1"; return 0; fi
  mkdir -p $OUT
  flock -o "$GPU_LOCK" env R10RL_S3_UNDER_LOCK=1 bash "$SELF" _inner_$1 --go-file "$GO" 200>&- | tee -a $OUT/stage_$1.out
  case "$1" in eq) grep -q ZZR10RLS3_EQ_PASS $OUT/stage_eq.out || { echo ZZFAIL_eq; exit 21; };; smoke) grep -q "ZZNAVTESTDONE_${TAG}\$" $OUT/stage_smoke.out || { echo ZZFAIL_smoke; exit 20; };; roll) grep -q "ZZNAVTESTDONE_${TAG}\$" $OUT/stage_roll.out || { echo ZZFAIL_roll; exit 20; };; esac
  mark_set "$1"
}

# CPU scoring (thor_common.sh:pc_score_all, one tag): r8nt_score.py jobs -> thor_pool.py -> finalize -> counts asserts
score() {
  local O=$OUT/navtest/$TAG S s flags="" jobs=$OUT/navtest/score_jobs_r10rl.jsonl
  S=$O/scores_navtest
  if mark_done score; then echo "SKIP score (stage marker present)"; return 0; fi
  for s in R8_LEGAL R8_LEGAL_s1; do flags="$flags --arm $s=$O/bridge_navtest/seam_$s.npz"; done
  run "mkdir -p $S"
  run "python3 $NX/r8nt_score.py jobs --prep $PREP --scores $S --tag $TAG$flags --out $O/score_jobs.jsonl > $O/score_jobs.out 2>&1"
  run "cp $O/score_jobs.jsonl $jobs"
  run "env -u PYTHONPATH -u TANITAD_REPO -u R8_LAUNCH_TREE -u R8_EVAL_KIT -u R8_BATTERY_CODE OMP_NUM_THREADS=6 python3 /home/nvidia/navsim-thor/code/thor/thor_pool.py --jobs $jobs --state $OUT/navtest/pool_state_r10rl.json --max-jobs \${THOR_MAXJOBS:-4} > $OUT/navtest/pool_r10rl.out 2>&1"
  assert_grep 'ZZPOOLENDZZ' $OUT/navtest/pool_r10rl.out ZZFAIL_pool_not_ended
  if [ $DRY = 0 ]; then ! grep -qE '^ZZ[0-9]+-[1-9][0-9]*-' $OUT/navtest/pool_r10rl.out || { echo ZZFAIL_pool_job_failed; exit 20; }; else echo "DRY_ASSERT: no failed-job line 'ZZ<n>-<k>=1+-' in pool_r10rl.out"; fi
  run "python3 $NX/r8nt_score.py finalize --prep $PREP --scores $S --tag $TAG$flags --order-ref $X/controls/STOP_navtest.csv > $O/finalize.out 2>&1"
  for s in R8_LEGAL R8_LEGAL_s1; do
    assert_grep '"status": *"PASS"' $S/r8nt_${TAG}_$s/r8nt_${TAG}_$s.counts.json ZZFAIL_counts_$s
    assert_grep '"rows_jsonl_tokens": *12146' $S/r8nt_${TAG}_$s/r8nt_${TAG}_$s.counts.json ZZFAIL_rows12146_$s
    [ $DRY = 1 ] || echo "ZZSCORED_r8nt_${TAG}_$s"
  done
  mark_set score
  [ $DRY = 1 ] || { echo "ZZR10RLS3_ALL_DONE arm=veto step=update356 backend=thor $(date -u +%FT%TZ)" | tee -a $OUT/THOR_MARKERS.txt; }
}

# ----------------------------------------------------------------------------------------------------------------- main
preflight
case "$STAGE" in
  check) ;;
  eq) gpu_stage eq;;
  smoke) gpu_stage smoke;;
  roll) gpu_stage roll;;
  score) score;;
  all) gpu_stage eq; gpu_stage smoke; gpu_stage roll; score;;
esac
[ $DRY = 1 ] && { echo "ZZDRY_END would_refuse=$WOULD"; exit 0; }
echo "ZZR10RLS3_STAGE_END $STAGE"
