# thor_r10rl_env.sh -- constants of the R10-RL stage 0 queue (thor_r10rl_stage0.sh). SOURCE it; never run alone.
# Every root can be moved with an environment variable (the tests do this); the defaults are the real Thor paths
# (each one listed read-only on Thor on 2026-12-13). Nothing here writes anything.
R=${R10RLQ_R:-/home/nvidia/r8ns}
NTD=${R10RLQ_NTD:-$R/nt}
C=${R10RLQ_C:-$R/code}
N=${R10RLQ_N:-$R/navtrain}

# ---- what the card pins (PREREG_R10RL_STAGE0.md sec. 2; do not edit) -----------------------------------------
COMMIT_PIN=${R10RLQ_COMMIT_PIN:-a0c572a4178d5fc75f46b27decca6e6030ccd5d8}
CK_SHA_PIN=${R10RLQ_CK_SHA_PIN:-028659cc1ae4fc0ba351394547d7cf5a407fd47f4c0becb3242a2c2ab3a63d29}
CFG_SHA_PIN=${R10RLQ_CFG_SHA_PIN:-796fc41520e4f5d9e7a45e4599dd514dbfb143841ca3dd3aa007d03804d350b7}   # the bridge config: card AMENDMENT 1
EXPECT_HOLD=${R10RLQ_EXPECT_HOLD:-108}
EXPECT_SAMPLE=${R10RLQ_EXPECT_SAMPLE:-2089}

# ---- inputs (already on Thor, verified) ------------------------------------------------------------------------
GO=${R10RLQ_GO:-$NTD/GO_R10RL_STAGE0.txt}                    # the MM writes it with the PI's words; this script never does
IN=${R10RLQ_IN:-$NTD/r10rl_in}                                # pool/ hold/ human/ banked/ SHA256SUMS
TREE=${R10RLQ_TREE:-$NTD/r10rl_tree}                          # COMMIT.txt, stack/, taniteval/
P=$TREE/stack/scripts
CK=${R10RLQ_CK:-$NTD/runs/nt-a1x-cont-s0/ckpt_ema_21837.pt}
CFG=${R10RLQ_CFG:-$R/ckpt/config.json}                        # A1's BRIDGE config, the one A1X-C's banked reads used (the run's own config names training joins the loader refuses)
HOLD=${R10RLQ_HOLD:-$NTD/R10RL_HOLD.txt}                      # if this file exists the queue refuses: the MM puts it there when R10-BEV is LEVER-PASS (card sec. 2: other base checkpoint)
PY=${R10RLQ_PY:-/home/nvidia/venvs/tanitad-train/bin/python}
NV_PY=${R10RLQ_NV_PY:-/home/nvidia/venvs/navsim-cpu/bin/python}   # the NAVSIM v1.1 interpreter of the label workers (py3.9)
NV_PP=${R10RLQ_NV_PP:-/home/nvidia/navsim-thor/src/navsim-v11:/home/nvidia/navsim-thor/code/stubs}
R10CODE=${R10RLQ_R10CODE:-$NTD/r10_code}                      # navsim_pdm_targets.py, navsim_dac.py (the labeller's --pdm-code-dir)
INC=$TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming             # boot8.py imports the refcv6 / refcv7 suites from TANITAD_REPO=$TREE and refuses any other tanitad
BATT=${R10RLQ_BATT:-$C/batt}                                  # R8_BATTERY_CODE: r8_repoint.py + the Thor path overrides
EVAL_KIT=${R10RLQ_EVAL_KIT:-/home/nvidia}                     # R8_EVAL_KIT: its data/ holds the anchors and class weights
OVERLAY=${R10RLQ_OVERLAY:-$R/overlay_scipy}                   # scipy for the trainer's python; NEVER on the label workers' path (other python version)
BRIDGE=${R10RLQ_BRIDGE:-$C/pkg/code}                          # refcv8_bridge.py, run_bridge8.py
R7CODE=${R10RLQ_R7CODE:-$INC/2026-09-28-refcv7-standard-tests/navsim/code}   # gpu_lock.py, run_bridge7.py
R6IN=${R10RLQ_R6IN:-$INC/2026-09-23-refcv6-standard-tests/navsim/raw/inputs}
ROAD=${R10RLQ_ROAD:-$R6IN/road_plane_navhard_warmup_logs.json}
SAMPLE=${R10RLQ_SAMPLE:-$N/NAVTRAIN_SAMPLE_TOKENS.json}
SAMPLE_INP=${R10RLQ_SAMPLE_INP:-$N/inputs/navtrain_sample_inputs.json.gz}
SAMPLE_BANK=${R10RLQ_SAMPLE_BANK:-$N/frame_bank}
SAMPLE_LOGS=${R10RLQ_SAMPLE_LOGS:-$N/navsim_logs/trainval}
MCACHE_S=${R10RLQ_MCACHE_S:-$N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample}
MCACHE_P=${R10RLQ_MCACHE_P:-$R/navtrain_full/metric_cache_navtrain}
V2EP=${R10RLQ_V2EP:-$NTD/v2ep_a1}
MANIFEST=${R10RLQ_MANIFEST:-$NTD/MANIFEST_A1.jsonl}
RIGS=${R10RLQ_RIGS:-$NTD/RIGS_A1.json}
BANKED_S0=$IN/banked/r8sel_ema21837_R8_LEGAL.csv
BANKED_S1=$IN/banked/r8sel_ema21837_R8_LEGAL_s1.csv

# ---- outputs, status, lock ----------------------------------------------------------------------------------------
OUT=${R10RLQ_OUT:-$NTD/r10rl_out}                             # sample_s0 sample_s1 pool read.json state/ log/ SHA256SUMS_STAGE0.txt
STATUS=${R10RLQ_STATUS:-$R/podxfer/thor_r10rl.status}         # ONE status file: every ZZR10RLQ_* marker, one line each
GPU_LOCK=${R10RLQ_GPU_LOCK:-/home/nvidia/refcv7_post/thor_gpu.lock}
FLOCK=${R10RLQ_FLOCK:-flock}
NVSMI=${R10RLQ_NVSMI:-nvidia-smi}
GPU_TRIES=${R10RLQ_GPU_TRIES:-10}            # asks this often, GPU_TRY_S apart, before it says the GPU is busy: one failed query must not end a day of waiting
GPU_TRY_S=${R10RLQ_GPU_TRY_S:-30}
DF=${R10RLQ_DF:-df}
PROC_ROOT=${R10RLQ_PROC_ROOT:-/proc}
RUNS_D=${R10RLQ_RUNS_D:-$NTD/runs.d}
RUNS=${R10RLQ_RUNS:-$NTD/runs}

# ---- the armed work this queue waits for (basenames of argv tokens; never a substring of a path) -------------------
PAT_TRAINER=${R10RLQ_PAT_TRAINER:-"refc_v3_train.py v8f_mini_train.py refcv8_train.py sup_refcv7.sh supervise_run.sh"}
PAT_CHAINS=${R10RLQ_PAT_CHAINS:-"r10s3_wp10_chain.sh r10s3_hier_aux_chain.sh r10s3_e5_chain.sh"}
PAT_Q1=${R10RLQ_PAT_Q1:-"thor_start_reads.sh thor_run_queue.sh thor_a1xc_nt.sh thor_r10_nt.sh thor_r10_eq.sh thor_navtest_read.sh"}
PAT_Q2=${R10RLQ_PAT_Q2:-"thor_run_queue2.sh thor_xtac.sh thor_scrrw_dump.sh roll_scr.sh"}
PAT_S3=${R10RLQ_PAT_S3:-"thor_run_queue3.sh r10s3_prelaunch.sh thor_s3_nt.sh thor_s3_sample.sh thor_s3_mech.sh thor_s3_d1.sh thor_s3_eq.sh thor_s3_eqhf.sh"}
S3_RUN_GLOB=${R10RLQ_S3_RUN_GLOB:-nt-r10s3}                   # S3 training runs are named nt-r10s3<h|f>-s<n> (runs.d/<name>.env)
Q1_STATUS=${R10RLQ_Q1_STATUS:-$R/podxfer/thor_reads.status}   # queue 1 status file (ZZREADS-*)
Q2_OUT=${R10RLQ_Q2_OUT:-$R/podxfer/thor_q2.out}               # queue 2 stdout (ZZTHORQ2_STEP_END ...)
BEV_SUMMARY=${R10RLQ_BEV_SUMMARY:-$RUNS/nt-r10bev-s0/summary.json}

# ---- limits and timing ----------------------------------------------------------------------------------------------
MIN_FREE_GB=${R10RLQ_MIN_FREE_GB:-5}
POLL_S=${R10RLQ_POLL_S:-60}                    # wait poll
WAIT_MAX_S=${R10RLQ_WAIT_MAX_S:-1728000}       # 20 days: the armed training is a 14-day job
SETTLE_S=${R10RLQ_SETTLE_S:-30}                # idle must hold after this pause, or the wait goes on
LOCK_WAIT_S=${R10RLQ_LOCK_WAIT_S:-7200}        # how long to wait for Thor's GPU flock before a marker and exit
PACE_POLL_S=${R10RLQ_PACE_POLL_S:-20}
GPU_CAP_S=${R10RLQ_GPU_CAP_S:-10800}           # card sec. 8: at most 3 Thor GPU-h
BANK_MAX=${R10RLQ_BANK_MAX:-0.5}               # s/clip, the frame source check
PACE_SAMPLE_MAX=${R10RLQ_PACE_SAMPLE_MAX:-1.5} # s/clip, run A (card sec. 8)
PACE_POOL_MAX=${R10RLQ_PACE_POOL_MAX:-0.4}     # s/clip, run B
PACE_MIN_CLIPS=${R10RLQ_PACE_MIN_CLIPS:-100}
LABEL_WORKERS=${R10RLQ_LABEL_WORKERS:-10}
LABEL_PYTHON=${R10RLQ_LABEL_PYTHON-$KITDIR/thor_label_py.sh}   # wrapper: $NV_PY with its own PYTHONPATH; empty = the probe's own interpreter (needs navsim v1.1 there)
