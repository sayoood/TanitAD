# thor_env.sh (kit3) -- constants of the S3 reads on Thor: the navtest read, the navtrain-SAMPLE read, the C-EQ / C-EQHF / C-D1 controls and the X-TAC S3 mechanism check of the refcv10 S3 pair
# (R10-H = live hierarchy, R10-F = its OFF twin; training seeds 0 and 1). SOURCE it with THOR_JOB=r10s3h|r10s3f and THOR_TSEED=0|1 exported (and THOR_SUB=nt|sample|mech|d1|eq|eqhf, default nt).
# Hand-written; same variable NAMES as the first Thor kit's thor_env.sh, so the UNCHANGED thor_common.sh / thor_queue.sh and the derived runners source it as they are. It sources A1's UNCHANGED
# Thor env (x2x3/x2x3_env.sh, a byte copy). Nothing here writes anything (DRY writes nothing at all).
THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit3}
. $THOR_KIT/x2x3/x2x3_env.sh
THOR_ROOT=$NTD/thor_read                                   # EVERYTHING this port writes lives under here, in NEW dirs (r10s3h_s0 ... r10s3f_s1); never x2x3, never a dir of the first two kits
case "${THOR_JOB:-}" in
  r10s3h) S3_L=h; S3_LU=H;;
  r10s3f) S3_L=f; S3_LU=F;;
  *) echo "ZZREFUSE_bad_job '${THOR_JOB:-}' (THOR_JOB must be exported: r10s3h | r10s3f)"; return 9 2>/dev/null || exit 9;;
esac
case "${THOR_TSEED:-}" in 0|1) ;; *) echo "ZZREFUSE_bad_train_seed '${THOR_TSEED:-}' (THOR_TSEED must be exported: 0 | 1)"; return 9 2>/dev/null || exit 9;; esac
THOR_SUB=${THOR_SUB:-nt}
. $THOR_KIT/s3_pins.env                                    # the MM's pins (launch commits, override path); EMPTY until the MM fills them: an unpinned arm refuses
THOR_TAG=r3$S3_L; THOR_JOBU=R10S3${S3_LU}_S$THOR_TSEED    # tag of the roll / score dirs; marker suffix
THOR_RUNNAME=nt-r10s3$S3_L-s$THOR_TSEED                    # the supervisor's run name (PREREG_R10S3 sec. 2.2: nt-r10s3h-s0 ...)
THOR_RUN=$NTD/runs/$THOR_RUNNAME                           # the run dir: ON THIS DISK (no copy, no md5 pair with another machine)
THOR_X=$THOR_ROOT/r10s3${S3_L}_s$THOR_TSEED               # this job's output dir
THOR_STEP=21837                                            # the read step (card sec. 2.3: EMA 21,837 only; the run is stopped there by --stop-at-step)
THOR_SAMPLE_STEPS="18717 21837"                            # the convergence guard's two EMA snapshots (card sec. 3.2)
A1XC_RUN=$NTD/runs/nt-a1x-cont-s0
A1XC_THOR=$THOR_ROOT/a1xc                                  # the SAME-BACKEND comparator: A1X-C re-rolled on Thor by the FIRST kit (job 1); read here, never written
A1XC_CKPT_MD5=d5401cb34d28b39d70a5f5bfb3658a7f             # ckpt_md5 of A1X-C's ckpt_ema_21837.pt (the sealed pod read's own; AMENDMENT_B_THOR sec. 2)
# ---- the GO FILES: the MM writes them with the PI's words. NO script of this kit writes any of them (the runners only test `[ -s <file> ]`) -------------------------------------------
#   navtest read, one PER READ (D5):  $NTD/AMENDMENT_ACK_THOR_R10S3H_S0.txt  ..H_S1  ..F_S0  ..F_S1
#   the mechanism check (card Q5):    $NTD/AMENDMENT_ACK_THOR_R10S3MECH.txt
#   the sample reads and C-D1:        $NTD/AMENDMENT_ACK_THOR_R10S3SAMPLE.txt     (navtrain sample only; navtest is never opened by these)
THOR_ACK_MECH=$NTD/AMENDMENT_ACK_THOR_R10S3MECH.txt
THOR_ACK_SAMPLE=$NTD/AMENDMENT_ACK_THOR_R10S3SAMPLE.txt
case "$THOR_SUB" in
  mech) THOR_ACK=$THOR_ACK_MECH;;
  sample|d1) THOR_ACK=$THOR_ACK_SAMPLE;;
  *) THOR_ACK=$NTD/AMENDMENT_ACK_THOR_R10S3${S3_LU}_S$THOR_TSEED.txt;;
esac
# ---- the sealed texts the runners refuse without (the MM copies the SEALED text and writes the sha256 file; no script does) -----------------------------------------------------------
THOR_CARD=$THOR_KIT/s3/PREREG_R10S3.md; THOR_CARD_SHA=$THOR_KIT/s3/PREREG_R10S3.sha256.txt
# ---- queue / refusal constants (thor_queue.sh, thor_run_queue3.sh) --------------------------------------------------------------------------------------------------------------------
THOR_TRAINER_PATTERNS=${THOR_TRAINER_PATTERNS:-"refc_v3_train.py v8f_mini_train.py refcv8_train.py sup_refcv7.sh supervise_run.sh"}
THOR_CHAIN_PATTERNS=${THOR_CHAIN_PATTERNS:-"r10s3_wp10_chain.sh r10s3_hier_aux_chain.sh r10s3_e5_chain.sh"}
THOR_QUEUE1_PATTERNS=${THOR_QUEUE1_PATTERNS:-"thor_start_reads.sh thor_run_queue.sh thor_a1xc_nt.sh thor_r10_nt.sh thor_r10_eq.sh thor_navtest_read.sh"}      # the FIRST kit's queue and its steps
THOR_QUEUE2_PATTERNS=${THOR_QUEUE2_PATTERNS:-"thor_run_queue2.sh thor_xtac.sh thor_scrrw_dump.sh roll_scr.sh"}                                               # the SECOND kit's queue and its steps
THOR_QUEUE3_PATTERNS=${THOR_QUEUE3_PATTERNS:-"thor_run_queue3.sh thor_s3_nt.sh thor_s3_eq.sh thor_s3_eqhf.sh thor_s3_sample.sh thor_s3_d1.sh thor_s3_mech.sh thor_s3_navtest_read.sh thor_s3_roll_sample.sh"}
# ---- the arm's own tree, config and battery dir (MM ruling D8 / D8e; installed by thor_prep3.sh from the kit's tarball, verified blob by blob) ---------------------------------------------
eval "THOR_TREE_COMMIT=\${S3_COMMIT_${S3_LU}${THOR_TSEED}:-}"        # the arm's launch commit = `export COMMIT=` of its runs.d env; tp_pin re-reads it and refuses on a change
THOR_RUNENV=$NTD/runs.d/$THOR_RUNNAME.env # runs.d env name: r10s3_prelaunch.sh:278
THOR_OVERRIDE_REL=${S3_OVERRIDE_REL:-stack/ops/refcv8nt_eval_remap_thor.json}   # SETTLED at tip 66b2744a: stack/scripts/r10s3_prelaunch.sh:80 `EVO="$CODE/stack/ops/refcv8nt_eval_remap_thor.json"` (passed as --eval-remap-overrides, :244); runs.d env = r10s3_prelaunch.sh:278 `ENVF="$OUTROOT/runs.d/$ARM.env"`, `export COMMIT=` at :299
THOR_BATT_BASE=$C/batt
if [ -n "$THOR_TREE_COMMIT" ]; then
  THOR_TREE=$C/tree_r10_${THOR_JOB}_${THOR_TREE_COMMIT:0:12}; THOR_BATT=$C/batt_r10_${THOR_JOB}_${THOR_TREE_COMMIT:0:12}
else THOR_TREE=$C/tree_r10_${THOR_JOB}_UNPINNED; THOR_BATT=$C/batt_r10_${THOR_JOB}_UNPINNED; fi    # UNPINNED never exists: a use fails loudly (never A1's $C/tree)
THOR_MD5_STEP=${THOR_MD5_STEP:-$THOR_STEP}
THOR_MD5L=$THOR_X/thor_md5_${THOR_SUB}_${THOR_MD5_STEP}.txt             # written by thor_prep3.sh tp_md5 (md5sum of THIS disk's files; an S3 arm has no banked md5: RECORDED, and every later roll is held to it)
unset REFCV6_REMAP_OVERRIDES REFCV7_REMAP_OVERRIDES REFCV6_KIT REFCV7_KIT REFCV6_REPO REFCV7_REPO           # r8_repoint sets them; an inherited one must never disagree or leak
THOR_A1_BRIDGE_CFG=$R/ckpt/config.json
CFG=$THOR_RUN/config.json                                  # the arm's OWN config (D8)
THOR_CFG=$CFG
export TANITAD_REPO=$THOR_TREE R8_LAUNCH_TREE=$THOR_TREE R8_BATTERY_CODE=$THOR_BATT
export PYTHONPATH=$THOR_TREE/stack:$THOR_TREE/taniteval:$R/overlay_scipy                                    # overlay_scipy stays LAST
R7CODE=$THOR_TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code
R6IN=$THOR_TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/raw/inputs
ROAD=$R6IN/road_plane_navhard_warmup_logs.json; SPEED=$R6IN/speed_limits_navtest.json.gz
X23=$THOR_X                                                # the derived roll / score scripts write under $X23 (x2x3_env.sh's name)
case "$THOR_SUB" in mech) X23=$THOR_X/mech;; d1) X23=$THOR_X/d1;; esac
# EQ-A1XC (thor_s3_eq.sh): A1X-C's EMA rolled under THIS arm's tree with A1's bridge config, SMOKE20 only; outputs under $THOR_X/eq_a1xc
# EQ-HF   (thor_s3_eqhf.sh, THOR_EQ=2): R10-H's EMA rolled under R10-F's tree with R10-H's OWN config, SMOKE20 only; outputs under $THOR_X/eqhf (THOR_JOB is r10s3f then)
THOR_EQ=${THOR_EQ:-0}
if [ "$THOR_EQ" = 1 ]; then
  CFG=$THOR_A1_BRIDGE_CFG; X23=$THOR_X/eq_a1xc
  export R8_BATTERY_CODE=$THOR_BATT_BASE                   # EQ keeps the base battery dir (the first kit's rule)
fi
THOR_HRUN=$NTD/runs/nt-r10s3h-s$THOR_TSEED                 # the H twin's run of THIS training seed (C-EQHF)
if [ "$THOR_EQ" = 2 ]; then CFG=$THOR_HRUN/config.json; X23=$THOR_X/eqhf; fi
