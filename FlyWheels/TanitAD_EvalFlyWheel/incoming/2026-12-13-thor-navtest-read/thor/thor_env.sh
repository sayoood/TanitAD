# thor_env.sh -- constants of the THREE Thor navtest reads (A1X-C comparator, R10-BEV, R10-WPS diagnostic). SOURCE it with THOR_JOB exported: a1xc | r10bev | r10wps.
# Hand-written (it merges the pod kit's r10_env.sh and a1xc_env.sh). It sources A1's UNCHANGED Thor env (x2x3/x2x3_env.sh, the file the pod kit also sourced), so R C P T NX N NT X NTD PY CFG
# GPU_LOCK, R7CODE, ROAD, SPEED and x2x3_gpu_protocol are exactly what A1's Thor reads used. Nothing here writes anything (DRY writes nothing at all).
THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/r10read_kit}
. $THOR_KIT/x2x3/x2x3_env.sh
THOR_ROOT=$NTD/thor_read                                   # EVERYTHING this port writes lives under here (a NEW dir; never x2x3, never the pod-era x4c / r10read)
case "${THOR_JOB:-}" in
  a1xc)  THOR_TAG=xc; THOR_JOBU=A1XC;  THOR_RUNNAME=nt-a1x-cont-s0;;
  r10bev) THOR_TAG=rb; THOR_JOBU=R10BEV; THOR_RUNNAME=nt-r10bev-s0;;
  r10wps) THOR_TAG=rw; THOR_JOBU=R10WPS; THOR_RUNNAME=nt-r10wps-s0;;
  *) echo "ZZREFUSE_bad_job '${THOR_JOB:-}' (THOR_JOB must be exported: a1xc | r10bev | r10wps)"; return 9 2>/dev/null || exit 9;;
esac
THOR_RUN=$NTD/runs/$THOR_RUNNAME                           # the run dir: ON THIS DISK (no copy, no md5 pair with another machine)
THOR_X=$THOR_ROOT/$THOR_JOB                                # this job's output dir (roll + score land under $THOR_X/navtest/<tag>)
THOR_STEP=21837                                            # every read is at A1X-C's sealed read step (MM D1+D2, SELECTION_A1XC.json chosen_step)
A1XC_RUN=$NTD/runs/nt-a1x-cont-s0
A1XC_THOR=$THOR_ROOT/a1xc                                  # the SAME-BACKEND comparator: A1X-C re-rolled on Thor (replaces the pod's x4c); a1xc's own THOR_X
A1XC_CKPT_MD5=d5401cb34d28b39d70a5f5bfb3658a7f             # ckpt_md5 of A1X-C's ckpt_ema_21837.pt in the SEALED pod read's seam_R8_LEGAL.manifest.json (banked in 2026-12-06-a1xc-read/results/read)
# ---- the GO FILES: the MM writes them with the PI's words. NO script of this kit writes any of them (the runners only test `[ -s <file> ]`) -------------------------------------------
THOR_ACK_A1XC=$NTD/AMENDMENT_ACK_THOR_A1XC.txt            # job 1 (the comparator re-roll is a NAVSIM read: its own go, REFCV10_PLAN R1)
THOR_ACK_R10BEV=$NTD/AMENDMENT_ACK_THOR_R10BEV.txt         # job 2 (also quoted by AMENDMENT_B_THOR.md: the PI go for R10-BEV's read on Thor, with the amendment accepted)
THOR_ACK_R10WPS=$NTD/AMENDMENT_ACK_THOR_R10WPS.txt         # job 3 (DIAGNOSTIC read, MM D10)
case "$THOR_JOB" in a1xc) THOR_ACK=$THOR_ACK_A1XC;; r10bev) THOR_ACK=$THOR_ACK_R10BEV;; r10wps) THOR_ACK=$THOR_ACK_R10WPS;; esac
# (no mkdir here: DRY must write nothing; the runners create $X23/navtest after their dry check)
X23=$THOR_X                                                # the derived roll / score scripts write under $X23 (x2x3_env.sh's name)
# ---- queue / refusal constants (thor_queue.sh) ---------------------------------------------------------------------------------------------------------------------------------------
THOR_TRAINER_PATTERNS=${THOR_TRAINER_PATTERNS:-"refc_v3_train.py v8f_mini_train.py refcv8_train.py sup_refcv7.sh supervise_run.sh"}
THOR_CHAIN_PATTERNS=${THOR_CHAIN_PATTERNS:-"r10s3_wp10_chain.sh r10s3_hier_aux_chain.sh r10s3_e5_chain.sh"}   # the three chains pids 2897799 / 2897801 / 2897803 (cwd /home/nvidia/r8ns/wp10)
# ---- the arm's own tree, config and battery dir (MM ruling D8 / D8e; installed by thor_prep.sh from the kit's tarball, verified blob by blob) ------------------------------------------
case "$THOR_JOB" in
  r10bev) THOR_TREE_COMMIT=3201be5ce2566fd461209108a3fd2e31f9c90457;;   # = `export COMMIT=` of runs.d/nt-r10bev-s0.env at 2026-12-13 (the run's own launch commit); thor_prep.sh re-reads it and refuses on a change
  r10wps) THOR_TREE_COMMIT=36e701cab85228089498b9144ef71db712fdc3e2;;   # MM ruling D9: R10-WPS's launch commit (PASS_36e701cab852); = `export COMMIT=` of runs.d/nt-r10wps-s0.env.stopped_20261211
  *) THOR_TREE_COMMIT="";;
esac
THOR_RUNENV=$NTD/runs.d/$THOR_RUNNAME.env; [ "$THOR_JOB" = r10wps ] && THOR_RUNENV=$NTD/runs.d/$THOR_RUNNAME.env.stopped_20261211
THOR_OVERRIDE_REL=stack/ops/refcv8nt_eval_remap_thor.json  # both arms' G-EVAL.json overrides_file (at the launch commit)
THOR_BATT_BASE=$C/batt                                     # x2x3_env.sh's R8_BATTERY_CODE (A1X-C's read was built with it)
if [ -n "$THOR_TREE_COMMIT" ]; then
  THOR_TREE=$C/tree_r10_${THOR_JOB}_${THOR_TREE_COMMIT:0:12}; THOR_BATT=$C/batt_r10_${THOR_JOB}_${THOR_TREE_COMMIT:0:12}
else THOR_TREE=$C/tree; THOR_BATT=$THOR_BATT_BASE; fi        # a1xc: A1X-C's own read tree fb47a583 and battery dir, unchanged
THOR_MD5L=$THOR_X/thor_md5_$THOR_JOB.txt                   # written by thor_prep.sh (md5sum of THIS disk's files); a1xc / r10wps are cross-checked against a banked md5
unset REFCV6_REMAP_OVERRIDES REFCV7_REMAP_OVERRIDES REFCV6_KIT REFCV7_KIT REFCV6_REPO REFCV7_REPO           # r8_repoint sets them; an inherited one must never disagree or leak
if [ "$THOR_JOB" = a1xc ]; then
  CFG=$R/ckpt/config.json                                  # A1's BRIDGE config (x2x3_env.sh), the one A1X-C's pod read used
  THOR_CFG=$CFG
else
  THOR_A1_BRIDGE_CFG=$R/ckpt/config.json
  CFG=$THOR_RUN/config.json                                # the arm's OWN config (D8)
  THOR_CFG=$CFG
  export TANITAD_REPO=$THOR_TREE R8_LAUNCH_TREE=$THOR_TREE R8_BATTERY_CODE=$THOR_BATT
  export PYTHONPATH=$THOR_TREE/stack:$THOR_TREE/taniteval:$R/overlay_scipy                                    # overlay_scipy stays LAST
  R7CODE=$THOR_TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code
  R6IN=$THOR_TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/raw/inputs
  ROAD=$R6IN/road_plane_navhard_warmup_logs.json; SPEED=$R6IN/speed_limits_navtest.json.gz
fi
# EQ-A1XC control (thor_r10_eq.sh): A1X-C's EMA rolled under THIS arm's tree with A1's bridge config, SMOKE20 only; outputs under $THOR_ROOT/<arm>/eq_a1xc
THOR_EQ=${THOR_EQ:-0}
if [ "$THOR_EQ" = 1 ]; then
  CFG=${THOR_A1_BRIDGE_CFG:-$R/ckpt/config.json}; X23=$THOR_X/eq_a1xc
  export R8_BATTERY_CODE=$THOR_BATT_BASE                   # EQ keeps the base battery dir (the pod kit's R10_EQ_A1XC=1 rule)
fi
