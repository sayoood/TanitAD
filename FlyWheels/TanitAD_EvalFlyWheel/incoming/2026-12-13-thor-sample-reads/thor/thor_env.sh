# thor_env.sh (kit2) -- constants of the TWO Thor navtrain-SAMPLE reads: X-TAC (xtac) and SCR-REWEIGHT stage A (scrrw). SOURCE it with THOR_JOB exported: xtac | scrrw.
# Hand-written, the twin of the first kit's thor_env.sh (same variable NAMES, so the UNCHANGED thor_common.sh / thor_queue.sh / thor_prep.sh source it as they are). It sources A1's UNCHANGED
# Thor env (x2x3/x2x3_env.sh, a byte copy). Nothing here writes anything (DRY writes nothing at all).  NEVER navtest: both jobs read only the registered navtrain sample ($SAMPLE, 2,089 tokens, 30 logs).
THOR_KIT=${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit2}
. $THOR_KIT/x2x3/x2x3_env.sh
THOR_ROOT=$NTD/thor_read
case "${THOR_JOB:-}" in
  xtac)  THOR_JOBU=XTAC;;
  scrrw) THOR_JOBU=SCRRW;;
  *) echo "ZZREFUSE_bad_job '${THOR_JOB:-}' (THOR_JOB must be exported: xtac | scrrw)"; return 9 2>/dev/null || exit 9;;
esac
THOR_X=$THOR_ROOT/$THOR_JOB                                # this job's output dir (a NEW dir: thor_read/xtac or thor_read/scrrw; never x2x3, never the first kit's a1xc / r10bev / r10wps)
X23=$THOR_X
# ---- the GO FILES: the MM writes them with the PI's words. NO script of this kit writes any of them (the runners only test `[ -s <file> ]`) ----------------------------------------------
THOR_ACK_XTAC=$NTD/AMENDMENT_ACK_THOR_XTAC.txt            # X-TAC: the PI's acceptance of the backend amendment (replaces the pod-era GO_XTAC.txt)
THOR_ACK_SCRRW=$NTD/GO_SCRRW.txt                           # SCR-REWEIGHT stage A: the card's own go file (the amendment is read with it)
case "$THOR_JOB" in xtac) THOR_ACK=$THOR_ACK_XTAC;; scrrw) THOR_ACK=$THOR_ACK_SCRRW;; esac
# ---- queue / refusal constants (thor_queue.sh, thor_run_queue2.sh) ------------------------------------------------------------------------------------------------------------------
THOR_TRAINER_PATTERNS=${THOR_TRAINER_PATTERNS:-"refc_v3_train.py v8f_mini_train.py refcv8_train.py sup_refcv7.sh supervise_run.sh"}
THOR_CHAIN_PATTERNS=${THOR_CHAIN_PATTERNS:-"r10s3_wp10_chain.sh r10s3_hier_aux_chain.sh r10s3_e5_chain.sh"}
THOR_QUEUE1_PATTERNS=${THOR_QUEUE1_PATTERNS:-"thor_start_reads.sh thor_run_queue.sh thor_a1xc_nt.sh thor_r10_nt.sh thor_r10_eq.sh thor_navtest_read.sh"}   # the FIRST queue, its armed starter (MM 2026-12-13) and each of its steps (they also run alone)
# ---- pins (every one from a sealed card or a banked record; none is new) ---------------------------------------------------------------------------------------------------------
A1_MD5_PIN=0dcb5056cde01233cb43185d52cb0118                # A1 ckpt_ema_12478.pt (PREREG_XTAC sec. 2; xtac_chain.sh A1_MD5)
if [ "$THOR_JOB" = scrrw ]; then
  THOR_RUNNAME=nt-r10scr-s0; THOR_STEP=21837; THOR_RUN=$NTD/runs/$THOR_RUNNAME
  THOR_TREE_COMMIT=3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e  # = `export COMMIT=` of runs.d/nt-r10scr-s0.env (MEASURED on Thor 2026-12-13); thor_prep.sh tp_pin re-reads it and refuses on a change
  THOR_RUNENV=$NTD/runs.d/$THOR_RUNNAME.env
  R10_MD5_PIN=d82a1befde0d9ffe67092ed1aaefc850             # ckpt_ema_21837.pt (PREREG_SCR_REWEIGHT sec. 2)
  R10_ATTR_PATCH_FILE=stack/tanitad/refs/refcv10_scorer.py  # the ONE patched file of the attribution tree
  R10_ATTR_PATCH_BLOB=426dfd7e45e2fd8bb57e4266281d47256997920c
  R10_ATTR_PATCH_SHA256=404c34570fa21e0446b5aa0151bb463498da56cffa348262a25bcf7983f47a2d
  THOR_OVERRIDE_REL=stack/ops/refcv8nt_eval_remap_thor.json  # R10-SCR's G-EVAL.json overrides_file (the first kit's value for r10scr: pod r10_env.sh)
  THOR_BATT_BASE=$C/batt
  THOR_TREE=$C/tree_r10_r10scr_${THOR_TREE_COMMIT:0:12}_attr # the pod's name for the attribution tree (the arm tree plus ONE patched file), rebuilt here by thor_prep.sh tp_tree from the kit tarball
  THOR_BATT=$C/batt_r10_r10scr_${THOR_TREE_COMMIT:0:12}
  THOR_MD5L=$THOR_X/thor_md5_scrrw.txt
  R10RUN=$THOR_RUN; R10TREE=$THOR_TREE; THOR_ATTR_REC=$THOR_X/attr_records
  unset REFCV6_REMAP_OVERRIDES REFCV7_REMAP_OVERRIDES REFCV6_KIT REFCV7_KIT REFCV6_REPO REFCV7_REPO
  CFG=$THOR_RUN/config.json                                 # the arm's OWN config (D8)
  THOR_CFG=$CFG
  export TANITAD_REPO=$THOR_TREE R8_LAUNCH_TREE=$THOR_TREE R8_BATTERY_CODE=$THOR_BATT
  export PYTHONPATH=$THOR_TREE/stack:$THOR_TREE/taniteval:$R/overlay_scipy                       # overlay_scipy stays LAST
  R7CODE=$THOR_TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code
  R6IN=$THOR_TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/raw/inputs
  ROAD=$R6IN/road_plane_navhard_warmup_logs.json; SPEED=$R6IN/speed_limits_navtest.json.gz
  export TANITAD_R10_EVAL_RANK=blended                      # the ONE lever of the attribution env: A1X-C's rank key at eval (pod r10_env_attr.sh)
  REFE_SRC_THOR=$NTD/r10_code                               # the REFe subset on Thor (navsim_pdm_targets.py, navsim_dac.py); the pod's refe/ dir had a vendored navsim_pdm/ that Thor's real nuplan-devkit makes unnecessary
  REFE_BLOB_PDM_TARGETS=f778e56e7220754cddf15176c356914d6753b339   # git blob of refe/navsim_pdm_targets.py (the repo copy)
fi
