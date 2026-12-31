# r10_env_selfix.sh -- the R10-SCR-SELFIX read's constants on B_POD. SOURCE it with SELFIX_ARM exported (sv | sp); it exports R10_ARM=r10scr itself. Hand-written, like pod/r10_env_attr.sh.
# The selector-fix read is the R10-SCR attribution read with EXACTLY these differences: the arm's tag (`sv` = G, `sp` = P), its run dir $NTD/r10read/r10scr_selfix_<arm>, the patched tree
# tree_r10_r10scr_3ef9b2a93ecb_selfix (the arm tree PLUS the one new refcv10_scorer.py) and TANITAD_R10_EVAL_RANK=<veto|ep_geom> exported here.
# Everything else is the arm read's own env (sourced unchanged from r10_env.sh): the checkpoint / config / md5 list of nt-r10scr-s0, the per-arm battery dir (D8(e)), A1's backend.
export R10_ARM=r10scr
case "${SELFIX_ARM:-}" in
  sv) SELFIX_MODE=veto;;
  sp) SELFIX_MODE=ep_geom;;
  *) echo "ZZREFUSE_no_selfix_arm SELFIX_ARM='${SELFIX_ARM:-}' (export sv or sp before sourcing r10_env_selfix.sh)"; exit 9;;
esac
. /workspace/r8ns/x2x3kit/r10/r10_env.sh                    # the arm read's env, unchanged (also sources A1's x2x3_env.sh)
R10_SELFIX=1
R10_TAG=$SELFIX_ARM                                          # the arm's score tag (scores r8nt_sv_R8_LEGAL / _s1, r8nt_sp_...)
R10_ARMU=R10SCR_SELFIX_$(echo "$SELFIX_ARM" | tr a-z A-Z)    # marker / ack name suffix
R10ACK=$NTD/AMENDMENT_ACK_R10READ_R10SCR_SELFIX.txt          # its OWN go file (both arms): the MM writes it with the PI's go words for THIS read; no script of this kit writes it
R10_ARM_TREE=$R10TREE                                        # the arm's own tree (read-only here; the patched tree is built from it)
R10TREE=${R10TREE}_selfix                                    # tree_r10_r10scr_3ef9b2a93ecb_selfix (ONE tree for both arms: the mode is the env var)
R10_SELFIX_PATCH_FILE=stack/tanitad/refs/refcv10_scorer.py   # the ONE patched file
R10_SELFIX_PATCH_BLOB=3417666aa398082493ea239bcc86bbc196ce2875   # git blob of the patched file (== payload/refcv10_scorer.py == the deliverable's stack/tanitad/refs/refcv10_scorer.py)
R10_SELFIX_PATCH_SHA256=6e880217a4ccac5297ab8241f8506f9378e42f36cb9e17e8328656d6c269144d
R10_SELFIX_TREE_ID=${R10_TREE_COMMIT}_selfix_${R10_SELFIX_PATCH_BLOB:0:8}   # what EQ_A1XC.json's tree_commit must say: the arm commit plus the patch blob
R10_SELFIX_EP_FLOOR_M=5.0                                    # == refcv10_scorer.EP_GEOM_FLOOR_M (a test pins it); the pod quote must equal it (ZZREFUSE_progress_threshold)
R10_NAVSIM_SRC_ROOTS=${R10_NAVSIM_SRC_ROOTS:-$NX:$NT/nsexp}  # where the pod's navsim source lives (MM question: the real path is not known to the kit; `import navsim` is tried too)
R10X_BASE=$R10X; R10X=$NTD/r10read/r10scr_selfix_$SELFIX_ARM  # everything this read writes (a NEW dir per arm; never r10read/r10scr, r10scr_attr, x2x3 or x4c)
export TANITAD_REPO=$R10TREE R8_LAUNCH_TREE=$R10TREE
export PYTHONPATH=$R10TREE/stack:$R10TREE/taniteval:$R/overlay_scipy                # overlay_scipy stays LAST
R7CODE=$R10TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code
R6IN=$R10TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/raw/inputs
ROAD=$R6IN/road_plane_navhard_warmup_logs.json; SPEED=$R6IN/speed_limits_navtest.json.gz
if [ "${R10_EQ_A1XC:-}" = 1 ]; then X23=$R10X/eq_a1xc; else X23=$R10X; fi
mkdir -p $X23 2>/dev/null
# the ONE lever difference: the rank key at eval. Exported in EVERY mode of this env (also the EQ control: A1X-C has no heads, so the override is the identity and the plans must not move).
export TANITAD_R10_EVAL_RANK=$SELFIX_MODE
