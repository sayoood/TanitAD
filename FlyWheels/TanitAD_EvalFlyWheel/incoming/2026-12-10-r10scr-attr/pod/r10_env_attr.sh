# r10_env_attr.sh -- the R10-SCR ATTRIBUTION read's constants on B_POD. SOURCE it (it exports R10_ARM=r10scr itself). Hand-written, like pod/r10_env.sh.
# The attribution read is the R10-SCR arm read with EXACTLY two differences: tag `ra` (run dir $NTD/r10read/r10scr_attr) and TANITAD_R10_EVAL_RANK=blended exported here.
# Everything else is the arm read's own env (sourced unchanged from r10_env.sh): the checkpoint / config / md5 list of nt-r10scr-s0, the per-arm battery dir (D8(e)), A1's backend.
# The code tree is the arm tree PLUS one patched file, installed as its own tree by r10_attr_tree_install.sh: tree_r10_r10scr_3ef9b2a93ecb_attr.
export R10_ARM=r10scr
. /workspace/r8ns/x2x3kit/r10/r10_env.sh                    # the arm read's env, unchanged (also sources A1's x2x3_env.sh)
R10_ATTR=1
R10_TAG=ra                                                   # the attribution read's score tag (scores r8nt_ra_R8_LEGAL / _s1)
R10_ARMU=R10SCR_ATTR                                         # marker / ack name suffix
R10ACK=$NTD/AMENDMENT_ACK_R10READ_R10SCR_ATTR.txt            # its OWN go file: the MM writes it with the PI's go for this read; no script of this kit writes it
R10_ARM_TREE=$R10TREE                                        # the arm's own tree (read-only here; the patched tree is built from it)
R10TREE=${R10TREE}_attr                                      # tree_r10_r10scr_3ef9b2a93ecb_attr
R10_ATTR_PATCH_FILE=stack/tanitad/refs/refcv10_scorer.py     # the ONE patched file
R10_ATTR_PATCH_BLOB=426dfd7e45e2fd8bb57e4266281d47256997920c # git blob of the patched file (== stack/tanitad/refs/refcv10_scorer.py of the deliverable)
R10_ATTR_PATCH_SHA256=404c34570fa21e0446b5aa0151bb463498da56cffa348262a25bcf7983f47a2d
R10_ATTR_TREE_ID=${R10_TREE_COMMIT}_attr_${R10_ATTR_PATCH_BLOB:0:8}   # what EQ_A1XC.json's tree_commit must say: the arm commit plus the patch blob
R10X_BASE=$R10X; R10X=$NTD/r10read/r10scr_attr              # everything this read writes (a NEW dir; never r10read/r10scr, x2x3 or x4c)
export TANITAD_REPO=$R10TREE R8_LAUNCH_TREE=$R10TREE
export PYTHONPATH=$R10TREE/stack:$R10TREE/taniteval:$R/overlay_scipy                # overlay_scipy stays LAST
R7CODE=$R10TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code
R6IN=$R10TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/raw/inputs
ROAD=$R6IN/road_plane_navhard_warmup_logs.json; SPEED=$R6IN/speed_limits_navtest.json.gz
if [ "${R10_EQ_A1XC:-}" = 1 ]; then X23=$R10X/eq_a1xc; else X23=$R10X; fi
mkdir -p $X23 2>/dev/null
# the ONE lever difference: A1X-C's rank key at eval. Exported in EVERY mode of this env (also the EQ control: A1X-C has no heads, so the override is the identity and the plans must not move).
export TANITAD_R10_EVAL_RANK=blended
