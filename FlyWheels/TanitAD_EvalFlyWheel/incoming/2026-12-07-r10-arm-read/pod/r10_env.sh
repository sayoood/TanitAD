# r10_env.sh -- refcv10 S2 arm read constants on B_POD. SOURCE it with R10_ARM exported (r10bev | r10scr | r10wps).
# Sources A1's UNCHANGED x2x3_env.sh (the same file the A1X-C env sources), then defines the per-arm names. Nothing here writes anything but `mkdir -p $R10X`.
. /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh
case "${R10_ARM:-}" in
  r10bev) R10_TAG=rb; R10_ARMU=R10BEV;;
  r10scr) R10_TAG=rs; R10_ARMU=R10SCR;;
  r10wps) R10_TAG=rw; R10_ARMU=R10WPS;;
  *) echo "ZZREFUSE_bad_arm '${R10_ARM:-}' (R10_ARM must be exported: r10bev | r10scr | r10wps)"; return 9 2>/dev/null || exit 9;;
esac
R10RUN=$NTD/runs/nt-$R10_ARM-s0               # the arm's run dir on the pod: copied from Thor by thor/<arm>_items.tsv (md5-paired)
R10X=$NTD/r10read/$R10_ARM                    # everything this arm's read writes (a NEW dir; never x2x3, never x4c)
R10ACK=$NTD/AMENDMENT_ACK_R10READ_${R10_ARMU}.txt   # the arm's go file: the MM writes it with the PI's read go; no script of this kit ever writes it
A1_X23=$NTD/x2x3                              # A1's banked pod outputs (pod_k0.out): READ ONLY
A1XC_X4C=$NTD/x4c                             # A1X-C's read outputs (pod_a1xc_nt.out, navtest/xc/...): READ ONLY; the matched control
X23=$R10X                                     # the derived roll / score / navtest scripts write under $X23
R10_STEPS="15598 18717 21837 24956"
mkdir -p $R10X 2>/dev/null
# ---- MM RULING D8 (2026-12-10): the arm is read with ITS OWN code tree (its launch commit) and ITS OWN config.json -------------------------------------------------------
# x2x3_env.sh (sourced above, unchanged) points TANITAD_REPO / PYTHONPATH / R7CODE / R6IN at $C/tree (fb47a583, predates R10) and CFG at A1's BRIDGE config. Both are wrong
# for an R10 arm: no `_r10s.attach` in that tree, and the arm's heads ARE its inference selector (PREREG_R10SCR line 14). Every name x2x3_env.sh derived from them is re-derived here.
# Pinned launch commits (ONLY the MM pins one; an unpinned arm refuses in pod_r10_nt.sh with ZZREFUSE_no_arm_tree_commit):
case "$R10_ARM" in
  r10scr) R10_TREE_COMMIT=3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e;;
  r10wps) R10_TREE_COMMIT=36e701cab85228089498b9144ef71db712fdc3e2;;   # MM ruling D9 (2026-12-10, pre-data): R10-WPS's launch commit (PASS_36e701cab852)
  *) R10_TREE_COMMIT="";;                    # r10bev: none yet
esac
if [ -n "$R10_TREE_COMMIT" ]; then R10TREE=$C/tree_r10_${R10_ARM}_${R10_TREE_COMMIT:0:12}; else R10TREE=$C/tree_r10_${R10_ARM}_UNPINNED; fi   # UNPINNED never exists: a use fails loudly
export TANITAD_REPO=$R10TREE R8_LAUNCH_TREE=$R10TREE
export PYTHONPATH=$R10TREE/stack:$R10TREE/taniteval:$R/overlay_scipy                # overlay_scipy stays LAST
R7CODE=$R10TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code
R6IN=$R10TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/raw/inputs
ROAD=$R6IN/road_plane_navhard_warmup_logs.json; SPEED=$R6IN/speed_limits_navtest.json.gz     # x2x3_env.sh derived these from the OLD R6IN
# ---- MM RULING D8(e) (2026-12-10): the arm's model is built with the eval-time path override its own launch gate's G-EVAL used ----------------------------------------------------
# The bridge's r8_repoint.configure_env() FORCES REFCV7_REMAP_OVERRIDES = <R8_BATTERY_CODE>/refcv8_eval_remap_devbox.json (and REFCV7_KIT / REFCV7_REPO from R8_EVAL_KIT / R8_LAUNCH_TREE) and refuses a
# disagreeing REFCV6_*; so an arm read points R8_BATTERY_CODE at a PER-ARM copy of $C/batt whose json is a byte copy of the arm's recorded override (pod/r10_batt_install.sh). EQ-A1XC keeps $C/batt.
case "$R10_ARM" in
  r10scr) R10_OVERRIDE_REL=stack/ops/refcv8nt_eval_remap_thor.json;;       # R10-SCR's G-EVAL.json overrides_file (at the launch commit)
  r10wps) R10_OVERRIDE_REL=stack/ops/refcv8nt_eval_remap_thor.json;;       # R10-WPS's G-EVAL.json overrides_file (gate_36e701cab852_nt-r10wps-s0, MEASURED 2026-12-10)
  *) R10_OVERRIDE_REL="";;
esac
R10_BATT_BASE=$C/batt                                                      # x2x3_env.sh's R8_BATTERY_CODE (A1X-C's banked read was built with it)
if [ -n "$R10_TREE_COMMIT" ]; then R10_BATT=$C/batt_r10_${R10_ARM}_${R10_TREE_COMMIT:0:12}; else R10_BATT=$C/batt_r10_${R10_ARM}_UNPINNED; fi   # UNPINNED never exists
unset REFCV6_REMAP_OVERRIDES REFCV7_REMAP_OVERRIDES REFCV6_KIT REFCV7_KIT REFCV6_REPO REFCV7_REPO         # r8_repoint sets them; an inherited one must never disagree or leak
if [ "${R10_EQ_A1XC:-}" = 1 ]; then export R8_BATTERY_CODE=$R10_BATT_BASE; else export R8_BATTERY_CODE=$R10_BATT; fi
A1_BRIDGE_CFG=$CFG                                                                  # A1's bridge config (x2x3_env.sh): used ONLY by the EQ-A1XC control
if [ "${R10_EQ_A1XC:-}" = 1 ]; then
  # D8(d) equivalence control: A1X-C's EMA rolled under THIS arm's tree with A1's bridge config. Outputs under $R10X/eq_a1xc; never the arm's read dirs.
  CFG=$A1_BRIDGE_CFG; X23=$R10X/eq_a1xc; mkdir -p $X23 2>/dev/null
else
  CFG=$R10RUN/config.json                                                           # the arm's OWN config (run dir, md5-paired with Thor by mk_r10_md5.sh)
fi
