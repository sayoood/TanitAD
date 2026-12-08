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
