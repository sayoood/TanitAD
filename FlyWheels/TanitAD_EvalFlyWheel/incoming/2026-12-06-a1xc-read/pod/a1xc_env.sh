# a1xc_env.sh -- A1X-C read constants on B_POD. SOURCE it. Sources A1's UNCHANGED x2x3_env.sh, then overrides exactly three names.
. /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh
A1_X23=$NTD/x2x3                              # A1's banked pod outputs: READ ONLY (pod_k0.out, the STOP sample re-score, A1's sample CSVs)
A1XRUN=$NTD/runs/nt-a1x-cont-s0               # A1X-C checkpoints, copied from Thor by thor/a1xc_items.tsv (md5-paired)
X4C=$NTD/x4c                                  # everything the A1X-C read writes (a NEW dir; never x2x3)
X23=$X4C                                      # the derived roll / score / navtest scripts write under $X23
KINDS=${KINDS:-"ema raw"}
A1X_STEPS="15598 18717 21837 24956"
mkdir -p $X4C 2>/dev/null
