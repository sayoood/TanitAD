"""MM 2026-12-15: the OFF-forward digest of the tiny refcv8 rig on the UNMODIFIED tree (TIP), on this machine. argv: <TIP stack dir> <dir holding _r10rl_digest.py>."""
import platform
import sys

stack, dig = sys.argv[1], sys.argv[2]
for p in (dig, stack + "/tests", stack + "/scripts", stack):
    sys.path.insert(0, p)
import torch  # noqa: E402

import _r10rl_digest as D  # noqa: E402
import _refcv8_rig as R  # noqa: E402

for rep in range(2):
    cfg, m, bt, out = D.rig_forward(R, R.trainer())
    print("GOLDEN", platform.machine(), torch.__version__, D.digest(out), len(m.state_dict()), sum(p.numel() for p in m.parameters()), "rep", rep)
