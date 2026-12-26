#!/usr/bin/env python3
"""dry_synth_dump.py -- DRY ONLY. Writes per-log dumps in vdt_dump.py's schema from the B6 forward (real logits / pick / props8) with SYNTHETIC head fields
(seeded random smooth sdf [n,40,32] and logits), so the assemble -> calibrate -> IoU glue can be exercised on the real tracker parts and HC40 labels with NO head and NO GPU.
The numbers it produces mean NOTHING (the fields are noise); only shapes, token coverage, glue and run time are validated.  Never run against F:/vdactrk_run."""
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
out = sys.argv[1]
assert "hc40hook" in out.replace("\\", "/") and "dry" in out, "dry output only"
os.makedirs(out, exist_ok=True)
sys.path.insert(0, "E:/Projects/TanitAD-artifacts/vdactrk/build/b6")
import b6_lib as B  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("vd", os.environ["VDT_DUMP"])
VD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(VD)
z = np.load("F:/vdactrk_hc40_c1/hc40_dump.npz", allow_pickle=False)
rng = np.random.RandomState(7)
lg = np.array([str(x) for x in z["log"]])
for log in B.read_hc40():
    m = np.where(lg == log)[0]
    toks = z["token"][m]
    arrs = {"log": np.array(log), "split": np.array("hc40"), "token": toks, "props8": z["props8"][m], "logits": z["s_plan"][m], "pick": z["k_ship"][m], "cmd": z["cmd"][m], "ego": z["ego"][m]}
    for n in ("s0", "s1", "shuf"):
        arrs[f"sdf__{n}"] = (rng.randn(len(m), 40, 32) * 3 + 2).astype(np.float32)
        arrs[f"logit__{n}"] = rng.randn(len(m), 40, 32).astype(np.float32)
    VD.save_npz_det(os.path.join(out, f"{log}.npz"), **arrs)
print("synthetic dumps", len(os.listdir(out)))
