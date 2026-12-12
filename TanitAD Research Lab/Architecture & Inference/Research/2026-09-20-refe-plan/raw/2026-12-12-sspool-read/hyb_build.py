"""MM DIAGNOSTIC (2026-12-11, descriptive, NOT a decision, not pre-registered): is the SSPOOL fine-tune's OOF loss an EP-head effect?
Build hybrid OOF logit sets from the SS_S0RED s0 arm: every trained step's logits with ONE channel put back to the step-0 (C1) model's logits.
Channel order from safehead_data.agg32: 0 NC, 1 DAC, 2 EP, 3 TTC, 4 C, 5 DDC (DDC does not enter the aggregate).
Then the chain's own l2_cv.py scores each set (same judge index, same estimator), so the numbers are on the cv_select table's footing."""
import json, shutil, sys
from pathlib import Path
import numpy as np

SRC = Path(sys.argv[1])            # /workspace/refe/run_ssp/oof_ss_s0red
OUT = Path(sys.argv[2])            # /workspace/refe/mmpeek
ARM = sys.argv[3] if len(sys.argv) > 3 else "s0"
SETS = {"keepC1_ep": [2], "keepC1_ttc": [3], "keepC1_nc_dac": [0, 1], "keepC1_all_but_ep": [0, 1, 3, 4]}
base = np.load(SRC / f"oof_{ARM}_step00000.npy")
for name, chans in SETS.items():
    d = OUT / f"hyb_{ARM}_{name}"
    d.mkdir(parents=True, exist_ok=False)
    shutil.copy2(SRC / "oof_meta.json", d / "oof_meta.json")
    np.save(d / f"oof_{ARM}_step00000.npy", base)
    for s in (250, 500, 1000, 2000):
        L = np.array(np.load(SRC / f"oof_{ARM}_step{s:05d}.npy"), dtype=np.float32, copy=True)
        L[..., chans] = base[..., chans]
        np.save(d / f"oof_{ARM}_step{s:05d}.npy", L)
    print("ZZHYB built", d, chans, flush=True)
print("ZZHYB_BUILD_END")
