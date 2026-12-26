"""MM diagnostic: is test_fit_all_controls' failure the fit code or an underpowered synthetic regime? Same rows recipe, z width 512 vs 32."""
import sys
T = "C:/Users/Admin/v1kit_work/tree"
sys.path[:0] = [f"{T}/stack", f"{T}/stack/scripts", f"{T}/stack/ops/r9e3_read", f"{T}/taniteval", T]
import numpy as np
import tanitad
assert tanitad.__file__.replace("\\", "/").startswith(T), tanitad.__file__
import tests.test_r9_pr_v1 as TT

V = TT.V
r8 = TT._r8()
F = r8.F
F.MLP_MAX_EP, F.MLP_WD = int(sys.argv[1]), (1e-2,)
for zdim in (512, 32):
    rows = TT._rows_dict(shift=False)
    rows["tr_Z"], rows["ev_Z"] = rows["tr_Z"][:, :zdim], rows["ev_Z"][:, :zdim]
    res = V.fit_all(rows, F, do_train_cv=True)
    r2 = res["r2"]
    print(zdim, {a: round(float(np.mean(r2[a]["eval"])), 3) for a in ("TS-D", "TS-S", "K-DER", "CF-D")},
          "TS-D train_cv", round(float(np.mean(r2["TS-D"]["train_cv_heldout"])), 3), "train_fit", round(float(np.mean(r2["TS-D"]["train_fit"])), 3), flush=True)
