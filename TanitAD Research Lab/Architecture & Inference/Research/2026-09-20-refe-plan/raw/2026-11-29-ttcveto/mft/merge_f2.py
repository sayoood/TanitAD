"""MM 2026-11-29 gate F2: merge the MF-T dump parts (mft/full) into the landed dump parts (ttcveto/full) -> mft/merged.
Asserts per part: identical token order, and the F2 run's c and d0 fields equal the landed c and d0 EXACTLY (control 6: the F2 dump is the
same computation on the same proposals; only the map term differs in d0m / a0m). Also checks MF-T monotonicity: d0m <= d0 and a0m <= a0."""
import glob, json, os
import numpy as np

L = "E:/Projects/TanitAD-artifacts/ttcveto/full/"
F = "E:/Projects/TanitAD-artifacts/ttcveto/mft/full/"
O = "E:/Projects/TanitAD-artifacts/ttcveto/mft/merged/"
os.makedirs(O, exist_ok=True)
rep = {"parts": 0, "tokens": 0, "c_equal": True, "d0_equal": True, "d0m_le_d0": True, "a0m_le_a0": True}
for f in sorted(glob.glob(L + "ttc_*of*_part*.npz")):
    if f.endswith(".tmp.npz"):
        continue
    nm = os.path.basename(f)
    a = np.load(f, allow_pickle=True); b = np.load(F + nm, allow_pickle=True)
    assert list(a["token"]) == list(b["token"]), nm
    for m in ("nc", "ttc"):
        rep["c_equal"] &= bool((a[m + "_c"] == b[m + "_c"]).all())
        rep["d0_equal"] &= bool((a[m + "_d0"] == b[m + "_d0"]).all())
        rep["d0m_le_d0"] &= bool((b[m + "_d0m"] <= a[m + "_d0"] + 1e-12).all())
        rep["a0m_le_a0"] &= bool((b[m + "_a0m"] <= a[m + "_a0"] + 1e-12).all())
    out = {k: a[k] for k in a.files}
    for v in ("d0m", "a0m"):
        for pre in ("nc_", "ft_", "ttc_", "tf_"):
            out[pre + v] = b[pre + v]
    np.savez(O + nm, **out)
    rep["parts"] += 1; rep["tokens"] += len(a["token"])
rep["PASS"] = bool(rep["tokens"] == 12146 and rep["c_equal"] and rep["d0_equal"] and rep["d0m_le_d0"] and rep["a0m_le_a0"])
json.dump(rep, open("E:/Projects/TanitAD-artifacts/ttcveto/mft/MERGE_F2.json", "w"), indent=1)
print(json.dumps(rep))
