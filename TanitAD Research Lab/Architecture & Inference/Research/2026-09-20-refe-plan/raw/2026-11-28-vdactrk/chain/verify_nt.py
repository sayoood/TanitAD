#!/usr/bin/env python3
"""Verify the assembled navtest dump with vdt_read.py's own loader: keys, shapes, finiteness, unique tokens. usage: verify_nt.py <pkg raw dir holding vdt_read.py> <nt.npz> <out.json> [N]"""
import json
import sys

import numpy as np

raw, path, out = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 12146
sys.path.insert(0, raw)
import vdt_read as R  # noqa: E402

d = R.load_dump(path)
need = {"token", "s_plan", "k_ship", "dk_HT_s0", "dk_HT_s1", "dk_HT_SHUF"}
rep = {"keys": sorted(d), "missing_keys": sorted(need - set(d)), "extra_keys": sorted(set(d) - need)}
ok = not rep["missing_keys"]
if ok:
    n = len(d["token"])
    rep["n"] = n
    rep["tokens_unique"] = len(set(map(str, d["token"]))) == n
    rep["shapes_ok"] = d["s_plan"].shape == (n, 64, 6) and d["k_ship"].shape == (n,) and all(d[k].shape == (n, 64) for k in need if k.startswith("dk_"))
    rep["finite"] = all(bool(np.isfinite(d[k]).all()) for k in need if k not in ("token", "k_ship"))
    rep["n_expected"] = N
    ok = rep["tokens_unique"] and rep["shapes_ok"] and rep["finite"] and n == N
rep["PASS"] = bool(ok)
json.dump(rep, open(out, "w"), indent=1)
print("ZZNTVERIFY", "PASS" if ok else "FAIL", {k: v for k, v in rep.items() if k != "keys"})
sys.exit(0 if ok else 1)
