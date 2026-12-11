#!/usr/bin/env python3
"""Test pick sets in the exact format `vdt_read.py read` writes (vdt_picks.npz: token, k_ship, VT, VT_r, ...).  usage: make_test_vdt_picks.py OUTDIR
  vdt_picks_identity.npz  VT = VT_r = C1's own pick on all 12,146 tokens  (identity arm: every family delta must be exactly 0, CI [0, 0]; CTRL-T must match)
  vdt_picks_perm.npz      the same, except VT on the 50 SMOKE=50 tokens (sha1 rule of p5c_read_prep.subset_tokens, seed 20261113) -> (pick + 7) % 64
                          (deliberate-regression arm: deltas must move; against the table at the ORIGINAL picks CTRL-T must FAIL); VT_r keeps C1's pick."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "E:/Projects/TanitAD-artifacts/vagt/read")
import vagt_check_run as V  # noqa: E402


def smoke_tokens(tok, n=50, seed=20261113):
    return sorted(sorted(tok), key=lambda t: hashlib.sha1(f"{seed}:{t}".encode()).hexdigest())[:n]


def make(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(V.NT_PROPOSALS, allow_pickle=False)
    tok, bp = z["token"].astype(str), z["pick"].astype(int)
    np.savez(out / "vdt_picks_identity.npz", token=tok, k_ship=bp, VT=bp, VT_r=bp)
    sm = set(smoke_tokens(tok))
    sel = np.array([i for i, t in enumerate(tok) if t in sm])
    vt = bp.copy()
    vt[sel] = (bp[sel] + 7) % 64
    np.savez(out / "vdt_picks_perm.npz", token=tok, k_ship=bp, VT=vt, VT_r=bp)
    json.dump({"tokens": [tok[i] for i in sel], "idx": sel.tolist()}, open(out / "perm_tokens.json", "w"))
    return int((vt != bp).sum())


if __name__ == "__main__":
    print("n_VT_differs", make(sys.argv[1]))
