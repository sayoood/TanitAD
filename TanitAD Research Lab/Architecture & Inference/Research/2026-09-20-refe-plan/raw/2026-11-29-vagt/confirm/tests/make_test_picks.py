#!/usr/bin/env python3
"""Test pick sets (C1's own picks as the "arm").  usage: make_test_picks.py OUTDIR
  picks_c1.npz    VA = VA_r = C1's k_ship on all 12,146 tokens
  picks_perm.npz  the same, except VA picks on the PERM_TOKENS tokens (the 50 tokens of the SMOKE=50 subset (sha1 rule of p5c_read_prep.subset_tokens))
                  take a fixed permutation: pick -> (pick + 7) % 64 ; VA_r keeps C1's pick.  Returns the permuted tokens in perm_tokens.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "E:/Projects/TanitAD-artifacts/vagt/read")
import vagt_check_run as V  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
z = np.load(V.NT_PROPOSALS, allow_pickle=False)
tok, bp = z["token"].astype(str), z["pick"].astype(int)
np.savez(out / "picks_c1.npz", tokens=tok, VA=bp, VA_r=bp, C1=bp)
rows = {}
for f in V.NT_TABLES:
    for ln in open(f, encoding="utf-8"):
        if ln.strip():
            r = json.loads(ln)
            rows[r["token"]] = r
import hashlib
va = bp.copy()
SEED = 20261113                                   # p5c_read_prep convert's --subset-seed default: the SMOKE=50 subset
smoke = sorted(sorted(tok), key=lambda t: hashlib.sha1(f"{SEED}:{t}".encode()).hexdigest())[:50]
sel = [i for i, t in enumerate(tok) if t in set(smoke)]
sel = np.array(sel)
va[sel] = (bp[sel] + 7) % 64
np.savez(out / "picks_perm.npz", tokens=tok, VA=va, VA_r=bp, C1=bp)
json.dump({"tokens": [tok[i] for i in sel], "idx": sel.tolist()}, open(out / "perm_tokens.json", "w"))
print("perm tokens", len(sel), "n_VA_differs", int((va != bp).sum()))
