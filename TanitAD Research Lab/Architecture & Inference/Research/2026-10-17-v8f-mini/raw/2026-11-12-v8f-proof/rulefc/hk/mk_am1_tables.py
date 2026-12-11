"""mk_am1_tables.py -- card ADD154 amendment 1 section 2: KHO_TABLE, KM1_TABLE and HB_TABLE from HEAD_TABLE.npz and HELDOUT.json (dev box, numpy only).
  python -I -B mk_am1_tables.py --head HEAD_TABLE.npz --heldout HELDOUT.json --out DIR      -> prints one line "TABLES <kho sha> <km1 sha> <hb sha>"
All three keep the head table's rows and support (NaN where the head table is NaN)."""
import argparse
import hashlib
import json
import os

import numpy as np


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def tables(head, K_HO, B):
    ci, fr, est = head["clip_index"], head["frame"], np.asarray(head["est"], np.float64)
    fin = np.isfinite(est)
    out = {"KHO": np.where(fin, float(K_HO), np.nan), "KM1": np.where(fin, -1.0, np.nan), "HB": np.where(fin, est - float(B), np.nan)}
    return {k: {"clip_index": ci.copy(), "frame": fr.copy(), "est": v} for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    h = json.load(open(a.heldout, encoding="utf-8"))
    if h.get("controls_all_pass") is not True:
        raise SystemExit("REFUSED: HELDOUT.json controls did not all pass")
    c = h["constants"]
    with np.load(a.head, allow_pickle=False) as z:
        head = {k: z[k] for k in ("clip_index", "frame", "est")}
    os.makedirs(a.out, exist_ok=True)
    shas = {}
    for k, t in tables(head, c["K_HO"], c["B"]).items():
        p = os.path.join(a.out, "%s_TABLE.npz" % k)
        with open(p, "wb") as fh:
            np.savez(fh, **t)
        shas[k] = sha(p)
    json.dump({"card": "PREREG_V8F_PROOF_ADD154_AM1", "K_HO": c["K_HO"], "L_HO": c["L_HO"], "B": c["B"], "head_table_sha256": sha(a.head), "tables": shas},
              open(os.path.join(a.out, "AM1_TABLES.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    print("TABLES", shas["KHO"], shas["KM1"], shas["HB"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
