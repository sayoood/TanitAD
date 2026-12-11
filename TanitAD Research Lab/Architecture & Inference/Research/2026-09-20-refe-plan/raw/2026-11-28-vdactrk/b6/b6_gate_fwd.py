#!/usr/bin/env python3
"""b6_gate_fwd.py -- G-FWD comparer (CPU): the metadata route's C1 forward on 20 navtest tokens (b6_forward.py navtest20 -> gfwd/navtest20.npz) vs the banked navtest seam
(E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz: proposals [N,64,8,3], logits [N,64,6], pick) -- bit for bit.
A SECOND reference, read-only, the DB route's own C1 dump F:/safehead_cache/navtest/<log>.npz (props8, logits, pick, ego, cmd), is compared too when present (same code path as the seam).
Comparator self-test (deliberate regression): the same comparison with the candidate's rows rolled by one token and with one logit perturbed by 1 ulp must FAIL.
PASS = proposals, logits and pick bit-identical on all 20 tokens AND both self-test arms fail.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b6_lib as B  # noqa: E402


def cmp(tok, p8, lg, pick, ref_tok, ref_p8, ref_lg, ref_pick):
    ix = {t: i for i, t in enumerate(ref_tok)}
    miss = [t for t in tok if t not in ix]
    if miss:
        return {"missing_in_ref": miss}
    r = [ix[t] for t in tok]
    return {"n": len(tok), "props8_equal": int(sum(np.array_equal(p8[i], ref_p8[j]) for i, j in enumerate(r))),
            "logits_equal": int(sum(np.array_equal(lg[i], ref_lg[j]) for i, j in enumerate(r))),
            "pick_equal": int(sum(int(pick[i]) == int(ref_pick[j]) for i, j in enumerate(r))),
            "max_abs_props8": float(max(np.abs(p8[i].astype(np.float64) - ref_p8[j].astype(np.float64)).max() for i, j in enumerate(r))),
            "max_abs_logits": float(max(np.abs(lg[i].astype(np.float64) - ref_lg[j].astype(np.float64)).max() for i, j in enumerate(r)))}


def full(c):
    return "missing_in_ref" not in c and c["props8_equal"] == c["n"] and c["logits_equal"] == c["n"] and c["pick_equal"] == c["n"]


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else f"{B.OUT}/gfwd"
    z = np.load(f"{d}/navtest20.npz", allow_pickle=False)
    tok = [str(t) for t in z["token"]]
    ref = np.load(B.SEAM_PROPS, allow_pickle=False)
    rtok = [str(t) for t in ref["token"]]
    seam = cmp(tok, z["props8"], z["logits"], z["pick"], rtok, ref["proposals"], ref["logits"], ref["pick"])
    # second reference: the DB-route safehead dump of the same tokens (F:/safehead_cache/navtest/<log>.npz)
    exp_logs = {}
    import gzip
    E = json.load(gzip.open(B.EXPORT_NT, "rt", encoding="utf-8"))["tokens"]
    sh = {"n": 0, "props8_equal": 0, "logits_equal": 0, "pick_equal": 0, "ego_equal": 0, "cmd_equal": 0, "absent": 0}
    for i, t in enumerate(tok):
        lg = E[t]["log_name"]
        p = f"F:/safehead_cache/navtest/{lg}.npz"
        if not os.path.exists(p):
            sh["absent"] += 1
            continue
        zz = np.load(p, allow_pickle=False)
        names = [str(x) for x in zz["token"]]
        if t not in names:
            sh["absent"] += 1
            continue
        j = names.index(t)
        sh["n"] += 1
        sh["props8_equal"] += int(np.array_equal(z["props8"][i], zz["props8"][j]))
        sh["logits_equal"] += int(np.array_equal(z["logits"][i], zz["logits"][j]))
        sh["pick_equal"] += int(int(z["pick"][i]) == int(zz["pick"][j]))
        sh["ego_equal"] += int(np.array_equal(z["ego"][i], zz["ego"][j]))
        sh["cmd_equal"] += int(np.array_equal(z["cmd"][i], zz["cmd"][j]))
    roll = cmp(tok, np.roll(z["props8"], 1, axis=0), np.roll(z["logits"], 1, axis=0), np.roll(z["pick"], 1), rtok, ref["proposals"], ref["logits"], ref["pick"])
    lg2 = z["logits"].copy()
    lg2[0, 0, 0] = np.nextafter(lg2[0, 0, 0], np.float32(np.inf))
    ulp = cmp(tok, z["props8"], lg2, z["pick"], rtok, ref["proposals"], ref["logits"], ref["pick"])
    ok = full(seam) and (not full(roll)) and (not full(ulp))
    rep = {"verdict": "PASS" if ok else "FAIL", "n_tokens": len(tok), "vs_banked_seam": seam, "vs_safehead_db_dump": sh, "selftest_rolled_rows_must_fail": roll, "selftest_one_ulp_must_fail": ulp,
           "candidate": f"{d}/navtest20.npz", "reference": B.SEAM_PROPS, "meta": json.loads(str(z["meta"]))}
    json.dump(rep, open(f"{d}/g_fwd.json", "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("verdict", "n_tokens", "vs_banked_seam", "vs_safehead_db_dump", "selftest_rolled_rows_must_fail", "selftest_one_ulp_must_fail")}, indent=1))
    print("ZZG_FWD_" + rep["verdict"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
