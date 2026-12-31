#!/usr/bin/env python3
"""Regenerate the 45 time-shifted navtest tokens (card section 9, LABELS_ADDENDUM_COBS2.md) with the SAME rule as
agentlab/build/ctrl_obs_v2.py:100-107 (a token is time-shifted when any of the next ten 2 Hz pickle frames is more than 25 ms off its k*0.5 s slot).
That script saved only 10 examples; the full list was never written, so it is rebuilt here, read-only on the pickles and the banked table.
Writes TIME_SHIFTED_NAVTEST.json {n_checked, n_shifted, logs, tokens:[[log, token], ...], rule, sha256_of_rule}.
usage: python shifted_list.py OUT.json   (any python with numpy)"""
import json
import os
import pickle
import sys

import numpy as np

PK = "F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test/"
ART = "E:/Projects/TanitAD-artifacts/"
TABLES = [ART + "scorer_gym_20261107/p5c_next/propscore/full_C1_s0of2.jsonl", ART + "scorer_gym_20261107/p5c_next/propscore/full_C1_s1of2.jsonl"]


def main(out):
    bylog = {}
    for f in TABLES:
        for ln in open(f, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                bylog.setdefault(r["log"], []).append(r["token"])
    n_chk, bad, no_pkl = 0, [], []
    for lg in sorted(bylog):
        p = PK + lg + ".pkl"
        if not os.path.exists(p):
            no_pkl.append(lg)
            continue
        fr = pickle.load(open(p, "rb"))
        ptok = [f["token"] for f in fr]
        pts = np.array([f["timestamp"] for f in fr], np.int64)
        pidx = {t: j for j, t in enumerate(ptok)}
        for tk in sorted(bylog[lg]):
            if tk not in pidx:
                no_pkl.append(f"{lg}:{tk}")
                continue
            j0 = pidx[tk]
            n_chk += 1
            ok = all(j0 + k < len(ptok) and abs(int(pts[j0 + k] - pts[j0]) - k * 500000) <= 25000 for k in range(1, 11))
            if not ok:
                bad.append([lg, tk])
        print(lg, n_chk, len(bad), flush=True)
    res = {"n_checked": n_chk, "n_shifted": len(bad), "n_logs_with_shift": len({b[0] for b in bad}), "unmapped": no_pkl, "tokens": bad,
           "rule": "ctrl_obs_v2.py:100-107: any of next 10 frames off its k*500000 us slot by > 25000 us", "evidence": "MEASURED (this run)"}
    json.dump(res, open(out, "w"), indent=1)
    print("DONE", n_chk, len(bad))


if __name__ == "__main__":
    main(sys.argv[1])
