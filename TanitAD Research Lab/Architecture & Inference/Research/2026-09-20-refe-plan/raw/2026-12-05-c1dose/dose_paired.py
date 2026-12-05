"""C1-DOSE prior check (MM 2026-12-05): paired navtest deltas between banked per-token NAVSIM v1.1 CSVs.
Arms: C1 (P7 + 2,000 steps on P5-R(RJ5) labels), C1r (C1's declared replicate), SFT-C (C1 + 1,000 more steps, same labels, lr 5e-5,
seed 0; SCORER-FT's control arm).  Estimator = the registered one: paired log-cluster bootstrap over the 136 navtest logs, 10,000 draws,
seed 20260927, ratio of sums over drawn logs, 95 % percentile.  Read-only on banked files; writes one JSON beside this script."""
import gzip, json, sys, hashlib
import numpy as np

S = "E:/Projects/TanitAD/data/refe_navtest/score"
ARMS = {"C1": f"{S}/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv",
        "C1r": f"{S}/refe_stage2_p5c_c1r/refe_stage2_p5c_c1r.csv",
        "SFTC": f"{S}/refe_stage2_scorerft_c/refe_stage2_scorerft_c.csv"}
TOKLOG = "F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/inputs/navtest_inputs.json.gz"
COLS = ["score", "no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress", "comfort"]
NB, SEED = 10000, 20260927


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load(p):
    import csv
    out = {}
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if r["token"] == "average":
            continue
        assert r["valid"] == "True", (p, r["token"])
        out[r["token"]] = [float(r[c]) for c in COLS]
    return out


tl = {t: v["log_name"] for t, v in json.load(gzip.open(TOKLOG, "rt"))["tokens"].items()}
A = {k: load(p) for k, p in ARMS.items()}
toks = sorted(A["C1"])
for k in A:
    assert sorted(A[k]) == toks, k
assert len(toks) == 12146 and all(t in tl for t in toks)
logs = sorted({tl[t] for t in toks})
li = np.array([logs.index(tl[t]) for t in toks])
L = len(logs)
X = {k: np.array([A[k][t] for t in toks]) * 100.0 for k in A}          # (n, 6) x100
cnt = np.bincount(li, minlength=L).astype(float)
sums = {k: np.stack([np.bincount(li, weights=X[k][:, j], minlength=L) for j in range(len(COLS))], 1) for k in X}  # (L, 6)
draws = np.random.default_rng(SEED).integers(0, L, (NB, L))
W = np.stack([np.bincount(d, minlength=L) for d in draws]).astype(float)  # (NB, L) multiplicities
den = W @ cnt


def ci(a, b=None):
    s = sums[a] - (sums[b] if b else 0.0)
    pt = s.sum(0) / cnt.sum()
    bs = (W @ s) / den[:, None]
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return {c: [round(float(pt[j]), 4), round(float(lo[j]), 4), round(float(hi[j]), 4)] for j, c in enumerate(COLS)}


res = {"estimator": {"kind": "paired log-cluster bootstrap", "draws": NB, "seed": SEED, "logs": L, "tokens": len(toks),
                     "statistic": "ratio of sums over drawn logs", "interval": "95 % percentile",
                     "answers": "another draw of LOGS only (one training seed per arm)"},
       "inputs": {k: {"path": p, "sha256": sha(p)} for k, p in ARMS.items()} | {"toklog": {"path": TOKLOG, "sha256": sha(TOKLOG)}},
       "levels": {k: ci(k) for k in X},
       "SFTC_minus_C1": ci("SFTC", "C1"), "C1r_minus_C1": ci("C1r", "C1"), "SFTC_minus_C1r": ci("SFTC", "C1r")}
out = "E:/Projects/TanitAD-artifacts/c1dose/dose_paired.json"
json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
for k in ["levels"]:
    for a, v in res[k].items():
        print(a, "PDMS", v["score"])
for k in ["SFTC_minus_C1", "C1r_minus_C1", "SFTC_minus_C1r"]:
    print(k, " ".join(f"{c[:4]} {v}" for c, v in res[k].items()))
print("wrote", out)
