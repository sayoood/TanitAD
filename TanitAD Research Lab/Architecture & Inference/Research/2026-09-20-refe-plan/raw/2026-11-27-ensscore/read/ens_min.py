#!/usr/bin/env python3
"""ENS-MIN (PREREG_ENSSCORE.md 7423cf9d §7; AMENDMENT_2_ENSMIN.md 98e7ca3f, frozen 2026-12-01T17:02:30Z). CPU only. Mechanics:
k_min per token from the ENS1 dump (min over NC/DAC/TTC, mean over EP/C/DDC, navsim_v1 aggregate in numpy float32 = ens_ctrl.agg_np),
the amendment's controls (SHA, REPRO, ID, RED, CONS, TBL), the seam at k_min (SUB-MIN), and the TABLE-ROUTE pre-check (not judged).
  python ens_min.py --stage <ensscore stage dir> --p5c <eval/p5c dir> --out-dir <dir> [--write-seam]
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys

import numpy as np

DATA = "E:/Projects/TanitAD/data/refe_navtest"
DUMP = "E:/Projects/TanitAD-artifacts/ensscore/work/ens_ens1/ens_ens1.npz"
SEAM = f"{DATA}/seams/stage2_ens_ens1.npz"
PROPS = f"{DATA}/seams/stage2_ens_ens1.proposals.npz"
CSV_E = f"{DATA}/score/refe_stage2_ens_ens1/refe_stage2_ens_ens1.csv"
CSV_C1 = f"{DATA}/score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv"
TBL = "E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore/full_C1_s%dof2.jsonl"
SHA = {DUMP: "81016ed4dc1ac02af7c301d154d08b6cc619756a781e12b37c3bb6cd38ba5ef1",
       SEAM: "26335407f69da749d3d65e6f44034f28e56ee9a8f68982dd1b56c1f2592ab3d1",
       PROPS: "346b059a9ccbe258091686529995286bf30a73c02bc8f564f6b59cc15665b86f",
       CSV_E: "cbcd113951459bbd0ca6517545b1d73e8d700aa2e3e5be9fee97639c201e21db",
       CSV_C1: "7ae39f85d3c3dc875ccbbb43036f59b03fe953d09f47356ad134dd30e9a49d25",
       TBL % 0: "9d1239a250c021b89480b0079f2d66ac7b319a3eaee73c80a3deac208b89b42e",
       TBL % 1: "77588849ce5a3080e5ec941f71ba1b52f380fdc04d406849416e8c73c99a99d0"}
SAFE = [0, 1, 3]                      # NC, DAC, TTC in ens_ctrl.agg_np order (0 NC, 1 DAC, 2 EP, 3 TTC, 4 C, 5 DDC)
COLS = {"nc": "no_at_fault_collisions", "dac": "drivable_area_compliance", "ep": "ego_progress",
        "ttc": "time_to_collision_within_bound", "c": "comfort", "ddc": "driving_direction_compliance", "pdms": "score"}
OUT_SEAM = f"{DATA}/seams/stage2_ensmin_ens1.npz"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(p):
    out = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["token"] != "average":
                out[r["token"]] = {k: float(r[c]) for k, c in COLS.items()}
    return out


def top2_gap(a):
    s = np.sort(a, axis=1)
    return s[:, -1] - s[:, -2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True); ap.add_argument("--p5c", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--write-seam", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.stage); sys.path.insert(0, a.p5c)
    import ens_ctrl as EC          # the card's own independent numpy sig / agg_np
    import p5c_read as R
    C = {}
    sh = {p: sha256_file(p) for p in SHA}
    C["CTRL-MIN-SHA"] = {"pass": all(sh[p] == SHA[p] for p in SHA), "mismatch": [p for p in SHA if sh[p] != SHA[p]]}
    if not C["CTRL-MIN-SHA"]["pass"]:
        raise SystemExit("REFUSED: CTRL-MIN-SHA " + json.dumps(C["CTRL-MIN-SHA"]))
    z = np.load(DUMP, allow_pickle=False)
    tok = [str(t) for t in z["token"]]
    n = len(tok)
    pA, pB = EC.sig(z["s_a"]), EC.sig(z["s_b"])
    agg = EC.agg_np

    def rule(pa, pb, f=np.minimum):
        p = ((pa + pb) / np.float32(2)).astype(np.float32)
        p[..., SAFE] = f(pa[..., SAFE], pb[..., SAFE])
        return p

    p_min = rule(pA, pB)
    k_min = np.argmax(agg(p_min), axis=1)
    # CTRL-MIN-REPRO
    k_ens_np = np.argmax(agg(((pA + pB) / np.float32(2)).astype(np.float32)), axis=1)
    aA = agg(pA)
    k_a_np = np.argmax(aA, axis=1)
    g_ens, g_a = top2_gap(z["a_ens"]), top2_gap(aA)
    d1 = k_ens_np != z["k_ens"]; d2 = k_a_np != z["k_a_only"]
    nt1, nt2 = int(np.sum(d1 & (g_ens <= 1e-6))), int(np.sum(d2 & (g_a <= 1e-6)))
    C["CTRL-MIN-REPRO"] = {"pass": bool(np.sum(d1 & (g_ens > 1e-6)) == 0 and np.sum(d2 & (g_a > 1e-6)) == 0 and nt1 <= 12 and nt2 <= 12),
                           "k_ens_disagree": int(d1.sum()), "k_ens_disagree_near_tie": nt1,
                           "k_a_only_disagree": int(d2.sum()), "k_a_only_disagree_near_tie": nt2}
    # CTRL-MIN-ID
    k_id = np.argmax(agg(rule(pA, pA.copy())), axis=1)
    C["CTRL-MIN-ID"] = {"pass": bool(np.array_equal(k_id, k_a_np)), "differ": int(np.sum(k_id != k_a_np))}
    # CTRL-MIN-RED
    k_max = np.argmax(agg(rule(pA, pB, np.maximum)), axis=1)
    k_roll = np.argmax(agg(rule(pA, np.roll(pB, 1, axis=1))), axis=1)
    fa, fb = float(np.mean(k_max != k_min)), float(np.mean(k_roll != k_min))
    C["CTRL-MIN-RED"] = {"pass": fa >= 0.01 and fb >= 0.01, "frac_max_differs": fa, "frac_roll_differs": fb}
    # CTRL-MIN-CONS
    mean = ((pA + pB) / np.float32(2)).astype(np.float32)
    C["CTRL-MIN-CONS"] = {"pass": bool(np.all(p_min[..., SAFE] <= mean[..., SAFE]))}
    # tables + CTRL-TBL
    T = {}
    for s in (0, 1):
        for line in open(TBL % s, encoding="utf-8"):
            j = json.loads(line)
            T[j["token"]] = {"log": j["log"], "tr": {m: np.asarray(v, float) for m, v in j["tr"].items()}}
    cE, c1 = read_csv(CSV_E), read_csv(CSV_C1)
    assert set(T) == set(tok) == set(cE) == set(c1), (len(T), n, len(cE), len(c1))
    ks, ke = z["k_ship"], z["k_ens"]
    m1 = max(abs(T[t]["tr"][m][ks[i]] - c1[t][m]) for i, t in enumerate(tok) for m in COLS)
    m2 = max(abs(T[t]["tr"][m][ke[i]] - cE[t][m]) for i, t in enumerate(tok) for m in COLS)
    C["CTRL-TBL"] = {"pass": m1 <= 1e-6 and m2 <= 1e-6, "max_abs_table_at_k_ship_vs_C1_csv": m1, "max_abs_table_at_k_ens_vs_ENS1_csv": m2}
    # descriptive switch rates
    sw = {"k_min_ne_k_ship": int(np.sum(k_min != ks)), "k_min_ne_k_ens": int(np.sum(k_min != ke)), "k_ens_ne_k_ship": int(np.sum(ke != ks)), "n": n}
    # seam at k_min (CTRL-SUB-MIN)
    zs, zp = np.load(SEAM, allow_pickle=False), np.load(PROPS, allow_pickle=False)
    assert [str(t) for t in zs["token"]] == tok and [str(t) for t in zp["token"]] == tok
    poses = zp["proposals"][np.arange(n), k_min].astype(zs["poses"].dtype)
    # the ENS1 seam row must equal proposals[k_ens] (card CTRL-SUB), which licenses this construction
    sub_ens = bool(np.array_equal(zp["proposals"][np.arange(n), ke].astype(zs["poses"].dtype), zs["poses"]))
    C["CTRL-SUB-MIN"] = {"pass": bool(sub_ens and poses.shape == zs["poses"].shape and n == 12146 and np.array_equal(poses, zp["proposals"][np.arange(n), k_min])),
                         "ens1_seam_equals_props_at_k_ens": sub_ens, "rows": n}
    if a.write_seam:
        if os.path.exists(OUT_SEAM):
            raise SystemExit("REFUSED: " + OUT_SEAM + " exists")
        np.savez(OUT_SEAM, token=zs["token"], fingerprint=zs["fingerprint"], poses=poses, sampling=zs["sampling"], arm=np.array("REFe_ensmin_ens1"))
        rep = json.load(open(SEAM.replace(".npz", ".report.json"), encoding="utf-8"))
        rep["built_by"] = "ens_min.py (AMENDMENT_2_ENSMIN 98e7ca3f): poses = stage2_ens_ens1.proposals[token, k_min]; frame and interpolation fields copied from the ENS1 seam report"
        json.dump(rep, open(OUT_SEAM.replace(".npz", ".report.json"), "w", encoding="utf-8"), indent=1)
        keep = {k: zp[k] for k in zp.files if k not in ("pick", "pick20")}
        np.savez(OUT_SEAM.replace(".npz", ".proposals.npz"), pick=k_min.astype(np.int64), **keep)
        z2 = np.load(OUT_SEAM)
        C["CTRL-SUB-MIN"]["written_reload_equal"] = bool(np.array_equal(z2["poses"], poses) and [str(t) for t in z2["token"]] == tok)
        C["CTRL-SUB-MIN"]["pass"] &= C["CTRL-SUB-MIN"]["written_reload_equal"]
        C["CTRL-SUB-MIN"]["seam_sha256"] = sha256_file(OUT_SEAM)
    # TABLE-ROUTE PRE-CHECK (descriptive until CTRL-TH)
    bt = R.Boot([T[t]["log"] for t in tok])
    v = {m: np.array([T[t]["tr"][m][k_min[i]] * 100 for i, t in enumerate(tok)]) for m in COLS}
    vc = {m: np.array([c1[t][m] * 100 for t in tok]) for m in COLS}
    pre = {m: bt.ci(v[m] - vc[m]) for m in COLS}
    pre_level = bt.ci(v["pdms"])
    allp = all(c["pass"] for c in C.values())
    out = {"amendment": "AMENDMENT_2_ENSMIN.md 98e7ca3f", "controls": C, "all_controls_pass_so_far": allp, "switch": sw,
           "table_precheck_NOT_JUDGED": {"level_pdms": pre_level, "delta_vs_C1": pre, "n_logs": bt.L,
                                          "note": "table route; quotable only after CTRL-TH against the harness CSV"}}
    os.makedirs(a.out_dir, exist_ok=True)
    np.savez(os.path.join(a.out_dir, "k_min_ENS1.npz"), token=np.array(tok), k_min=k_min, k_max=k_max, k_roll=k_roll, k_ens_np=k_ens_np, k_a_np=k_a_np)
    json.dump(out, open(os.path.join(a.out_dir, "ens_min_ENS1.json"), "w", encoding="utf-8", newline="\n"), indent=1, default=float)
    print("CONTROLS " + "  ".join(f"{k}={'PASS' if c['pass'] else 'FAIL'}" for k, c in C.items()))
    print(json.dumps({k: {kk: vv for kk, vv in c.items() if kk != 'pass'} for k, c in C.items()}, default=float))
    print("switch", json.dumps(sw))
    f = lambda c: f"{c['point']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"  # noqa: E731
    print(f"TABLE PRE-CHECK (not judged) ENS-MIN PDMS {pre_level['point']:.4f} [{pre_level['lo']:.4f}, {pre_level['hi']:.4f}]; vs C1: "
          + "  ".join(f"{m.upper()} {f(pre[m])}" for m in ("pdms", "nc", "dac", "ttc", "ep", "c", "ddc")))


if __name__ == "__main__":
    main()
