"""build_labels.py -- card PREREG_V8F_PROOF_ADD172 section 1: builds the fine label on CPU and runs controls l1, l2, l3 (label side) and l4. Writes FINELABEL.json.

  python -I build_labels.py --leadf <lead_train4572.npz> --evalf <lead_eval139.npz> --join <join_eval141.npz> --manifest <ADD158 STORE_MANIFEST.jsonl> --out FINELABEL.json
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "leadspeed"), os.path.join(HERE, "..", "leadacc"), HERE):
    if os.path.isdir(_p):
        sys.path.insert(0, os.path.abspath(_p))
import finelabel as FL  # noqa: E402
import leadacc as A  # noqa: E402
import leadspeed as L  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def a_frames(clos):
    """label-side A frames: closing finite at f and f - 5."""
    c = np.asarray(clos)
    m = np.zeros(len(c), bool)
    m[A.LAG:] = np.isfinite(c[A.LAG:]) & np.isfinite(c[:-A.LAG])
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--leadf", required=True)
    ap.add_argument("--evalf", required=True)
    ap.add_argument("--join", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = {"card": "PREREG_V8F_PROOF_ADD172 section 1 + AM1", "files": {}, "controls": {}, "counts": {}}
    for n, p in (("lead_train4572.npz", a.leadf), ("lead_eval139.npz", a.evalf), ("join_eval141.npz", a.join), ("STORE_MANIFEST.jsonl (ADD158)", a.manifest)):
        res["files"][n] = {"path": p, "sha256": sha(p)}
    res["files"]["finelabel.py"] = {"sha256": sha(os.path.join(HERE, "finelabel.py"))}
    man = [json.loads(x) for x in open(a.manifest, encoding="utf-8") if x.strip()]
    z = np.load(a.leadf, allow_pickle=True)
    ze = np.load(a.evalf, allow_pickle=True)
    res["counts"]["train_file"] = {"rows": int(len(z["k"])), "clips": int(len(set(z["sha12"].tolist()))), "odd_k_rows": int((z["k"] % 2 == 1).sum())}
    res["counts"]["eval_file"] = {"rows": int(len(ze["k"])), "clips": int(len(set(ze["sha12"].tolist()))), "odd_k_rows": int((ze["k"] % 2 == 1).sum())}
    rows, rows_e = FL.rows_by_clip(z["sha12"]), FL.rows_by_clip(ze["sha12"])
    J = np.load(a.join, allow_pickle=True)
    jclip = [str(c) for c in J["clip"]]
    # l1 identity on every train clip; per split counts; fine vs coarse d on the fit frames
    l1_bad, l1_n = [], 0
    per = {s: {"clips": 0, "clips_with_rows": 0, "frames": 0, "S_coarse": 0, "S_fine": 0, "A_coarse": 0, "A_fine": 0, "A_both": 0} for s in ("fit", "held_out", "eval")}
    dc_all, df_all, fine_digest_fit = [], [], []
    for r in man:
        sp = r["split"]
        P = per[sp]
        P["clips"] += 1
        T = int(r["T"])
        P["frames"] += T
        if sp != "eval":
            ix = rows.get(r["sha12"])
            if ix is None:
                continue
            k, has, lead, gap = z["k"][ix], z["has"][ix], z["lead"][ix], z["gap"][ix]
            pc, gc, cc = L.token_labels(k, has, lead, gap, T)
            p2, g2, c2 = FL.coarse_labels(k, has, lead, gap, T)
            l1_n += 1
            same = np.array_equal(pc, p2) and np.array_equal(np.isnan(cc), np.isnan(c2)) and np.allclose(np.nan_to_num(cc), np.nan_to_num(c2), rtol=0, atol=1e-12) \
                and np.array_equal(np.isnan(gc), np.isnan(g2)) and np.allclose(np.nan_to_num(gc), np.nan_to_num(g2), rtol=0, atol=1e-12)
            if not same:
                l1_bad.append(r["clip"])
        else:
            ci = jclip.index(r["clip"])
            o, n = int(J["off"][ci]), int(J["n"][ci])
            lv = (np.asarray(J["lead_valid"][o:o + n]) == 1).astype(int)
            hv = np.asarray(J["has"][o:o + n]).astype(int)
            pc, gc, cc = L.token_labels(2 * np.arange(n), hv, lv, np.asarray(J["lead_gap"][o:o + n], np.float64), T)
            ix = rows_e.get(r["sha12"])
            if ix is None:
                P["S_coarse"] += int(np.isfinite(cc).sum())
                P["A_coarse"] += int(a_frames(cc).sum())
                P["A_coarse_no_fine_rows"] = P.get("A_coarse_no_fine_rows", 0) + int(a_frames(cc).sum())
                P["clips_no_fine_rows"] = P.get("clips_no_fine_rows", []) + [r["clip"]]
                continue
            k, has, lead, gap = ze["k"][ix], ze["has"][ix], ze["lead"][ix], ze["gap"][ix]
        P["clips_with_rows"] += 1
        ve = FL.join_valid(J, ci) if sp == "eval" else None                   # amendment 1
        pf, gf, cf = FL.fine_labels(k, has, lead, gap, T, valid_even=ve)
        P["S_coarse"] += int(np.isfinite(cc).sum())
        P["S_fine"] += int(np.isfinite(cf).sum())
        ac, af = a_frames(cc), a_frames(cf)
        P["A_coarse"] += int(ac.sum())
        P["A_fine"] += int(af.sum())
        P["A_both"] += int((ac & af).sum())
        if sp == "eval":
            P.setdefault("_pres", []).append((pc, pf, gc, gf))
        if sp == "fit":
            dc, dfn = A.d_labels(cc), A.d_labels(cf)
            m = np.isfinite(dc) & np.isfinite(dfn)
            dc_all.append(dc[m]); df_all.append(dfn[m])
            fine_digest_fit.append(cf)
    res["controls"]["l1_identity"] = {"clips": l1_n, "differing": len(l1_bad), "first_differing": l1_bad[:5], "PASS": l1_n > 0 and not l1_bad}
    # l2 eval agreement on the clips with fine rows
    pr = per["eval"].pop("_pres", [])
    both = gap_eq = pres_eq = tot = 0
    for pc, pf, gc, gf in pr:
        tot += len(pc)
        pres_eq += int((pc == pf).sum())
        m = pc & pf
        both += int(m.sum())
        gap_eq += int((np.abs(gc[m] - gf[m]) <= 0.01).sum())
    res["controls"]["l2_eval_agreement"] = {"clips": len(pr), "frames": tot, "presence_equal_frac": round(pres_eq / max(1, tot), 5), "frames_present_both": both,
                                            "gap_equal_frac": round(gap_eq / max(1, both), 5), "rule": "amendment 1: presence 1.000, gap >= 0.99", "PASS": len(pr) > 0 and pres_eq == tot and gap_eq / max(1, both) >= 0.99}
    dc_all, df_all = np.concatenate(dc_all), np.concatenate(df_all)
    ndiff = int((np.abs(dc_all - df_all) > 1e-12).sum())
    res["controls"]["l3_label_moved"] = {"fit_frames_both_finite": int(len(dc_all)), "fine_d_differs": ndiff, "frac": round(ndiff / max(1, len(dc_all)), 5),
                                         "PASS": ndiff > 0, "note": "the coarse arm's zero control is c8 in the trainer"}
    cov = {}
    for sp in ("held_out", "eval"):
        P = per[sp]
        cov[sp] = round(P["A_both"] / max(1, P["A_coarse"] - P.get("A_coarse_no_fine_rows", 0)), 5)
    res["controls"]["l4_coverage"] = {"held_out": cov["held_out"], "eval_clips_with_fine_rows": cov["eval"],
                                      "note": "fraction of the coarse label's A frames (label side) that also have a fine A frame", "PASS": min(cov.values()) >= 0.90}
    res["counts"]["per_split"] = per
    res["label_facts"] = {"r_d_coarse_vs_fine_fit": float(np.corrcoef(dc_all, df_all)[0, 1]), "sd_d_coarse_fit": float(dc_all.std()), "sd_d_fine_fit": float(df_all.std()),
                          "note": "label-side facts only (the 1 s change of the closing); no head is read"}
    res["fine_label_digest_fit"] = FL.digest(fine_digest_fit)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
