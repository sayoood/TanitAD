"""wua_train_labels.py -- card ADD161: labels of TRAIN-200 in WUA_LABELS format, and control kT2 (label equivalence on eval-141).

  python -I wua_train_labels.py   -> C:/Users/Admin/wua_work/train/labels/WUA_LABELS.npz (+ .json) and C:/Users/Admin/wua_work/train/KT2.json

Names and row order as ADD155's WUA_LABELS.npz (clips ascending, frames 0..n-1); only lead_present (0 / 1) and lead_gap (m, NaN without a valid lead) are
filled, by leadspeed.token_labels (imported unedited) from the v9 lead file; every other column is NaN (no TRAIN label exists for it).
"""
import hashlib, json, os, sys
sys.dont_write_bytecode = True
import numpy as np

sys.path.insert(0, "F:/TanitAD-scratch/v8proof/rulefc/leadspeed")
import leadspeed as LS  # noqa: E402

TW = "C:/Users/Admin/wua_work/train"
EVAL_LAB = "C:/Users/Admin/wua_work/labels/WUA_LABELS.npz"
EVAL_MAN = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval/manifest.jsonl"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rows_of(z):
    r = {}
    for i, s in enumerate(z["sha12"]):
        r.setdefault(str(s), []).append(i)
    return {k: np.array(v) for k, v in r.items()}


def lab(z, ix, T):
    pres, gap, _ = LS.token_labels(z["k"][ix], z["has"][ix], z["lead"][ix], z["gap"][ix], T)
    return pres, gap


def main():
    names = [str(n) for n in np.load(EVAL_LAB, allow_pickle=True)["names"]]
    # ---- TRAIN labels
    S = json.load(open(TW + "/SELECT.json"))
    man = {json.loads(l)["clip"]: json.loads(l) for l in open(TW + "/inputs/manifest.jsonl")}
    z = np.load(TW + "/inputs/lead_train4572.npz", allow_pickle=True)
    R = rows_of(z)
    recs = sorted(S["clips"], key=lambda r: r["clip"])
    Y, CI, TT = [], [], []
    for j, r in enumerate(recs):
        T = int(man[r["clip"]]["n_frames"])
        pres, gap = lab(z, R[r["sha12"]], T)
        y = np.full((T, len(names)), np.nan)
        y[:, names.index("lead_present")] = pres.astype(float)
        y[:, names.index("lead_gap")] = np.where(pres, gap, np.nan)
        Y.append(y); CI.append(np.full(T, j, np.int32)); TT.append(np.arange(T, dtype=np.int16))
    os.makedirs(TW + "/labels", exist_ok=True)
    out = TW + "/labels/WUA_LABELS.npz"
    Yc = np.concatenate(Y)
    np.savez(out, Y=Yc, names=np.array(names), clip_idx=np.concatenate(CI), t=np.concatenate(TT), clips=np.array([r["clip"] for r in recs]))
    info = {"card": "ADD161", "n_clips": len(recs), "n_frames": int(len(Yc)), "lead_present_share": float(np.nanmean(Yc[:, names.index("lead_present")])),
            "n_gap": int(np.isfinite(Yc[:, names.index("lead_gap")]).sum()), "clips_with_a_lead": int(sum((y[:, names.index("lead_present")] > 0).any() for y in Y)),
            "filled": ["lead_present", "lead_gap"], "sha256": sha(out), "tool_sha256": sha(os.path.abspath(__file__)), "leadspeed_sha256": sha(LS.__file__)}
    json.dump(info, open(out + ".json", "w"), indent=1)
    # ---- kT2: the same rule on the v9 EVAL lead file against ADD155's eval labels (from join_eval141)
    E = np.load(EVAL_LAB, allow_pickle=True)
    em = {json.loads(l)["clip"]: json.loads(l) for l in open(EVAL_MAN)}
    ze = np.load(TW + "/inputs/lead_eval139.npz", allow_pickle=True)
    Re = rows_of(ze)
    ip, ig = names.index("lead_present"), names.index("lead_gap")
    agree, n_p, dg, n_cl = 0, 0, [], 0
    for j, c in enumerate(E["clips"]):
        s12 = em[str(c)]["sha12"]
        if s12 not in Re:
            continue
        n_cl += 1
        m = E["clip_idx"] == j
        t = E["t"][m].astype(int)
        T = int(em[str(c)]["n_frames"])
        pres, gap = lab(ze, Re[s12], T)
        yp, yg = E["Y"][m, ip], E["Y"][m, ig]
        ok = np.isfinite(yp)
        agree += int(((yp[ok] > 0.5) == pres[t][ok]).sum()); n_p += int(ok.sum())
        both = np.isfinite(yg) & np.isfinite(gap[t])
        dg += list(np.abs(yg[both] - gap[t][both]))
    kt2 = {"n_clips": n_cl, "n_frames": n_p, "presence_agreement": agree / max(n_p, 1), "n_gap_both": len(dg),
           "median_abs_gap_diff_m": float(np.median(dg)) if dg else None, "p90_abs_gap_diff_m": float(np.percentile(dg, 90)) if dg else None}
    kt2["PASS"] = bool(kt2["presence_agreement"] >= 0.95 and dg and kt2["median_abs_gap_diff_m"] <= 0.5)
    json.dump(kt2, open(TW + "/KT2.json", "w"), indent=1)
    print(json.dumps({"labels": info, "kT2": kt2}, indent=1))


if __name__ == "__main__":
    main()
