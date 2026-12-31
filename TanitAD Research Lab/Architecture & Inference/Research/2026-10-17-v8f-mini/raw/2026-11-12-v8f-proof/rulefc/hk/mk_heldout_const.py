"""mk_heldout_const.py -- card PREREG_V8F_PROOF_ADD154 amendment 1 section 2: K_HO, L_HO and the bias B on the 443 held-out corpus clips, run ON box 2 from
D:/tanitad/leadspeed beside leadspeed.py, tokstore.py and train_full_box2.py (imported, not edited). Tier T0; never driving performance.
  python mk_heldout_const.py --out D:/tanitad/rhacc10k/inputs/headconst [--device cuda]
Prints QUEUE-COMPLETE at the end in every case (the chain's end marker)."""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LS_DIR = os.environ.get("LEADSPEED_DIR", HERE)
if LS_DIR not in sys.path:
    sys.path.insert(0, LS_DIR)

HEADS = (("c148", "D:/tanitad/leadspeed/all/head_30000.pt", "83faaa6d355562f7341b946d7c2ccee4b3c39b349bd848c4b94af9d4f0cc41d5"),
         ("c149", "D:/tanitad/leadspeed/all149/head_30000.pt", "4ae87b88ab53ec3907a801e8971e84ba690944241595a1babef99593cff6e5bf"))
WANT_S = {"c148": 0.3927809440031215, "c149": 0.42157570171516534}     # box2_all{,149}/FULL.json held_out.S
WANT_N, N_HO, TOL = 11623, 443, 0.002


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def split(TF, man, sha12):
    """train_full_box2.main's split: the manifest clips with lead rows, permuted with seed 148, the fit part round(0.9 n), the rest held out."""
    have = set(str(s) for s in sha12)
    cand = [r for r in man if r["sha12"] in have]
    pick = np.random.default_rng(TF.SEED).permutation(len(cand))
    n_fit = int(round(0.9 * len(cand)))
    return [cand[i] for i in pick[:n_fit]], [cand[i] for i in pick[n_fit:]]


def constants(per_clip):
    """per_clip: list of dict(c148, c149, lab) [T] -> K_HO, L_HO, B, counts, and the all-frames head mean (beside). Pure."""
    hs, ls, allh = [], [], []
    for d in per_clip:
        a, b, lab = (np.asarray(d[k], np.float64) for k in ("c148", "c149", "lab"))
        both = np.isfinite(a) & np.isfinite(b)
        m = 0.5 * (a + b)
        allh.append(m[both])
        use = both & np.isfinite(lab)
        hs.append(m[use])
        ls.append(lab[use])
    h, l, al = (np.concatenate(x) if x else np.zeros(0) for x in (hs, ls, allh))
    k, lm = round(float(h.mean()), 3), round(float(l.mean()), 3)
    return {"K_HO": k, "L_HO": lm, "B": round(k - lm, 3), "frames": int(len(h)), "head_mean_raw": float(h.mean()), "label_mean_raw": float(l.mean()),
            "head_sd": float(h.std()), "beside_all_frames_head_mean": float(al.mean()), "beside_all_frames": int(len(al))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", default="D:/tanitad/cache_full/train")
    ap.add_argument("--leadf", default="D:/tanitad/data/v9/lead_train4572.npz")
    ap.add_argument("--evalc", default="D:/tanitad/cache/eval")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--heads", default="", help="tests only: name=path=sha,...")
    ap.add_argument("--want", default="", help="tests only: s148,s149,n,n_ho")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    res = {"card": "PREREG_V8F_PROOF_ADD154_AM1", "tier": "T0 (heads on cached tokens of logged frames); never driving performance", "controls": {}}
    rc = 1
    try:
        import torch
        import leadspeed as L
        import tokstore
        import train_full_box2 as TF
        want_s, want_n, n_ho = dict(WANT_S), WANT_N, N_HO
        if a.want:
            x = a.want.split(",")
            want_s, want_n, n_ho = {"c148": float(x[0]), "c149": float(x[1])}, int(x[2]), int(x[3])
        res["sha256"] = {n: sha_file(os.path.join(LS_DIR, n)) for n in ("leadspeed.py", "tokstore.py", "train_full_box2.py")}
        res["sha256"]["mk_heldout_const.py"] = sha_file(os.path.abspath(__file__))
        heads = HEADS if not a.heads else tuple(tuple(x.split("=")) for x in a.heads.split(","))
        dev = torch.device(a.device)
        models, hk = {}, {}
        for name, path, want in heads:
            got = sha_file(path)
            hk[name] = {"sha256": got, "PASS": got == want}
            if got != want:
                raise RuntimeError("checkpoint %s sha256 %s" % (path, got[:16]))
            h = L.make_head(d_in=1024, width=64, temporal=True).to(dev)
            h.load_state_dict(torch.load(path, map_location=dev))
            h.eval()
            models[name] = h
        res["controls"]["k1_ckpt"] = {"heads": hk, "PASS": all(v["PASS"] for v in hk.values())}
        man = TF.jl_lines(os.path.join(a.corpus, "manifest.jsonl"))
        evm = TF.jl_lines(os.path.join(a.evalc, "manifest.jsonl"))
        z = np.load(a.leadf, allow_pickle=True)
        sha, k, has, lead, gap = z["sha12"], z["k"], z["has"], z["lead"], z["gap"]
        order = np.argsort(sha, kind="stable")
        sha_s = sha[order]
        uniq, start = np.unique(sha_s, return_index=True)
        rows = {u: order[s:e] for u, s, e in zip(uniq, start, list(start[1:]) + [len(sha_s)])}
        fit, ho = split(TF, man, uniq)
        f_ids, h_ids, e_ids = {r["clip"] for r in fit}, {r["clip"] for r in ho}, {r["clip"] for r in evm}
        res["controls"]["k1_split"] = {"held_out": len(ho), "fit": len(fit), "fit_and_held_out": len(f_ids & h_ids), "held_out_and_eval": len(h_ids & e_ids),
                                       "PASS": len(ho) == n_ho and not (f_ids & h_ids) and not (h_ids & e_ids)}
        per, q = [], {n: [] for n in models}
        for r in ho:
            pth = os.path.join(a.corpus, r["file"])
            d = torch.load(pth, map_location="cpu", weights_only=False, mmap=True)
            v = d["v"].numpy().astype(np.float64)
            del d
            tok = tokstore.open_tokens(pth, r.get("shapes", {}).get("pool4x10", TF.SHAPE))
            ix = rows[r["sha12"]]
            pres, g, clos = L.token_labels(k[ix], has[ix], lead[ix], gap[ix], tok.shape[0])
            rec = {"lab": clos}
            for n, h in models.items():
                P, G, C = TF.head_outputs(torch, h, tok, dev)
                rec[n] = C
                q[n].append({"v": v, "clos_lab": clos, "clos_head": C, "pres_lab": pres, "pres_head": P, "gap_lab": g, "gap_head": G})
            per.append(rec)
            del tok
        rq = {n: TF.read_quantities(v) for n, v in q.items()}
        res["held_out_S"] = {n: {"S": rq[n]["S"], "n_S": rq[n]["n_S"]} for n in rq}
        res["controls"]["k1_r"] = {n: {"S": rq[n]["S"], "want": want_s[n], "n_S": rq[n]["n_S"], "PASS": abs(rq[n]["S"] - want_s[n]) <= TOL and rq[n]["n_S"] == want_n} for n in rq}
        res["controls"]["k1_r"]["PASS"] = all(v["PASS"] for v in res["controls"]["k1_r"].values() if isinstance(v, dict))
        cst = constants(per)
        res["constants"] = cst
        res["controls"]["k1_frames"] = {"frames": cst["frames"], "want": want_n, "PASS": cst["frames"] == want_n}
        res["controls_all_pass"] = all(v["PASS"] for v in res["controls"].values())
        rc = 0 if res["controls_all_pass"] else 2
    except BaseException as ex:                                                             # noqa: BLE001
        res["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:600])
        res["traceback"] = traceback.format_exc()[-3000:]
        res["controls_all_pass"] = False
        rc = 3
    with open(os.path.join(a.out, "HELDOUT.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, default=float)
    print("HELDOUT controls_all_pass %s rc %d" % (res.get("controls_all_pass"), rc), flush=True)
    print("QUEUE-COMPLETE", time.strftime("%Y-%m-%dT%H:%M:%S"), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
