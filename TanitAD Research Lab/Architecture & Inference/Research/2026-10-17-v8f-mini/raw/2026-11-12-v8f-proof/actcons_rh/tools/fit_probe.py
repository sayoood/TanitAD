"""fit_probe.py -- card PREREG_V8F_PROOF_ADD157 section 3: the FROZEN level-2 lead-gap probe of one RH base, fitted on TRAIN-split states only (dev box, CPU, zero training of the model).

  python -I fit_probe.py --base 0 --out F:/TanitAD-scratch/v8proof/actcons_rh/probe [--limit N] [--neg]

Train subset (declared in the card): F:/TanitAD-scratch/speedread/cache/train/manifest.jsonl in sha12 order, clips 540:600 dropped (the trainer's --exclude holdout), then every 20th clip
(i % 20 == 0 of the remaining). Labels: lead_train4572.npz (lead == 1, gap finite, 0 <= gap <= 60 m, raw frame k = 2 j). State: L2 = stack.encoders[0](wm.z1(adapter tokens)) of frame j alone.
Ridge on standardised features, lambda by 5-fold clip-grouped CV (fold = clip position % 5) over LAMBDAS (largest mean R^2, ties to the larger lambda), refit on all; saved in RAW L2 units through
act_cons_rh.save_probe with meta.base_sha256 = the checkpoint's sha256. Refuses if the subset shares a clip with eval-141. --neg also writes the NEGATED probe (w, b -> -w, -b) for the card's
deliberate-regression arm NEG."""
import argparse
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np
import torch

TREE = "C:/Users/Admin/add157_work/tree"
INPUTS = "F:/TanitAD-scratch/v8proof/rhacc10k/inputs"
TRAIN = "F:/TanitAD-scratch/speedread/cache/train"
EVAL = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval"
LEAD = "F:/TanitAD-scratch/rollhist/lever3/labels/in/corpus/lead_train4572.npz"
EXCLUDE = (540, 600)
EVERY = 20
LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)
GAP_LO, GAP_HI = 0.0, 60.0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def subset():
    man = [json.loads(x) for x in open(f"{TRAIN}/manifest.jsonl", encoding="utf-8")]
    man.sort(key=lambda r: r["sha12"])
    keep = man[:EXCLUDE[0]] + man[EXCLUDE[1]:]
    sub = [r for i, r in enumerate(keep) if i % EVERY == 0]
    ev = {json.loads(x)["clip"] for x in open(f"{EVAL}/manifest.jsonl", encoding="utf-8")}
    shared = sorted({r["clip"] for r in sub} & ev)
    if shared:
        raise SystemExit(f"REFUSED p3: the train subset shares {len(shared)} clips with eval-141: {shared[:5]}")
    return sub, len(man), len(keep)


def load_model(base):
    sys.path.insert(0, os.path.join(TREE, "stack"))
    from tanitad.models import v8f_mini as M
    ck_path = f"{INPUTS}/RH_s{base}/ckpt_last.pt"
    want = json.load(open(f"{INPUTS}/INPUTS.json"))[f"inputs/RH_s{base}/ckpt_last.pt"]["sha256"]
    got = sha(ck_path)
    assert got == want, ("checkpoint sha mismatch", got, want)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = M.V8FMiniConfig(**ck["cfg"])
    m = M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
    m.load_state_dict(ck["model"], strict=True)
    m.eval()
    assert m.wm is not None and int(cfg.wm_k) == 1
    return m, got


def ridge_fit(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    ym = y.mean()
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    ws = np.linalg.solve(A, Z.T @ (y - ym))
    w = ws / sd
    return w, float(ym - w @ mu)


def r2(y, p):
    return float(1.0 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke: the first N clips of the subset (never for the card's probe)")
    ap.add_argument("--neg", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    sub, n_man, n_keep = subset()
    if a.limit:
        sub = sub[:a.limit]
    z = np.load(LEAD, allow_pickle=True)
    sh, kk, ld, gp = np.asarray(z["sha12"]).astype(str), np.asarray(z["k"], np.int64), np.asarray(z["lead"], np.int64), np.asarray(z["gap"], np.float64)
    m, cksha = load_model(a.base)
    wm = m.wm
    X, Y, G = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for ci, r in enumerate(sub):
            sel = sh == r["sha12"]
            lab = {int(k): float(g) for k, l, g in zip(kk[sel], ld[sel], gp[sel]) if l == 1 and np.isfinite(g) and GAP_LO <= g <= GAP_HI}
            if not lab:
                continue
            d = torch.load(f"{TRAIN}/{r['file']}", map_location="cpu", weights_only=False)
            x = d["pool4x10"].float()[None]
            adapt = m._encode({"feats": x})[0]
            z2 = wm.stack.encoders[0](wm.z1(adapt[None])[0]).float().numpy()
            for j in range(z2.shape[0]):
                if 2 * j in lab:
                    X.append(z2[j]); Y.append(lab[2 * j]); G.append(ci)
            del d, x, adapt
            if (ci + 1) % 20 == 0:
                print(f"[probe s{a.base}] {ci + 1}/{len(sub)} clips, {len(Y)} frames, {time.time() - t0:.0f}s", flush=True)
    X, Y, G = np.asarray(X, np.float64), np.asarray(Y, np.float64), np.asarray(G)
    fold = G % 5
    cv = {}
    for lam in LAMBDAS:
        pr = np.zeros_like(Y)
        for f in range(5):
            tr, te = fold != f, fold == f
            w, b = ridge_fit(X[tr], Y[tr], lam)
            pr[te] = X[te] @ w + b
        cv[lam] = r2(Y, pr)
    best = max(LAMBDAS, key=lambda l_: (round(cv[l_], 12), l_))
    w, b = ridge_fit(X, Y, best)
    sys.path.insert(0, os.path.join(TREE, "stack"))
    from tanitad.models import act_cons_rh as ACR
    clip_list = [r["clip"] for r in sub]
    meta = {"card": "ADD157", "base": a.base, "base_sha256": cksha, "lambda": best, "cv_r2": {str(k): v for k, v in cv.items()}, "fit_r2": r2(Y, X @ w + b),
            "n_frames": int(len(Y)), "n_clips_with_labels": int(len(np.unique(G))), "n_clips_subset": len(sub), "manifest_n": n_man, "after_exclude_n": n_keep,
            "subset_rule": f"sha12 order, drop {EXCLUDE[0]}:{EXCLUDE[1]}, i % {EVERY} == 0", "limit": a.limit,
            "clip_list_sha256": hashlib.sha256("\n".join(clip_list).encode()).hexdigest(), "labels_sha256": sha(LEAD), "train_manifest_sha256": sha(f"{TRAIN}/manifest.jsonl"),
            "tool_sha256": sha(os.path.abspath(__file__)), "gap_range_m": [GAP_LO, GAP_HI], "state": "L2 = encoders[0](wm.z1(adapter tokens)), frame alone",
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 1)}
    os.makedirs(a.out, exist_ok=True)
    tag = f"PROBE_RH_s{a.base}" + (f"_limit{a.limit}" if a.limit else "")
    p = os.path.join(a.out, tag + ".pt")
    s = ACR.save_probe(p, torch.as_tensor(w, dtype=torch.float32), b, meta)
    rec = {"probe": p, "sha256": s, **meta}
    if a.neg:
        pn = os.path.join(a.out, tag + "_NEG.pt")
        rec["neg_probe"], rec["neg_sha256"] = pn, ACR.save_probe(pn, -torch.as_tensor(w, dtype=torch.float32), -b, {**meta, "negated": True})
    json.dump(rec, open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("probe", "sha256", "lambda", "cv_r2", "n_frames", "n_clips_with_labels")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
