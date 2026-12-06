#!/usr/bin/env python3
"""ep3_probe -- E-P3: small probe on frozen features, train navtrain(sample) -> test navtest, AUROC per target with log-cluster bootstrap CIs.
Fixed in advance (README): MLP [F+G -> 256 -> 256 -> 2], GELU, BCE on the two targets, AdamW lr 1e-3 wd 1e-2, batch 2048, 15 epochs, seed 0, NO tuning on test;
features standardised with TRAIN mean/std; G = (x/40, y/10, t/4, |y|/10) geometry.  Only queries whose ground point projects INSIDE the image (valid) are used.
Arms: A1 trunk | DINOv3-L | geometry-only (floor) ; control: each trained probe re-scored with the features of ANOTHER test token (roll by 1) -> must fall to ~floor.
Bootstrap: resample test LOGS with replacement (B=1000, seed 0), AUROC of each arm on the identical resample; paired delta DINOv3 - A1.
SWAP RULE: DINOv3 swaps in iff delta >= +0.03 AUROC on BOTH targets with lower CI bound > 0 on each."""
import gzip, json, sys, time
import numpy as np
import torch, torch.nn as nn
torch.set_num_threads(3)
TARGETS = ("y_drivable", "y_occupied"); MARGIN = 0.03; NB = 1000
def auroc(y, s):
    y = y.astype(bool); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    avg = np.cumsum(cnt) - (cnt - 1) / 2.0                     # average rank of each tie group (1-based)
    r = avg[inv]
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def load(lab, pix, fa, fd, inputs=None):
    L = np.load(lab); P = np.load(pix); A = np.load(fa); D = np.load(fd)
    assert list(L["tokens"]) == list(P["tokens"]) == list(A["tokens"]) == list(D["tokens"])
    ok = L["ok"]
    return dict(tok=[str(t) for t in L["tokens"]], ok=ok, valid=P["valid"] & ok[:, None], y=np.stack([L[t] for t in TARGETS], -1).astype(np.float32),
                geo=np.stack([L["qxy"][..., 0] / 40, L["qxy"][..., 1] / 10, L["qt"] / 4, np.abs(L["qxy"][..., 1]) / 10], -1).astype(np.float32),
                fa=A["feat"], fd=D["feat"])
def flat(d, key, roll=0):
    m = d["valid"]
    f = d[key] if roll == 0 else np.roll(d[key], roll, axis=0)
    return f[m].astype(np.float32)
def train(Xtr, ytr, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    m = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    X = torch.from_numpy(Xtr); Y = torch.from_numpy(ytr); n = len(X); lf = nn.BCEWithLogitsLoss()
    for ep in range(15):
        p = torch.randperm(n)
        for i in range(0, n, 2048):
            b = p[i:i + 2048]; opt.zero_grad(); lf(m(X[b]), Y[b]).backward(); opt.step()
    return m.eval()
def predict(m, X):
    with torch.no_grad():
        return m(torch.from_numpy(X)).numpy()
def main():
    A = sys.argv[1]; out = sys.argv[2]; inputs = sys.argv[3]
    tr = load(f"{A}/labels_train.npz", f"{A}/pix_train.npz", f"{A}/a1feat_train.npz", f"{A}/dinofeat_train.npz")
    te = load(f"{A}/labels_test.npz", f"{A}/pix_test.npz", f"{A}/a1feat_test.npz", f"{A}/dinofeat_test.npz")
    doc = json.load(gzip.open(inputs, "rt", encoding="utf-8"))["tokens"]
    logs_te = np.array([doc[t]["log_name"] for t in te["tok"]])
    ytr = tr["y"][tr["valid"]]; yte = te["y"][te["valid"]]
    qlog = np.repeat(logs_te[:, None], te["valid"].shape[1], 1)[te["valid"]]
    res = {"tier": "T0-style probe on frozen features (labels = NAVSIM PDM metric cache, navtest non-reactive); not a driving number", "estimator": f"log-cluster bootstrap B={NB} seed 0",
           "n_train_tokens": int(tr["ok"].sum()), "n_test_tokens": int(te["ok"].sum()), "n_train_queries": int(len(ytr)), "n_test_queries": int(len(yte)),
           "pos_rate_train": {t: float(ytr[:, k].mean()) for k, t in enumerate(TARGETS)}, "pos_rate_test": {t: float(yte[:, k].mean()) for k, t in enumerate(TARGETS)}, "arms": {}}
    G_tr, G_te = flat(tr, "geo"), flat(te, "geo")
    arms = {}
    for name, key in (("A1", "fa"), ("DINOv3", "fd")):
        Ftr = flat(tr, key); mu = Ftr.mean(0); sd = Ftr.std(0) + 1e-6
        Xtr = np.concatenate([(Ftr - mu) / sd, G_tr], 1)
        t0 = time.time(); m = train(Xtr, ytr)
        arms[name] = predict(m, np.concatenate([(flat(te, key) - mu) / sd, G_te], 1))
        arms[name + "_shuffled"] = predict(m, np.concatenate([(flat(te, key, roll=1) - mu) / sd, G_te], 1))
        print(name, "trained", round(time.time() - t0), "s", flush=True)
    mg = train(G_tr, ytr); arms["geometry_only"] = predict(mg, G_te)
    ulogs = sorted(set(qlog)); idx_by_log = {l: np.where(qlog == l)[0] for l in ulogs}
    rng = np.random.default_rng(0)
    pt = {n: [auroc(yte[:, k], arms[n][:, k]) for k in range(2)] for n in arms}
    BA = ("A1", "DINOv3", "geometry_only"); boots = {n: np.zeros((NB, 2)) for n in BA}
    for b in range(NB):
        pick = rng.integers(0, len(ulogs), len(ulogs)); ii = np.concatenate([idx_by_log[ulogs[p]] for p in pick])
        for n in BA:
            for k in range(2):
                boots[n][b, k] = auroc(yte[ii, k], arms[n][ii, k])
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    for n in arms:
        res["arms"][n] = {t: ({"auroc": pt[n][k], "ci95": ci(boots[n][:, k])} if n in BA else {"auroc": pt[n][k], "ci95": None}) for k, t in enumerate(TARGETS)}
    res["paired_delta_DINOv3_minus_A1"] = {}
    for k, t in enumerate(TARGETS):
        d = boots["DINOv3"][:, k] - boots["A1"][:, k]
        res["paired_delta_DINOv3_minus_A1"][t] = {"delta": pt["DINOv3"][k] - pt["A1"][k], "ci95": ci(d), "margin": MARGIN}
    dl = res["paired_delta_DINOv3_minus_A1"]
    swap = all(dl[t]["delta"] >= MARGIN and dl[t]["ci95"][0] > 0 for t in TARGETS)
    a1_better = any(dl[t]["ci95"][1] < 0 for t in TARGETS)
    res["reading"] = ("P6 SUPPORTED: DINOv3 beats A1's trunk by >= +0.03 AUROC on both targets, CI lower bound > 0" if swap else
                      ("A1's trunk is better on >= 1 target (CI upper bound < 0): keep A1" if a1_better else "P6 NOT supported: delta < +0.03 or CI includes 0 on >= 1 target: keep A1's trunk"))
    json.dump(res, open(out, "w"), indent=1); print("ZZEP3READ", json.dumps({"reading": res["reading"], "delta": {t: dl[t]["delta"] for t in TARGETS}}))
main()
