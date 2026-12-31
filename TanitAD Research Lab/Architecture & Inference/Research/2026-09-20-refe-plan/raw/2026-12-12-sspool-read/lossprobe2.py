"""LOSSPROBE (PREREG_LOSSPROBE.md): linear read-out refits of C1 on cached features, focal gamma 2 vs BCE vs BCE + listwise. CPU, offline, T0. Not an arm."""
import json, sys, time
import numpy as np, torch
torch.set_num_threads(8)
D, CK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
S = np.load(D + "/s_f16.npy", mmap_mode="r"); z = np.load(D + "/lab.npz")
lab, base, pick0, log = z["lab"], z["logits"], z["pick"], z["log"].astype(str)
_o = open(D + "/token_order.txt").read().split(); _ix = {str(t): i for i, t in enumerate(z["token"])}; _p = np.array([_ix[t] for t in _o])   # AMENDMENT 1: the banked run's index-file order
assert len(set(_p.tolist())) == len(log) == len(_o)
S, lab, base, pick0, log = np.asarray(S)[_p], lab[_p], base[_p], pick0[_p], log[_p]
Y6, PD = lab[..., :6], lab[..., 6].astype(np.float64); n = len(log)
names, li = np.unique(log, return_inverse=True); fold = li % 5                    # sorted log name, index mod 5
sd = torch.load(CK, map_location="cpu", weights_only=False)["model"]
W0, b0 = sd["score_head.weight"].float().numpy().copy(), sd["score_head.bias"].float().numpy().copy()
S = torch.from_numpy(np.asarray(S, np.float32)); YT = torch.from_numpy(Y6.astype(np.float32)); PT = torch.from_numpy(lab[..., 6].copy()); BT = torch.from_numpy(base)
print("n", n, "logs", len(names), "max |s W0 + b0 - banked logits|", float((S[:200] @ torch.from_numpy(W0).T + torch.from_numpy(b0) - BT[:200]).abs().max()), flush=True)
def agg32(L):
    L = np.asarray(L, np.float32); p = 1.0 / (1.0 + np.exp(-L))
    return (p[..., 0] * p[..., 1]) ** 1.0 * (5 * p[..., 2] + 5.0 * p[..., 3] + 2 * p[..., 4]) / (7 + 5.0)
ar = np.arange(n); G = len(names); cnt = np.bincount(li, minlength=G).astype(float)
rng = np.random.default_rng(20260927); Wb = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(10000)]).astype(float); den = Wb @ cnt
def ci(d):
    v = (Wb @ np.bincount(li, weights=d, minlength=G)) / den; return [float(d.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
perm = np.random.default_rng(20261127).permutation(n)
SAVE = (250, 500, 1000, 2000)
def train(tr, rows, gamma, lw, red, seed=0):
    tr = np.flatnonzero(tr); Yt, Pt = (YT[perm], PT[perm]) if red else (YT, PT)
    ps = {r: [torch.nn.Parameter(torch.from_numpy(W0[r].copy())), torch.nn.Parameter(torch.tensor(float(b0[r])))] for r in rows}
    opt = torch.optim.Adam([p for r in rows for p in ps[r]], lr=3e-4, weight_decay=WD)
    g = np.random.default_rng(seed); order, pos, m = g.permutation(len(tr)), 0, len(tr); out = {}
    for step in range(1, 2001):
        if pos + 32 > m: order, pos = g.permutation(m), 0
        ix = torch.from_numpy(tr[order[pos:pos + 32]]); pos += 32
        s, b = S[ix], BT[ix]
        cols = [s @ ps[r][0] + ps[r][1] if r in ps else b[..., r] for r in range(6)]; zz = torch.stack(cols, -1); y = Yt[ix]
        q, p = zz[..., list(rows)], None
        bce = torch.nn.functional.binary_cross_entropy_with_logits(q, y[..., list(rows)], reduction="none")
        loss = ((((y[..., list(rows)] - torch.sigmoid(q)).abs().pow(gamma) * bce) if gamma else bce).mean((0, 1))).mean()
        if lw:
            p = torch.sigmoid(zz); a = p[..., 0] * p[..., 1] * (5 * p[..., 2] + 5 * p[..., 3] + 2 * p[..., 4]) / 12
            loss = loss - (torch.softmax(a / 0.05, 1) * Pt[ix]).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step in SAVE:
            W, bb = W0.copy(), b0.copy()
            for r in rows: W[r], bb[r] = ps[r][0].detach().numpy(), float(ps[r][1])
            out[step] = (W, bb)
    return out
WD = float(sys.argv[4])
ARMS = {"SH-g2": ((0, 1, 3, 5), 2.0, 0, 0), "SH-g0": ((0, 1, 3, 5), 0.0, 0, 0), "ALL-g2": ((0, 1, 2, 3, 5), 2.0, 0, 0), "ALL-g0": ((0, 1, 2, 3, 5), 0.0, 0, 0),
        "ALL-lw": ((0, 1, 2, 3, 5), 0.0, 1, 0), "RED-g0": ((0, 1, 2, 3, 5), 0.0, 0, 1), "RED-lw": ((0, 1, 2, 3, 5), 0.0, 1, 1)}
p0 = PD[ar, pick0]; res = {"n": n, "logs": G, "c1": p0.mean() * 100, "wd": WD, "arms": {}}; KEEP = {}
cid = int((agg32(base).argmax(1) != pick0).sum()); res["C-ID_mismatch"] = cid; print("C1", p0.mean() * 100, "C-ID mismatches", cid, flush=True)
T = {"nc": 0, "dac": 1, "ttc": 3, "ep": 2, "c": 4}
for nm, (rows, gm, lw, red) in ARMS.items():
    t0 = time.time(); K = {s: np.zeros(n, np.int64) for s in SAVE}
    for f in range(5):
        st = train(fold != f, rows, gm, lw, red); te = np.flatnonzero(fold == f)
        for s, (W, b) in st.items():
            d = (S[te] @ torch.from_numpy((W - W0).T) + torch.from_numpy(b - b0)).numpy()
            K[s][te] = agg32(base[te] + d).argmax(1)
    res["arms"][nm] = {}; KEEP[nm] = K
    for s in SAVE:
        k = K[s]; gain = ci((PD[ar, k] - p0) * 100); sub = {t: ci((Y6[ar, k, j].astype(float) - Y6[ar, pick0, j]) * 100) for t, j in T.items()}
        elig = gain[1] > 0 and all(v[2] >= 0 for v in sub.values())
        res["arms"][nm][s] = {"oof_pdms": PD[ar, k].mean() * 100, "gain": gain, "sub": sub, "switch": float((k != pick0).mean()), "eligible": bool(elig)}
        print(f"{nm:7s} {s:5d} oof {PD[ar,k].mean()*100:.4f} gain {gain[0]:+.3f} [{gain[1]:+.3f},{gain[2]:+.3f}] sw {(k!=pick0).mean():.2f} elig {elig} | " + " ".join(f"{t}{v[0]:+.2f}[{v[1]:+.2f},{v[2]:+.2f}]" for t, v in sub.items()), flush=True)
    print(f"   {nm} {time.time()-t0:.0f} s", flush=True)
res["pairs"] = {}
for a, b in (("SH-g0", "SH-g2"), ("ALL-g0", "ALL-g2"), ("ALL-lw", "ALL-g0")):
    for s in SAVE:
        c = ci((PD[ar, KEEP[a][s]] - PD[ar, KEEP[b][s]]) * 100); res["pairs"][f"{a} - {b} @{s}"] = c; print(f"{a} - {b} @{s}: {c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}]")
bank = {250: 93.2301, 500: 93.1080, 1000: 93.2012, 2000: 93.3258}
res["C-REP"] = {s: res["arms"]["SH-g2"][s]["oof_pdms"] - v for s, v in bank.items()}; print("C-REP diff", res["C-REP"], "pass", max(abs(v) for v in res["C-REP"].values()) <= 0.05)
res["C-RED_pass"] = not any(res["arms"][a][s]["eligible"] for a in ("RED-g0", "RED-lw") for s in SAVE); print("C-RED pass", res["C-RED_pass"])
json.dump(res, open(OUT, "w"), indent=1); np.savez(OUT.replace(".json", "_picks.npz"), **{f"{a}_{s}": KEEP[a][s] for a in KEEP for s in SAVE}); print("ZZLOSSPROBE_END")
