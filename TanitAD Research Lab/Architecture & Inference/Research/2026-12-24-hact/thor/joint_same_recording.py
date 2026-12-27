"""Is a training clip a piece of the same recording as a held-out clip? The speed over 20 s of every held-out clip, slid over every training clip's whole recording (up to 140 s), and the other way round."""
import sys, json, glob, numpy as np, pandas as pd, multiprocessing as mp
B = "/home/nvidia/data/obstacle/egomotion_alpamayo/"
tr = sorted({t.split(":")[0] for t in np.load("/home/nvidia/hact/p/own/train/own_train.npz")["token"]}); ev = sorted({t.split(":")[0] for t in np.load("/home/nvidia/hact/p/own/eval139/own_eval139.npz")["token"]})
def v(c):
    d = pd.read_parquet(B + c + ".parquet"); k = {q.lower(): q for q in d.columns}; t = d[k["timestamp"]].to_numpy() / 1e6; t = t - t[0]
    s = np.hypot(d[k["vx"]], d[k["vy"]]).to_numpy() if "vx" in k else np.r_[0, np.hypot(np.diff(d[k["x"]]), np.diff(d[k["y"]])) / np.diff(t)]
    return np.interp(np.arange(0, t[-1], 0.1), t, s)
if __name__ == "__main__":
    print(pd.read_parquet(B + ev[0] + ".parquet").columns.tolist())
    with mp.get_context("fork").Pool(5) as p: V = dict(zip(tr + ev, p.map(v, tr + ev, chunksize=32)))
    n = 40                                                                   # 20 s at 2 Hz first, then the near ones again at 10 Hz
    T = [(c, V[c][::5]) for c in tr if len(V[c]) >= 200]; off = np.cumsum([0] + [len(x) for _, x in T]); A = np.concatenate([x for _, x in T]); own = np.repeat(np.arange(len(T)), [len(x) for _, x in T])
    F = 2 ** int(np.ceil(np.log2(len(A) + n))); fa = np.fft.rfft(A, F); c2 = np.r_[0, np.cumsum(A * A)]
    def one(e):
        x, r = V[e], []
        for s in range(0, max(1, len(x) - 199), 200):
            q = x[s:s + 200:5]
            if len(q) < n or q.std() < 0.5: continue
            cc = np.fft.irfft(fa * np.conj(np.fft.rfft(q, F)), F)[:len(A) - n + 1]; d = np.sqrt(np.maximum(c2[n:] - c2[:-n] + (q * q).sum() - 2 * cc, 0) / n); d[own[:len(d)] != own[n - 1:n - 1 + len(d)]] = 9
            for i in np.argsort(d)[:5]:
                c, k = T[own[i]][0], (i - off[own[i]]) * 5; y = V[c]; f = [np.sqrt(np.mean((y[j:j + 200] - x[s:s + 200]) ** 2)) for j in range(max(0, k - 6), k + 7) if j + 200 <= len(y)]
                if f: r.append((float(min(f)), e, c, s / 10))
        return r
    with mp.get_context("fork").Pool(5) as p: out = sorted(q for r in p.map(one, ev, chunksize=4) for q in r)
    best = {}
    for o in out: best.setdefault(o[1], o)
    print("held-out clips compared", len(best), "| best match of each, m/s:", [round(b[0], 3) for b in sorted(best.values())[:30]]); print("pairs under 0.1 m/s:", sorted({(o[1][:8], o[2][:8]) for o in out if o[0] < 0.1}))
    json.dump(sorted({o[2] for o in out if o[0] < 0.1}), open("/home/nvidia/hact/p/own/same_recording.json", "w"))
