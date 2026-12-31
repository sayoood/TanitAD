"""City of every navtest scene and its distance to the nearest scene HAct 2 trained on (first set and the further scenes). nt2_near.py WORK SCRIPTS"""
import json, multiprocessing as mp, os, sys
import numpy as np
WN, S = sys.argv[1:]; sys.path[:0] = [os.path.dirname(S), S]
import hact_data as D
W2 = "/home/nvidia/hact/work2/"
if __name__ == "__main__":
    site = D.site_of(WN + "/site.json"); N = np.load(WN + "/pack_nts0.npz"); T = [np.load(W2 + f"pack2_{s}.npz") for s in ("train", "x")]
    with mp.get_context("fork").Pool(6) as pool:
        def at(tok, log, logs):
            d = {k: v for q in pool.imap_unordered(D._places, [(l, logs) for l in sorted(set(log))]) for k, v in q.items()}
            return np.array([d[t][0] for t in tok]), np.array([d[t][1] for t in tok])
        x, c = at(N["token"].tolist(), N["log"].tolist(), site["logs"]); x0, c0 = at(sum((z["token"].tolist() for z in T), []), sum((z["log"].tolist() for z in T), []), D.NTR + "navsim_logs/trainval")
    d = D.nearest(x, c, x0, c0); np.savez(WN + "/near2.npz", token=N["token"], city=c, metres=d)
    print("ZZNT2_NEAR", json.dumps({"scenes": len(d), "trained": len(x0), "quantiles_10_50_90": np.quantile(d, [.1, .5, .9]).round(2).tolist(), "beyond_60_m": float((d >= 60).mean())}))
