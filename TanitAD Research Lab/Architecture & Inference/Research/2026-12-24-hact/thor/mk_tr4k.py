"""mk_tr4k.py: a pack of about 4,000 TRAINING scenes (whole logs, drawn at random, seed 0), same columns as the training pack. For one question only: how good are the picks on scenes the arms were trained on? Reading only; nothing is trained or chosen on it."""
import numpy as np
W = "/home/nvidia/hact/work2"; z = np.load(f"{W}/pack2_train.npz"); log = z["log"].astype(str); u = np.unique(log); r = np.random.default_rng(0).permutation(u); n = {l: (log == l).sum() for l in u}; k, c = [], 0
for l in r:
    if c >= 4000: break
    k.append(l); c += n[l]
w = np.flatnonzero(np.isin(log, k)); np.savez(f"{W}/pack2_tr4k.npz", **{q: (z[q][w] if z[q].ndim and len(z[q]) == len(log) else z[q]) for q in z.files}); print("scenes", len(w), "logs", len(k), "cities", np.unique(z["city"][w].astype(str), return_counts=True))
