"""EXPLORATORY, post hoc: gain by recording, known against new recordings; and the after-training gradient census from the optimiser state."""
import re, numpy as np, torch
exec(open("/home/nvidia/hact/diag2_read.py").read().split("for s, tag in")[0])
rec = lambda l: np.array([re.match(r"(.*?_veh-\d+)", x).group(1) for x in l.astype(str)])
tr = rec(np.load(f"{W}/pack_train.npz")["log"]); known = set(tr); print("train recordings", len(known), "logs 305")
def gain(s, r):
    P = np.load(f"{W}/pack_{s}.npz"); I = np.load(f"{W}/infer/{r}_{s}.npz"); b, ok = std(P["key"]); pd = pdms(P["terms"]); i = np.arange(len(pd)); pk = P["pick"]
    return pd[i, np.where(ok, b + I["res"].astype(np.float64).sum(-1), -np.inf).argmax(1)] - pd[i, pk], np.where(ok, pd, -1).max(1) - pd[i, pk], P["log"].astype(str)
for s in ("r2",):
    for fam in "AB":
        g = (gain(s, fam + "0")[0] + gain(s, fam + "1")[0]) / 2; _, room, log = gain(s, fam + "0"); k = np.isin(rec(log), list(known))
        for n, m in (("recording also in train", k), ("recording new", ~k)): print(s, fam, n, "scenes", int(m.sum()), "logs", len(set(log[m])), "gain", boot(g[m], log[m]), "room", round(room[m].mean(), 2), "share", round(g[m].mean() / room[m].mean(), 3))
for fam in "AB":
    g = np.mean([gain(s, fam + t)[0] for s in ("r1s0", "r1s1") for t in "01"], 0); room, log = gain("r1s0", fam + "0")[1:]; R = rec(log)
    print("r1", fam, {q: (int((R == q).sum()), round(g[R == q].mean(), 2), round(room[R == q].mean(), 1)) for q in sorted(set(R))})
import sys; sys.path.insert(0, "/home/nvidia/hact/tree_fe18671e6043/stack"); sys.path.insert(0, "/home/nvidia/hact/tree_fe18671e6043/stack/scripts")
for r in ("A0", "A1", "B0", "B1", "X0"):
    c = torch.load(f"/home/nvidia/hact/runs/{r}/ckpt.pt", map_location="cpu", weights_only=False); o = next(c[k] for k in c if "opt" in k.lower()); st = o["state"]; n = sum(len(g["params"]) for g in o["param_groups"])
    z = [i for i, v in st.items() if float(v["exp_avg_sq"].abs().sum()) == 0]; print(r, "keys", [k for k in c][:9], "optimised tensors", n, "with state", len(st), "never moved", len(z))
