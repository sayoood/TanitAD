"""EXPLORATORY, post hoc: progress is 0 for unsafe plans by the benchmark's rule. Rank safe plans by length; rebuild the expected score from separate parts."""
import numpy as np
W = "/home/nvidia/hact/work"
exec(open("/home/nvidia/hact/diag2_read.py").read().split("for s, tag in")[0])
def load(s):
    P = {k: v for k, v in np.load(f"{W}/pack_{s}.npz").items() if k in ("token", "key", "terms", "log", "fan", "pick")}
    b, ok = std(P["key"]); T = P["terms"].astype(np.float64); F = P["fan"].astype(np.float64)
    seg = np.linalg.norm(np.diff(F, axis=2, prepend=0.0), axis=-1); L = seg[:, :, :6].sum(-1)      # to 4 s
    return dict(b=b, ok=ok, T=T, L=L, pd=pdms(T), log=P["log"].astype(str), pick=P["pick"], i=np.arange(len(T)), S={r: np.load(f"{W}/infer/{r}_{s}.npz")["sub"].astype(np.float64) for r in ("A0", "A1", "B0", "B1")},
                R={r: np.load(f"{W}/infer/{r}_{s}.npz")["res"].astype(np.float64).sum(-1) for r in ("A0", "A1", "B0", "B1")})
D = {s: load(s) for s in ("r1s0", "r1s1", "r2")}
for s in ("r1s0", "r2"):
    d = D[s]; safe = d["ok"] & (d["T"][..., 0] * d["T"][..., 1] > .999)
    print(s, "safe plans per scene", round(safe.sum(1).mean(), 1), "| inside safe plans: rank corr with true EP: plan length", rho(d["L"], d["T"][..., 4], safe), "| EP head A0", rho(d["S"]["A0"][..., 4], d["T"][..., 4], safe), "B0", rho(d["S"]["B0"][..., 4], d["T"][..., 4], safe), "| base key", rho(np.where(d["ok"], d["b"], 0), d["T"][..., 4], safe))
    for r in ("A0", "B0"):
        q = (d["S"][r][..., 0] * d["S"][r][..., 1])[d["ok"]]; y = (d["T"][..., 0] * d["T"][..., 1])[d["ok"]]; e = np.quantile(q, np.linspace(0, 1, 9)); k = np.clip(np.searchsorted(e, q, "right") - 1, 0, 7)
        print("   calibration", r, "predicted safe", [round(q[k == j].mean(), 2) for j in range(8)], "true", [round(y[k == j].mean(), 2) for j in range(8)])
def val(f, s): d = D[s]; return d["pd"][d["i"], np.where(d["ok"], f(d), -np.inf).argmax(1)]
def show(n, f):
    b1 = (val(lambda d: d["b"], "r1s0") + val(lambda d: d["b"], "r1s1")) / 2; b2 = val(lambda d: d["b"], "r2")
    v1 = (val(f, "r1s0") + val(f, "r1s1")) / 2; v2 = val(f, "r2"); print(n.ljust(58), "R1", boot(v1 - b1, D["r1s0"]["log"]), "| R2", boot(v2 - b2, D["r2"]["log"]), flush=True)
m = lambda d, runs: np.mean([d["S"][r] for r in runs], 0)
def lref(d, S):                                       # the scene's reference length, from the EP head on plans it believes safe
    ps = S[..., 0] * S[..., 1] * d["ok"]; ep = np.clip(S[..., 4] / np.maximum(S[..., 0] * S[..., 1], .05), .02, 1); w = ps ** 4 * (ep < .97) + 1e-6
    return (w * d["L"]).sum(1, keepdims=True) / (w * ep).sum(1, keepdims=True)
def expd(d, runs, g=1.0, truelref=False):
    S = m(d, runs); r = lref(d, S); ep = np.minimum(1, d["L"] / np.maximum(r, 1.0)); return 100 * (S[..., 0] * S[..., 1]) ** g * (5 * ep + 5 * S[..., 2] + 2) / 12
print("== ceilings (true labels, not usable at inference)")
show("true safety + TTC, then longest plan", lambda d: d["T"][..., 0] * d["T"][..., 1] * (d["T"][..., 2] * 1000 + d["L"]))
show("true safety, base ranking", lambda d: (d["T"][..., 0] * d["T"][..., 1] * d["T"][..., 2]) * 1000 + np.where(d["ok"], d["b"], 0))
print("== separate safety and progress (predicted)")
for runs in (["A0", "A1"], ["B0", "B1"]):
    for g in (1.0, 2.0, 4.0):
        show("+".join(runs) + f" safety^{g:g} x (progress by length, TTC)", lambda d, runs=runs, g=g: expd(d, runs, g))
        show("+".join(runs) + f" base + residual + 0.1 x that, ^{g:g}", lambda d, runs=runs, g=g: d["b"] + np.mean([d["R"][r] for r in runs], 0) + .1 * expd(d, runs, g))
