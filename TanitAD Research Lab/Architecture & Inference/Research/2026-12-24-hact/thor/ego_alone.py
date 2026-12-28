"""ego_alone.py: beside card H-HACT2-22 (no marks): the same reads 1, 2 and 4 for HAct 2 without the planner (plans through its own goals and fixed shapes, price 1.2; model Bf0, stored by free_d.py) against the echo, on D."""
import glob, json
import numpy as np
from ego_copy import KN, O, W, sc
from ego_read import boot, corr
P = {k: v for k, v in np.load(W + "pack2_d.npz").items() if k in ("log", "v0", "log_xy", "log_ok")}; log = P["log"].astype(str); z = np.load(O + "../freed_read.npz"); nm = [str(x) for x in z["names"]]; e = np.load(O + "echo.npz"); echo, keep = e["echo"].astype(float), e["keep"].astype(float)
s = [np.load(f) for f in sorted(glob.glob(O + "score?.npz"))]; o = np.argsort(np.concatenate([q["rows"] for q in s])); Y = np.concatenate([q["Y"] for q in s])[o].astype(float); E, C = sc(Y[:, 1]), sc(Y[:, 2]); hum = P["log_xy"][:, KN].astype(float); good = P["log_ok"][:, KN].all(1); v = P["v0"].astype(float); out = {}
print("forms", nm); say = lambda t, x: (out.__setitem__(t, x), print(f"{t:72s} {x}"))
say("echo, points", boot(log, lambda r: E[r].mean())); say("keeping on, points", boot(log, lambda r: C[r].mean())); off = good & (np.linalg.norm(hum[:, 5] - keep[:, 5], axis=1) >= 3); hv = np.linalg.norm(P["log_xy"][:, 7] - P["log_xy"][:, 6], axis=1) / .5; go = lambda a: np.linalg.norm(a[:, 5], axis=1); last = lambda a: np.linalg.norm(a[:, 5] - a[:, 4], axis=1)
start, stay, stop, on = good & (v < .5) & (go(hum) >= 3), good & (v < .5) & (go(hum) < .5), good & (v > 3) & (hv < .5), good & (v > 3) & (hv > 3)
for k in [q for q in nm if q.startswith("F ")][-1:] + ["adopted"]:
    i = nm.index(k); a = z["plans"][:, i].astype(float); S = sc(z["terms"][:, i].astype(float)); d, h = a[:, 5] - echo[:, 5], hum[:, 5] - echo[:, 5]; k = ("without the planner, " if k[0] == "F" else "with the planner (Bf0), ")
    say(k + "minus echo, points", boot(log, lambda r: (S[r] - E[r]).mean())); say(k + "minus echo where keeping on is wrong", boot(log, lambda r: (S[r] - E[r]).mean(), off))
    for x, t in ((0, "ahead"), (1, "side")): say(k + f"off the echo against the driver, correlation, {t}", boot(log, corr(d[:, x], h[:, x]), good))
    for t, m, y in (("starts picked", start, go(a) >= 2), ("leaves although the driver stays", stay, go(a) >= 2), ("stops picked", stop, last(a) < 1), ("stops although the driver drives on", on, last(a) < 1)): say(k + f"{t} (n {int(m.sum())})", boot(log, lambda r: y[r].mean(), m))
json.dump(out, open(O + "ego_alone.json", "w"), indent=1); print("ZZEGOALONE done")
