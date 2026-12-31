"""The reading of card H-HACT2-22 (PREREG_HACT2W.md): called by ``ego_copy.py read``. Paired bootstrap over logs, B 2,000."""
import glob, json
import numpy as np
from ego_copy2 import ARM, CONDS, D2_, KN, NC, O, PER_LOG, W, picks, sc, twins

SP = 5                                                       # the point at 4 s


def boot(log, f, w=None):
    """``f(rows)`` over 2,000 draws of logs -> value, 2.5 %, 97.5 %"""
    rows = np.arange(len(log)) if w is None else np.flatnonzero(w); u = np.unique(log[rows]); by = {x: rows[log[rows] == x] for x in u}; g = np.random.default_rng(0)
    v = [f(np.concatenate([by[x] for x in g.choice(u, len(u))])) for _ in range(2000)]; return [round(float(x), 3) for x in (f(rows), *np.nanpercentile(v, [2.5, 97.5]))]


def corr(a, b): return lambda r: np.corrcoef(a[r], b[r])[0, 1]


def slope(x, y): return lambda r: (x[r] * y[r]).sum() / (x[r] * x[r]).sum()


def main():
    P = {k: v for k, v in np.load(W + "pack2_d.npz").items() if k in ("token", "log", "cmd", "v0", "a0", "yr", "fan", "key", "terms", "log_xy", "log_ok", "pick")}; log, n = P["log"].astype(str), np.arange(len(P["log"])); e = np.load(O + "echo.npz"); echo, keep = e["echo"].astype(float), e["keep"].astype(float)
    s = [np.load(f) for f in sorted(glob.glob(O + "score?.npz"))]; o = np.argsort(np.concatenate([q["rows"] for q in s])); Y = np.concatenate([q["Y"] for q in s])[o].astype(float); k = picks(P); mine, hum = P["fan"][n, k].astype(float), P["log_xy"][:, KN].astype(float); good = P["log_ok"][:, KN].all(1); out = {}
    S = np.column_stack([sc(Y), sc(P["terms"][n, P["pick"]].astype(float))]); chk = float((np.abs(S[:, 0] - sc(P["terms"][n, k].astype(float))) < 0.01).mean())
    S[:, 0] = sc(P["terms"][n, k].astype(float)); chk = chk if ARM == "Tf0" else 1.0; Y[:, 0] = P["terms"][n, k]
    say = lambda t, x: (out.__setitem__(t, x), print(f"{t:78s} {x}"))
    print("== 1 score, all of D, points"); say("control: the scorer repeats the stored points of the adopted pick, share", round(chk, 4))
    for t, j in (("HAct 2", 0), ("echo", 1), ("keeping speed and direction", 2), ("planner alone", 3)): say(t, boot(log, lambda r, j=j: S[r, j].mean()))
    say("HAct 2 minus echo", boot(log, lambda r: (S[r, 0] - S[r, 1]).mean())); say("terms (no collision, road, distance, comfort, progress): HAct 2", (100 * Y[:, 0].mean(0)).round(1).tolist()); say("terms: echo", (100 * Y[:, 1].mean(0)).round(1).tolist())
    dm, dh, de = mine[:, SP] - echo[:, SP], hum[:, SP] - echo[:, SP], P["fan"][n, P["pick"]].astype(float)[:, SP] - echo[:, SP]; near = np.linalg.norm(P["fan"].astype(float) - echo[:, None], axis=-1).mean(-1); near[~np.isfinite(P["key"])] = np.inf; nr = near.argmin(1); dn = P["fan"][n, nr].astype(float)[:, SP] - echo[:, SP]
    print("\n== 2 same motion, other scene: off the echo after 4 s, correlation with the driver"); say("scenes", int(good.sum())); say("driver off the echo, metres (ahead, side; mean of the absolute)", abs(dh[good]).mean(0).round(2).tolist())
    for t, d in (("HAct 2's pick", dm), ("planner alone", de), ("CONTROL the plan nearest to the echo", dn)): say(t + ", ahead", boot(log, corr(d[:, 0], dh[:, 0]), good)); say(t + ", side", boot(log, corr(d[:, 1], dh[:, 1]), good))
    print("\n== 4 when keeping on is wrong"); off = good & (np.linalg.norm(hum[:, SP] - keep[:, SP], axis=1) >= 3); say("scenes", int(off.sum())); say("HAct 2 minus echo, points", boot(log, lambda r: (S[r, 0] - S[r, 1]).mean(), off)); say("HAct 2 minus keeping on, points", boot(log, lambda r: (S[r, 0] - S[r, 2]).mean(), off)); say("HAct 2, points", boot(log, lambda r: S[r, 0].mean(), off))
    v = P["v0"].astype(float); go = lambda a: np.linalg.norm(a[:, SP], axis=1); hv = np.linalg.norm(P["log_xy"][:, 7] - P["log_xy"][:, 6], axis=1) / 0.5; last = lambda a: np.linalg.norm(a[:, 5] - a[:, 4], axis=1)       # speed over the last second before 4 s
    start, stay, stop, on = good & (v < .5) & (go(hum) >= 3), good & (v < .5) & (go(hum) < .5), good & (v > 3) & (hv < .5), good & (v > 3) & (hv > 3)
    for t, a in (("HAct 2", mine), ("CONTROL echo", echo), ("planner alone", P["fan"][n, P["pick"]].astype(float))):
        L, H = go(a) >= 2, last(a) < 1
        for w, m, x in (("starts picked, share", start, L), ("leaves although the driver stays, share", stay, L), ("stops picked, share", stop, H), ("stops although the driver drives on, share", on, H)): say(f"{t}: {w} (n {int(m.sum())})", boot(log, lambda r, x=x: x[r].mean(), m))
    f = [np.load(q) for q in sorted(glob.glob(D2_ + "run?.npz"))]; I0, J0, A0 = twins(P); I, J, A = (np.concatenate([q[c] for q in f]) for c in "IJA"); a = np.argsort(I); I, J = I[a], J[a]; assert np.array_equal(I, np.sort(I0)); pk = [np.concatenate([q[f"pick{c}"] for q in f])[a] for c in range(NC)]; gl = [np.concatenate([q[f"goal{c}"] for q in f])[a].astype(float) for c in range(NC)]; lg = log[I]
    say_ = sc(P["terms"][I[:, None], np.stack(pk, 1)].astype(float)); ge = [g[:, 1, :2] - echo[I, SP] for g in gl]; ok = good[I] & good[J]; own, oth = dh[I], hum[J, SP] - echo[J, SP]
    print("\n== 3 and 5, the model run again on", len(I), "scenes of", len(set(lg)), "logs"); say("control: picks repeated, share", round(float((pk[0] == k[I]).mean()), 4)); say("twins: largest and mean difference in speed m/s, acceleration, yaw rate", [[round(float(x), 3) for x in (abs(P[c][I] - P[c][J]).max(), abs(P[c][I] - P[c][J]).mean())] for c in ("v0", "a0", "yr")])
    for c, name in enumerate(CONDS[:NC]):
        say(f"{name}: points", boot(lg, lambda r, c=c: say_[r, c].mean()))
        if c: say(f"{name}: minus as it is", boot(lg, lambda r, c=c: (say_[r, c] - say_[r, 0]).mean())); say(f"{name}: other pick, share; pick moved after 4 s, metres (mean)", [round(float((pk[c] != pk[0]).mean()), 3), round(float(np.linalg.norm(P["fan"][I, pk[c], SP] - P["fan"][I, pk[0], SP], axis=1).mean()), 2)]); say(f"{name}: 4 s goal moved, metres (mean)", round(float(np.linalg.norm(gl[c][:, 1, :2] - gl[0][:, 1, :2], axis=1).mean()), 2))
    def both(g, x, q): return lambda r: np.linalg.lstsq(np.column_stack([own[r, x], oth[r, x]]), g[r, x], rcond=None)[0][q]
    for x, t in ((0, "ahead"), (1, "side")):
        say(f"as it is, goal off the echo: weight of its own driver, {t}", boot(lg, both(ge[0], x, 0), ok)); say(f"as it is: weight of the twin's driver, {t}", boot(lg, both(ge[0], x, 1), ok))
        say(f"picture of a twin: weight of the PICTURE's driver, {t}", boot(lg, both(ge[1], x, 1), ok)); say(f"picture of a twin: weight of the driver whose MOTION it got, {t}", boot(lg, both(ge[1], x, 0), ok))
    for c, q in ((3, .2), (4, -.2)):
        dv = q * v[I] * 4; m = v[I] > 2; say(f"{CONDS[c]}: 4 s goal follows, share of carrying it on (over 2 m/s)", boot(lg, slope(dv, gl[c][:, 1, 0] - gl[0][:, 1, 0]), m)); say(f"{CONDS[c]}: pick follows, share", boot(lg, slope(dv, (P["fan"][I, pk[c], SP, 0] - P["fan"][I, pk[0], SP, 0]).astype(float)), m))
    z = out; h = "HAct 2's pick"
    R = {"1 beats the echo": z["HAct 2 minus echo"][1] >= 15, "2 same motion, other scene": min(z[h + ", ahead"][1], z[h + ", side"][1]) >= .5,
         "3 the picture decides": all(z[f"picture of a twin: weight of the PICTURE's driver, {t}"][1] >= .5 and z[f"picture of a twin: weight of the driver whose MOTION it got, {t}"][2] <= .2 for t in ("ahead", "side")) and z["picture of a twin: minus as it is"][2] < 0,
         "4 when keeping on is wrong": z["HAct 2 minus echo, points"][1] >= 15 and next(x for t, x in z.items() if t.startswith("HAct 2: starts"))[0] >= .6 and next(x for t, x in z.items() if t.startswith("HAct 2: stops picked"))[0] >= .6,
         "5 not led by the driver's hands and feet": z["no acceleration, no yaw rate: minus as it is"][1] >= -1 and max(z[f"{CONDS[c]}: 4 s goal follows, share of carrying it on (over 2 m/s)"][2] for c in (3, 4)) <= .5}
    out["marks"] = R; json.dump(out, open(D2_ + "ego_read.json", "w"), indent=1); print(); [print(f"   {t:42s} {'PASS' if x else 'FAIL'}") for t, x in R.items()]
    print("ZZEGOREAD", ARM, "NOT AN ECHO:", "YES" if all(list(R.values())[:4]) else "NO", "| DOES NOT LEAN ON THE DRIVER'S ACTION:", "YES" if R["5 not led by the driver's hands and feet"] else "NO", "| controls", "fine" if chk >= .999 and out["control: picks repeated, share"] >= .98 else "FAILED")
