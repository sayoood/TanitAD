"""prog1.py ARM ...: exploratory, stored picks on D only. Which part of the belief about progress costs points: how far the reference driver gets, or how far a plan gets along the route."""
import sys, numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_1b5ed2857ee7/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
from tanitad.models import hact2 as M
import torch
z = np.load(f"{H}/work2/pack2_d.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
log = P["log"].astype(str); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); t = P["terms"].astype(np.float64); i = np.arange(len(t))
true = np.stack([t[..., 1], t[..., 0], t[..., 2], P["ddc"], t[..., 4]], -1); ref = z["ref"].astype(np.float64); tp = z["prog"].astype(np.float64); v0 = z["v0"]
def rule(u):
    dac, nc, ttc, ddc, ep = np.moveaxis(u.astype(np.float64), -1, 0)
    return np.where(fin, nc * dac * (5 * ttc + 5 * ep + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - ddc) + .05 * k0, -1e9)
f = lambda d, w=slice(None): "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(d[w], log[w]))
ep_of = lambda r, q: np.where(np.maximum(q, r[:, None]) > 5, np.maximum(q, 0) / np.maximum(np.maximum(q, r[:, None]), 1e-9), 1.0)
print("bins", M.BINS, M.BIN_M, "| the rule from the true two distances gives the true EP: largest gap", np.nanmax(np.abs(np.where(fin, ep_of(ref, tp) - t[..., 4], 0))), "share over 0.01", float((np.abs(ep_of(ref, tp) - t[..., 4])[fin] > .01).mean()))
c = (np.arange(M.BINS) + .5) * M.BIN_M
for a in sys.argv[1:]:
    q = np.load(f"{H}/work2/infer/{a}_d.npz"); assert np.array_equal(q["token"], P["token"]); u = q["sub"].astype(np.float64); pr = q["p_ref"].astype(np.float64); pp = q["prog"].astype(np.float64)
    B = lambda p, x: np.concatenate([M.ref_belief_ep(torch.tensor(p[j:j + 512]), torch.tensor(x[j:j + 512])).numpy() for j in range(0, len(p), 512)])
    m = pr @ c; e = m - ref; base = R2.values(P, rule(u).argmax(1)); pick = rule(u).argmax(1)
    print(f"== {a}: PDMS {base['PDMS'].mean():.2f} EP {base['EP'].mean():.2f} | reference distance: true mean {ref.mean():.2f} m, error {np.abs(e).mean():.2f} m, bias {e.mean():+.2f}, spread of the belief {np.sqrt((pr * (c - m[:, None]) ** 2).sum(1)).mean():.2f} | plan progress error {np.abs(pp - tp)[fin].mean():.2f} m, bias {(pp - tp)[fin].mean():+.2f}, of the pick {np.abs(pp - tp)[i, pick].mean():.2f} {(pp - tp)[i, pick].mean():+.2f}")
    for n, x in (("own two beliefs, rebuilt", B(pr, pp)), ("true reference distance", ep_of(ref, pp)), ("true progress of the plans", B(pr, tp)), ("both", ep_of(ref, tp)), ("mean of the belief in place of the belief", ep_of(m, pp))):
        v = u.copy(); v[..., 4] = x; r = R2.values(P, rule(v).argmax(1)); print(f"   {n}: PDMS {r['PDMS'].mean():.2f} {f(r['PDMS'] - base['PDMS'])} EP {r['EP'].mean():.2f} TTC {r['TTC'].mean():.2f} NC {r['NC'].mean():.2f}")
    lost = np.where((base["PDMS"] > 0), 5 / 12 * (100 - base["EP"]), 0); g = tp[i, pick]
    for n, grp in (("speed", [("0-1", v0 < 1), ("1-5", (v0 >= 1) & (v0 < 5)), ("5-10", (v0 >= 5) & (v0 < 10)), ("10+", v0 >= 10)]), ("reference goes on average", [("under 5 m", ref < 5), ("5-15", (ref >= 5) & (ref < 15)), ("15-30", (ref >= 15) & (ref < 30)), ("30-45", (ref >= 30) & (ref < 45)), ("over 45", ref >= 45)]), ("pick against reference", [("shorter by over 10 m", g < ref - 10), ("5-10 m", (g >= ref - 10) & (g < ref - 5)), ("2-5 m", (g >= ref - 5) & (g < ref - 2)), ("within 2 m or longer", g >= ref - 2)]), ("belief against truth", [("reference over by 5 m", e > 5), ("within 5", np.abs(e) <= 5), ("under by 5", e < -5)])):
        print(f"   lost to progress alone {lost.mean():.2f}, by {n}:", " | ".join(f"{k} {lost[w].sum() / len(lost):.2f} in {100 * w.mean():.0f} %, error {np.abs(e[w]).mean():.1f} m bias {e[w].mean():+.1f}" for k, w in grp))
    s = ref > 5; print("   picked EP over scenes with a reference over 5 m: %.2f; the true best safe plan's %.2f" % (base["EP"][s].mean(), 100 * np.where(fin & (t[..., 0] * t[..., 1] * t[..., 2] >= 1), t[..., 4], -1).max(1)[s].mean()))
