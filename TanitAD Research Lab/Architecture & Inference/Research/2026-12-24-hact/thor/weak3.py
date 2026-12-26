"""Can the picks follow the command, keep the traffic direction and stay nearer to the human at no cost in score? And what do the missing progress points depend on? R1 (extras complete) and what is there of R2."""
import sys, glob, pickle, numpy as np
H = "/home/nvidia/hact/"; T = open(H + "TREE_NT").read().strip(); L = "/home/nvidia/r8ns/nt/launch_tree_r10rl_b941030da7dc/stack"; sys.path[:0] = [T + "/stack", T + "/stack/scripts", L]
import hact_read as R
from tanitad.eval import r10rl_families as F
EV = np.array([.5, 1, 1.5, 2, 2.5, 3, 3.5, 4])
def extras(s):
    E = {}
    for f in glob.glob(H + f"work2/ex/{s}/*.pkl"):
        with open(f, "rb") as h:
            while True:
                try: r = pickle.load(h); E[r["t_us"]] = r
                except (EOFError, pickle.UnpicklingError): break
    return E
from tanitad.models.hact import resample_matrix
M = resample_matrix().double().numpy()
for s in sys.argv[1:]:
    P = np.load(H + f"work/pack_{s}.npz"); E = extras(s); w = np.array([int(t) in E for t in P["t_us"]]); idx = np.flatnonzero(w); n = len(idx); X = [E[int(P["t_us"][i])] for i in idx]
    t = P["terms"][idx].astype(np.float64); key = P["key"][idx]; ok = np.isfinite(key); pd = R.TR_pdms(t); fan = P["fan"][idx].astype(np.float64); hum = P["human"][idx].astype(np.float64); cmd = P["cmd"][idx]; j = np.arange(n)
    p8 = (M @ fan)[:, :, :8]                                                      # 0.5 .. 4 s
    ddc = np.stack([x["ddc2"] for x in X]) / 2; prog = np.stack([x["prog"] for x in X]).astype(np.float64); ref = np.array([x["prog_ref"] * x["mult_ref"] for x in X], np.float64)
    cls = F.plan_classes(p8.reshape(-1, 8, 2)).reshape(n, 149); turn = (cmd == F.LEFT) | (cmd == F.RIGHT); adh = np.where(turn[:, None], cls == cmd[:, None], True); hcls = F.plan_classes(hum[:, :, :2])
    dist = np.linalg.norm(p8[:, :, 7] - hum[:, None, 7, :2], axis=-1); pb = np.where(ok, pd, -9)
    I = [np.load(H + f"work/infer/PL{q}_{s}.npz")["res"][idx].astype(np.float64).sum(-1) for q in "01"]; z = R.std64(key); sel = lambda v: np.where(ok, v, -1e9).argmax(1)
    def line(nm, p): print(f"  {nm:44s} score {100 * pd[j, p].mean():6.2f} | follows the turn command {100 * adh[j, p][turn].mean():5.1f} % | traffic direction {100 * ddc[j, p].mean():6.2f} | end off the human {dist[j, p].mean():.2f} m | EP {100 * t[j, p, 4].mean():.2f}")
    print("==", s, n, "scenes,", int(turn.sum()), "with a turn command; the human follows it in %.1f %%" % (100 * (hcls == cmd)[turn].mean()))
    line("planner", sel(z)); pl = [sel(z + i) for i in I]; line("HAct PL seed 0", pl[0]); line("HAct PL seed 1", pl[1]); line("best plan by score", pb.argmax(1))
    for a, b, c in ((.05, .05, 0), (.1, .1, 0), (.05, .05, .01), (.05, .05, .02), (.05, .05, .04), (0, 0, .02)):
        line(f"best by score - {a} command - {b} direction - {c}/m", np.where(ok, pd - a * ~adh - b * (1 - ddc) - c * np.minimum(dist, 10), -9).argmax(1))
    for a, b in ((.25, .5), (.5, .5), (1, 1), (2, 2)): q = [sel(z + i - a * ~adh - b * (1 - ddc)) for i in I]; line(f"PL seed 0, true rule terms at {a}, {b}", q[0]) if a != 1 else (line("PL seed 0, command rule only (needs no label)", sel(z + I[0] - 1.0 * ~adh)), line("PL seed 1, command rule only", sel(z + I[1] - 1.0 * ~adh)), line(f"PL seed 0, true rule terms at {a}, {b}", q[0]))
    # progress: what is lost, and what would explain it
    p = pl[0]; m = t[j, p, 0] * t[j, p, 1] > 0; e = t[j, p, 4]; far = ref > 5; pr = prog[j, p]
    print("  EP lost at the pick, points of EP: total %.2f; failed plans %.2f; plan shorter than the reference %.2f" % (100 * (1 - e).mean(), 100 * ((1 - e) * ~m).mean(), 100 * ((1 - e) * m).mean()))
    q = np.minimum(pr / np.maximum(ref, 5), 9); print("  pick / reference progress, scenes with reference over 5 m: quantiles", np.percentile(q[far & m], [10, 25, 50, 75, 90]).round(2), "| human / reference", np.percentile((np.linalg.norm(np.diff(hum[:, :, :2], axis=1, prepend=0 * hum[:, :1, :2]), axis=-1).sum(1) / np.maximum(ref, 5))[far], [10, 25, 50, 75, 90]).round(2))
    v0 = P["v0"][idx].astype(np.float64); A = np.stack([np.ones(n), v0, v0 ** 2, P["a0"][idx]], 1); h2 = np.arange(n) % 2 == 0; f = np.empty(n)
    for a, b in ((h2, ~h2), (~h2, h2)): f[b] = A[b] @ np.linalg.lstsq(A[a], ref[a], rcond=None)[0]
    print("  reference progress: spread %.1f m; explained by the car's speed alone R2 %.2f, typical error %.1f m; the human's own distance as a guess: %.1f m" % (ref.std(), 1 - ((f - ref) ** 2).mean() / ref.var(), np.abs(f - ref).mean(), np.abs(np.linalg.norm(np.diff(hum[:, :, :2], axis=1, prepend=0 * hum[:, :1, :2]), axis=-1).sum(1) - ref).mean()))
    # when do the picks fail?
    for k, nm in (("t_nc", "collision"), ("t_ttc", "too close"), ("t_dac", "off the road")): v = np.stack([x[k] for x in X])[j, p]; v = v[v < 255] / 10; print("  ", nm, len(v), "picks; within 2 s", int((v <= 2).sum()), "after 2 s", int((v > 2).sum()))
