"""dirw.py ARM[+ARM] ... : exploratory, reading only. Weight of distance kept (5, 15) with weight of the direction belief q in the rule; against the planner and PL on D and R1. A pair is the mean of the two heads' scores."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
from concurrent.futures import ProcessPoolExecutor
def one(c):
    s, A = c; z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); log = P["log"].astype(str)
    U = [np.load(f"{H}/work2/infer/{x}_{s}.npz")["sub"].astype(np.float64) for x in A.split("+")]; pl = R2.values(P, R1.pick(P["key"], None)); q0 = [R2.values(P, R1.pick(P["key"], np.load(f"{H}/work2/infer/PL{i}_{s}.npz")["res"])) for i in (0, 1)]; PL = {k: (q0[0][k] + q0[1][k]) / 2 for k in pl}
    sc = lambda u, w, q: u[..., 1] * u[..., 0] * (w * u[..., 2] + 5 * u[..., 4] + 2) / 12 - .05 * P["off_cmd"] - q * (1 - u[..., 3]) + .05 * k0
    f = lambda w, q: R2.values(P, np.where(fin, np.mean([sc(u, w, q) for u in U], 0), -1e9).argmax(1)); b = f(5, .05); t = [f"{s} {A} built-in {b['PDMS'].mean():.2f}"]; g = lambda x: "%+.2f [%+.2f, %+.2f]%s" % (*(r := R2.boot(x, log)), "" if r[1] <= 0 <= r[2] else "*")
    for w in (5, 10, 15):
        for q in (.05, .1, .2, .4):
            v = f(w, q); t.append(f"   w {w:2d} q {q:.2f} PDMS {v['PDMS'].mean():.2f} {g(v['PDMS'] - b['PDMS'])} | TTC {g(v['TTC'] - b['TTC'])} vs PL {g(v['TTC'] - PL['TTC'])} | direction {g(v['direction'] - b['direction'])} vs planner {g(v['direction'] - pl['direction'])} | NC vs PL {g(v['NC'] - PL['NC'])} | EP {g(v['EP'] - b['EP'])} | cmd vs planner {g(v['command'] - pl['command'])}")
    return "\n".join(t)
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        for t in ex.map(one, [(s, a) for a in sys.argv[1:] for s in ("d", "r1s0")]): print(t, flush=True)
