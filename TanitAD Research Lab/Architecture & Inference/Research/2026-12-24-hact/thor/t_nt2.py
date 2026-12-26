"""Checks of the final-arm choice and the careful rule. t_nt2.py (on Thor, no card needed)"""
import sys, numpy as np
sys.path.insert(0, "/home/nvidia/hact"); sys.argv = ["x"]
import nt2_bar3 as B, nt2_careful as C
ok = {"PDMS": (.1, -.1, .3), "TTC": (.8, .4, 1.2), "NC": (0, -.1, .1), "DAC": (0, -.1, .1), "direction": (.5, .3, .8)}
ch = lambda **k: B.careful({**ok, **k})
R = [("careful holds", ch(), True), ("score lower", ch(PDMS=(-.01, -.2, .2)), False), ("score exactly level", ch(PDMS=(0., -.2, .2)), True), ("distance not separated", ch(TTC=(.3, -.01, .6)), False), ("collisions worse", ch(NC=(-.2, -.3, -.01)), False), ("road worse", ch(DAC=(-.2, -.3, -.01)), False), ("direction worse", ch(direction=(-.2, -.3, -.01)), False),
     ("two .2", B.two((.2, .01, .4)), True), ("two .19", B.two((.19, .1, .3)), False), ("two open", B.two((.3, 0., .6)), False), ("bar3", B.bar3((1., .1, 2), (-.3, -.9, .1)), True), ("bar3 R1 worse", B.bar3((1.5, .1, 2), (-.3, -.9, -.1)), False), ("bar3 .99", B.bar3((.99, .1, 2), (0, 0, 0)), False)]
r = np.random.default_rng(0); sub = r.random((4, 7, 5)).astype(np.float32); res = r.normal(size=(4, 7, 3)); u = sub.astype(float); rule = lambda w, q: u[..., 1] * u[..., 0] * (w * u[..., 2] + 5 * u[..., 4] + 2) / 12 - q * (1 - u[..., 3])
base = res.copy(); base[..., 0] = 4.5 * rule(5, .05); keep = base.copy(); out = C.careful(base, sub, 4.5)
R += [("careful equals the rule with 15 and 0.20", bool(np.abs(out[..., 0] - 4.5 * rule(15, .2)).max() < 1e-12), True), ("input left alone, other columns kept", bool((base == keep).all() and (out[..., 1:] == keep[..., 1:]).all()), True)]
import os                                                                      # on real stored scores: the careful file is the rule read directly from the beliefs, up to the head's own comfort belief (at most 2/12 of a point of the score)
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1
for s in ("d", "r1s0"):
    P = np.load(f"{H}/work2/pack2_{s}.npz"); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0)
    for n in ("Ma0", "Na0"):
        f = f"{H}/work2/infer/{n}c_{s}.npz"
        if not os.path.exists(f): R.append((f"{f} is there", False, True)); continue
        q = np.load(f); z = np.load(f"{H}/work2/infer/{n}_{s}.npz"); u = q["sub"].astype(float); m = u[..., 1] * u[..., 0]; g = lambda w, k: 4.5 * (m * (w * u[..., 2] + 5 * u[..., 4] + 2) / 12 - .05 * P["off_cmd"] - k * (1 - u[..., 3]) + .05 * k0)
        r15, r5 = np.where(fin, g(15, .2), -1e9), np.where(fin, g(5, .05), -1e9); p15, p5 = R1.pick(P["key"], q["res"]), R1.pick(P["key"], z["res"]); com = (r5 - (k0 + z["res"].sum(-1)))[fin]
        same15, same5, cross = (p15 == r15.argmax(1)).mean(), (p5 == r5.argmax(1)).mean(), (p15 == p5).mean(); print(s, n, "picks as the rule read directly: careful %.4f built-in %.4f | careful picks as built-in %.3f | comfort takes %.4f to %.4f" % (same15, same5, cross, com.min(), com.max()))
        R += [(f"{n} {s} careful picks", bool(same15 > .995), True), (f"{n} {s} built-in picks", bool(same5 > .995), True), (f"{n} {s} the rule changes picks", bool(cross < .97), True), (f"{n} {s} comfort only", bool(com.min() > -1e-3 and com.max() < .751), True)]
bad = [n for n, a, b in R if a != b]; print("ZZT_NT2", len(R), "checks,", "all as expected" if not bad else f"WRONG {bad}"); sys.exit(bool(bad))
