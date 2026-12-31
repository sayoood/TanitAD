"""How noisy is one dose reading, and is the noise the batch? PARTIAL run, no outcome. ratio = share / (1 - share) / w."""
import math, random, re, statistics as st, subprocess
def rows(t):
    o = []
    for l in re.split(r'(?="step": )', t):
        d = dict(re.findall(r'"(\w+)": ([-0-9.e]+)', l))
        if "step" in d and "dcb_share_read" in d: o.append((int(d["step"]), float(d["dcb_w_before"]), float(d["dcb_share_read"])))
    return o
new = rows(open(__file__.replace("dose_noise.py", "dcb_rows_run2_to_19000.txt"), encoding="utf-8").read())
P = "FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-05-r10bev-build/amendment2/dcb_rows_full_nt-r10bev-s0.txt"
old = rows(subprocess.run(["git", "-C", "C:/Users/Admin/tanitad-push", "show", "c325d4d5:" + P], capture_output=True, text=True, encoding="utf-8").stdout)
r = lambda w, s: s / (1 - s) / w * 1000
A, B = {s: r(w, x) for s, w, x in old}, {s: r(w, x) for s, w, x in new}
def rank(v): return [sorted(v).index(x) for x in v]
def pear(a, b):
    ma, mb = st.mean(a), st.mean(b); return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
m = [s for s in sorted(A) if s in B and s >= 13500]; a, b = [A[s] for s in m], [B[s] for s in m]
print("step  old(w 49.4)  new   (ratio per unit weight x1000)"); [print(s, f"{A[s]:8.2f} {B[s]:8.2f}") for s in m]
rho = pear(rank(a), rank(b)); random.seed(0); n = 20000; p = sum(pear(rank(a), rank(random.sample(b, len(b)))) >= rho for _ in range(n)) / n
print(f"n {len(m)} pearson {pear(a, b):.2f} spearman {rho:.2f} permutation p {p:.4f}; mean ratio old {st.mean(a):.2f} new {st.mean(b):.2f}")
sh = [x for s, w, x in new if s >= 13500]; sd = st.stdev(sh); c = [x - st.mean(sh) for x in sh]
print(f"share new: n {len(sh)} mean {st.mean(sh):.4f} sd {sd:.3f}; SE of a 23-reading mean {sd / math.sqrt(23):.3f}; next reading 19500: old ratio {A[19500]:.2f}")
for t in (0.08, 0.10, 0.12, 0.137):
    f = lambda k, N: sum(not 0.05 <= t + sum(random.choices(c, k=k)) / k <= 0.15 for _ in range(N)) / N
    print(f"true share {t}: P(INVALID-DOSE) {f(23, 40000):.2f} at 1 batch per reading, {f(92, 10000):.2f} at 4")
