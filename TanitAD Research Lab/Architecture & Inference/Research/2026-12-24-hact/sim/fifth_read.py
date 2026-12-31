import glob, json, sys
import numpy as np
R = [json.loads(l) for f in glob.glob(sys.argv[1]) for l in open(f)]; n = len(R); g = lambda k, q: np.array([r[k][q] for r in R])
print("scenes", n, "plans", n * 149)
for q in ("nc", "dac", "ttc", "ep", "c", "ddc", "pdms"):
    a, b = g("A", q), g("B", q); d = b - a; print(f"{q:5s} mean recorded {a.mean():.4f} with rule {b.mean():.4f} | plans changed {100 * (np.abs(d) > 1e-6).mean():.2f} % (better {100 * (d > 1e-6).mean():.2f}, worse {100 * (d < -1e-6).mean():.2f}) | scenes touched {100 * (np.abs(d) > 1e-6).any(1).mean():.1f} %")
a, b = g("A", "pdms"), g("B", "pdms"); pick = b.argmax(1); print("best plan by the rule's scores loses, by the recorded ones, %.4f on average" % (a.max(1) - a[np.arange(n), pick]).mean())
