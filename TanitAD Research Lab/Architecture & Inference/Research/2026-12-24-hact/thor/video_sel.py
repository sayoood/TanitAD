"""The clips: every navtest recording with an unbroken run of at least 40 scenes (rule of 2026-10-21, older than any HAct model; a run breaks where the step is over 3 x the recording's median step). All of them are shown."""
import csv, json, numpy as np
H = "/home/nvidia/hact/work_nt/"; z = np.load(H + "pack_nts0.npz"); tok, log, t = z["token"].astype(str), z["log"].astype(str), z["t_us"]
rd = lambda p: {r["token"]: float(r["score"]) * 100 for r in csv.DictReader(open(p)) if len(r.get("token", "")) == 16}
S = {k: rd(H + p) for k, p in (("Tf0", "official2/Tf0_nts0.csv"), ("PL0", "official/PL0_nts0.csv"))}; T = z["terms"].astype(float); P = 100 * T[..., 0] * T[..., 1] * (5 * T[..., 4] + 5 * T[..., 2] + 2 * T[..., 3]) / 12; ix = np.arange(len(tok))
print("all of navtest: planner's own pick", round(P[ix, z["pick"]].mean(), 2), {k: round(float(np.mean([v[x] for x in tok])), 2) for k, v in S.items()}); C = []
for g in np.unique(log):
    j = np.flatnonzero(log == g); j = j[np.argsort(t[j])]; d = np.diff(t[j]) / 1e6; m = np.median(d) if len(d) else 0; r = max(np.split(j, np.flatnonzero(d > 3 * m) + 1), key=len)
    if len(r) < 40: continue
    a, q, p, dt = np.array([S["Tf0"][x] for x in tok[r]]), np.array([S["PL0"][x] for x in tok[r]]), P[r, z["pick"][r]], np.diff(t[r]) / 1e6
    C.append({"log": str(g), "n": len(r), "seconds": round(float((t[r[-1]] - t[r[0]]) / 1e6), 1), "gaps": int((dt > .6).sum()), "Tf0": round(float(a.mean()), 1), "PL": round(float(q.mean()), 1), "planner": round(float(p.mean()), 1), "zeros": [int((a < 1).sum()), int((q < 1).sum()), int((p < 1).sum())], "better than planner / worse": [int((a > p + .5).sum()), int((a < p - .5).sum())], "cmd L S R ?": np.bincount(z["cmd"][r], minlength=4).tolist(), "v": [round(float(z["v0"][r].min()), 1), round(float(z["v0"][r].max()), 1)], "rows": [int(x) for x in r]})
json.dump(C, open("/home/nvidia/hact/video/clips.json", "w")); [print({k: v for k, v in c.items() if k != "rows"}) for c in C]
