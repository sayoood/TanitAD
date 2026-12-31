"""clips8.json: the six strictly unbroken recordings of clips.json and the longest unbroken one of each city that has none among them (ties: the first by name)."""
import csv, glob, json, pickle, os, numpy as np
H = "/home/nvidia/hact/work_nt/"; O = "/home/nvidia/hact/video/"; z = np.load(H + "pack_nts0.npz"); tok, log, t = z["token"].astype(str), z["log"].astype(str), z["t_us"]; six = [c for c in json.load(open(O + "clips.json")) if c["gaps"] == 0]; T = "/home/nvidia/r8ns/navtest/nsdata/openscene/navsim_logs/test/"
city = {g: pickle.load(open(T + g + ".pkl", "rb"))[0]["map_location"] for g in np.unique(log)}; have = {city[c["log"]] for c in six}; rd = lambda p: {r["token"]: float(r["score"]) * 100 for r in csv.DictReader(open(p)) if len(r.get("token", "")) == 16}; S = rd(H + "official2/Tf0_nts0.csv"); X = z["terms"].astype(float); P = 100 * X[..., 0] * X[..., 1] * (5 * X[..., 4] + 5 * X[..., 2] + 2 * X[..., 3]) / 12; more = []
for q in sorted(set(city.values()) - have):
    R = []
    for g in sorted(k for k, v in city.items() if v == q):
        j = np.flatnonzero(log == g); j = j[np.argsort(t[j])]; R += np.split(j, np.flatnonzero(np.abs(np.diff(t[j]) - 500000) > 60000) + 1)
    n = max(map(len, R)); print(q, "longest", n, "how many of that length", sum(len(r) == n for r in R), "next", sorted(map(len, R))[-4:]); r = next(r for r in R if len(r) == n); a = np.array([S[x] for x in tok[r]]); p = P[r, z["pick"][r]]
    more.append({"log": str(log[r[0]]), "n": n, "gaps": 0, "rows": [int(x) for x in r]}); print(more[-1]["log"], "HAct 2", round(a.mean(), 1), "planner", round(p.mean(), 1), "zeros", int((a < 1).sum()), int((p < 1).sum()), "v", z["v0"][r].min().round(1), z["v0"][r].max().round(1), "cmd", np.bincount(z["cmd"][r], minlength=4))
json.dump(six + more, open(O + "clips8.json", "w"))
