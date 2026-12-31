"""video3: hand the 334 picks of Tp0 alone to the official scorer (same hand-over as tp_nt.py `seams`), and 20 known picks of Tf0 alone as a control. v3_seam.py make | join"""
import csv, json, os, sys, numpy as np
R = "/home/nvidia/hact/"; T = R + "tree_8f1e751356fe/"; O = R + "video3/"; F = R + "work_nt/official_free/"; X = O + "score/"; os.makedirs(X, exist_ok=True)
if sys.argv[1] == "make":
    sys.path[:0] = [T + "taniteval", T + "stack"]; from taniteval.bench.navsim.bridge import knots_to_navsim
    b = np.load(O + "beliefs.npz"); tok = b["token"].astype(str); p = b["pick"]; kn = b["fan8"][np.arange(len(p)), p].astype(np.float32); L = np.load(F + "Tf0P_nts0.seam.npz"); at = {t: i for i, t in enumerate(L["token"].tolist())}; r = np.array([at[t] for t in tok]); q = {k: L[k] for k in L.files}
    chk = np.stack([knots_to_navsim(np.asarray(a, np.float64)) for a in q["knots"][r[:20]]]).astype(np.float32); print("hand-over as before, largest difference", float(np.abs(chk - q["poses"][r[:20]]).max()))
    q["knots"], q["poses"] = q["knots"].copy(), q["poses"].copy(); q["knots"][r] = kn; q["poses"][r] = np.stack([knots_to_navsim(np.asarray(a, np.float64)) for a in kn]).astype(np.float32); q["arm"] = np.asarray("HACT_Tp0P_film"); np.savez(X + "film.seam.npz", **q)
    for k in range(4): json.dump({"tokens": tok[k::4].tolist()}, open(X + f"film_{k}.json", "w"))
    json.dump({"tokens": sorted(tok.tolist())[::17][:20]}, open(X + "known.json", "w")); print("ZZSEAM", len(tok))
else:
    rd = lambda f: {r["token"]: r for r in csv.DictReader(open(f)) if len(r.get("token", "")) == 16}
    known, old = rd(sys.argv[2]), rd(F + "Tf0P_nts0.csv"); d = max(abs(float(known[t]["score"]) - float(old[t]["score"])) for t in known); print("control, 20 known picks: scenes", len(known), "largest difference", d); assert len(known) == 20 and d < 1e-9
    a = {}; [a.update(rd(f)) for f in sys.argv[3:]]; tok = np.load(O + "beliefs.npz")["token"].astype(str); assert set(a) == set(tok), (len(a), len(tok)); w = csv.DictWriter(open(O + "Tp0P_film.csv", "w", newline=""), fieldnames=list(next(iter(a.values())))); w.writeheader(); [w.writerow(a[t]) for t in tok]; print("ZZFILMSCORES", len(a), "mean", round(100 * np.mean([float(q["score"]) for q in a.values()]), 2))
