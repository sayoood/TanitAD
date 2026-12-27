"""open_sample.py FRONT.tar PICK.json OUT: the chosen moments whose 12 pictures are all in FRONT.tar -> OUT/sample.json in the form sim_prep.sh reads, and links to their recordings' frame lists."""
import collections, hashlib, json, os, sys, tarfile
front, pick, out = sys.argv[1:4]; src = os.environ["NTR"] + "/navsim_logs/trainval"; d = f"{out}/navsim_logs/trainval"; os.makedirs(d, exist_ok=True)
with tarfile.open(front, "r|") as t: have = {"/".join(m.name.split("/")[-3:]) for m in t}
logs = {h.split("/")[0] for h in have}; P = {t: v for t, v in json.load(open(pick)).items() if v[0] in logs}; T = {t: g for t, (g, f) in P.items() if set(f) <= have}; k = sorted(T)
for g in sorted(set(T.values())): p = f"{d}/{g}.pkl"; os.path.lexists(p) or os.symlink(f"{src}/{g}.pkl", p)
json.dump({"status": "FIXED", "tokens": k, "count": len(k), "token_log": T, "sha256_sorted_tokens": hashlib.sha256("\n".join(k).encode()).hexdigest(), "dropped": {"pictures_missing": len(P) - len(T)}, "recordings": len(set(T.values()))}, open(f"{out}/sample.json", "w")); print("ZZOPEN_SAMPLE", len(k), "moments of", len(set(T.values())), "recordings; pictures missing for", len(P) - len(T))
