"""MM 2026-11-29: why does the label feed hold fewer t0 objects than the metric cache's step 0 in 3 of 6 checker-control tokens?
Hypothesis: NAVSIM appends a track observed in only ONE 2 Hz frame at EVERY step (metric_cache_processor.py, start_time == end_time),
so a track first and only seen at +k*0.5 s sits in the cache at step 0 although it is absent from the t0 frame.
For each cache step-0 object missing from the label feed: is it in the DB t0 frame, and in how many of the scene's 2 Hz pickle frames 0..10?"""
import sys, os, glob, json, lzma, pickle
sys.path.insert(0, "E:/Projects/TanitAD-artifacts/agentlab/build")
import label_lib as L

d = json.load(open("E:/Projects/TanitAD-artifacts/vagt/CHECKER_CONTROL.json", encoding="utf-8"))
root = "E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits"
MC = "F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest"
PK = "F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test/"
for pt in d["per_token"]:
    if pt["n_label_agents"] == pt["cache_t0_objects"]:
        continue
    lg, tk = pt["log"], pt["token"]
    db = L.LogDB([p.replace(chr(92), "/") for p in glob.glob(root + "/**/" + lg + ".db", recursive=True)][0])
    mc = pickle.loads(lzma.decompress(open(MC + "/" + lg + "/unknown/" + tk + "/metric_cache.pkl", "rb").read()))
    r = L.build_token(db, bytes.fromhex(tk), clip=False)
    have = {int(x).to_bytes(8, "little").hex() for x in r["track"]}
    c0 = [k for k in mc.observation[0].tokens if "red_light" not in k]
    miss = [k for k in c0 if k not in have]
    fr = pickle.load(open(PK + lg + ".pkl", "rb"))
    j0 = [f["token"] for f in fr].index(tk)
    seen = {}
    for k in range(0, 11):
        if j0 + k < len(fr):
            for t in fr[j0 + k]["anns"]["track_tokens"]:
                seen.setdefault(t, []).append(k)
    f0 = db.frame(db.idx[bytes.fromhex(tk)])
    print(tk, "labels", len(have), "cache step0 (no red_light)", len(c0), "missing", len(miss))
    for k in miss:
        print("   ", k, "in DB t0 frame:", bytes.fromhex(k) in f0, "pickle frames seen:", seen.get(k))
