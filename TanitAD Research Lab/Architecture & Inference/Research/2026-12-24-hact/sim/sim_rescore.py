"""Scoring caches for the simulated scenes the launch gate scores again (it draws min(40, n) scenes of a pack with default_rng(0)), in a folder that also shows every cache of the recorded drives.
sim_rescore.py PACK WORK ROOT    writes WORK/data (records), prints the shell steps' inputs; second call with "link" after the caches are built"""
import glob, json, os, pickle, sys, zipfile, hashlib
import numpy as np
S = "/home/nvidia/hact/sim/"; sys.path.insert(0, S); import sim_logs as L
P, O, ROOT = sys.argv[1:4]; z = np.load(P); n = len(z["token"]); I = np.random.default_rng(0).choice(n, min(40, n), replace=False); want = {str(z["token"][i]): str(z["log"][i]) for i in I}
if sys.argv[4:] != ["link"]:
    d = f"{O}/data/openscene/navsim_logs/trainval"; os.makedirs(d, exist_ok=True); T = {}
    Z = {}
    for f in sorted(glob.glob(S + "meta/z/pdm*.zip")):
        q = zipfile.ZipFile(f)
        for m in q.namelist(): Z[(f.rsplit("/", 1)[1].split("_")[0], m[:-4])] = q
    for t, log in want.items():
        r, tok = t.split("-", 1); fr = L.load(Z[(r, log)].read(log + ".pkl"))
        for f in fr: f["token"] = f["token"].rsplit("-", 1)[0]; f["lidar_path"] = "none"
        fr += L.fifth(fr); assert fr[3]["token"] == tok, (t, fr[3]["token"]); pickle.dump(fr, open(f"{d}/{log}.pkl", "wb"), protocol=4); T[tok] = log
    k = sorted(T); json.dump({"status": "FIXED", "tokens": k, "count": len(k), "token_log": T, "sha256_sorted_tokens": hashlib.sha256("\n".join(k).encode()).hexdigest()}, open(f"{O}/data/openscene/sample.json", "w")); print("ZZSIM_RESCORE records", len(k))
else:
    os.makedirs(ROOT, exist_ok=True); real = "/home/nvidia/r8ns/navtrain_full/metric_cache_navtrain"; k = 0
    for g in os.listdir(real):
        if os.path.isdir(f"{real}/{g}") and not os.path.lexists(f"{ROOT}/{g}"): os.symlink(f"{real}/{g}", f"{ROOT}/{g}")
    for t, log in want.items():                                                  # the folder of a scene carries the pack's name for it
        c = glob.glob(f"{O}/exp/metric_cache_sim/{log}/*/{t.split('-', 1)[1]}/metric_cache.pkl"); assert len(c) == 1, (t, c); q = f"{ROOT}/{log}/unknown"; os.makedirs(q, exist_ok=True); os.path.lexists(f"{q}/{t}") or os.symlink(os.path.dirname(c[0]), f"{q}/{t}"); k += 1
    print("ZZSIM_RESCORE linked", k, "simulated and", len(os.listdir(ROOT)) - k, "recorded drives")
