# ADD195 c2 diagnosis: windows whose cap2 dump differs from causal, but whose clip has no window with v0 >= 20 m/s.
import json, sys, numpy as np
sys.path.insert(0, sys.argv[1]); import hierrep_read as H
cap, causal, names, strata = sys.argv[2:6]
meta = {r["clip_id"]: r for r in json.load(open(strata))}; clips = json.load(open(names))
for a, s in (("DAG", 0), ("FLATDAG", 0)):
    c = H.load_dump(H.dump_dir(causal, a, s), 141)
    x = H.load_dump(f"{cap}/{a}_s{s}_cap2/dump_{a}_s{s}_cap2_m10_causal_cap2_heads", 141)
    ep = c["clip_index"].astype(int); v0 = c["v0"]
    fast = set(int(i) for i in np.unique(ep[v0 >= 20.0]))
    dw = np.nanmax(np.abs(x["cl"] - c["cl"]).reshape(len(ep), -1), 1) > 1e-6
    g = c["g"]; sp = np.linalg.norm(np.diff(np.concatenate([np.zeros_like(g[:, :1]), g], 1), axis=1), axis=-1) / 0.2
    gmax4 = sp[:, :20].max(1)                     # GT speed max over the first 4 s
    cl_ = x["cl"]; spm = np.linalg.norm(np.diff(np.concatenate([np.zeros_like(cl_[:, :1]), cl_], 1), axis=1), axis=-1) / 0.2
    out = [i for i in np.where(dw)[0] if int(ep[i]) not in fast]
    print(a, s, "differing", int(dw.sum()), "of which off fast clips", len(out))
    for i in out[:12]:
        print(f"  win {i} clip {clips[ep[i]][:8]} {meta[clips[ep[i]]]['road_class']:12s} v0 {v0[i]:5.1f} GTmax0-4s {gmax4[i]:5.1f} clip v0max {v0[ep == ep[i]].max():5.1f} model-exec max {spm[i].max():5.1f}")
