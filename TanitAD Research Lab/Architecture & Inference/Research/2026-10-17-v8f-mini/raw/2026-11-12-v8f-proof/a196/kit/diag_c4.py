# ADD196 c4 diagnosis: the windows whose CLAMP dump differs but which the card's scope rule does not admit.
import json, sys, glob, numpy as np
sys.path.insert(0, sys.argv[1]); import hierrep_read as H
ovr, base, names = sys.argv[2:5]; clips = json.load(open(names))
def spd(x):
    return np.linalg.norm(np.diff(np.concatenate([np.zeros_like(x[:, :1]), x], 1), axis=1), axis=-1) / 0.2
for a, s in (("FLATDAG", 1), ("FLATDAG", 2)):
    b = H.load_dump(H.dump_dir(base, a, s), 141); x = H.load_dump(f"{ovr}/{a}_s{s}_CLAMP/dump_{a}_s{s}_CLAMP_m10_causal_heads", 141)
    ep = b["clip_index"].astype(int); dw = np.nanmax(np.abs(x["cl"] - b["cl"]).reshape(len(ep), -1), 1) > 1e-6
    ok = (b["v0"] > 19.4) | (spd(b["cl"])[:, :20].max(1) > 19.4) | (spd(x["cl"])[:, :20].max(1) > 19.4)
    for i in np.where(dw & ~ok)[0]:
        d = np.abs(x["cl"][i] - b["cl"][i]).max(-1)
        print(a, s, "win", i, "clip", clips[ep[i]][:8], "v0", round(float(b["v0"][i]), 2), "exec max 0-4s base/clamp", round(float(spd(b["cl"])[i, :20].max()), 2), round(float(spd(x["cl"])[i, :20].max()), 2),
              "exec max 0-6s", round(float(spd(b["cl"])[i].max()), 2), "GT max", round(float(spd(b["g"])[i].max()), 2), "first differing step", int(np.argmax(d > 1e-6)), "max diff m", round(float(d.max()), 4))
