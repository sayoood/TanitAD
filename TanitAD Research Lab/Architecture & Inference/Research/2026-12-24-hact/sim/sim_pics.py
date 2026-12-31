"""The two pictures a scene trains with (0.5 s ago, now) as JPEGs in one file. sim_pics.py keys WORK | store WORK OUT QUALITY | sizes WORK
OUT.bin holds the JPEGs one after the other, OUT.npz where each begins and which scene and moment it shows; order = keys.json."""
import io, json, os, sys
import numpy as np
from PIL import Image
c, O = sys.argv[1:3]; toks = json.load(open(f"{O}/data/openscene/sample.json"))["tokens"]; keys = [["sim:" + t, j] for t in toks for j in (-1, 0)]; ix = json.load(open(f"{O}/bank/index.json"))["tokens"]
def enc(a, q): b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=q, subsampling=0 if q >= 93 else 2); return b.getvalue()
def pics(): mm = np.load(f"{O}/bank/frames_s00.npy", mmap_mode="r"); return ((k, np.asarray(mm[ix[k[0][4:]]["rows"][3 + k[1]]])) for k in keys)
if c == "keys":
    os.makedirs(f"{O}/keys", exist_ok=True); os.makedirs(f"{O}/work/fan_sh", exist_ok=True); json.dump({"keys": keys}, open(f"{O}/keys/keys.json", "w")); json.dump({"tokens": toks}, open(f"{O}/work/tokens_sim.json", "w"))
    for i in sorted(os.listdir(f"{O}/fan")):
        d = f"{O}/work/fan_sh/sim.{i}"; os.path.lexists(d) or os.symlink(f"{O}/fan/{i}", d)
    json.dump({"inputs": f"{O}/inputs.json.gz", "bank": f"{O}/bank", "logs": f"{O}/data/openscene/navsim_logs/trainval", "rigs": f"{O}/rigs.json"}, open(f"{O}/site.json", "w"))
elif c == "sizes":
    P = [a for _, a in pics()][:24]
    for q in (95, 92, 90, 85, 80):
        B = [enc(a, q) for a in P]; e = [np.abs(np.asarray(Image.open(io.BytesIO(b))).astype(int) - a).mean() for a, b in zip(P, B)]; print(q, "kB per picture", round(np.mean([len(b) for b in B]) / 1e3), "mean difference", round(float(np.mean(e)), 2))
else:
    out, q = sys.argv[3], int(sys.argv[4]); at = [0]
    with open(out + ".bin.part", "wb") as f:
        for k, a in pics(): b = enc(a, q); f.write(b); at.append(at[-1] + len(b))
    raw = np.memmap(out + ".bin.part", np.uint8, "r")
    for n, (k, a) in enumerate(pics()):                                          # read back: every 50th picture must show the same scene
        if n % 50 == 0: d = np.abs(np.asarray(Image.open(io.BytesIO(raw[at[n]:at[n + 1]].tobytes()))).astype(int) - a).mean(); assert d < 6, (k, d)
    os.replace(out + ".bin.part", out + ".bin"); R = json.load(open(f"{O}/rigs.json")); rig = np.array([[*np.ravel(R[ix[k[0][4:]]["rig_key"]]["virtual_R_cam_to_lidar"]), *R[ix[k[0][4:]]["rig_key"]]["f0_sensor2lidar_translation"]] for k in keys], np.float32)
    np.savez(out + ".npz", at=np.array(at, np.int64), scene=np.array([k[0] for k in keys]), moment=np.array([k[1] for k in keys], np.int8), rig=rig); print("ZZSIM_PICS", len(keys), round(at[-1] / 1e9, 3), "GB")
