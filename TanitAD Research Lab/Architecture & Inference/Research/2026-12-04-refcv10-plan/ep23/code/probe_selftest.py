# probe_selftest.py -- control with a KNOWN answer: A1 features carry the drivable label (+noise), DINO features are pure noise => A1 must beat DINO on y_drivable (delta < 0, CI-hi < 0).
import numpy as np, os, shutil, subprocess, sys, json
A = "/workspace/ep23/ep3"; T = "/workspace/ep23/ep3_selftest"; os.makedirs(T, exist_ok=True)
for s in ("train", "test"):
    shutil.copy(f"{A}/labels_train.npz", f"{T}/labels_{s}.npz"); shutil.copy(f"{A}/pix_train.npz", f"{T}/pix_{s}.npz")
    L = np.load(f"{A}/labels_train.npz"); U = len(L["tokens"]); rng = np.random.default_rng(1 if s == "train" else 2)
    fa = rng.normal(size=(U, 56, 16)).astype(np.float16); fa[..., 0] += 3.0 * (L["y_drivable"].astype(np.float32) - 0.5)
    fd = rng.normal(size=(U, 56, 16)).astype(np.float16)
    np.savez(f"{T}/a1feat_{s}.npz", tokens=L["tokens"], feat=fa); np.savez(f"{T}/dinofeat_{s}.npz", tokens=L["tokens"], feat=fd)
r = subprocess.run([sys.executable, "/workspace/ep23/code/ep3_probe.py", T, f"{T}/R.json", "/home/nvidia/r8ns/navtrain/inputs/navtrain_sample_inputs.json.gz"], capture_output=True, text=True)
print(r.stdout[-600:], r.stderr[-800:])
R = json.load(open(f"{T}/R.json")); d = R["paired_delta_DINOv3_minus_A1"]["y_drivable"]
print("A1", R["arms"]["A1"]["y_drivable"], "DINO", R["arms"]["DINOv3"]["y_drivable"], "geo", R["arms"]["geometry_only"]["y_drivable"], "shuffled A1", R["arms"]["A1_shuffled"]["y_drivable"])
print("CONTROL", "PASS" if d["ci95"][1] < 0 else "FAIL", d)
