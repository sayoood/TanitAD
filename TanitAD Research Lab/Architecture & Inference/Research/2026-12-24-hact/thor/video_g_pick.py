import json, os, pickle, numpy as np
O = "/home/nvidia/hact/video/g/"; os.makedirs(O, exist_ok=True); z = np.load("/home/nvidia/hact/work_nt/in2_nts0.npz"); P = np.load("/home/nvidia/hact/work_nt/pack_nts0.npz"); assert np.array_equal(P["token"], z["token"]); ok = P["log_ok"][:, :8].all(1); print("with 4 s", ok.sum()); g = np.random.default_rng(27); R = []
for l in np.unique(z["log"]):
    r = np.flatnonzero((z["log"] == l) & ok); R += g.choice(r, min(2, len(r)), replace=False).tolist()

# where the recorded car really was up to 6 s later: from the recordings themselves (the stored pack ends at 4 s)
D, far = "/home/nvidia/r8ns/navtest/nsdata/openscene/navsim_logs/test/", {}
for l in np.unique(z["log"][R]):
    q = pickle.load(open(D + str(l) + ".pkl", "rb")); ix = {x["token"]: i for i, x in enumerate(q)}; t = np.array([x["timestamp"] for x in q]) / 1e6; p = np.array([np.asarray(x["ego2global_translation"])[:2] for x in q]); w = np.array([x["ego2global_rotation"] if not hasattr(x["ego2global_rotation"], "elements") else x["ego2global_rotation"].elements for x in q], float); h = np.arctan2(2 * (w[:, 0] * w[:, 3] + w[:, 1] * w[:, 2]), 1 - 2 * (w[:, 2] ** 2 + w[:, 3] ** 2))
    for r in [r for r in R if z["log"][r] == l]:
        i = ix[str(z["token"][r])]
        if i + 12 < len(q) and abs(t[i + 12] - t[i] - 6) < .2: d = p[i + 1:i + 13] - p[i]; c, s = np.cos(h[i]), np.sin(h[i]); far[r] = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])
R = sorted(far); X = np.stack([far[r] for r in R]); print("largest difference to the stored first 4 s: %.3f m" % np.abs(X[:, :8] - P["log_xy"][R][:, :8]).max()); np.savez(O + "far.npz", rows=np.array(R), xy=X, token=z["token"][R])
json.dump([{"rows": [int(r) for r in R]}], open(O + "clips.json", "w")); print("scenes", len(R), "recordings", len(np.unique(z["log"][R])))
