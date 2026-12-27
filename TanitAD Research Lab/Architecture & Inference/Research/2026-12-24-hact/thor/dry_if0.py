"""dry_if0.py TREE : every check of the launch gate for the student If0 ahead of time, on the processor, on every 25th training scene and with stand-in beliefs made from the labels (written as hact2_read.py soft writes them).
Expected: all checks pass but the count of scenes (G-LIVE) and the suite record. What it writes says FAIL and lies in sim/dry_if0; it can start nothing."""
import argparse, json, os, sys
import numpy as np
T = sys.argv[1]; H0 = "/home/nvidia/hact/"; W = H0 + "work2/"; Q = H0 + "sim/dry_if0/"; sys.path[:0] = [T + "/stack/scripts", T + "/stack"]; os.makedirs(Q, exist_ok=True)
import hact2_gate as G, launch_gate as L
drive = lambda l: "_".join(str(l).split("_")[:2]); tok, tf, ref, log = [], [], [], []
for s in ("train", "x"):
    z = np.load(W + f"pack2_{s}.npz"); n = len(z["token"]); i = np.arange(0, n, 25); P = {k: z[k][i] if np.ndim(z[k]) and len(z[k]) == n else z[k] for k in z.files}; np.savez(Q + f"{s}.npz", **P); tok.append(P["token"]); tf.append(P["t_fail"]); ref.append(P["ref"]); log.append(P["log"].astype(str))
tok, tf, ref, log = map(np.concatenate, (tok, tf, ref, log)); half = {str(l): j for j in (0, 1) for s in ("train", "x") for l in np.unique(np.load(W + f"pack2_{s}.h{j}.npz")["log"])}; h = np.array([half[l] for l in log])
r = np.random.default_rng(0); end = 5 * np.arange(1, 9)[None, None, :, None]; t = tf[:, :, None, :].astype(int); y = (t <= end) & ((t > end - 5) | (end == 5)); haz = (np.where(y, 1.5, -4.0) + r.normal(0, 1, y.shape)).astype(np.float16); pr = r.random((len(tok), 40), np.float32); pr /= pr.sum(1, keepdims=True)
np.savez(Q + "soft.npz", token=tok, haz=haz, p_ref=pr, by=1 - h, teachers=np.array(["x", "y"]), **{f"drives{j}": np.array(sorted(l for l, k in half.items() if k == j)) for j in (0, 1)})
v = json.load(open(H0 + "gate/argv_h2-If0.json"))
for k, x in (("--packs", Q + "train.npz," + Q + "x.npz"), ("--soft-file", Q + "soft.npz"), ("--out", Q + "run"), ("--device", "cpu")): v[v.index(k) + 1] = x
json.dump(v, open(Q + "argv.json", "w")); ask = G.argv_refusals; G.argv_refusals = lambda p, a, tap: [w for w in ask(p, a, tap) if "device" not in w]
d = L.tree_digest(L.tree_manifest(T)); C = "0" * 40
sys.exit(G.cmd_run(argparse.Namespace(profile="h2-If0", argv_file=Q + "argv.json", tree=T, commit=C, want_tree=d, suite=H0 + "gate/G-SUITE_96356c468156.json", out=Q, tap=open(H0 + "TAP_H2").read().strip(), weights="/home/nvidia/tanit-astra-research/models/dinov3_l")))
