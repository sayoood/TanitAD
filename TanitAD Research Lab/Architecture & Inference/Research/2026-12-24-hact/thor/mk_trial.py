"""Rehearsal data for the gate: 640 scenes of D with their own small frame list (development only, thrown away after). mk_trial.py; then feats; then the pack counts in that list."""
import json, os, hashlib, numpy as np
W = "/home/nvidia/hact/work2/"; T = W + "trial/"; os.makedirs(T, exist_ok=True); z = np.load(W + "pack2_d.npz"); it = json.load(open(W + "p1/frames.json"))["items"]
P = {k: z[k] for k in z.files}; n = len(P["token"]); r = np.sort(np.random.default_rng(0).choice(n, 640, replace=False)); P = {k: (v[r] if v.ndim and len(v) == n else v) for k, v in P.items()}
u = np.unique(P["frames"][P["frames"] >= 0]); P["frames"] = np.where(P["frames"] >= 0, np.searchsorted(u, P["frames"]), -1); sub = [it[i] for i in u]; json.dump({"items": sub}, open(T + "frames.json", "w"))
P["frames_sha"] = np.array(hashlib.sha256(json.dumps([k for k, _ in sub]).encode()).hexdigest()); np.savez(T + "pack.npz", **P); print(len(r), "scenes", len(u), "frames")
