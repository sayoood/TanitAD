"""Rehearsal check: the answer-free path must give the same scores as the usual one on R1. nt2_reh_check.py ARM"""
import sys
import numpy as np
H = "/home/nvidia/hact/"; a = sys.argv[1]; x, y = np.load(f"{H}work_ntr/infer/{a}_nts0.npz"), np.load(f"{H}work2/infer/{a}_r1s0.npz"); assert np.array_equal(x["token"], y["token"])
P = np.load(f"{H}work2/pack2_r1s0.npz"); f = lambda z: np.where(np.isfinite(P["key"]), z["res"][..., 0], -9); d = np.abs(f(x) - f(y)); print("scores: largest difference", d.max(), "mean", d.mean())
sys.path[:0] = [f"{H}tree_{open(H + 'COMMIT').read()[:12]}/stack/scripts", f"{H}tree_{open(H + 'COMMIT').read()[:12]}/stack"]
import hact_read as R
p, q = R.pick(P["key"], x["res"]), R.pick(P["key"], y["res"]); print("picks that differ", int((p != q).sum()), "of", len(p)); I = np.load(f"{H}work_ntr/in2_nts0.npz"); print("command rule differs in", int((I["off_cmd"] != P["off_cmd"]).sum()), "plans")
c, e = np.load(f"{H}work_ntr/p2/cells.npy", mmap_mode="r"), np.load(f"{H}work2/p_r1/cells.npy", mmap_mode="r"); r = np.random.default_rng(0).choice(2089, 200, replace=False)
g = [np.abs(c[I["frames"][i, h]].astype(np.float32) - e[P["frames"][i, h]].astype(np.float32)).max() for i in r for h in (0, 1)]; print("image cells: largest difference in 400 frames", max(g))
