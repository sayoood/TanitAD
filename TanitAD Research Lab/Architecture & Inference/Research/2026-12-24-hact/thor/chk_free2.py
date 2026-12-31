"""chk_free2.py: is the joined file of own plans of the new moments whole, and is it the eight parts in order? Only looks."""
import numpy as np
H = "/home/nvidia/hact/"; F = np.load(H + "work2/free/free_2.npz"); P = np.load(H + "work2/pack2_o.npz"); O = np.load(H + "work2/free/free_1.npz")
t = F["token"].astype(str); print("scenes", len(t), "same scenes as the pack", np.array_equal(t, P["token"].astype(str)), "| once each", len(set(t)) == len(t))
print("same fields as the earlier file", sorted(F.files) == sorted(O.files), {k: (F[k].shape, str(F[k].dtype), O[k].shape[1:] == F[k].shape[1:], O[k].dtype == F[k].dtype) for k in F.files if k != "token"})
print("finite", {k: bool(np.isfinite(F[k]).all()) for k in F.files if F[k].dtype.kind == "f"}); print("made by", F["made_by"], O["made_by"])
r = {}
for g in range(8):
    q = np.load(H + f"open/new/g{g}/free.npz"); r.update({x: (g, i) for i, x in enumerate(q["token"].astype(str))})
print("scenes in the parts", len(r))
for g in range(8):
    q = np.load(H + f"open/new/g{g}/free.npz"); w = np.array([i for i, x in enumerate(t) if r[x][0] == g]); j = np.array([r[t[i]][1] for i in w]); print(g, len(w), all(np.array_equal(F[k][w], q[k][j]) for k in ("fan", "terms", "ref", "key", "prog", "t_fail")))
print("reference as in the pack, largest difference", float(np.abs(F["ref"] - P["ref"]).max()))
s = 100 * F["terms"][..., 0] * F["terms"][..., 1] * (5 * F["terms"][..., 4] + 5 * F["terms"][..., 2] + 2 * F["terms"][..., 3]) / 12; print("mean", s.mean().round(2), "liked best", s[:, 0].mean().round(2), "best", s.max(1).mean().round(2))
