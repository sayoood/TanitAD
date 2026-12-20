"""a197 cross-check (scratch, not a repo test): the model-level bound (cfg.o_speed_feat_clamp) equals the a196 inference hook (v8f_t1_eval_ovr.py) bit for bit.
Run with TREE=<a197/tree> so both read the patched model module. argv: <tree> <a196 ovr file> <basetemp dir>."""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch

tree, ovr_p, tmp = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ["TREE"] = tree
for p in (os.path.join(tree, "stack"), os.path.join(tree, "taniteval"), os.path.join(tree, "stack", "scripts")):
    sys.path.insert(0, p)
from tanitad.data import v8f_mini_data as D  # noqa: E402
from tanitad.models import v8f_mini as M  # noqa: E402

spec = importlib.util.spec_from_file_location("ovr196", ovr_p)
OV = importlib.util.module_from_spec(spec)
spec.loader.exec_module(OV)
assert OV.M is M, "the a196 copy reads the same model module"

torch.set_num_threads(1)
root = Path(tmp)
root.mkdir(parents=True, exist_ok=True)
w = D.make_synthetic_world(root, n_train=6, n_eval=2, T=60, seed=0)
J = D.load_join(root / "join_train.npz")
store = D.ClipStore(root, "train", lru=8)
wins = D.train_windows(store, J, w["names"]["train"])
ds = D.V8FMiniWindows(store, J, wins, hmax=10)
idx = np.random.default_rng(0).choice(len(wins), 32, replace=False)
b = D.collate([ds.item(wins[i][0], wins[i][1], 1, 3) for i in idx])
v = b["p10f"][:, -1, 0]
TINY = dict(d=32, ff=64, heads=4, n_q=2, depth_s=1, depth_t=1, depth_o=1, nb=6)
mu, sd = M.cons_stats(J)
res = {}
for X in (float(v.median()), float(v.quantile(0.25)), 19.4):
    torch.manual_seed(0)
    hooked = M.V8FMini(M.V8FMiniConfig(**TINY), M.P10Prior.synthetic(0), mu, sd).eval()
    with torch.no_grad():
        hooked.head_o[2].weight.copy_(torch.randn(hooked.head_o[2].weight.shape, generator=torch.Generator().manual_seed(11)) * 0.05)
    built = M.V8FMini(M.V8FMiniConfig(**TINY, o_speed_feat_clamp=X), M.P10Prior.synthetic(0), mu, sd).eval()
    built.load_state_dict(hooked.state_dict())
    with torch.no_grad():
        free = hooked.forward_infer(b)["traj60"]
        OV.install_ovr(hooked, "none", X)
        a = hooked.forward_infer(b)
        c = built.forward_infer(b)
    same = all(torch.equal(a[k], c[k]) for k in a if torch.is_tensor(a[k]))
    moved = int((c["traj60"] != free).reshape(len(v), -1).any(1).sum())
    res[X] = (same, int((v > X).sum()), moved)
    print(f"X {X:.4f}: hook == built on every tensor output: {same}; rows above X {int((v > X).sum())} of {len(v)}; rows moved vs unbounded {moved}")
assert all(r[0] for r in res.values())
print("XCHECK PASS")
