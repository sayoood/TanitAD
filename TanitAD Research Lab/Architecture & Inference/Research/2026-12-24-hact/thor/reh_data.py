"""reh_data.py: the data of the new training as the launch check and the trainer will build it, on the processor: three packs, the second without stored numbers, the third with pictures of its own. No training, nothing lasting."""
import json, os, sys, time
import numpy as np
H = "/home/nvidia/hact/"; T = H + "tree_cd05c178e667/stack"; sys.path[:0] = [T + "/scripts", T]; W = H + "work2/"; X = H + "x/pxreh/"
import torch
os.makedirs(X, exist_ok=True)
for f in ("basis.npz", "frames.json", "rig.npy", "keys.json"):
    if not os.path.lexists(X + f): os.symlink(W + "px/" + f, X + f)
json.dump({**json.load(open(W + "px/state.json")), "only_pictures": True}, open(X + "state.json", "w"))
import hact2_train as TR, hact2_gate as G, hact2_data as D2, hact_data as D
t0 = time.time(); packs = ",".join(W + f"pack2_{s}.npz" for s in ("train", "x", "o")); cells = f"{W}p1/cells.npy,{X}cells.npy,{W}po/cells.npy"; ar = ",".join(W + f"around_{s}.npz" for s in ("train", "x", "o")); lev = ",".join(W + f"lev/lev_{s}.npz" for s in ("train", "x", "o"))
print("record", {k: v for k, v in TR.cells_record(cells).items() if k != "sha"})
held = f"{W}pack2_d.npz,{W}pack2_r1s0.npz"; print("side lists refused:", G.around_refusals(ar, held, packs, 20)); print("side pictures and road users behind wrong:", G.check_side(ar, packs, n=6, each=6))
d = TR.Scenes(packs, cells, "cpu", pictures=os.environ["ENC"], stored=False, levels=lev, cams=True, around=ar, back=20); print("scenes", d.n, "pictures", len(d.items), "s", round(time.time() - t0))
c = TR.fit_config(TR.parser().parse_args(json.load(open(H + "gate/argv_h2-Uf0.json")))); print("steps", TR.steps_total(d.n, c)); rows = TR.order(d.n, c, 0)[:32].numpy(); print("first step: scenes of pack train / x / o", np.histogram(rows, [0, 25163, 82977, 146112])[0].tolist())
b = d.batch(torch.from_numpy(rows[:4]), d.choose(torch.from_numpy(rows[:4]), 16, 32, torch.Generator().manual_seed(0)), 6); print("batch", {k: tuple(v.shape) for k, v in b.items() if torch.is_tensor(v)})
idx = G.with_simulated(D.token_index(), packs, cells); new = str(d.token[90000]); print("a new moment is known as", idx[new])
o = [i for i, (k, v) in enumerate(d.items) if v[0] == "file" and os.path.exists(v[1] + ".bin")]; print("new pictures there now", len(o)); im = D2.frames([d.items[i] for i in o[:3]]); print([tuple(im[i][1].shape) + (round(float(im[i][1].float().mean()), 1),) for i in range(3)])
P = np.load(W + "pack2_o.npz"); P = {k: P[k] for k in P.files if k != "fan"}; P["fan"] = np.load(W + "pack2_o.npz")["fan"]
os.environ["HACT_METRIC_CACHE"] = W + "mc_all"; it = json.load(open(W + "po/frames.json"))["items"]; r = G.check_clock(P, G.relabeller(), [k for k, _ in it], idx); print("clock of the new pack:", r["status"], r["reasons"], r["details"])
print("levels:", G.check_own(c, type("A", (), dict(packs=packs, levels=lev, own_pack="none")))); print("ZZREHDATA", round(time.time() - t0), "s")
