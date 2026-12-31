"""eyes_diag.py: why G-CLOCK refuses Ug1. Processor only, nothing is written but the lines below. The gate's own comparison (check_pictures: three steps, 12 pictures) with
(a) the encoder as the start file has it, (b) the same without what it learned (the published encoder with the directions of the stored files), (c) b with every picture one step too early (must differ), (d) the young start file every earlier run used."""
import json, os, sys, time
import numpy as np, torch
H = "/home/nvidia/hact/"; T = H + "tree_38197e5b6b4f/stack"; sys.path[:0] = [T, T + "/scripts"]; t0 = time.time()
import hact2_gate as G, hact2_train as TR, hact2_data as D2, hact_data as D
from tanitad.models import hact2 as H2
v = json.load(open(H + "gate/argv_h2-Ug1-known.json")); v[v.index("--device") + 1:v.index("--device") + 2] = ["cpu"] if "--device" in v else []
a = TR.parser().parse_args(v); a.device = "cpu"; c = TR.fit_config(a); torch.set_num_threads(8)
idx = G.with_simulated(D.token_index(), a.packs, a.cells); d = G.scenes(c, a.packs, a.cells, "cpu", G.sources(a), stored=False); print("scenes", d.n, "%.0f s" % (time.time() - t0), flush=True)
m = TR.build(c, "cpu", a.start_file, d.basis)[0]; e = m.eyes
def plain():
    q = H2.Eyes(e.a.shape[2], e.a.shape[0], e.out.shape[1], e.out.shape[0])
    with np.load(d.basis) as z: q.begin(*(torch.from_numpy(z[k]) for k in ("mu", "v", "sd")))
    return q
K = torch.load(H + "runs2/young_Mf0_7779.pt", map_location="cpu", weights_only=False); print("the young start file holds a learned encoder:", any(k.startswith("eyes.") for k in K["ema"]))
P = plain(); print("start file Uf0: largest correction %.4f, directions moved by %.4f, mu and sd the same: %s" % (e.b.abs().max(), (e.out - P.out).norm() / P.out.norm(), torch.equal(e.mu, P.mu) and torch.equal(e.sd, P.sd)))
U = torch.load(a.start_file, map_location="cpu", weights_only=False)["ema"]; print("the encoder at the start is Uf0's own, number for number:", all(torch.equal(U["eyes." + k].float(), x.float()) for k, x in e.state_dict().items()))
st = TR.Steps(d, c); vit = TR.encoder(a.weights, c.tap, "cpu")
files = [(np.load(q, mmap_mode="r") if os.path.exists(q) else None, {tuple(k): i for i, (k, _) in enumerate(json.load(open(os.path.join(os.path.dirname(q), "frames.json"), encoding="utf-8"))["items"])}) for q in a.cells.split(",")]
n = TR.steps_total(d.n, c); L = {"a as it starts": [], "b without what it learned": [], "c b, half a second or more too early": []}; w0 = d.where.copy(); w1 = np.where((w0 >= 0) & (np.roll(w0, 1, 1) >= 0), np.roll(w0, 1, 1), w0)
def pics(k):
    k_, im, at = st[k][:3]; i = at[:, 0] < c.batch; return im[i], at[i]
for k in (0, n // 2, n - 1):
    d.where = w0; im, at = pics(k); ep, i = divmod(k, d.n // c.batch); rows = TR.order(d.n, c, ep)[i * c.batch:(i + 1) * c.batch].numpy()
    want = [(idx[str(d.token[rows[s]])]["log"], idx[str(d.token[rows[s]])]["pos"] + D2.STEPS[f]) for s, f in at.tolist()]
    t = G.to_compare(at[:, 1].tolist(), [any(f is not None and w in ix for f, ix in files) for w in want]); d.where = w1; im2, at2 = pics(k); same = np.array_equal(at, at2)
    with torch.no_grad(): Y = (TR.look(e, vit, im[t]), TR.look(P, vit, im[t]), TR.look(P, vit, im2[t]) if same else None)
    for y, name in zip(Y, L):
        if y is None: continue
        for j, q in zip(t, y.numpy()): L[name] += [float(np.corrcoef(q.ravel(), f[ix[want[j]]].astype(np.float32).ravel())[0, 1]) for f, ix in files if f is not None and want[j] in ix][:1]
    print("step", k, "%.0f s" % (time.time() - t0), flush=True)
for name, x in L.items(): print(name, len(x), "compared, likeness from %.4f to %.4f" % (min(x, default=0), max(x, default=0)), [round(q, 3) for q in x])
