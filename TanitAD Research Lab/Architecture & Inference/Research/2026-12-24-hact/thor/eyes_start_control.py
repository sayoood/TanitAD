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
vit = TR.encoder(a.weights, c.tap, "cpu")
files = [(np.load(q, mmap_mode="r") if os.path.exists(q) else None, {tuple(k): i for i, (k, _) in enumerate(json.load(open(os.path.join(os.path.dirname(q), "frames.json"), encoding="utf-8"))["items"])}) for q in a.cells.split(",")]
w0 = d.where.copy(); w1 = np.where((w0 >= 0) & (np.roll(w0, 1, 1) >= 0), np.roll(w0, 1, 1), w0); print("places changed by the fault: %d of %d" % ((w0 != w1).sum(), w0.size))
rows = TR.order(d.n, c, 0)[:c.batch].numpy()
for name, w in (("right pictures", w0), ("every picture one step too early", w1)):      # the steps are built after the fault is planted, as the gate does it
    d.where = w; k_, im, at = TR.Steps(d, c)[0][:3]; i = at[:, 0] < c.batch; im, at = im[i], at[i]
    want = [(idx[str(d.token[rows[s]])]["log"], idx[str(d.token[rows[s]])]["pos"] + D2.STEPS[f]) for s, f in at.tolist()]
    bad = sum(d.items[d.where[rows[s], f]][0] != q for (s, f), q in zip(at.tolist(), want)); t = G.to_compare(at[:, 1].tolist(), [any(f is not None and q in ix for f, ix in files) for q in want])
    with torch.no_grad(): y = TR.look(P, vit, im[t]).numpy()
    print(name, "| wrong log or time: %d of %d |" % (bad, len(at)), "without what it learned:", [round(float(np.corrcoef(q.ravel(), f[ix[want[j]]].astype(np.float32).ravel())[0, 1]), 4) for j, q in zip(t, y) for f, ix in files if f is not None and want[j] in ix][:4], "%.0f s" % (time.time() - t0), flush=True)
