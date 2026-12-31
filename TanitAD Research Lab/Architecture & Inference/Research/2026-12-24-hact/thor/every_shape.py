"""shape.py OUT : an untrained model of the arm's shape (its profile's own options, the real parent, the real basis) saved as OUT/final.pt, so that every reading program can be rehearsed on it before the training. Processor only."""
import os, sys
import numpy as np, torch
H = "/home/nvidia/hact"; T = os.environ["CODE"]; sys.path[:0] = [T + "/stack", T + "/stack/scripts"]
import hact2_gate as G, hact2_train as TR
e = {**{p: "x" for p in TR.PATHS}, **G.PROFILES["h2-Uf0"]["expect"], "tap": open(H + "/TAP_H2").read().strip()}
c = TR.fit_config(TR.parser().parse_args([q for k, v in e.items() for q in ("--" + k, v)]))
m, opt, ema = TR.build(c, "cpu", H + "/runs2/young_Mf0_7779.pt", H + "/work2/p1/basis.npz")
d = TR.Scenes(H + "/work2/pack2_d.npz", H + "/work2/p1/cells.npy", "cpu", limit=8, cams=True)
os.makedirs(sys.argv[1], exist_ok=True); TR.save(sys.argv[1] + "/final.pt", m, None, ema, c, 1, d.rec)
print("ZZSHAPE", sum(p.numel() for p in m.parameters()), "numbers,", sum(p.numel() for p in m.parameters() if p.requires_grad), "of them learn; own spaces", [q.weight.shape[0] for q in m.space], "rows behind", m.cfg.back)
