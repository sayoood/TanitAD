"""The launch check's reading of start, encoder corrections and seed on the joined run's REAL weights and real pictures, processor only: what the made-up data cannot show."""
import json, sys, time, dataclasses, torch
T = "/home/nvidia/hact/ug/new/stack/"; sys.path[:0] = [T + "scripts", T]
import hact2_gate as G, hact2_train as TR
v = json.load(open("/home/nvidia/hact/runs2/Uf0/config.json"))["argv"]; a = dict(zip(v[::2], v[1::2])); U = "/home/nvidia/hact/runs2/Uf0/final.pt"
a.update({"--start": G.START_UG, "--start-file": U, "--seed": "1", "--device": "cpu"}); b = [x for kv in a.items() for x in kv]
print("refusals", G.argv_refusals(G.PROFILES["h2-Ug1-known"], [x for kv in {**a, "--device": "cuda"}.items() for x in kv], open("/home/nvidia/hact/TAP_H2").read().strip()))
p = TR.parser().parse_args(b); c = TR.fit_config(p); src = G.sources(p); t = time.time()
d = G.scenes(c, p.packs, p.cells, "cpu", src, 96); m = TR.build(c, "cpu", src[0], d.basis)[0]; k = torch.load(U, map_location="cpu", weights_only=False)["ema"]; s = m.state_dict()
print("weights from the file", set(s) == set(k) and all(torch.equal(s[n], x) for n, x in k.items()), len(k), round(time.time() - t), "s")
w = [TR.build(dataclasses.replace(c, seed=q), "cpu", src[0], d.basis)[0].state_dict() for q in (0, 1)]
print("both seeds start alike", all(torch.equal(w[0][n], w[1][n]) for n in w[0]), "| order differs", not torch.equal(TR.order(d.n, c, 0), TR.order(d.n, dataclasses.replace(c, seed=0), 0)))
print("fault in the encoder is planted", G.from_the_beginning("eye_rank", c, U), "| before", G.from_the_beginning("eye_rank", c, "/home/nvidia/hact/runs2/young_Mf0_7779.pt"))
e = TR.build(dataclasses.replace(c, eye_rank=8, start="none"), "cpu", "none", d.basis)[0]
print("corrections read (rank, blocks)", G.eyes_built(m, d, c), "declared", (c.eye_rank, c.eye_blocks), "| planted 8:", G.eyes_built(e, d, dataclasses.replace(c, eye_rank=8, start="none")), round(time.time() - t), "s")
