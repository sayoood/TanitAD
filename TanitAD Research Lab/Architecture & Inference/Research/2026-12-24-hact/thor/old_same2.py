"""old_same2.py TREE : arm M, two real training steps on 8 scenes of R1 on the CPU -> a fingerprint of weights, averages and optimiser. The same in old and new code = the older arms train as before."""
import hashlib, json, sys, dataclasses
T = sys.argv[1]; sys.path[:0] = [T + "/stack", T + "/stack/scripts"]
import torch, hact2_train as TR
torch.set_num_threads(3); W = "/home/nvidia/hact/work2/"; f = json.load(open("/home/nvidia/hact/runs2/Ma0/config.json"))["fit"]
new = {"path": "drawn", "ahead": "middle", "older": 0, "mirror": 0.0, "turn": 0.0, "shift": 0.0, "drop": 0.0, "eye_rank": 0, "eye_blocks": 0, "eye_lr": 0.0, "start": "none", "w_gap": 0.0}
c = TR.FitConfig(**{q.name: f.get(q.name, new.get(q.name)) for q in dataclasses.fields(TR.FitConfig)}); c = dataclasses.replace(c, batch=4, precision="fp32")
d = TR.Scenes(W + "pack2_r1s0.npz", W + "p_r1/cells.npy", "cpu", limit=8); m, opt, ema = TR.build(c, "cpu")
for s in (0, 1): lo = TR.train_step(m, opt, ema, d, c, s)
h = hashlib.sha256()
for k, v in sorted(m.state_dict().items()): h.update(k.encode()); h.update(v.numpy().tobytes()); h.update(ema[k].numpy().tobytes())
for st in opt.state_dict()["state"].values(): h.update(st["exp_avg"].numpy().tobytes())
print(T, h.hexdigest()[:16], float(lo["total"]), sorted(lo)[:3], len(lo))
