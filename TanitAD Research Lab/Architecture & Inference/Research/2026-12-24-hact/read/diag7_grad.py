"""EXPLORATORY, post hoc, CPU, no weight is changed: which loss term writes the shared state encoder (the layers that turn image features into the state every level reads)?
Gradient of each weighted term on those layers, on training scenes, for the finished runs and for a fresh model. usage: diag7_grad.py OUT.txt"""
import sys
T = "/home/nvidia/hact/tree_371d0f15361e/stack"; sys.path[:0] = [T, T + "/scripts"]
import torch
import hact_train as TR
from tanitad.models import hact as H
torch.set_num_threads(5); W = "/home/nvidia/hact/work"; out = open(sys.argv[1], "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()
D = TR.Scenes(f"{W}/pack_train.npz", f"{W}/v8x20/feats.npy", "cpu", limit=96)
for run in ("fresh", "V0", "V1"):
    k = torch.load(f"/home/nvidia/hact/runs/{'V0' if run == 'fresh' else run}/ckpt.pt", map_location="cpu", weights_only=False); c = TR.FitConfig.from_dict(k["fit"])
    m, _, _ = TR.build(c, "cpu")
    if run != "fresh": m.load_state_dict(k["model"])
    m.train(); h = m.cfg; sh = [p for n, p in m.named_parameters() if n.startswith(("x_in", "no_prev", "enc.")) and p.requires_grad]; acc = {}
    for b in range(3):
        rows = torch.arange(b * 32, b * 32 + 32); g = torch.Generator().manual_seed(b); torch.manual_seed(b); lo = m.loss(D.batch(rows, D.choose(rows, c.k_top, c.k_rand, g)))
        t = {"choice of plan": h.w_sel * lo["sel"], "sub-scores": h.w_sub * lo["sub"], "lead vehicle": h.w_lead * lo["lead"], "stated goals": h.w_intent * sum(lo[f"int_{n}"] for n in H.LEVELS),
             "inverse dynamics": sum(h.gamma[i] * lo[f"idm_{n}"] for i, n in enumerate(H.LEVELS)), "spread (SIGReg)": sum(h.beta[i] * lo[f"sig_{n}"] for i, n in enumerate(H.LEVELS))}
        G = {n: torch.cat([(q if q is not None else torch.zeros_like(p)).reshape(-1) for q, p in zip(torch.autograd.grad(v, sh, retain_graph=True, allow_unused=True), sh)]) for n, v in t.items()}
        plan, tot = G["choice of plan"] + G["sub-scores"], sum(G.values())
        for n, q in {**G, "PLANNING (choice + sub-scores)": plan, "TOTAL": tot}.items(): a = acc.setdefault(n, [0., 0., 0.]); a[0] += float(q.norm()) / 3; a[1] += float(q @ tot / tot.norm() ** 2) / 3; a[2] += float(torch.nn.functional.cosine_similarity(q, tot, 0)) / 3
        for n, v in t.items(): acc.setdefault("value " + n, [0.])[0] += float(v) / 3
    say("==", run, "| shared weights", sum(p.numel() for p in sh))
    for n, a in acc.items():
        if not n.startswith("value"): say(f"  {n:32s} gradient {a[0]:10.4f}  share of the step {100 * a[1]:8.3f} %  cosine with the step {a[2]:+.3f}" + (f"  loss value {acc['value ' + n][0]:.4f}" if "value " + n in acc else ""))
say("ZZDIAG7_DONE")
