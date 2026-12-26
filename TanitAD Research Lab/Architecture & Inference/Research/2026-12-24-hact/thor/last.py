import json, sys, hashlib, numpy as np, torch
T = "/home/nvidia/hact/tree_35faff5189f7/stack"; sys.path[:0] = [T, T + "/scripts"]
import hact_train as TR
F = json.load(open("/home/nvidia/hact/read/READ_PATH.json"))["families_R1"]
def walk(q, p=""):
    if isinstance(q, dict):
        if "delta" in q and "lo" in q: yield p, q
        else:
            for k, v in q.items(): yield from walk(v, p + "/" + str(k))
for n in ("P", "PL"):
    R = [dict(walk(v)) for k, v in F.items() if k[:-len("_vs_base_r1s0")] in (n + "0", n + "1")]; print("==", n, len(R))
    for r in R[0]:
        if "/situations" in r or ("slices" in r and "all_lead" not in r): continue
        q = [x[r] for x in R]; d = [x["delta"] for x in q]; print(r[-62:].ljust(62), "%+.4g to %+.4g" % (min(d), max(d)), "| below 0 in", sum(x["hi"] < 0 for x in q), "| above 0 in", sum(x["lo"] > 0 for x in q))
for n in ("P0", "P1", "PL0", "PL1"):
    f = f"/home/nvidia/hact/runs/{n}/"; k = torch.load(f + "ckpt.pt", map_location="cpu", weights_only=False); c = TR.FitConfig.from_dict(k["fit"]); m, opt, _ = TR.build(c, "cpu"); init = {a: b.detach().clone() for a, b in m.named_parameters() if b.requires_grad}
    same = [a for a, b in init.items() if torch.equal(b, k["model"][a])]; st = k["opt"]["state"]; print(n, "trainable tensors", len(init), "not moved", same, "| optimiser states", len(st), "| step", k.get("step"), "| final.pt", hashlib.sha256(open(f + "final.pt", "rb").read()).hexdigest()[:8], "| w_reg", c.w_reg)
    L = [json.loads(l) for l in open(f + "metrics.jsonl")]; print("   last row", {a: round(b, 4) for a, b in L[-1].items() if isinstance(b, (int, float)) and a in ("step", "total", "sel", "sub", "lead", "idm_O", "idm_T", "idm_S", "sig_O", "grad_norm")})
