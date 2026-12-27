"""Do the lower levels follow the goal they are given? The same scenes, but one level's goal comes from another scene (half the set further on), at the moment it is handed down. swap.py none|S|T|O|all"""
import sys, os, numpy as np
H = "/home/nvidia/hact/"; T = H + "tree_96356c468156/stack"; sys.path[:0] = [T, T + "/scripts"]
import torch, hact2_train as TR, hact_data as D
torch.set_num_threads(3); O = os.environ.get("VID", H + "video/"); w = sys.argv[1]; m, _ = TR.load_model(H + "runs2/Tf0/final.pt", "cpu"); d = TR.Scenes(O + "pack.npz", O + "cells/cells.npy", "cpu"); N = d.n; z = np.load(O + "pack.npz"); sub = np.arange(0, N, int(os.environ.get("STEP", "2"))); G = {}
def imagine(self, zz, picture, cond):
    g, typed, up, fut = [None] * 3, [None] * 3, cond, [None] * 3
    for lv in (2, 1, 0):
        a, t = self.goal[lv](zz[lv], self.pos_s if lv == 2 else self.pos, picture, up)
        if "OTS"[lv] in SW: a, t = a[P], t[P]
        g[lv], typed[lv] = a, t; fut[lv] = self.wm[lv].rollout(zz[lv], torch.cat([a, cond], -1), (4, 6, 4)[lv], self.code_s if lv == 2 else self.code); up = torch.cat([a.detach(), cond], -1)
    return fut, g, typed
m.imagine = imagine.__get__(m); SW = {"none": "", "all": "OTS"}.get(w, w); out = []
order = np.random.default_rng(0).permutation(sub)                                    # a batch holds scenes of different drives, so a neighbour's goal is another drive's goal
with torch.inference_mode():
    for i in range(0, len(order), 16):
        r = torch.tensor(order[i:i + 16]); P = torch.arange(len(r)).roll(len(r) // 2); x = TR.score_inputs(d.batch(r, None, 2))
        with torch.autocast("cpu", torch.bfloat16): o = m.score(**x)
        s = o["score"].masked_fill(~d.ok[r], -1e9); k = s.argmax(1); c = x["cand"]; out.append(np.column_stack([r, k, c[torch.arange(len(r)), k][:, 7].float(), o["length"][torch.arange(len(r)), k].float(), *[t.float()[:, :3] for t in o["goal"]]]))
out = np.concatenate(out); out = out[np.argsort(out[:, 0])]; r, k = out[:, 0].astype(int), out[:, 1].astype(int); pd = D.pdms(np.load(H + "work_nt/pack_nts0.npz")["terms"][[{t: i for i, t in enumerate(np.load(H + "work_nt/pack_nts0.npz")["token"])}[t] for t in z["token"][r]]])[np.arange(len(r)), k] * 100
np.savez(O + "swap_%s.npz" % w, out=out, pd=pd); print(w, "scenes", len(r), "score of the picks %.2f" % pd.mean())
