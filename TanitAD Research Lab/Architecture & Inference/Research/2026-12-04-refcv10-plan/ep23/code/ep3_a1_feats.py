#!/usr/bin/env python3
"""ep3_a1_feats -- E-P3: A1's own trunk feature map sampled at each query's pixel, from inside the UNCHANGED run_bridge8 loop.
    python ep3_a1_feats.py <pkg_code_dir> --pix pix.npz --feat-out feats.npz -- <run_bridge8 argv>
Tap: ``model.core.agent_head`` is replaced by a module that stores the ``fmap`` tokens ([1, gh*gw, F]) the learned head receives (A1's encoder output, the memory its
decoder and agent head read) and raises StopForward: the planner decoder is NOT run (rows/seam written by the bridge are dummies and are discarded).
Sampling: fmap -> [1,F,gh,gw]; bilinear grid_sample at the query pixel ((col+.5)/1024*2-1, (row+.5)/416*2-1), the rule used for DINOv3 too."""
import json, os, sys, time
import numpy as np
class StopForward(Exception):
    pass
def main():
    argv = sys.argv[1:]; cut = argv.index("--"); head, bargv = argv[:cut], argv[cut + 1:]
    code = head[0]; pixp = head[head.index("--pix") + 1]; outp = head[head.index("--feat-out") + 1]
    sys.path.insert(0, code)
    import torch, torch.nn.functional as Fn
    import refcv8_bridge as B, run_bridge8 as RB8
    z = np.load(pixp); ptok = [str(t) for t in z["tokens"]]; pos = {t: i for i, t in enumerate(ptok)}
    col, row, val = z["col"], z["row"], z["valid"]
    feats = {}; st = {"pending": None, "tap": None, "n": 0}
    class Tap(torch.nn.Module):
        def __init__(self, orig): super().__init__(); self.orig = orig; self.fmap = None
        def forward(self, fmap): self.fmap = fmap; raise StopForward()
    o_load, o_seed, o_run = B.load_refcv8, B.scene_seed, B.run_model8
    def load_w(*a, **k):
        o = o_load(*a, **k); core = o[0].core
        st["tap"] = Tap(core.agent_head); core.agent_head = st["tap"]
        st["gh"], st["gw"] = [int(v) for v in core.cfg.encoder.grid_shape]
        return o
    def seed_w(arm_seed, tok):
        s = o_seed(arm_seed, tok); st["pending"] = (tok, s); return s
    def run_w(model, rows_u8, decl, nav, vmax, hist, grid, valid, steps, seed, device, r8_nav=None):
        tok, s = st["pending"]; assert s == seed
        tap = st["tap"]; tap.fmap = None
        try:
            o_run(model, rows_u8, decl, nav, vmax, hist, grid, valid, steps, seed, device, r8_nav)
            raise RuntimeError("the tap did not stop the forward: hook unreachable")
        except StopForward:
            pass
        fm = tap.fmap
        assert fm is not None and fm.shape[1] == st["gh"] * st["gw"], (None if fm is None else tuple(fm.shape), st["gh"], st["gw"])
        u = pos[tok]
        fmap = fm.float().transpose(1, 2).reshape(1, fm.shape[2], st["gh"], st["gw"])
        g = torch.tensor(np.stack([(col[u] + 0.5) / 1024 * 2 - 1, (row[u] + 0.5) / 416 * 2 - 1], -1), dtype=torch.float32, device=fmap.device)[None, None]
        f = Fn.grid_sample(fmap, g, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, :].T      # [56,F]
        feats[tok] = (f * torch.as_tensor(val[u], device=f.device)[:, None]).half().cpu().numpy()
        st["n"] += 1
        v0 = B.v0_of(decl)
        return {"traj": np.zeros((8, 2)), "traj_f32": np.zeros((8, 2), np.float32), "v0": v0, "diag": {}, "prior_emitted_path": None, "prior_emitted_path_f32": None, "prior_emitted_ctrl": None}
    B.load_refcv8, B.scene_seed, B.run_model8 = load_w, seed_w, run_w
    t0 = time.time(); rc = RB8.main(bargv)
    order = [t for t in ptok if t in feats]
    np.savez(outp, tokens=np.array(order), feat=np.stack([feats[t] for t in order]), gh=st["gh"], gw=st["gw"])
    print("ZZA1FEATS", json.dumps({"n": len(order), "F": int(feats[order[0]].shape[1]), "gh": st["gh"], "gw": st["gw"], "rc": rc, "wall_s": round(time.time() - t0, 1)}), flush=True)
    return rc
sys.exit(main())
