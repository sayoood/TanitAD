"""A tiny REAL ``RefCV3Model`` with the refcv8 seams (``stack/tests/_refcv8_rig.py``) behind a FAKE ``refcv8_bridge`` with the banked bridge's call structure
(``B.load_refcv8`` once, then per token ``B.scene_seed`` followed by ``B.run_model8``).  The probe's patching path (``tac_probe.install``) is the real one."""
from __future__ import annotations

import hashlib
import os
import types

import numpy as np
import torch

import _refcv8_rig as R  # noqa: E402  (stack/tests, put on sys.path by conftest)
import tac_probe as TP  # noqa: E402

TOKENS = tuple(f"tok{i:02d}" for i in range(8))
LOGS = tuple(f"log{i // 2}" for i in range(8))          # 4 logs x 2 tokens


def tok_seed(tok: str) -> int:
    return int(hashlib.sha256(tok.encode()).hexdigest()[:6], 16)


def build_model(seed: int = 0, **kw):
    T = R.trainer()
    kw.setdefault("n_alloc", 8)
    cfg, m = R.build(T, True, seed=seed, **kw)
    # a non-trivial tactical layer: the zero-init gates / projections would make every feed inert, which hides a missing edit
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.startswith(("tac_behaviour_gate_v6.", "gstr_film.", "tac_latent_proj.", "scorer.goal_point", "core.decoder.tgt_proj", "core.decoder.tgt_film")) \
                    or n in ("goal_gate",):
                p.add_(0.3 * torch.randn(p.shape, generator=g))
        if hasattr(m, "goal_gate"):
            m.goal_gate.fill_(0.8)
    m.eval()
    return cfg, m


class FakeBridge(types.ModuleType):
    """``refcv8_bridge`` stand-in.  ``outs[(arm_seed, tok)]`` keeps every forward's raw output dict."""

    def __init__(self, cfg, model, arm_seeds=(0, 1)):
        super().__init__("refcv8_bridge")
        self.cfg, self.model = cfg, model
        self.outs: dict = {}
        self.state = {"tok": None, "arm_seed": None}
        self.n_load = 0

        def load_refcv8(ckpt, config, device="cpu", precision="auto"):
            self.n_load += 1
            return self.model, self.cfg, None, {}, {}

        def scene_seed(arm_seed, tok):
            self.state.update(tok=tok, arm_seed=arm_seed)
            return int(hashlib.sha256(f"{arm_seed}/{tok}".encode()).hexdigest()[:7], 16)

        def run_model8(model, rows_u8, decl, nav, vmax, hist_poses, grid, valid, steps, seed, device, r8_nav=None):
            tok, aseed = self.state["tok"], self.state["arm_seed"]
            bt = R.batch(self.cfg, 1, seed=tok_seed(tok))
            bt["nav_cmd"] = torch.tensor([tok_seed(tok) % 3])
            out = R.forward(self.cfg, model, bt, seed=int(seed) % (2 ** 31))
            self.outs[(aseed, tok)] = out
            traj = out["traj"].float()[0].numpy().astype(np.float32)
            return {"traj": traj.astype(np.float64), "traj_f32": traj, "diag": {"sel_idx": int(out["sel_idx"][0])}, "v0": float(bt["v0"][0])}

        self.load_refcv8, self.scene_seed, self.run_model8 = load_refcv8, scene_seed, run_model8

    def roll(self, tokens=TOKENS, arm_seeds=(0, 1)):
        """What ``run_bridge8.main`` does per arm per token (the call order), without the file plumbing."""
        out = self.load_refcv8("c", "cfg")
        for aseed in arm_seeds:
            for tok in tokens:
                seed = self.scene_seed(aseed, tok)
                self.run_model8(out[0], None, {"_arm": f"R8_LEGAL{'_s1' if aseed else ''}"}, {}, {}, None, None, None, 2, seed, "cpu", r8_nav=None)
        return out


def write_gt(path: str, tokens=TOKENS, logs=LOGS, seed: int = 0, lat3=None, lon6=None, goal2=None, untag=()):
    n = len(tokens)
    rng = np.random.default_rng(5)
    donor = TP.derangement(list(tokens), list(logs), seed)
    lat3 = np.asarray(rng.integers(0, 3, n) if lat3 is None else lat3, np.int8)
    lon6 = np.asarray(rng.choice([1, 2, 5], n) if lon6 is None else lon6, np.int8)
    goal2 = np.asarray(rng.normal(size=(n, 2)) * 5 + np.array([12.0, 0.0]) if goal2 is None else goal2, np.float64)
    for i in untag:
        lat3[i], lon6[i] = -1, -1
        goal2[i] = np.nan
    np.savez(path, token=np.asarray(tokens), log=np.asarray(logs), goal2=goal2, lat3=lat3, lon6=lon6, donor=np.asarray(donor), cons4=np.full((n, 4), np.nan),
             six_s_available=np.asarray(False), definition=np.asarray("test"))
    return path


def run_arm(arm: str, out_dir: str, *, model_seed: int = 0, gt=None, donor=None, table=None, d1_scale=0.0, tokens=TOKENS, arm_seeds=(0, 1), cfg_model=None):
    """One probe run of ``arm`` on a FRESH identical tiny model; returns (probe, bridge, record)."""
    cfg, m = cfg_model if cfg_model is not None else build_model(model_seed)
    fb = FakeBridge(cfg, m)
    gtobj = TP.GT(gt) if gt else None
    donors = TP.DonorSet(donor) if donor else None
    tab = TP.load_const_table(table) if table else None
    probe = TP.Probe(arm, out_dir, gt=gtobj, donors=donors, table=tab, d1_scale=d1_scale)
    TP.install(fb, probe)
    fb.roll(tokens, arm_seeds)
    rec = probe.store.finish()
    return probe, fb, rec
