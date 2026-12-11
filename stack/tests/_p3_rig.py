"""Shared CPU rig for the refcv10 P3 tests (`--wp-index on`, smoke width, the REAL trainer's pin + loss path)."""
from __future__ import annotations

import importlib.util
import os
import sys

import pytest

torch = pytest.importorskip("torch")

_HERE = os.path.dirname(os.path.abspath(__file__))
_STACK = os.path.dirname(_HERE)
for _p in (_STACK, os.path.join(_STACK, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TRAINER_PY = os.path.join(_STACK, "scripts", "refc_v3_train.py")
REFC_PY = os.path.join(_STACK, "tanitad", "refs", "refc.py")

#: the NAVSIM line's diffusion path (A1X-C: `--sampler ddim` + F1-F6), the smoke rig's v0-conditioned alat vocabulary
F1_F6 = ["--f1-random-t", "--f2-dd-step", "--f3-per-layer", "--f4-adaln", "--f5-focal", "--f5-emitting-conf", "--f6-w-u0-zero"]
CORE = ["--arm", "hier", "--sampler", "ddim", "--anchor-v0-conditioned", "--anchor-control-units", "alat",
        "--n-anchors", "20", "--ego-history", "--residual-prior", "ha0_ext_pose"]
AGENTS = ["--agents", "head", "--agent-queries", "8", "--w-agent", "1.0", "--agent-join", "j.xz"]
WPI = ["--wp-index", "on"]
A_LON = (-2.0, -1.0, 0.0, 1.0, 2.0)
A_LAT = (-1.5, -0.5, 0.0, 0.5)


def load_trainer(path: str = TRAINER_PY, name: str = "refc_v3_train_p3"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(T, argv, seed: int = 0):
    """(args, cfg, model): the trainer's own parser -> `_pin_trainer_cfg` -> `RefCV3Model`."""
    args = T.build_parser().parse_args(list(argv) + ["--out", "z"])
    cfg = T._pin_trainer_cfg(T.v3.refc_v3_smoke_config(args.arm == "hier"), args)
    torch.manual_seed(seed)
    model = T.v3.RefCV3Model(cfg)
    dec = model.core.decoder
    if bool(getattr(dec, "anchor_v0_cond", False)):
        with torch.no_grad():
            dec.anchor_controls.copy_(torch.cartesian_prod(torch.tensor(A_LON), torch.tensor(A_LAT)).to(dec.anchor_controls.dtype))
    return args, cfg, model


def batch_for(T, cfg, n_agents: int = 8):
    eps = T._synth_episodes(2, cfg.core, seed=0)
    ds = T.V3Dataset(eps, window=cfg.core.window, max_horizon=20, channels=cfg.core.encoder.in_channels)
    ds.ego_history = cfg.core.ego_history is not None
    b = torch.utils.data.default_collate([ds[0], ds[7], ds[23], ds[31]])
    B = 4
    g = torch.Generator().manual_seed(7)
    b["agent_box"] = torch.rand(B, n_agents, 4, generator=g) * 20 + 1
    b["agent_yaw"] = torch.rand(B, n_agents, generator=g) * 2 - 1
    b["agent_cls"] = torch.randint(0, 3, (B, n_agents), generator=g)
    v = torch.ones(B, n_agents, dtype=torch.bool)
    v[1, n_agents // 2:] = False
    b["agent_valid"] = v
    b["agent_occ"] = torch.zeros(B, n_agents)
    b["agent_rates"] = torch.zeros(B, n_agents, 3)
    b["agent_rates_mask"] = torch.zeros(B, n_agents, dtype=torch.bool)
    b["agent_label"] = torch.ones(B, dtype=torch.bool)
    b["nav_cmd"] = torch.ones(B, dtype=torch.long)
    b["nav_valid"] = torch.ones(B, dtype=torch.bool)
    return b


def loss_backward(T, model, batch, seed: int = 1):
    model.train()
    torch.manual_seed(seed)
    losses = T.compute_losses_v3(model, batch, "cpu", mode="diffusion")
    losses["loss"].backward()
    return losses


def open_gates(model, value: float = 0.5):
    """The warm-restart state: A1's `agent_gate` is trained (non-zero), the new bias head's output layer is at its ZERO init."""
    with torch.no_grad():
        for ly in model.core.decoder.layers:
            ly.agent_gate.fill_(value)


def wp_params(model):
    return {n: p for n, p in model.named_parameters() if ".wp_index." in n}


def gmax(p) -> float:
    return -1.0 if p.grad is None else float(p.grad.abs().max())
