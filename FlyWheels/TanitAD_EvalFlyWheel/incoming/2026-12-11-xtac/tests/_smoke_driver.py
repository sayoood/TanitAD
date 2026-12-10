"""Subprocess driver of the real-bridge smoke (run with ``python -I``).  It runs the REAL ``run_bridge8.main`` (through ``tac_probe.main``) over 5 synthetic tokens on
CPU with STAND-INS for the four things that need a real A1 checkpoint / the pod's frame bank:

  * ``B.load_refcv8``           -> a tiny REAL ``RefCV3Model`` (refcv8 seams, resnet18 at 416 x 1024, window 8, 9 input channels), random weights = the "stand-in
                                   checkpoint" (the ``--ckpt`` file is a dummy; its md5 is read for real);
  * ``B.hires_lift_for_rig``    -> constant grid / valid (the stand-in perception branch ignores them);
  * ``B.BankNavtest416``        -> a class with the bank's interface over random uint8 frames (``rigs`` present, so no log pickle is read);
  * (the model's ``_lift_bank_hires`` is an opaque object: only passed to the replaced lift).

EVERYTHING ELSE is the banked code, unedited: ``run_bridge8.main`` (arg parsing, token selection, rows / seam / manifest writing, KPR, the per-arm loop),
``refcv8_bridge.declare8 / nav_input8 / speed_input8 / ego_history_poses / pack_rows / scene_seed / run_model8 / knots_to_navsim / prior_model_free``.
usage: _smoke_driver.py <tree> <out_dir> <xtac-arm> [extra tac_probe head args...]"""
import dataclasses as _dc
import hashlib
import json
import os
import sys

tree, out_dir, arm, *extra = sys.argv[1:]
tree = os.path.abspath(tree).replace("\\", "/")
os.environ["TANITAD_REPO"] = tree
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
inc = f"{tree}/FlyWheels/TanitAD_EvalFlyWheel/incoming"
os.environ["R8_BATTERY_CODE"] = f"{inc}/2026-10-15-refcv8-milestone-battery/code"
os.environ["R8_LAUNCH_TREE"] = tree
os.environ["R8_EVAL_KIT"] = os.environ.get("R8_EVAL_KIT", tree)
here = os.path.dirname(os.path.abspath(__file__))
kit = os.path.dirname(here)
sys.path.insert(0, os.path.join(kit, "code"))
sys.path.insert(0, f"{tree}/stack/tests")
sys.path.insert(0, f"{tree}/stack/scripts")
code = f"{inc}/2026-10-19-refcv8-navsim/code"
sys.path.insert(0, code)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import refcv8_bridge as B  # noqa: E402
import _refcv8_rig as R  # noqa: E402
import tac_probe as TP  # noqa: E402

TOK = [f"smoke{i}" for i in range(5)]
LOGS = [f"log{i // 2}" for i in range(5)]


def tiny_model():
    from tanitad.refs.refc_agents import AgentSeamConfig
    from tanitad.refs import refcv6_tactical as v6tac
    T = R.trainer()
    args = T.build_parser().parse_args(["--arm", "hier", "--sampler", "ddim", "--anchor-v0-conditioned", "--anchor-control-units", "alat",
                                        "--n-anchors", str(len(R.A_LON) * len(R.A_LAT)), "--ego-history", "--residual-prior", "ha0_ext_pose",
                                        "--out", "_unused"] + R.F1_F6)
    cfg = T._pin_trainer_cfg(T.v3.refc_v3_smoke_config(True), args)
    cfg.tac_vocab_version = "v7.0"
    cfg.core.window = 8
    cfg.core.encoder = _dc.replace(cfg.core.encoder, trunk="timm", trunk_name="resnet18.a1_in1k", trunk_pretrained=False, in_channels=9, image_size=416,
                                   image_width=1024)
    cfg.core.agents = AgentSeamConfig(enable=True)
    cfg.core.decoder.cross_agent = True
    cfg.tac_decoder_v6 = True
    cfg.tac_decoder_cfg = v6tac.TacticalDecoderConfig(d_model=32, n_layers=1, n_heads=4, ff_mult=2, d_agent=int(cfg.core.decoder.d), d_bev=R.D_BEV,
                                                      sources=("agent", "bev"))
    cfg.max_speed_onehot_v6 = True
    cfg.core.speed_ceiling_filter = True
    cfg.refcv8.enable = True
    cfg.refcv8.n_alloc = 8
    torch.manual_seed(0)
    m = T.v3.RefCV3Model(cfg)
    m._perception = R.FakeBranch(R.D_BEV)
    with torch.no_grad():
        m.core.decoder.anchor_controls.copy_(R.grid())
    g = torch.Generator().manual_seed(1234)        # random weights are NOT enough: the tactical gates are zero-init, so every feed would be inert
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.startswith(("tac_behaviour_gate_v6.", "gstr_film.", "tac_latent_proj.", "scorer.goal_point", "core.decoder.tgt_proj", "core.decoder.tgt_film")):
                p.add_(0.3 * torch.randn(p.shape, generator=g))
        m.goal_gate.fill_(0.8)
    m.eval()
    m._lift_bank_hires = object()
    return cfg, m


def load_refcv8(ckpt, config, device="cpu", precision="auto"):
    cfg, m = tiny_model()
    rec = {"decoder_steps": int(cfg.core.decoder.diffusion_steps), "state_dict": {"step": 0}}
    return m, cfg, None, rec, {"precision": "fp32", "device": device, "stand_in": True}


class FakeBank:
    def __init__(self, root):
        self.root = root
        self.prov = {t: {"mean_px": 100.0} for t in TOK}
        self.mean_px = 100.0
        self.rigs = {"rig0": {"rig_key": "rig0"}}

    def load(self, key):
        rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:6], 16))
        a = rng.integers(20, 255, size=(4, 416, 1024, 3), dtype=np.uint8)
        return a, "rig0", hashlib.sha256(a.tobytes()).hexdigest()[:16]


def lift(rig, road_z, bank):
    return torch.zeros(1, 1, 1, 2), torch.ones(1, 1, 1, dtype=torch.bool), {"stand_in": True}


B.load_refcv8, B.hires_lift_for_rig, B.BankNavtest416 = load_refcv8, lift, FakeBank

os.makedirs(out_dir, exist_ok=True)
cmd = {"v": [0.0, 1.0]}
toks = {}
for i, t in enumerate(TOK):
    st = [{"ego_pose": [10.0 * (j - 3) * 0.5 + i, 0.0, 0.0], "ego_velocity": [10.0 + i, 0.0], "ego_acceleration": [0.0, 0.0],
           "driving_command": [0, 1, 0, 0] if i % 2 else [1, 0, 0, 0]} for j in range(4)]
    h = [[(k + 1) * 0.5 * (10.0 + i), 0.05 * k * (i - 2), 0.0] for k in range(8)]
    toks[t] = {"stage": 1, "scene_token": t, "fingerprint": f"fp{i}", "log_name": LOGS[i], "map_name": "m", "ego_statuses": st,
               "timestamps_us": [1_000_000 + 500_000 * j for j in range(4)], "human_future_poses": h, "cv_poses": h}
inp = os.path.join(out_dir, "inputs.json")
json.dump({"tokens": toks}, open(inp, "w"))
json.dump({"summary": {"median": -0.35}}, open(os.path.join(out_dir, "road.json"), "w"))
json.dump({"tokens": TOK}, open(os.path.join(out_dir, "sample.json"), "w"))
open(os.path.join(out_dir, "dummy.pt"), "wb").write(b"stand-in checkpoint")
open(os.path.join(out_dir, "cfg.json"), "w").write("{}")
sys.argv = ["tac_probe.py", code, "--xtac-arm", arm, *extra, "--", "--split", "navtest", "--arms", "R8_LEGAL,R8_LEGAL_s1", "--inputs", inp, "--bank1", out_dir,
            "--bank1-kind", "navtest", "--road-plane", os.path.join(out_dir, "road.json"), "--ckpt", os.path.join(out_dir, "dummy.pt"),
            "--config", os.path.join(out_dir, "cfg.json"), "--device", "cpu", "--threads", "2", "--out", os.path.join(out_dir, "bridge"),
            "--tokens-file", os.path.join(out_dir, "sample.json")]
if arm == "PLAIN":                     # the unwrapped banked bridge: the identity reference of OWN
    import run_bridge8 as RB8
    sys.exit(RB8.main(sys.argv[sys.argv.index("--") + 1:]))
sys.exit(TP.main(sys.argv[1:]))
