"""Shared test helpers for the SSPOOL tests: patch the trainer's two heavy inputs (C1 -> a tiny real REFe, frames -> seeded noise), argv builders, tensor comparison."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import l2_common as C  # noqa: E402
import l2_train as L2  # noqa: E402
import tiny  # noqa: E402

SHA = "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4"


def patch_trainer(monkeypatch, model=None):
    model = model or tiny.tiny_model()
    monkeypatch.setattr(C, "load_c1", lambda ckpt, sha, device="cpu", test_cfg=None: (model, {}))
    h, w = model.cfg.img_h, model.cfg.img_w

    def fake_inputs(pool, hw, calib, mode, threads):
        def get(idx_):
            g = np.random.default_rng(int(sum(int(i) for i in idx_)))
            return torch.from_numpy(g.random((len(idx_), 4, 3, h, w), dtype=np.float32)), None
        return get
    monkeypatch.setattr(L2, "make_get_inputs", fake_inputs)
    return model


def l2_argv(index, out, arms="s0,red", seed=0, **over):
    a = {"--index": str(index), "--ckpt": "dummy.pt", "--ckpt-sha256": SHA, "--calib-table": "dummy.json", "--calib": "baked", "--out": str(out), "--seed": str(seed), "--arms": arms,
         "--steps": "2000", "--lr": "5e-05", "--warmup": "50", "--weight-decay": "0.01", "--batch": "8", "--gamma": "2.0", "--save-steps": "0,250,500,1000,2000", "--red-seed": "20261127",
         "--trunk-precision": "fp32", "--scorer-precision": "fp32", "--tf32": "off", "--io-threads": "1", "--device": "cpu"}
    a.update(over)
    return [x for kv in a.items() for x in kv]


def ss_argv(index, out, pool="union", arms="s0,red", seed=0, state_every="0", unit_steps="0", **over):
    return l2_argv(index, out, arms, seed, **{"--pool": pool, "--state-every": state_every, "--unit-steps": unit_steps, **over})


def tensors(x, path=""):
    """flatten any nested state into {path: tensor}"""
    if torch.is_tensor(x):
        yield path, x
    elif isinstance(x, dict):
        for k in sorted(x, key=str):
            yield from tensors(x[k], f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from tensors(v, f"{path}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, torch.tensor(float(x))


def diff_ckpt(a: Path, b: Path, steps) -> list:
    """names of every tensor (all saved models, each step in `steps`) that is NOT torch.equal between run dirs a and b."""
    bad = []
    for s in steps:
        A = torch.load(Path(a) / "ckpt" / f"step{s:05d}.pt", map_location="cpu", weights_only=False)["models"]
        B = torch.load(Path(b) / "ckpt" / f"step{s:05d}.pt", map_location="cpu", weights_only=False)["models"]
        TA, TB = dict(tensors(A)), dict(tensors(B))
        if set(TA) != set(TB):
            bad.append(f"step{s}: tensor name sets differ")
            continue
        bad += [f"step{s}{k}" for k in TA if not torch.equal(TA[k], TB[k])]
    return bad


def metrics_lines(run: Path) -> list:
    return [ln for ln in (Path(run) / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
