"""CPU tests for the A1X-C resume-control tools (a1x_stage.sh R1, a1x_r2_check.py R2, a1x_r3_check.py R3), on synthetic files,
each with a MUST-FAIL case. R2 uses the tree's real WeightEMA (stack/tanitad/train/weight_ema.py) when importable (set A1X_STACK)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
STACK = Path(os.environ.get("A1X_STACK", Path(__file__).resolve().parents[5] / "stack"))


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _bash():
    for c in (shutil.which("bash"), "C:/Program Files/Git/bin/bash.exe"):
        if c and Path(c).exists() and "system32" not in c.lower():
            return c
    pytest.skip("no (git) bash")


# ----------------------------------------------------------------------------------------------- R1
def _stage(tmp, a1, target, **env):
    e = dict(os.environ, A1_DIR=str(a1), TARGET=str(target), RECORD=str(tmp / "rec.json"))
    e.setdefault("MIN_FREE_KB", "1"); e.update(env)
    return subprocess.run([_bash(), str(TOOLS / "a1x_stage.sh")], env=e, capture_output=True, text=True, encoding="utf-8")


def _a1(tmp):
    a1 = tmp / "a1"
    a1.mkdir()
    for f, b in (("ckpt.pt", b"CKPT" * 1000), ("model_ema.pt", b"EMA" * 10), ("ckpt_ema_12478.pt", b"EMA12478")):
        (a1 / f).write_bytes(b)
    return a1


def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def test_r1_stages_copy_and_leaves_a1_untouched(tmp_path):
    a1, tgt = _a1(tmp_path), tmp_path / "x"
    before = {f: _md5(a1 / f) for f in ("ckpt.pt", "model_ema.pt", "ckpt_ema_12478.pt")}
    r = _stage(tmp_path, a1, tgt)
    assert r.returncode == 0, r.stderr + r.stdout
    assert _md5(tgt / "ckpt.pt") == before["ckpt.pt"] and not (tgt / "ckpt.pt.part").exists()
    assert {f: _md5(a1 / f) for f in before} == before
    rec = json.loads((tmp_path / "rec.json").read_text())
    assert rec["verdict"] == "R1_PASS" and rec["a1_md5_before"] == rec["a1_md5_after"] == before
    assert _stage(tmp_path, a1, tgt).returncode == 0            # idempotent re-verify


def test_r1_refuses_a_target_holding_a_different_ckpt(tmp_path):
    """MUST-FAIL: another run's ckpt.pt in the target is never overwritten."""
    a1, tgt = _a1(tmp_path), tmp_path / "x"
    tgt.mkdir()
    (tgt / "ckpt.pt").write_bytes(b"SOMEONE ELSE")
    r = _stage(tmp_path, a1, tgt)
    assert r.returncode == 2 and "REFUSED" in r.stderr
    assert (tgt / "ckpt.pt").read_bytes() == b"SOMEONE ELSE"


def test_r1_fails_on_missing_a1_file_and_low_disk(tmp_path):
    a1, tgt = _a1(tmp_path), tmp_path / "x"
    (a1 / "model_ema.pt").unlink()
    assert _stage(tmp_path, a1, tgt).returncode == 3
    a1b = tmp_path / "a1b"
    a1b.mkdir()
    for f in ("ckpt.pt", "model_ema.pt", "ckpt_ema_12478.pt"):
        (a1b / f).write_bytes(b"z")
    r = _stage(tmp_path, a1b, tmp_path / "y", MIN_FREE_KB=str(10 ** 12))
    assert r.returncode == 4 and not (tmp_path / "y" / "ckpt.pt").exists()


# ----------------------------------------------------------------------------------------------- R2
torch = pytest.importorskip("torch")


class _Scalar(torch.nn.Module):
    """a 0-dim float parameter, as A1's real checkpoint carries (the case that crashed R2's byte view at the first A1X-C fire)"""
    def __init__(self):
        super().__init__()
        self.g = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        return x * self.g


def _ema_pair(tmp, perturb=False, drop_ema=False, step=12478, scalar=False, perturb_scalar=False):
    sys.path.insert(0, str(STACK))
    try:
        from tanitad.train import weight_ema as W
    except Exception:
        pytest.skip("stack/tanitad/train/weight_ema.py not importable (set A1X_STACK)")
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.BatchNorm1d(3), torch.nn.Linear(3, 2).to(torch.bfloat16))
    if scalar:
        m = torch.nn.Sequential(torch.nn.Linear(4, 3), _Scalar(), torch.nn.Linear(3, 2))
    ema = W.WeightEMA(m, 0.9998)
    for _ in range(5):
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.01)
        ema.update(m)
    ck = {"model": m.state_dict(), "step": step, **({} if drop_ema else {"ema": ema.state_dict()})}
    only = {"model": ema.model_state_dict(m), "step": step, "ema_decay": ema.decay, "num_updates": int(ema.num_updates),
            "kind": "ema_model_only"}
    if perturb:
        k = next(iter(ck["ema"]["shadow"]))
        ck["ema"]["shadow"][k] = ck["ema"]["shadow"][k].clone()
        ck["ema"]["shadow"][k].view(-1)[0] += 1e-7
    if perturb_scalar:
        k = next(n for n, t in ck["ema"]["shadow"].items() if t.dim() == 0)
        ck["ema"]["shadow"][k] = ck["ema"]["shadow"][k].clone() + 1e-7
    torch.save(ck, tmp / "ckpt.pt")
    torch.save(only, tmp / "model_ema.pt")
    return tmp / "ckpt.pt", tmp / "model_ema.pt"


def test_r2_bit_exact_passes(tmp_path):
    c, e = _ema_pair(tmp_path)
    r = _mod("a1x_r2_check").main(["--staged", str(c), "--a1-ema", str(e), "--out", str(tmp_path / "r2.json")])
    d = json.loads((tmp_path / "r2.json").read_text())
    assert r == 0 and d["verdict"] == "R2_PASS" and d["n_compared_bit_equal"] > 0 and d["n_differ"] == 0, d


def test_r2_zero_dim_shadow_tensor_is_compared_and_passes(tmp_path):
    """A1's real ckpt carries 0-dim float parameters; R2 must COMPARE them (the old byte view raised RuntimeError at the first fire)."""
    c, e = _ema_pair(tmp_path, scalar=True)
    ck = torch.load(c, map_location="cpu", weights_only=False)
    assert any(t.dim() == 0 for t in ck["ema"]["shadow"].values()), "the fixture must carry a 0-dim shadow tensor, else this test is vacuous"
    r = _mod("a1x_r2_check").main(["--staged", str(c), "--a1-ema", str(e), "--out", str(tmp_path / "r2.json")])
    d = json.loads((tmp_path / "r2.json").read_text())
    assert r == 0 and d["verdict"] == "R2_PASS" and d["n_differ"] == 0, d


def test_r2_zero_dim_one_ulp_off_fails(tmp_path):
    """MUST-FAIL: a 1e-7 change to the 0-dim tensor alone is caught bitwise."""
    c, e = _ema_pair(tmp_path, scalar=True, perturb_scalar=True)
    assert _mod("a1x_r2_check").main(["--staged", str(c), "--a1-ema", str(e)]) == 1


def test_r2_one_ulp_off_fails(tmp_path):
    """MUST-FAIL: a single element differing by 1e-7 is caught (bitwise, not allclose)."""
    c, e = _ema_pair(tmp_path, perturb=True)
    assert _mod("a1x_r2_check").main(["--staged", str(c), "--a1-ema", str(e)]) == 1


def test_r2_no_ema_or_wrong_step_fails(tmp_path):
    c, e = _ema_pair(tmp_path, drop_ema=True)
    assert _mod("a1x_r2_check").main(["--staged", str(c), "--a1-ema", str(e)]) == 1
    d2 = tmp_path / "s"
    d2.mkdir()
    c2, e2 = _ema_pair(d2, step=9999)
    assert _mod("a1x_r2_check").main(["--staged", str(c2), "--a1-ema", str(e2)]) == 1


# ----------------------------------------------------------------------------------------------- R3
def _run(tmp, steps=24956, lrs=None, extra_argv=()):
    argv = ["--steps", str(steps), "--warmup", "1000", *extra_argv]
    (tmp / "config.json").write_text(json.dumps({"argv": argv}), encoding="utf-8")
    R = _mod("a1x_r3_check")
    peak = 5e-5
    rows = lrs if lrs is not None else [{"step": 12500, "lr": peak * R.cosine_factor(12500, 1000, steps)}]
    (tmp / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (tmp / "a1m.jsonl").write_text(json.dumps({"step": 1000, "lr": peak}) + "\n", encoding="utf-8")
    return R, ["--run-dir", str(tmp), "--a1-metrics", str(tmp / "a1m.jsonl"), "--out", str(tmp / "r3.json")]


def test_r3_registered_schedule_passes_and_numbers(tmp_path):
    R, a = _run(tmp_path)
    assert R.main(a) == 0
    d = json.loads((tmp_path / "r3.json").read_text())
    assert abs(d["factor_at_resume_step"] - 0.5328) < 1e-3 and abs(d["tf_ratio_at_resume_step_COMPUTED"] - 0.625) < 1e-3
    assert d["first_logged_step"] == 12500 and abs(d["observed_factor"] - 0.5313) < 1e-3


def test_r3_wrong_lr_fails(tmp_path):
    """MUST-FAIL: LR still at A1's annealed ~0 (the resume did not warm-restart) or a fresh-start LR of 1.0."""
    for lr in (7.9e-10, 5e-5):
        R, a = _run(tmp_path, lrs=[{"step": 12500, "lr": lr}])
        assert R.main(a) == 1


def test_r3_wrong_steps_or_tf_fails_and_wait(tmp_path):
    R, a = _run(tmp_path, steps=12478)                    # A1's own steps: factor_at_resume != 0.5328
    assert R.main(a) == 1
    R, a = _run(tmp_path, extra_argv=("--r8-tf-start", "1.0", "--r8-tf-end", "0.0"))
    assert R.main(a) == 1
    R, a = _run(tmp_path, lrs=[{"step": 12450, "lr": 1e-9}])        # nothing after the resume yet
    assert R.main(a) == 3


def test_r3_a_run_still_starting_is_WAIT_not_an_error(tmp_path):
    """The A1X-C fire at 07:04Z: polled 60 s after the fire, the run dir held only ckpt.pt (the trainer was still building its datasets).
    The old tool raised FileNotFoundError on config.json -> rc 2, and the chain's R3 loop stopped a healthy run. A missing config.json or
    metrics.jsonl is WAIT (3)."""
    R = _mod("a1x_r3_check")
    (tmp_path / "ckpt.pt").write_bytes(b"x")
    (tmp_path / "a1m.jsonl").write_text(json.dumps({"step": 1000, "lr": 5e-5}) + "\n", encoding="utf-8")
    a = ["--run-dir", str(tmp_path), "--a1-metrics", str(tmp_path / "a1m.jsonl"), "--out", str(tmp_path / "r3.json")]
    assert R.main(a) == 3 and json.loads((tmp_path / "r3.json").read_text())["verdict"] == "WAIT"
    (tmp_path / "config.json").write_text(json.dumps({"argv": ["--steps", "24956", "--warmup", "1000"]}), encoding="utf-8")
    assert R.main(a) == 3                                   # config written, metrics.jsonl not yet: still WAIT


def test_r3_a_corrupt_config_is_still_an_error(tmp_path):
    """CONTROL: the WAIT is for ABSENT files only; a present but unreadable config.json stays rc 2 (an error, not a wait)."""
    R, a = _run(tmp_path)
    (tmp_path / "config.json").write_text("{not json", encoding="utf-8")
    assert R.main(a) == 2


def test_r3_formulas_match_the_tree():
    sys.path.insert(0, str(STACK))
    try:
        from tanitad.train import lr_schedule as L, refcv8_train as T
    except Exception:
        pytest.skip("stack not importable (set A1X_STACK)")
    R = _mod("a1x_r3_check")
    for s in (0, 500, 1000, 12478, 12500, 24955):
        assert R.cosine_factor(s, 1000, 24956) == L.cosine_factor(s, 1000, 24956)
        assert R.tf_ratio(s, 24956, 1.0, 0.25) == T.tf_ratio(s, 24956, 1.0, 0.25)
