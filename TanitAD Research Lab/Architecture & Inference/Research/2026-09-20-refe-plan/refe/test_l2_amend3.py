"""PREREG_LEVEL2 AMENDMENT 3: (1) every CTRL-REPRO setting starts from cleared model caches (model.py keys _pos3d_cache on the input dtype, not the
autocast state); (2) CTRL-PASS takes --deterministic and --fixture, both required, and the spread fixture spans every fold."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_common as C  # noqa: E402
import l2_controls as L  # noqa: E402
import l2_repro as R  # noqa: E402
from test_l2_gate import env  # noqa: E402,F401  (fixture)
from tiny import tiny_model  # noqa: E402


def _ctx(model, img):
    with torch.no_grad():
        return C.trunk_visual_ctx(model, img, None).float()


def test_fp32_after_bf16_autocast_is_poisoned_and_clearing_restores_bit_exactness():
    m = tiny_model(0).eval()
    img = torch.rand(2, m.cfg.n_cameras, 3, m.cfg.img_h, m.cfg.img_w)
    fresh = _ctx(m, img)
    C.clear_model_caches(m)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _ctx(m, img)
    poisoned = _ctx(m, img)
    assert not torch.equal(fresh, poisoned)          # THE DEFECT: the fp32 forward reuses the frustum the bf16 forward cached under the float32 key
    assert C.clear_model_caches(m) >= 1
    assert torch.equal(fresh, _ctx(m, img))           # THE REPAIR


def test_repro_clears_the_caches_before_every_setting_and_records_it(env, monkeypatch, tmp_path):
    calls = []
    real_clear, real_score = C.clear_model_caches, R.score_tokens
    monkeypatch.setattr(C, "clear_model_caches", lambda model: calls.append("clear") or real_clear(model))
    monkeypatch.setattr(R, "score_tokens", lambda *a, **k: calls.append("score") or real_score(*a, **k))
    out = tmp_path / "ctrl_repro.json"
    R.main(["--index", str(env["idx"]), "--ckpt", "d.pt", "--ckpt-sha256", "0" * 64, "--calib-table", "d.json", "--calib", "baked", "--trunk-precision", "bf16",
            "--scorer-precision", "fp32", "--tf32", "on", "--n-tokens", "6", "--batch", "4", "--device", "cpu", "--out", str(out), "--sweep"])
    assert calls.count("score") == 4 and calls[:8] == ["clear", "score"] * 4      # never two scorings without a clear between them
    assert all(calls[i - 1] == "clear" for i, c in enumerate(calls) if c == "score")
    j = json.load(open(out))
    assert len(j["combos"]) == 4 and all(isinstance(c["caches_cleared_before"], int) for c in j["combos"].values())


def test_spread_rows_spans_every_fold_in_pool_order():
    class P:
        n = 40
        fold = np.array([i // 8 for i in range(40)])                            # 8 rows per fold, folds 0..4, in order
    rows = C.spread_rows(P(), 16)
    assert [int(P.fold[r]) for r in rows] == [0] * 4 + [1] * 3 + [2] * 3 + [3] * 3 + [4] * 3
    assert list(rows[:4]) == [0, 1, 2, 3] and list(rows[4:7]) == [8, 9, 10]


def test_spread_rows_refuses_a_fold_with_too_few_rows():
    class P:
        n = 10
        fold = np.array([0] * 9 + [1])
    with pytest.raises(ValueError):
        C.spread_rows(P(), 16)


@pytest.mark.parametrize("missing", ["--deterministic", "--fixture"])
def test_pass_flags_are_required(missing, tmp_path):
    argv = ["pass", "--index", "i", "--ckpt", "c", "--ckpt-sha256", "s", "--calib-table", "t", "--calib", "baked", "--device", "cpu", "--out", str(tmp_path / "o.json"),
            "--deterministic", "off", "--fixture", "first"]
    i = argv.index(missing)
    del argv[i:i + 2]
    with pytest.raises(SystemExit):
        L.main(argv)


def test_pass_deterministic_on_refuses_without_the_cublas_workspace(monkeypatch, tmp_path):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(SystemExit, match="CUBLAS_WORKSPACE_CONFIG"):
        L.main(["pass", "--index", "i", "--ckpt", "c", "--ckpt-sha256", "s", "--calib-table", "t", "--calib", "baked", "--device", "cpu", "--out", str(tmp_path / "o.json"),
                "--deterministic", "on", "--fixture", "first"])
