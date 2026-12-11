"""test_r9_pr_v1_train_inputs.py -- `stack/ops/r9e3_read/r9_pr_v1_train_inputs.py` on synthetic files (CPU; a tiny torch file for the mmap read)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[1] / "ops" / "r9e3_read"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))
import r9_pr_v1_train_inputs as T  # noqa: E402


def test_ws_list_known_values():
    # ws <= N - 24: the dataset index is t < N - W - 22 (MEASURED 2026-12-06: windows at N-22 / N-23 were refused by r7_roll's window check)
    assert T.ws_list(199)[0] == 7 and T.ws_list(199)[-1] == 172 and len(T.ws_list(199)) == 34
    assert T.ws_list(205)[-1] == 177 and T.ws_list(206)[-1] == 182
    assert T.ws_list(10) == []                                                                         # too short: no window
    assert T.ws_list(199)[-1] != 177                                                                   # regression arm: the old N-22 tail would keep ws 177 (refused by the dataset)


def test_build_windows_with_real_mmap_read(tmp_path):
    torch = pytest.importorskip("torch")
    p = tmp_path / "cA.v2ep.pt"
    torch.save({"poses": torch.zeros(199, 4), "jpeg_buf": torch.zeros(10)}, p)
    w = T.build_windows(["cA"], str(tmp_path))
    assert w["cA"] == T.ws_list(199)
    with pytest.raises(SystemExit):
        T.build_windows(["missing"], str(tmp_path))


def test_remap_refuses_missing_and_eval_files(tmp_path):
    base = {"--x": "1"}
    f = {k: tmp_path / k.strip("-") for k in T.TRAIN_OVERRIDES}
    for p in f.values():
        p.write_text("x")
    ov = {k: str(v) for k, v in f.items()}
    r = T.build_remap(base, ov, check_files=True, md5=False)
    assert r["--x"] == "1" and r["--eval-cache"] == ov["--eval-cache"]
    with pytest.raises(SystemExit):
        T.build_remap(base, ov, check_files=True)                                                      # md5 of the fake v9 file is not the train release's
    ov2 = dict(ov, **{"--eval-labels": "/x/s2_labels_v8_eval.jsonl.gz"})
    with pytest.raises(SystemExit):
        T.build_remap(base, ov2, check_files=False)                                                    # an EVAL label file is refused
    ov3 = dict(ov, **{"--eval-cache": str(tmp_path / "nope")})
    with pytest.raises(SystemExit):
        T.build_remap(base, ov3, check_files=True, md5=False)


def test_patch_config_only_edit():
    cfg = {"argv": ["--a", "1", "--r8-v9-eval-md5", "6b5c7f207cffc3b7eb3cd527fd433599", "--b", "2"], "argv_effective": ["--r8-v9-eval-md5", "6b5c7f207cffc3b7eb3cd527fd433599"], "other": {"k": 1}}
    new, diffs = T.patch_config(cfg)
    assert new["argv"][3] == T.TRAIN_V9_MD5 and new["argv_effective"][1] == T.TRAIN_V9_MD5 and len(diffs) == 2
    assert cfg["argv"][3] == "6b5c7f207cffc3b7eb3cd527fd433599"                                         # the source is not mutated
    new["argv"][3] = cfg["argv"][3]
    new["argv_effective"][1] = cfg["argv_effective"][1]
    assert new == cfg                                                                                  # nothing else changed
    with pytest.raises(SystemExit):
        T.patch_config({"argv": ["--a", "1"]})
