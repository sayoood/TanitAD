"""ZG (zg_forecast.py) tests, CPU, tiny synthetic heads.  Run: CUDA_VISIBLE_DEVICES=-1 python -m pytest -q -p no:cacheprovider test_zg_forecast.py (tanitad venv)"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

import zg_forecast as ZG


def test_healthy_forecast_head_passes_and_history_params_carry_nonzero_exp_avg():
    ck, names = ZG._train("good")
    r = ZG.check(ck)
    assert r["PASS"], r["reasons"]
    assert set(r["history_params"]) == {"e_time", "w_ego.weight", "w_ego.bias"}
    assert all(v["exp_avg_abs_sum"] > 0.0 for v in r["history_params"].values())
    assert r["parent_zg_pass"] is True and r["n_params"] == len(names)


def test_regression_w_ego_state_removed_must_fail():
    ck, names = ZG._train("good")
    r = ZG.check(ZG._drop_state(ck, names, "w_ego"))
    assert not r["PASS"] and any("w_ego" in x for x in r["reasons"])


@pytest.mark.parametrize("prefix", ["e_time", "fut.weight", "w_ego.bias"])
def test_any_head_parameter_state_removed_fails(prefix):
    ck, names = ZG._train("good")
    r = ZG.check(ZG._drop_state(ck, names, prefix))
    assert not r["PASS"] and any(prefix in x for x in r["reasons"])


@pytest.mark.parametrize("kind", ["ego_zero_grad", "trunk_param", "trunk_tensor"])
def test_planted_defects_fail(kind):
    ck, _ = ZG._train(kind)
    r = ZG.check(ck)
    assert not r["PASS"] and r["reasons"]


def test_trunk_param_in_the_optimiser_is_named_by_count():
    ck, _ = ZG._train("trunk_param")
    assert any("trunk" in x.lower() or "optimiser holds" in x for x in ZG.check(ck)["reasons"])


def test_parent_format_checkpoint_is_refused():
    ck, _ = ZG._train("good")
    ck["format"] = "vagt_head/1"
    r = ZG.check(ck)
    assert not r["PASS"] and "not a forecast head" in r["reasons"][0]


def test_selftest_entry_point_is_green():
    assert ZG.selftest() == 0
