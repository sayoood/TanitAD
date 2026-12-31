"""MM 2026-12-02: CTRL-FRAME per run inside forecast_dump.partition (card sec 6). CPU, synthetic records only.
Run (whole file):  CUDA_VISIBLE_DEVICES=-1 VAGT_DUMP_FIXTURE=1 python -m pytest -q -p no:cacheprovider forecast/build/dump/tests/test_ctrl_frame_dump.py
Deliberate-regression arms: a slot 100 ms off its target must REFUSE; a check that cannot see the swap (mutated to always pass) must REFUSE."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["VAGT_DUMP_FIXTURE"] = "1"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import pytest  # noqa: E402

import forecast_dump as F  # noqa: E402

HF = F.HF
T0 = 1_700_000_000_000_000


def _rec(token="tok1", off_us=(20_000, 21_000, 22_000), pop="train"):
    slots = []
    for s in range(3):
        tgt = T0 - HF.OFFSETS_US[s]
        slots.append(HF.FrameSlot(s, "logT", token if s == 0 else f"{token}~{s}", tgt, (tgt + off_us[s],), (float(s), 0.0, 0.0)))
    return HF.HistRecord("logT", token, pop, tuple(slots), ((0.0, 0.0, 0.0),) * 3, "test")


class _Hist:
    population = "test"

    def __init__(self, recs):
        self.recs = recs

    def resolve(self, log, token, mode="true"):
        return self.recs[token]


@pytest.fixture(autouse=True)
def _reset():
    for k in ("n_checked", "n_swap_caught", "n_swap_uncatchable"):
        F.CTRL_FRAME[k] = 0
    yield


def test_timestamped_records_pass_and_their_swap_is_caught():
    h = _Hist({"a": _rec("a"), "b": _rec("b")})
    ready, miss, recs = F.partition(h, "hc40", [("logT", ["a", "b"], None)])
    assert ready == {"logT": ["a", "b"]} and miss == {}
    assert F.CTRL_FRAME["n_checked"] == 2 and F.CTRL_FRAME["n_swap_caught"] == 2 and F.CTRL_FRAME["n_swap_uncatchable"] == 0


def test_REGRESSION_a_slot_100ms_off_its_target_refuses():
    h = _Hist({"a": _rec("a", off_us=(20_000, 100_000, 22_000))})
    with pytest.raises(F.Refused, match="CTRL-FRAME FAIL"):
        F.partition(h, "hc40", [("logT", ["a"], None)])


def test_REGRESSION_a_check_blind_to_the_swap_refuses(monkeypatch):
    real = HF.check_frame_record
    calls = {"n": 0}

    def blind(rec, tol_us=HF.TOL_US):
        calls["n"] += 1
        r = real(rec, tol_us=tol_us)
        return {**r, "ok": True, "problems": []}
    monkeypatch.setattr(HF, "check_frame_record", blind)
    h = _Hist({"a": _rec("a")})
    with pytest.raises(F.Refused, match="regression NOT caught"):
        F.partition(h, "hc40", [("logT", ["a"], None)])
    assert calls["n"] == 2


def test_fixture_records_without_timestamps_count_as_uncatchable_not_failed():
    h = F.FixtureHistIndex({"missing": ["m"]})
    ready, miss, _ = F.partition(h, "navtest", [("logX", ["x1", "x2", "m"], None)])
    assert ready == {"logX": ["x1", "x2"]} and miss == {"logX": ["m"]}
    assert F.CTRL_FRAME["n_checked"] == 2 and F.CTRL_FRAME["n_swap_uncatchable"] == 2 and F.CTRL_FRAME["n_swap_caught"] == 0
