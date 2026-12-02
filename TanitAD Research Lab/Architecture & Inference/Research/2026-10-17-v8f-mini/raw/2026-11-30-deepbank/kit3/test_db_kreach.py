"""CPU synthetic tests of db_kreach (counting, masks, verdict, and the REAL DaggerBank.pick / DaggerSwap.apply selection path on a tiny bank).
DaggerSwap.apply is the real method; only ``swap_rows`` (the tensor rebuild, needs a full batch) is stubbed, so the draw / pick / record_idx path is real.
Env DB_KREACH_MUTATE=count|mask|floor|const mutates for the red run."""
import os
import sys
import unittest.mock as mk
from pathlib import Path

import numpy as np
import pytest
import torch

KIT = Path(__file__).resolve().parent
TREE = Path(os.environ.get("DB_KREACH_TREE", "C:/Users/Admin/lever3/tree_cdb"))
for p in (TREE / "stack", TREE / "stack" / "scripts", KIT):
    sys.path.insert(0, str(p))
from tanitad.data import v8f_dagger as G  # noqa: E402
import db_kreach as K  # noqa: E402

MUT = os.environ.get("DB_KREACH_MUTATE", "")
if MUT == "count":      # a counter that ignores tick 3
    _c = K.count_ticks
    K.count_ticks = lambda idx, ticks: {k: v for k, v in _c(idx, ticks).items() if k != 3}
if MUT == "mask":       # a drop3 mask that leaves tick-3 rows OK
    _m = K.mask_reason
    K.mask_reason = lambda reason, tick, mode: _m(reason, tick, "count" if mode == "drop3" else mode)
if MUT == "floor":      # AM4 mutant: the masked modes keep the arm's coverage floor
    K.probe_floor = lambda mode: None
if MUT == "const":      # AM4-revision mutant: the first AM4 form, which lowered COVERAGE_MIN (it changes the matching-constants sha256)
    class _ConstLift:
        def __init__(self, DG, mode):
            self.DG, self.orig, self.floor = DG, DG.COVERAGE_MIN, K.probe_floor(mode)

        def __enter__(self):
            if self.floor is not None:
                self.DG.COVERAGE_MIN = self.floor
            return self

        def __exit__(self, *exc):
            self.DG.COVERAGE_MIN = self.orig
            return False
    K.lifted_floor = _ConstLift

SCALARS = ("ci", "t0", "tick", "j", "r", "e_lat", "dpsi", "reason")


def make_arrays():
    """3 clips x 4 windows; for each (ci, r) three records, ticks 1,2,3; some not OK."""
    rows = [(ci, r, tick) for ci in range(3) for r in (40, 50, 60, 70) for tick in (1, 2, 3)]
    n = len(rows)
    ci, r, tick = (np.array([x[i] for x in rows]) for i in range(3))
    reason = np.zeros(n, np.int8)
    reason[(tick == 3) & (r == 70)] = G.END_EDGE
    reason[(tick == 1) & (r == 40)] = G.OFF_LAT
    a = {k: np.zeros((n,) if k in SCALARS else (n, 2, 3), G.RECORD_FIELDS[k]) for k in G.RECORD_FIELDS}
    a["ci"], a["r"], a["tick"], a["reason"], a["j"], a["t0"] = ci, r, tick, reason, r, r - 10 * tick
    a = {k: np.asarray(v, G.RECORD_FIELDS[k]) for k, v in a.items()}
    return a


def bank(mode="count"):
    a = dict(make_arrays())
    a["reason"] = K.mask_reason(a["reason"], a["tick"], mode)
    return G.DaggerBank(a, {"clips": {}})


def run_swap(b, steps=40, B=24):
    sw = G.DaggerSwap(b, p=1.0, seed=3)
    idxs = []
    with mk.patch.object(G, "swap_rows", lambda batch, rows, rec: {"_nav_kept": 0}):
        for s in range(steps):
            ci = torch.arange(B) % 3
            t = torch.tensor([40, 50, 60, 70])[torch.arange(B) % 4]
            sw.apply({"ci": ci, "t": t, "p10f": torch.zeros(B, 2, 8)}, s)
            idxs.extend(sw.last["record_idx"].tolist())
    return K.count_ticks(idxs, b.a["tick"]), idxs


def test_count_ticks_pure():
    assert K.count_ticks([0, 1, 2, -1, 2], np.array([1, 2, 3])) == {1: 1, 2: 1, 3: 2}
    assert K.count_ticks([], np.array([1])) == {}


def test_mask_does_not_mutate_input():
    a = make_arrays()
    before = a["reason"].copy()
    for m in ("count", "only3", "drop3"):
        K.mask_reason(a["reason"], a["tick"], m)
    assert (a["reason"] == before).all()


def test_masks():
    a = make_arrays()
    only = K.mask_reason(a["reason"], a["tick"], "only3")
    drop = K.mask_reason(a["reason"], a["tick"], "drop3")
    assert ((only == 0) <= (a["tick"] == 3)).all() and (only == 0).any()
    assert not ((drop == 0) & (a["tick"] == 3)).any() and ((drop == 0) & (a["tick"] != 3)).any()
    with pytest.raises(ValueError):
        K.mask_reason(a["reason"], a["tick"], "x")


def test_verdict_and_mode_pass():
    assert K.kreach_verdict({3: 1}) == "PASS" and K.kreach_verdict({1: 5}) == "FAIL"
    assert K.mode_pass("count", {1: 2, 3: 1}, True) and not K.mode_pass("count", {3: 1}, False)
    assert K.mode_pass("only3", {3: 4}, True) and not K.mode_pass("only3", {1: 1, 3: 4}, True) and not K.mode_pass("only3", {}, True)
    assert K.mode_pass("drop3", {1: 3}, False) and not K.mode_pass("drop3", {3: 1}, True)


def test_count_mode_draws_tick3():
    c, _ = run_swap(bank("count"))
    assert c.get(3, 0) > 0 and c.get(1, 0) > 0 and c.get(2, 0) > 0
    assert K.kreach_verdict(c) == "PASS"


def test_only3_draws_only_tick3():
    c, _ = run_swap(bank("only3"))
    assert c.get(3, 0) > 0 and set(c) == {3}
    assert K.mode_pass("only3", c, True)


def test_drop3_reads_exactly_zero_and_verdict_red():
    c, _ = run_swap(bank("drop3"))
    assert c.get(3, 0) == 0 and sum(c.values()) > 0
    assert K.kreach_verdict(c) == "FAIL"
    assert K.mode_pass("drop3", c, True)


def test_not_ok_rows_never_drawn():
    b = bank("count")
    _, idx = run_swap(b)
    assert all(b.reason[i] == 0 for i in idx if i >= 0)


def low_tick3_bank(mode):
    """AM4 fixture: tick-3 records are OK only at r == 40, so only3 leaves 3 of 12 windows eligible (coverage 0.25 < 0.5); count keeps all 12."""
    a = dict(make_arrays())
    a["reason"] = np.array(a["reason"], copy=True)
    a["reason"][(a["tick"] == 3) & (a["r"] >= 50)] = G.END_EDGE
    a["reason"] = K.mask_reason(a["reason"], a["tick"], mode)
    return G.DaggerBank(a, {"clips": {}})


WINS = [(ci, r) for ci in range(3) for r in (40, 50, 60, 70)]


def test_probe_floor_values():
    assert K.probe_floor("count") is None
    assert K.probe_floor("only3") == 0.0 and K.probe_floor("drop3") == 0.0
    with pytest.raises(ValueError):
        K.probe_floor("other")


def test_only3_low_coverage_runs_under_lifted_floor_only():
    orig = G.COVERAGE_MIN
    assert orig == 0.5
    b = low_tick3_bank("only3")
    cov = b.coverage(WINS)
    assert abs(cov["fraction"] - 0.25) < 1e-12 and cov["blocked"] is True      # the real-bank refusal, reproduced: the trainer raises on blocked
    sha0 = G.constants_sha256()
    with K.lifted_floor(G, "only3"):
        c = b.coverage(WINS)
        assert c["blocked"] is False and abs(c["fraction"] - 0.25) < 1e-12           # the real fraction, read against the probe floor
        assert c["arm_blocked"] is True and c["arm_min"] == orig                    # the arm's verdict is kept in the record
        assert G.COVERAGE_MIN == orig and G.constants_sha256() == sha0             # the bank's matching constants are untouched (run 3's refusal)
    assert G.COVERAGE_MIN == orig                                                  # restored
    assert b.coverage(WINS)["blocked"] is True                                     # the method is restored too
    try:
        with K.lifted_floor(G, "only3"):
            raise SystemExit(1)                                                     # the trainer refusing inside the block
    except SystemExit:
        pass
    assert G.COVERAGE_MIN == orig                                                  # restored after a raise too
    with K.lifted_floor(G, "count"):
        assert G.COVERAGE_MIN == orig                                              # count: the arm's floor, unchanged
    c, _ = run_swap(b)
    assert set(c) == {3} and K.mode_pass("only3", c, True)                         # and the draw path still reads tick 3 only
    assert low_tick3_bank("count").coverage(WINS)["blocked"] is False              # the unmasked bank is above the floor
