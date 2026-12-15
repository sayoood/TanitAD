"""R10-RL WP-B: the K2 statistic (``k2_out_of_box_share``) and the pilot kill-switch (``halt_check_r10``), CPU only.

Literals: ``LITERALS_DECIDED_MM.md`` rows 4, 5a-5d.  Each test is a positive, a control that must read an exactly known value, or a
MUTATION: the module source is edited in a copy (``_mutant``) and the same check must go RED.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from tanitad.rl import ddv2_refcv10 as V

SRC = Path(V.__file__)
GN, OOB, PDN = "grad_norm", "x0_out_of_box_frac_final_a_lon", "param_delta_norm"


def _row(gn=1.0, oob=0.0, pdn=0.0):
    return {GN: gn, OOB: oob, PDN: pdn}


def _healthy(n, k=0.01):
    """grad 1, no out-of-box chains, distance growing linearly (a coherent drift = the healthy shape)."""
    return [_row(1.0, 0.0, k * (t + 1)) for t in range(n)]


def _mutant(tmp_path, old, new, name="mut"):
    text = SRC.read_text(encoding="utf-8")
    assert text.count(old) == 1, "the line moved (%d hits): update this test with it: %r" % (text.count(old), old)
    mod = type(sys)("ddv2_refcv10_" + name)
    mod.__file__ = str(SRC)
    sys.modules[mod.__name__] = mod
    exec(compile(text.replace(old, new), str(SRC), "exec"), mod.__dict__)
    return mod


# ------------------------------------------------------------------------------------------------ K2 statistic
def test_k2_share_known_values():
    u = torch.zeros(2, 4, 3, 2)                              # [B, M, S, 2]: 8 chains
    u[0, 0, 1, 0] = 1.5                                      # one slot out -> that chain out
    u[0, 1, :, 0] = -2.0                                     # all slots out (negative side)
    u[1, 2, 0, 1] = 9.0                                      # a_lat out of range does NOT count
    assert V.k2_out_of_box_share(u) == 2 / 8


def test_k2_control_all_inside_reads_exactly_zero_and_boundary_is_inside():
    u = torch.zeros(3, 5, 4, 2)
    assert V.k2_out_of_box_share(u) == 0.0
    u[..., 0] = 1.0                                          # exactly on the box: strict >, so inside
    u[..., 1] = -1.0
    assert V.k2_out_of_box_share(u) == 0.0
    u[0, 0, 0, 0] = 1.0 + 1e-6
    assert V.k2_out_of_box_share(u) == 1 / 15


def test_k2_all_outside_is_one_and_nan_counts_as_outside():
    assert V.k2_out_of_box_share(torch.full((2, 3, 4, 2), 5.0)) == 1.0
    u = torch.zeros(1, 2, 3, 2)
    u[0, 1, 2, 0] = float("nan")
    assert V.k2_out_of_box_share(u) == 0.5


def test_k2_accepts_the_chain_record_shape_and_rejects_bad_input():
    assert V.k2_out_of_box_share(torch.tensor([[2.0, 0.0], [0.5, 0.0]])) == 0.5          # [N, 2]: one chain per row
    assert V.K2_BOX == 1.0
    with pytest.raises(V.Ddv2V10Error):
        V.k2_out_of_box_share(torch.zeros(2, 3, 4, 3))
    with pytest.raises(V.Ddv2V10Error):
        V.k2_out_of_box_share(torch.zeros(0, 3, 4, 2))


def test_k2_box_is_the_samplers_clip_range():
    from tanitad.rl import ddv2_rl as D
    assert V.K2_BOX == D.DDV2.clip_sample_range == 1.0 and D.DDV2.clip_sample is True


def test_RED_k2_inclusive_boundary_or_wrong_axis_changes_the_reading(tmp_path):
    m = _mutant(tmp_path, "~(a.abs() <= box)).any(dim=-1) if u_final.dim() >= 3", "(a.abs() >= box)).any(dim=-1) if u_final.dim() >= 3", "k2a")
    u = torch.zeros(1, 2, 3, 2)
    u[..., 0] = 1.0
    assert V.k2_out_of_box_share(u) == 0.0 and m.k2_out_of_box_share(u) == 1.0          # the mutant reads the boundary as out
    m2 = _mutant(tmp_path, "A_LON = 0", "A_LON = 1", "k2b")
    u = torch.zeros(1, 2, 3, 2)
    u[0, 0, 0, 0] = 3.0
    assert V.k2_out_of_box_share(u) == 0.5 and m2.k2_out_of_box_share(u) == 0.0


# ------------------------------------------------------------------------------------------------ the literals refuse
@pytest.mark.parametrize("k1,k2", [(0.0, 0.5), (0, 0.5), (-1.0, 0.5), (None, 0.5), (float("nan"), 0.5), ("5", 0.5),
                                   (5.0, 0.0), (5.0, -0.1), (5.0, None), (5.0, float("inf")), (True, 0.5)])
def test_a_missing_or_nonpositive_literal_raises(k1, k2):
    with pytest.raises(V.Ddv2V10Error):
        V.halt_check_r10(_healthy(50), k1=k1, k2=k2)


def test_the_literals_are_required_keywords():
    with pytest.raises(V.Ddv2V10Error):
        V.halt_check_r10(_healthy(50))
    with pytest.raises(V.Ddv2V10Error):
        V.halt_check_r10([], k1=5.0)                         # even an empty history must refuse before it can say "fine"


def test_bad_window_raises():
    with pytest.raises(V.Ddv2V10Error):
        V.halt_check_r10(_healthy(5), k1=5.0, k2=0.1, window=0)


def test_RED_without_the_positive_check_a_zero_literal_is_accepted(tmp_path):
    m = _mutant(tmp_path, "if not math.isfinite(v) or v <= 0.0:", "if not math.isfinite(v):", "lit")
    m.halt_check_r10(_healthy(50), k1=0.0, k2=0.5)                                   # the defect: a 0 literal is ACCEPTED (no refusal)
    with pytest.raises(V.Ddv2V10Error):
        V.halt_check_r10(_healthy(50), k1=0.0, k2=0.5)


# ------------------------------------------------------------------------------------------------ healthy history
def test_a_healthy_history_never_halts_at_any_length():
    h = _healthy(1500)
    for n in (0, 1, 19, 20, 39, 40, 41, 100, 300, 1422):
        assert V.halt_check_r10(h[:n], k1=5.0, k2=0.1, micro_step_s=[6.0] * (4 * n)) is None, n


# ------------------------------------------------------------------------------------------------ K1
def test_k1_fires_on_a_sustained_rise_with_its_value_and_not_on_a_spike():
    spike = [_row()] * 19 + [_row(gn=500.0)]
    assert V.halt_check_r10(spike, k1=5.0, k2=0.1) is None
    h = [_row()] * 9 + [_row(gn=6.0)] * 11
    r = V.halt_check_r10(h, k1=5.0, k2=0.1)
    assert [x["rule"] for x in r] == ["K1"] and r[0]["value"] == 6.0 and r[0]["threshold"] == 5.0 and r[0]["update"] == 20
    assert r[0]["reason"] == "K1 median20 grad_norm 6.0000 > 5"
    assert V.halt_check_r10(h[:-1] + [_row()], k1=5.0, k2=0.1) is None                 # 10 of 20: median is 1.0 + 6.0 / 2 ... not above
    assert V.halt_check_r10([_row(gn=100.0)] * 19, k1=5.0, k2=0.1) is None             # silent until the window exists


def test_k1_at_exactly_the_literal_does_not_fire():
    assert V.halt_check_r10([_row(gn=5.0)] * 30, k1=5.0, k2=0.1) is None


# ------------------------------------------------------------------------------------------------ K2 and its floor
def test_k2_floor_is_0_02_and_a_tiny_literal_cannot_lower_it():
    h = [_row(oob=0.01)] * 30                                # below the floor
    assert V.halt_check_r10(h, k1=5.0, k2=0.001) is None     # k2 0.001 alone would fire; max(k2, 0.02) = 0.02 does not
    h = [_row(oob=0.03)] * 30
    r = V.halt_check_r10(h, k1=5.0, k2=0.001)
    assert [x["rule"] for x in r] == ["K2"] and r[0]["value"] == 0.03 and r[0]["threshold"] == 0.02
    r = V.halt_check_r10(h, k1=5.0, k2=0.5)                  # a literal above the floor is used as given
    assert r is None
    r = V.halt_check_r10([_row(oob=0.6)] * 30, k1=5.0, k2=0.5)
    assert r[0]["threshold"] == 0.5


def test_RED_without_the_floor_a_small_literal_fires_on_a_healthy_oob_share(tmp_path):
    m = _mutant(tmp_path, "K2_FLOOR = 0.02 ", "K2_FLOOR = 0.0 ", "floor")
    h = [_row(oob=0.01)] * 30
    assert V.halt_check_r10(h, k1=5.0, k2=0.001) is None
    assert m.halt_check_r10(h, k1=5.0, k2=0.001)[0]["rule"] == "K2"


# ------------------------------------------------------------------------------------------------ K3
def test_k3_never_fires_before_update_40_even_on_a_huge_distance():
    h = [_row(pdn=1e6 * (t + 1) ** 2) for t in range(39)]
    assert V.halt_check_r10(h, k1=5.0, k2=0.1) is None


def test_k3_quadratic_drift_is_quiet_until_the_envelope_and_fires_after_with_its_numbers():
    d = lambda t: float(t * t)                               # d(40) = 1600, envelope(t) = 120 t
    quiet = [_row(pdn=d(t)) for t in range(1, 121)]          # d(120) = 14,400 = 120 * 120: equal, not above
    assert V.halt_check_r10(quiet, k1=5.0, k2=0.1) is None
    hot = [_row(pdn=d(t)) for t in range(1, 122)]            # d(121) = 14,641 > 14,520
    r = V.halt_check_r10(hot, k1=5.0, k2=0.1)
    assert [x["rule"] for x in r] == ["K3"] and r[0]["value"] == 14641.0 and r[0]["threshold"] == pytest.approx(14520.0)
    assert r[0]["update"] == 121


def test_k3_is_armed_from_the_runs_own_update_40_distance_not_a_constant():
    for scale in (0.5, 7.0):
        h = [_row(pdn=scale * 0.01 * (t + 1)) for t in range(40)] + [_row(pdn=scale * 0.01 * 41 * 3.2)]   # 41 steps in, 3.2x the linear path
        r = V.halt_check_r10(h, k1=5.0, k2=0.1)
        assert r and r[0]["rule"] == "K3", scale             # fires at the same RELATIVE excess whatever the scale
    h = [_row(pdn=0.4 * (t + 1)) for t in range(40)] + [_row(pdn=0.4 * 41 * 2.9)]
    assert V.halt_check_r10(h, k1=5.0, k2=0.1) is None


def test_RED_k3_armed_too_early_fires_on_a_healthy_early_history(tmp_path):
    m = _mutant(tmp_path, "K3_ARM_UPDATE = 40 ", "K3_ARM_UPDATE = 10 ", "arm")
    h = [_row(pdn=float(t * t)) for t in range(1, 40)]       # 39 updates
    assert V.halt_check_r10(h, k1=5.0, k2=0.1) is None
    assert m.halt_check_r10(h, k1=5.0, k2=0.1)[0]["rule"] == "K3"


# ------------------------------------------------------------------------------------------------ pace
def test_pace_judges_micro_steps_200_to_1200_only():
    h = _healthy(300)
    slow_early = [30.0] * 199 + [8.0] * 1001                  # micro-steps 1..199 are slow, 200..1200 are 8.0: not above 8.5
    assert V.halt_check_r10(h, k1=5.0, k2=0.1, micro_step_s=slow_early) is None
    slow = [1.0] * 199 + [9.0] * 1001
    r = V.halt_check_r10(h, k1=5.0, k2=0.1, micro_step_s=slow)
    assert [x["rule"] for x in r] == ["PACE"] and r[0]["value"] == 9.0 and r[0]["threshold"] == 8.5
    assert V.halt_check_r10(h, k1=5.0, k2=0.1, micro_step_s=slow[:1199]) is None        # not judged before micro-step 1,200
    assert V.halt_check_r10(h, k1=5.0, k2=0.1, micro_step_s=[8.5] * 1200) is None       # exactly the cap is fine


def test_pace_median_not_mean_one_slow_burst_does_not_fire():
    ms = [6.0] * 1200
    for i in range(300, 340):
        ms[i] = 100.0                                         # 40 stalls of 1,001: the median stays 6
    assert V.halt_check_r10(_healthy(300), k1=5.0, k2=0.1, micro_step_s=ms) is None


def test_RED_pace_window_start_mutated_reads_the_slow_head(tmp_path):
    m = _mutant(tmp_path, "PACE_FIRST, PACE_LAST = 200, 1200", "PACE_FIRST, PACE_LAST = 1, 1200", "pace")
    ms = [20.0] * 600 + [6.0] * 600                           # real window 200..1200: 400 slow + 601 fast -> median 6.0
    assert V.halt_check_r10(_healthy(300), k1=5.0, k2=0.1, micro_step_s=ms) is None
    assert m.halt_check_r10(_healthy(300), k1=5.0, k2=0.1, micro_step_s=ms)[0]["rule"] == "PACE"


def test_several_rules_report_all_of_them():
    h = [_row(gn=9.0, oob=0.5, pdn=0.01 * (t + 1)) for t in range(40)] + [_row(gn=9.0, oob=0.5, pdn=50.0)]
    r = V.halt_check_r10(h, k1=5.0, k2=0.1)
    assert [x["rule"] for x in r] == ["K1", "K2", "K3"]


def test_refcv7_halt_check_is_untouched():
    from tanitad.rl import ddv2_refcv7 as R
    hot = [_row(gn=100.0, oob=1.0, pdn=100.0) for _ in range(25)]
    assert R.halt_check(hot) is None                          # refcv7: 0 still means off there (a trained path relies on it)
    assert R.halt_check(hot, gn_median=5.0) == "K1 median20 grad_norm 100.0000 > 5"


# ------------------------------------------------------------------------------------------------ K3 cannot arm (MM 2026-12-15)
def _frozen40(extra):
    """trained tensors that never moved in 40 updates, then `extra` updates with a tiny drift."""
    return [_row(1.0, 0.0, 0.0) for _ in range(40)] + [_row(1.0, 0.0, 1e-9 * (i + 1)) for i in range(extra)]


def test_k3_unarmed_halts_at_update_40_with_its_own_rule():
    r = V.halt_check_r10(_frozen40(0), k1=5.0, k2=0.1)
    assert [x["rule"] for x in r] == ["K3-UNARMED"] and r[0]["value"] == 0.0 and r[0]["update"] == 40
    r = V.halt_check_r10([_row(1.0, 0.0, float("nan"))] * 40, k1=5.0, k2=0.1)
    assert [x["rule"] for x in r] == ["K3-UNARMED"]


def test_k3_unarmed_control_a_moving_run_at_update_40_does_not_halt():
    assert V.halt_check_r10(_healthy(40), k1=5.0, k2=0.1) is None
    assert V.halt_check_r10(_frozen40(0)[:39], k1=5.0, k2=0.1) is None   # before update 40 K3 says nothing either way


def test_k3_unarmed_RED_without_the_guard_the_frozen_run_passes_40_then_fires_as_K3():
    m = _mutant(None, "        if not (math.isfinite(d40) and d40 > 0.0):\n", "        if False:\n", "unarmed")
    assert m.halt_check_r10(_frozen40(0), k1=5.0, k2=0.1) is None                  # the defect goes unseen at update 40
    assert [x["rule"] for x in m.halt_check_r10(_frozen40(1), k1=5.0, k2=0.1)] == ["K3"]   # and later reads as a drift halt
