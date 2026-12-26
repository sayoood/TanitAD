"""R10-RL WP-A2 trainer-side fixes (LITERALS_DECIDED_MM.md rows 17, 18, 22), CPU only, tiny rig.

* row 17: K3's envelope scales with the CUMULATIVE lr factor S(t) (``k3_lr_ratio``) -- a coherent drift under the 100-update warm-up never fires, a runaway drift does,
  and the old fixed ``t / 40`` envelope would have fired at update 129 (MUTATION: restore it, RED).
* row 18: the per-micro-step / per-update labelled-clip chain reward, ``frac_admitted`` / ``frac_veto`` / ``veto_only``, and ``DOSE.json`` on every ending.
* row 22: ``halt_status.json`` on every ending; the in-run probe's selection overlap with A1X-C's base selection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tanitad.rl import ddv2_refcv10 as V  # noqa: E402
import test_refcv10_rl_train as T1  # noqa: E402
import test_refcv10_rl_run as RUN  # noqa: E402

SRC = Path(V.__file__)
GN, OOB, PDN = "grad_norm", "x0_out_of_box_frac_final_a_lon", "param_delta_norm"


# ------------------------------------------------------------------------------------------------------------------------------- row 17
def _warm(t):
    """the lr factor of 1-based update ``t`` under a 100-update linear warm-up (the pilot's schedule shape)."""
    return min(1.0, t / 100.0)


def _hist(n, drift, key=True):
    rows, s = [], 0.0
    for t in range(1, n + 1):
        s += _warm(t)
        r = {GN: 1.0, OOB: 0.0, PDN: drift(t, s)}
        if key:
            r["lr_factor"] = _warm(t)
        rows.append(r)
    return rows


def _first_fire(h, rule="K3", start=40):
    for n in range(start, len(h) + 1):
        r = V.halt_check_r10(h[:n], k1=1e9, k2=0.5)
        if r and any(x["rule"] == rule for x in r):
            return n
    return None


def _mutant(old, new):
    text = SRC.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"the anchor moved ({text.count(old)} hits): {old!r}"
    mod = type(sys)("ddv2_refcv10_k3mut")
    mod.__file__ = str(SRC)
    sys.modules[mod.__name__] = mod
    exec(compile(text.replace(old, new), str(SRC), "exec"), mod.__dict__)
    return mod


COHERENT = lambda t, s: 0.02 * s                                  # path length of a drift that is coherent in the step size: proportional to S(t)


def test_k3_coherent_drift_under_warmup_never_fires_through_1422():
    h = _hist(1422, COHERENT)
    assert _first_fire(h) is None
    r = V.halt_check_r10(h[:1422], k1=1e9, k2=0.5)
    assert r is None
    assert V.k3_lr_ratio(h[:1422]) == pytest.approx((sum(_warm(t) for t in range(1, 1423))) / sum(_warm(t) for t in range(1, 41)))


def test_RED_k3_restored_fixed_envelope_fires_on_the_coherent_drift():
    m = _mutant("        ratio = k3_lr_ratio(history)\n", "        ratio = n / K3_ARM_UPDATE\n")
    h = _hist(1422, COHERENT)
    assert V.halt_check_r10(h[:200], k1=1e9, k2=0.5) is None
    r = m.halt_check_r10(h[:129], k1=1e9, k2=0.5)
    assert r and r[0]["rule"] == "K3"


def test_k3_runaway_drift_fires_with_its_numbers():
    runaway = lambda t, s: 0.02 * s * (1.0 + 0.05 * max(0, t - 60))        # 3x the coherent path at update 100
    h = _hist(400, runaway)
    n = _first_fire(h)
    assert n is not None and 60 < n <= 110
    r = V.halt_check_r10(h[:n], k1=1e9, k2=0.5)
    assert [x["rule"] for x in r] == ["K3"] and r[0]["update"] == n
    d40 = h[39][PDN]
    assert r[0]["threshold"] == pytest.approx(3.0 * d40 * V.k3_lr_ratio(h[:n])) and r[0]["value"] == h[n - 1][PDN] > r[0]["threshold"]
    assert "S(" in r[0]["reason"]


def test_k3_unarmed_and_calibration_at_update_40_are_unchanged():
    h = _hist(60, lambda t, s: 0.0)
    r = V.halt_check_r10(h, k1=1e9, k2=0.5)
    assert [x["rule"] for x in r] == ["K3-UNARMED"] and r[0]["update"] == 60
    assert V.K3_ARM_UPDATE == 40 and V.K3_FACTOR == 3.0
    assert V.halt_check_r10(_hist(39, lambda t, s: 1e6 * s), k1=1e9, k2=0.5) is None          # never before update 40


def test_k3_ratio_zero_s40_still_falls_back_to_linear_but_a_missing_lr_factor_raises():
    z = _hist(80, COHERENT)
    for r in z[:40]:
        r["lr_factor"] = 0.0
    assert V.k3_lr_ratio(z) == 2.0                                   # the zero-lr smoke: S(40) = 0, K3-UNARMED is its ending
    with pytest.raises(V.Ddv2V10Error):
        V.k3_lr_ratio(_hist(80, COHERENT, key=False))


def test_row24_k3_armed_without_lr_factor_halts_k3_no_lr_not_the_t_over_40_envelope():
    h = _hist(1422, COHERENT, key=False)
    assert _first_fire(h, "K3") is None                              # the old fallback fired K3 at 129; it is gone
    assert _first_fire(h, "K3-NO-LR") == 40                          # armed at update 40, so it halts there
    r = V.halt_check_r10(h[:40], k1=1e9, k2=0.5)
    assert [x["rule"] for x in r] == ["K3-NO-LR"] and r[0]["update"] == 40 and "lr_factor" in r[0]["reason"]
    assert V.halt_check_r10(h[:39], k1=1e9, k2=0.5) is None          # not armed before 40
    mixed = _hist(60, COHERENT)
    del mixed[10]["lr_factor"]                                       # ONE row missing is enough
    assert [x["rule"] for x in V.halt_check_r10(mixed, k1=1e9, k2=0.5)] == ["K3-NO-LR"]
    assert V.halt_check_r10(_hist(60, COHERENT), k1=1e9, k2=0.5) is None
    z = _hist(60, lambda t, s: 0.0, key=False)                       # no lr record and no movement: still named by its build defect, not K3-UNARMED
    assert [x["rule"] for x in V.halt_check_r10(z, k1=1e9, k2=0.5)] == ["K3-NO-LR"]


def test_RED_row24_restored_silent_fallback_fires_k3_at_129_and_never_k3_no_lr():
    text = SRC.read_text(encoding="utf-8")
    edits = [("    if n >= K3_ARM_UPDATE and any(h.get(\"lr_factor\") is None for h in history):\n", "    if False:\n"),
             ("    if n >= K3_ARM_UPDATE and any(f is None for f in fac):\n        raise Ddv2V10Error(", "    if n >= K3_ARM_UPDATE and any(f is None for f in fac):\n        return n / K3_ARM_UPDATE\n        raise Ddv2V10Error(")]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    mod = type(sys)("ddv2_refcv10_nolrmut")
    mod.__file__ = str(SRC)
    sys.modules[mod.__name__] = mod
    exec(compile(text, str(SRC), "exec"), mod.__dict__)
    h = _hist(200, COHERENT, key=False)
    assert V.halt_check_r10(h[:129], k1=1e9, k2=0.5)[0]["rule"] == "K3-NO-LR"
    r = mod.halt_check_r10(h[:129], k1=1e9, k2=0.5)                  # the mutant: silent t/40 envelope, the false halt of row 17
    assert r and [x["rule"] for x in r] == ["K3"]
    assert mod.halt_check_r10(h[:128], k1=1e9, k2=0.5) is None


def test_row24_the_trainer_history_rows_carry_lr_factor():
    src = (STACK / "tanitad" / "refs" / "refcv10_rl_train.py").read_text(encoding="utf-8")
    assert '"lr_factor": lr_factor})       # row 17' in src


# ------------------------------------------------------------------------------------------------------------------------------- rows 18, 22 (trainer)
@pytest.fixture(scope="module")
def rig():
    return T1.Rig()


MASK = [1.0, 0.0, 1.0]                                              # clip 1 is never labelled: its neutral terms read PDMS 1.0 and must stay out of the reward


def _varying(rig, mask):
    """a labeller whose chain terms change with the call index k (seed k); returns (labeller, expected micro reward per k over the LABELLED clips)."""
    holder = {}

    def fn(_knots):
        k = len(holder["lab"].calls) - 1
        return rig.labels(rig.terms("spread", seed=k))
    holder["lab"] = T1.Scripted(T1.N_PLANS, fn, mask)

    def expect(k):
        t = rig.terms("spread", seed=k)
        pd = (t[..., 0] * t[..., 1] * (5.0 * t[..., 2] + 5.0 * t[..., 4] + 2.0 * t[..., 3]) / 12.0).double()          # [B, K, G]
        ok = np.asarray(mask, np.float32) > 0.5
        return float(pd[ok].mean())
    return holder["lab"], expect


def _run(rig, tmp_path, *, steps, mask=MASK, load=None, **kw):
    TR = load or rig.TR
    env = RUN.Env(rig, TR, steps=steps, **kw)
    env.labeller, expect = _varying(rig, mask)
    return env, expect, env.run(tmp_path)


def test_row18_logged_reward_is_labelled_clips_only(rig, tmp_path):
    env, expect, res = _run(rig, tmp_path, steps=3)
    rs = RUN.rows(tmp_path)
    micro = [r for r in rs if r["kind"] == "micro"]
    upd = [r for r in rs if r["kind"] == "update"]
    for r in micro:
        assert r["reward_labelled"] == pytest.approx(expect(r["micro"]), abs=1e-6)
        assert 0.0 <= r["reward_labelled"] <= 1.0
        assert 0.0 <= r["frac_admitted"] <= 1.0 and 0.0 <= r["frac_veto"] <= 1.0 and isinstance(r["veto_only"], bool)
    for r in upd:
        u = r["update"] - 1
        assert r["reward_labelled"] == pytest.approx((expect(2 * u) + expect(2 * u + 1)) / 2.0, abs=1e-6)
        assert "frac_admitted" in r and "frac_veto" in r and isinstance(r["veto_only"], bool)


def test_RED_row18_unlabelled_clips_would_enter_the_reward(rig, tmp_path):
    mut = RUN.load_mutant(tmp_path, 'float(o["reward"][ok].detach().to(torch.float64).mean())', 'float(o["reward"].detach().to(torch.float64).mean())')
    env, expect, res = _run(rig, tmp_path / "red", steps=2, load=mut)
    micro = [r for r in RUN.rows(tmp_path / "red") if r["kind"] == "micro"]
    assert any(abs(r["reward_labelled"] - expect(r["micro"])) > 1e-3 for r in micro), "the mutant still reads the labelled-only reward: the test is void"


def test_row18_dose_json_on_a_clean_finish_has_the_right_tenths(rig, tmp_path):
    env, expect, res = _run(rig, tmp_path, steps=20)
    assert res["halted"] is None and res["updates_done"] == 20
    d = json.loads((tmp_path / "DOSE.json").read_text(encoding="utf-8"))
    ru = [(expect(2 * u) + expect(2 * u + 1)) / 2.0 for u in range(20)]
    assert set(d) >= {"reward_first_tenth", "reward_last_tenth"}
    assert d["reward_first_tenth"] == pytest.approx(np.mean(ru[:2]), abs=1e-6)         # 10 % of 20 updates = 2
    assert d["reward_last_tenth"] == pytest.approx(np.mean(ru[-2:]), abs=1e-6)
    assert abs(d["reward_first_tenth"] - d["reward_last_tenth"]) > 1e-4, "the check is void: first and last tenth read the same"
    import r10rl_read as RR
    p = RR.parse_dose(d)
    assert p["rise_points"] == pytest.approx((d["reward_last_tenth"] - d["reward_first_tenth"]) * 100.0)


def test_row18_dose_json_is_written_on_a_halt_too(rig, tmp_path):
    env, expect, res = _run(rig, tmp_path, steps=6, halt_k1=1e-12)
    assert res["halted"] == "K1" and res["updates_done"] == 2
    d = json.loads((tmp_path / "DOSE.json").read_text(encoding="utf-8"))
    r1, r2 = [(expect(2 * u) + expect(2 * u + 1)) / 2.0 for u in range(2)]
    assert d["reward_first_tenth"] == pytest.approx(r1, abs=1e-6) and d["reward_last_tenth"] == pytest.approx(r2, abs=1e-6)


def test_row18_no_labelled_update_writes_no_dose(rig, tmp_path):
    env, expect, res = _run(rig, tmp_path, steps=2, mask=[0.0, 0.0, 0.0])
    assert not (tmp_path / "DOSE.json").exists()
    assert all(r["reward_labelled"] is None for r in RUN.rows(tmp_path) if r["kind"] in ("micro", "update"))
    assert json.loads((tmp_path / "halt_status.json").read_text(encoding="utf-8"))["halted"] is False


def test_RED_row18_dose_write_removed(rig, tmp_path):
    mut = RUN.load_mutant(tmp_path, "    write_dose(out_dir)   ", "    pass   ")
    _run(rig, tmp_path / "red", steps=2, load=mut)
    assert not (tmp_path / "red" / "DOSE.json").exists()


def test_row22_halt_status_clean_finish(rig, tmp_path):
    env, expect, res = _run(rig, tmp_path, steps=3)
    s = json.loads((tmp_path / "halt_status.json").read_text(encoding="utf-8"))
    assert s == {"halted": False, "rule": None, "value": None, "update": 3}
    assert not (tmp_path / "HALT.json").exists() and not (tmp_path / "STOP").exists()


def test_row22_halt_status_at_a_halt_and_the_latch_stays(rig, tmp_path):
    env, expect, res = _run(rig, tmp_path, steps=4, halt_k1=1e-12)
    s = json.loads((tmp_path / "halt_status.json").read_text(encoding="utf-8"))
    h = json.loads((tmp_path / "HALT.json").read_text(encoding="utf-8"))
    assert s["halted"] is True and s["rule"] == "K1" and s["update"] == 2 and s["value"] == h["value"]
    assert (tmp_path / "STOP").exists()


def test_row22_halt_status_at_a_halt_from_a_label_stop(rig, tmp_path):
    TR = rig.TR
    env = RUN.Env(rig, TR, steps=3)
    orig = TR.finish

    def boom(*a, **k):
        raise TR.RlHalt("LABELS", "too many unlabelled sets")
    TR.finish = boom
    try:
        env.run(tmp_path)
    finally:
        TR.finish = orig
    s = json.loads((tmp_path / "halt_status.json").read_text(encoding="utf-8"))
    assert s["halted"] is True and s["rule"] == "LABELS" and s["value"] is None and s["update"] == 1


def test_RED_row22_halt_status_removed(rig, tmp_path):
    mut = RUN.load_mutant(tmp_path, "    write_halt_status(out_dir, halted, done_updates)\n", "")
    _run(rig, tmp_path / "red", steps=2, load=mut)
    assert not (tmp_path / "red" / "halt_status.json").exists()


def test_row17_history_rows_carry_the_lr_factor(rig, tmp_path):
    env = RUN.Env(rig, rig.TR, steps=3)
    res = env.run(tmp_path, lr_mult=lambda u: 0.25 * (u + 1))
    assert [h["lr_factor"] for h in res["history"]] == [0.25, 0.5, 0.75]
    assert [r["lr_factor"] for r in RUN.rows(tmp_path) if r["kind"] == "update"] == [0.25, 0.5, 0.75]
    res2 = RUN.Env(rig, rig.TR, steps=2).run(tmp_path / "b")
    assert [h["lr_factor"] for h in res2["history"]] == [1.0, 1.0]


# ------------------------------------------------------------------------------------------------------------------------------- row 22 (probe overlap)
def test_row22_probe_row_records_the_selection_overlap(tmp_path):
    import test_r10rl_inrun_probe as P
    n, s = len(P.TOKENS), 20
    base_sel = np.tile(np.arange(s), (n, 1))
    rl_sel = base_sel.copy()
    rl_sel[:, :5] += 100                                              # 15 of 20 shared on every token
    rl_sel[::2, 5:10] += 100                                          # half the tokens: 10 of 20 shared
    b, r = dict(P.base_cols()), dict(P.rl_cols())
    b["sel_idx"], r["sel_idx"] = base_sel, rl_sel
    from r10rl_inrun_probe import read_probe, selection_overlap
    row = read_probe(b, r, expect_k=P.K, n_boot=50)
    assert row["selection_overlap"] == pytest.approx(0.5 * 0.75 + 0.5 * 0.5)
    assert selection_overlap(base_sel, base_sel) == 1.0                # control: identical sets read exactly 1.0
    assert selection_overlap(base_sel, base_sel + 1000) == 0.0         # control: disjoint sets read exactly 0.0
    row = read_probe(P.base_cols(), P.rl_cols(), expect_k=P.K, n_boot=50)
    assert row["selection_overlap"] is None                            # a dump without sel_idx says so, it does not invent a value
