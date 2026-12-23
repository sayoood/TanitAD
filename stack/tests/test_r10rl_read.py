"""R10-RL stage-2 reader (`stack/scripts/r10rl_read.py`) on SYNTHETIC dumps with known answers.

Controls of card sec. 8 item 12 (self-read = 0, shuffled pairing widens, G + S = total to 1e-9), every outcome row of sec. 7 reachable,
a separated-worse row listed, and three known-value tests that were proven by MUTATION (a patched copy of the module must fail them):
G read at k1 instead of k0, the two sets pooled, OFFLINE-PASS clause 4 skipped.  No real clip, log or token names anywhere.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

SCR = Path(__file__).resolve().parent.parent / "scripts"
TEV = str(Path(__file__).resolve().parent.parent.parent / "taniteval")
if str(SCR) not in sys.path:
    sys.path.insert(0, str(SCR))


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


RM = _load(SCR / "r10rl_read.py", "r10rl_read_under_test")
NB = 200                                   # bootstrap draws in the fast tests (the shipped constant is pinned separately)
K = 12


# ------------------------------------------------------------------------------------------------ synthetic dumps
def terms_from_pdms(p, nc=None):
    """NC = DAC = TTC = C = 1 and EP set so that PDMS = p: p = (7 + 5 ep) / 12.  p must be in [7/12, 1]."""
    p = np.asarray(p, np.float64)
    t = np.ones(p.shape + (5,), np.float64)
    t[..., 4] = (12.0 * p - 7.0) / 5.0
    if nc is not None:
        t[..., 0] = nc
    return t


def make_set(n_logs, per_log, *, g=0.0, s=0.0, noise=0.0, floor=0.0, nc_rl_pick=None, seed=0, prefix="t", with_plans=False):
    """-> {(arm, seed): rows} for ONE set.  The RL fan is the base fan shifted by g points at every plan (so G = g at k0); the RL pick is a plan
    k1 != k0 set s points above the RL plan at k0 (so S = s), or k0 itself when s == 0.  The base at inference seed 1 is the seed-0 fan + `floor` points."""
    rng = np.random.default_rng(seed)
    n = n_logs * per_log
    tok = np.array([f"{prefix}{i:05d}" for i in range(n)])
    logs = np.array([f"{prefix}log{i % n_logs:02d}" for i in range(n)])
    B = rng.uniform(0.62, 0.86, size=(n, K))
    k0 = rng.integers(0, K, size=n)
    out = {}
    for sd in (0, 1):
        Bs = B + sd * floor / 100.0
        gi = g + noise * rng.normal(size=n)
        R = Bs + gi[:, None] / 100.0
        k1 = k0.copy()
        if s != 0.0:
            k1 = (k0 + 1 + rng.integers(0, K - 1, size=n)) % K
            R[np.arange(n), k1] = R[np.arange(n), k0] + s / 100.0
        tb, tr = terms_from_pdms(Bs), terms_from_pdms(R)
        if nc_rl_pick is not None:
            tr[np.arange(n), k1, 0] = nc_rl_pick
        rows = {a: {"token": tok.copy(), "log_name": logs.copy()} for a in ("base", "rl")}
        rows["base"].update(pick=k0.astype(np.int64), fan_terms=tb.astype(np.float32))
        rows["rl"].update(pick=k1.astype(np.int64), fan_terms=tr.astype(np.float32))
        if with_plans:
            plan = np.cumsum(np.tile([[2.0, 0.0]], (8, 1)), 0)
            for a in ("base", "rl"):
                rows[a]["feat_plan"] = np.tile(plan.reshape(-1), (n, 1)).astype(np.float32)
            rows["base"]["gt_plan"] = rows["rl"]["gt_plan"] = np.tile(plan.reshape(-1), (n, 1)).astype(np.float32)
            for a in ("base", "rl"):
                rows[a]["plan_times_s"] = np.tile(np.arange(1, 9) * 0.5, (n, 1))        # these synthetic plans are on the 0.5 s grid and say so (a real dump is on the model's knots)
        out[("base", sd)], out[("rl", sd)] = rows["base"], rows["rl"]
    return out


def test_no_human_plan_anywhere_reads_the_families_unavailable_not_a_crash():
    """MM 2026-12-15 (found by the full-fan agent): with plans present but human_present False on every token, `families` reshaped an empty
    array and the whole read crashed.  It must instead mark LONGITUDINAL, LATERAL and TACTICAL UNAVAILABLE with a reason, and still read."""
    sample, hold = good_pair(g=2.0, with_plans=True)
    for sv in (sample, hold):
        for rows in sv.values():
            rows["human_present"] = np.zeros(len(rows["token"]), bool)
    res = read(sample, hold)
    blob = json.dumps(res, default=str)
    assert blob.count("no token in this cell has a human plan") == 2 * 2 * 3     # 2 sets x 2 seeds x 3 families
    assert res["outcome"]["row"] == "OFFLINE-PASS", res["outcome"]


def dumps_of(sample, hold):
    d = {}
    for st, sv in (("sample", sample), ("hold", hold)):
        for (arm, sd), rows in sv.items():
            d[(st, arm, sd)] = rows
    return d


GOOD = {"halted": False, "rule": None}
DOSE_OK = {"reward_first_tenth": 0.70, "reward_last_tenth": 0.72}


def read(sample, hold, halt=GOOD, dose=DOSE_OK, M=None, **kw):
    M = M or RM
    return M.read_all(dumps_of(sample, hold), halt, dose, n_boot=kw.pop("n_boot", NB), taniteval_dir=TEV, **kw)


def good_pair(**kw):
    a = dict(noise=0.3, floor=0.2)
    a.update(kw)
    return make_set(10, 6, seed=1, prefix="s", **a), make_set(20, 5, seed=2, prefix="h", **a)


# ------------------------------------------------------------------------------------------------ pins
def test_constants_and_formula_pins():
    assert RM.N_BOOT == 2000 and RM.BOOT_SEED == 0 and RM.ALPHA == 0.05
    assert RM.HOLD_CAP == 50
    from tanitad.rl import ddv2_refcv10 as V
    t = np.random.default_rng(0).uniform(0.0, 1.0, size=(50, 5))
    assert np.allclose(RM.pdms_np(t), np.asarray(V.pdms_from_terms(t)))


# ------------------------------------------------------------------------------------------------ controls (card sec. 8 item 12)
def test_base_read_against_itself_is_exactly_zero():
    sm = make_set(10, 6, seed=1, noise=0.5, floor=0.1)
    same = {("rl", s): sm[("base", s)] for s in (0, 1)}
    same.update({("base", s): sm[("base", s)] for s in (0, 1)})
    cell = RM.read_cell(same[("base", 0)], same[("rl", 0)], NB, TEV)
    for g in RM.AGGS:
        for sc in RM.SCORES:
            r = cell["paired"][g][sc]
            assert (r["delta"], r["lo"], r["hi"]) == (0.0, 0.0, 0.0), (g, sc, r)
    assert cell["GS"]["G_mean"] == 0.0 and cell["GS"]["S_mean"] == 0.0 and cell["GS"]["identity_residual"] == 0.0
    c = RM.cell_controls(same[("base", 0)], same[("rl", 0)], NB, TEV)
    assert c["self_read_zero"]["ok"]


def test_shuffled_pairing_widens_the_interval():
    sm = make_set(10, 6, seed=3, g=1.5, noise=0.4)
    c = RM.cell_controls(sm[("base", 0)], sm[("rl", 0)], NB, TEV)["shuffled_pairing_widens"]
    assert c["status"] == "OK" and c["shuffled_width"] > c["true_width"] and c["ok"]


def test_g_plus_s_equals_total_to_1e9():
    sm = make_set(10, 6, seed=4, g=1.2, s=-0.7, noise=0.6)
    cell = RM.read_cell(sm[("base", 1)], sm[("rl", 1)], NB, TEV)
    assert cell["GS"]["identity_residual"] < 1e-9 and cell["GS"]["identity_ok"]
    assert cell["GS"]["G_mean"] + cell["GS"]["S_mean"] == pytest.approx(cell["GS"]["total_mean"], abs=1e-9)


# ------------------------------------------------------------------------------------------------ known values (each also proven by mutation below)
def check_g_uses_k0(M):
    sm = make_set(10, 6, seed=5, g=2.0, s=-0.7, noise=0.0)
    cell = M.read_cell(sm[("base", 0)], sm[("rl", 0)], NB, TEV)
    gs = cell["GS"]
    assert gs["G_mean"] == pytest.approx(2.0, abs=1e-4)
    assert gs["S_mean"] == pytest.approx(-0.7, abs=1e-4)
    assert gs["total_mean"] == pytest.approx(1.3, abs=1e-4)
    assert gs["identity_residual"] < 1e-9


def check_sets_not_pooled(M):
    sample = make_set(10, 6, seed=6, g=3.0, noise=0.2, floor=0.2, prefix="s")
    hold = make_set(20, 5, seed=7, g=0.4, noise=0.2, floor=0.2, prefix="h")
    res = read(sample, hold, M=M)
    c = res["offline_pass"]["clauses"]
    assert c["1"]["pass"] is False and c["1"]["value"]["mean_gain"] == pytest.approx(0.4, abs=0.1)
    assert c["2"]["pass"] is True and c["2"]["value"]["mean_gain"] == pytest.approx(3.0, abs=0.1)
    assert res["outcome"]["row"] == "NULL"


def check_clause4_decides(M):
    sample, hold = good_pair(g=2.0, nc_rl_pick=0.95)
    res = read(sample, hold, M=M)
    c4 = res["offline_pass"]["clauses"]["4"]
    assert c4["pass"] is False and {r["score"] for r in c4["value"]["separated_worse"]} == {"NC"}
    assert res["outcome"]["row"] == "ADVERSE"


def test_g_uses_k0():
    check_g_uses_k0(RM)


def test_sets_are_never_pooled():
    check_sets_not_pooled(RM)


def test_clause4_is_evaluated():
    check_clause4_decides(RM)


# ------------------------------------------------------------------------------------------------ mutation proofs
SRC = (SCR / "r10rl_read.py").read_text(encoding="utf-8")


def _mutant(tmp_path, old, new, name):
    assert SRC.count(old) == 1, f"the mutation anchor is not unique: {old!r}"
    p = tmp_path / f"{name}.py"
    p.write_text(SRC.replace(old, new), encoding="utf-8", newline="\n")
    return _load(p, name)


def test_mutation_g_at_k1_fails_the_known_value(tmp_path):
    M = _mutant(tmp_path, "g = rl_pd[ar, k0] - base_pd[ar, k0] ", "g = rl_pd[ar, k1] - base_pd[ar, k1] ", "mut_gk1")
    with pytest.raises(AssertionError):
        check_g_uses_k0(M)


def test_mutation_pooled_sets_fails_the_known_value(tmp_path):
    new = ('g = [gain("hold", s) for s in SEEDS]\n'
           '        g = [{"delta": (gain("hold", s)["delta"] * res["sets"]["hold"]["n_tokens"] + gain("sample", s)["delta"] * res["sets"]["sample"]["n_tokens"])'
           ' / (res["sets"]["hold"]["n_tokens"] + res["sets"]["sample"]["n_tokens"]), "lo": 1.0} for s in SEEDS]')
    M = _mutant(tmp_path, 'g = [gain("hold", s) for s in SEEDS]', new, "mut_pool")
    with pytest.raises(AssertionError):
        check_sets_not_pooled(M)


def test_mutation_clause4_skipped_fails_the_known_value(tmp_path):
    M = _mutant(tmp_path, '"pass": False if rows4 else (None if unk4 else True)}', '"pass": True}', "mut_c4")
    with pytest.raises(AssertionError):
        check_clause4_decides(M)


# ------------------------------------------------------------------------------------------------ every outcome row of sec. 7
def test_row_offline_pass():
    sample, hold = good_pair(g=2.0)
    res = read(sample, hold)
    assert res["problems"] == []
    assert res["outcome"]["row"] == "OFFLINE-PASS" and res["outcome"]["stage3_pending"] is True
    assert res["offline_pass"]["all_pass"] is True
    assert res["sets"]["hold"]["floor"]["floor_points"] == pytest.approx(0.2, abs=1e-3)


def test_row_null():
    sample, hold = good_pair(g=0.3)
    assert read(sample, hold)["outcome"]["row"] == "NULL"


def test_row_key_mismatch():
    sample, hold = good_pair(g=2.0, s=-0.7)
    res = read(sample, hold)
    assert res["key_mismatch"]["holds"] is True
    assert res["outcome"]["row"] == "KEY-MISMATCH"


def test_row_adverse_by_guard_and_by_k4():
    sample, hold = good_pair(g=2.0, nc_rl_pick=0.95)
    assert read(sample, hold)["outcome"]["row"] == "ADVERSE"
    sample, hold = good_pair(g=2.0)
    assert read(sample, hold, halt={"halted": True, "rule": "K4"})["outcome"]["row"] == "ADVERSE"


def test_row_underdosed():
    sample, hold = good_pair(g=2.0)
    res = read(sample, hold, dose={"reward_first_tenth": 0.70, "reward_last_tenth": 0.702})
    assert res["outcome"]["row"] == "UNDERDOSED"


def test_a_fan_of_the_wrong_size_is_a_build_failure_and_the_cli_checks_149():
    """MM 2026-12-15: the real read must refuse a fan that is not A1X-C's 149 plans (a probe run on the wrong model or layout);
    library calls check only when asked, so the small synthetic fans stay readable."""
    assert RM.EXPECT_K == 149
    sample, hold = good_pair(g=2.0)
    assert read(sample, hold, expect={"k": K})["outcome"]["row"] == "OFFLINE-PASS"
    res = read(sample, hold, expect={"k": K + 1})
    assert res["outcome"]["row"] == "FAIL-BUILD"
    assert any(f"the fan has {K} plans, expected {K + 1}" in p for p in res["problems"]), res["problems"]


def test_row_halted():
    sample, hold = good_pair(g=2.0)
    for rule in ("K1", "K2", "K3", "K5", "K6"):
        assert read(sample, hold, halt={"halted": True, "rule": rule})["outcome"]["row"] == "HALTED"


def check_every_stop_is_halted(M):
    """MM 2026-12-15: a run stopped by halt_check_r10's PACE or K3-UNARMED, or by a rule this reader does not know, must read HALTED,
    never fall through to OFFLINE-PASS on a good dump; a broken in-run probe reads FAIL-BUILD."""
    sample, hold = good_pair(g=2.0)
    for rule in ("PACE", "K3-UNARMED", "K9-UNKNOWN", None):
        row = read(sample, hold, halt={"halted": True, "rule": rule}, M=M)["outcome"]["row"]
        assert row == "HALTED", (rule, row)
    assert read(sample, hold, halt={"halted": True, "rule": "PROBE-UNEVALUABLE"}, M=M)["outcome"]["row"] == "FAIL-BUILD"
    assert read(sample, hold, halt={"halted": False, "rule": None}, M=M)["outcome"]["row"] == "OFFLINE-PASS"


def test_every_stop_reads_halted_and_a_broken_probe_reads_fail_build():
    check_every_stop_is_halted(RM)


def test_mutation_halt_whitelist_fails_the_known_value(tmp_path):
    old = 'conds["HALTED"] = bool(halt["halted"] and not k4_fired and not probe_broken)'
    M = _mutant(tmp_path, old, 'conds["HALTED"] = bool(halt["halted"] and halt["rule"] in ("K1", "K2", "K3", "K5", "K6"))', "mut_haltlist")
    with pytest.raises(AssertionError):
        check_every_stop_is_halted(M)


def test_row_fail_build_on_token_mismatch_and_on_cap():
    sample, hold = good_pair(g=2.0)
    bad = dict(hold)
    rows = dict(bad[("rl", 1)])
    rows["token"] = np.array([t + "x" for t in rows["token"]])
    bad[("rl", 1)] = rows
    res = read(sample, bad)
    assert res["outcome"]["row"] == "FAIL-BUILD" and any("different tokens" in d for d in res["inputs"]["defects"])
    hold_big = make_set(4, 60, seed=9, g=2.0, noise=0.3, prefix="h")        # 60 tokens per log, above the cap of 50
    res = read(sample, hold_big)
    assert res["outcome"]["row"] == "FAIL-BUILD" and any("cap" in d for d in res["inputs"]["defects"])


def test_row_fail_build_on_a_missed_control(tmp_path):
    sample, hold = good_pair(g=2.0, s=-0.7)
    M = _mutant(tmp_path, "g = rl_pd[ar, k0] - base_pd[ar, k0] ", "g = rl_pd[ar, k1] - base_pd[ar, k1] ", "mut_ctl")
    res = read(sample, hold, M=M)
    assert res["outcome"]["row"] == "FAIL-BUILD" and any("G + S != total" in p for p in res["problems"])


def test_precedence_order():
    # HALTED over ADVERSE; ADVERSE over UNDERDOSED; UNDERDOSED over KEY-MISMATCH; KEY-MISMATCH over OFFLINE-PASS
    sample, hold = good_pair(g=2.0, nc_rl_pick=0.95)
    assert read(sample, hold, halt={"halted": True, "rule": "K5"})["outcome"]["row"] == "HALTED"
    low = {"reward_first_tenth": 0.70, "reward_last_tenth": 0.702}
    assert read(sample, hold, dose=low)["outcome"]["row"] == "ADVERSE"
    sample, hold = good_pair(g=2.0, s=-0.7)
    assert read(sample, hold, dose=low)["outcome"]["row"] == "UNDERDOSED"
    assert read(sample, hold)["outcome"]["row"] == "KEY-MISMATCH"


def test_missing_run_side_inputs_give_no_verdict_and_name_them():
    sample, hold = good_pair(g=2.0)
    res = RM.read_all(dumps_of(sample, hold), None, None, n_boot=NB, taniteval_dir=TEV)
    o = res["outcome"]
    assert o["row"] == "NO_VERDICT" and o["provisional_row"] == "OFFLINE-PASS" and set(o["missing_run_side_inputs"]) == {"halt_status.json", "DOSE.json"}
    # a row that no unknown can outrank still stands: HALTED known, dose missing
    res = RM.read_all(dumps_of(sample, hold), {"halted": True, "rule": "K6"}, None, n_boot=NB, taniteval_dir=TEV)
    assert res["outcome"]["row"] == "HALTED"
    # guard fails but halt_status.json is missing: ADVERSE is provisional only (HALTED outranks it)
    sample, hold = good_pair(g=2.0, nc_rl_pick=0.95)
    res = RM.read_all(dumps_of(sample, hold), None, DOSE_OK, n_boot=NB, taniteval_dir=TEV)
    assert res["outcome"]["row"] == "NO_VERDICT" and res["outcome"]["provisional_row"] == "ADVERSE"


def test_missing_dump_and_missing_fan_terms_are_no_verdict_not_a_reading():
    sample, hold = good_pair(g=2.0)
    d = dumps_of(sample, hold)
    d[("hold", "rl", 1)] = None
    res = RM.read_all(d, GOOD, DOSE_OK, n_boot=NB, taniteval_dir=TEV)
    assert res["outcome"]["row"] == "NO_VERDICT" and any("hold/rl/seed1" in m for m in res["inputs"]["missing"])
    d = dumps_of(sample, hold)
    d[("sample", "base", 0)] = {k: v for k, v in d[("sample", "base", 0)].items() if k != "fan_terms"}
    res = RM.read_all(d, GOOD, DOSE_OK, n_boot=NB, taniteval_dir=TEV)
    assert res["outcome"]["row"] == "NO_VERDICT" and any("fan_terms" in m for m in res["inputs"]["missing"])


# ------------------------------------------------------------------------------------------------ listing, aggregates, families
def test_a_separated_worse_row_is_listed_and_a_better_row_is_not():
    sample, hold = good_pair(g=2.0, nc_rl_pick=0.95)
    res = read(sample, hold)
    rows = res["separated_worse"]
    assert any(r["set"] == "hold" and r["aggregate"] == "pick" and r["score"] == "NC" for r in rows)
    assert not any(r["aggregate"] == "pick" and r["score"] == "EP" for r in rows)
    sample, hold = good_pair(g=2.0)
    assert read(sample, hold)["separated_worse"] == []


def test_aggregates_known_values():
    # one-token-per-cluster fan with known ranks: PDMS 0.60 .. 0.82 step 0.02, base picks index 3, the RL arm index 5, no shift
    n = 16
    p = np.tile(0.60 + 0.02 * np.arange(K), (n, 1))
    mk = lambda k: {"token": np.array([f"a{i}" for i in range(n)]), "log_name": np.array([f"l{i}" for i in range(n)]), "pick": np.full(n, k), "fan_terms": terms_from_pdms(p).astype(np.float32)}  # noqa: E731
    cell = RM.read_cell(mk(3), mk(5), NB, TEV)
    a = cell["arms"]
    assert a["base"]["pick"]["PDMS"] == pytest.approx(66.0, abs=1e-3) and a["rl"]["pick"]["PDMS"] == pytest.approx(70.0, abs=1e-3)
    assert a["base"]["fan_mean"]["PDMS"] == pytest.approx(71.0, abs=1e-3)
    assert a["base"]["best_of_fan"]["PDMS"] == pytest.approx(82.0, abs=1e-3) and a["base"]["tenth_best"]["PDMS"] == pytest.approx(64.0, abs=1e-3)
    assert cell["GS"]["G_mean"] == 0.0 and cell["GS"]["S_mean"] == pytest.approx(4.0, abs=1e-3)
    assert cell["GS"]["pick_rank"] == {"base": 9.0, "rl": 7.0}
    assert set(cell["arms"]["rl"]["pick"]) == set(RM.SCORES)


def test_families_unavailable_reasons_and_computed_with_plans():
    sm = make_set(10, 6, seed=11, g=1.0, noise=0.2)
    cell = RM.read_cell(sm[("base", 0)], sm[("rl", 0)], NB, TEV)
    f = cell["families"]
    assert set(f) == {"LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC"}
    assert f["STRATEGIC"]["status"] == "UNAVAILABLE" and f["STRATEGIC"]["paused"] is False and f["STRATEGIC"]["n"] == 60 and f["STRATEGIC"]["reason"]
    assert f["LATERAL"]["status"] == "UNAVAILABLE" and f["LATERAL"]["n"] == 60 and "feat_plan" in f["LATERAL"]["reason"]
    sm = make_set(10, 6, seed=11, g=1.0, noise=0.2, with_plans=True)
    f = RM.read_cell(sm[("base", 0)], sm[("rl", 0)], NB, TEV)["families"]
    assert f["LATERAL"]["status"] == "COMPUTED" and f["LATERAL"]["n"] == 60 and f["LONGITUDINAL"]["distance_keeping"]["status"] == "UNAVAILABLE"
    assert f["LATERAL"]["metrics"]["cross_track_error"]["base_mean_error"] == 0.0
    assert f["TACTICAL"]["metrics"]["lateral_decision"]["base_accuracy"] == 100.0


def test_a_worse_plan_is_a_separated_worse_family_row():
    sm = make_set(10, 6, seed=12, g=1.0, noise=0.2, with_plans=True)
    rl = dict(sm[("rl", 0)])
    plan = np.cumsum(np.tile([[2.0, 0.0]], (8, 1)), 0)
    bad = plan.copy()
    bad[:, 1] += 2.0
    rl["feat_plan"] = np.tile(bad.reshape(-1), (60, 1)).astype(np.float32)
    cell = RM.read_cell(sm[("base", 0)], rl, NB, TEV)
    ct = cell["families"]["LATERAL"]["metrics"]["cross_track_error"]
    assert ct["status"] == "OK" and ct["delta"] == pytest.approx(-2.0, abs=1e-6) and ct["separated_worse"]


def _stage2_like(seed=13):
    """the stage-2 dumps as MEASURED 2026-12-21: plans present, no --human-knots (gt_plan zeros, human_present False everywhere), gt_future present."""
    sm = make_set(10, 6, seed=seed, g=1.0, noise=0.2, with_plans=True)
    plan = np.cumsum(np.tile([[2.0, 0.0]], (8, 1)), 0)
    fut = np.zeros((60, 8, 3), np.float32)
    fut[:, :, :2] = plan
    base, rl = dict(sm[("base", 0)]), dict(sm[("rl", 0)])
    for r in (base, rl):
        r["gt_plan"] = np.zeros((60, 16), np.float32)
        r["human_present"] = np.zeros(60, bool)
        r["gt_future"] = fut.copy()
        r["gt_future_present"] = np.ones(60, bool)
    return base, rl, plan


def test_no_human_knots_reads_the_families_on_the_dumps_logged_future():
    """MM 2026-12-21: stage 2 ran without --human-knots, so LONGITUDINAL / LATERAL / TACTICAL read UNAVAILABLE on 2 x 2 cells although every token carried its
    logged human future (gt_future).  They now read on gt_future and name it; a deliberately worse RL plan is a separated-worse row on that source."""
    base, rl, plan = _stage2_like()
    f = RM.read_cell(base, rl, NB, TEV)["families"]
    for fam in ("LONGITUDINAL", "LATERAL", "TACTICAL"):
        assert f[fam]["human_plan"] == RM.HUMAN_SRC_FUTURE and f[fam]["n"] == 60, f[fam]
    assert f["LATERAL"]["status"] == "COMPUTED" and f["LATERAL"]["metrics"]["cross_track_error"]["base_mean_error"] == 0.0
    assert f["TACTICAL"]["metrics"]["lateral_decision"]["base_accuracy"] == 100.0
    bad = plan.copy()
    bad[:, 1] += 2.0
    rl2 = dict(rl, feat_plan=np.tile(bad.reshape(-1), (60, 1)).astype(np.float32))
    ct = RM.read_cell(base, rl2, NB, TEV)["families"]["LATERAL"]["metrics"]["cross_track_error"]
    assert ct["delta"] == pytest.approx(-2.0, abs=1e-6) and ct["separated_worse"]
    part = dict(base, gt_future_present=np.arange(60) % 3 != 0)                       # only the tokens with a logged future in BOTH arms are read
    assert RM.read_cell(part, rl, NB, TEV)["families"]["LATERAL"]["n"] == 40


def test_logged_future_fallback_refuses_when_the_arms_disagree_or_have_none():
    base, rl, _ = _stage2_like(seed=14)
    gf = rl["gt_future"].copy()
    gf[:, :, 1] += 0.5
    f = RM.read_cell(base, dict(rl, gt_future=gf), NB, TEV)["families"]
    assert f["LATERAL"]["status"] == "UNAVAILABLE" and "differ" in f["LATERAL"]["reason"] and "no token in this cell has a human plan" in f["LATERAL"]["reason"]
    f = RM.read_cell(dict(base, gt_future_present=np.zeros(60, bool)), rl, NB, TEV)["families"]
    assert f["TACTICAL"]["status"] == "UNAVAILABLE" and "False on every token" in f["TACTICAL"]["reason"]
    knots = dict(base, human_present=np.ones(60, bool), gt_plan=base["feat_plan"].copy())        # a --human-knots map wins over the logged future
    r2 = dict(rl, human_present=np.ones(60, bool), gt_plan=base["feat_plan"].copy())
    assert RM.read_cell(knots, r2, NB, TEV)["families"]["LATERAL"]["human_plan"] == RM.HUMAN_SRC_KNOTS


KNOTS = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0])


def _probe_written(speed=10.0, curve=0.0, seed=15):
    """dumps AS THE PROBE WRITES THEM (no `plan_times_s`): the plan at the model's knots 0.5 .. 6 s, the logged human future at 0.5 .. 4 s, one and the same motion."""
    base, rl, _ = _stage2_like(seed=seed)
    at = lambda s: np.stack([speed * s, curve * s ** 2], -1)                     # noqa: E731
    for r in (base, rl):
        r.pop("plan_times_s")
        r["feat_plan"] = np.tile(at(KNOTS).reshape(-1), (60, 1)).astype(np.float32)
        r["gt_future"] = np.zeros((60, 8, 3), np.float32)
        r["gt_future"][:, :, :2] = at(np.arange(1, 9) * 0.5)
    return base, rl


def test_a_plan_equal_to_the_human_reads_zero_error_on_the_dump_the_probe_writes():
    """D-R10RL-PLANGRID-1 (MM 2026-12-23): the reader took the model's knots (last at 6 s) for 0.5 s steps, so a plan IDENTICAL to the human's motion read a 10 m/s speed error
    and a 20 m end-point error.  RED on the reader of 01ea14c6."""
    base, rl = _probe_written(curve=0.3)
    f = RM.read_cell(base, rl, NB, TEV)["families"]
    assert f["LONGITUDINAL"]["metrics"]["target_speed_error"]["base_mean_error"] < 1e-4
    lat = f["LATERAL"]["metrics"]
    assert lat["cross_track_error"]["base_mean_error"] < 1e-4 and lat["heading_error"]["base_mean_error"] < 1e-3 and lat["yaw_rate_error"]["base_mean_error"] < 1e-4
    assert f["TACTICAL"]["metrics"]["lateral_decision"]["base_accuracy"] == 100.0


def test_a_slower_plan_reads_its_true_speed_error_on_the_model_knots():
    base, rl = _probe_written()
    slow = np.stack([9.0 * KNOTS, 0.0 * KNOTS], -1)
    f = RM.read_cell(base, dict(rl, feat_plan=np.tile(slow.reshape(-1), (60, 1)).astype(np.float32)), NB, TEV)["families"]
    v = f["LONGITUDINAL"]["metrics"]["target_speed_error"]
    assert v["rl_mean_error"] == pytest.approx(1.0, abs=1e-4) and v["delta"] == pytest.approx(-1.0, abs=1e-4) and v["separated_worse"]


# ------------------------------------------------------------------------------------------------ the CLI, end to end on parts
def _write(dirp: Path, rows: dict):
    dirp.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dirp / "part_arm_0000.npz", **rows)


def test_cli_roundtrip(tmp_path):
    sample, hold = good_pair(g=2.0)
    args = []
    for st, sv in (("sample", sample), ("hold", hold)):
        for (arm, sd), rows in sv.items():
            d = tmp_path / f"{st}_{arm}_{sd}"
            _write(d, rows)
            args += [f"--{st}-{arm}-s{sd}", str(d)]
    (tmp_path / "halt.json").write_text(json.dumps(GOOD), encoding="utf-8")
    (tmp_path / "dose.json").write_text(json.dumps(DOSE_OK), encoding="utf-8")
    out = tmp_path / "o" / "read.json"
    rc = RM.main(args + ["--halt", str(tmp_path / "halt.json"), "--dose", str(tmp_path / "dose.json"), "--expect-sample", "60", "--expect-k", str(K), "--n-boot", str(NB),
                         "--taniteval-dir", TEV, "--out", str(out)])
    assert rc == 0
    j = json.loads(out.read_text(encoding="utf-8"))
    assert j["schema"] == "r10rl-read/1" and j["outcome"]["row"] == "OFFLINE-PASS"
    assert set(j["sets"]) == {"sample", "hold"} and set(j["offline_pass"]["clauses"]) == {"1", "2", "3", "4", "5"}
    assert j["sets"]["hold"]["seeds"]["0"]["paired"]["pick"]["PDMS"]["n_boot"] == NB
    # the same run with the sample count wrong is a build defect
    rc = RM.main(args + ["--expect-sample", "61", "--n-boot", str(NB), "--taniteval-dir", TEV, "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))["outcome"]["row"] == "FAIL-BUILD"


def test_a_halt_record_without_the_halted_key_reads_halted():
    """MM 2026-12-16: the trainer's HALT.json (refcv10_rl_train.write_halt) was written without a "halted" key, and parse_halt read
    the missing key as False -- a stopped run fell through to OFFLINE-PASS on a good dump.  A HALT record exists only because a run
    stopped, so a missing key reads as a halt (fail closed); only an explicit {"halted": false} reads as a clean run."""
    sample, hold = good_pair(g=2.0)
    for rule in ("K1", "PACE", None):
        assert read(sample, hold, halt={"rule": rule, "value": 1.0})["outcome"]["row"] == "HALTED", rule
    assert read(sample, hold, halt={"rule": "K4", "value": 1.0})["outcome"]["row"] == "ADVERSE"
    assert read(sample, hold, halt={"rule": "PROBE-UNEVALUABLE"})["outcome"]["row"] == "FAIL-BUILD"
    assert read(sample, hold, halt={"halted": False, "rule": None})["outcome"]["row"] == "OFFLINE-PASS"


def test_the_trainers_own_halt_file_reads_halted(tmp_path):
    """End to end across the two modules: the file write_halt produces, read back by this reader, is a halt."""
    from tanitad.refs import refcv10_rl_train as TR
    TR.write_halt(str(tmp_path), [{"rule": "K1", "value": 9.0, "threshold": 1.0, "reason": "test"}], 7, "rh")
    rec = json.loads((tmp_path / "HALT.json").read_text(encoding="utf-8"))
    assert rec["halted"] is True
    sample, hold = good_pair(g=2.0)
    assert read(sample, hold, halt=rec)["outcome"]["row"] == "HALTED"
    rec.pop("halted")
    assert read(sample, hold, halt=rec)["outcome"]["row"] == "HALTED"


# ------------------------------------------------------------------------------------------------ LITERALS rows 19-22 (R10-RL seal, reader side)
def test_labels_and_fail_build_halts_read_fail_build_never_halted():
    """Row 19: a missing-label stop or a stale fan (the trainer's own FAIL-BUILD) is a build or data defect, not a training instability."""
    sample, hold = good_pair(g=2.0)
    for rule in ("LABELS", "FAIL-BUILD", "PROBE-UNEVALUABLE"):
        assert read(sample, hold, halt={"halted": True, "rule": rule, "value": 1.0})["outcome"]["row"] == "FAIL-BUILD", rule
    assert read(sample, hold, halt={"halted": True, "rule": "K1"})["outcome"]["row"] == "HALTED"


def check_k4_reads_adverse_on_the_halt_alone(M):
    """Row 21: K4 = two consecutive separated-worse probes on the EMA weights.  With the stage-2 dumps absent the clauses 4 / 5 cannot be
    evaluated, and the halt alone must still read ADVERSE (it used to read NO_VERDICT)."""
    sample, hold = good_pair(g=2.0)
    d = dumps_of(sample, hold)
    for k in list(d):
        d[k] = None
    res = M.read_all(d, {"halted": True, "rule": "K4", "value": 2.0}, DOSE_OK, n_boot=NB, taniteval_dir=TEV)
    assert res["outcome"]["row"] == "ADVERSE", res["outcome"]
    # precedence is kept: FAIL-BUILD and HALTED outrank it, and a clean run with dumps absent is still not a verdict
    assert M.read_all(d, {"halted": True, "rule": "K1"}, DOSE_OK, n_boot=NB, taniteval_dir=TEV)["outcome"]["row"] == "HALTED"
    assert M.read_all(d, {"halted": True, "rule": "LABELS"}, DOSE_OK, n_boot=NB, taniteval_dir=TEV)["outcome"]["row"] == "FAIL-BUILD"
    assert M.read_all(d, {"halted": False, "rule": None}, DOSE_OK, n_boot=NB, taniteval_dir=TEV)["outcome"]["row"] == "NO_VERDICT"


def test_k4_halt_reads_adverse_with_the_dumps_absent():
    check_k4_reads_adverse_on_the_halt_alone(RM)


def test_mutation_k4_needs_stage2_fails_the_known_value(tmp_path):
    old = '    if k4_fired:\n        conds["ADVERSE"] = True'
    M = _mutant(tmp_path, old, '    if False:\n        conds["ADVERSE"] = True', "mut_k4")
    with pytest.raises(AssertionError):
        check_k4_reads_adverse_on_the_halt_alone(M)


def test_mutation_labels_not_fail_build_fails_the_known_value(tmp_path):
    old = 'FAIL_BUILD_HALT_RULES = ("PROBE-UNEVALUABLE", "LABELS", "FAIL-BUILD", "K3-NO-LR")'
    M = _mutant(tmp_path, old, 'FAIL_BUILD_HALT_RULES = ("PROBE-UNEVALUABLE",)', "mut_labels")
    sample, hold = good_pair(g=2.0)
    assert read(sample, hold, halt={"halted": True, "rule": "LABELS"}, M=M)["outcome"]["row"] == "HALTED"   # the mutant is visibly different


def test_the_next_arm_of_a_halted_run_is_chosen_by_the_rule():
    """Row 20: a stronger KL cannot fix a pace stop or a dead gradient."""
    sample, hold = good_pair(g=2.0)
    nxt = {r: read(sample, hold, halt={"halted": True, "rule": r, "value": 1.0})["outcome"]["next"] for r in ("K1", "K2", "K3", "K5", "K6", "PACE", "K3-UNARMED", "K9-NEW")}
    for r in ("K1", "K2", "K3"):
        assert nxt[r] == "KL weight x5, restart from A1X-C", r
    assert nxt["PACE"] == "cost: drop the discarded supervised loss compute from the forward, then the PI's cost decision"
    assert nxt["K3-UNARMED"].startswith("gradient reachability check of gen")
    for r in ("K5", "K6"):                                  # row 23: one lever, the designed regulariser toward A1X-C
        assert nxt[r] == "KL weight x5, restart from A1X-C", r
    for r in ("K9-NEW",):                                  # no pre-registered arm: fail closed, never the KL text, and the rule is named
        assert "KL weight" not in nxt[r] and repr(r) in nxt[r], (r, nxt[r])
    assert "None" in read(sample, hold, halt={"halted": True, "rule": None})["outcome"]["next"]
    # the other rows are unchanged
    assert read(sample, hold, halt={"halted": True, "rule": "K4"})["outcome"]["next"] == RM.NEXT["ADVERSE"]
    assert read(sample, hold)["outcome"]["next"] == RM.NEXT["OFFLINE-PASS"]


def test_a_clean_halt_status_record_reads_through_to_the_clause_rows():
    """Row 22: the trainer's halt_status.json at a clean finish, with its extra keys, is a clean run, not a halt."""
    sample, hold = good_pair(g=2.0)
    clean = {"halted": False, "rule": None, "value": None, "update": 2000}
    res = read(sample, hold, halt=clean)
    assert res["run_side"]["halt"]["halted"] is False
    assert res["outcome"]["row"] == "OFFLINE-PASS" and set(res["offline_pass"]["clauses"]) == {"1", "2", "3", "4", "5"}
    halted = read(sample, hold, halt={"halted": True, "rule": "K2", "value": 3.5, "update": 700})
    assert halted["outcome"]["row"] == "HALTED" and halted["run_side"]["halt"]["rule"] == "K2"
    assert "halt_status.json" in (RM.__doc__ or "")


def test_the_strategic_and_distance_keeping_cells_name_what_is_absent():
    """Seal B8: reported UNAVAILABLE, with the exact missing inputs, never faked."""
    sample, hold = good_pair(g=0.0)
    f = read(sample, hold)["sets"]["sample"]["seeds"][0]["families"]
    assert f["STRATEGIC"]["status"] == "UNAVAILABLE" and f["STRATEGIC"]["n"] > 0 and "driving command" in f["STRATEGIC"]["reason"]


# ------------------------------------------------------------------------------------------------ LITERALS rows 23, 24 (seal v2, reader side)
def test_row23_null_next_arm_names_the_selector_blocker_not_r10bev():
    txt = RM.NEXT["NULL"]
    assert "R10-BEV" not in txt and "stage 0" not in txt
    assert "train the selector too" in txt and "gen + rank" in txt and "NAMED BLOCKER" in txt and "PI's go" in txt and "one more epoch" in txt
    assert not any("R10-BEV" in v for v in RM.NEXT.values())


def test_row23_k4_anywhere_in_the_fired_set_reads_adverse_and_fail_build_outranks_it():
    sample, hold = good_pair(g=2.0)
    row = lambda h, M=RM: read(sample, hold, halt=h, M=M)["outcome"]["row"]
    also = lambda *rules: [{"rule": r, "value": 1.0} for r in rules]
    assert row({"halted": True, "rule": "K1", "also": also("K4")}) == "ADVERSE"                 # K4 only in `also`
    assert row({"halted": True, "rule": "K5", "also": also("K6", "K4")}) == "ADVERSE"
    assert row({"halted": True, "rule": "K4", "also": also("K5")}) == "ADVERSE"                 # K4 headline with K5
    assert row({"halted": True, "rule": "K1", "also": also("K2")}) == "HALTED"                  # no K4: unchanged
    assert row({"halted": True, "rule": "K1", "also": ["K4"]}) == "ADVERSE"                     # bare-string also entries read too
    # order, decided explicitly: a FAIL-BUILD rule anywhere in the set outranks K4 (headline or also)
    assert row({"halted": True, "rule": "K4", "also": also("LABELS")}) == "FAIL-BUILD"
    assert row({"halted": True, "rule": "LABELS", "also": also("K4")}) == "FAIL-BUILD"
    assert row({"halted": True, "rule": "K1", "also": also("K4", "K3-NO-LR")}) == "FAIL-BUILD"
    assert row({"halted": False, "rule": None, "also": also("K4")}) == "OFFLINE-PASS"           # a clean record has no fired set
    assert RM.next_arm("ADVERSE", {"rule": "K1"}) == RM.NEXT["ADVERSE"]


def test_row23_mutation_k4_in_also_ignored_fails_the_known_value(tmp_path):
    old = "    k4_fired = ADVERSE_HALT_RULE in fired"
    M = _mutant(tmp_path, old, "    k4_fired = bool(halt is not None and halt['halted'] and halt['rule'] == ADVERSE_HALT_RULE)", "mut_k4also")
    sample, hold = good_pair(g=2.0)
    assert read(sample, hold, halt={"halted": True, "rule": "K1", "also": [{"rule": "K4"}]}, M=M)["outcome"]["row"] == "HALTED"     # visibly different
    assert read(sample, hold, halt={"halted": True, "rule": "K1", "also": [{"rule": "K4"}]})["outcome"]["row"] == "ADVERSE"


def test_row24_k3_no_lr_is_a_fail_build_rule_and_the_trainer_status_carries_also(tmp_path):
    assert "K3-NO-LR" in RM.FAIL_BUILD_HALT_RULES
    sample, hold = good_pair(g=2.0)
    assert read(sample, hold, halt={"halted": True, "rule": "K3-NO-LR", "value": 40.0})["outcome"]["row"] == "FAIL-BUILD"
    from tanitad.refs import refcv10_rl_train as TR
    rec = TR.write_halt(str(tmp_path), [{"rule": "K5", "value": 1.0, "reason": "a"}, {"rule": "K4", "value": 2.0, "reason": "b"}], 7, "rh")
    st = TR.write_halt_status(str(tmp_path), rec, 7)
    on_disk = json.loads((tmp_path / "halt_status.json").read_text(encoding="utf-8"))
    assert [a["rule"] for a in on_disk["also"]] == ["K4"] and st["rule"] == "K5"
    assert read(sample, hold, halt=on_disk)["outcome"]["row"] == "ADVERSE"


def _fam_inputs():
    sample, _ = good_pair(g=2.0, with_plans=True)
    rows = sample[("base", 0)], sample[("rl", 0)]
    return rows[0], rows[1], np.asarray(rows[0]["log_name"])


def _fam_status(mod, monkeypatch, dk_status):
    base, rl, cl = _fam_inputs()
    monkeypatch.setattr(mod.RF, "distance_keeping_cell", lambda *a, **k: {"status": dk_status, "n": len(cl)})
    return mod.families(base, rl, cl, 50, TEV)["LONGITUDINAL"]


def test_longitudinal_stamp_follows_the_distance_keeping_cell(monkeypatch):
    """D8: LONGITUDINAL reads COMPUTED when distance keeping is computed, PARTIAL when it is not."""
    assert _fam_status(RM, monkeypatch, "COMPUTED")["status"] == "COMPUTED"
    assert _fam_status(RM, monkeypatch, "UNAVAILABLE")["status"] == "PARTIAL"


def test_mutation_constant_partial_stamp_fails_the_known_value(tmp_path, monkeypatch):
    M = _mutant(tmp_path, '"COMPUTED" if dk.get("status") == "COMPUTED" else "PARTIAL"', '"PARTIAL"', "r10rl_read_mut_lon")
    assert _fam_status(M, monkeypatch, "COMPUTED")["status"] == "PARTIAL"           # the mutant is caught: the real test above would be RED
