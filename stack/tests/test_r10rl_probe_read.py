"""R10-RL WP2: the stage-0 reader (P0, R1, R2, L1, the outcome row) and the RL-HOLD draw, on SYNTHETIC dumps with known answers.

Every outcome row of card sec. 3 is reachable here; shuffled labels give no pass; a leaked true label is found; a fit/read log overlap is refused.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

SCR = Path(__file__).resolve().parent.parent / "scripts"
TEV = str(Path(__file__).resolve().parent.parent.parent / "taniteval")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCR / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


RD = _load("r10rl_probe_read")
HD = _load("r10rl_hold")

D = 16                                    # feature width of the synthetic query
SIZES = (300, 600, 1200)


def _t(nc=1.0, dac=1.0, ttc=1.0, c=1.0, ep=1.0):
    return np.array([nc, dac, ttc, c, ep], np.float32)


def _pdms1(ep):                            # NC = DAC = TTC = C = 1  ->  (5 + 5 ep + 2) / 12
    return (7.0 + 5.0 * ep) / 12.0


def _mk(n, logs, seed, *, signal=True, chains="signal", human=True, parity=True, token_prefix="t", w=None, fit_signal=True):
    """One dump (sample-like when chains != None, pool-like otherwise)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, D + 16 + 4)).astype(np.float32)
    w = np.random.default_rng(99).normal(size=(D + 16 + 4, 8)) * 0.25 if w is None else w
    lin = np.tanh(X.astype(np.float64) @ w) if signal else np.tanh(rng.normal(size=(n, 8)))
    ep0 = 0.5
    moves = np.zeros((n, 9, 5), np.float32)
    moves[:, :, :4] = 1.0
    moves[:, 0, 4] = ep0
    moves[:, 1:, 4] = np.clip(ep0 + 0.2 * lin, 0, 1)
    rows = {"token": np.array([f"{token_prefix}{i:05d}" for i in range(n)]), "seed": np.zeros(n, np.int64),
            "log_name": np.array([logs[i % len(logs)] for i in range(n)]), "feat_q": X[:, :D], "feat_plan": X[:, D:D + 16],
            "feat_gaps": X[:, D + 16:], "lab_moves": moves, "pick": np.zeros(n, np.int64),
            "parity_checked": np.zeros(n, bool), "parity_ok": np.ones(n, bool)}
    if parity:
        rows["parity_checked"][:80] = True
    if chains:
        lab_chain = np.ones((n, 3, 96, 5), np.float32)
        lab_cand = np.ones((n, 20, 5), np.float32)
        lab_cand[:, :, 4] = 0.5
        lab_chain[:, :, :, 4] = 0.5
        if chains == "signal":
            r = rng.uniform(0.4, 0.9, size=(n, 3, 96))
            scale = np.array([0.1, 0.3, 1.0])[None, :, None]
            lab_chain[:, :, :, 4] = np.clip(0.5 + (r - 0.65) * scale, 0, 1)
            fail = rng.random((n, 3, 96)) < 0.15
            lab_chain[:, :, :, 2] = np.where(fail, 0.0, 1.0)            # TTC failures -> vetoes
        rows.update(lab_chain=lab_chain, lab_cand=lab_cand, lab_human=np.tile(_t(ep=0.2), (n, 1)), human_present=np.full(n, human),
                    cand_idx=np.tile(np.arange(20), (n, 1)))
    return rows


def _logs(k, prefix):
    return [f"{prefix}{i:02d}" for i in range(k)]


def _read(s0, s1, pool, hold=("a-held-out-log",), sizes=SIZES, kinds=("ridge",)):
    return RD.read_all(s0, s1, [pool] if pool is not None else [], set(hold), sizes=sizes, kinds=kinds, taniteval_dir=TEV)


# --------------------------------------------------------------------------- #
def test_p0_rows():
    ok = _mk(100, _logs(10, "s"), 0)
    assert RD.p0(ok)["verdict"] == "PASS"
    bad = _mk(100, _logs(10, "s"), 0)
    bad["parity_ok"][3] = False
    assert RD.p0(bad)["verdict"] == "FAIL" and RD.p0(bad)["n_bad"] == 1
    few = _mk(100, _logs(10, "s"), 0)
    few["parity_checked"][:] = False
    few["parity_checked"][:10] = True
    assert RD.p0(few)["verdict"] == RD.NO and RD.p0(None)["verdict"] == RD.NO


def test_r2_is_best_of_16_minus_the_pick_in_points_with_a_literal():
    n = 40
    s = _mk(n, _logs(10, "s"), 1, chains="flat")
    s["lab_chain"][:, 1, 80:96, 4] = 0.5
    s["lab_chain"][:, 1, 85, 4] = 0.8                  # one of the 16 pick chains is better
    got = RD.r2_for_dose(s, 1, TEV)
    assert got["mean_points"] == pytest.approx((_pdms1(0.8) - _pdms1(0.5)) * 100.0, abs=1e-4)
    assert got["ci"]["status"] == "OK" and got["ci"]["lo"] == pytest.approx(got["mean_points"], abs=1e-3)       # constant effect: zero width
    assert RD.r2_for_dose(s, 0, TEV)["mean_points"] == pytest.approx(0.0, abs=1e-9)


def test_r1_counts_a_veto_only_group_and_flags_a_missing_bar():
    s = _mk(20, _logs(10, "s"), 2, chains="flat", human=False)
    s["lab_chain"][0, 0, 0, 2] = 0.0                    # one TTC failure in token 0, candidate 0
    r = RD.r1_for_dose(s, 0)
    assert r["bar_applied"] is False
    assert r["full"]["share_groups_nonzero"] == pytest.approx(1.0 / (20 * 20)) and r["veto_only"]["share_groups_nonzero"] == pytest.approx(1.0 / 400)
    assert r["positives_only"]["share_groups_nonzero"] == pytest.approx(1.0 / 400)     # the failing sample lowers the mean: its 3 peers go positive


def test_row_all_pass_and_the_chosen_dose_is_the_smallest_passing():
    s0, s1 = _mk(120, _logs(12, "s"), 3), _mk(120, _logs(12, "s"), 4, token_prefix="u")
    pool = _mk(1300, _logs(40, "p"), 5, chains=None, token_prefix="p")
    res = _read(s0, s1, pool)
    assert res["P0"]["verdict"] == "PASS"
    assert res["R1R2"]["R1_verdict"] == "PASS" and res["R1R2"]["R2_verdict"] == "PASS"
    assert res["R1R2"]["chosen_dose"] == 1 and res["R1R2"]["both_pass_doses"] == [1, 2]       # dose 0 reaches +0.3 x ... < 2.0 points
    assert res["L1"]["verdict"] == "PASS" and res["L1"]["shuffle_control"]["pass"] is False
    assert res["outcome"]["row"] == "all pass"


def test_row_p0_fails():
    s0, s1 = _mk(120, _logs(12, "s"), 3), _mk(120, _logs(12, "s"), 4, token_prefix="u")
    s0["parity_ok"][5] = False
    res = _read(s0, s1, _mk(1300, _logs(40, "p"), 5, chains=None, token_prefix="p"))
    assert res["outcome"]["row"] == "P0 fails"


def test_row_r1_or_r2_fails_at_all_doses():
    s0, s1 = (_mk(120, _logs(12, "s"), 3, chains="flat"), _mk(120, _logs(12, "s"), 4, chains="flat", token_prefix="u"))
    res = _read(s0, s1, _mk(1300, _logs(40, "p"), 5, chains=None, token_prefix="p"))
    assert res["R1R2"]["chosen_dose"] is None and res["outcome"]["row"] == "R1 or R2 fails at all doses"
    assert "regress" in res["outcome"]["next"]


def test_row_l1_fails_with_features_that_know_nothing():
    s0 = _mk(120, _logs(12, "s"), 3)
    s1 = _mk(120, _logs(12, "s"), 4, token_prefix="u")
    pool = _mk(1300, _logs(40, "p"), 5, chains=None, token_prefix="p", signal=False)
    res = _read(s0, s1, pool)
    assert res["L1"]["verdict"] == "FAIL" and res["L1"]["models_passing"] == []
    assert res["outcome"]["row"] in ("R2 passes, L1 fails, curve flat", "R2 passes, L1 fails, curve still rising")
    assert res["L1"]["curve_rise_points"] is not None


def test_outcome_rows_rising_and_flat_and_no_verdict_directly():
    p0ok = {"verdict": "PASS"}
    rr = {"R1": {}, "R2": {}, "chosen_dose": 1}
    base = {"verdict": "FAIL", "curve_rising": True}
    assert RD.outcome(p0ok, rr, base)["row"] == "R2 passes, L1 fails, curve still rising"
    assert RD.outcome(p0ok, rr, {**base, "curve_rising": False})["row"] == "R2 passes, L1 fails, curve flat"
    assert RD.outcome(p0ok, rr, {**base, "curve_rising": None})["row"] == RD.NO
    assert RD.outcome(p0ok, rr, {"verdict": RD.NO, "why": "x"})["row"] == RD.NO
    assert RD.outcome({"verdict": RD.NO, "why": "x"}, rr, base)["row"] == RD.NO
    assert RD.outcome(p0ok, {"R1": RD.NO, "R2": RD.NO, "why": "m"}, base)["row"] == RD.NO
    assert RD.outcome(p0ok, rr, {"verdict": "PASS"})["row"] == "all pass"


def test_missing_inputs_give_no_verdict_never_a_pass():
    s0, s1 = _mk(120, _logs(12, "s"), 3), _mk(120, _logs(12, "s"), 4, token_prefix="u")
    assert _read(s0, None, _mk(1300, _logs(40, "p"), 5, chains=None, token_prefix="p"))["outcome"]["row"] == RD.NO
    assert _read(None, s1, None)["outcome"]["row"] == RD.NO
    res = _read(s0, s1, None)
    assert res["L1"]["verdict"] == RD.NO and res["outcome"]["row"] == RD.NO
    small = _read(s0, s1, _mk(100, _logs(40, "p"), 5, chains=None, token_prefix="p"))
    assert small["L1"]["verdict"] == RD.NO                                   # pool smaller than the smallest fit size


def test_shuffled_pool_labels_give_no_pass():
    s0, s1 = _mk(120, _logs(12, "s"), 3), _mk(120, _logs(12, "s"), 4, token_prefix="u")
    pool = _mk(1300, _logs(40, "p"), 5, chains=None, token_prefix="p")
    perm = np.random.default_rng(0).permutation(len(pool["token"]))
    pool["lab_moves"] = pool["lab_moves"][perm]                              # the link between features and labels is cut
    res = _read(s0, s1, pool)
    assert res["L1"]["verdict"] == "FAIL" and res["L1"]["models_passing"] == []


def test_a_leaked_true_label_is_found_and_blocks_the_pass():
    s0, s1 = _mk(120, _logs(12, "s"), 3), _mk(120, _logs(12, "s"), 4, token_prefix="u")
    pool = _mk(1300, _logs(40, "p"), 5, chains=None, token_prefix="p")
    Y = RD.targets(pool)
    clean = RD.find_leaks(RD.feats(pool), Y)
    assert clean == []                                                        # control: a clean dump has none
    pool["feat_gaps"][:, 0] = (Y[:, 3] * 2.0 + 0.1).astype(np.float32)        # the true gain of move 3, rescaled, smuggled in as a feature
    leaks = RD.find_leaks(RD.feats(pool), RD.targets(pool))
    assert leaks and leaks[0]["against"] == "target3" and leaks[0]["column"] == D + 16
    res = _read(s0, s1, pool)
    assert res["L1"]["verdict"] == "LEAK" and res["outcome"]["row"] == RD.NO


def test_the_shuffle_control_failing_blocks_a_pass(monkeypatch):
    s0, s1 = _mk(120, _logs(12, "s"), 3), _mk(120, _logs(12, "s"), 4, token_prefix="u")
    pool = _mk(1300, _logs(40, "p"), 5, chains=None, token_prefix="p")
    real = RD.paired_gain
    calls = {"n": 0}

    def fake(a, b, c, **k):                                                   # make the LAST call (the control's) look like a pass
        calls["n"] += 1
        r = real(a, b, c, **k)
        return r
    monkeypatch.setattr(RD, "apply_best", lambda pred, rows: (np.ones(len(rows["token"])), np.zeros(len(rows["token"])), np.zeros(len(rows["token"]), int)))
    res = _read(s0, s1, pool)
    assert res["L1"]["verdict"] == "CONTROL_FAILED" and res["outcome"]["row"] == RD.NO


def test_fit_and_read_sharing_a_log_is_refused():
    s0, s1 = _mk(120, _logs(12, "s"), 3), _mk(120, _logs(12, "s"), 4, token_prefix="u")
    pool = _mk(1300, _logs(40, "p") + ["s03"], 5, chains=None, token_prefix="p")
    res = _read(s0, s1, pool)
    assert res["L1"]["verdict"] == "REFUSED" and "share" in res["L1"]["why"]
    with pytest.raises(RD.SplitLeak):
        RD.assert_disjoint(pool, s0)
    res2 = _read(s0, s1, pool, hold=["s03"])                                   # hold exclusion removes the shared log from the fit
    assert res2["L1"]["verdict"] != "REFUSED"


def test_hold_logs_are_excluded_from_the_fit():
    pool = _mk(1300, _logs(40, "p"), 5, chains=None, token_prefix="p")
    kept = RD.exclude_hold(pool, {"p00", "p01"})
    assert not ({"p00", "p01"} & set(kept["log_name"].tolist()))
    assert len(kept["token"]) == 1300 - 2 * 33                                # 1300 rows over 40 logs: p00 .. p19 hold 33 each
    assert set(kept["log_name"].tolist()) == set(_logs(40, "p")) - {"p00", "p01"}


def test_models_learn_known_functions():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 6))
    Y = np.stack([2.0 * X[:, 0] - X[:, 1], np.where(X[:, 2] > 0.3, 1.0, -1.0), 0.0 * X[:, 3]], 1)
    Xt = rng.normal(size=(400, 6))
    Yt = np.stack([2.0 * Xt[:, 0] - Xt[:, 1], np.where(Xt[:, 2] > 0.3, 1.0, -1.0), 0.0 * Xt[:, 3]], 1)
    r = RD.Ridge(lam=1e-6).fit(X, Y).predict(Xt)
    assert np.abs(r[:, 0] - Yt[:, 0]).max() < 1e-6                                   # exactly linear
    g = RD.Boosted().fit(X, Y).predict(Xt)
    assert np.abs(g[:, 1] - Yt[:, 1]).mean() < 0.12 and np.abs(g[:, 0] - Yt[:, 0]).mean() < 0.9      # a step is learned
    m = RD.Mlp(steps=400).fit(X, Y).predict(Xt)
    assert np.abs(m[:, 0] - Yt[:, 0]).mean() < 0.5 and np.corrcoef(m[:, 1], Yt[:, 1])[0, 1] > 0.8
    assert RD.RIDGE_LAMBDA == 1000.0 and RD.GBM_ROUNDS == 80 and RD.MLP_WIDTH == 256


def test_apply_best_stays_when_nothing_is_predicted_to_help():
    rows = {"lab_moves": np.zeros((2, 9, 5), np.float32)}
    rows["lab_moves"][:, :, :4] = 1.0
    rows["lab_moves"][:, 0, 4] = 0.5
    rows["lab_moves"][:, 3, 4] = 0.9
    chosen, base, mv = RD.apply_best(np.array([[-1.0] * 8, [0.1, 0.2, 0.9, 0.0, 0, 0, 0, 0]]), rows)
    assert mv.tolist() == [-1, 2] and chosen[0] == pytest.approx(_pdms1(0.5)) and chosen[1] == pytest.approx(_pdms1(0.9)) and base[0] == base[1]


def test_paired_gain_literal_and_bonferroni_level():
    a = np.full(40, 0.75)
    b = np.full(40, 0.70)
    g = RD.paired_gain(a, b, [f"l{i % 10}" for i in range(40)], alpha=0.05 / 3, taniteval_dir=TEV)
    assert g["status"] == "OK" and g["delta"] == pytest.approx(5.0) and g["lo"] == pytest.approx(5.0, abs=1e-3) and g["n_boot"] == 2000
    assert g["alpha"] == pytest.approx(0.05 / 3) and g["seed"] == 0
    few = RD.paired_gain(a[:6], b[:6], list("abcdef"), taniteval_dir=TEV)
    assert few["status"] != "OK"                                              # fewer than 8 logs: no interval


def test_load_dir_reads_probe_parts_and_refuses_a_duplicate_token(tmp_path):
    np.savez(tmp_path / "part_A_0000.npz", token=np.array(["a", "b"]), x=np.arange(2))
    np.savez(tmp_path / "part_A_0001.npz", token=np.array(["c"]), x=np.arange(1))
    assert RD.load_dir(str(tmp_path))["token"].tolist() == ["a", "b", "c"] and RD.load_dir(str(tmp_path / "none")) is None
    np.savez(tmp_path / "part_A_0002.npz", token=np.array(["a"]), x=np.arange(1))
    with pytest.raises(ValueError):
        RD.load_dir(str(tmp_path))


def test_cli_main_writes_the_json_and_the_outcome_marker(tmp_path, capsys):
    for name, rows in (("s0", _mk(120, _logs(12, "s"), 3)), ("s1", _mk(120, _logs(12, "s"), 4)),
                       ("pool", _mk(1300, _logs(40, "p"), 5, chains=None, token_prefix="p"))):
        d = tmp_path / name
        d.mkdir()
        np.savez(d / "part_A_0000.npz", **rows)
    hold = tmp_path / "hold.txt"
    hold.write_text("p00\n")
    rc = RD.main(["--sample-s0", str(tmp_path / "s0"), "--sample-s1", str(tmp_path / "s1"), "--pool", str(tmp_path / "pool"),
                  "--hold-file", str(hold), "--taniteval-dir", TEV, "--sizes", "300,600,1200", "--out", str(tmp_path / "r" / "read.json"),
                  "--expect-sample", "120", "--expect-hold", "1"])
    assert rc == 0 and "ZZR10RL_STAGE0" in capsys.readouterr().out
    j = json.load(open(tmp_path / "r" / "read.json", encoding="utf-8"))
    assert j["outcome"]["row"] == "all pass" and j["inputs"]["n_hold_logs"] == 1 and j["inputs"]["sample_refused"] == []
    # MM 2026-12-13: an incomplete sample (the default expects 2,089 tokens) gives no verdict at all
    rc = RD.main(["--sample-s0", str(tmp_path / "s0"), "--sample-s1", str(tmp_path / "s1"), "--pool", str(tmp_path / "pool"),
                  "--hold-file", str(hold), "--taniteval-dir", TEV, "--sizes", "300,600,1200", "--out", str(tmp_path / "r" / "r2.json"), "--expect-hold", "1"])
    k = json.load(open(tmp_path / "r" / "r2.json", encoding="utf-8"))
    assert rc == 0 and k["outcome"]["row"] == RD.NO and len(k["inputs"]["sample_refused"]) == 2


def test_without_the_human_plan_r1_never_passes_but_a_fail_stands():
    """MM 2026-12-13: the bar can only remove positives, so without it the share is an upper bound."""
    s0, s1 = _mk(120, _logs(12, "s"), 3, human=False), _mk(120, _logs(12, "s"), 4, human=False, token_prefix="u")
    pool = _mk(1300, _logs(40, "p"), 5, chains=None, token_prefix="p")
    res = _read(s0, s1, pool)
    assert res["R1R2"]["R1_verdict"] == RD.NO and res["L1"]["verdict"] == "PASS" and res["outcome"]["row"] == RD.NO and "human plan" in res["outcome"]["why"]
    s1["human_present"][:] = True                                             # one seed with it is still not every row
    assert _read(s0, s1, pool)["outcome"]["row"] == RD.NO
    f0, f1 = (_mk(120, _logs(12, "s"), 3, chains="flat", human=False), _mk(120, _logs(12, "s"), 4, chains="flat", human=False, token_prefix="u"))
    r = _read(f0, f1, pool)
    assert r["R1R2"]["R1_verdict"] == "FAIL" and r["outcome"]["row"] == "R1 or R2 fails at all doses"


def test_without_a_hold_list_l1_has_no_verdict():
    s0, s1 = _mk(120, _logs(12, "s"), 3), _mk(120, _logs(12, "s"), 4, token_prefix="u")
    res = _read(s0, s1, _mk(1300, _logs(40, "p"), 5, chains=None, token_prefix="p"), hold=())
    assert res["L1"]["verdict"] == RD.NO and "RL-HOLD" in res["L1"]["why"] and res["outcome"]["row"] == RD.NO


def test_the_sample_must_be_complete_and_equal_at_both_seeds():
    a, b, u = _mk(120, _logs(12, "s"), 3), _mk(120, _logs(12, "s"), 4), _mk(120, _logs(12, "s"), 4, token_prefix="u")
    assert RD.check_sample(a, b, 120)[2] == [] and RD.check_sample(a, b, 120)[0] is a
    assert RD.check_sample(a, b, 121)[:2] == (None, None) and len(RD.check_sample(a, b, 121)[2]) == 2
    assert RD.check_sample(a, u, 120)[:2] == (None, None) and "same tokens" in RD.check_sample(a, u, 120)[2][0]
    assert RD.check_sample(a, None, 120)[0] is a                              # a missing seed is handled by the rows themselves


def test_the_hold_list_is_checked_by_count_and_sha(tmp_path):
    p = tmp_path / "RL_HOLD_LOGS.txt"
    p.write_bytes(b"x\ny\n")
    assert RD.read_hold(str(p), 2) == {"x", "y"} and RD.read_hold("", 100) == set()
    with pytest.raises(SystemExit, match="hold_count"):
        RD.read_hold(str(p), 100)
    (tmp_path / "RL_HOLD_LOGS.sha256.txt").write_text(hashlib.sha256(b"x\ny\n").hexdigest() + "  RL_HOLD_LOGS.txt\n")
    assert RD.read_hold(str(p), 2) == {"x", "y"}
    p.write_bytes(b"x\nz\n")
    with pytest.raises(SystemExit, match="hold_sha"):
        RD.read_hold(str(p), 2)


# --------------------------------------------------------------------------- #
# RL-HOLD                                                                       #
# --------------------------------------------------------------------------- #
def test_hold_draw_is_the_first_100_by_sha256_of_the_name_and_order_free():
    logs = [f"2021.05.{i:02d}.00.00.00_veh-{i}_00001_00002" for i in range(1, 300)]
    a = HD.draw_hold(logs, 100)
    assert len(a) == 100 and len(set(a)) == 100
    assert a == HD.draw_hold(list(reversed(logs)) + logs[:10], 100)                  # order and duplicates do not matter
    want = sorted(logs, key=lambda s: hashlib.sha256(s.encode()).hexdigest())[:100]
    assert a == want
    first = next(n for n in (f"new{i}" for i in range(9999)) if hashlib.sha256(n.encode()).hexdigest() < hashlib.sha256(a[0].encode()).hexdigest())
    assert HD.draw_hold(logs + [first], 100) == [first] + a[:99]                     # a new name that hashes lowest enters first
    with pytest.raises(ValueError):
        HD.draw_hold(logs[:50], 100)


def test_hold_cli_writes_names_and_their_sha256_and_never_overwrites(tmp_path):
    pl = tmp_path / "pool_logs.txt"
    pl.write_text("\n".join(f"log{i:04d}" for i in range(400)) + "\n")
    assert HD.main(["--pool-logs", str(pl), "--out-dir", str(tmp_path / "h"), "--unit", "log"]) == 0
    names = (tmp_path / "h" / HD.NAMES).read_bytes()
    line = (tmp_path / "h" / HD.SHA).read_text().strip()
    assert line == f"{hashlib.sha256(names).hexdigest()}  {HD.NAMES}" and names.count(b"\n") == 100
    assert HD.main(["--pool-logs", str(pl), "--out-dir", str(tmp_path / "h"), "--unit", "log"]) == 12
    assert (tmp_path / "h" / HD.NAMES).read_bytes() == names
    pl2 = tmp_path / "pool.json"
    pl2.write_text(json.dumps([f"log{i:04d}" for i in range(400)]))
    assert HD.main(["--pool-logs", str(pl2), "--out-dir", str(tmp_path / "h2"), "--unit", "log"]) == 0
    assert (tmp_path / "h2" / HD.NAMES).read_bytes() == names


def _drive_logs(n_drives, per):
    return [f"2021.05.{d // 24 + 1:02d}.{d % 24:02d}.00.00_veh-{d % 7}_{i:05d}_{i + 1:05d}" for d in range(n_drives) for i in range(per(d))]


def test_hold_takes_whole_drives_and_shares_none_with_the_rest():
    """MM 2026-12-13: 100 single logs shared every one of their drives with the pool."""
    logs = _drive_logs(60, lambda d: 5 + d % 9)
    got = HD.draw_hold_drives(logs, 100)
    rest = set(logs) - set(got)
    held = {HD.drive_of(x) for x in got}
    assert len(got) >= 100 and not held & {HD.drive_of(x) for x in rest} and rest
    last = HD.drive_of(got[-1])
    assert sum(HD.drive_of(x) != last for x in got) < 100                             # it stops at the first drive that reaches n
    order = sorted({HD.drive_of(x) for x in logs}, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    assert held == set(order[:len(held)])                                             # the sha256 order of the drive names, nothing else
    assert got == HD.draw_hold_drives(list(reversed(logs)) + logs[:9], 100)
    single = HD.draw_hold(logs, 100)                                                  # control: the first rule does share drives
    assert {HD.drive_of(x) for x in single} & {HD.drive_of(x) for x in set(logs) - set(single)}


def test_hold_by_drive_refuses_odd_names_and_a_pool_it_would_empty():
    with pytest.raises(ValueError, match="not a log name"):
        HD.draw_hold_drives(["log0001"], 1)
    with pytest.raises(ValueError, match="no drive for the fit"):
        HD.draw_hold_drives(_drive_logs(3, lambda d: 5), 15)


def test_hold_cli_draws_by_drive_by_default(tmp_path, capsys):
    pl = tmp_path / "pool_logs.txt"
    pl.write_text("\n".join(_drive_logs(60, lambda d: 5 + d % 9)) + "\n")
    assert HD.main(["--pool-logs", str(pl), "--out-dir", str(tmp_path / "h")]) == 0
    names = (tmp_path / "h" / HD.NAMES).read_text().split()
    assert names == HD.draw_hold_drives(pl.read_text().split(), 100) and f"--expect-hold {len(names)}" in capsys.readouterr().out
    assert RD.read_hold(str(tmp_path / "h" / HD.NAMES), len(names)) == set(names)     # the reader takes exactly this file
