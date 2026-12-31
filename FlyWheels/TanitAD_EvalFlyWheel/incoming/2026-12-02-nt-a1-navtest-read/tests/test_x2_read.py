"""Tests for x2_read.py (G4) on SYNTHETIC per-token CSVs.  Every verdict row of PREREG_NT_DECIDE sec. 4.1 (+ R2 DATA NOT SHOWN, R4 band) is a
known-value case; K6 (self-pair 0.0 / [0,0], shuffled pairing widens) is asserted on the reader's own output; a MUTATION of the separation test must
flip the DATA-NOT-SHOWN case (the assertion goes RED against the mutant).  Needs PYTHONPATH = <tree>/stack;<tree>;<this package>/code  (see the runbook).
Synthetic data only: nothing here is a measurement of any model."""
import gzip
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

CODE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import x2_read as X  # noqa: E402

N_LOG, PER_LOG = 16, 20


def _log(i, drive=None):
    d = i if drive is None else drive
    return f"2021.05.{10 + d:02d}.10.00.00_veh-35_{i:05d}_{i + 1:05d}"


def _toks(n_log=N_LOG, per=PER_LOG, drives=None):
    out = []
    for i in range(n_log):
        for j in range(per):
            out.append((f"t{i:02d}_{j:02d}", _log(i, None if drives is None else i % drives)))
    return out


def _write_inputs(path, toks):
    doc = {"tokens": {t: {"log_name": lg, "map_name": "sg-one-north",
                          "ego_statuses": [{"ego_velocity": [5.0, 0.0], "driving_command": ([1, 0, 0, 0] if k % 4 == 0 else [0, 1, 0, 0])}],
                          "human_future_poses": [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], "cv_poses": [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]}
                     for k, (t, lg) in enumerate(toks)}}
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(doc, f)


def _write_csv(path, toks, pdms01, extra_rows=True):
    """NC = DAC = 1 and TTC = EP = C = x  =>  PDMS = x (the recompute identity holds)."""
    rows = [{"token": t, "valid": True, "no_at_fault_collisions": 1.0, "drivable_area_compliance": 1.0, "ego_progress": float(v),
             "time_to_collision_within_bound": float(v), "comfort": float(v), "driving_direction_compliance": 1.0, "score": float(v)}
            for (t, _), v in zip(toks, pdms01)]
    df = pd.DataFrame(rows)
    if extra_rows:
        avg = {k: (df[k].mean() if k not in ("token", "valid") else x) for k, x in (("token", "average"), ("valid", True))} | {
            c: df[c].mean() for c in df.columns if c not in ("token", "valid")}
        df = pd.concat([df, pd.DataFrame([avg])], ignore_index=True)
    df.to_csv(path, index=False)
    return path


def _base(toks, seed=0):
    u = np.random.default_rng(seed).uniform(-0.12, 0.12, len(toks))
    return 0.75 + u


def _arm(toks, target, seed, cluster_off=None, noise=0.01):
    """PDMS in [0,1] with mean EXACTLY ``target`` (x100): a shared per-token base + this arm's noise (+ optional per-log offset)."""
    v = _base(toks) + np.random.default_rng(seed).normal(0, noise, len(toks))
    if cluster_off is not None:
        logs = sorted({lg for _, lg in toks})
        v = v + np.array([cluster_off[logs.index(lg)] for _, lg in toks])
    return v + (target / 100.0 - v.mean())


class World:
    """One synthetic navtest: inputs + CSV writer; ``spec()`` builds the reader's spec."""
    def __init__(self, tmp, toks=None):
        self.tmp, self.toks = str(tmp), toks or _toks()
        self.inputs = os.path.join(self.tmp, "inputs.json.gz")
        _write_inputs(self.inputs, self.toks)
        self.n = 0

    def csv(self, name, vals):
        return _write_csv(os.path.join(self.tmp, name + ".csv"), self.toks, vals)

    def spec(self, p_a1, p_a0, plateau=True, delta_noise=0.01, a0_cluster_off=None, a1_gap=0.1, sel=None, **extra):
        a1 = {"s0": self.csv("a1s0", _arm(self.toks, p_a1 + a1_gap, 11, noise=delta_noise)),
              "s1": self.csv("a1s1", _arm(self.toks, p_a1 - a1_gap, 12, noise=delta_noise))}
        a0 = {"s0": self.csv("a0s0", _arm(self.toks, p_a0 + a1_gap, 21, a0_cluster_off, noise=delta_noise)),
              "s1": self.csv("a0s1", _arm(self.toks, p_a0 - a1_gap, 22, a0_cluster_off, noise=delta_noise))}
        sel = sel or {"chosen_step": 12478, "F_inf": 0.2, "plateau_holds": plateau, "plateau_gap": 0.1, "plateau_threshold": 1.0}
        return {"inputs": self.inputs, "a1": a1, "a0": a0, "selection": sel, "expect_n": len(self.toks), "require_counts": False, **extra}


@pytest.fixture(scope="module")
def tmpm(tmp_path_factory):
    return tmp_path_factory.mktemp("x2")


def _w(tmpm, name, toks=None):
    d = tmpm / name
    d.mkdir()
    return World(d, toks)


# ---- known-value cases: one per verdict row -------------------------------------------------------------------------------------------
def test_data(tmpm):
    r = X.read_x2(_w(tmpm, "data").spec(87.0, 72.0))
    assert r["status"] == "OK" and r["verdict"] == "DATA" and not r["R2_DATA_NOT_SHOWN"] and not r["needs_A1r_replicate"]
    assert abs(r["P"] - 87.0) < 1e-3 and abs(r["A0_score"] - 72.0) < 1e-3
    assert r["paired_A1_minus_A0"]["separated_log_name_both_seeds"] and r["paired_A1_minus_A0"]["separated_nuplan_drive_both_seeds"]
    assert abs(r["D"] - (87.0 - 72.0) / (88.99 - 72.0)) < 1e-3 and abs(r["D_M"] - (87.0 - 72.0) / (84.46 - 72.0)) < 1e-3   # split reported beside
    for fam in ("NC", "DAC", "TTC", "EP", "C"):
        assert fam in r["sub_scores_x100"]
    assert r["controls"]["all_checked_pass"] and r["tier"].startswith("T1-family")


def _no_sep_spec(w):
    """A1 and A0 have the SAME mean (87.0) but opposite per-log offsets: the paired interval straddles 0."""
    off = [(-1) ** i * 0.03 for i in range(N_LOG)]
    return w.spec(87.0, 87.0, a0_cluster_off=off, delta_noise=0.02)


def _assert_data_not_shown(r):
    assert r["verdict"] == "DATA NOT SHOWN" and r["R2_DATA_NOT_SHOWN"] is True
    assert r["verdict_41"] == "DATA NOT SHOWN" and r["rules_raw"]["verdict"].startswith("UNSPECIFIED")
    assert not (r["paired_A1_minus_A0"]["separated_log_name_both_seeds"] and r["paired_A1_minus_A0"]["separated_nuplan_drive_both_seeds"])
    assert "D" in r and "D_M" in r and r["status"] == "OK"      # sec. 4.2 split reported beside; not relabelled BOTH or SENSORS/BACKBONE


def test_data_not_shown_r2(tmpm):
    _assert_data_not_shown(X.read_x2(_no_sep_spec(_w(tmpm, "dns"))))


def test_separation_must_hold_at_each_inference_seed(tmpm):
    """s0 separated, s1 not (A1_s1 == A0_s1 + noise): the conjunction over inference seeds fails -> DATA NOT SHOWN, not DATA."""
    w = _w(tmpm, "oneseed")
    spec = w.spec(87.0, 72.0)
    spec["a0"]["s1"] = w.csv("a0s1b", _arm(w.toks, 86.9, 22, noise=0.01))
    spec["a1"]["s1"] = w.csv("a1s1b", _arm(w.toks, 86.9, 12, [(-1) ** i * 0.03 for i in range(N_LOG)], noise=0.02))
    r = X.read_x2(spec)
    assert r["paired_A1_minus_A0"]["per_inference_seed"]["s0"]["separated_above_0"] is True
    assert r["paired_A1_minus_A0"]["per_inference_seed"]["s1"]["separated_above_0"] is False
    assert r["verdict_41"] == "DATA NOT SHOWN"


def test_drive_level_cannot_rule_is_not_separated(tmpm):
    """16 logs on 4 drives: the log level can rule, the drive level (< 8 drives) CANNOT-RULE -> not separated -> DATA NOT SHOWN."""
    w = _w(tmpm, "drv", _toks(drives=4))
    r = X.read_x2(w.spec(87.0, 72.0))
    pr = r["paired_A1_minus_A0"]["per_inference_seed"]["s0"]
    assert pr["log_name"]["above_0"] is True and pr["nuplan_drive"].get("status") == "CANNOT-RULE" and pr["nuplan_drive"]["above_0"] is False
    assert r["verdict_41"] == "DATA NOT SHOWN"


def test_sensors_backbone(tmpm):
    r = X.read_x2(_w(tmpm, "sens").spec(72.0, 65.0, plateau=True))
    assert r["verdict"] == "SENSORS/BACKBONE" and not r["needs_A1r_replicate"]


def test_both(tmpm):
    r = X.read_x2(_w(tmpm, "both").spec(80.0, 70.0, plateau=True))
    assert r["verdict"] == "BOTH" and 0.5 <= r["D_M"] < 0.8 + 0.2


def test_undertrained(tmpm):
    r = X.read_x2(_w(tmpm, "under").spec(80.0, 70.0, plateau=False))
    assert r["verdict"] == "UNDERTRAINED"


@pytest.mark.parametrize("p,inband", [(85.0, True), (85.5, True), (83.5, True), (85.6, False), (76.0, True), (74.0, True), (76.1, False)])
def test_boundary_band_a1r_pending(tmpm, p, inband):
    """sec. 4.3: |P - 84.5| <= 1.0 or |P - 75.0| <= 1.0 (inclusive) with no A1r -> 'BAND: A1r pending', the provisional row kept beside."""
    r = X.read_x2(_w(tmpm, f"band{p}").spec(p, 60.0, plateau=True))
    if inband:
        assert r["verdict"] == "BAND: A1r pending" and r["needs_A1r_replicate"] is True and r["provisional_if_band"] is not None
    else:
        assert r["verdict"] != "BAND: A1r pending" and r["needs_A1r_replicate"] is False


def test_a1r_supplied_removes_band(tmpm):
    w = _w(tmpm, "a1r")
    spec = w.spec(85.0, 60.0)
    spec["a1r"] = {"s0": w.csv("rs0", _arm(w.toks, 87.1, 31)), "s1": w.csv("rs1", _arm(w.toks, 86.9, 32))}
    spec["selection_a1r"] = {"chosen_step": 9359, "F_inf": 0.2, "plateau_holds": True}
    r = X.read_x2(spec)
    assert abs(r["P"] - 86.0) < 1e-3 and r["verdict"] == "DATA" and r["needs_A1r_replicate"] is False


# ---- controls ---------------------------------------------------------------------------------------------------------------------------
def test_k6_self_pair_exactly_zero_and_shuffle_widens(tmpm):
    r = X.read_x2(_w(tmpm, "k6").spec(87.0, 72.0))
    c = r["controls"]["checked"]
    assert c["K6_self_pair_zero"]["pass"] and c["K6_self_pair_zero"]["delta_x100"] == 0.0 and c["K6_self_pair_zero"]["log_ci"] == [0.0, 0.0]
    assert c["K6_shuffled_pairing_widens"]["pass"] and c["K6_shuffled_pairing_widens"]["log_ci"][0] < 0.0 < c["K6_shuffled_pairing_widens"]["log_ci"][1]
    nc = r["controls"]["not_checked_by_this_reader"]
    for k in ("K1_train_eq_inference_feed", "K7_trunk_trained", "K8_launch_gate", "K0_row_bit_identity"):
        assert k in nc and nc[k]


def test_sample_controls_k0_k5(tmpm):
    """K0 (A0 sample 76.36 / 75.68), K5 (blind < STOP 67.57; wrong_token lowers the turn cell): read, and a failing one STOPS the verdict."""
    w = _w(tmpm, "smp", _toks(n_log=10, per=20))
    sin = os.path.join(str(tmpm / "smp"), "sample_inputs.json.gz")
    _write_inputs(sin, w.toks)
    turn = np.array([k % 4 == 0 for k in range(len(w.toks))])
    chosen = _arm(w.toks, 80.0, 41)
    wrong = chosen - np.where(turn, 0.2, 0.0)                    # the mutation hurts the turn cell
    ok = {"inputs": sin, "a0_s0": w.csv("sa0s0", _arm(w.toks, 76.36, 42)), "a0_s1": w.csv("sa0s1", _arm(w.toks, 75.68, 43)),
          "blind": w.csv("sblind", _arm(w.toks, 60.0, 44)), "chosen_s0": w.csv("schosen", chosen), "wrongtoken": w.csv("swrong", wrong)}
    spec = w.spec(87.0, 72.0, sample=ok)
    spec["selection"] = {"chosen_step": 12478, "F_inf": 0.2, "plateau_holds": True}
    # the main read needs >= 8 logs: n_log 10 is enough; tokens differ from N_LOG default so expect_n follows w.toks
    r = X.read_x2(spec)
    c = r["controls"]["checked"]
    for k in ("K0_A0_sample_reads_76.36_75.68", "K5_blind_below_STOP", "K5_wrong_token_lowers_turn_cell"):
        assert c[k]["pass"], (k, c[k])
    bad = dict(ok, blind=w.csv("sblind2", _arm(w.toks, 70.0, 44)))      # blind NOT below STOP -> the control fails -> no verdict
    r2 = X.read_x2(dict(spec, sample=bad))
    assert r2["status"] == "STOPPED_CONTROL_FAILED" and r2["verdict"] is None and "K5_blind_below_STOP" in r2["failed_controls"]


def test_refe_constants_checked(tmpm):
    w = _w(tmpm, "refe")
    spec = w.spec(87.0, 72.0, refe_p2={"s0": w.csv("p2s0", _arm(w.toks, 88.82, 51)), "s1": w.csv("p2s1", _arm(w.toks, 89.15, 52))},
                  refe_method=w.csv("rm", _arm(w.toks, 84.46, 53)))
    r = X.read_x2(spec)
    c = r["controls"]["checked"]
    assert c["REFe_P2_reads_88.99"]["pass"] and c["REFe_method_reads_84.46"]["pass"] and r["D_share_ci_beside"]["D"]["lo"] - 0.05 <= r["D"] <= r["D_share_ci_beside"]["D"]["hi"] + 0.05


# ---- refusals ---------------------------------------------------------------------------------------------------------------------------
def test_refuses_duplicate_missing_mismatch_and_few_clusters(tmpm):
    w = _w(tmpm, "ref")
    spec = w.spec(87.0, 72.0)
    df = pd.read_csv(spec["a1"]["s0"])
    pd.concat([df, df.iloc[[0]]]).to_csv(spec["a1"]["s0"], index=False)
    with pytest.raises(X.ReadRefusal, match="duplicate"):
        X.read_x2(spec)
    spec = w.spec(87.0, 72.0)
    df = pd.read_csv(spec["a0"]["s1"])
    df.iloc[3:].to_csv(spec["a0"]["s1"], index=False)       # 3 tokens missing
    with pytest.raises(X.ReadRefusal, match="missing"):
        X.read_x2(spec)
    spec = w.spec(87.0, 72.0)
    df = pd.read_csv(spec["a0"]["s0"])
    df.loc[0, "token"] = "zzz_not_in_inputs"
    df.to_csv(spec["a0"]["s0"], index=False)                # a different token set between arms
    with pytest.raises(X.ReadRefusal, match="token set differs"):
        X.read_x2(spec)
    few = _w(tmpm, "few", _toks(n_log=7))
    with pytest.raises(X.ReadRefusal, match="< 8"):
        X.read_x2(few.spec(87.0, 72.0))
    spec = w.spec(87.0, 72.0)
    spec["expect_n"] = 12146
    with pytest.raises(X.ReadRefusal, match="expected 12146"):
        X.read_x2(spec)


def test_refuses_failed_count_guard_and_invalid_rows(tmpm):
    w = _w(tmpm, "guard")
    spec = w.spec(87.0, 72.0)
    json.dump({"status": "FAIL", "log_failed": 0}, open(spec["a1"]["s0"][:-4] + ".counts.json", "w"))
    with pytest.raises(X.ReadRefusal, match="count guard"):
        X.read_x2(spec)
    spec = w.spec(87.0, 72.0)
    spec["require_counts"] = True
    os.remove(spec["a1"]["s0"][:-4] + ".counts.json")
    with pytest.raises(X.ReadRefusal, match="no counts.json"):
        X.read_x2(spec)
    spec["require_counts"] = False
    df = pd.read_csv(spec["a0"]["s0"])
    df.loc[5, "valid"] = False
    df.to_csv(spec["a0"]["s0"], index=False)
    with pytest.raises(X.ReadRefusal, match="invalid rows"):
        X.read_x2(spec)


def test_missing_selection_refused(tmpm):
    w = _w(tmpm, "nosel")
    spec = w.spec(87.0, 72.0)
    spec["selection"] = None
    with pytest.raises(X.ReadRefusal, match="no selection"):
        X.read_x2(spec)


# ---- selection from the sample CSVs -----------------------------------------------------------------------------------------------------
def test_select_from_sample_and_tie_goes_earlier(tmpm):
    w = _w(tmpm, "sel", _toks(n_log=10, per=10))
    root = str(tmpm / "sel" / "sample")
    vals = {1560: (70.0, 70.4), 3120: (74.0, 74.2), 6239: (78.4, 78.4), 9359: (79.0, 79.2), 12478: (79.0, 79.2)}      # 9,359 and 12,478 tie
    for step, (a, b) in vals.items():
        for arm, tgt in (("R8_LEGAL", a), ("R8_LEGAL_s1", b)):
            lbl = f"r8sel_ema{step}_{arm}"
            os.makedirs(os.path.join(root, "scores", lbl))
            _write_csv(os.path.join(root, "scores", lbl, lbl + ".csv"), w.toks, _arm(w.toks, tgt, step))
    res = X.select_from_sample(root, expect_n=len(w.toks), require_counts=False)
    assert res["chosen_step"] == 9359 and res["plateau_holds"] is True      # tie -> earlier; 79.1 - 78.4 = 0.7 <= max(2 F_inf, 1.0)
    assert abs(res["F_inf"] - np.mean([abs(a - b) for a, b in vals.values()])) < 1e-3


# ---- the mutation: neutralise the separation test; the DATA-NOT-SHOWN case must flip and the assertion must go RED ----------------------------
def test_mutation_of_the_separation_test_goes_red(tmpm):
    src = open(os.path.join(CODE, "x2_read.py"), encoding="utf-8").read()
    old_log, old_drv = '"above_0": bool(iv["lo"] > 0)}', '"above_0": bool(dr["lo"] > 0)}'
    assert src.count(old_log) == 1 and src.count(old_drv) == 1, "the separation lines moved: update the mutation"
    mut = src.replace(old_log, '"above_0": True}').replace(old_drv, '"above_0": True}')
    mp = str(tmpm / "x2_read_mutant.py")
    open(mp, "w", encoding="utf-8").write(mut)
    spec_mod = importlib.util.spec_from_file_location("x2_read_mutant", mp)
    M = importlib.util.module_from_spec(spec_mod)
    sys.modules["x2_read_mutant"] = M
    spec_mod.loader.exec_module(M)
    w = _w(tmpm, "mut")
    spec = _no_sep_spec(w)
    r_ok = X.read_x2(spec)
    _assert_data_not_shown(r_ok)                                    # the real reader: DATA NOT SHOWN
    # the mutant's separated flag is stuck True -> P >= L_D reads DATA: the very assertion that passes above now FAILS
    r_mut = M.read_x2(dict(spec, bars8_path=X._B.__path__x2__, ci_path=os.path.join(X._repo_root(), X.REL_CI)))   # the mutant sits in tmp: give it the pins
    assert r_mut["verdict"] == "DATA"
    with pytest.raises(AssertionError):
        _assert_data_not_shown(r_mut)
