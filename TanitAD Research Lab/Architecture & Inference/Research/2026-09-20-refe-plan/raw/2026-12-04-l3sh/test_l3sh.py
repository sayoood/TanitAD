#!/usr/bin/env python3
"""Synthetic tests for the L3-SH adapter / fit / read (CPU).  Fake OOF arrays with known answers; no Level 2 number, no navtest file.

    python -B test_l3sh.py            (plain runner, no pytest needed)       --null-rate N : also measure the pipeline's PASS-CV rate on N pure-noise draws

Mutations that must turn a test RED are run INSIDE the tests (monkeypatch, assert the check fails under it): nested-fold leak, SAFE_ROWS including EP, trigger ignoring the outcome.
"""
from __future__ import annotations

import contextlib
import warnings
import json
import os
import sys
import tempfile
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l3sh_fit as FIT  # noqa: E402
import l3sh_lib as LIB  # noqa: E402
import l3sh_read as RD  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)       # exp overflow at |logit| 100 in the hand-value test is benign
EL = LIB.EL
C, CVM, D = LIB.l2_modules()
NB = 600                                   # bootstrap draws in tests (the real run uses 10,000)
RULE = {**CVM.REGISTERED_RULE, "n_boot": NB}


def synth(n_logs=30, n_tok=16, seed=0, plant=True):
    """Safe proposals (rows NC, DAC, TTC, DDC logits +5) and unsafe (-5); speed v drives arc / x8; EP logit and C are NOISE, so the Level 2 pick is a random safe proposal.
    plant=True: pdms = safe * (0.4 + 0.6 * v/10)  -> the max-progress safe proposal is better (the rule's planted signal).  plant=False: labels are iid noise."""
    g = np.random.default_rng(seed)
    logs = [f"2021.06.{i + 1:02d}.00.00.00_veh-35_{i:05d}_{i + 100:05d}" for i in range(n_logs)]
    log = np.repeat(np.array(logs), n_tok)
    n = len(log)
    fold = np.array([D.cv_folds(logs, 5)[lg] for lg in log])
    v = g.uniform(1, 10, (n, 64)).astype(np.float32)
    props8 = np.zeros((n, 64, 8, 3), np.float32)
    props8[..., 0] = v[..., None] * np.arange(1, 9, dtype=np.float32)
    props8[..., 1] = g.normal(0, 0.1, (n, 64, 8))
    safe = g.random((n, 64)) < 0.5
    logits = g.normal(0, 1.0, (n, 64, 6)).astype(np.float32)
    for r in (0, 1, 3, 5):
        logits[..., r] = np.where(safe, 5.0, -5.0) + g.normal(0, 0.3, (n, 64))
    logits[..., 2] = g.normal(0, 1.5, (n, 64))
    sf = safe.astype(np.float64)
    if plant:
        pdms = sf * (0.4 + 0.6 * v / 10)
        vals = {"pdms": pdms, "nc": sf, "dac": sf, "ttc": sf, "ep": v / 10.0, "c": np.ones((n, 64))}
    else:
        vals = {"pdms": g.random((n, 64)), "nc": g.random((n, 64)), "dac": (g.random((n, 64)) < .5) * 1.0, "ttc": (g.random((n, 64)) < .5) * 1.0, "ep": g.random((n, 64)), "c": (g.random((n, 64)) < .5) * 1.0}
    tok = np.array([f"{i:06x}" for i in range(n)])
    return LIB.make_inputs(tok, log, fold, logits, props8, vals, {"synthetic": True})


# ---------------------------------------------------------------------------------------------------------------------------- tests
def test_ctrl_code():
    assert LIB.ctrl_code()["pass"]


def test_safeq_hook_hand_value_and_bitwise():
    lg = np.zeros((1, 2, 6), np.float32)
    lg[0, 0] = [0, 0, 99, 0, 99, 0]            # EP / C rows must NOT enter: q = 0.5^4
    lg[0, 1] = [100, 100, -100, 100, 100, 100]  # EP row -100 must NOT enter
    q = LIB.q_from_logits(lg)
    assert abs(float(q[0, 0]) - 0.0625) < 1e-7 and float(q[0, 1]) > 0.999
    x = synth(5, 4).logits
    assert np.array_equal(LIB.q_from_logits(x), EL.safe_q(x))
    with _patch(EL, "SAFE_ROWS", (0, 1, 2, 3)):                    # MUTATION: EP row in the safe set -> the hand value breaks (the test would go RED)
        assert abs(float(LIB.q_from_logits(lg)[0, 0]) - 0.0625) > 0.01
    assert abs(float(LIB.q_from_logits(lg)[0, 0]) - 0.0625) < 1e-7


def test_identity_tau_inf_and_above_one():
    inp = synth(10, 8)
    for s in EL.SURROGATES:
        for t in (np.inf, 1.5):
            assert np.array_equal(EL.select(inp.logits, inp.props8, inp.pick, s, t), inp.pick)
    assert (EL.select(inp.logits, inp.props8, inp.pick, "arc", 0.5) != inp.pick).mean() > 0.2      # known contrary: a permissive tau does move the pick


def test_candidates_order():
    c = candidates = LIB.candidates()
    assert len(c) == 37 and c[0] == ("identity", None)
    for si, s in enumerate(EL.SURROGATES):
        block = c[1 + 12 * si: 13 + 12 * si]
        assert all(b[0] == s for b in block) and [b[1] for b in block] == sorted(EL.TAU_GRID, reverse=True)


def test_planted_signal_passes_with_all_controls():
    inp = synth(40, 16, seed=1, plant=True)
    rep = LIB.run_fit(inp, RULE)
    assert rep["outcome"] == "PASS-CV", rep["outcome"]
    assert rep["chosen"]["surrogate"] in ("arc", "x8")
    assert rep["nested"]["gain"]["lo"] > 0 and rep["nested"]["guard_ok"]
    c = rep["controls"]
    assert c["CTRL-ID"] and c["CTRL-KNOWN"] and c["CTRL-SAFEQ"] and c["CTRL-RED"] and c["CTRL-SHUF"] and c["CTRL-CODE"], c
    assert c["CTRL-SHUF_outcome"] != "PASS-CV"
    fz = LIB.frozen_params(rep, "x")
    assert fz["fit_outcome"] == "PASS-CV"


def test_noise_labels_do_not_pass():
    inp = synth(40, 16, seed=2, plant=False)
    rep = LIB.run_fit(inp, RULE, with_controls=False)
    assert rep["outcome"] != "PASS-CV", rep["outcome"]
    try:
        LIB.frozen_params(rep, "x")
        raise AssertionError("frozen_params must refuse a non-PASS fit")
    except ValueError:
        pass


def _isolation_gain(leak: bool):
    """Signal planted ONLY on fold-0 tokens, noise elsewhere.  Honest nested: fold 0 is judged by a candidate chosen WITHOUT fold 0 -> no gain.  Leaky nested (mask ignored): gain appears."""
    a = synth(30, 16, seed=3, plant=True)
    m = a.fold == 0
    flat = {k: np.broadcast_to(a.vals[k][:, :1], a.vals[k].shape) for k in a.vals}        # outside fold 0 every proposal of a token has the SAME label: no pick can matter there
    vals = {k: np.where(m[:, None], a.vals[k], flat[k]) for k in a.vals}
    inp = LIB.make_inputs(a.token, a.log, a.fold, a.logits, a.props8, vals)
    cands = LIB.candidates()
    picks = LIB.candidate_picks(inp, cands)
    orig = LIB._decide
    if leak:
        LIB._decide = lambda CVM_, inp_, picks_, steps_, rule_, mask=None: orig(CVM_, inp_, picks_, steps_, rule_, None)
    try:
        nest = LIB.nested_check(inp, cands, picks, RULE)
    finally:
        LIB._decide = orig
    return nest["gain"]["point"], nest["per_fold_choice"]


def test_nested_isolation_and_leak_mutation():
    honest, ch = _isolation_gain(False)
    leaky, _ = _isolation_gain(True)
    # fold 0 chosen without fold 0 (noise only): its pick may be identity or a noise candidate; the 4 signal-free folds are judged by candidates chosen WITH the signal fold
    assert leaky > honest + 1.0, (honest, leaky)            # the mutation (mask ignored) is visible: the isolation check turns RED under it
    assert ch[0]["eligible_n"] >= 0


def test_fit_is_deterministic():
    inp = synth(20, 10, seed=4)
    a, b = LIB.run_fit(inp, RULE, with_controls=False), LIB.run_fit(inp, RULE, with_controls=False)
    assert json.dumps(a, default=float) == json.dumps(b, default=float)


def test_boot_estimator_equals_p5c():
    v = np.random.default_rng(0).normal(0.2, 1, 400)
    lg = [f"l{i % 17}" for i in range(400)]
    assert EL.Boot(lg, n_boot=500).ci(v) == CVM.P5C.Boot(lg, n_boot=500, seed=EL.SEED).ci(v)


def _fake_navtest(seed=5, plant=True, n_logs=24, n_tok=12):
    a = synth(n_logs, n_tok, seed=seed, plant=plant)
    n = len(a.token)
    rows = []
    for i in range(n):
        tr = {k: a.vals[k][i].tolist() for k in ("pdms", "nc", "dac", "ttc", "ep", "c")}
        tr["ddc"] = np.ones(64).tolist()
        rows.append({"token": a.token[i], "log": a.log[i], "pick": int(a.pick[i]), "tr": tr})
    g = np.random.default_rng(seed + 100)
    l1 = (a.logits + g.normal(0, 0.05, a.logits.shape)).astype(np.float32)            # "L2_s1": a second scorer, near-identical
    return rows, a, l1, D.select(l1)


def test_read_core_planted_and_tau_inf_identity():
    rows, a, l1, k1 = _fake_navtest()
    expect = float(np.mean([r["tr"]["pdms"][r["pick"]] for r in rows]) * 100)
    fz = {"surrogate": "arc", "tau": 0.9}
    rep = RD.read_core(rows, a.props8, a.logits, a.pick, l1, k1, fz, n_boot=NB, c1_expect=expect)
    assert rep["controls"]["CTRL-TAB"] and rep["controls"]["CTRL-ID"] and rep["controls"]["CTRL-RED"], rep["controls"]
    assert rep["outcome"] == "ADOPT-PENDING-SEAM", (rep["outcome"], rep["bars"])
    # CTRL known value: tau = +inf reproduces the L2 pick bit for bit -> delta exactly 0, CI [0, 0], switch 0
    z = RD.read_core(rows, a.props8, a.logits, a.pick, l1, k1, {"surrogate": "arc", "tau": np.inf}, n_boot=NB, c1_expect=expect)
    assert z["picks"] == a.pick.tolist() and z["M5"]["switch_rate_vs_L2s0"] == 0.0
    assert all(z["M1_vs_L2s0_x100"][k] == 0.0 for k in ("point", "lo", "hi"))
    assert z["outcome"] == "INVALID" and not z["controls"]["CTRL-RED"]       # tau = +inf is not a rule: the surrogate cannot reach the pick, so CTRL-RED (correctly) fails
    # deliberate regression: q from another token's logits (misjoined scorer) must NOT adopt
    perm = np.roll(np.arange(len(rows)), 7)
    bad = RD.read_core(rows, a.props8, a.logits[perm], a.pick[perm], l1, k1, fz, n_boot=NB, c1_expect=expect)
    assert bad["outcome"] != "ADOPT-PENDING-SEAM"


def test_read_core_noise_is_not_adopted_and_bad_tab_is_invalid():
    rows, a, l1, k1 = _fake_navtest(seed=6, plant=False)
    expect = float(np.mean([r["tr"]["pdms"][r["pick"]] for r in rows]) * 100)
    rep = RD.read_core(rows, a.props8, a.logits, a.pick, l1, k1, {"surrogate": "arc", "tau": 0.9}, n_boot=NB, c1_expect=expect)
    assert rep["outcome"] != "ADOPT-PENDING-SEAM"
    inv = RD.read_core(rows, a.props8, a.logits, a.pick, l1, k1, {"surrogate": "arc", "tau": 0.9}, n_boot=NB, c1_expect=expect + 1.0)      # CTRL-TAB wrong -> INVALID
    assert inv["outcome"] == "INVALID"


def test_trigger_refuses_everything_but_valid_adopt():
    d = tempfile.mkdtemp(prefix="l3sh_t_")
    try:
        for out, stamp, want in (("ADOPT", "VALID", True), ("ADOPT (note)", "VALID (no navtest read)", True), ("ADOPT", "REHEARSAL", False), ("SEPARATED-SMALL", "VALID", False),
                                 ("NULL-CV", "VALID (no navtest read)", False), ("INVALID", "VALID", False), ("ADOPT-PENDING-SEAM", "VALID", False)):
            p = os.path.join(d, "r.json")
            json.dump({"outcome": out, "run_stamp": stamp}, open(p, "w"))
            assert FIT.trigger(p)["pass"] is want, (out, stamp)
        # the CLI refuses with rc 2 before touching any array
        json.dump({"outcome": "NULL", "run_stamp": "VALID"}, open(p, "w"))
        assert FIT.main(["--index", "x", "--oof-dir", "x", "--step", "500", "--cv-select", "x", "--l2-read", p, "--out-dir", d]) == 2
        # MUTATION: a trigger that ignores the outcome would accept it
        with _patch(FIT, "trigger", lambda q: {"pass": True, "outcome": "NULL", "run_stamp": "VALID"}):
            try:
                rc = FIT.main(["--index", "x", "--oof-dir", "x", "--step", "500", "--cv-select", "x", "--l2-read", p, "--out-dir", d])
            except Exception:      # noqa: BLE001  (it got past the trigger and failed on the fake index: the refusal is GONE, i.e. the test would be RED)
                rc = "past-trigger"
            assert rc != 2
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


def test_loader_on_synthetic_level2_pool():
    sys.path.insert(0, os.path.join(LIB.L2_BUILD, "tests"))
    import synth as S
    d = tempfile.mkdtemp(prefix="l3sh_pool_")
    try:
        from pathlib import Path
        idx = S.make_pool_index(Path(d), n_logs=10, n_tok=6)
        pool = C.Pool(str(idx))
        g = np.random.default_rng(0)
        oof_dir = os.path.join(d, "oof")
        os.makedirs(oof_dir)
        L = g.normal(0, 1.5, (pool.n, 64, 6)).astype(np.float32)
        np.save(os.path.join(oof_dir, "oof_s0_step00500.npy"), L)
        np.save(os.path.join(oof_dir, "oof_s0_step00250.npy"), L)
        json.dump({"tokens_sha256": C.sha256_bytes("\n".join(pool.token.tolist()).encode()), "n": pool.n}, open(os.path.join(oof_dir, "oof_meta.json"), "w"))
        inp = LIB.load_level2(str(idx), oof_dir, "s0", 500)
        assert inp.token.tolist() == pool.token.tolist() and np.array_equal(inp.logits, L) and np.array_equal(inp.pick, D.select(L))
        assert np.array_equal(inp.vals["pdms"], pool.lab["tr_pdms"].astype(np.float64)) and inp.props8.shape == (pool.n, 64, 8, 3)
        assert np.array_equal(inp.fold, pool.fold)
        # cv_select gate: wrong chosen step / not eligible / step 0 -> REFUSED
        sel = os.path.join(d, "cv.json")
        for chosen, elig, ask in ((250, [250], 500), (500, [250], 500), (0, [], 500)):
            json.dump({"chosen_step": chosen, "eligible_steps": elig}, open(sel, "w"))
            try:
                LIB.load_level2(str(idx), oof_dir, "s0", ask, sel)
                raise AssertionError("must refuse")
            except SystemExit:
                pass
        json.dump({"chosen_step": 500, "eligible_steps": [500]}, open(sel, "w"))
        assert LIB.load_level2(str(idx), oof_dir, "s0", 500, sel).meta["cv_select_sha256"]
        # an OOF written for another token order -> REFUSED
        json.dump({"tokens_sha256": "0" * 64, "n": pool.n}, open(os.path.join(oof_dir, "oof_meta.json"), "w"))
        try:
            LIB.load_level2(str(idx), oof_dir, "s0", 500)
            raise AssertionError("must refuse")
        except SystemExit:
            pass
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


@contextlib.contextmanager
def _patch(obj, name, val):
    old = getattr(obj, name)
    setattr(obj, name, val)
    try:
        yield
    finally:
        setattr(obj, name, old)


def null_rate(n_runs):
    k = 0
    for s in range(n_runs):
        r = LIB.run_fit(synth(30, 12, seed=1000 + s, plant=False), {**CVM.REGISTERED_RULE, "n_boot": 300}, with_controls=False)
        k += r["outcome"] == "PASS-CV"
    return k, n_runs


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    bad = 0
    for n, f in tests:
        try:
            f()
            print("PASS", n)
        except Exception:      # noqa: BLE001
            bad += 1
            print("FAIL", n)
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} PASS")
    if "--null-rate" in sys.argv:
        n = int(sys.argv[sys.argv.index("--null-rate") + 1])
        print("NULL_RATE (synthetic pure-noise labels, PASS-CV / runs):", null_rate(n))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
