"""SSPOOL launch-gate profiles (ssp_gate.py) against the REAL trainer entry (ssp_train.main, in-process, tiny synthetic C1 + synthetic union / real pools).  Every flag has a G-DVB entry; every deliberate-
regression arm must turn the check that owns it RED; the unmodified trainer must pass every check on every profile.  CPU, tiny.  The gate's subprocess hop (`_run_trainer`) is replaced by an in-process call
so the tiny model reaches it; everything else (argv derivation, the checks, run_checks) is the production code."""
import contextlib
import dataclasses
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pytest
import torch

import gate_checks as GC
import l2_common as C
import l2_gate as L2G
import l2_train as L2
import ssp_common as S
import ssp_gate as G
import ssp_synth
import ssp_testkit as TK
import ssp_train as T


@pytest.fixture(autouse=True)
def _tf32():
    before = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = True, False
    yield
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = before


@pytest.fixture()
def env(tmp_path, monkeypatch):
    model = TK.patch_trainer(monkeypatch)
    union, real = ssp_synth.make_union_index(tmp_path / "pool")
    calib = tmp_path / "calib.json"
    calib.write_text(json.dumps({"logs": {}}), encoding="utf-8")
    for idx in (union,):                                                         # the pod index names frame files that exist (G-PODIDX)
        for r in S.read_index(idx):
            for f in r["frames"].split("|"):
                Path(f).parent.mkdir(parents=True, exist_ok=True)
                Path(f).touch()
    monkeypatch.delenv(GC.ARM_ENV, raising=False)

    def inproc(argv, arm):
        old = os.environ.get(GC.ARM_ENV)
        if arm:
            os.environ[GC.ARM_ENV] = arm
        else:
            os.environ.pop(GC.ARM_ENV, None)
        buf, rc = io.StringIO(), 0
        try:
            with contextlib.redirect_stdout(buf):
                try:
                    rc = T.main(list(argv))
                except SystemExit as e:
                    rc = 1
                    buf.write(f"\nSYSTEMEXIT {e}\n")
        finally:
            if old is None:
                os.environ.pop(GC.ARM_ENV, None)
            else:
                os.environ[GC.ARM_ENV] = old
        return SimpleNamespace(returncode=rc, stdout=buf.getvalue(), stderr="")
    monkeypatch.setattr(G, "_run_trainer", inproc)
    return {"model": model, "union": union, "real": real, "tmp": tmp_path, "calib": calib}


def argv_for(env, name, out, index=None, **over):
    """The profile's own argv (pins included), data paths = the synthetic ones."""
    prof = G.profiles()[name]
    a = {f: v for f, v in prof["required_flags"].items() if v is not None}
    a.update({"--index": str(index or (env["union"] if prof["ssp_pool"] == "union" else env["real"])), "--ckpt": "dummy.pt", "--calib-table": str(env["calib"]), "--out": str(out), "--io-threads": "1",
              "--state-every": "250", "--unit-steps": "250"})
    a.update(over)
    return [x for kv in a.items() for x in kv]


# ----------------------------------------------------------------------------------------------------------------------------------------------- profiles, flags, refusals
def test_profiles_and_parser_coverage():
    P = G.profiles()
    assert set(P) == {"refe_ss_s0red", "refe_ss_s1", "refe_l2p_s0red", "refe_l2p_s1"}
    dests = {x.dest for x in T.build_train_parser()._actions if x.dest != "help"}
    assert dests == set(G.DVB)                                                   # every parser dest has a G-DVB entry and every entry names a real flag
    assert {f.name for f in dataclasses.fields(T.SSConfig)} == dests
    assert {"pool", "state_every", "unit_steps", "smoke_unit"} <= set(G.DVB)
    assert G.DVB["smoke_unit"] == "control" and "--smoke-unit" in G.CONTROL_FLAGS
    for n, p in P.items():
        rf = p["required_flags"]
        assert rf["--ckpt-sha256"] == G.C1_SHA256 and rf["--device"] == "cuda" and rf["--pool"] == G.ARM_ARGV[n]["--pool"]
        assert (rf["--trunk-precision"], rf["--scorer-precision"], rf["--tf32"], rf["--calib"]) == ("fp32", "fp32", "on", "table")        # setting (b), pinned (card section 3)
        assert p["runner"] == "ssp" and p["ssp_rules"] and p["checks"] == G.CHECKS and "G-RESUME" in p["checks"] and "G-PODIDX" in p["checks"]
        assert rf["--state-every"] is None and rf["--unit-steps"] is None        # free but REQUIRED (and bound by the token)
    assert set(P).isdisjoint(L2G.profiles())                                     # Level 2's profiles are untouched


def test_registered_values_are_levels_two_unchanged():
    assert {k: G.REGISTERED[k] for k in L2G.REGISTERED} == L2G.REGISTERED
    R = G.REGISTERED
    assert (R["--steps"], R["--warmup"], R["--weight-decay"], R["--batch"], R["--gamma"], R["--save-steps"], R["--red-seed"]) == ("2000", "50", "0.01", "8", "2.0", "0,250,500,1000,2000", "20261127")


def test_refusals_exact_flag_set_and_pins(env):
    for name in G.profiles():
        prof = G.profiles()[name]
        argv = argv_for(env, name, env["tmp"] / f"fresh_{name}")
        assert G.refusals(prof, argv) == [], (name, G.refusals(prof, argv))
        assert any("does not register" in x for x in G.refusals(prof, argv + ["--smoke-steps", "5"]))
        assert any("does not register" in x for x in G.refusals(prof, argv + ["--smoke-unit", "5"]))
        assert any("is carried 2 times" in x for x in G.refusals(prof, argv + ["--steps", "10"]))
    prof = G.profiles()["refe_ss_s0red"]
    argv = argv_for(env, "refe_ss_s0red", env["tmp"] / "f1")
    assert any("PINS --pool" in x for x in G.refusals(prof, argv_for(env, "refe_ss_s0red", env["tmp"] / "f2", **{"--pool": "real"})))
    assert any("PINS --arms" in x for x in G.refusals(prof, argv_for(env, "refe_ss_s0red", env["tmp"] / "f3", **{"--arms": "s1"})))
    assert any("PINS setting (b)" in x for x in G.refusals(prof, argv_for(env, "refe_ss_s0red", env["tmp"] / "f4", **{"--tf32": "off"})))
    assert any("PINS setting (b)" in x for x in G.refusals(prof, argv_for(env, "refe_ss_s0red", env["tmp"] / "f5", **{"--trunk-precision": "bf16"})))
    assert any(">= 1" in x for x in G.refusals(prof, argv_for(env, "refe_ss_s0red", env["tmp"] / "f6", **{"--unit-steps": "0"})))
    assert any(">= 1" in x for x in G.refusals(prof, argv_for(env, "refe_ss_s0red", env["tmp"] / "f7", **{"--state-every": "0"})))
    used = env["tmp"] / "used"
    used.mkdir()
    (used / "x").write_text("x")
    assert any("not empty" in x for x in G.refusals(prof, argv_for(env, "refe_ss_s0red", used)))


def test_profile_name_for_argv(env):
    for name, spec in G.ARM_ARGV.items():
        assert G.profile_name_for_argv(argv_for(env, name, "o")) == name
    with pytest.raises(SystemExit):
        G.profile_name_for_argv(argv_for(env, "refe_ss_s0red", "o", **{"--arms": "red"}))       # arm red alone is no registered SSPOOL arm (Level 2 shares it with s0)
    with pytest.raises(SystemExit):
        G.profile_name_for_argv(argv_for(env, "refe_l2p_s0red", "o", **{"--seed": "1"}))


def test_the_real_launch_gate_accepts_the_profiles_after_the_hook(env):
    """launch_gate.profile_refusals (the REAL one, patched with launch_gate_ssp.diff) reports nothing on each profile's own argv: every required flag exists in the parser (no DECLARED, NOT BUILT), every
    live term is spelled in ssp_train.py, and a launch argv carrying a gate-only switch is refused."""
    import importlib
    LG = importlib.import_module("launch_gate")
    if "refe_ss_s0red" not in LG.PROFILES:
        pytest.skip("launch_gate.py is not patched with launch_gate_ssp.diff in this tree (ZZTEST_SKIP)")
    for name in G.profiles():
        argv = argv_for(env, name, env["tmp"] / f"lg_{name}")
        assert LG.profile_refusals(LG.PROFILES[name], argv) == [], (name, LG.profile_refusals(LG.PROFILES[name], argv))
        assert any("FORBIDS" in x for x in LG.profile_refusals(LG.PROFILES[name], argv + ["--smoke-unit", "1"]))


# ----------------------------------------------------------------------------------------------------------------------------------------------- the checks on the unmodified trainer
def build(env, name, tag, arm=None, index=None, **over):
    out = env["tmp"] / f"b_{tag}"
    prof = G.profiles()[name]
    argv = argv_for(env, name, out, index=index, **over)
    r = G._run_trainer(G._derived(argv, out, ["--build-only"], drop=("--out", "--device")), arm)
    assert r.returncode == 0, r.stdout
    return prof, argv, json.loads((out / "built.json").read_text())


def dvb(prof, argv, b, rows=None):
    ns = T.build_train_parser().parse_args(argv)
    return G.dvb_reasons(prof, ns, b, rows if rows is not None else S.read_index(ns.index), T)


@pytest.mark.parametrize("name", ["refe_ss_s0red", "refe_l2p_s0red"])
def test_unmodified_trainer_passes_every_check(env, name, tmp_path):
    prof = G.profiles()[name]
    argv = argv_for(env, name, env["tmp"] / f"full_{name}")
    got = {}
    G.run_checks(prof, argv, env["tmp"], env["tmp"] / f"gate_{name}", want=list(prof["checks"]) + ["G-CLOCK"], emit=lambda ev: got.__setitem__(ev["check"], ev), data={},
                 suite=lambda: GC.evidence("G-SUITE", "PASS", [], {}))
    bad = {k: v["reasons"] for k, v in got.items() if v["status"] not in ("PASS", "NA")}
    assert set(got) == set(prof["checks"]) | {"G-CLOCK"} and not bad, bad
    assert got["G-LIVE"]["details"]["simscale_rows_in_smoke_batches"] == (G.n_simscale_in_smoke(S.read_index(env["union"]), T.build_train_parser().parse_args(argv)) if name == "refe_ss_s0red" else 0)
    assert got["G-RESUME"]["details"]["rc_unit2"] == 0 and got["G-PODIDX"]["details"]["n_frames_missing"] == 0


def test_dvb_parity_with_level2_on_a_real_pool(env):
    """On a real-only index ssp_gate.dvb_reasons says what l2_gate.dvb_reasons says (the copy has not drifted), for the clean record and for each mutation of it."""
    prof, argv, b = build(env, "refe_l2p_s0red", "par")
    ns = T.build_train_parser().parse_args(argv)
    rows = S.read_index(ns.index)
    L2prof = L2G.profiles()["refe_l2_s0red"]
    l2ns = L2.build_train_parser().parse_args([x for kv in zip(argv[::2], argv[1::2]) if kv[0] not in ("--pool", "--state-every", "--unit-steps") for x in kv])

    def both(bb):
        mine = [x for x in G.dvb_reasons(prof, ns, bb, rows, T) if "state_every" not in x and "unit_steps" not in x]
        theirs = L2G.dvb_reasons(L2prof, l2ns, bb, [r["log"] for r in rows], len(rows), L2)
        return mine, theirs
    m, t = both(b)
    assert m == [] and t == []
    for mut in ({"lr": 1.0}, {"batch": 3}, {"gamma": 0.0}, {"n_train_tokens": 59}, {"models": []}, {"trainable_modules": ["x"]}, {"ckpt_sha256": "0" * 64}, {"eps": 1.0}, {"optimizer": "SGD"}):
        m, t = both({**b, **mut})
        assert bool(m) == bool(t) and m, mut
    bad_fold = {**b, "fold_of_log": {k: (v + 1) % 5 for k, v in b["fold_of_log"].items()}}
    m, t = both(bad_fold)
    assert m and t                                                                # a wrong fold map is caught by both


@pytest.mark.parametrize("arm", ["l2_lr_drift", "l2_warmup_off", "l2_wd_off", "l2_gamma_off", "l2_red_identity", "l2_row_dropped", "l2_tf32_flipped", "ssp_pool_flag_ignored", "ssp_state_every_ignored",
                                 "ssp_unit_steps_ignored"])
def test_dvb_regression_arms_turn_it_red_on_the_union(env, arm):
    prof, argv, b = build(env, "refe_ss_s0red", "arm_" + arm, arm=arm)
    if arm == "ssp_pool_flag_ignored":
        prof2, argv2, b2 = build(env, "refe_l2p_s0red", "arm_pf2", arm=arm)       # the flag says real, the index is real: green there ...
        assert dvb(prof2, argv2, b2) == []
        argv3 = list(argv2)
        argv3[argv3.index("--index") + 1] = str(env["union"])                      # ... but a union index under --pool real: the trainer REFUSES (never reaches the record)
        r = G._run_trainer(G._derived(argv3, env["tmp"] / "pf3", ["--build-only"], drop=("--out", "--device")), None)
        assert r.returncode != 0 and "REFUSED: --pool" in r.stdout
        # the arm makes the BUILT record echo the flag: with --pool union on a union index that is TRUE, so the record is wrong only when the flag and the index disagree: use the mismatching record
        b_bad = {**b, "pool_kind": "real"}
        assert any("pool_kind" in x for x in dvb(prof, argv, b_bad))
        return
    assert dvb(prof, argv, b), f"{arm}: G-DVB stayed GREEN"


def test_dvb_catches_a_wrong_argv_value_and_a_wrong_pin(env):
    prof, argv, b = build(env, "refe_ss_s0red", "val")
    assert dvb(prof, argv, b) == []
    for flag, bad in (("--lr", "6e-05"), ("--batch", "16"), ("--warmup", "10"), ("--weight-decay", "0.0"), ("--gamma", "1.0"), ("--seed", "3"), ("--trunk-precision", "bf16"), ("--tf32", "off"),
                      ("--state-every", "7"), ("--unit-steps", "7")):
        a2 = list(argv)
        a2[a2.index(flag) + 1] = bad
        assert dvb(prof, a2, b), flag
    a2 = list(argv)
    a2[a2.index("--pool") + 1] = "real"
    assert any("--pool real" in x for x in dvb(prof, a2, b))                        # the flag and the index disagree


def test_dvb_new_flag_without_an_entry_is_refused(env):
    prof, argv, b = build(env, "refe_ss_s0red", "newflag")
    ns = T.build_train_parser().parse_args(argv)
    assert any("no G-DVB entry" in x for x in G.dvb_reasons(prof, ns, b, S.read_index(ns.index), T, ("undeclared_new_lever",)))


# ----------------------------------------------------------------------------------------------------------------------------------------------- the fold rule in the gate (card section 2.2; regression arms ss_fold_*)
def test_fold_rule_is_accepted_and_every_other_rule_refused(env):
    prof, argv, b = build(env, "refe_ss_s0red", "fold_ok")
    assert dvb(prof, argv, b) == []
    rows = S.read_index(env["union"])
    exp = S.expected_fold_of_log(rows)
    real_logs = sorted({r["log"] for r in rows if r["src"] != "simscale"})
    new_logs = sorted({r["log"] for r in rows if r["src"] == "simscale"} - set(real_logs))
    assert exp == {**D_folds(real_logs), **D_folds(new_logs)} and len(new_logs) == 4 and len(real_logs) == 10
    assert b["fold_of_log"] == exp                                                   # what the trainer BUILT is the card's rule

    # ss_fold_refold: the LITERAL Level 2 rule over the union's logs: moves real logs -> RED (the trainer would build it, the gate refuses it)
    allf = D_folds(sorted({r["log"] for r in rows}))
    assert allf != exp and sum(allf[lg] != exp[lg] for lg in real_logs) > 0
    refold = ssp_synth.rewrite_rows(env["union"], env["tmp"] / "refold.csv", lambda r: {**r, "fold": allf[r["log"]]})
    p2, a2, b2 = build(env, "refe_ss_s0red", "fold_refold", index=refold)
    r2 = dvb(p2, a2, b2)
    assert r2 and any("fold rule" in x for x in r2)
    # Level 2's own check on the UNION (what the card says would REFUSE section 2.2's folds): its rule is the sorted mod 5 over all logs, so it refuses the CORRECT index
    l2ns = L2.build_train_parser().parse_args([x for kv in zip(a2[::2], a2[1::2]) if kv[0] not in ("--pool", "--state-every", "--unit-steps") for x in kv])
    assert not any("G-DVB folds" in x for x in L2G.dvb_reasons(L2G.profiles()["refe_l2_s0red"], l2ns, b2, [r["log"] for r in rows], len(rows), L2))      # it accepts the refold ...
    assert any("G-DVB folds" in x for x in L2G.dvb_reasons(L2G.profiles()["refe_l2_s0red"], l2ns, b, [r["log"] for r in rows], len(rows), L2))        # ... and refuses the card's rule

    # ss_fold_split: one SimScale row of a shared log in another fold
    sh = real_logs[0]
    tok = next(r["token"] for r in rows if r["src"] == "simscale" and r["log"] == sh)
    split = ssp_synth.rewrite_rows(env["union"], env["tmp"] / "split.csv", lambda r: {**r, "fold": (int(r["fold"]) + 1) % 5} if r["token"] == tok else r)
    sr = S.read_index(split)
    assert any("more than one fold" in x for x in S.fold_rule_reasons(sr))
    out = env["tmp"] / "b_split"
    r = G._run_trainer(G._derived(argv_for(env, "refe_ss_s0red", out, index=split), out, ["--build-only"], drop=("--out", "--device")), None)
    assert r.returncode != 0 and "more than one fold" in r.stdout                    # the trainer refuses it at build: the gate's BUILD run fails
    # ... and the record Level 2's builder would write HIDES it (one fold per log): the (log, fold) pair count does not
    fl = dict(b["fold_of_log"])
    reasons = S.fold_rule_reasons(sr, fl, built_pairs=len(fl) + 1)
    assert any("distinct (log, fold) pairs" in x for x in reasons)

    # a SimScale row of a NEW log with the wrong fold (not cv_folds over the new logs)
    nl = new_logs[0]
    tok2 = next(r["token"] for r in rows if r["log"] == nl)
    wrong = ssp_synth.rewrite_rows(env["union"], env["tmp"] / "wrong.csv", lambda r: {**r, "fold": (exp[r["log"]] + 1) % 5} if r["log"] == nl else r)
    assert any("fold rule" in x for x in S.fold_rule_reasons(S.read_index(wrong)))


def D_folds(logs):
    import safehead_data as D
    return D.cv_folds(logs, 5)


def test_expected_ntok_uses_the_rule_and_the_fold_leak_arm_is_red(env):
    prof, argv, b = build(env, "refe_ss_s0red", "ntok")
    out = env["tmp"] / "s_ok"
    r = G._run_trainer(G._derived(argv, out, ["--smoke-steps", "2", "--save-steps", "0,2"]), None)
    assert r.returncode == 0
    ev = G.check_live(prof, argv, out, r, {})
    assert ev["status"] == "PASS", ev["reasons"]
    out2 = env["tmp"] / "s_leak"
    r2 = G._run_trainer(G._derived(argv, out2, ["--smoke-steps", "2", "--save-steps", "0,2"]), "l2_fold_leak")
    assert G.check_live(prof, argv, out2, r2, {})["status"] == "FAIL"
    out3 = env["tmp"] / "s_trunk"
    r3 = G._run_trainer(G._derived(argv, out3, ["--smoke-steps", "2", "--save-steps", "0,2"]), "l2_trunk_leak")
    assert G.check_live(prof, argv, out3, r3, {})["status"] == "FAIL"                # the zero control: the trunk reads non-zero
    out4 = env["tmp"] / "s_row"
    r4 = G._run_trainer(G._derived(argv, out4, ["--smoke-steps", "2", "--save-steps", "0,2"]), "l2_row_dropped")
    assert G.check_live(prof, argv, out4, r4, {})["status"] == "FAIL"


def test_live_demands_simscale_rows_in_the_batches_of_a_union_pool(env):
    """The reachability control: SimScale rows must ENTER a training batch.  Without any in the smoke plan the union profile's G-LIVE is RED."""
    prof, argv, b = build(env, "refe_ss_s0red", "reach")
    out = env["tmp"] / "s_reach"
    r = G._run_trainer(G._derived(argv, out, ["--smoke-steps", "2", "--save-steps", "0,2"]), None)
    ns = T.build_train_parser().parse_args(argv)
    assert G.n_simscale_in_smoke(S.read_index(ns.index), ns) > 0
    # the control that must read EXACTLY 0: the same plan over a real-only index holds no SimScale row
    assert G.n_simscale_in_smoke(S.read_index(env["real"]), ns) == 0
    profz = dict(prof, ssp_pool="union")
    import ssp_gate
    orig = ssp_gate.n_simscale_in_smoke
    try:
        ssp_gate.n_simscale_in_smoke = lambda rows, ns_: 0                          # mutation: the batches carry no SimScale row
        ev = G.check_live(profz, argv, out, r, {})
    finally:
        ssp_gate.n_simscale_in_smoke = orig
    assert ev["status"] == "FAIL" and any("no SimScale row reached" in x for x in ev["reasons"])
    assert G.check_live(prof, argv, out, r, {})["status"] == "PASS"


def test_eval_and_ckpt_checks(env):
    prof, argv, b = build(env, "refe_l2p_s1", "ck")
    out = env["tmp"] / "ev_ok"
    r = G._run_trainer(G._derived(argv, out, ["--smoke-steps", "2", "--save-steps", "0,2"]), None)
    assert G.check_eval(prof, out, r)["status"] == "PASS"
    out2 = env["tmp"] / "ev_bad"
    r2 = G._run_trainer(G._derived(argv, out2, ["--smoke-steps", "2", "--save-steps", "0,2"]), "l2_eval_loads_c1")
    assert G.check_eval(prof, out2, r2)["status"] == "FAIL"
    assert G.check_ckpt(prof, argv, env["tmp"] / "ck_ok")["status"] == "PASS"
    assert G.check_ckpt(prof, argv, env["tmp"] / "ck_bad", arm="l2_ckpt_nondet")["status"] == "FAIL"


# ----------------------------------------------------------------------------------------------------------------------------------------------- G-RESUME (MM resolution Q1)
def test_g_resume_passes_the_unmodified_trainer_and_its_arms_go_red(env):
    prof = G.profiles()["refe_ss_s0red"]
    argv = argv_for(env, "refe_ss_s0red", env["tmp"] / "x")
    ok = G.check_resume(prof, argv, env["tmp"] / "res_ok")
    assert ok["status"] == "PASS", ok["reasons"]
    assert ok["details"] == {"rc_straight": 0, "rc_unit1": 0, "rc_unit2": 0}
    for arm in ("ssp_resume_opt_lost", "ssp_resume_lr_restart"):
        ev = G.check_resume(prof, argv, env["tmp"] / f"res_{arm}", arm=arm)
        assert ev["status"] == "FAIL" and any("G-RESUME" in x for x in ev["reasons"]), (arm, ev["reasons"])


def test_g_resume_detects_a_second_unit_that_restarts_from_step_zero(env, monkeypatch):
    prof = G.profiles()["refe_ss_s0red"]
    argv = argv_for(env, "refe_ss_s0red", env["tmp"] / "x")
    real_run = G._run_trainer
    calls = {"n": 0}

    def no_state(a, arm):
        calls["n"] += 1
        if calls["n"] == 3:                                                           # the resume process: give it a clean out so it cannot find the state
            a = list(a)
            a[a.index("--out") + 1] = str(env["tmp"] / "elsewhere")
        return real_run(a, arm)
    monkeypatch.setattr(G, "_run_trainer", no_state)
    ev = G.check_resume(prof, argv, env["tmp"] / "res_restart")
    assert ev["status"] == "FAIL"


# ----------------------------------------------------------------------------------------------------------------------------------------------- G-PODIDX (Q7, the part a gate can read)
def test_g_podidx_and_its_regression_arm(env):
    prof = G.profiles()["refe_ss_s0red"]
    argv = argv_for(env, "refe_ss_s0red", env["tmp"] / "x")
    ok = G.check_podidx(prof, argv, {})
    assert ok["status"] == "PASS" and ok["details"]["n_frames_missing"] == 0 and ok["details"]["n_simscale_rows"] == 35 and len(ok["details"]["index_sha256"]) == 64
    assert G.check_podidx(prof, argv, {}, arm="ssp_pod_frame_missing")["status"] == "FAIL"
    victim = S.read_index(env["union"])[3]["frames"].split("|")[1]
    Path(victim).unlink()                                                             # a frame file removed from the pod
    bad = G.check_podidx(prof, argv, {})
    assert bad["status"] == "FAIL" and bad["details"]["n_frames_missing"] == 1
    Path(victim).touch()
    # an L2p profile on a union index
    p2 = G.profiles()["refe_l2p_s0red"]
    assert G.check_podidx(p2, argv_for(env, "refe_l2p_s0red", env["tmp"] / "y", index=env["union"]), {})["status"] == "FAIL"
    wrong_fold = ssp_synth.rewrite_rows(env["union"], env["tmp"] / "wf.csv", lambda r: {**r, "fold": (int(r["fold"]) + 1) % 5})
    assert G.check_podidx(prof, argv_for(env, "refe_ss_s0red", env["tmp"] / "z", index=wrong_fold), {})["status"] == "FAIL"


def test_hyg_check_and_its_regressions(env):
    prof = G.profiles()["refe_ss_s0red"]
    argv = argv_for(env, "refe_ss_s0red", env["tmp"] / "hy")
    assert G.check_hyg(prof, argv)["status"] == "PASS"
    assert G.check_hyg(prof, argv, arm="l2_hyg_cfg_guard_removed")["status"] == "FAIL"
    assert G.check_hyg(prof, argv, arm="l2_hyg_undeclared_read")["status"] == "FAIL"


if __name__ == "__main__":      # G-SUITE runs this file AS A SCRIPT (ssp_gate.SUITE) and needs rc 0 + the token on stdout
    _rc = pytest.main(["-q", "-p", "no:cacheprovider", __file__])
    if _rc == 0:
        print("ZZSSPGATE_PASS")
    sys.exit(int(_rc))
