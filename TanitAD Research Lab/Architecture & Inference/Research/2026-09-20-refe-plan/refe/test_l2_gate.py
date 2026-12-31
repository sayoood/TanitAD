"""Level 2 launch-gate logic (STAGED gate_stage/l2_gate.py) against the REAL trainer entry point run on a tiny synthetic C1 + synthetic pool.  Every flag has a G-DVB entry; every deliberate-regression arm
must turn the check that owns it RED; the unmodified trainer must pass all of them.  CPU, tiny."""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "gate_stage"))
sys.path.insert(0, str(HERE))
import numpy as np
import pytest
import torch

import l2_common as C
import l2_gate as G
import l2_train as T
import synth
import tiny

SHA = G.C1_SHA256


@pytest.fixture()
def env(tmp_path, monkeypatch):
    idx = synth.make_pool_index(tmp_path / "pool", n_logs=10, n_tok=6)
    model = tiny.tiny_model()
    monkeypatch.setattr(C, "load_c1", lambda ckpt, sha, device="cpu", test_cfg=None: (model, {}))
    h, w = model.cfg.img_h, model.cfg.img_w

    def fake_inputs(pool, hw, calib, mode, threads):
        def get(idx_):
            g = np.random.default_rng(int(sum(int(i) for i in idx_)))
            return torch.from_numpy(g.random((len(idx_), 4, 3, h, w), dtype=np.float32)), None
        return get
    monkeypatch.setattr(T, "make_get_inputs", fake_inputs)
    return {"idx": idx, "model": model, "tmp": tmp_path}


def argv_for(env, out, arms="s0,red", seed=0, **over):
    a = {"--index": str(env["idx"]), "--ckpt": "dummy.pt", "--ckpt-sha256": SHA, "--calib-table": "dummy.json", "--calib": "baked", "--out": str(out), "--seed": str(seed), "--arms": arms,
         "--steps": "2000", "--lr": "5e-05", "--warmup": "50", "--weight-decay": "0.01", "--batch": "8", "--gamma": "2.0", "--save-steps": "0,250,500,1000,2000", "--red-seed": "20261127",
         "--trunk-precision": "fp32", "--scorer-precision": "fp32", "--tf32": "off", "--io-threads": "1", "--device": "cpu"}
    a.update(over)
    return [x for kv in a.items() for x in kv]


def run(env, name, monkeypatch, arm=None, mode="--build-only", arms="s0,red", seed=0, steps_extra=()):
    out = env["tmp"] / name
    argv = argv_for(env, out, arms, seed)
    if mode == "--build-only":
        argv += ["--build-only"]
    else:
        argv += ["--smoke-steps", "2"]
    if arm:
        monkeypatch.setenv(T.ARM_ENV, arm)
    else:
        monkeypatch.delenv(T.ARM_ENV, raising=False)
    rc = T.main(argv)
    assert rc == 0
    return out, argv


def dvb(env, out, argv, extra=()):
    prof = G.profiles()["refe_l2_s0red"]
    ns = T.build_train_parser().parse_args(argv)
    rows = list(csv.DictReader(open(env["idx"])))
    return G.dvb_reasons(prof, ns, json.load(open(out / "built.json")), [r["log"] for r in rows], len(rows), T, extra)


def live(env, out, argv):
    M = [json.loads(x) for x in open(out / "metrics.jsonl")]
    cf = json.load(open(out / "ctrl_frozen.json"))
    b = json.load(open(out / "built.json"))
    ns = T.build_train_parser().parse_args(argv)
    rows = list(csv.DictReader(open(env["idx"])))
    exp = G.expected_ntok(rows, ns, T)
    return G.live_reasons(M, b["n_models"], G.profiles()["refe_l2_s0red"]["live_terms"], cf["zg"], cf["frozen"], b["n_scorer_param_tensors"], exp)


def test_profiles_and_parser_coverage():
    P = G.profiles()
    assert set(P) == {"refe_l2_s0", "refe_l2_s1", "refe_l2_red", "refe_l2_s0red", "refe_l2bce_s0red", "refe_l2bce_s1", "refe_l2bcelr_s0red"}
    dests = {x.dest for x in T.build_train_parser()._actions if x.dest != "help"}
    assert dests == set(G.DVB)                                         # every parser dest has a G-DVB entry and every entry names a real flag
    assert {f.name for f in __import__("dataclasses").fields(T.L2Config)} == dests
    assert all(P[n]["required_flags"]["--ckpt-sha256"] == SHA for n in P)


def test_every_registered_value_is_the_cards():
    R = G.REGISTERED
    assert (R["--steps"], R["--warmup"], R["--weight-decay"], R["--batch"], R["--gamma"], R["--save-steps"], R["--red-seed"]) == ("2000", "50", "0.01", "8", "2.0", "0,250,500,1000,2000", "20261127")
    assert float(R["--lr"]) == 5e-5


def test_trainer_requires_every_flag():
    argv = argv_for({"idx": "x"}, "o")
    for i in range(0, len(argv), 2):
        a2 = argv[:i] + argv[i + 2:]
        with pytest.raises(SystemExit):
            T.build_train_parser().parse_args(a2)


def test_unmodified_trainer_passes_dvb_live_eval(env, monkeypatch):
    out, argv = run(env, "base_build", monkeypatch)
    assert dvb(env, out, argv) == []
    out2, argv2 = run(env, "base_smoke", monkeypatch, mode="smoke")
    assert live(env, out2, argv2) == []
    p = json.load(open(out2 / "probe.json"))
    assert p["max_abs_param_loaded_vs_memory"] == 0.0 and p["max_abs_param_step0_vs_c1"] == 0.0 and p["max_abs_logit_loaded_vs_memory"] <= G.EVAL_LOGIT_TOL and p["max_abs_logit_step0_vs_c1"] <= G.EVAL_LOGIT_TOL


@pytest.mark.parametrize("arm", ["l2_lr_drift", "l2_warmup_off", "l2_wd_off", "l2_gamma_off", "l2_red_identity", "l2_row_dropped"])
def test_dvb_regression_arms_turn_it_red(env, monkeypatch, arm):
    out, argv = run(env, "b_" + arm, monkeypatch, arm=arm)
    r = dvb(env, out, argv)
    assert r, f"{arm}: G-DVB stayed GREEN"


def test_dvb_new_flag_without_an_entry_is_refused(env, monkeypatch):
    out, argv = run(env, "b_newflag", monkeypatch)
    assert any("no G-DVB entry" in x for x in dvb(env, out, argv, extra=("undeclared_new_lever",)))


def test_dvb_catches_a_wrong_argv_value_and_a_wrong_pin(env, monkeypatch):
    out, argv = run(env, "b_val", monkeypatch)
    for flag, bad in (("--lr", "6e-05"), ("--batch", "16"), ("--warmup", "10"), ("--weight-decay", "0.0"), ("--gamma", "1.0"), ("--seed", "3"), ("--trunk-precision", "bf16"), ("--tf32", "on"), ("--calib", "table")):
        a2 = list(argv)
        a2[a2.index(flag) + 1] = bad
        assert dvb(env, out, a2), flag


@pytest.mark.parametrize("arm", ["l2_trunk_leak", "l2_row_dropped", "l2_fold_leak"])
def test_live_regression_arms_turn_it_red(env, monkeypatch, arm):
    out, argv = run(env, "s_" + arm, monkeypatch, arm=arm, mode="smoke")
    assert live(env, out, argv), f"{arm}: G-LIVE stayed GREEN"


def test_eval_regression_arm_turns_it_red(env, monkeypatch):
    out, _ = run(env, "e_loads", monkeypatch, arm="l2_eval_loads_c1", mode="smoke")
    p = json.load(open(out / "probe.json"))
    assert p["max_abs_param_loaded_vs_memory"] != 0.0                    # check_eval requires EXACTLY 0.0 on the parameters


def test_ckpt_determinism_and_its_regression(env, monkeypatch):
    a, _ = run(env, "c_a1", monkeypatch, mode="smoke", arms="s0")
    b, _ = run(env, "c_a2", monkeypatch, mode="smoke", arms="s0")
    keys = sorted(torch.load(a / "ckpt" / "step00002.pt", weights_only=False)["models"])
    assert all(G._state_sha(a / "ckpt" / "step00002.pt", k) == G._state_sha(b / "ckpt" / "step00002.pt", k) for k in keys)
    c, _ = run(env, "c_n1", monkeypatch, arm="l2_ckpt_nondet", mode="smoke", arms="s0")
    d, _ = run(env, "c_n2", monkeypatch, arm="l2_ckpt_nondet", mode="smoke", arms="s0")
    assert any(G._state_sha(c / "ckpt" / "step00002.pt", k) != G._state_sha(d / "ckpt" / "step00002.pt", k) for k in keys)


def test_a_real_launch_is_refused_without_a_token(env, monkeypatch):
    monkeypatch.delenv(T.ARM_ENV, raising=False)
    monkeypatch.delenv(T.TOKEN_ENV, raising=False)
    argv = argv_for(env, env["tmp"] / "launch")
    with pytest.raises(SystemExit, match="REFUSED"):
        T.main(argv)
    monkeypatch.setenv(T.ARM_ENV, "l2_lr_drift")
    with pytest.raises(SystemExit, match="REFUSED"):
        T.main(argv)                                                    # a regression arm never runs a launch


def test_refusals_exact_flag_set(env):
    prof = G.profiles()["refe_l2_s0"]
    argv = argv_for(env, env["tmp"] / "fresh", arms="s0", seed=0)
    assert G.refusals(prof, argv) == []
    assert any("does not register" in x for x in G.refusals(prof, argv + ["--smoke-steps", "5"]))
    assert any("PINS --arms" in x for x in G.refusals(prof, argv_for(env, env["tmp"] / "f2", arms="s1", seed=0)))
    assert any("is carried 2 times" in x for x in G.refusals(prof, argv + ["--steps", "10"]))


def test_hyg_check_and_its_regressions(env):
    prof = G.profiles()["refe_l2_s0"]
    argv = argv_for(env, env["tmp"] / "hy", arms="s0")
    assert G.check_hyg(prof, argv)["status"] == "PASS"
    assert G.check_hyg(prof, argv, arm="l2_hyg_cfg_guard_removed")["status"] == "FAIL"
    assert G.check_hyg(prof, argv, arm="l2_hyg_undeclared_read")["status"] == "FAIL"


def test_profile_name_for_argv(env):
    import gate_token  # noqa: F401
    assert G.profile_name_for_argv(argv_for(env, "o", arms="s0", seed=0)) == "refe_l2_s0"
    assert G.profile_name_for_argv(argv_for(env, "o", arms="s1", seed=1)) == "refe_l2_s1"
    assert G.profile_name_for_argv(argv_for(env, "o", arms="red", seed=0)) == "refe_l2_red"
    assert G.profile_name_for_argv(argv_for(env, "o", arms="s0,red", seed=0)) == "refe_l2_s0red"
    with pytest.raises(SystemExit):
        G.profile_name_for_argv(argv_for(env, "o", arms="s0", seed=1))


def test_bce_profile_is_s0red_with_one_changed_flag(env):
    P = G.profiles()
    a, b = P["refe_l2_s0red"], P["refe_l2bce_s0red"]
    assert {k for k in a["required_flags"] if a["required_flags"][k] != b["required_flags"].get(k)} == {"--gamma"} and set(a["required_flags"]) == set(b["required_flags"])
    assert (a["required_flags"]["--gamma"], b["required_flags"]["--gamma"], b["registered"]["--gamma"]) == ("2.0", "0.0", "0.0")
    assert all(P[n]["registered"]["--gamma"] == "2.0" and "gamma_regression_arm" not in P[n] for n in P if n not in G.BCE_ARM_ARGV)
    assert {k for k in a if a[k] != b.get(k)} | (set(b) - set(a)) == {"name", "required_flags", "registered", "card", "gamma_regression_arm"}
    bce = argv_for(env, env["tmp"] / "fresh_bce", **{"--gamma": "0.0"})
    assert G.profile_name_for_argv(bce) == "refe_l2bce_s0red" and G.refusals(b, bce) == []
    for bad in ("1.0", "nan", "x"):
        with pytest.raises(SystemExit):
            G.profile_name_for_argv(argv_for(env, "o", **{"--gamma": bad}))
    import launch_gate as L
    assert any("--gamma" in x for x in L.profile_refusals(L.PROFILES["refe_l2bce_s0red"], argv_for(env, env["tmp"] / "f3")))            # each profile refuses the other's gamma
    assert any("--gamma" in x for x in L.profile_refusals(L.PROFILES["refe_l2_s0red"], argv_for(env, env["tmp"] / "f4", **{"--gamma": "0.0"})))


def test_a_launch_resumes_after_a_crash_bit_for_bit(env, monkeypatch):
    """A launch killed between two states, then started again with the SAME argv in a process whose RNGs stand elsewhere, must end with the weights, the metrics and the counters of a straight run.
    The mutation (the optimiser state is not restored) must NOT.  Another argv, a changed build and a folder without a complete state are refused."""
    import json, random, shutil
    import ssp_train as SST
    monkeypatch.delenv(T.ARM_ENV, raising=False)
    monkeypatch.setattr(T, "require_token", lambda argv: {"token": "test"})
    monkeypatch.setattr(T, "STATE_EVERY", 2)
    real = T.shared_step
    over = {"--steps": "7", "--save-steps": "0,3,7", "--gamma": "0.0"}

    def launch(name, crash_at=None, **more):
        n = {"u": 0}

        def step(*a, **k):
            if crash_at is not None and a[2] == crash_at:
                raise KeyboardInterrupt("simulated restart")
            n["u"] += 1
            return real(*a, **k)
        monkeypatch.setattr(T, "shared_step", step)
        torch.manual_seed(991), np.random.seed(992), random.seed(993)
        out = env["tmp"] / name
        try:
            assert T.main(argv_for(env, out, **{**over, **more})) == 0
        except KeyboardInterrupt:
            pass
        return out, n["u"]

    def facts(out):
        return ({s: torch.load(out / "ckpt" / f"step{s:05d}.pt", weights_only=False)["models"] for s in (0, 3, 7)}, (out / "metrics.jsonl").read_text(), json.loads((out / "run.json").read_text()))

    def same(a, b):
        return all(torch.equal(a[s][k][n], b[s][k][n]) for s in a for k in a[s] for n in a[s][k])

    straight, n0 = launch("res_straight")
    w0, m0, r0 = facts(straight)
    assert n0 == 7 and r0["resumed_from"] == 0 and not list((straight / "state").glob("*")) and not same({3: w0[3]}, {3: w0[7]})
    crashed, n1 = launch("res_crash", crash_at=5)                                              # states at 2 and 4; killed inside step 6
    assert n1 == 5 and not (crashed / "run.json").exists() and [p.name for p in sorted((crashed / "state").glob("*.json"))] == ["state_00004.json"]
    for nm in ("res_mut", "res_bad"):
        shutil.copytree(crashed, env["tmp"] / nm)
    resumed, n2 = launch("res_crash")
    w1, m1, r1 = facts(resumed)
    assert n2 == 3 and r1["resumed_from"] == 4 and m1 == m0 and r1["n_updates"] == r0["n_updates"] and same(w0, w1)
    man = env["tmp"] / "res_mut" / "state" / "state_00004.json"
    man.write_text(json.dumps({**json.loads(man.read_text()), "argv_identity": "same"}))
    keep = SST.restore_full_state
    with monkeypatch.context() as mp:                                                          # MUTATION: the optimiser state is lost (the copy sits in another --out, so the argv check is taken out here only)
        mp.setattr(SST, "argv_identity", lambda argv: "same")
        mp.setattr(SST, "restore_full_state", lambda tr, blob: keep(tr, blob, "ssp_resume_opt_lost"))
        mut, _ = launch("res_mut")
    assert not same(w0, facts(mut)[0])
    with pytest.raises(SystemExit, match="different argv"):
        T.main(argv_for(env, env["tmp"] / "res_bad", **over))                                  # another --out: another argv identity
    for p in (env["tmp"] / "res_bad" / "state").glob("*.json"):
        p.unlink()
    with pytest.raises(SystemExit, match="no complete state"):
        T.main(argv_for(env, env["tmp"] / "res_bad", **over))
    with pytest.raises(SystemExit, match="is not empty"):
        T.main(argv_for(env, straight.parent, **over))


def test_bce_followup_profiles_change_only_their_named_flags(env, monkeypatch):
    """AMENDMENT_2_REFE_BCE: the seed-1 arm and the step-size arm, each against L2_BCE; each profile refuses the others' argv, and G-DVB sees a doubled lr under the low-lr argv."""
    import launch_gate as L
    P = G.profiles()
    a = P["refe_l2bce_s0red"]
    over = {"refe_l2bce_s0red": {}, "refe_l2bce_s1": {"--seed": "1", "--arms": "s1"}, "refe_l2bcelr_s0red": {"--lr": "5e-06"}}
    argv = {n: argv_for(env, env["tmp"] / ("fu_" + n), **{"--gamma": "0.0", **o}) for n, o in over.items()}
    for n, o in over.items():
        b = P[n]
        assert {k: b["required_flags"][k] for k in a["required_flags"] if a["required_flags"][k] != b["required_flags"].get(k)} == o and set(a["required_flags"]) == set(b["required_flags"])
        assert b["registered"]["--gamma"] == "0.0" and b["registered"]["--lr"] == o.get("--lr", "5e-05") and b["gamma_regression_arm"] == "l2_gamma_on"
        assert G.profile_name_for_argv(argv[n]) == n and G.refusals(b, argv[n]) == []
        for m in over:
            assert bool(L.profile_refusals(L.PROFILES[m], argv[n])) == (m != n), (m, n)
    with pytest.raises(SystemExit):
        G.profile_name_for_argv(argv_for(env, "o", **{"--lr": "5e-06"}))                  # gamma 2 at the low lr is no registered arm
    for arm, red in ((None, False), ("l2_lr_drift", True)):
        av = argv_for(env, env["tmp"] / f"fu_{arm}", **{"--gamma": "0.0", "--lr": "5e-06", "--calib": "baked"}) + ["--build-only"]
        monkeypatch.setenv(T.ARM_ENV, arm) if arm else monkeypatch.delenv(T.ARM_ENV, raising=False)
        assert T.main(av) == 0
        assert any("G-DVB lr" in x for x in dvb(env, env["tmp"] / f"fu_{arm}", av)) is red


def test_bce_gamma_on_turns_dvb_red_and_gamma_off_is_a_no_op(env, monkeypatch):
    def build(name, arm):
        argv = argv_for(env, env["tmp"] / name, **{"--gamma": "0.0"}) + ["--build-only"]
        monkeypatch.setenv(T.ARM_ENV, arm) if arm else monkeypatch.delenv(T.ARM_ENV, raising=False)
        assert T.main(argv) == 0
        return dvb(env, env["tmp"] / name, argv)
    assert build("g_base", None) == [] and build("g_off", "l2_gamma_off") == []
    assert any("G-DVB gamma" in x for x in build("g_on", G.profiles()["refe_l2bce_s0red"]["gamma_regression_arm"]))


def test_check_eval_verdicts(env, monkeypatch):
    from types import SimpleNamespace
    ok, _ = run(env, "ev_ok", monkeypatch, mode="smoke", arms="s0")
    bad, _ = run(env, "ev_bad", monkeypatch, arm="l2_eval_loads_c1", mode="smoke", arms="s0")
    prof = G.profiles()["refe_l2_s0"]
    r0 = SimpleNamespace(returncode=0, stdout="", stderr="")
    assert G.check_eval(prof, ok, r0)["status"] == "PASS"
    assert G.check_eval(prof, bad, r0)["status"] == "FAIL"
    assert G.check_eval(prof, env["tmp"] / "nope", r0)["status"] == "FAIL"


if __name__ == "__main__":      # G-SUITE runs this file AS A SCRIPT (`python test_l2_gate.py --fast`, l2_gate.SUITE) and needs rc 0 + the token on stdout
    _rc = pytest.main(["-q", "-p", "no:cacheprovider", __file__])
    if _rc == 0:
        print("ZZL2GATE_PASS")
    sys.exit(int(_rc))
