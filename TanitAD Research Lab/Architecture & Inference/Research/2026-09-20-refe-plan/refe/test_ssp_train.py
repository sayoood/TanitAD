"""SSPOOL trainer (ssp_train.py) on a tiny real REFe, CPU.  Priority 1 of the build: SimScale rows TRAIN ONLY; with no SimScale row the trainer is Level 2's, bit for bit (mutation-style control); the
resume-identity form of MM resolution Q1; the --pool, device and OOF guards.  Every control has its deliberate-regression arm and it must turn RED."""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pytest
import torch

import l2_common as C
import l2_controls as K
import l2_train as L2
import ssp_common as S
import ssp_synth
import ssp_testkit as TK
import ssp_train as T
import synth
import tiny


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
    monkeypatch.delenv(T.ARM_ENV, raising=False)
    monkeypatch.delenv(T.TOKEN_ENV, raising=False)
    return {"model": model, "union": union, "real": real, "tmp": tmp_path}


def smoke(argv_fn, mod, env, name, monkeypatch, n=4, arm=None, extra=(), **kw):
    out = env["tmp"] / name
    argv = argv_fn(out=out, **kw) + ["--smoke-steps", str(n), *extra]
    if arm:
        monkeypatch.setenv(T.ARM_ENV, arm)
    else:
        monkeypatch.delenv(T.ARM_ENV, raising=False)
    assert mod.main(argv) == 0
    return out


def l2_run(env, name, monkeypatch, index=None, n=4, **kw):
    return smoke(lambda out, **k: TK.l2_argv(index or env["real"], out, **{"--save-steps": "0,2,4", **k}), L2, env, name, monkeypatch, n=n, **kw)


def ss_run(env, name, monkeypatch, index=None, pool="real", n=4, arm=None, extra=(), **kw):
    return smoke(lambda out, **k: TK.ss_argv(index or env["real"], out, pool=pool, **{"--save-steps": "0,2,4", **k}), T, env, name, monkeypatch, n=n, arm=arm, extra=extra, **kw)


# ----------------------------------------------------------------------------------------------------------------------------------------------- 1. identical to Level 2 on a real-only index
def test_real_only_index_trains_bit_identical_to_level2(env, monkeypatch):
    a = l2_run(env, "l2", monkeypatch)
    b = ss_run(env, "ss", monkeypatch)
    assert TK.diff_ckpt(a, b, (0, 2, 4)) == []                                                          # EVERY tensor of all 12 models at steps 0, 2, 4
    assert TK.metrics_lines(a) == TK.metrics_lines(b)                                                  # the step losses, term by term, as text: bit-identical
    n_t = len(list(TK.tensors(torch.load(a / "ckpt" / "step00004.pt", weights_only=False)["models"])))
    assert n_t > 100                                                                                   # the comparison really covered many tensors (12 models x the scorer stack)
    pa, pb = json.load(open(a / "probe.json")), json.load(open(b / "probe.json"))
    assert pa == pb
    za, zb = json.load(open(a / "ctrl_frozen.json")), json.load(open(b / "ctrl_frozen.json"))
    assert za == zb
    ba, bb = json.load(open(a / "built.json")), json.load(open(b / "built.json"))
    assert all(bb[k] == v for k, v in ba.items() if k not in ("arm",))                                  # every Level 2 built field unchanged


def test_the_identity_control_is_sensitive_mutation_arms_go_red(env, monkeypatch):
    a = l2_run(env, "l2m", monkeypatch)
    ok = ss_run(env, "ssm_ok", monkeypatch)
    assert TK.diff_ckpt(a, ok, (0, 2, 4)) == []
    seed1 = ss_run(env, "ssm_seed", monkeypatch, seed=1, arms="s1")                                    # a different data order: the comparison must see it
    # (arms differ too, so compare only the shared arm's models)
    A = torch.load(a / "ckpt" / "step00004.pt", weights_only=False)["models"]["s0/full"]
    B = torch.load(seed1 / "ckpt" / "step00004.pt", weights_only=False)["models"]["s1/full"]
    assert any(not torch.equal(A[k], B[k]) for k in A)
    lr = ss_run(env, "ssm_lr", monkeypatch, arm="l2_lr_drift")                                         # an arithmetic change inside the shared path
    assert TK.diff_ckpt(a, lr, (2, 4)) != []
    assert TK.metrics_lines(a) != TK.metrics_lines(lr)
    # SimScale rows in the pool change the run: the same seed, the union index
    un = ss_run(env, "ssm_union", monkeypatch, index=env["union"], pool="union")
    assert TK.diff_ckpt(a, un, (2, 4)) != [] and TK.metrics_lines(a) != TK.metrics_lines(un)


def test_simscale_rows_train_the_union_models_and_never_leave_a_fold_leak(env, monkeypatch):
    """The union run's fold models: fold k's model learns only from rows of other folds, SimScale rows included (n_tok accounting), the full model from all."""
    out = ss_run(env, "u_live", monkeypatch, index=env["union"], pool="union", n=2)
    rows = S.read_index(env["union"])
    M = [json.loads(x) for x in open(out / "metrics.jsonl")]
    import ssp_gate as G
    exp = G.expected_ntok(rows, T.build_train_parser().parse_args(TK.ss_argv(env["union"], out, pool="union")), T)
    for m in M:
        for k, rec in m["models"].items():
            assert rec["n_tok"] == exp[m["step"]][k], (m["step"], k)
    pool = C.Pool(env["union"])
    plan = L2.batch_plan(pool.n, 8, 2, 0)
    n_ss_in_batches = sum(int(sum(pool.rows[i]["src"] == "simscale" for i in idx)) for idx in plan)
    assert n_ss_in_batches > 0                                                                          # SimScale rows really entered a training batch


# ----------------------------------------------------------------------------------------------------------------------------------------------- 2. --pool guards
def test_pool_flag_must_match_the_index(env, monkeypatch):
    for index, pool in ((env["real"], "union"), (env["union"], "real")):
        with pytest.raises(SystemExit, match="REFUSED: --pool"):
            T.main(TK.ss_argv(index, env["tmp"] / f"p_{pool}", pool=pool) + ["--build-only"])
    out = ss_run(env, "p_ok_u", monkeypatch, index=env["union"], pool="union", n=2)
    b = json.load(open(out / "built.json"))
    assert b["pool_kind"] == "union" and b["n_simscale_rows"] == 35 and b["n_real_rows"] == 60 and b["n_multi_fold_logs"] == 0 and b["n_log_fold_pairs"] == b["n_logs"] == 14
    out = ss_run(env, "p_ok_r", monkeypatch, pool="real", n=2)
    b = json.load(open(out / "built.json"))
    assert b["pool_kind"] == "real" and b["n_simscale_rows"] == 0 and b["n_real_rows"] == 60


def test_a_log_in_two_folds_is_refused_by_the_trainer(env, monkeypatch):
    bad = ssp_synth.rewrite_rows(env["union"], env["tmp"] / "split.csv", lambda r: {**r, "fold": (int(r["fold"]) + 1) % 5} if r["token"] == "e000" + "1" * 12 else r)
    with pytest.raises(SystemExit, match="more than one fold"):
        T.main(TK.ss_argv(bad, env["tmp"] / "o_split", pool="union") + ["--build-only"])


def test_config_hygiene_and_flags(env):
    dests = {x.dest for x in T.build_train_parser()._actions if x.dest != "help"}
    assert dests == {f.name for f in __import__("dataclasses").fields(T.SSConfig)}
    assert {"pool", "state_every", "unit_steps", "smoke_unit"} <= dests
    with pytest.raises(SystemExit):
        T.build_train_parser().parse_args(TK.ss_argv(env["real"], "o")[:-2])                            # --unit-steps is required: no silent default
    cfg = T.build_config(T.build_train_parser().parse_args(TK.ss_argv(env["real"], "o")))
    with pytest.raises(AttributeError):
        cfg.undeclared = 1                                                                              # slots=True
    with pytest.raises(SystemExit, match="unit"):
        T.check_config(T.build_config(T.build_train_parser().parse_args(TK.ss_argv(env["real"], "o", unit_steps="5", state_every="0"))))


# ----------------------------------------------------------------------------------------------------------------------------------------------- 3. resume identity (MM resolution Q1)
def final_state(run: Path, step=4):
    return torch.load(run / T.STATE_DIR / f"state_{step:05d}.pt", map_location="cpu", weights_only=False)


def states_equal(a: dict, b: dict) -> list:
    bad = []
    for key in ("scorers", "opt", "n_updates"):
        TA, TB = dict(TK.tensors(a[key])), dict(TK.tensors(b[key]))
        if set(TA) != set(TB):
            bad.append(f"{key}: names differ")
        bad += [f"{key}{k}" for k in TA if k in TB and not torch.equal(TA[k], TB[k])]
    if not torch.equal(a["rng"]["torch"], b["rng"]["torch"]) or a["rng"]["python"] != b["rng"]["python"] or not all(np.array_equal(x, y) for x, y in zip(a["rng"]["numpy"][1:2], b["rng"]["numpy"][1:2])):
        bad.append("rng")
    return bad


def test_resume_identity_process_level(env, monkeypatch):
    """N steps straight == N/2 + exit + resume + N/2, as two real invocations of the real trainer entry: every saved tensor, every optimiser tensor, the step losses, the final state."""
    A = ss_run(env, "r_straight", monkeypatch, extra=["--smoke-unit", "4"])
    B1 = env["tmp"] / "r_units"
    argv = TK.ss_argv(env["real"], B1, pool="real", **{"--save-steps": "0,2,4"}) + ["--smoke-steps", "4", "--smoke-unit", "2"]
    assert T.main(argv) == 0
    assert json.load(open(B1 / "unit_status.json"))["complete"] is False and len(TK.metrics_lines(B1)) == 2
    assert T.main(argv) == 0                                                                           # the SAME argv: it finds its own state and resumes
    assert json.load(open(B1 / "unit_status.json"))["complete"] is True
    assert TK.diff_ckpt(A, B1, (0, 2, 4)) == []
    assert TK.metrics_lines(A) == TK.metrics_lines(B1) and len(TK.metrics_lines(B1)) == 4
    assert states_equal(final_state(A), final_state(B1)) == []
    n_t = len(list(TK.tensors(final_state(A)["opt"])))
    assert n_t > 100                                                                                   # exp_avg / exp_avg_sq / step of 12 models were compared, not an empty set


@pytest.mark.parametrize("arm", ["ssp_resume_opt_lost", "ssp_resume_lr_restart"])
def test_resume_identity_mutations_go_red(env, monkeypatch, arm):
    A = ss_run(env, "m_straight", monkeypatch, extra=["--smoke-unit", "4"])
    B = env["tmp"] / "m_units"
    argv = TK.ss_argv(env["real"], B, pool="real", **{"--save-steps": "0,2,4"}) + ["--smoke-steps", "4", "--smoke-unit", "2"]
    monkeypatch.setenv(T.ARM_ENV, arm)
    assert T.main(argv) == 0 and T.main(argv) == 0
    assert TK.diff_ckpt(A, B, (2, 4)) != [] or states_equal(final_state(A), final_state(B)) != [], f"{arm}: the resume-identity check stayed GREEN"


def test_resume_rng_state_is_restored_unit_level(env, monkeypatch):
    """The scorer draws nothing from the RNG (the plan is a pure function of seed), so a lost RNG restore cannot show in the parameters of a process-level run; the contract is checked directly."""
    m = env["model"]
    tr = L2.L2Trainer(m, ("s0",), lr=5e-5, warmup=3, weight_decay=0.01, gamma=2.0)
    T.save_state(env["tmp"] / "rs", 1, tr, "id", C.state_sha256(m))
    saved = T.rng_snapshot()
    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(3)
    step, blob = T.latest_complete_state(env["tmp"] / "rs", "id", C.state_sha256(m))
    tr2 = L2.L2Trainer(m, ("s0",), lr=5e-5, warmup=3, weight_decay=0.01, gamma=2.0)
    T.restore_full_state(tr2, blob)
    assert torch.equal(T.rng_snapshot()["torch"], saved["torch"]) and random.getstate() == saved["python"]
    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(3)
    T.restore_full_state(tr2, blob, regress="ssp_resume_rng_lost")
    assert not torch.equal(T.rng_snapshot()["torch"], saved["torch"])                                   # mutation: RNG restore skipped -> RED


_RNG_PROBE = ("import hashlib, random, sys\nsys.path.insert(0, sys.argv[1])\nimport numpy as np\nimport torch\nimport ssp_train as T\n"
              "T.seed_all(int(sys.argv[2]), sys.argv[3] or None)\ns = T.rng_snapshot()\n"
              "print('ZZRNG', hashlib.sha256(repr(s['python']).encode() + s['numpy'][1].tobytes() + s['torch'].numpy().tobytes()).hexdigest())")


def _rng_in_a_new_process(seed, arm=""):
    import subprocess
    r = subprocess.run([sys.executable, "-c", _RNG_PROBE, str(HERE), str(seed), arm], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(HERE))
    assert r.returncode == 0, r.stderr[-800:]
    return [ln.split()[1] for ln in r.stdout.splitlines() if ln.startswith("ZZRNG ")][0]


def test_every_global_rng_is_seeded_so_two_processes_agree_and_the_unseeded_arm_goes_red():
    """G-RESUME runs the straight and the resumed run as SEPARATE processes and compares torch + python + numpy RNG states.  The in-process tests above share one interpreter, so an
    unseeded python / numpy RNG passes them and fails the real gate (2026-12-10, FAIL_22660536f06f).  Two fresh processes with the same seed must agree; another seed must not;
    and the regression arm (torch-only seeding) must differ between two processes with the SAME seed."""
    a, b = _rng_in_a_new_process(5), _rng_in_a_new_process(5)
    assert a == b
    assert _rng_in_a_new_process(6) != a
    assert "ssp_rng_unseeded" in T.REGRESSION_ARMS
    u1, u2 = _rng_in_a_new_process(5, "ssp_rng_unseeded"), _rng_in_a_new_process(5, "ssp_rng_unseeded")
    assert u1 != u2, "ssp_rng_unseeded: two processes agree, so the cross-process RNG check is blind"


def real_units(env, monkeypatch, name, steps="6", state_every="2", unit_steps="2", index=None, pool="real"):
    monkeypatch.setattr(T, "require_token", lambda argv: {"token": "x", "token_sha256": "x", "profile": "x", "binding": None})
    return TK.ss_argv(index or env["real"], env["tmp"] / name, pool=pool, state_every=state_every, unit_steps=unit_steps, **{"--steps": steps, "--save-steps": "0,3,6", "--warmup": "3"})


def test_real_launch_units_resume_and_match_a_straight_run(env, monkeypatch):
    straight = real_units(env, monkeypatch, "L_straight", state_every="0", unit_steps="0")
    assert T.main(straight) == 0
    argv = real_units(env, monkeypatch, "L_units")
    out = Path(argv[argv.index("--out") + 1])
    n = 0
    while True:
        n += 1
        assert T.main(argv) == 0
        if json.load(open(out / "unit_status.json"))["complete"]:
            break
        assert n < 10
    assert n == 3                                                                                       # 6 steps in units of 2
    S0 = Path(straight[straight.index("--out") + 1])
    assert TK.diff_ckpt(S0, out, (0, 3, 6)) == []
    assert TK.metrics_lines(S0) == TK.metrics_lines(out)
    st = sorted(p.name for p in (out / T.STATE_DIR).glob("*.json"))
    assert len(st) <= 2                                                                                 # only the newest two states are kept


def test_resume_refuses_another_argv_trunk_or_device_model_and_skips_a_corrupt_state(env, monkeypatch):
    argv = real_units(env, monkeypatch, "R_ref")
    out = Path(argv[argv.index("--out") + 1])
    assert T.main(argv) == 0                                                                            # unit 1: states at step 2
    other = list(argv)
    other[other.index("--lr") + 1] = "6e-05"
    with pytest.raises(SystemExit, match="different argv"):
        T.main(other)                                                                                   # a resume never changes a lever
    unit = list(argv)
    unit[unit.index("--unit-steps") + 1] = "4"
    assert T.main(unit) == 0                                                                            # the unit length alone MAY change (identity excludes it)
    m = env["model"]
    sha = C.state_sha256(m)
    ident = T.argv_identity(argv)
    assert T.latest_complete_state(out, ident, sha, "cpu") is not None
    with pytest.raises(SystemExit, match="another model|device model"):
        T.latest_complete_state(out, ident, sha, "NVIDIA RTX A5000")                                    # a resume onto another device model is refused (card A1 section 4)
    with pytest.raises(SystemExit, match="different C1 trunk"):
        T.latest_complete_state(out, ident, "0" * 64, "cpu")
    newest = sorted((out / T.STATE_DIR).glob("state_*.pt"))[-1]
    newest.write_bytes(newest.read_bytes()[:-9])                                                        # a torn write
    got = T.latest_complete_state(out, ident, sha, "cpu")
    assert got is None or got[0] < int(newest.stem.split("_")[1])                                       # skipped, never read


def test_a_launch_off_the_pod_device_is_refused(env, monkeypatch):
    argv = real_units(env, monkeypatch, "dev", state_every="0", unit_steps="0")
    argv[argv.index("--device") + 1] = "cuda"
    monkeypatch.setattr(T, "device_model", lambda dev: "NVIDIA L40")
    with pytest.raises(SystemExit, match="pins the shared pod A5000"):
        T.main(argv)


def test_a_real_launch_is_refused_without_a_token_or_under_a_regression_arm(env, monkeypatch):
    with pytest.raises(SystemExit, match="REFUSED"):
        T.main(TK.ss_argv(env["real"], env["tmp"] / "t1"))
    monkeypatch.setenv(T.ARM_ENV, "l2_lr_drift")
    with pytest.raises(SystemExit, match="regression arm"):
        T.main(TK.ss_argv(env["real"], env["tmp"] / "t2"))


# ----------------------------------------------------------------------------------------------------------------------------------------------- 4. OOF reads real tokens only
def test_oof_refuses_an_index_with_a_simscale_row_and_the_ctrl_oofreal_regression_goes_red(env, monkeypatch):
    import ssp_controls as K2
    out = env["tmp"] / "oofsrc"
    assert T.main(TK.ss_argv(env["union"], out, pool="union", **{"--save-steps": "0,2"}) + ["--smoke-steps", "2"]) == 0
    base = ["--runs", str(out), "--ckpt", "dummy.pt", "--ckpt-sha256", TK.SHA, "--calib-table", "dummy.json", "--calib", "baked", "--trunk-precision", "fp32", "--scorer-precision", "fp32",
            "--tf32", "off", "--oof-batch", "4", "--io-threads", "1", "--device", "cpu", "--oof-steps", "0,2"]
    with pytest.raises(SystemExit, match="SimScale"):
        T.main(["oof", "--index", str(env["union"]), "--out", str(env["tmp"] / "oof_u"), *base])         # the guard
    assert T.main(["oof", "--index", str(env["real"]), "--out", str(env["tmp"] / "oof_r"), *base]) == 0
    mr = json.load(open(env["tmp"] / "oof_r" / "oof_meta.json"))
    assert K2.ctrl_oofreal(mr, mr["tokens_sha256"])["pass"]                                             # the real-only OOF carries the real tokens' sha
    assert mr["n"] == 60
    # RED arm: let the SimScale rows into the OOF (the guard bypassed): the OOF holds 95 tokens, CTRL-OOFREAL must FAIL
    assert T.run_oof(["--index", str(env["union"]), "--out", str(env["tmp"] / "oof_leak"), *base], regress="ssp_oof_guard_off") == 0
    ml = json.load(open(env["tmp"] / "oof_leak" / "oof_meta.json"))
    assert ml["n"] == 95 and not K2.ctrl_oofreal(ml, mr["tokens_sha256"])["pass"]
    # and one single SimScale row is enough to move the token sha
    rows = S.read_index(env["real"]) + [r for r in S.read_index(env["union"]) if r["src"] == "simscale"][:1]
    assert S.pool_tokens_sha(rows) != mr["tokens_sha256"]


def relabel_ss(env, tag, fold=None):
    """A copy of the union index whose SimScale parts have their DAC labels flipped (all SimScale rows, or only those of `fold`).  -> the new index path."""
    import shutil
    rows = S.read_index(env["union"])
    root = env["tmp"] / f"relab_{tag}"
    root.mkdir()
    new_rows, done = [], {}
    for r in rows:
        if r["src"] == "simscale":
            f = r["file"]
            if f not in done:
                z = dict(np.load(f))
                m = np.array([str(t) for t in z["token"]])
                sel = np.array([(fold is None) or int(next(x["fold"] for x in rows if x["token"] == t)) == fold for t in m])
                z["tr_dac"] = np.where(sel[:, None], 1.0 - z["tr_dac"], z["tr_dac"]).astype(np.float32)
                q = root / Path(f).name
                np.savez(q, **z)
                done[f] = (q.as_posix(), S.sha256_file(q))
            r = {**r, "file": done[f][0], "sha256": done[f][1]}
        new_rows.append(r)
    out = root / "index.csv"
    import csv as _csv
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=["token", "log", "split", "file", "sha256", "src", "fold", "oos", "frames"], lineterminator=chr(10))
        w.writeheader()
        w.writerows(new_rows)
    return out


def test_simscale_labels_reach_the_loss_nonzero_effect_and_exact_zero_control(env, monkeypatch):
    """argv --pool union -> SimScale rows in the batches -> their labels in the qfocal term -> the models.  Non-zero effect: flipping every SimScale row's DAC label changes the trained models.  Control that must
    read EXACTLY 0: flipping only the SimScale rows of fold 2 leaves the fold-2 model bit-identical (it never learns from fold 2) while the other models move."""
    n = 8
    base = ss_run(env, "rl_base", monkeypatch, index=env["union"], pool="union", n=n, **{"--save-steps": "0,2,8"})
    plan = L2.batch_plan(95, 8, n, 0)
    pool = C.Pool(env["union"])
    visited_f2_ss = [int(i) for idx in plan for i in idx if pool.rows[int(i)]["src"] == "simscale" and int(pool.fold[int(i)]) == 2]
    assert visited_f2_ss, "the fixture's plan must visit a fold-2 SimScale row"
    allflip = ss_run(env, "rl_all", monkeypatch, index=relabel_ss(env, "all"), pool="union", n=n, **{"--save-steps": "0,2,8"})
    A = torch.load(base / "ckpt" / "step00008.pt", weights_only=False)["models"]
    B = torch.load(allflip / "ckpt" / "step00008.pt", weights_only=False)["models"]
    moved = [k for k in A if any(not torch.equal(A[k][x], B[k][x]) for x in A[k])]
    assert moved and "s0/full" in moved                                                                 # non-zero effect on the models
    f2flip = ss_run(env, "rl_f2", monkeypatch, index=relabel_ss(env, "f2", fold=2), pool="union", n=n, **{"--save-steps": "0,2,8"})
    Cm = torch.load(f2flip / "ckpt" / "step00008.pt", weights_only=False)["models"]
    same = {k for k in A if all(torch.equal(A[k][x], Cm[k][x]) for x in A[k])}
    assert {"s0/f2"} <= same                                                                  # the control: EXACTLY zero change for the held-out fold's model
    assert "s0/full" not in same and "s0/f0" not in same                                                # while the models that DO see fold 2 moved


# ----------------------------------------------------------------------------------------------------------------------------------------------- REFe-BCE (PREREG_REFE_BCE): gamma 0.0 is plain BCE; l2_gamma_on swaps the lever back
def test_gamma_zero_is_plain_bce_and_the_flag_reaches_the_loss(env, monkeypatch):
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(7)
    z, y = torch.randn(5, 64, 6, generator=g), torch.rand(5, 64, 6, generator=g)
    got = L2.qfocal_terms(z, y, 0.0)
    want = F.binary_cross_entropy_with_logits(z, y, reduction="none").mean(dim=(0, 1))
    assert torch.equal(got, want)                                                                      # gamma 0: |y - p|^0 = 1, the loss is the mean BCE per row, bit for bit
    assert not torch.equal(L2.qfocal_terms(z, y, 2.0), want)                                           # control: gamma 2 is NOT the BCE
    a = ss_run(env, "g2", monkeypatch, n=4)
    b = ss_run(env, "g0", monkeypatch, n=4, **{"--gamma": "0.0"})
    ba, bb = json.load(open(a / "built.json")), json.load(open(b / "built.json"))
    assert ba["gamma"] == 2.0 and bb["gamma"] == 0.0
    assert TK.diff_ckpt(a, b, (4,)) != []                                                               # the non-zero effect: the lever moves the trained models
    la, lb = TK.metrics_lines(a), TK.metrics_lines(b)
    assert la != lb and all(np.isfinite(v) for ln in lb for v in json.loads(ln).values() if isinstance(v, (int, float)) and not isinstance(v, bool))


def test_l2_gamma_on_under_gamma_zero_reproduces_the_gamma_two_run_exactly(env, monkeypatch):
    """The analytic identity of the BCE regression arm: --gamma 0.0 with l2_gamma_on builds 2.0, so it is bit-identical to the --gamma 2.0 run (every tensor of every model), while --gamma 0.0 alone is not."""
    a = ss_run(env, "id_g2", monkeypatch, n=4)
    b = ss_run(env, "id_g0_on", monkeypatch, n=4, arm="l2_gamma_on", **{"--gamma": "0.0"})
    c = ss_run(env, "id_g0", monkeypatch, n=4, **{"--gamma": "0.0"})
    assert TK.diff_ckpt(a, b, (0, 2, 4)) == [] and TK.metrics_lines(a) == TK.metrics_lines(b)
    assert json.load(open(b / "built.json"))["gamma"] == 2.0 and json.load(open(b / "built.json"))["arm"] == "l2_gamma_on"
    assert TK.diff_ckpt(a, c, (4,)) != []
    monkeypatch.setenv(T.ARM_ENV, "l2_gamma_on")
    with pytest.raises(SystemExit, match="regression arm"):                                              # a launch never runs under it
        T.main(TK.ss_argv(env["real"], env["tmp"] / "no_launch", pool="real", **{"--gamma": "0.0"}))


# ----------------------------------------------------------------------------------------------------------------------------------------------- one-pass OOF (PREREG_REFE_BCE section 2)
def _oof_fixture(env, monkeypatch, tag):
    out = ss_run(env, "src_" + tag, monkeypatch, index=env["union"], pool="union", n=2, **{"--save-steps": "0,2"})
    base = ["--runs", str(out), "--ckpt", "dummy.pt", "--ckpt-sha256", TK.SHA, "--calib-table", "dummy.json", "--calib", "baked", "--trunk-precision", "fp32", "--scorer-precision", "fp32",
            "--tf32", "off", "--oof-batch", "4", "--io-threads", "1", "--device", "cpu"]
    return out, base


def test_one_pass_oof_equals_one_call_per_step_bit_for_bit(env, monkeypatch):
    """`--oof-steps 0,2` in ONE call (one trunk pass) writes the same logits, byte for byte, as the chain's one call per step."""
    import ssp_oof_onepass_check as OC
    out, base = _oof_fixture(env, monkeypatch, "eq")
    for s_ in (0, 2):
        assert T.main(["oof", "--index", str(env["real"]), "--out", str(env["tmp"] / "ps"), *base, "--oof-steps", str(s_)]) == 0
    assert T.main(["oof", "--index", str(env["real"]), "--out", str(env["tmp"] / "op"), *base, "--oof-steps", "0,2"]) == 0
    r = OC.compare_dirs(env["tmp"] / "ps", env["tmp"] / "op", [0, 2])
    assert r["pass"], r["reasons"]
    assert r["n_files"] == 4 and all(f["bit_equal"] and f["n_nonzero"] > 0 for f in r["files"].values())     # s0 and red x steps 0, 2
    assert OC.compare_dirs(env["tmp"] / "op", env["tmp"] / "op", [0, 2])["pass"]                          # control: a dir against itself


def test_one_pass_check_goes_red_on_one_flipped_ulp_a_missing_step_and_a_vacuous_comparison(env, monkeypatch):
    import shutil
    import ssp_oof_onepass_check as OC
    out, base = _oof_fixture(env, monkeypatch, "mut")
    for s_ in (0, 2):
        assert T.main(["oof", "--index", str(env["real"]), "--out", str(env["tmp"] / "ps"), *base, "--oof-steps", str(s_)]) == 0
    assert T.main(["oof", "--index", str(env["real"]), "--out", str(env["tmp"] / "op"), *base, "--oof-steps", "0,2"]) == 0
    assert OC.compare_dirs(env["tmp"] / "ps", env["tmp"] / "op", [0, 2])["pass"]
    mut = env["tmp"] / "op_mut"
    shutil.copytree(env["tmp"] / "op", mut)
    f = sorted(mut.glob("oof_s0_step00002.npy"))[0]
    z = np.load(f)
    flat = z.reshape(-1)
    i = int(np.flatnonzero(flat)[0])
    flat[i] = np.nextafter(flat[i], np.float32(np.inf))                                                  # ONE ulp in ONE logit
    np.save(f, z)
    r = OC.compare_dirs(env["tmp"] / "ps", mut, [0, 2])
    assert not r["pass"] and any("NOT bit-equal" in x for x in r["reasons"]) and r["files"][f.name]["max_abs_diff"] > 0
    miss = env["tmp"] / "op_miss"
    shutil.copytree(env["tmp"] / "op", miss)
    for g_ in miss.glob("oof_*_step00002.npy"):
        g_.unlink()
    assert not OC.compare_dirs(env["tmp"] / "ps", miss, [0, 2])["pass"]                                    # a step the one-pass did not score
    zero = env["tmp"] / "op_zero"
    shutil.copytree(env["tmp"] / "op", zero)
    for g_ in zero.glob("oof_*.npy"):
        np.save(g_, np.zeros_like(np.load(g_)))
    zps = env["tmp"] / "ps_zero"
    shutil.copytree(env["tmp"] / "ps", zps)
    for g_ in zps.glob("oof_*.npy"):
        np.save(g_, np.zeros_like(np.load(g_)))
    rz = OC.compare_dirs(zps, zero, [0, 2])
    assert not rz["pass"] and any("vacuous" in x for x in rz["reasons"])                                    # equal zeros prove nothing


def test_one_pass_check_cli_end_to_end_marker_only_on_pass(env, monkeypatch):
    import ssp_oof_onepass_check as OC
    out, base = _oof_fixture(env, monkeypatch, "cli")
    args = [x for kv in zip(base[::2], base[1::2]) for x in kv]
    argv = [*args, "--index", str(env["real"]), "--steps", "0,2", "--n-tokens", "16", "--out", str(env["tmp"] / "chk"), "--marker", str(env["tmp"] / "OK1")]
    assert OC.main(argv) == 0 and (env["tmp"] / "OK1").is_file()
    rep = json.load(open(env["tmp"] / "chk" / "onepass_check.json"))
    assert rep["pass"] and rep["n_tokens"] == 16 and rep["n_files"] == 4
    # RED arm: the one-pass call is made to disagree by one ulp (a stand-in for a trunk pass that differs): rc 3, NO marker
    real_oof = L2.oof_arrays

    def drifting(model, pool, runs, get_inputs, *, steps_wanted, **kw):
        meta = real_oof(model, pool, runs, get_inputs, steps_wanted=steps_wanted, **kw)
        if len(steps_wanted) > 1:
            f = sorted(Path(kw["out"]).glob("oof_s0_step00002.npy"))[0]
            z = np.load(f)
            flat = z.reshape(-1)
            i = int(np.flatnonzero(flat)[0])
            flat[i] = np.nextafter(flat[i], np.float32(np.inf))
            np.save(f, z)
        return meta
    monkeypatch.setattr(L2, "oof_arrays", drifting)
    argv2 = [*args, "--index", str(env["real"]), "--steps", "0,2", "--n-tokens", "16", "--out", str(env["tmp"] / "chk2"), "--marker", str(env["tmp"] / "OK2")]
    assert OC.main(argv2) == 3 and not (env["tmp"] / "OK2").exists()
    with pytest.raises(SystemExit, match="SimScale"):
        OC.main([*args, "--index", str(env["union"]), "--steps", "0,2", "--n-tokens", "16", "--out", str(env["tmp"] / "chk3")])
    with pytest.raises(SystemExit, match="not empty"):
        OC.main(argv)


if __name__ == "__main__":      # G-SUITE runs this file AS A SCRIPT (ssp_gate.SUITE) and needs rc 0 + the token on stdout
    _rc = pytest.main(["-q", "-p", "no:cacheprovider", __file__])
    if _rc == 0:
        print("ZZSSPTRAIN_PASS")
    sys.exit(int(_rc))
