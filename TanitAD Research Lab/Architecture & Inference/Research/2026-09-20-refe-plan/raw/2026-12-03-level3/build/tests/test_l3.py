"""Level 3 trainer on a tiny synthetic REFe (CPU).  (a) non-zero grads + the zero control, (b) mutation, (c) argv -> built equality, (d) checkpoint round trip, plus trunk/fold/loader controls."""
import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import numpy as np
import pytest
import torch

import l3_train as T3
import l2_common as C
import l2_controls as K
import l2_train as L2
import l3_gate as G
import synth
import tiny3

SHA = G.C1_SHA256
KW = dict(lr=5e-5, lora_lr=5e-5, warmup=50, weight_decay=0.01, lora_weight_decay=0.0, gamma=2.0, micro_batch=2, grad_ckpt=0)


@pytest.fixture(scope="module")
def model():
    return tiny3.tiny_model()


def run3(model, arms=("s0",), steps=2, batch=8, seed=0, regress=None, n_tokens=16, fx=None, trainer_cls=None, **over):
    img, props, Y, fold = fx or K.make_fixture(model, n_tokens)
    kw = {**KW, **over}
    tr = (trainer_cls or T3.L3Trainer)(model, arms, regress=regress, **kw)
    plan = L2.batch_plan(len(Y), batch, steps, seed)
    Yt = {a: torch.from_numpy(L2.red_labels(Y, C.RED_SEED)[0] if C.ARMS[a]["red"] else Y) for a in arms}
    M = []
    for u in range(steps):
        idx = torch.from_numpy(plan[u])
        rec = tr.step(u, img[idx], None, torch.from_numpy(props)[idx], {a: v[idx] for a, v in Yt.items()}, torch.from_numpy(fold)[idx])
        M.append({"step": u + 1, "models": rec, "trunk_grad_abs": max(r.get("frozen_trunk_grad_abs", 0.0) for r in rec.values())})
    return tr, M, plan


def live(tr, M, model, sha_before):
    zg = tr.zero_gradient_probe()
    trunk_ids = {id(p) for p in model.parameters()}
    frozen = {"unchanged": C.state_sha256(model) == sha_before, "optimizer_param_ids_in_trunk": int(sum(id(p) in trunk_ids for o in tr.opts.values() for g in o.param_groups for p in g["params"])),
              "trunk_params_requiring_grad": int(sum(p.requires_grad for p in model.parameters()))}
    n_sc = len(list(tr.members[tr.keys[0]].sc.parameters()))
    return G.live_reasons(M, len(tr.keys), T3.TERMS, zg, frozen, n_sc, None, n_lora=len(tr.members[tr.keys[0]].lora_params()))


# ------------------------------------------------------------------------------------------------ (a)
def test_a_every_lora_and_head_param_gets_a_nonzero_grad_and_the_frozen_trunk_reads_exactly_zero():
    m = tiny3.tiny_model()
    before = C.state_sha256(m)
    tr, M, _ = run3(m, arms=("s0", "red"), steps=2)
    assert len(tr.keys) == 12
    for k, rec in M[0]["models"].items():
        assert not rec.get("skipped"), k
        assert rec["n_lora"] == 2 * 2 * 2 and rec["n_lora_with_grad"] == rec["n_lora"], (k, rec["n_lora_with_grad"], rec["n_lora"])         # depth 2 x (q, v) x (A, B)
        assert rec["lora_grad_abs"] > 0.0 and rec["grad_abs"] > 0.0
        assert all(v > 0.0 for v in rec["head_row_grad_abs"]) and len(rec["head_row_grad_abs"]) == 6
        assert rec["frozen_trunk_grad_abs"] == 0.0                                                        # the control group: EXACTLY 0.0
    assert all(p.grad is None for p in m.parameters())                                                    # unbound: no original (frozen) tensor ever received a gradient
    assert M[0]["trunk_grad_abs"] == 0.0 and M[1]["trunk_grad_abs"] == 0.0
    assert live(tr, M, m, before) == []                                                                   # the gate's own G-LIVE reading of the same records is GREEN
    assert tr.zero_gradient_probe()["all_nonzero"]


def test_a_control_reads_nonzero_when_the_base_trunk_is_armed():
    m = tiny3.tiny_model()
    tr, M, _ = run3(m, arms=("s0",), steps=2, regress="l3_trunk_leak")
    assert max(r["frozen_trunk_grad_abs"] for r in M[0]["models"].values()) > 0.0                        # the control sees the leak (so a 0.0 above is a measurement, not a dead probe)
    assert any("zero control" in x for x in live(tr, M, m, C.state_sha256(m)))


# ------------------------------------------------------------------------------------------------ (b) mutation
def _mutated_trainer_class(old: str, new: str):
    src = (HERE.parent / "l3_train.py").read_text(encoding="utf-8")
    assert src.count(old) == 1, f"the mutation target {old!r} is not in l3_train.py exactly once"
    spec = importlib.util.spec_from_loader("l3_train_mut", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = str(HERE.parent / "l3_train.py")
    sys.modules["l3_train_mut"] = mod                                                                      # dataclasses resolves string annotations through sys.modules
    exec(compile(src.replace(old, new), str(HERE.parent / "l3_train.py"), "exec"), mod.__dict__)
    return mod.L3Trainer


LOSS_ELSE = "else terms.mean()) * w   # L3_LOSS_LINE"


def test_b_unmutated_source_is_green_and_the_mutation_of_the_per_term_loss_line_goes_red():
    m = tiny3.tiny_model()
    ok = _mutated_trainer_class(LOSS_ELSE, LOSS_ELSE)                                                     # identity "mutation": proves the exec route itself is GREEN
    tr, M, _ = run3(m, arms=("s0",), steps=2, trainer_cls=ok)
    assert live(tr, M, m, C.state_sha256(m)) == []
    for new in ("else terms[torch.tensor([0, 1, 2, 4, 5])].mean()) * w   # L3_LOSS_LINE",               # the TTC term DELETED from the loss
                "else (terms * torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 1.0])).mean()) * w   # L3_LOSS_LINE"):   # the EP term's weight zeroed
        bad = _mutated_trainer_class(LOSS_ELSE, new)
        m2 = tiny3.tiny_model()
        tr2, M2, _ = run3(m2, arms=("s0",), steps=2, trainer_cls=bad)
        reasons = live(tr2, M2, m2, C.state_sha256(m2))
        assert reasons and any("score_head row" in x and "NO gradient" in x for x in reasons), reasons[:2]
    # the regression arm baked into the trainer does the same
    m3 = tiny3.tiny_model()
    tr3, M3, _ = run3(m3, arms=("s0",), steps=2, regress="l3_term_dropped")
    assert any("score_head row" in x for x in live(tr3, M3, m3, C.state_sha256(m3)))


def test_b_zero_lora_grad_goes_red_when_adapters_are_outside_the_optimiser():
    m = tiny3.tiny_model()
    tr, M, _ = run3(m, arms=("s0",), steps=2, regress="l3_lora_dropped")
    reasons = live(tr, M, m, C.state_sha256(m))
    assert any("ZG" in x for x in reasons), reasons[:3]                                                   # Adam never allocated their state


# ------------------------------------------------------------------------------------------------ trunk path
def test_trunk_ctx_without_ckpt_is_the_level2_function_and_grad_ckpt_changes_nothing():
    m = tiny3.tiny_model()
    img = K.make_fixture(m, 4)[0]
    with torch.no_grad():
        a = C.trunk_visual_ctx(m, img)
        b = T3.trunk_ctx(m, img, None, False)
    assert torch.equal(a, b)
    outs = {}
    for gc in (False, True):
        mb = T3.Member(m, T3.Bank(m), False, "cpu")
        mb.bind()
        ctx = T3.trunk_ctx(m, img, None, gc)
        ctx.square().sum().backward()
        outs[gc] = (ctx.detach(), [p.grad.clone() for p in mb.lora_params()])
        mb.unbind()
    assert torch.allclose(outs[False][0], outs[True][0], atol=1e-6)
    assert all(torch.allclose(x, y, atol=1e-5, rtol=1e-4) for x, y in zip(outs[False][1], outs[True][1]))


def test_micro_batch_accumulation_equals_the_full_batch_and_grad_ckpt_is_arithmetic_neutral():
    m1, m2, m3 = tiny3.tiny_model(), tiny3.tiny_model(), tiny3.tiny_model()
    fx = K.make_fixture(m1, 16)
    a, _, _ = run3(m1, steps=1, fx=fx, micro_batch=8)
    b, _, _ = run3(m2, steps=1, fx=fx, micro_batch=1)
    c, _, _ = run3(m3, steps=1, fx=fx, micro_batch=2, grad_ckpt=1)
    for k in a.keys:
        sa, sb, sc = a.members[k].state(), b.members[k].state(), c.members[k].state()
        for part in ("scorer", "lora"):
            assert all(torch.allclose(sa[part][n], sb[part][n], atol=2e-6, rtol=1e-4) for n in sa[part]), (k, part)
            assert all(torch.allclose(sa[part][n], sc[part][n], atol=2e-6, rtol=1e-4) for n in sa[part]), (k, part, "ckpt")


def test_the_trunk_function_actually_changes_and_the_base_is_restored():
    m = tiny3.tiny_model()
    sha = C.state_sha256(m)
    orig_scene, orig_A = m.scene_proj, [mod.A for _, mod in T3.lora_modules(m)]
    tr, _, _ = run3(m, arms=("s0",), steps=3, lr=5e-3, lora_lr=5e-3, warmup=1)
    assert C.state_sha256(m) == sha and m.scene_proj is orig_scene and all(mod.A is a for (_, mod), a in zip(T3.lora_modules(m), orig_A))
    img = K.make_fixture(m, 4)[0]
    mb = tr.members["s0/full"]
    with torch.no_grad():
        c1 = T3.trunk_ctx(m, img, None, False)
        mb.bind()
        l3 = T3.trunk_ctx(m, img, None, False)
        mb.unbind()
    assert not torch.equal(c1, l3)                                                                        # a trained member's trunk output differs from C1's
    assert all(not torch.equal(p.detach(), a.detach()) for p, a in zip(mb.lora_params(), [x for _, A, B in tr.bank.orig for x in (A, B)]))


# ------------------------------------------------------------------------------------------------ fold / sharing
def test_held_out_fold_never_updates_its_model_through_any_weight_and_a_shared_lora_leaks():
    m = tiny3.tiny_model()
    img, props, Y, fold = K.make_fixture(m, 16)
    Y2 = Y.copy()
    Y2[fold == 2] = 1.0 - Y2[fold == 2]

    def final(regress, Yx):
        mm = tiny3.tiny_model()
        tr, _, _ = run3(mm, arms=("s0",), steps=2, regress=regress, fx=(img, props, Yx, fold))
        return tr
    a, b = final(None, Y), final(None, Y2)
    for k in a.keys:
        sa, sb = a.members[k].state(), b.members[k].state()
        same = all(torch.equal(sa["lora"][n], sb["lora"][n]) for n in sa["lora"]) and all(torch.equal(sa["scorer"][n], sb["scorer"][n]) for n in sa["scorer"])
        assert same == (k == "s0/f2"), (k, same)                                                         # ONLY the fold-2 model is untouched, adapters included
    a, b = final("l3_lora_shared", Y), final("l3_lora_shared", Y2)                                      # regression: adapters aliased across models
    assert not all(torch.equal(a.members["s0/f2"].state()["lora"][n], b.members["s0/f2"].state()["lora"][n]) for n in a.members["s0/f2"].state()["lora"])


def test_ctrl_pass_interleaved_members_equal_independent_single_member_runs_and_the_regression_is_red():
    def check(regress):
        m = tiny3.tiny_model()
        img, props, Y, fold = K.make_fixture(m, 16)
        tr, _, plan = run3(m, arms=("s0",), steps=2, regress=regress, fx=(img, props, Y, fold))
        bad = []
        for key in ("s0/f0", "s0/f3", "s0/full"):
            mk = "full" if key.endswith("full") else int(key[-1])
            ref = T3.reference_single_member(tiny3.tiny_model(), "s0", mk, steps=2, plan=plan, get_inputs=lambda idx: (img[torch.from_numpy(idx)], None), Y_arm=Y, tok_fold_all=fold, pool_props=props, **KW)
            got = tr.members[key].state()
            if not all(torch.equal(got["lora"][n], ref["lora"][n]) for n in ref["lora"]) or not all(torch.equal(got["scorer"][n], ref["scorer"][n]) for n in ref["scorer"]):
                bad.append(key)
        return bad
    assert check(None) == []
    assert check("l3_lora_shared") != []


def test_a_fold_leak_regression_trains_the_held_out_fold():
    m = tiny3.tiny_model()
    tr, M, _ = run3(m, arms=("s0",), steps=1, regress="l2_fold_leak")
    assert all(r["n_tok"] == 8 for r in M[0]["models"].values())


# ------------------------------------------------------------------------------------------------ (c) argv -> built, (d) checkpoint
@pytest.fixture()
def env(tmp_path, monkeypatch):
    idx = synth.make_pool_index(tmp_path / "pool", n_logs=10, n_tok=6)
    model = tiny3.tiny_model()
    monkeypatch.setattr(C, "load_c1", lambda ckpt, sha, device="cpu", test_cfg=None: (model, {}))
    h, w = model.cfg.img_h, model.cfg.img_w

    def fake_inputs(pool, hw, calib, mode, threads):
        def get(idx_):
            return torch.from_numpy(np.stack([np.random.default_rng(int(i)).random((4, 3, h, w), dtype=np.float32) for i in idx_])), None     # per-TOKEN images
        return get
    monkeypatch.setattr(L2, "make_get_inputs", fake_inputs)
    monkeypatch.delenv(T3.ARM_ENV, raising=False)
    monkeypatch.delenv("L3_DRY_ROWS", raising=False)
    return {"idx": idx, "model": model, "tmp": tmp_path}


def argv_for(env, out, arms="s0,red", seed=0, **over):
    a = {"--index": str(env["idx"]), "--ckpt": "dummy.pt", "--ckpt-sha256": SHA, "--calib-table": "dummy.json", "--calib": "baked", "--out": str(out), "--seed": str(seed), "--arms": arms,
         "--steps": "2000", "--lr": "5e-05", "--lora-lr": "5e-05", "--warmup": "50", "--weight-decay": "0.01", "--lora-weight-decay": "0.0", "--train-scene-proj": "0", "--batch": "8",
         "--micro-batch": "2", "--grad-ckpt": "0", "--gamma": "2.0", "--save-steps": "0,250,500,1000,2000", "--red-seed": "20261127", "--trunk-precision": "fp32", "--scorer-precision": "fp32",
         "--tf32": "off", "--io-threads": "1", "--device": "cpu", "--state-every": "40", "--unit-steps": "80"}
    a.update(over)
    return [x for kv in a.items() for x in kv]


def run_main(env, name, monkeypatch, mode="--build-only", arm=None, arms="s0,red", save="0,250,500,1000,2000", **over):
    out = env["tmp"] / name
    argv = argv_for(env, out, arms, **over)
    argv += ["--build-only"] if mode == "--build-only" else ["--smoke-steps", "2"]
    if mode != "--build-only":
        argv[argv.index("--save-steps") + 1] = "0,2"
    if arm:
        monkeypatch.setenv(T3.ARM_ENV, arm)
    assert T3.main(argv) == 0
    return out, argv


def dvb(env, out, argv, extra=()):
    prof = dict(G.profiles()["refe_level3_s0red"], registered_lora={"lora_rank": 2, "lora_placement": ["q", "v"]})          # the TINY model's adapters (rank 2); the real card says rank 32
    ns = T3.build_train_parser().parse_args(argv)
    rows = list(csv.DictReader(open(env["idx"])))
    return G.dvb_reasons(prof, ns, json.load(open(out / "built.json")), [r["log"] for r in rows], len(rows), T3, extra)


LEVERS = {"--lr": "6e-05", "--lora-lr": "3e-05", "--lora-weight-decay": "0.5", "--train-scene-proj": "0", "--micro-batch": "2", "--grad-ckpt": "0", "--weight-decay": "0.5", "--warmup": "20",
          "--gamma": "1.0", "--batch": "4", "--state-every": "20", "--unit-steps": "40"}


def test_c_every_flag_reaches_the_built_model_and_a_wrong_value_is_caught(env, monkeypatch):
    over = {"--lr": "3e-05", "--lora-lr": "7e-05", "--lora-weight-decay": "0.02", "--train-scene-proj": "1", "--micro-batch": "4", "--grad-ckpt": "1", "--weight-decay": "0.02", "--warmup": "10",
            "--gamma": "1.5", "--batch": "8", "--state-every": "30", "--unit-steps": "60"}
    out, argv = run_main(env, "b1", monkeypatch, **over)
    b = json.load(open(out / "built.json"))
    assert (b["lr"], b["lora_lr"], b["lora_weight_decay"], b["train_scene_proj"], b["micro_batch"], b["grad_ckpt"], b["weight_decay"], b["warmup"], b["gamma"]) == (3e-05, 7e-05, 0.02, 1, 4, 1, 0.02, 10, 1.5)
    assert (b["state_every"], b["unit_steps"]) == (30, 60)
    assert b["lora_rank"] == 2 and b["lora_placement"] == ["q", "v"] and b["n_lora_modules"] == 2 * b["backbone_depth"] and b["base_trunk_params_requiring_grad"] == 0
    assert all(v > 0 for v in b["n_scene_params_in_optimizer_per_model"].values()) and not b["lora_tensors_shared_across_models"]
    assert dvb(env, out, argv) == []
    for flag, bad in LEVERS.items():                                                                      # a wrong argv value, against the same built record, is caught for EVERY Level 3 lever
        a2 = list(argv)
        assert a2[a2.index(flag) + 1] != bad
        a2[a2.index(flag) + 1] = bad
        assert dvb(env, out, a2), flag


@pytest.mark.parametrize("arm", ["l3_lora_lr_drift", "l3_lora_wd_drift", "l3_scene_flag_ignored", "l3_ckpt_flag_ignored", "l3_lora_shared", "l3_trunk_leak", "l3_state_every_ignored", "l3_unit_steps_ignored", "l2_lr_drift", "l2_wd_off", "l2_gamma_off", "l2_warmup_off"])
def test_c_dvb_regression_arms_turn_it_red(env, monkeypatch, arm):
    over = {"--train-scene-proj": "1", "--grad-ckpt": "1", "--lora-weight-decay": "0.0"}
    out, argv = run_main(env, "r_" + arm, monkeypatch, arm=arm, **over)
    assert dvb(env, out, argv), f"{arm}: G-DVB stayed GREEN"


def test_c_unmodified_build_is_green_and_every_parser_dest_has_a_dvb_entry_and_a_config_field(env, monkeypatch):
    out, argv = run_main(env, "ok", monkeypatch)
    assert dvb(env, out, argv) == []
    dests = {x.dest for x in T3.build_train_parser()._actions if x.dest != "help"}
    assert dests == set(G.DVB) and {f.name for f in __import__("dataclasses").fields(T3.L3Config)} == dests
    assert any("no G-DVB entry" in x for x in dvb(env, out, argv, extra=("undeclared_new_lever",)))


def test_c_registered_rank_32_on_qv_is_enforced_by_the_gate(env, monkeypatch):
    out, argv = run_main(env, "rk", monkeypatch)
    prof = G.profiles()["refe_level3_s0red"]                                                              # the REAL registered placement: rank 32 on Q and V of every block
    ns = T3.build_train_parser().parse_args(argv)
    rows = list(csv.DictReader(open(env["idx"])))
    assert any("LoRA placement" in x for x in G.dvb_reasons(prof, ns, json.load(open(out / "built.json")), [r["log"] for r in rows], len(rows), T3))      # a rank-2 build is RED


def test_c_every_flag_is_required():
    argv = argv_for({"idx": "x"}, "o")
    for i in range(0, len(argv), 2):
        with pytest.raises(SystemExit):
            T3.build_train_parser().parse_args(argv[:i] + argv[i + 2:])


def test_d_checkpoint_round_trip_step0_is_c1_and_trained_step_reloads_exactly(env, monkeypatch):
    out, argv = run_main(env, "ck", monkeypatch, mode="smoke", arms="s0", **{"--train-scene-proj": "1"})
    p = json.load(open(out / "probe.json"))
    assert p["max_abs_param_loaded_vs_memory"] == 0.0 and p["max_abs_lora_loaded_vs_memory"] == 0.0 and p["max_abs_param_step0_vs_c1"] == 0.0 and p["max_abs_lora_step0_vs_c1"] == 0.0
    assert p["max_abs_logit_loaded_vs_memory"] <= G.EVAL_LOGIT_TOL and p["max_abs_logit_step0_vs_c1"] <= G.EVAL_LOGIT_TOL
    prof = G.profiles()["refe_level3_s0"]
    r0 = SimpleNamespace(returncode=0, stdout="", stderr="")
    assert G.check_eval(prof, out, r0)["status"] == "PASS"
    blob = torch.load(out / "ckpt" / "step00002.pt", weights_only=False)
    assert blob["format"] == "l3-v1" and set(blob["models"]) == {f"s0/f{i}" for i in range(5)} | {"s0/full"}
    st = blob["models"]["s0/full"]
    m = env["model"]
    mb = T3.Member(m, T3.Bank(m), True, "cpu")
    mb.load_state(st)
    again = mb.state()
    assert all(torch.equal(again["lora"][n], st["lora"][n]) for n in st["lora"]) and all(torch.equal(again["scorer"][n], st["scorer"][n]) for n in st["scorer"])
    assert any(not torch.equal(st["lora"][n], torch.load(out / "ckpt" / "step00000.pt", weights_only=False)["models"]["s0/full"]["lora"][n]) for n in st["lora"])     # the adapters MOVED


@pytest.mark.parametrize("arm", ["l3_ckpt_lora_lost", "l2_eval_loads_c1"])
def test_d_eval_regression_arms_turn_it_red(env, monkeypatch, arm):
    out, _ = run_main(env, "e_" + arm, monkeypatch, mode="smoke", arms="s0", arm=arm)
    r0 = SimpleNamespace(returncode=0, stdout="", stderr="")
    assert G.check_eval(G.profiles()["refe_level3_s0"], out, r0)["status"] == "FAIL"


def test_d_ckpt_determinism_and_its_regression(env, monkeypatch):
    a, _ = run_main(env, "c_a1", monkeypatch, mode="smoke", arms="s0")
    b, _ = run_main(env, "c_a2", monkeypatch, mode="smoke", arms="s0")
    keys = sorted(torch.load(a / "ckpt" / "step00002.pt", weights_only=False)["models"])
    assert all(G._state_sha(a / "ckpt" / "step00002.pt", k) == G._state_sha(b / "ckpt" / "step00002.pt", k) for k in keys)
    c, _ = run_main(env, "c_n1", monkeypatch, mode="smoke", arms="s0", arm="l2_ckpt_nondet")
    d, _ = run_main(env, "c_n2", monkeypatch, mode="smoke", arms="s0", arm="l2_ckpt_nondet")
    assert any(G._state_sha(c / "ckpt" / "step00002.pt", k) != G._state_sha(d / "ckpt" / "step00002.pt", k) for k in keys)


def test_live_through_the_real_entry_point_is_green_and_its_regressions_red(env, monkeypatch):
    def live_of(name, arm=None, arms="s0"):
        out, argv = run_main(env, name, monkeypatch, mode="smoke", arms=arms, arm=arm)
        M = [json.loads(x) for x in open(out / "metrics.jsonl")]
        cf, b = json.load(open(out / "ctrl_frozen.json")), json.load(open(out / "built.json"))
        ns = T3.build_train_parser().parse_args(argv)
        exp = G.expected_ntok(list(csv.DictReader(open(env["idx"]))), ns, T3)
        return G.live_reasons(M, b["n_models"], G.profiles()["refe_level3_s0"]["live_terms"], cf["zg"], cf["frozen"], b["n_scorer_param_tensors"], exp, n_lora=b["n_lora_tensors_per_model"])
    assert live_of("lv_ok") == []
    for arm in ("l3_trunk_leak", "l3_lora_dropped", "l3_term_dropped", "l2_fold_leak", "l2_row_dropped"):
        monkeypatch.delenv(T3.ARM_ENV, raising=False)
        assert live_of("lv_" + arm, arm=arm), f"{arm}: G-LIVE stayed GREEN"


def test_a_real_launch_is_refused_without_a_token_and_under_a_regression_arm(env, monkeypatch):
    monkeypatch.delenv(T3.TOKEN_ENV, raising=False)
    argv = argv_for(env, env["tmp"] / "launch")
    with pytest.raises(SystemExit, match="REFUSED"):
        T3.main(argv)
    monkeypatch.setenv(T3.ARM_ENV, "l3_term_dropped")
    with pytest.raises(SystemExit, match="REFUSED"):
        T3.main(argv)


# ------------------------------------------------------------------------------------------------ OOF through each fold model's own trunk
def test_oof_scores_each_token_by_its_own_fold_models_lora_and_step0_is_c1(env, monkeypatch):
    out, argv = run_main(env, "oofrun", monkeypatch, mode="smoke", arms="s0,red")
    m = env["model"]
    pool = C.Pool(env["idx"])
    get = L2.make_get_inputs(pool, (32, 32), None, "baked", 1)
    oo = env["tmp"] / "oof"
    meta = T3.oof_arrays(m, pool, [str(out)], get, oof_batch=4, device="cpu", trunk_precision="fp32", scorer_precision="fp32", out=oo, steps_wanted={0, 2})
    assert meta["arms"] == ["red", "s0"] and meta["steps"] == [0, 2]
    z0 = np.load(oo / "oof_s0_step00000.npy")
    assert (z0 == np.load(oo / "oof_red_step00000.npy")).all()                                           # identity step: one C1 pass copied to every arm
    idx = np.arange(5)
    img, cal = get(idx)
    with torch.no_grad():
        ref = m.score_trajectories(torch.from_numpy(pool.props[idx]), C.trunk_visual_ctx(m, img)).numpy()
    assert np.abs(z0[idx] - ref).max() < 1e-5
    blob = torch.load(out / "ckpt" / "step00002.pt", weights_only=False)["models"]
    z2 = np.load(oo / "oof_s0_step00002.npy")
    for t in (0, 7, 13, 29, 41):
        f = int(pool.fold[t])
        mb = T3.Member(m, T3.Bank(m), False, "cpu")
        mb.load_state(blob[f"s0/f{f}"])
        img_t, _ = get(np.array([t]))
        mb.bind()
        with torch.no_grad():
            z = mb.sc(torch.from_numpy(pool.props[[t]]), T3.trunk_ctx(m, img_t, None, False).float()).numpy()
        mb.unbind()
        assert np.abs(z2[t] - z[0]).max() < 1e-5, t
    assert np.abs(z2 - z0).max() > 0.0                                                                    # the trained fold models differ from C1


if __name__ == "__main__":      # G-SUITE runs this file AS A SCRIPT (`python test_l3.py --fast`, l3_gate.SUITE) and needs rc 0 + the token on stdout
    _rc = pytest.main(["-q", "-p", "no:cacheprovider", __file__])
    if _rc == 0:
        print("ZZL3_PASS")
    sys.exit(int(_rc))
