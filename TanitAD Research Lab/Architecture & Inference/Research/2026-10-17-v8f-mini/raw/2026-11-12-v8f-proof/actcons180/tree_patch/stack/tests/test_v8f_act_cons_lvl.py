"""ACTCONS level 1 (card PREREG_V8F_PROOF_ADD180, draft): the LEVEL-1 probe form of the ADD157 action-consistency term under `--act-cons-level 1`, its G-DVB entry and regression arms,
and the identity of the default (level 2) with the ADD157 trainer.

Tiny synthetic world on CPU. Every reach test has a control that must read EXACTLY 0.0; the two lines that make the level-1 term reach the loss (the level-1 total line in
``act_cons_lvl.apply_act_cons`` and the loop's call in ``v8f_mini_train.py``) each have a mutation test that deletes the line and must go RED."""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "stack", REPO / "taniteval", REPO / "stack" / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from tanitad.models import act_cons_lvl as ACLV  # noqa: E402
from tanitad.models import act_cons_rh as ACR  # noqa: E402
from tanitad.models import v8f_mini as M  # noqa: E402
import v8f_mini_train as TR  # noqa: E402

torch.set_num_threads(1)
TRAINER = REPO / "stack" / "scripts" / "v8f_mini_train.py"
LVL_SRC = REPO / "stack" / "tanitad" / "models" / "act_cons_lvl.py"
#: the ADD157 trainer (72d85ede) for the identity tests: env ADD157_TRAINER, else the dev-box build copy (v8proof/actcons_rh/tree_patch), else the pod's tree_a157 (v8proof/a157/tree_a157)
_CANDS = [os.environ.get("ADD157_TRAINER", ""), str(REPO.parent.parent / "actcons_rh" / "tree_patch" / "stack" / "scripts" / "v8f_mini_train.py"),
          str(REPO.parent.parent / "a157" / "tree_a157" / "stack" / "scripts" / "v8f_mini_train.py")]
BASE_TRAINER = Path(next((c for c in _CANDS if c and os.path.isfile(c)), _CANDS[1]))
BASE = ["--synthetic", "--batch", "16", "--d", "32", "--n-q", "2", "--kin-mode", "yaw", "--seed", "5", "--arm", "M2b", "--threads", "1", "--warmup", "2", "--hmax", "16"]
W = "0.1"


def _probe(tmp, name="probe.pt", level=1, sign=1.0):
    width = M.V8FMiniConfig().wm_dim
    w = torch.randn(width, generator=torch.Generator().manual_seed(3)) * sign
    meta = {"base_sha256": None, "note": "test"}
    if level is not None:
        meta["level"] = level
    p = str(tmp / name)
    return p, ACR.save_probe(p, w, 5.0 * sign, meta)


def _on(tmp, probe=None, sha=None, level="1", extra=()):
    if probe is None:
        probe, sha = _probe(tmp)
    lv = ["--act-cons-level", level] if level is not None else []
    return BASE + ["--w-act-cons", W, "--act-cons-probe", probe, "--act-cons-probe-sha256", sha] + lv + list(extra)


def _run(argv, out):
    return TR.main(argv + ["--out", str(out)])


def _refused(argv, out, needle):
    with pytest.raises(SystemExit) as e:
        _run(argv, out)
    msg = str(e.value)
    assert "ZZDVB-REFUSEDZZ" in msg and needle in msg, msg
    return msg


def _tiny():
    cfg = M.V8FMiniConfig(d=32, n_q=2, hmax=16, wm="b", kin_mode="yaw")
    torch.manual_seed(0)
    return cfg, M.V8FMini(cfg, M.P10Prior.synthetic(0))


# ------------------------------------------------------------------ flag -> loss trace (the selfcheck runs the loop's own apply call)
def test_l1_selfcheck_reach_zeros_and_control(tmp_path):
    assert _run(_on(tmp_path) + ["--selfcheck-only", "--steps", "3"], tmp_path / "r") == 0
    sc = json.load(open(tmp_path / "r" / "selfcheck.json"))
    p = sc["act_cons_probe"]
    assert p["pass"] and p["n_valid"] > 0 and p["term"] > 0
    assert p["grad_norm_predictor_L1"] > 0.0 and p["grad_norm_act_embed"] > 0.0, p
    assert "grad_norm_predictor_L2" not in p and "grad_norm_macro_L2" not in p
    assert p["grad_abs_sum_elsewhere"] == 0.0                       # EXACTLY 0.0 on every other parameter (level-2 predictor, macro encoders, encoders, projection, heads)
    assert p["control_all_invalid_term"] == 0.0 and p["control_all_invalid_has_graph"] is False
    assert abs(p["total_diff"] - p["w_x_term"]) <= 1e-4 * abs(p["w_x_term"]) + 1e-5 and p["w_x_term"] != 0.0
    rec = sc["act_cons"]
    assert rec["level"] == 1 and rec["l1_k"] == 10 and rec["probe_level"] == 1 and rec["starts"] == [0, 2, 4] and rec["reads"] == [[6, 1.2], [10, 2.0]]
    lv = sc["levers"]
    assert lv["act_cons_level"] == 1 and lv["w_act_cons"] == float(W) and lv["act_cons_probe_sha256"] == p["probe_sha256"] and lv["dagger_p"] == 0.0


def test_l1_term_reaches_only_level1_predictor_and_act_embed():
    cfg, model = _tiny()
    g = torch.Generator().manual_seed(4)
    B, F = 6, 16
    adapt = torch.randn(B, F, 3, cfg.d, generator=g)
    batch = {"act": torch.randn(B, F, 2, generator=g), "p10f": torch.full((B, F, 8), 10.0), "frame_ok": torch.ones(B, F, dtype=torch.bool), "ac_gap": torch.full((B, F), 20.0)}
    probe = {"w": torch.randn(cfg.wm_dim, generator=g), "b": 1.0, "sha256": "t", "path": "t", "meta": {"level": 1}}
    model.zero_grad(set_to_none=True)
    r = ACLV.act_cons_term(model, adapt.requires_grad_(True), batch, ACR.draw_offsets(0, 0, B, 1.5), 1.5, probe, 1)
    r["term"].backward()
    st = model.wm.stack
    gs = lambda ps: float(sum((q.grad.abs().sum() for q in ps if q.grad is not None), torch.zeros(())))   # noqa: E731
    assert gs(st.predictors[0].parameters()) > 0.0 and gs(st.act_embed.parameters()) > 0.0
    assert gs(st.predictors[1].parameters()) == 0.0 and gs(st.macro_encoders.parameters()) == 0.0 and gs(st.encoders.parameters()) == 0.0
    ids = {id(q) for m_ in (st.predictors[0], st.act_embed) for q in m_.parameters()}
    assert gs([q for q in model.parameters() if id(q) not in ids]) == 0.0
    assert adapt.grad is None                                        # the start state is detached: no gradient into the adapter tokens


def test_l1_train_logs_and_summary(tmp_path):
    assert _run(_on(tmp_path) + ["--steps", "3", "--log-every", "1"], tmp_path / "r") == 0
    rows = [json.loads(x) for x in open(tmp_path / "r" / "train_log.jsonl")]
    assert all("act_cons" in r and "act_cons_n" in r for r in rows) and any(r["act_cons_n"] > 0 for r in rows)
    sm = json.load(open(tmp_path / "r" / "summary.json"))
    assert sm["act_cons_level"] == 1 and sm["w_act_cons"] == float(W) and sm["act_cons_n_valid"] > 0 and sm["act_cons_term_mean"] > 0


# ------------------------------------------------------------------ the default (level 2) = ADD157
def test_level2_dispatch_equals_add157_bit_for_bit():
    cfg, model = _tiny()
    g = torch.Generator().manual_seed(6)
    B, F = 6, 16
    batch = {"act": torch.randn(B, F, 2, generator=g), "p10f": torch.full((B, F, 8), 10.0), "frame_ok": torch.ones(B, F, dtype=torch.bool), "ac_gap": torch.full((B, F), 20.0)}
    adapt = torch.randn(B, F, 3, cfg.d, generator=g)
    probe = {"w": torch.randn(cfg.wm_dim, generator=g), "b": 1.0, "sha256": "t", "path": "t", "meta": {}}
    d = ACR.draw_offsets(0, 0, B, 1.5)
    res = []
    for fn in (lambda T: ACR.apply_act_cons(T, model, {"adapt": adapt}, batch, 0.1, d, 1.5, probe),
               lambda T: ACLV.apply_act_cons(T, model, {"adapt": adapt}, batch, 0.1, d, 1.5, probe, 2)):
        model.zero_grad(set_to_none=True)
        T = {"total": torch.zeros((), requires_grad=True) * 1.0}
        fn(T)
        T["total"].backward()
        res.append((float(T["total"]), [None if q.grad is None else q.grad.clone() for q in model.parameters()]))
    assert res[0][0] == res[1][0]
    assert all((a_ is None and b_ is None) or torch.equal(a_, b_) for a_, b_ in zip(res[0][1], res[1][1]))


def _load_trainer(path, name):
    m = types.ModuleType(name)
    m.__file__ = str(TRAINER)
    exec(compile(open(path, encoding="utf-8").read(), str(TRAINER), "exec"), m.__dict__)
    return m


@pytest.mark.skipif(not BASE_TRAINER.is_file(), reason="the ADD157 trainer copy is not beside this build (set ADD157_TRAINER)")
@pytest.mark.parametrize("arm", ["off", "level2"])
def test_default_trainer_identity_with_add157(tmp_path, arm):
    """W 0 (off) and W > 0 at the default level: the new trainer's checkpoint equals the ADD157 trainer's bit for bit (20 steps; identity180.py runs 100 steps x 3 shapes)."""
    argv = BASE + ["--steps", "20", "--log-every", "10"]
    if arm == "level2":
        p, sha = _probe(tmp_path, level=None)
        argv += ["--w-act-cons", W, "--act-cons-probe", p, "--act-cons-probe-sha256", sha]
    sd = {}
    for tag, path in (("base", BASE_TRAINER), ("new", TRAINER)):
        o = tmp_path / tag
        assert _load_trainer(path, f"t_{tag}").main(argv + ["--out", str(o)]) == 0
        sd[tag] = torch.load(o / "ckpt_last.pt", map_location="cpu", weights_only=False)["model"]
    assert sd["base"].keys() == sd["new"].keys()
    for k in sd["base"]:
        assert torch.equal(sd["base"][k], sd["new"][k]), k


# ------------------------------------------------------------------ G-DVB: each regression arm must make the gate FAIL
def test_g8_level_declared_with_w0_refused(tmp_path):
    _refused(BASE + ["--act-cons-level", "1", "--selfcheck-only"], tmp_path / "r", "act_cons_level 1 declared with --w-act-cons 0")


def test_g9_probe_of_other_level_refused(tmp_path):
    p, sha = _probe(tmp_path, "l2.pt", level=None)                    # an ADD157-style probe (no level key) at level 1
    _refused(_on(tmp_path, p, sha, "1", ["--selfcheck-only"]), tmp_path / "r1", "needs a level-1 probe")
    p, sha = _probe(tmp_path, "l1.pt", level=1)                       # a level-1 probe at level 2
    _refused(_on(tmp_path, p, sha, "2", ["--selfcheck-only"]), tmp_path / "r2", "needs a level-2 probe")


def test_g10_declared_level_differs_from_built_refused():
    cfg, model = _tiny()
    a = SimpleNamespace(w_act_cons=0.1, act_cons_max=1.5, act_cons_probe="x", act_cons_probe_sha256="y", act_cons_level=1, ego_perturb_p=0.0, dagger_p=0.0, recover_p=0.0, t2_bank_p=0.0,
                        encoder="cache", wm_only=False, wm_windows="train")
    rec2 = {"w_act_cons": 0.1, "act_cons_max": 1.5, "act_cons_probe": "x", "act_cons_probe_sha256": "y", "starts": ACR.valid_starts(cfg.hmax), "l2_k": ACR.L2_K, "level": 2,
            "probe_width": cfg.wm_dim, "probe_base_sha256": None, "start_state_detached": True, "probe_is_parameter": False}
    bad = TR.bad_act_cons(a, cfg, model, {"act_cons": rec2})
    assert any("declared level 1" in x for x in bad), bad
    rec1 = dict(rec2, level=1, l1_k=ACLV.L1_K, probe_level=1)
    rec1.pop("l2_k")
    assert TR.bad_act_cons(a, cfg, model, {"act_cons": rec1}) == []      # the matching level-1 record passes: the refusal above is the level clause
    a.act_cons_level = 2
    assert any("expected level 2" in x for x in TR.bad_act_cons(a, cfg, model, {"act_cons": rec1}))


def test_g11_flag_without_entry_refused(tmp_path, monkeypatch):
    fc = dict(TR.FLAG_CHECKS)
    assert fc["act_cons_level"] == "data:act_cons"
    fc.pop("act_cons_level")
    monkeypatch.setattr(TR, "FLAG_CHECKS", fc)
    _refused(BASE + ["--selfcheck-only"], tmp_path / "r", "flags without a declared-vs-built entry")


# ------------------------------------------------------------------ mutations: delete ONE line, the check must go RED
def _mutated_module(src_path, old, name):
    txt = src_path.read_text(encoding="utf-8")
    assert txt.count(old) == 1, old
    mod = types.ModuleType(name)
    mod.__file__ = str(src_path)
    exec(compile(txt.replace(old, ""), str(src_path), "exec"), mod.__dict__)
    return mod


def test_mutation_l1_total_line_red(tmp_path, monkeypatch):
    mut = _mutated_module(LVL_SRC, '    T["total"] = before + w * r["term"]                                              # <- the level-1 line the mutation test deletes\n', "aclv_mut")
    monkeypatch.setattr(TR, "ACLV", mut)
    _refused(_on(tmp_path) + ["--selfcheck-only"], tmp_path / "r", "ZZACT-CONS-NOT-APPLIEDZZ")


def test_mutation_loop_call_red(tmp_path):
    line = "                    ACLV.apply_act_cons(T, model, out, b, a.w_act_cons, d_ac, a.act_cons_max, probe_ac, a.act_cons_level)   # <- the loop's level-1 call (a mutation deletes it: the guard below goes RED)\n"
    mut = _mutated_module(TRAINER, line, "trainer_mut")
    with pytest.raises(SystemExit) as e:
        mut.main(_on(tmp_path) + ["--steps", "2", "--out", str(tmp_path / "r")])
    assert "ZZACT-CONS-NOT-APPLIEDZZ" in str(e.value)


# ------------------------------------------------------------------ the level-1 term itself, on a planted kinematic world
class _PlantedL1Stack:
    """A level-1 world whose rollout integrates the acceleration channel EXACTLY per 0.2 s step: state[0] = gap offset, state[1] = closing-speed offset; gap -= v dt + 0.5 acc dt^2,
    v += acc dt. So g(offset) - g(reference) = -0.5 d T^2 exactly at every step and the term is 0 (up to float error)."""

    def __init__(self, sign=1.0):
        self.sign = sign

    def act_embed(self, a):
        return a

    def rollout(self, level, z0, actions, context=1):
        assert level == 1
        z = z0.clone()
        out = []
        for h in range(actions.shape[1]):
            acc = actions[:, h, 0] * M.WM_ACC_SCALE
            dt = 0.2
            z = z.clone()
            z[:, 0] = z[:, 0] - self.sign * (z[:, 1] * dt + 0.5 * acc * dt * dt)
            z[:, 1] = z[:, 1] + acc * dt
            out.append(z)
        return torch.stack(out, 1)


class _PlantedWM:
    def __init__(self, st):
        self.stack = st

    def z1(self, adapt):
        return adapt.mean(2)[..., :4] * 0.0

    def scale_actions(self, act):
        return torch.stack([act[..., 0] / M.WM_ACC_SCALE, act[..., 1]], -1)


def _planted_batch(B=6, F=16):
    g = torch.Generator().manual_seed(2)
    return {"act": torch.randn(B, F, 2, generator=g), "p10f": torch.full((B, F, 8), 10.0), "frame_ok": torch.ones(B, F, dtype=torch.bool), "ac_gap": torch.full((B, F), 20.0)}


def test_planted_kinematic_l1_world_reads_zero_and_mutants_far():
    probe = {"w": torch.tensor([1.0, 0.0, 0.0, 0.0]), "b": 3.0, "sha256": "t", "path": "t", "meta": {"level": 1}}
    adapt = torch.zeros(6, 16, 2, 8)
    d = ACR.draw_offsets(0, 0, 6, 1.5)
    mk = lambda s: SimpleNamespace(wm=_PlantedWM(_PlantedL1Stack(s)))     # noqa: E731
    exact = ACLV.act_cons_term(mk(1.0), adapt, _planted_batch(), d, 1.5, probe, 1)
    assert exact["n_valid"] == 18 and float(exact["term"]) < 1e-5, float(exact["term"])
    flipped = ACLV.act_cons_term(mk(-1.0), adapt, _planted_batch(), d, 1.5, probe, 1)
    assert float(flipped["term"]) > 0.3, float(flipped["term"])
    b = _planted_batch()
    b["ac_gap"][:, :] = float("nan")
    none = ACLV.act_cons_term(mk(1.0), adapt, b, d, 1.5, probe, 1)
    assert float(none["term"]) == 0.0 and not none["term"].requires_grad and float(none["n_valid"]) == 0.0


def test_check_probe_level_rules():
    assert ACLV.check_probe_level({"meta": {"level": 1}}, 1) == [] and ACLV.check_probe_level({"meta": {}}, 2) == [] and ACLV.check_probe_level({"meta": {"level": 2}}, 2) == []
    assert ACLV.check_probe_level({"meta": {}}, 1) and ACLV.check_probe_level({"meta": {"level": 1}}, 2)
    with pytest.raises(ValueError):
        ACLV.act_cons_term(None, torch.zeros(1, 16, 1, 1), {}, torch.zeros(1), 1.5, {}, 3)
