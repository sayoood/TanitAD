"""ACTCONS vector target (card PREREG_V8F_PROOF_ADD184, draft): `--act-cons-target vector`, the level-2 act-cons term with the whole direction-space target.

Reachability proof, not only a correctness test (the class of "built, tested, unreachable from its caller"): every test below that says RED deletes or flips one line and the check must fail.
Tiny synthetic world on CPU; the planted-world tests use an analytic stack whose rollout is linear in the macro actions, so the expected value is a closed form."""
from __future__ import annotations

import json
import math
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
from tanitad.models import act_cons_vec as ACV  # noqa: E402
from tanitad.models import v8f_mini as M  # noqa: E402
import v8f_mini_train as TR  # noqa: E402

torch.set_num_threads(1)
TRAINER = REPO / "stack" / "scripts" / "v8f_mini_train.py"
LVL_SRC = REPO / "stack" / "tanitad" / "models" / "act_cons_lvl.py"
VEC_SRC = REPO / "stack" / "tanitad" / "models" / "act_cons_vec.py"
BASE = ["--synthetic", "--batch", "16", "--d", "32", "--n-q", "2", "--kin-mode", "yaw", "--seed", "5", "--arm", "M2b", "--threads", "1", "--warmup", "2", "--hmax", "16"]
W = "0.1"
FORM = "u_response_direction"


def _probe_file(tmp, name="pv.pt", form=FORM, b=0.0, level=None):
    width = M.V8FMiniConfig().wm_dim
    w = torch.randn(width, generator=torch.Generator().manual_seed(3))
    meta = {"base_sha256": None, "note": "test"}
    if form is not None:
        meta["probe_form"] = form
    if level is not None:
        meta["level"] = level
    p = str(tmp / name)
    return p, ACR.save_probe(p, w, b, meta)


def _argv(tmp, probe=None, sha=None, target="vector", level=None, extra=()):
    if probe is None:
        probe, sha = _probe_file(tmp)
    a = BASE + ["--w-act-cons", W, "--act-cons-probe", probe, "--act-cons-probe-sha256", sha]
    if target is not None:
        a += ["--act-cons-target", target]
    if level is not None:
        a += ["--act-cons-level", str(level)]
    return a + list(extra)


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


def _batch(B=6, F=16, seed=4):
    g = torch.Generator().manual_seed(seed)
    return {"act": torch.randn(B, F, 2, generator=g), "p10f": torch.full((B, F, 8), 10.0), "frame_ok": torch.ones(B, F, dtype=torch.bool), "ac_gap": torch.full((B, F), 20.0)}


def _vprobe(width, seed=3):
    w = torch.randn(width, generator=torch.Generator().manual_seed(seed))
    return {"w": w, "b": 0.0, "sha256": "t", "path": "t", "meta": {"probe_form": FORM}}


def _real_term(target, probe=None, seed=4):
    cfg, model = _tiny()
    g = torch.Generator().manual_seed(seed + 1)
    B, F = 6, 16
    adapt = torch.randn(B, F, 3, cfg.d, generator=g)
    probe = probe or _vprobe(cfg.wm_dim)
    d = ACR.draw_offsets(0, 0, B, 1.5)
    model.zero_grad(set_to_none=True)
    r = ACLV.act_cons_term(model, adapt, _batch(B, F, seed), d, 1.5, probe, 2, target)
    return cfg, model, r


# ------------------------------------------------------------------ T2: the projector identity (the vector term's along-beta part IS the scalar term, per pair on the same rollouts)
def test_t2_par_equals_scalar_term_and_vector_ge_scalar():
    cfg, model, rv = _real_term("vector")
    _, _, rs = _real_term("scalar")
    assert float(rv["n_valid"]) == float(rs["n_valid"]) > 0
    assert math.isclose(float(rv["par"]), float(rs["term"]), rel_tol=1e-4), (float(rv["par"]), float(rs["term"]))
    assert float(rv["term"]) >= float(rs["term"]) - 1e-7
    assert float(rv["perp"]) > 0.0                                       # random weights: an orthogonal part exists
    assert float(rv["term"]) <= float(rv["par"]) + float(rv["perp"]) + 1e-6      # |(a, b)| <= a + b


def test_t2_default_target_dispatch_equals_add157_bit_for_bit():
    cfg, model = _tiny()
    g = torch.Generator().manual_seed(6)
    B, F = 6, 16
    batch = _batch(B, F, 6)
    adapt = torch.randn(B, F, 3, cfg.d, generator=g)
    probe = _vprobe(cfg.wm_dim)
    d = ACR.draw_offsets(0, 0, B, 1.5)
    res = []
    for fn in (lambda T: ACR.apply_act_cons(T, model, {"adapt": adapt}, batch, 0.1, d, 1.5, probe),
               lambda T: ACLV.apply_act_cons(T, model, {"adapt": adapt}, batch, 0.1, d, 1.5, probe, 2),
               lambda T: ACLV.apply_act_cons(T, model, {"adapt": adapt}, batch, 0.1, d, 1.5, probe, 2, "scalar")):
        model.zero_grad(set_to_none=True)
        T = {"total": torch.zeros((), requires_grad=True) * 1.0}
        fn(T)
        T["total"].backward()
        assert "act_cons_par" not in T and "act_cons_perp" not in T         # the scalar path logs no vector keys
        res.append((float(T["total"]), [None if q.grad is None else q.grad.clone() for q in model.parameters()]))
    for k in (1, 2):
        assert res[0][0] == res[k][0]
        assert all((a_ is None and b_ is None) or torch.equal(a_, b_) for a_, b_ in zip(res[0][1], res[k][1]))


# ------------------------------------------------------------------ T3: analytic planted world
class _PlantedStack:
    """A level-2 stack whose rollout is LINEAR in the macro actions: z_k = z0 + (-0.04 k beta + kappa e) * S * cumsum_j(m_j[acc])_k. The offset d adds 2 d / S to every macro step's acc channel,
    so z_off - z_ref at step k = -0.08 d k^2 beta + kappa 2 d k e = -0.5 d T^2 beta (T = 0.4 k) + kappa 2 d k e: the planted kinematic zero plus a chosen orthogonal part. ``sign`` flips the planted zero."""

    def __init__(self, beta, e=None, kappa=0.0, sign=1.0, P=None):
        self.beta, self.e, self.kappa, self.sign, self.P = beta, e, kappa, sign, P
        self.cfg = [None, SimpleNamespace(stride=2)]
        self.act_embed = lambda a: a                                      # noqa: E731
        self.macro_encoders = [lambda x: x.sum(2)]                        # noqa: E731
        self.encoders = [lambda z: z]                                     # noqa: E731

    def rollout(self, level, z0, macro, context=1):
        assert level == 2
        N, K, _ = macro.shape
        cs = torch.cumsum(macro[..., 0], 1) * M.WM_ACC_SCALE              # [N, K]
        ks = torch.arange(1, K + 1, dtype=torch.float32)[None, :]
        vec = (-0.04 * self.sign) * ks[..., None] * self.beta[None, None, :]
        if self.e is not None:
            vec = vec + self.kappa * self.e[None, None, :]
        z = z0[:, None, :] + cs[..., None] * vec
        if self.P is not None:                                            # leaf [K, D]: lets a test read d(term)/d(z_off) per read
            z = z + self.P[None]
        return z


class _PlantedWM:
    def __init__(self, st):
        self.stack = st

    def z1(self, adapt):
        return torch.zeros(adapt.shape[0], adapt.shape[1], self.stack.beta.shape[0])

    def scale_actions(self, act):
        return torch.stack([act[..., 0] / M.WM_ACC_SCALE, act[..., 1]], -1)


def _planted(beta, **kw):
    return SimpleNamespace(wm=_PlantedWM(_PlantedStack(beta, **kw)))


def _orth(beta, seed=9):
    e = torch.randn(beta.shape[0], generator=torch.Generator().manual_seed(seed))
    e = e - (e @ beta) / (beta @ beta) * beta
    return e / e.norm() * 0.02


def _planted_checks(ACVm):
    """The whole T3 / T5 content, parametrised by the module under test (so a mutant of it can be required to fail)."""
    D, B, F = 12, 6, 16
    probe = _vprobe(D, seed=5)
    probe["w"] = probe["w"] * 0.5
    w = probe["w"]
    beta = w / (w @ w)
    adapt = torch.zeros(B, F, 2, D)
    d = ACR.draw_offsets(0, 0, B, 1.5)
    batch = _batch(B, F, 2)
    # (1) the planted zero: the vector term and the scalar term both read ~0
    mk = lambda **kw: _planted(beta, **kw)                                  # noqa: E731
    r0 = ACVm.act_cons_term_vec(mk(), adapt, batch, d, 1.5, probe)
    s0 = ACR.act_cons_term(mk(), adapt, batch, d, 1.5, probe)
    assert float(r0["n_valid"]) == 3 * B and float(r0["term"]) <= 1e-5, float(r0["term"])
    assert float(s0["term"]) <= 1e-5
    # (2) a planted orthogonal part: vector term = sum over reads of |kappa 2 d k e| / |beta| / 2 ... (closed form), scalar term blind to it
    e = _orth(beta)
    kappa = 1.0
    rv = ACVm.act_cons_term_vec(mk(e=e, kappa=kappa), adapt, batch, d, 1.5, probe)
    rs = ACR.act_cons_term(mk(e=e, kappa=kappa), adapt, batch, d, 1.5, probe)
    assert float(rs["term"]) <= 1e-5, float(rs["term"])                      # the scalar form cannot see e
    ks = [3, 5]
    # valid rows: every row, 3 starts each (gap 20 m, speed 10 >= 3); each pair's d is its row's offset
    exp = sum(abs(kappa * 2.0 * float(d[b]) * k) * float(e.norm()) * float(w.norm()) for b in range(B) for k in ks) / (len(ks) * 3 * B) * 3
    assert math.isclose(float(rv["term"]), exp, rel_tol=1e-4), (float(rv["term"]), exp)
    assert math.isclose(float(rv["perp"]), exp, rel_tol=1e-4)
    assert float(rv["par"]) <= 1e-5
    # (3) a planted ALONG-beta error is read by both forms alike (the sign-flipped zero doubles the planted term)
    rf = ACVm.act_cons_term_vec(mk(sign=-1.0), adapt, batch, d, 1.5, probe)
    sf = ACR.act_cons_term(mk(sign=-1.0), adapt, batch, d, 1.5, probe)
    assert float(rf["term"]) > 0.05 and math.isclose(float(rf["term"]), float(sf["term"]), rel_tol=1e-4), (float(rf["term"]), float(sf["term"]))
    # (4) per-pair stiffness: one valid pair; d(term)/d(z_off) at each read has norm |w| / (reads x pairs), the scalar form's norm
    b1 = _batch(1, F, 2)
    b1["ac_gap"][:, :] = float("nan")
    b1["ac_gap"][:, 0] = 20.0                                                 # start 0 only
    d1 = torch.tensor([0.9])
    for fn_name in ("vec", "scalar"):
        P = torch.zeros(5, D, requires_grad=True)
        st = mk(sign=-1.0, e=e, kappa=1.0, P=P)
        ad1 = torch.zeros(1, F, 2, D)
        out = ACVm.act_cons_term_vec(st, ad1, b1, d1, 1.5, probe) if fn_name == "vec" else ACR.act_cons_term(st, ad1, b1, d1, 1.5, probe)
        assert float(out["n_valid"]) == 1
        out["term"].backward()
        for k in (3, 5):
            n = float(P.grad[k - 1].norm())
            assert math.isclose(n, float(w.norm()) / 2.0, rel_tol=1e-4), (fn_name, k, n, float(w.norm()) / 2.0)
        assert float(P.grad[[0, 1, 3]].abs().sum()) == 0.0                    # unread steps
    # the scalar direction is +-beta-hat, the vector direction is r-hat (differs when r has an orthogonal part)
    P = torch.zeros(5, D, requires_grad=True)
    out = ACVm.act_cons_term_vec(mk(sign=-1.0, e=e, kappa=1.0, P=P), torch.zeros(1, F, 2, D), b1, d1, 1.5, probe)
    out["term"].backward()
    gk = P.grad[2]
    cos_beta = abs(float(gk @ beta / (gk.norm() * beta.norm())))
    assert cos_beta < 0.999999                                                # not purely along beta: the orthogonal part steers the gradient
    return True


def test_t3_t5_planted_world_and_stiffness():
    assert _planted_checks(ACV)


# ------------------------------------------------------------------ T4: reach + exact zeros + all-invalid control
def test_t4_vector_term_reaches_only_declared_groups_and_control_reads_zero():
    cfg, model = _tiny()
    g = torch.Generator().manual_seed(4)
    B, F = 6, 16
    adapt = torch.randn(B, F, 3, cfg.d, generator=g).requires_grad_(True)
    probe = _vprobe(cfg.wm_dim)
    model.zero_grad(set_to_none=True)
    r = ACLV.act_cons_term(model, adapt, _batch(B, F, 4), ACR.draw_offsets(0, 0, B, 1.5), 1.5, probe, 2, "vector")
    r["term"].backward()
    st = model.wm.stack
    gs = lambda ps: float(sum((q.grad.abs().sum() for q in ps if q.grad is not None), torch.zeros(())))   # noqa: E731
    assert gs(st.predictors[1].parameters()) > 0.0 and gs(st.macro_encoders[0].parameters()) > 0.0 and gs(st.act_embed.parameters()) > 0.0
    ids = {id(q) for m_ in (st.predictors[1], st.macro_encoders[0], st.act_embed) for q in m_.parameters()}
    assert gs([q for q in model.parameters() if id(q) not in ids]) == 0.0           # EXACTLY 0.0 elsewhere (level-1 predictor, encoders, heads, projection)
    assert adapt.grad is None                                                        # the start state is detached
    b = _batch(B, F, 4)
    b["ac_gap"][:, :] = float("nan")
    none = ACLV.act_cons_term(model, adapt, b, ACR.draw_offsets(0, 0, B, 1.5), 1.5, probe, 2, "vector")
    assert float(none["term"]) == 0.0 and not none["term"].requires_grad and float(none["n_valid"]) == 0.0 and float(none["par"]) == 0.0 and float(none["perp"]) == 0.0


# ------------------------------------------------------------------ T6: G-DVB refusals
def test_t6_vector_with_w0_refused(tmp_path):
    _refused(BASE + ["--act-cons-target", "vector", "--selfcheck-only"], tmp_path / "r", "act_cons_target vector declared with --w-act-cons 0")


def test_t6_vector_at_level1_refused(tmp_path):
    p, sha = _probe_file(tmp_path, "l1.pt", level=1)
    _refused(_argv(tmp_path, p, sha, "vector", level=1, extra=["--selfcheck-only"]), tmp_path / "r", "act_cons_target vector is built for level 2 only")


def test_t6_vector_with_wrong_probe_form_or_bias_refused(tmp_path):
    p, sha = _probe_file(tmp_path, "nf.pt", form=None)                                   # PROBE179_RH_s0-format: no probe_form
    _refused(_argv(tmp_path, p, sha, "vector", extra=["--selfcheck-only"]), tmp_path / "r1", "needs a probe with meta.probe_form")
    p, sha = _probe_file(tmp_path, "fw.pt", form="forward_ridge")
    _refused(_argv(tmp_path, p, sha, "vector", extra=["--selfcheck-only"]), tmp_path / "r2", "needs a probe with meta.probe_form")
    p, sha = _probe_file(tmp_path, "b5.pt", b=5.0)
    _refused(_argv(tmp_path, p, sha, "vector", extra=["--selfcheck-only"]), tmp_path / "r3", "needs a probe with b == 0.0")
    p, sha = _probe_file(tmp_path, "okscalar.pt", form=None)                             # the scalar target still accepts that probe (the ADD157 files load as before)
    assert _run(_argv(tmp_path, p, sha, "scalar", extra=["--selfcheck-only", "--steps", "2"]), tmp_path / "r4") == 0


def test_t6_declared_vector_vs_built_scalar_refused_and_matching_passes():
    cfg, model = _tiny()
    a = SimpleNamespace(w_act_cons=0.1, act_cons_max=1.5, act_cons_probe="x", act_cons_probe_sha256="y", act_cons_level=2, act_cons_target="vector", ego_perturb_p=0.0, dagger_p=0.0,
                        recover_p=0.0, t2_bank_p=0.0, encoder="cache", wm_only=False, wm_windows="train")
    rec = {"w_act_cons": 0.1, "act_cons_max": 1.5, "act_cons_probe": "x", "act_cons_probe_sha256": "y", "starts": ACR.valid_starts(cfg.hmax), "l2_k": ACR.L2_K, "level": 2,
           "probe_width": cfg.wm_dim, "probe_base_sha256": None, "start_state_detached": True, "probe_is_parameter": False}
    bad = TR.bad_act_cons(a, cfg, model, {"act_cons": rec})
    assert any("built target 'scalar', declared 'vector'" in x for x in bad), bad
    recv = dict(rec, target="vector", beta_norm=0.08, eps_m=ACV.EPS_M, probe_form=ACV.PROBE_FORM)
    assert TR.bad_act_cons(a, cfg, model, {"act_cons": recv}) == []
    a.act_cons_target = "scalar"
    assert any("built target 'vector', declared 'scalar'" in x for x in TR.bad_act_cons(a, cfg, model, {"act_cons": recv}))


def test_t6_flag_without_entry_refused(tmp_path, monkeypatch):
    fc = dict(TR.FLAG_CHECKS)
    assert fc["act_cons_target"] == "data:act_cons"
    fc.pop("act_cons_target")
    monkeypatch.setattr(TR, "FLAG_CHECKS", fc)
    _refused(BASE + ["--selfcheck-only"], tmp_path / "r", "flags without a declared-vs-built entry")


# ------------------------------------------------------------------ T8: the ADD184 argv shape, synthetic CPU
def test_t8_selfcheck_vector_arm_record_levers_and_train_log(tmp_path):
    p, sha = _probe_file(tmp_path)
    assert _run(_argv(tmp_path, p, sha, "vector", level=2) + ["--selfcheck-only", "--steps", "3"], tmp_path / "r") == 0
    sc = json.load(open(tmp_path / "r" / "selfcheck.json"))
    pr = sc["act_cons_probe"]
    assert pr["pass"] and pr["n_valid"] > 0 and pr["term"] > 0 and pr["target"] == "vector" and pr["par"] <= pr["term"] + 1e-6 and pr["perp"] > 0
    assert pr["grad_norm_predictor_L2"] > 0 and pr["grad_norm_macro_L2"] > 0 and pr["grad_norm_act_embed"] > 0 and pr["grad_abs_sum_elsewhere"] == 0.0
    assert pr["control_all_invalid_term"] == 0.0 and pr["control_all_invalid_has_graph"] is False
    assert abs(pr["total_diff"] - pr["w_x_term"]) <= 1e-4 * abs(pr["w_x_term"]) + 1e-5
    rec = sc["act_cons"]
    w = torch.load(p, weights_only=False)["w"]
    assert rec["target"] == "vector" and rec["level"] == 2 and math.isclose(rec["beta_norm"], 1.0 / float(w.norm()), rel_tol=1e-6) and rec["eps_m"] == 1e-6
    assert sc["levers"]["act_cons_target"] == "vector" and "act_cons_level" not in sc["levers"]
    # the scalar (U2D30-like) argv on the same tree: no act_cons_target lever key, no target in the record
    assert _run(_argv(tmp_path, p, sha, None, level=2) + ["--selfcheck-only", "--steps", "3"], tmp_path / "rs") == 0
    scs = json.load(open(tmp_path / "rs" / "selfcheck.json"))
    assert "act_cons_target" not in scs["levers"] and "target" not in scs["act_cons"] and "par" not in scs["act_cons_probe"]
    # train: the first logged step carries both split keys, the summary the target and the means
    assert _run(_argv(tmp_path, p, sha, "vector", level=2) + ["--steps", "3", "--log-every", "1"], tmp_path / "rt") == 0
    rows = [json.loads(x) for x in open(tmp_path / "rt" / "train_log.jsonl") if x.strip().startswith("{")]
    assert "act_cons_par" in rows[0] and "act_cons_perp" in rows[0] and rows[0]["act_cons_n"] > 0
    assert all(r["act_cons"] > r["act_cons_par"] * 1.001 for r in rows)                  # the vector term exceeds its along-beta part (an overriding scalar call would equal it)
    sm = json.load(open(tmp_path / "rt" / "summary.json"))
    assert sm["act_cons_target"] == "vector" and sm["act_cons_par_mean"] > 0 and sm["act_cons_perp_mean"] > 0
    scr = _run(_argv(tmp_path, p, sha, None, level=2) + ["--steps", "3", "--log-every", "1"], tmp_path / "rts")
    rows_s = [json.loads(x) for x in open(tmp_path / "rts" / "train_log.jsonl") if x.strip().startswith("{")]
    assert scr == 0 and "act_cons_par" not in rows_s[0] and "act_cons_target" not in json.load(open(tmp_path / "rts" / "summary.json"))


# ------------------------------------------------------------------ T7: mutations -- each must go RED
def _mutated_text_module(src_path, old, new, name, count=1):
    txt = src_path.read_text(encoding="utf-8")
    assert txt.count(old) == count, (old, txt.count(old))
    mod = types.ModuleType(name)
    mod.__file__ = str(src_path)
    exec(compile(txt.replace(old, new), str(src_path), "exec"), mod.__dict__)
    return mod


PER_LINE = "per = torch.sqrt(par * par + perp2 + EPS_M ** 2)"
ZERO_LINE = "r = (rolled[:, k - 1] - ref[:, k - 1]) + 0.5 * dd[:, None] * (T ** 2) * beta[None, :]"
TOTAL_LINE = '    T["total"] = before + w * r["term"]                                              # <- the level-1 line the mutation test deletes\n'
LOOP_VEC_LINE = ("                    ACLV.apply_act_cons(T, model, out, b, a.w_act_cons, d_ac, a.act_cons_max, probe_ac, a.act_cons_level, a.act_cons_target)   "
                 "# <- the loop's vector call (a mutation deletes it: the guard below goes RED)\n")
SCALAR_COND = '                if ac_on and a.act_cons_level == ACLV.LEVEL_DEFAULT and a.act_cons_target == ACLV.TARGET_DEFAULT:'


def test_t7a_deleting_the_orthogonal_addend_is_red():
    mut = _mutated_text_module(VEC_SRC, PER_LINE, "per = torch.sqrt(par * par + ACV_ZERO + EPS_M ** 2)".replace("ACV_ZERO", "0.0 * perp2"), "acv_mut_a")
    with pytest.raises(AssertionError):
        _planted_checks(mut)


def test_t7c_flipping_the_planted_zero_sign_is_red():
    mut = _mutated_text_module(VEC_SRC, ZERO_LINE, ZERO_LINE.replace("+ 0.5", "- 0.5"), "acv_mut_c")
    with pytest.raises(AssertionError):
        _planted_checks(mut)


def test_t7b_deleting_the_vector_total_line_is_red(tmp_path, monkeypatch):
    txt = LVL_SRC.read_text(encoding="utf-8")
    assert txt.count(TOTAL_LINE) == 1
    mod = types.ModuleType("aclv_mut")
    mod.__file__ = str(LVL_SRC)
    exec(compile(txt.replace(TOTAL_LINE, ""), str(LVL_SRC), "exec"), mod.__dict__)
    monkeypatch.setattr(TR, "ACLV", mod)
    _refused(_argv(tmp_path, target="vector") + ["--selfcheck-only"], tmp_path / "r", "ZZACT-CONS-NOT-APPLIEDZZ")


def test_t7d_deleting_the_loop_vector_call_is_red(tmp_path):
    mut = _mutated_text_module(TRAINER, LOOP_VEC_LINE, "", "trainer_mut_d")
    with pytest.raises(SystemExit) as e:
        mut.main(_argv(tmp_path) + ["--steps", "2", "--out", str(tmp_path / "r")])
    assert "ZZACT-CONS-VEC-NOT-APPLIEDZZ" in str(e.value)


def test_t7e_routing_the_vector_arm_into_the_scalar_call_is_red(tmp_path):
    """The scalar loop branch loses its target clause: the vector arm then applies BOTH calls; the logged act_cons is overwritten by the scalar term (== act_cons_par), which the train-log check reads."""
    mut = _mutated_text_module(TRAINER, SCALAR_COND, '                if ac_on and a.act_cons_level == ACLV.LEVEL_DEFAULT:', "trainer_mut_e")
    out = tmp_path / "r"
    assert mut.main(_argv(tmp_path) + ["--steps", "2", "--log-every", "1", "--out", str(out)]) == 0
    rows = [json.loads(x) for x in open(out / "train_log.jsonl") if x.strip().startswith("{")]
    with pytest.raises(AssertionError):
        assert all(r["act_cons"] > r["act_cons_par"] * 1.001 for r in rows)


def test_t7f_vector_apply_with_no_vector_keys_is_red(tmp_path, monkeypatch):
    """apply_act_cons forgets the split keys: the G-LIVE probe refuses (the loop guard is the same condition)."""
    old = 'T["act_cons_par"], T["act_cons_perp"] = r["par"].detach(), r["perp"].detach()'
    mod = _mutated_text_module(LVL_SRC, old, "pass", "aclv_mut_f")
    monkeypatch.setattr(TR, "ACLV", mod)
    _refused(_argv(tmp_path) + ["--selfcheck-only"], tmp_path / "r", "apply_act_cons did not log act_cons_par / act_cons_perp")
