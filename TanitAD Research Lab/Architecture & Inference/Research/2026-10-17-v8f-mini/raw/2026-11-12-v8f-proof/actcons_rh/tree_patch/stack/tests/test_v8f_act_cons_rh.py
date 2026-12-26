"""ACTCONS-RH (card PREREG_V8F_PROOF_ADD157): the action-consistency term on the RH trainer, read through a FROZEN level-2 gap probe; its G-DVB entries and their regression arms.

Tiny synthetic world on CPU. A test that the mechanism WORKS is not evidence that it RUNS: every reach test has a control that must read EXACTLY 0.0, and the two lines that make the term reach the
loss (the total line in ``act_cons_rh.apply_act_cons`` and the loop's call in ``v8f_mini_train.py``) each have a mutation test that deletes the line and must go RED."""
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

from tanitad.models import act_cons_rh as ACR  # noqa: E402
from tanitad.models import hjepa as H  # noqa: E402
from tanitad.models import v8f_mini as M  # noqa: E402
import v8f_mini_train as TR  # noqa: E402

torch.set_num_threads(1)
TRAINER = REPO / "stack" / "scripts" / "v8f_mini_train.py"
ACR_SRC = REPO / "stack" / "tanitad" / "models" / "act_cons_rh.py"
BASE = ["--synthetic", "--batch", "16", "--d", "32", "--n-q", "2", "--kin-mode", "yaw", "--seed", "5", "--arm", "M2b", "--threads", "1", "--warmup", "2", "--hmax", "16"]
W = "0.1"


def _probe(tmp, name="probe.pt", width=None, base=None, sign=1.0):
    width = width or M.V8FMiniConfig().wm_dim
    w = torch.randn(width, generator=torch.Generator().manual_seed(3)) * sign
    p = str(tmp / name)
    return p, ACR.save_probe(p, w, 5.0 * sign, {"base_sha256": base, "note": "test"})


def _on(tmp, probe=None, sha=None, extra=()):
    if probe is None:
        probe, sha = _probe(tmp)
    return BASE + ["--w-act-cons", W, "--act-cons-probe", probe, "--act-cons-probe-sha256", sha] + list(extra)


def _run(argv, out):
    return TR.main(argv + ["--out", str(out)])


def _refused(argv, out, needle):
    with pytest.raises(SystemExit) as e:
        _run(argv, out)
    msg = str(e.value)
    assert "ZZDVB-REFUSEDZZ" in msg and needle in msg, msg
    return msg


# ------------------------------------------------------------------ the selfcheck: reach, exact zeros, all-invalid control, contribution
def test_selfcheck_reach_zeros_and_control(tmp_path):
    assert _run(_on(tmp_path) + ["--selfcheck-only", "--steps", "3"], tmp_path / "r") == 0
    sc = json.load(open(tmp_path / "r" / "selfcheck.json"))
    p = sc["act_cons_probe"]
    assert p["pass"] and p["n_valid"] > 0 and p["term"] > 0
    for k in ("predictor_L2", "macro_L2", "act_embed"):
        assert p[f"grad_norm_{k}"] > 0.0, (k, p)
    assert p["grad_abs_sum_elsewhere"] == 0.0                       # the zero control: EXACTLY 0.0 on every other parameter
    assert p["control_all_invalid_term"] == 0.0 and p["control_all_invalid_has_graph"] is False
    assert abs(p["total_diff"] - p["w_x_term"]) <= 1e-4 * abs(p["w_x_term"]) + 1e-5
    lv = sc["levers"]
    assert lv["w_act_cons"] == float(W) and lv["act_cons_max"] == 1.5 and lv["act_cons_probe_sha256"] == p["probe_sha256"] and lv["dagger_p"] == 0.0


def test_off_has_no_keys(tmp_path):
    assert _run(BASE + ["--selfcheck-only", "--steps", "3"], tmp_path / "r") == 0
    sc = json.load(open(tmp_path / "r" / "selfcheck.json"))
    assert "act_cons_probe" not in sc and "act_cons" not in sc and "w_act_cons" not in sc["levers"]


def test_train_logs_and_summary(tmp_path):
    assert _run(_on(tmp_path) + ["--steps", "3", "--log-every", "1"], tmp_path / "r") == 0
    rows = [json.loads(x) for x in open(tmp_path / "r" / "train_log.jsonl")]
    assert all("act_cons" in r and "act_cons_n" in r for r in rows) and any(r["act_cons_n"] > 0 for r in rows)
    sm = json.load(open(tmp_path / "r" / "summary.json"))
    assert sm["w_act_cons"] == float(W) and sm["act_cons_n_valid"] > 0 and sm["act_cons_term_mean"] > 0


# ------------------------------------------------------------------ G-DVB entries: each regression arm must make the gate FAIL
def test_g1_no_probe_refused(tmp_path):
    _refused(BASE + ["--w-act-cons", W, "--selfcheck-only"], tmp_path / "r", "without --act-cons-probe")


def test_g2_sha_mismatch_refused(tmp_path):
    p, sha = _probe(tmp_path)
    _refused(_on(tmp_path, p, "0" * 64, ["--selfcheck-only"]), tmp_path / "r", "!= declared")


def test_g2b_probe_without_sha_refused(tmp_path):
    p, _ = _probe(tmp_path)
    _refused(BASE + ["--w-act-cons", W, "--act-cons-probe", p, "--selfcheck-only"], tmp_path / "r", "without --act-cons-probe-sha256")


def test_g3_declared_with_w0_refused(tmp_path):
    p, sha = _probe(tmp_path)
    _refused(BASE + ["--act-cons-probe", p, "--act-cons-probe-sha256", sha, "--selfcheck-only"], tmp_path / "r1", "declared with --w-act-cons 0")
    _refused(BASE + ["--act-cons-max", "1.0", "--selfcheck-only"], tmp_path / "r2", "declared with --w-act-cons 0")


def test_g4_logged_action_rewriters_refused(tmp_path):
    _refused(_on(tmp_path, extra=["--ego-perturb-p", "0.5", "--selfcheck-only"]), tmp_path / "r", "--ego-perturb-p 0.5")
    a = SimpleNamespace(w_act_cons=0.1, act_cons_max=1.5, act_cons_probe="x", act_cons_probe_sha256="y", ego_perturb_p=0.0, dagger_p=0.1, recover_p=0.0, t2_bank_p=0.0,
                        encoder="cache", wm_only=False, wm_windows="train")
    cfg, model = _tiny()
    rec = {"w_act_cons": 0.1, "act_cons_max": 1.5, "act_cons_probe": "x", "act_cons_probe_sha256": "y", "starts": ACR.valid_starts(cfg.hmax), "l2_k": ACR.L2_K, "level": 2,
           "probe_width": cfg.wm_dim, "probe_base_sha256": None, "start_state_detached": True, "probe_is_parameter": False}
    bad = TR.bad_act_cons(a, cfg, model, {"act_cons": rec})
    assert any("--dagger-p 0.1" in x for x in bad), bad
    a.dagger_p = 0.0
    assert TR.bad_act_cons(a, cfg, model, {"act_cons": rec}) == []          # the same record with DAgger off passes: the refusal above is the DAgger clause


def test_g5_width_and_base_refused(tmp_path):
    p, sha = _probe(tmp_path, "narrow.pt", width=64)
    _refused(_on(tmp_path, p, sha, ["--selfcheck-only"]), tmp_path / "r1", "level-2 width")
    p, sha = _probe(tmp_path, "foreign.pt", base="ab" * 32)
    _refused(_on(tmp_path, p, sha, ["--selfcheck-only"]), tmp_path / "r2", "a probe of another L2 space reads nothing")


def test_g6_declared_differs_from_built_refused():
    cfg, model = _tiny()
    a = SimpleNamespace(w_act_cons=0.1, act_cons_max=1.5, act_cons_probe="x", act_cons_probe_sha256="y", ego_perturb_p=0.0, dagger_p=0.0, recover_p=0.0, t2_bank_p=0.0,
                        encoder="cache", wm_only=False, wm_windows="train")
    rec = {"w_act_cons": 0.2, "act_cons_max": 1.5, "act_cons_probe": "x", "act_cons_probe_sha256": "z", "starts": ACR.valid_starts(cfg.hmax), "l2_k": ACR.L2_K, "level": 2,
           "probe_width": cfg.wm_dim, "probe_base_sha256": None, "start_state_detached": True, "probe_is_parameter": False}
    bad = TR.bad_act_cons(a, cfg, model, {"act_cons": rec})
    assert any(x.startswith("w_act_cons: declared") for x in bad) and any(x.startswith("act_cons_probe_sha256: declared") for x in bad), bad
    assert any("no act-cons stage was built" in x for x in TR.bad_act_cons(a, cfg, model, {}))


def test_g7_flag_without_entry_refused(tmp_path, monkeypatch):
    fc = dict(TR.FLAG_CHECKS)
    for k in ("w_act_cons", "act_cons_probe", "act_cons_probe_sha256", "act_cons_max"):
        assert fc[k] == "data:act_cons"
    fc.pop("act_cons_probe")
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


def test_mutation_total_line_red(tmp_path, monkeypatch):
    mut = _mutated_module(ACR_SRC, '    T["total"] = before + w * r["term"]                                              # <- the line the mutation test deletes\n', "acr_mut")
    monkeypatch.setattr(TR, "ACR", mut)
    _refused(_on(tmp_path) + ["--selfcheck-only"], tmp_path / "r", "ZZACT-CONS-NOT-APPLIEDZZ")


def test_mutation_loop_call_red(tmp_path):
    line = "                    ACR.apply_act_cons(T, model, out, b, a.w_act_cons, d_ac, a.act_cons_max, probe_ac)   # <- the loop's ONE call (a mutation deletes it: the guard below goes RED)\n"
    mut = _mutated_module(TRAINER, line, "trainer_mut")
    with pytest.raises(SystemExit) as e:
        mut.main(_on(tmp_path) + ["--steps", "2", "--out", str(tmp_path / "r")])
    assert "ZZACT-CONS-NOT-APPLIEDZZ" in str(e.value)


# ------------------------------------------------------------------ the term itself
def _tiny():
    cfg = M.V8FMiniConfig(d=32, n_q=2, hmax=16, wm="b", kin_mode="yaw")
    torch.manual_seed(0)
    return cfg, M.V8FMini(cfg, M.P10Prior.synthetic(0))


def test_macro_actions_equal_encode():
    cfg, model = _tiny()
    st = model.wm.stack
    g = torch.Generator().manual_seed(1)
    z1 = torch.randn(3, ACR.L1_SPAN + 1, cfg.wm_dim, generator=g)
    a = torch.randn(3, ACR.L1_SPAN, 2, generator=g)
    with torch.no_grad():
        enc = st.encode(z1, a)
        got = ACR.macro_actions(st, a)
    assert torch.equal(got, enc.act[1][:, :ACR.L2_K])
    assert torch.allclose(st.encoders[0](z1[:, 0]), enc.z[1][:, 0], rtol=0, atol=1e-6)   # the start state: the same encoder on one frame (BLAS batching differs at ~1e-8, not bit for bit)


def test_offsets_dedicated_generator():
    s0 = torch.get_rng_state().clone()
    d1 = ACR.draw_offsets(5, 7, 100, 1.5)
    assert torch.equal(torch.get_rng_state(), s0)
    assert torch.equal(d1, ACR.draw_offsets(5, 7, 100, 1.5)) and not torch.equal(d1, ACR.draw_offsets(5, 8, 100, 1.5))
    assert float(d1.abs().max()) <= 1.5 and float(d1.min()) < 0 < float(d1.max())
    assert ACR.valid_starts(16) == [0, 2, 4] and ACR.valid_starts(10) == []


class _PlantedStack:
    """A level-2 world whose rollout integrates the acceleration channel EXACTLY: state[0] = gap offset, state[1] = closing-speed offset; per level-1 sub-step of 0.2 s with ego acceleration
    acc: gap -= v dt + 0.5 acc dt^2, v += acc dt. So g(offset) - g(reference) = -0.5 d T^2 exactly and the term is 0 (up to float error)."""

    def __init__(self, sign=1.0, D=4):
        self.sign, self.D = sign, D
        self.cfg = [SimpleNamespace(stride=1), SimpleNamespace(stride=2)]
        self.encoders = [lambda z: z]
        self.macro_encoders = [lambda e: e.reshape(*e.shape[:-2], e.shape[-2] * e.shape[-1])]

    def act_embed(self, a):
        return a

    def rollout(self, level, z0, actions, context=1):
        z = z0.clone()
        out = []
        for h in range(actions.shape[1]):
            for j in range(2):
                acc = actions[:, h, 2 * j] * M.WM_ACC_SCALE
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
    return {"act": torch.randn(B, F, 2, generator=g), "p10f": torch.full((B, F, 8), 10.0), "frame_ok": torch.ones(B, F, dtype=torch.bool),
            "ac_gap": torch.full((B, F), 20.0)}


def test_a3_planted_kinematic_world_reads_zero_and_mutants_far():
    probe = {"w": torch.tensor([1.0, 0.0, 0.0, 0.0]), "b": 3.0, "sha256": "t", "path": "t", "meta": {}}
    adapt = torch.zeros(6, 16, 2, 8)
    d = ACR.draw_offsets(0, 0, 6, 1.5)
    exact = ACR.act_cons_term(SimpleNamespace(wm=_PlantedWM(_PlantedStack(1.0))), adapt, _planted_batch(), d, 1.5, probe)
    assert exact["n_valid"] == 18 and float(exact["term"]) < 1e-6, float(exact["term"])
    flipped = ACR.act_cons_term(SimpleNamespace(wm=_PlantedWM(_PlantedStack(-1.0))), adapt, _planted_batch(), d, 1.5, probe)
    assert float(flipped["term"]) > 0.3, float(flipped["term"])
    b = _planted_batch()
    b["ac_gap"][:, :] = float("nan")
    none = ACR.act_cons_term(SimpleNamespace(wm=_PlantedWM(_PlantedStack(1.0))), adapt, b, d, 1.5, probe)
    assert float(none["term"]) == 0.0 and not none["term"].requires_grad and float(none["n_valid"]) == 0.0
    no_off = ACR.act_cons_term(SimpleNamespace(wm=_PlantedWM(_PlantedStack(1.0))), adapt, _planted_batch(), d * 0.0, 1.5, probe)
    assert float(no_off["term"]) < 1e-6                              # d = 0 makes both sides 0: the residual of the offset-not-applied mutant is 0.5 |d| T^2
    resid_no_apply = float(sum(0.5 * d.abs().mean() * T ** 2 for _, T in ACR.T_READS) / len(ACR.T_READS))
    assert resid_no_apply > 0.3


def test_valid_mask_rules():
    b = _planted_batch(B=4)
    b["ac_gap"][0, :] = 70.0                                         # gap above 60 m
    b["p10f"][1, :, 0] = 2.0                                         # speed below 2 x 1.5
    b["frame_ok"][2, :] = False                                      # padded frames
    v = ACR.valid_mask(b, [0, 2, 4], 1.5)
    assert v[:3].sum() == 0 and bool(v[3].all())


def test_load_probe_checks(tmp_path):
    p, sha = _probe(tmp_path, base=None)
    pr = ACR.load_probe(p, sha, M.V8FMiniConfig().wm_dim, None)
    assert pr["sha256"] == sha and pr["w"].shape[0] == M.V8FMiniConfig().wm_dim
    with pytest.raises(ValueError):
        ACR.load_probe(p, sha, M.V8FMiniConfig().wm_dim, "cd" * 32)
    z = str(tmp_path / "zero.pt")
    zs = ACR.save_probe(z, torch.zeros(M.V8FMiniConfig().wm_dim), 0.0, {"base_sha256": None})
    with pytest.raises(ValueError):
        ACR.load_probe(z, zs, M.V8FMiniConfig().wm_dim, None)
