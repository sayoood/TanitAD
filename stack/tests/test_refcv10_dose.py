"""refcv10 P4 part 1 -- the general gradient-share dose controller (`tanitad/refs/refcv10_dose.py`).

  A  synthetic losses with KNOWN gradient ratios: the reading is the analytic projection share; the shares converge into the band (1 and 3 terms)
  B  the reading equals `grad_share.measure`'s (the number the launch gate's SHARE-ALARM reads), and is NOT the `cd_ratio` norm ratio
  C  EQUIVALENCE: a 1-term instance reproduces `bev_dose_ctl.TermDoseController` bit for bit on a synthetic run (inside, outside and clamped)
  D  checkpoint round-trip (torch.save -> load) is bit-identical, and a resumed run continues bit-identically
  E  zero-gradient control: weight > 0 and share exactly 0 RAISES (also: detached term, missing term); a non-finite reading holds
  F  MUTATION: wrong shared tensor / flipped sign / clamp removed / state not saved  ->  each goes RED on the same check that is GREEN on the source
"""
from __future__ import annotations

import math
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parent),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tanitad.refs import refcv10_dose as D  # noqa: E402
from tanitad.train import bev_dose_ctl as BDC  # noqa: E402
from tanitad.train import grad_share as GS  # noqa: E402

SRC = Path(D.__file__).read_text(encoding="utf-8")
DT = torch.float64

# ---- a synthetic rig: loss_i = w_i * <c_i, x> over TWO shared tensors, so every gradient is exactly w_i * c_i and every share is analytic -------------
_G = torch.Generator().manual_seed(7)
_N1, _N2 = 5, 4
C = {n: torch.randn(_N1 + _N2, generator=_G, dtype=DT) for n in ("a", "b", "c", "rest")}
C["a"] = C["a"] * 0.3
C["b"] = C["b"] * 1.5 + 0.2 * C["a"]                 # non-orthogonal on purpose: the shares are projections, not norm ratios
C["rest"] = C["rest"] * 6.0


def _x():
    return [torch.zeros(_N1, dtype=DT, requires_grad=True), torch.zeros(_N2, dtype=DT, requires_grad=True)]


def _losses(x, w, names=("a", "b", "c")):
    flat = torch.cat([x[0], x[1]])
    terms = {n: w[n] * torch.dot(C[n], flat) for n in names}
    total = sum(terms.values()) + torch.dot(C["rest"], flat)
    return terms, total


def _analytic_shares(w, names=("a", "b", "c")):
    g = sum(w[n] * C[n] for n in names) + C["rest"]
    return {n: float(torch.dot(w[n] * C[n], g) / torch.dot(g, g)) for n in names}


def _spec(names, w0=1.0, lo=0.05, hi=0.15, **kw):
    return [D.TermSpec(n, w0, lo, hi, **kw) for n in names]


def _run(ctl, names, steps=40, shared_of=_x, readers=None):
    for s in range(1, steps + 1):
        x = shared_of()
        terms, total = _losses(x, ctl.weights, names)
        ctl.read_and_update(terms, total, x, s)
    return dict(ctl.weights)


def _in_band(w, names, lo=0.05, hi=0.15, tol=1e-9):
    sh = _analytic_shares(w, names)
    return all(lo - tol <= v <= hi + tol for v in sh.values()), sh


# ============================================================================================================================ A: reading + convergence
def test_A_the_reading_is_the_analytic_projection_share_and_the_norm():
    w = {"a": 2.0, "b": 0.7, "c": 3.0}
    x = _x()
    terms, total = _losses(x, w)
    rd = D.measure(terms, total, x)
    want = _analytic_shares(w)
    for n in w:
        assert rd.proj[n] == pytest.approx(want[n], abs=1e-12)
        assert rd.norm[n] == pytest.approx(float(torch.linalg.norm(w[n] * C[n])), rel=1e-12)
    g = sum(w[n] * C[n] for n in w) + C["rest"]
    assert rd.norm_total == pytest.approx(float(torch.linalg.norm(g)), rel=1e-12)


def _converges_one(mod=D):
    ctl = mod.ShareDoseController(_spec(("a",), w0=1.0), every=1)
    w = _run(ctl, ("a",), 12)
    ok, sh = _in_band(w, ("a",))
    return ok and abs(sh["a"] - 0.10) < 1e-9


def _converges_three(mod=D):
    names = ("a", "b", "c")
    ctl = mod.ShareDoseController(_spec(names, w0=1.0, w_lo=1e-3, w_hi=1e3), every=1, damping=0.5)
    w = _run(ctl, names, 80)
    ok, sh = _in_band(w, names)
    return ok


def test_A_one_term_converges_to_the_target_and_three_terms_into_the_band():
    assert _converges_one()
    assert _converges_three()


def test_A_a_term_inside_its_band_is_held_exactly():
    names = ("a",)
    ctl = D.ShareDoseController(_spec(names, w0=1.0), every=1)
    w = _run(ctl, names, 12)                                   # now at target 0.10
    before = dict(ctl.weights)
    x = _x()
    terms, total = _losses(x, before, names)
    row = ctl.read_and_update(terms, total, x, 1)
    assert ctl.weights == before and row["dose_a_held"] == 1.0
    assert w == before


def _clamp_case(mod=D):
    """target 0.10 is unreachable inside [w_lo, w_hi] = [0.01, 0.02]: the weight must sit EXACTLY on the nearest bound, within bounds, flagged."""
    ctl = mod.ShareDoseController(_spec(("a",), w0=0.015, w_lo=0.01, w_hi=0.02), every=1)
    row = {}
    for s in range(1, 6):
        x = _x()
        terms, total = _losses(x, ctl.weights, ("a",))
        row = ctl.read_and_update(terms, total, x, s)
    return ctl.weights["a"] == 0.02 and row["dose_a_clamped"] == 1.0


def test_A_the_weight_bounds_clamp():
    assert _clamp_case()


def test_A_the_schedule_fires_only_on_multiples_of_every():
    ctl = D.ShareDoseController(_spec(("a",)), every=5)
    x = _x()
    terms, total = _losses(x, ctl.weights, ("a",))
    assert ctl.read_and_update(terms, total, x, 4) == {} and ctl.n_fired == 0
    assert ctl.read_and_update(terms, total, x, 5) != {} and ctl.n_fired == 1


# ============================================================================================================================ B: same number as grad_share
def test_B_the_reading_equals_grad_share_measure_and_is_not_the_cd_ratio():
    w = {"a": 2.0, "b": 0.7, "c": 3.0}
    x = _x()
    terms, total = _losses(x, w)
    rd = D.measure(terms, total, x)
    gs = GS.measure(terms, total, {"shared": x}, prefix="gs_")
    for n in w:
        assert rd.proj[n] == gs[f"gs_shared_proj_{n}"]
        assert rd.norm[n] == gs[f"gs_shared_norm_{n}"]
    assert rd.norm_total == gs["gs_shared_norm_total"]
    # the grad_conflict `cd_ratio` form: |g_aux| / |g_traj| -> "traj share" 1 / (1 + ratio) -- a DIFFERENT statistic from the projection share
    g_t, g_aux = w["a"] * C["a"], w["b"] * C["b"] + w["c"] * C["c"] + C["rest"]
    norm_form = float(torch.linalg.norm(g_t) / (torch.linalg.norm(g_t) + torch.linalg.norm(g_aux)))
    assert abs(norm_form - rd.proj["a"]) > 1e-3


# ============================================================================================================================ C: R10-BEV equivalence
def _probe_for(a1, b, w):
    a = w * a1
    g = a + b
    nt2 = float(np.dot(g, g))
    return {"dcbp_trunk_norm_r10_bev_sem": float(math.sqrt(np.dot(a, a))), "dcbp_trunk_norm_total": math.sqrt(nt2),
            "dcbp_trunk_proj_r10_bev_sem": float(np.dot(a, g)) / nt2}


def _reading_for(a1, b, w):
    p = _probe_for(a1, b, w)
    return D.Reading(norm={"t": p["dcbp_trunk_norm_r10_bev_sem"]}, proj={"t": p["dcbp_trunk_proj_r10_bev_sem"]}, norm_total=p["dcbp_trunk_norm_total"])


@pytest.mark.parametrize("target,bounds,w0,scale", [(0.10, (0.1, 10.0), 1.0, 1.0), (0.30, (0.0001, 10000.0), 1.0, 3.0),
                                                  (0.90, (0.1, 10.0), 1.0, 1.0),        # unreachable: clamped at an end at every firing
                                                  (0.02, (0.5, 4.0), 2.0, 0.2)])
def test_C_a_one_term_instance_reproduces_the_R10_BEV_controller_bit_for_bit(target, bounds, w0, scale):
    rng = np.random.default_rng(11)
    a1 = rng.normal(size=40) * scale
    b = rng.normal(size=40) * 4.0
    ref = BDC.TermDoseController(target, 1, "trunk", bounds[0], bounds[1], w0)
    mine = D.ShareDoseController([D.TermSpec("t", w0, target, target, None, bounds[0], bounds[1])], every=1)
    seq_ref, seq_mine = [], []
    for step in range(1, 21):
        # the SAME probe numbers at the SAME in-force weight (identical until the sequences diverge, which they must not)
        ref.fire(_probe_for(a1, b, ref.w_eff), step)
        mine.update(_reading_for(a1, b, mine.weights["t"]))
        seq_ref.append(ref.w_eff)
        seq_mine.append(mine.weights["t"])
    assert seq_ref == seq_mine                                   # exact float equality, not approx
    assert any(v != w0 for v in seq_ref)                         # the run actually moved off the initial weight


def test_C_the_equivalent_instance_differs_from_R10_BEV_only_on_the_exact_zero_share():
    a1 = np.zeros(8)
    b = np.ones(8)
    ref = BDC.TermDoseController(0.1, 1, "trunk", 0.1, 10.0, 1.0)
    ref.fire(_probe_for(a1, b, 1.0), 1)                          # R10-BEV: a1sq == 0 -> holds, silently
    assert ref.w_eff == 1.0
    mine = D.ShareDoseController([D.TermSpec("t", 1.0, 0.1, 0.1, None, 0.1, 10.0)], every=1)
    with pytest.raises(D.UnreachableTermError):
        mine.update(_reading_for(a1, b, 1.0))                    # here: RAISE


# ============================================================================================================================ D: checkpoint
def _roundtrip(mod=D, tmp=None):
    names = ("a", "b")
    mk = lambda: mod.ShareDoseController(_spec(names, w0=1.0, w_lo=1e-3, w_hi=1e3), every=1, damping=0.7)
    full = mk()
    _run(full, names, 20)
    part = mk()
    _run(part, names, 6)
    p = Path(tmp) / "ctl.pt"
    torch.save(mod.ckpt_extra(part), p)
    saved = torch.load(p, weights_only=False)
    res = mk()
    mod.resume_guard(saved, res)
    if res.weights != part.weights or res.n_fired != part.n_fired:
        return False
    for s in range(7, 21):
        x = _x()
        terms, total = _losses(x, res.weights, names)
        res.read_and_update(terms, total, x, s)
    return res.weights == full.weights and res.n_fired == full.n_fired


def test_D_the_checkpoint_round_trip_is_bit_identical_and_a_resumed_run_continues_bit_identically(tmp_path):
    assert _roundtrip(D, tmp_path)


def test_D_resume_refuses_a_changed_config_and_the_off_on_cases():
    a = D.ShareDoseController(_spec(("a",)), every=1)
    st = D.ckpt_extra(a)
    with pytest.raises(SystemExit):
        D.resume_guard(st, D.ShareDoseController(_spec(("a",), lo=0.06), every=1))
    with pytest.raises(SystemExit):
        D.resume_guard({}, a)
    with pytest.raises(SystemExit):
        D.resume_guard(st, None)
    D.resume_guard({}, None)
    assert D.ckpt_extra(None) == {}


# ============================================================================================================================ E: raise / hold
def test_E_a_term_with_weight_and_exactly_zero_share_RAISES():
    x = _x()
    zero = _x()[0]                                               # a tensor NOT in the shared list: loss "b" is wired to nothing the share is read on
    flat = torch.cat([x[0], x[1]])
    terms = {"a": 1.0 * torch.dot(C["a"], flat), "b": 1.0 * (zero * 3.0).sum()}
    total = terms["a"] + terms["b"] + torch.dot(C["rest"], flat)
    ctl = D.ShareDoseController(_spec(("a", "b")), every=1)
    with pytest.raises(D.UnreachableTermError, match="'b'"):
        ctl.read_and_update(terms, total, x, 1)


def test_E_control_the_same_rig_with_the_term_reachable_does_not_raise():
    x = _x()
    terms, total = _losses(x, {"a": 1.0, "b": 1.0}, ("a", "b"))
    D.ShareDoseController(_spec(("a", "b")), every=1).read_and_update(terms, total, x, 1)


def test_E_a_detached_term_and_a_missing_term_raise():
    x = _x()
    terms, total = _losses(x, {"a": 1.0, "b": 1.0}, ("a", "b"))
    ctl = D.ShareDoseController(_spec(("a", "b")), every=1)
    with pytest.raises(D.UnreachableTermError):
        ctl.read_and_update({"a": terms["a"], "b": terms["b"].detach()}, total, x, 1)
    with pytest.raises(D.UnreachableTermError):
        ctl.read_and_update({"a": terms["a"]}, total, x, 1)


def test_E_a_non_finite_reading_holds_the_weight():
    ctl = D.ShareDoseController(_spec(("a",)), every=1)
    row = ctl.update(D.Reading(norm={"a": 1.0}, proj={"a": float("nan")}, norm_total=2.0))
    assert ctl.weights["a"] == 1.0 and row["dose_a_held"] == 1.0


def test_E_spec_refusals():
    with pytest.raises(ValueError):
        D.ShareDoseController(_spec(("a", "b", "c"), lo=0.3, hi=0.4), every=1)      # targets sum 1.05 >= 1
    with pytest.raises(ValueError):
        D.ShareDoseController(_spec(("a", "a")), every=1)
    with pytest.raises(ValueError):
        D.ShareDoseController(_spec(("a",), w0=500.0), every=1)                     # initial outside bounds
    with pytest.raises(ValueError):
        D.ShareDoseController(_spec(("a",)), every=1, damping=0.0)


# ============================================================================================================================ F: mutation
def _mutant(old, new, marker):
    """The module source with ONE marked line rewritten; refuses unless exactly one line carries the marker and `old` is on it."""
    lines = SRC.split("\n")
    hit = [i for i, l in enumerate(lines) if marker in l]
    assert len(hit) == 1, (marker, hit)
    assert old in lines[hit[0]], (old, lines[hit[0]])
    lines[hit[0]] = lines[hit[0]].replace(old, new)
    name = "refcv10_dose_mut_" + re.sub(r"\W", "", marker)
    mod = types.ModuleType(name)
    mod.__file__ = "<mutant>"
    sys.modules[name] = mod
    try:
        exec(compile("\n".join(lines), name, "exec"), mod.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def _fails(f, *a):
    """RED = the check returns False OR the mutant blows up (a flipped sign drives a weight to 1e-294 and the controller's own raise fires)."""
    try:
        return not f(*a)
    except Exception:
        return True


def _wrong_tensor_check(mod):
    w = {"a": 2.0, "b": 0.7, "c": 3.0}
    x = _x()
    terms, total = _losses(x, w)
    rd = mod.measure(terms, total, x)
    want = _analytic_shares(w)
    return all(abs(rd.proj[n] - want[n]) < 1e-12 for n in w)


def test_F_the_checks_are_GREEN_on_the_source(tmp_path):
    assert _wrong_tensor_check(D) and _converges_one(D) and _converges_three(D) and _clamp_case(D) and _roundtrip(D, tmp_path)


def test_F_MUTATION_share_computed_on_the_wrong_tensor_goes_RED():
    m = _mutant("_grads(v, shared)", "_grads(v, shared[:1])", "MUT:shared")
    assert not _wrong_tensor_check(m)


def test_F_MUTATION_the_update_sign_flipped_goes_RED():
    m = _mutant("k = float(ks) if self.damping == 1.0 else w0 * (ks / w0) ** self.damping", "k = (w0 * w0 / float(ks)) if self.damping == 1.0 else w0 * (w0 / ks) ** self.damping",
                "MUT:sign")
    assert _fails(_converges_one, m) or _fails(_converges_three, m)


def test_F_MUTATION_the_clamp_removed_goes_RED():
    m = _mutant("sp.w_lo, sp.w_hi)", "1e-300, 1e300)", "MUT:clamp")
    assert not _clamp_case(m)      # solve's end-clamp removed -> the unreachable case runs off to the huge bound


def test_F_MUTATION_the_new_weights_never_applied_goes_RED():
    m = _mutant("self.weights = new", "pass", "MUT:apply")
    assert not _converges_one(m)


def test_F_MUTATION_state_not_saved_goes_RED(tmp_path):
    m = _mutant('"w": dict(self.weights)', '"w": {n: s.w_init for n, s in self.specs.items()}', "MUT:state")
    assert not _roundtrip(m, tmp_path)
