"""R10-BEV dose calibration driver (`scripts/r10bev_calibrate.py`, PREREG_R10BEV sec. 8 S2.2 / S2.3): maths and plumbing on a TOY model, CPU.

The toy is linear, so the share has a closed form to check against:  g_total = T + w*B (gradients on the `core.encoder.*` group), share(w) =
(w^2 |B|^2 + w B.T) / |T + w B|^2.  Controls and mutations, each of which must go RED:
  * the reading at the FIXED weight 1.0 equals the closed form, whatever weight the model held before;
  * the reading equals `bev_dose_ctl.read_after_losses`' own `dcb_share_read` on the same step (the claim "exactly as the controller reads");
  * w_cal is a root of the controller's own share function (share_pred == target) and equals an INDEPENDENT bisection;
  * an unreachable target clips to the nearer outer bound and says so;
  * the bounds are [0.833, 1.167] x w_cal at 3 significant digits and the argv initial weight lies inside them;
  * a model that carries a controller, a term with no gradient, and too few batches are REFUSED.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE.parent / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r10bev_calibrate as K  # noqa: E402
from tanitad.train import bev_dose_ctl as C  # noqa: E402
from tanitad.train import grad_share as GS  # noqa: E402
from tanitad.train import map_dose_ctl as M  # noqa: E402

D = 6


class Toy(torch.nn.Module):
    """`core.encoder.lin` is the `trunk` group (prefix `core.encoder.`); a head outside the group carries the BEV term's own parameters."""

    def __init__(self):
        super().__init__()
        self.core = torch.nn.Module()
        self.core.encoder = torch.nn.Module()
        self.core.encoder.lin = torch.nn.Linear(D, 3, bias=False)
        self.head = torch.nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            self.core.encoder.lin.weight.copy_(torch.linspace(-1, 1, 3 * D).reshape(3, D))
            self.head.weight.copy_(torch.tensor([[0.7, -0.4, 0.9]]))
        self._w_r10_bev_sem = 0.37                     # deliberately NOT 1.0: the driver must set the fixed weight itself


def _losses(model, x, y):
    """traj: squared error of the head output on y; r10_bev_sem: a different readout of the SAME trunk; loss = traj + w * bev (the trainer's form)."""
    h = model.core.encoder.lin(x)
    traj = ((model.head(h) - y) ** 2).mean()
    bev = (h ** 2).mean() + 0.3 * h.mean()
    w = float(model._w_r10_bev_sem)
    return {"traj": traj, "r10_bev_sem": bev, "loss": traj + w * bev}


def _batches(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(8, D, generator=g) * (1.0 + 0.4 * i), torch.randn(8, 1, generator=g)) for i in range(n)]


def _provider(model, batches, traj_w=1.0):
    groups = {"trunk": GS.param_groups(model, GS.GROUP_PREFIXES)["trunk"]}
    runs = [(lambda xy=xy: _losses(model, *xy)) for xy in batches]
    return K.Provider(model, groups, traj_w, iter(runs), {"ckpt": "toy"})


def _closed_form_share(model, xy, w):
    """The analytic share at weight `w` from autograd on the two terms separately (the encoder's own parameters)."""
    ps = list(model.core.encoder.parameters())
    l = _losses(model, *xy)
    gT = torch.autograd.grad(l["traj"], ps, retain_graph=True)
    gB = torch.autograd.grad(l["r10_bev_sem"], ps)
    T = torch.cat([g.flatten() for g in gT]).double()
    B = torch.cat([g.flatten() for g in gB]).double()
    num = w * w * (B @ B) + w * (B @ T)
    return float(num / ((T + w * B) @ (T + w * B)))


# ------------------------------------------------------------------------------------------------------------------------------- #
def test_the_reading_at_the_fixed_weight_is_the_closed_form_share_whatever_weight_the_model_held():
    m = Toy()
    xy = _batches(1)[0]
    p = _provider(m, [xy])
    r = K.read_share(m, next(p.run_losses), p.groups, p.traj_weight)
    assert r["w"] == 1.0 and m._w_r10_bev_sem == 1.0                                    # the driver set the fixed weight (it held 0.37)
    assert r["share"] == pytest.approx(_closed_form_share(m, xy, 1.0), rel=1e-6)
    assert r["lin_rel_err"] < 1e-5 and r["fp32_replay"] is False                        # fp32 toy: the step's own graph, linearity control clean
    # CONTROL: the same reading at a different weight differs (so the equality above is not vacuous) and is that weight's closed form
    r2 = K.read_share(m, next(_provider(m, [xy]).run_losses), p.groups, 1.0, w=3.0)
    assert r2["share"] != pytest.approx(r["share"], rel=1e-3) and r2["share"] == pytest.approx(_closed_form_share(m, xy, 3.0), rel=1e-6)


def test_the_reading_is_exactly_what_the_controller_reads_on_the_same_step():
    m = Toy()
    xy = _batches(1)[0]
    p = _provider(m, [xy])
    r = K.read_share(m, next(p.run_losses), p.groups, 1.0)
    ctl = C.TermDoseController(0.10, 1, "trunk", 0.1, 10.0, 1.0)                        # the REAL controller, due at step 1, w_eff 1.0 == the model's weight
    m2 = Toy()
    m2._w_r10_bev_sem = 1.0
    row = C.read_after_losses(ctl, m2, _losses(m2, *xy), 1, {"trunk": GS.param_groups(m2)["trunk"]}, 1.0)
    assert r["share"] == pytest.approx(row["dcb_share_read"], rel=1e-12)
    assert r["norm_term"] == pytest.approx(row["dcbp_trunk_norm_r10_bev_sem"], rel=1e-12)
    assert r["norm_total"] == pytest.approx(row["dcbp_trunk_norm_total"], rel=1e-12)


def test_calibrate_w_cal_is_a_root_of_the_controllers_own_share_function_and_matches_an_independent_bisection():
    m = Toy()
    rec = K.run(_provider(m, _batches(6)), n=6)
    assert rec["n_readings"] == 6 and len(rec["readings"]) == 6 and [r["batch"] for r in rec["readings"]] == list(range(6))
    sh = [r["share"] for r in rec["readings"]]
    assert rec["share_mean_s_cal"] == pytest.approx(sum(sh) / 6) and rec["share_sd"] == pytest.approx(statistics.stdev(sh))
    assert len(set(round(s, 6) for s in sh)) > 1                                         # the six batches DO give different readings (sd > 0)
    t = rec["recovered_mean"]
    assert not rec["clipped_to_outer_bounds"] and rec["clip_edge"] is None
    assert M.share_at(rec["w_cal"], t["a1sq"], t["a1b"], t["B2"]) == pytest.approx(0.10, abs=1e-9)
    assert rec["share_pred_at_w_cal"] == pytest.approx(0.10, abs=1e-9)
    lo, hi = 0.1, 10.0                                                                   # independent bisection on the same triple
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if M.share_at(mid, t["a1sq"], t["a1b"], t["B2"]) < 0.10:
            lo = mid
        else:
            hi = mid
    assert rec["w_cal"] == pytest.approx(0.5 * (lo + hi), rel=1e-9)
    # the solve is `map_dose_ctl.solve` itself, called once on the mean triple
    assert rec["w_cal"] == M.solve(0.10, t["a1sq"], t["a1b"], t["B2"], 0.1, 10.0)[0]


def test_bounds_are_0p833_and_1p167_times_w_cal_at_three_significant_digits_and_the_argv_strings_round_trip():
    rec = K.run(_provider(Toy(), _batches(6)), n=6)
    w = rec["w_cal"]
    assert rec["bounds"] == [float(f"{0.833 * w:.3g}"), float(f"{1.167 * w:.3g}")]
    assert rec["bounds"][0] <= float(rec["w_argv"]) <= rec["bounds"][1]
    a = rec["argv"]
    assert a["--r10-bev-share-target"] == "0.10" and a["--r10-bev-share-every"] == "500" and a["--r10-bev-share-group"] == "trunk"
    assert M.parse_bounds(a["--r10-bev-w-bounds"]) == tuple(rec["bounds"])
    assert float(a["--w-r10-bev-sem"]) == K.sig(w) and rec["launch_gate__R10B_DOSE_CAL"] == {"w": a["--w-r10-bev-sem"], "bounds": a["--r10-bev-w-bounds"]}
    json.dumps(rec)                                                                      # the whole record is JSON-serialisable
    assert K.sig(2.3456) == 2.35 and K.sig(0.0123456) == 0.0123 and K.sig(123456.0) == 123000.0 and K.sig_str(1.0) == "1.0"


def test_an_unreachable_target_clips_to_the_nearer_outer_bound_and_says_so():
    rec = K.run(_provider(Toy(), _batches(6)), n=6, target=0.9999)                      # no weight in [0.1, 10] gives a 99.99 % trunk share
    assert rec["clipped_to_outer_bounds"] is True and rec["clip_edge"] == "hi" and rec["w_cal"] == pytest.approx(10.0)
    rec2 = K.calibrate([dict(r, a1sq=r["a1sq"] * 1e6) for r in K.run(_provider(Toy(), _batches(6)), n=6)["readings"]], target=1e-9)
    assert rec2["clipped_to_outer_bounds"] is True and rec2["clip_edge"] == "lo" and rec2["w_cal"] == pytest.approx(0.1)


def test_calibrate_is_deterministic_and_a_pure_function_of_the_readings():
    rd = K.run(_provider(Toy(), _batches(6)), n=6)["readings"]
    a, b = K.calibrate(rd), K.calibrate(list(rd))
    assert a == b


def test_RED_refusals():
    m = Toy()
    m._r10_bev_dose_ctl = C.TermDoseController(0.10, 1, "trunk", 0.1, 10.0, 1.0)         # a controller attached: the calibration is controller-OFF
    p = _provider(m, _batches(1))
    with pytest.raises(SystemExit, match="controller OFF"):
        K.read_share(m, next(p.run_losses), p.groups, 1.0)
    m = Toy()
    with pytest.raises(SystemExit, match="gave 3 batches"):                              # fewer batches than the sealed six
        K.run(_provider(m, _batches(3)), n=6)
    # a term with no gradient on the group (detached) -> refused, not a silent zero share
    def dead():
        l = _losses(m, *_batches(1)[0])
        l["r10_bev_sem"] = l["r10_bev_sem"].detach()
        return l
    with pytest.raises(SystemExit, match="no gradient|probe row carries no|non-finite or zero"):
        K.read_share(m, dead, {"trunk": GS.param_groups(m)["trunk"]}, 1.0)
    with pytest.raises(ValueError):
        K.calibrate([{"share": 0.1, "a1sq": 1.0, "a1b": 0.1, "B2": 1.0}])               # one reading has no sd


def test_RED_mutation_a_driver_that_does_not_set_the_fixed_weight_reads_a_different_share(monkeypatch):
    """Delete the `setattr(model, WEIGHT_ATTR, w)` line (simulated): the reading is taken at the model's own 0.37 and the closed-form check goes RED."""
    m = Toy()
    xy = _batches(1)[0]
    p = _provider(m, [xy])
    good = K.read_share(m, next(p.run_losses), p.groups, 1.0)["share"]
    m._w_r10_bev_sem = 0.37
    p = _provider(m, [xy])
    unset = GS.measure(GS.term_tensors(_losses(m, *xy), GS.weights_of(m, 1.0), ("r10_bev_sem",)), _losses(m, *xy)["loss"], p.groups, prefix="dcbp_")
    unset_share = unset["dcbp_trunk_proj_r10_bev_sem"]
    assert unset_share != pytest.approx(good, rel=1e-3)


def test_the_bf16_trunk_path_takes_the_fp32_replay(monkeypatch):
    """With a bf16 lever present the reading goes through `grad_share.fp32_replay` (prefix dcbp_, keep only the term), as `probe_before_forward` does."""
    m = Toy()
    m.core.encoder.memory_levers = {"bf16": True}
    calls = {}
    real = GS.fp32_replay

    def spy(model, run_losses, groups, weights, *, prefix="gs_", keep=None):
        calls.update(prefix=prefix, keep=tuple(keep))
        return real(model, run_losses, groups, weights, prefix=prefix, keep=keep)
    monkeypatch.setattr(GS, "fp32_replay", spy)
    p = _provider(m, _batches(1))
    r = K.read_share(m, next(p.run_losses), p.groups, 1.0)
    assert calls == {"prefix": "dcbp_", "keep": ("r10_bev_sem",)} and r["fp32_replay"] is True
    assert m.core.encoder.memory_levers["bf16"] is True                                  # restored


def test_main_writes_the_record_through_a_provider_hook(tmp_path, monkeypatch):
    argv_json = tmp_path / "a.argv.json"
    argv_json.write_text('{"argv": []}', encoding="utf-8")
    mod = tmp_path / "toyprov.py"
    mod.write_text("import sys\nsys.path.insert(0, %r)\nfrom test_r10bev_calibrate import Toy, _provider, _batches\n"
                   "def make(args):\n    return _provider(Toy(), _batches(6))\n" % str(HERE), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    out = tmp_path / "cal.json"
    assert K.main(["--provider", "toyprov:make", "--ckpt", "x.pt", "--argv-json", str(argv_json), "--out", str(out)]) == 0
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["n_readings"] == 6 and rec["provenance"]["ckpt"] == "x.pt" and len(rec["provenance"]["argv_json_sha256"]) == 64
    assert math.isfinite(rec["w_cal"]) and set(rec["argv"]) >= {"--w-r10-bev-sem", "--r10-bev-w-bounds"}
