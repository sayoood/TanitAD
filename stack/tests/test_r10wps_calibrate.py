"""R10-WPS dose calibration (`scripts/r10wps_calibrate.py` + `scripts/r10wps_provider.py`, PREREG_R10WPS sec. 2 / R10W-CALIBRATION). CPU only.

WHAT IS REAL AND WHAT IS A STAND-IN (said once, here):
  * REAL: `compute_losses_v3` and the R10-WPS lever on the SAME tiny CPU rig as tests/test_r10_wps.py (`_build`, `_batch`, `_args` are imported from it, unedited): the share is read
    through the trainer's own loss dict with the head attached (`W.attach`), at the fixed weight 1.0, six different batches.
  * REAL: the P4 controller (`r10_dose_wire.read_after_losses` over `refcv10_dose.ShareDoseController`) read on the very same step: the calibration reading equals its share.
  * REAL: `map_dose_ctl.solve` -- the one solve R10-BEV's calibration, `bev_dose_ctl`, `refcv10_dose` and this tool all call (pinned by identity and by value).
  * REAL: the minted argv `ops/runs.d/nt-r10wps-s0.argv.json`, through the trainer's own parser and `refcv10_wps.pin_args`.
  * STAND-IN (declared): the provider's trainer capture is run on a lever-less tiny smoke trainer (`--smoke --synth-episodes`; the lever needs `--v2-cache`, the 10 cm map GT, the rig
    extrinsics and the NAVSIM store, none of which exist on the dev box), with an `r10_wps` TERM added around the trainer's own `compute_losses_v3` (the form of the r10bev provider test).
    The term's reachability in the real trainer is test_r10_wps.py's, not this file's.
CONTROLS (exact): an unlabelled batch reads share 0.0 and norm 0.0 EXACTLY and the tool refuses it; weight 0 / the term off leave no probe row and the tool refuses; a term forced in at
weight 0.0 reads exactly 0.0. MUTATIONS (`MUTATE` seams; each must go RED, and the `test_MUTATION_*` meta-tests keep that fact green): other_term, no_weight, other_group, skip_replay
(calibrate) and no_resume, drop_weight, keep_ctl, write_argv (provider).
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_gate as LG  # noqa: E402
import r10_pin_state as H  # noqa: E402  (state-aware helpers: the calibration pins open or written)
import r10bev_calibrate as KB  # noqa: E402
import r10wps_calibrate as K  # noqa: E402
import r10wps_provider as P  # noqa: E402
import refc_v3_train as T  # noqa: E402
from tanitad.refs import refcv10_dose as RD  # noqa: E402
from tanitad.refs import refcv10_wps as W  # noqa: E402
from tanitad.train import bev_dose_ctl as BDC  # noqa: E402
from tanitad.train import grad_share as GS  # noqa: E402
from tanitad.train import map_dose_ctl as M  # noqa: E402
from tanitad.train import r10_dose_wire as DW  # noqa: E402

import test_r10_wps as TW  # noqa: E402  (the lever's own rig; imported, never edited)

MINTED = ROOT / "ops" / "runs.d" / "nt-r10wps-s0.argv.json"
D = 6


# ======================================================================================================================================== toy (closed form)
class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.core = torch.nn.Module()
        self.core.encoder = torch.nn.Module()
        self.core.encoder.lin = torch.nn.Linear(D, 3, bias=False)
        self.head = torch.nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            self.core.encoder.lin.weight.copy_(torch.linspace(-1, 1, 3 * D).reshape(3, D))
            self.head.weight.copy_(torch.tensor([[0.7, -0.4, 0.9]]))
        self._w_r10_wps = 0.37                         # deliberately NOT 1.0: the driver must set the fixed weight itself


def _toy_losses(model, x, y):
    h = model.core.encoder.lin(x)
    traj = ((model.head(h) - y) ** 2).mean()
    wps = (h ** 2).mean() + 0.3 * h.mean()
    return {"traj": traj, "r10_wps": wps, "loss": traj + float(model._w_r10_wps) * wps}


def _toy_batches(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(8, D, generator=g) * (1.0 + 0.4 * i), torch.randn(8, 1, generator=g)) for i in range(n)]


def _toy_provider(model, batches, traj_w=1.0):
    groups = {"trunk": GS.param_groups(model, GS.GROUP_PREFIXES)["trunk"]}
    return KB.Provider(model, groups, traj_w, iter([(lambda xy=xy: _toy_losses(model, *xy)) for xy in batches]), {"ckpt": "toy"})


def _toy_closed_form(model, xy, w):
    ps = list(model.core.encoder.parameters())
    l = _toy_losses(model, *xy)
    T_ = torch.cat([g.flatten() for g in torch.autograd.grad(l["traj"], ps, retain_graph=True)]).double()
    B_ = torch.cat([g.flatten() for g in torch.autograd.grad(l["r10_wps"], ps)]).double()
    return float((w * w * (B_ @ B_) + w * (B_ @ T_)) / ((T_ + w * B_) @ (T_ + w * B_)))


def _check_toy_reading():
    """The claim every mutation must break: the reading is the r10_wps closed-form share at the FIXED weight 1.0, on the trunk, whatever the model held."""
    m = Toy()
    xy = _toy_batches(1)[0]
    p = _toy_provider(m, [xy])
    r = K.read_share(m, next(p.run_losses), p.groups, p.traj_weight)
    assert r["w"] == 1.0 and m._w_r10_wps == 1.0
    assert r["share"] == pytest.approx(_toy_closed_form(m, xy, 1.0), rel=1e-6)
    return r


def test_the_reading_at_the_fixed_weight_is_the_closed_form_r10_wps_share_whatever_weight_the_model_held():
    r = _check_toy_reading()
    assert r["lin_rel_err"] < 1e-5 and r["fp32_replay"] is False
    m = Toy()
    xy = _toy_batches(1)[0]
    p = _toy_provider(m, [xy])
    r3 = K.read_share(m, next(p.run_losses), p.groups, 1.0, w=3.0)                         # CONTROL: a different weight reads a different, equally closed-form share
    assert r3["share"] != pytest.approx(r["share"], rel=1e-3) and r3["share"] == pytest.approx(_toy_closed_form(m, xy, 3.0), rel=1e-6)


@pytest.mark.parametrize("mut", ["other_term", "no_weight", "other_group"])
def test_MUTATION_calibrate_reading_mutations_go_RED(monkeypatch, mut):
    monkeypatch.setattr(K, "MUTATE", mut)
    with pytest.raises((AssertionError, SystemExit)):
        _check_toy_reading()


def test_the_bf16_trunk_path_takes_the_fp32_replay_of_the_term_only_and_skipping_it_goes_RED(monkeypatch):
    calls = []
    real = GS.fp32_replay

    def spy(model, run_losses, groups, weights, *, prefix="gs_", keep=None):
        calls.append((prefix, tuple(keep)))
        return real(model, run_losses, groups, weights, prefix=prefix, keep=keep)
    monkeypatch.setattr(GS, "fp32_replay", spy)

    def go():
        m = Toy()
        m.core.encoder.memory_levers = {"bf16": True}
        p = _toy_provider(m, _toy_batches(1))
        r = K.read_share(m, next(p.run_losses), p.groups, 1.0)
        assert calls == [("dosep_", ("r10_wps",))] and r["fp32_replay"] is True
        assert m.core.encoder.memory_levers["bf16"] is True                                # restored
    go()
    calls.clear()
    monkeypatch.setattr(K, "MUTATE", "skip_replay")
    with pytest.raises(AssertionError):
        go()


# ======================================================================================================================================== the solve
def test_the_solve_is_the_one_function_every_controller_calls_and_gives_the_analytic_root_on_planted_shares():
    assert RD._m.solve is M.solve and KB._m.solve is M.solve and K._m is M                 # R10-BEV's calibration, bev_dose_ctl, refcv10_dose, this tool: ONE object
    a1sq, a1b, B2 = 4.0, 1.0, 100.0                                                        # planted: share(k) = (4k^2 + k) / (4k^2 + 2k + 100); at k=1 it is 0.047, OUTSIDE the P4 band
    # target 0.10: 4k^2 + k = 0.1 (4k^2 + 2k + 100)  ->  3.6 k^2 + 0.8 k - 10 = 0  ->  k = (-0.8 + sqrt(0.64 + 4 * 3.6 * 10)) / 7.2
    k_true = (-0.8 + math.sqrt(0.64 + 4 * 3.6 * 10.0)) / 7.2
    rds = [{"share": M.share_at(1.0, a1sq, a1b, B2), "a1sq": a1sq, "a1b": a1b, "B2": B2}] * 3
    rec = K.calibrate(rds)
    assert rec["w_cal"] == pytest.approx(k_true, rel=1e-12) and not rec["clipped_to_outer_bounds"] and rec["clip_edge"] is None
    assert rec["w_argv"] == repr(K.sig(k_true)) and rec["argv"] == {"--w-r10-wps": rec["w_argv"]} and rec["launch_gate__R10W_DOSE_CAL"] == {"w": rec["w_argv"]}
    # ... equal, value for value, to what the P4 controller and R10-BEV's controller solve at the same inputs (root inside both ranges)
    A2, AB = a1sq, a1b
    T2 = A2 + 2 * AB + B2
    rd = RD.Reading(norm={"r10_wps": math.sqrt(A2)}, proj={"r10_wps": (AB + A2) / T2}, norm_total=math.sqrt(T2))
    ctl = RD.ShareDoseController([RD.TermSpec("r10_wps", 1.0, lo=0.05, hi=0.15, target=0.10, w_lo=0.01, w_hi=10.0)], every=1, prefix="dose_")
    assert ctl.update(rd)["dose_r10_wps_w"] == pytest.approx(rec["w_cal"], rel=1e-12)                               # P4 (the alternative the prereg names)
    bc = BDC.TermDoseController(0.10, 1, "trunk", 0.1, 10.0, 1.0)
    probe = {"dcbp_trunk_norm_r10_bev_sem": math.sqrt(A2), "dcbp_trunk_norm_total": math.sqrt(T2), "dcbp_trunk_proj_r10_bev_sem": (AB + A2) / T2}
    assert bc.fire(probe, 1)["dcb_w_eff"] == pytest.approx(rec["w_cal"], rel=1e-12)                                 # R10-BEV's controller (hence its calibration)
    # the R10-BEV calibration tool's own `calibrate` on the same triple, over ITS range: the same w_cal
    rb = KB.calibrate(rds)
    assert rb["w_cal"] == pytest.approx(rec["w_cal"], rel=1e-12) and rb["w_argv"] == rec["w_argv"]   # bisection over [0.1,10] vs [0.01,10]: ulp-different brackets, the SAME 3-sf weight


def test_an_unreachable_target_clips_to_the_nearer_end_of_0p01_10_and_says_so():
    rec = K.run(_toy_provider(Toy(), _toy_batches(6)), n=6, target=0.9999)
    assert rec["clipped_to_outer_bounds"] is True and rec["clip_edge"] == "hi" and rec["w_cal"] == pytest.approx(10.0) and rec["outer_bounds"] == [0.01, 10.0]
    rds = K.run(_toy_provider(Toy(), _toy_batches(6)), n=6)["readings"]
    rec2 = K.calibrate([dict(r, a1sq=r["a1sq"] * 1e6) for r in rds], target=1e-9)
    assert rec2["clipped_to_outer_bounds"] is True and rec2["clip_edge"] == "lo" and rec2["w_cal"] == pytest.approx(0.01)
    assert K.calibrate(rds) == K.calibrate(list(rds))                                      # pure and deterministic


def test_the_record_carries_six_readings_sd_s_cal_w_cal_at_three_sf_and_the_clip_flag():
    rec = K.run(_toy_provider(Toy(), _toy_batches(6)), n=6)
    assert rec["n_readings"] == 6 and len(rec["readings"]) == 6 and len(rec["shares"]) == 6 and [r["batch"] for r in rec["readings"]] == list(range(6))
    sh = [r["share"] for r in rec["readings"]]
    assert rec["share_mean_s_cal"] == pytest.approx(sum(sh) / 6) and rec["share_sd"] == pytest.approx(statistics.stdev(sh)) and rec["share_sd"] > 0
    assert rec["term"] == "r10_wps" and rec["group"] == "trunk" and rec["target"] == 0.10 and rec["w_fixed"] == 1.0
    assert "clipped_to_outer_bounds" in rec and "clip_edge" in rec
    assert float(rec["w_argv"]) == float(f"{rec['w_cal']:.3g}") and rec["share_pred_at_w_cal"] == pytest.approx(0.10, abs=1e-9)
    t = rec["recovered_mean"]
    assert rec["w_cal"] == M.solve(0.10, t["a1sq"], t["a1b"], t["B2"], 0.01, 10.0)[0]
    assert "bounds" not in rec and set(rec["argv"]) == {"--w-r10-wps"}                     # a FIXED weight: no band, no bounds, nothing but w_cal
    json.dumps(rec)


def test_RED_refusals_on_the_toy():
    m = Toy()
    for attr, ctl in ((DW.MODEL_ATTR, object()), (BDC.MODEL_ATTR, object()), ("_map_dose_ctl", object())):
        mm = Toy()
        setattr(mm, attr, ctl)
        p = _toy_provider(mm, _toy_batches(1))
        with pytest.raises(SystemExit, match="every controller OFF"):
            K.read_share(mm, next(p.run_losses), p.groups, 1.0)
    with pytest.raises(SystemExit, match="gave 3 batches"):
        K.run(_toy_provider(m, _toy_batches(3)), n=6)
    with pytest.raises(ValueError):
        K.calibrate([{"share": 0.1, "a1sq": 1.0, "a1b": 0.1, "B2": 1.0}])

    def dead():
        l = _toy_losses(m, *_toy_batches(1)[0])
        l["r10_wps"] = l["r10_wps"].detach()
        return l
    with pytest.raises(SystemExit, match="refusing to calibrate on nothing"):
        K.read_share(m, dead, {"trunk": GS.param_groups(m)["trunk"]}, 1.0)


# ======================================================================================================================================== the REAL compute_losses_v3 rig
def _real(w=1.0):
    m, cfg = TW._build()
    W.attach(m, TW._args(w=w))
    groups = {"trunk": GS.param_groups(m, GS.GROUP_PREFIXES)["trunk"]}
    return m, cfg, groups


def _closure(m, cfg, seed, labelled=(True, True)):
    bt = TW._batch(cfg, labelled=labelled, seed=seed)
    return lambda: TW._losses(m, bt, seed=5 + seed)


@pytest.fixture(scope="module")
def real_rig():
    return _real()


def test_REAL_the_tool_reads_a_nonzero_r10_wps_trunk_share_at_weight_1_through_the_real_loss(real_rig):
    m, cfg, groups = real_rig
    m._w_r10_wps = 0.37
    r = K.read_share(m, _closure(m, cfg, 3), groups, 1.0)
    assert m._w_r10_wps == 1.0 and r["w"] == 1.0
    assert 0.0 < r["share"] < 1.0 and r["norm_term"] > 0.0 and r["norm_total"] > 0.0 and r["a1sq"] > 0.0 and r["lin_rel_err"] < 1e-4 and r["fp32_replay"] is False
    # CONTROL: the same step read at weight 3.0 is a different share (so the weight is really what is being read)
    r3 = K.read_share(m, _closure(m, cfg, 3), groups, 1.0, w=3.0)
    assert r3["share"] > r["share"]


def test_REAL_the_reading_is_exactly_what_the_P4_controller_reads_on_the_same_step(real_rig):
    """TWO controller branches, two honest statements, both on ONE loss dict (the tiny rig's forward is not bit-repeatable call to call: two closures drift ~1.5e-4 relative on the share,
    so the comparison hands every reader the SAME graph). The bf16 branch (the Thor run: the trunk is bf16) gives the controller the fp32-REPLAY row of `grad_share`: the tool's reading
    is that row, EXACTLY. The fp32 branch (`refcv10_dose.measure`) projects on the gradient of the TOTAL loss, `grad_share.measure` on the sum of the separated gradients: they differ
    by the linearity error (`lin_rel_err`) and by nothing else, asserted against `lin_rel_err` itself."""
    m, cfg, groups = real_rig
    losses = _closure(m, cfg, 4)()
    r = K.read_share(m, lambda: losses, groups, 1.0)
    assert float(m._w_r10_wps) == 1.0
    ctl = RD.ShareDoseController([RD.TermSpec("r10_wps", 1.0, lo=0.05, hi=0.15, w_lo=0.01, w_hi=10.0)], every=1, prefix="dose_")
    replay = GS.measure(GS.term_tensors(losses, GS.weights_of(m, 1.0), ("r10_wps",)), losses["loss"], groups, prefix="dosep_")      # what fp32_replay returns, row for row
    row = DW.read_after_losses(ctl, m, losses, 1, groups, 1.0, replay=replay)
    assert r["share"] == pytest.approx(row["dose_r10_wps_share"], rel=1e-12) and r["norm_term"] == pytest.approx(replay["dosep_trunk_norm_r10_wps"], rel=1e-12)
    assert r["norm_total"] == pytest.approx(row["dose_norm_total"], rel=1e-12)
    ctl2 = RD.ShareDoseController([RD.TermSpec("r10_wps", 1.0, lo=0.05, hi=0.15, w_lo=0.01, w_hi=10.0)], every=1, prefix="dose_")
    row2 = DW.read_after_losses(ctl2, m, losses, 1, groups, 1.0)                                                                     # the fp32 (non-replay) branch
    assert abs(r["share"] - row2["dose_r10_wps_share"]) / r["share"] <= 4.0 * r["lin_rel_err"] + 1e-9


def test_REAL_six_batches_calibrate_to_a_record_with_all_six_readings(real_rig):
    m, cfg, groups = real_rig
    p = KB.Provider(m, groups, 1.0, iter([_closure(m, cfg, 3 + i) for i in range(6)]), {"ckpt": "real-tiny"})
    rec = K.run(p, n=6)
    assert len(rec["readings"]) == 6 and rec["share_sd"] > 0.0 and len(set(round(s, 9) for s in rec["shares"])) == 6
    assert rec["share_mean_s_cal"] == pytest.approx(sum(rec["shares"]) / 6)
    t = rec["recovered_mean"]
    assert rec["w_cal"] == M.solve(0.10, t["a1sq"], t["a1b"], t["B2"], 0.01, 10.0)[0]
    assert float(rec["w_argv"]) == float(f"{rec['w_cal']:.3g}") and "clipped_to_outer_bounds" in rec
    if not rec["clipped_to_outer_bounds"]:
        assert rec["share_pred_at_w_cal"] == pytest.approx(0.10, abs=1e-9)
    json.dumps(rec)


def test_REAL_ZERO_CONTROLS_an_unlabelled_batch_reads_exactly_zero_and_is_refused(real_rig):
    m, cfg, groups = real_rig
    raw = K.raw_probe(m, _closure(m, cfg, 3, labelled=(False, False)), groups, 1.0)
    assert raw["share"] == 0.0 and raw["norm_term"] == 0.0 and raw["norm_total"] > 0.0      # the instrument's zero is EXACT, and the total still has a gradient (the control is live)
    with pytest.raises(SystemExit, match="non-finite or zero reading"):
        K.read_share(m, _closure(m, cfg, 3, labelled=(False, False)), groups, 1.0)
    # a term forced into the reading at weight 0.0 reads exactly 0.0 (the instrument itself, not the refusal)
    losses = _closure(m, cfg, 3)()
    ps = groups["trunk"]
    row = GS.measure({"r10_wps": 0.0 * losses["r10_wps"], "rest": losses["loss"]}, losses["loss"], {"trunk": ps}, prefix="dosep_")
    assert row["dosep_trunk_proj_r10_wps"] == 0.0 and row["dosep_trunk_norm_r10_wps"] == 0.0


def test_REAL_ZERO_CONTROLS_weight_zero_and_the_term_off_leave_no_reading_and_are_refused():
    m, cfg, groups = _real(w=1.0)
    m._w_r10_wps = 0.0
    raw = K.raw_probe(m, _closure(m, cfg, 3), groups, 1.0, w=0.0)                           # weight 0 = "not a term": the probe row has no r10_wps entry
    assert math.isnan(raw["share"]) and math.isnan(raw["norm_term"])
    with pytest.raises(SystemExit, match="term weight read back|refusing to calibrate on nothing"):
        K.read_share(m, _closure(m, cfg, 3), groups, 1.0, w=0.0)
    m2, cfg2 = TW._build()                                                                  # the term OFF: no lever attached, no r10_wps in the loss dict
    g2 = {"trunk": GS.param_groups(m2, GS.GROUP_PREFIXES)["trunk"]}
    bt = TW._batch(cfg2)
    with pytest.raises(SystemExit, match="refusing to calibrate on nothing"):
        K.read_share(m2, lambda: TW._losses(m2, bt), g2, 1.0)


# ======================================================================================================================================== the provider: argv
def _committed():
    return json.loads(MINTED.read_text(encoding="utf-8"))["argv"]


def _minted():
    """The minted argv in its PENDING form, in BOTH pin states: the committed one while `_R10W_DOSE_CAL` is open, and a COPY with the placeholder planted once the
    pin is written (the committed file then carries the measured value; the provider's rewrite arms are about the placeholder form and must keep reading it)."""
    return H.wps_pending(_committed())


def test_the_committed_minted_argv_matches_the_pin_state_and_the_provider_rewrites_it_either_way():
    c = _committed()
    if LG._R10W_DOSE_CAL is None:
        assert c == _minted() and P.PENDING in c                                            # pin open: the committed argv IS the pending form
    else:
        assert P.PENDING not in c and H.val_of(c, "--w-r10-wps") == str(LG._R10W_DOSE_CAL["w"])
        assert P.PENDING in _minted() and sum(1 for a, b in zip(c, _minted()) if a != b) == 1        # the planted copy differs ONLY at the dose value
    for doc in (c, _minted()):                                                              # the provider's rewrite: no placeholder survives, the weight is the fixed 1.0, either way
        argv, _ = P.trainer_argv(doc, out_dir="/s", env={})
        assert not [t for t in argv if "@@FILL" in t or P.PENDING in t] and P.flag_value(argv, "--w-r10-wps") == "1.0"


def _table(a):
    t, cur = {}, None
    for x in a:
        if P._is_flag(x):
            cur = x
            t[cur] = []
        elif cur is not None:
            t[cur].append(x)
    return t


def test_the_rewrite_of_the_real_minted_argv_moves_exactly_the_documented_flags_in_memory_and_parses_with_the_trainers_own_parser():
    doc = _minted()
    before = list(doc)
    assert P.PENDING in doc and "--r10-wps" in doc                                          # the premise: the minted argv is the pending form
    argv, dep = P.trainer_argv(doc, out_dir="/scratch/run", env={})
    assert doc == before and argv is not doc                                                # the minted list is not touched
    assert not [t for t in argv if "@@FILL" in t or P.PENDING in t]
    assert P.flag_value(argv, "--w-r10-wps") == "1.0" and P.flag_value(argv, "--out") == "/scratch/run"
    t0, t1 = _table(doc), _table(argv)
    # AMENDMENT 2 (sealed sha256 c303f9a9): the minted argv now carries the five P4 dose flags; the provider's documented departure REMOVES them (calibration is at a fixed weight, controller OFF)
    assert {k for k in set(t0) | set(t1) if t0.get(k) != t1.get(k)} == {"--w-r10-wps", "--out"} | set(P.CTL_FLAGS)
    assert all(f in t0 and f not in t1 for f in P.CTL_FLAGS) and dep["controller flags"].startswith("REMOVED")
    ns = T.build_parser().parse_args(argv)
    assert ns.w_r10_wps == 1.0 and ns.r10_wps is True
    W.pin_args(ns)                                                                          # the lever's refusals, both directions
    assert DW.is_on(ns) is False and DW.controller_for(ns) is None
    # the label store is a PARAMETER (it is being rebuilt): env overrides path and md5
    argv2, dep2 = P.trainer_argv(doc, out_dir="/s", env={"R10WPS_LABELS": "/new/store.zip", "R10WPS_LABELS_MD5": "1" * 32})
    assert P.flag_value(argv2, "--r10-wps-labels") == "/new/store.zip" and P.flag_value(argv2, "--r10-wps-labels-md5") == "1" * 32 and "--r10-wps-labels" in dep2
    # a P4 controller flag in the argv is REMOVED (every controller OFF)
    argv3, dep3 = P.trainer_argv(P.set_flag(P.set_flag(doc, "--r10-dose-terms", "r10_wps"), "--r10-dose-every", "250"), out_dir="/s", env={})
    assert P._find(argv3, "--r10-dose-terms") < 0 and P._find(argv3, "--r10-dose-every") < 0 and "REMOVED" in dep3["controller flags"]


def test_foreign_argvs_and_unfilled_markers_are_refused():
    with pytest.raises(SystemExit, match="not an R10-WPS argv"):
        P.trainer_argv(P.set_flag(_minted(), "--r10-wps", None), out_dir="/s", env={})
    with pytest.raises(SystemExit, match="R10WPS_LABELS"):
        P.trainer_argv(P.set_flag(_minted(), "--r10-wps-labels", "@@FILL:wps_labels@@"), out_dir="/s", env={})


def _assert_controller_off(argv):
    ns = T.build_parser().parse_args(argv)
    assert DW.is_on(ns) is False and DW.controller_for(ns) is None


def test_MUTATION_drop_weight_and_keep_ctl_go_RED(monkeypatch):
    monkeypatch.setattr(P, "MUTATE", "drop_weight")
    with pytest.raises(SystemExit, match="placeholder"):                                    # PENDING-CALIBRATION would reach the trainer's float()
        P.trainer_argv(_minted(), out_dir="/s", env={})
    monkeypatch.setattr(P, "MUTATE", "keep_ctl")
    argv, _ = P.trainer_argv(P.set_flag(_minted(), "--r10-dose-terms", "r10_wps"), out_dir="/s", env={})
    assert P._find(argv, "--r10-dose-terms") >= 0                                           # the controller flag stays ...
    with pytest.raises(AssertionError):                                                     # ... so the claim "every controller is OFF in the trainer's own parse" goes RED
        _assert_controller_off(argv)
    monkeypatch.setattr(P, "MUTATE", "")
    _assert_controller_off(P.trainer_argv(P.set_flag(_minted(), "--r10-dose-terms", "r10_wps"), out_dir="/s", env={})[0])


# ======================================================================================================================================== the provider: the real tiny trainer
SRC_STEPS, STEP = 10, 10


def _smoke(out, steps, *extra):
    return ["--arm", "hier", "--out", str(out), "--smoke", "--synth-episodes", "2", "--steps", str(steps), "--batch", "2", "--device", "cpu", "--log-every", "1",
            "--save-every", "5", "--warmup", "2", "--workers", "0", *extra]


@pytest.fixture(scope="module")
def trainer_rig(tmp_path_factory):
    d = tmp_path_factory.mktemp("r10wps_prov")
    src = d / "a1src"
    T.main(_smoke(src, SRC_STEPS))                                                          # the SOURCE run (stands for A1): a real ckpt.pt at step 10
    ck = src / "ckpt.pt"
    st = torch.load(ck, map_location="cpu", weights_only=False)
    assert int(st["step"]) == STEP
    dp = d / "minted.argv.json"
    dp.write_text(json.dumps({"run": "tiny", "argv": _smoke(d / "launch_out", 20)}), encoding="utf-8")
    return {"dir": d, "ck": ck, "doc": dp}


@pytest.fixture()
def standin(monkeypatch):
    """The `r10_wps` TERM around the trainer's OWN compute_losses_v3 (attached; loss += w * term, w = model._w_r10_wps, set by the driver)."""
    orig = T.compute_losses_v3

    def wrapped(model, batch, device, *a, **kw):
        out = orig(model, batch, device, *a, **kw)
        if model.training:
            t = out["traj"] ** 2 + 0.1 * out["loss"]
            out["r10_wps"] = t
            out["loss"] = out["loss"] + float(getattr(model, "_w_r10_wps", 0.0)) * t
        return out
    monkeypatch.setattr(T, "compute_losses_v3", wrapped)
    monkeypatch.setattr(P, "REQUIRE_LEVER", False)
    return wrapped


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _run_main(rig, tmp_path, n=6, name="cal.json"):
    out = tmp_path / name
    rc = K.main(["--provider", "r10wps_provider:provide", "--ckpt", str(rig["ck"]), "--argv-json", str(rig["doc"]), "--out", str(out), "--n-readings", str(n)])
    assert rc == 0
    return json.loads(out.read_text(encoding="utf-8"))


def _check_end_to_end(rig, tmp_path, monkeypatch):
    monkeypatch.setenv("R10WPS_CAL_WORKDIR", str(tmp_path / "w"))
    before = _sha(rig["doc"])
    rec = _run_main(rig, tmp_path)
    assert _sha(rig["doc"]) == before, "the tool wrote the minted argv"
    assert rec["n_readings"] == 6 and len(rec["shares"]) == 6 and all(0.0 < s < 1.0 for s in rec["shares"])
    pv = rec["provenance"]
    assert pv["trainer_step"] == STEP and pv["ckpt_sha256"] == P.sha256_file(rig["ck"]) and pv["argv_json_sha256"] == before
    assert pv["model_vs_ckpt"]["differing"] == [] and (math.isnan(pv["w_in_force"]) or pv["w_in_force"] == 1.0) and pv["trainer_argv"][pv["trainer_argv"].index("--out") + 1] != str(rig["dir"] / "launch_out")
    assert rec["argv"] == {"--w-r10-wps": rec["w_argv"]}
    return rec


def test_SMOKE_the_driver_end_to_end_on_the_callers_first_state_never_writes_the_argv_and_deletes_its_scratch(trainer_rig, standin, monkeypatch, tmp_path, capsys):
    rec = _check_end_to_end(trainer_rig, tmp_path, monkeypatch)
    assert not any((tmp_path / "w").glob("run_*"))                                          # the scratch ckpt copy was deleted
    assert "write into launch_gate._R10W_DOSE_CAL" in capsys.readouterr().out and rec["w_cal"] > 0


@pytest.mark.parametrize("mut", ["write_argv", "no_resume"])
def test_MUTATION_provider_mutations_go_RED(trainer_rig, standin, monkeypatch, tmp_path, mut):
    monkeypatch.setattr(P, "MUTATE", mut)
    snapshot = trainer_rig["doc"].read_bytes()
    try:
        with pytest.raises((AssertionError, SystemExit)):
            _check_end_to_end(trainer_rig, tmp_path, monkeypatch)
    finally:
        trainer_rig["doc"].write_bytes(snapshot)                                            # the mutation scribbled on the rig's OWN scratch argv: restore it


def test_a_checkpoint_without_a_step_is_refused(trainer_rig, standin, monkeypatch, tmp_path):
    monkeypatch.setenv("R10WPS_CAL_WORKDIR", str(tmp_path / "w2"))
    st = torch.load(trainer_rig["ck"], map_location="cpu", weights_only=False)
    bad = tmp_path / "nostep.pt"
    torch.save({"model": st["model"]}, bad)

    class A:
        ckpt, argv_json, out, n_readings = str(bad), str(trainer_rig["doc"]), str(tmp_path / "c.json"), 6
    with pytest.raises(SystemExit, match="no 'step'"):
        P.provide(A)


def test_the_r10bev_calibrate_tool_is_untouched_by_this_build():
    """`r10bev_calibrate.py` / `r10bev_provider.py` are imported, not edited: their sealed constants are still R10-BEV's."""
    assert KB.TERM == "r10_bev_sem" and KB.OUTER == (0.1, 10.0) and KB.PREFIX == "dcbp_"
    assert K.TERM == "r10_wps" and K.OUTER == (0.01, 10.0) and K.PREFIX == "dosep_" and K.WEIGHT_ATTR == "_w_r10_wps"
