"""PREREG_R10WPS sec. 8 S2.2's control: the extra `--grad-share-at` readings (the `r10_wps` term separated, 6 rows) are an INSTRUMENT change, admissible only if
N training steps WITH a reading and WITHOUT one give bit-identical parameters. The seal says a difference is REPORTED, never hidden, and never "fixed" here.

REAL: `compute_losses_v3`, the R10-WPS lever, `T.build_optimizer` on the tiny CPU rig of tests/test_r10_wps.py (imported, unedited). The loop is the trainer's own order
(scripts/refc_v3_train.py ~12143-12253): [bf16 trunk only: `grad_share.fp32_replay` BEFORE the forward] -> `compute_losses_v3` -> [fp32 trunk: `grad_share.measure` on the
training graph, before backward] -> `zero_grad` -> `backward` -> `step`. The RNG is seeded ONCE and then evolves, so a reading that consumes RNG shows up (the rig's
`_losses` reseeds every call, which would hide exactly that). Both reading paths are run: `measure` (the fp32 trunk's) and `fp32_replay` (the bf16 trunk's; the rig has no
bf16 lever, so the replay runs its forward + RNG fork + buffer/generator restore with zero levers switched -- the lever toggling itself is NOT exercised here: UNVERIFIED on CPU).
CONTROL: a reading that nudges one parameter must be seen as a difference (MUTATION), so the comparison can fail.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import refc_v3_train as T  # noqa: E402
from tanitad.refs import refcv10_wps as W  # noqa: E402
from tanitad.train import grad_share as GS  # noqa: E402

import test_r10_wps as TW  # noqa: E402  (the lever's own rig; imported, never edited)

N = 3                                   # training steps
READ_AT = 2                             # the (1-based) step that carries the extra reading
KEEP = GS.parse_keep("tac_v6,map_hires,r10_wps")        # the S2.2 terms


def _train(reading: str | None):
    """N steps; `reading` None | "measure" | "replay" taken at step READ_AT. -> (model state, optimizer state, global RNG states, the reading row)."""
    m, cfg = TW._build()
    W.attach(m, TW._args(w=1.0))
    opt = T.build_optimizer(m, TW._opt_args())
    groups = GS.param_groups(m)
    torch.manual_seed(1234)
    random.seed(7)
    np.random.seed(7)
    m.train()
    row = {}
    for i in range(1, N + 1):
        bt = TW._batch(cfg, seed=3 + i)
        due = reading is not None and i == READ_AT
        replay = None
        if due and reading == "replay":
            replay = GS.fp32_replay(m, lambda: T.compute_losses_v3(m, bt, "cpu", mode="diffusion", log_metrics=False), groups, GS.weights_of(m, T.TRAJ_WEIGHT), keep=KEEP)
        losses = T.compute_losses_v3(m, bt, "cpu", mode="diffusion", log_metrics=False)
        if due and reading == "measure":
            replay = GS.measure(GS.term_tensors(losses, GS.weights_of(m, T.TRAJ_WEIGHT), KEEP), losses["loss"], groups)
        if replay is not None:
            row = replay
        opt.zero_grad(set_to_none=True)
        losses["loss"].backward()
        opt.step()
    return ({k: v.detach().clone() for k, v in m.state_dict().items()}, opt.state_dict(),
            {"torch": torch.get_rng_state().clone(), "py": random.getstate(), "np": np.random.get_state()}, row)


def _diff_tensors(a, b, prefix=""):
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out.append(f"{prefix}{k}: key only on one side")
        elif isinstance(a[k], torch.Tensor):
            if a[k].shape != b[k].shape or not torch.equal(a[k], b[k]):
                out.append(f"{prefix}{k}")
    return out


def _diff_opt(a, b):
    out = []
    if a["param_groups"] != b["param_groups"]:
        out.append("param_groups")
    for k in sorted(set(a["state"]) | set(b["state"])):
        sa, sb = a["state"].get(k, {}), b["state"].get(k, {})
        for kk in sorted(set(sa) | set(sb)):
            va, vb = sa.get(kk), sb.get(kk)
            same = torch.equal(va, vb) if isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor) else va == vb
            if not same:
                out.append(f"opt.state[{k}].{kk}")
    return out


def _diff_rng(a, b):
    out = []
    if not torch.equal(a["torch"], b["torch"]):
        out.append("torch global RNG")
    if a["py"] != b["py"]:
        out.append("python `random` state")
    if not (a["np"][0] == b["np"][0] and np.array_equal(a["np"][1], b["np"][1]) and a["np"][2:] == b["np"][2:]):
        out.append("numpy global RNG")
    return out


def _compare(base, other):
    return _diff_tensors(base[0], other[0], "model.") + _diff_opt(base[1], other[1]) + _diff_rng(base[2], other[2])


@pytest.fixture(scope="module")
def baseline():
    return _train(None)


@pytest.mark.parametrize("path", ["measure", "replay"])
def test_an_extra_reading_leaves_parameters_buffers_optimizer_state_and_every_RNG_bit_identical(baseline, path):
    other = _train(path)
    assert other[3] and any(k.startswith("gs_trunk_proj_") for k in other[3]), other[3]              # the reading really was taken (the control for "identical")
    assert "gs_trunk_proj_r10_wps" in other[3] and other[3]["gs_trunk_proj_r10_wps"] != 0.0         # S2.2: the r10_wps term IS separated (it was folded into rest before)
    d = _compare(baseline, other)
    assert d == [], f"{path}: NOT bit-identical -- REPORT (PREREG_R10WPS sec. 8 S2.2), do not hide: {d}"


def test_the_baseline_is_reproducible_so_an_identity_is_not_two_different_runs_agreeing_by_luck(baseline):
    assert _compare(baseline, _train(None)) == []


def test_MUTATION_a_reading_that_perturbs_one_parameter_is_seen_as_a_difference(baseline, monkeypatch):
    real = GS.fp32_replay                                   # (on the `measure` path the in-place edit would crash backward: that is also "seen", but the replay path is clean)

    def bad(*a, **k):
        r = real(*a, **k)
        with torch.no_grad():
            next(iter(a[2]["trunk"])).add_(1e-7)
        return r

    monkeypatch.setattr(GS, "fp32_replay", bad)
    d = _compare(baseline, _train("replay"))
    assert d and any(x.startswith("model.") for x in d), d


def test_MUTATION_a_reading_that_consumes_torch_RNG_is_seen_as_a_difference(baseline, monkeypatch):
    real = GS.measure

    def bad(*a, **k):
        torch.rand(1)
        return real(*a, **k)

    monkeypatch.setattr(GS, "measure", bad)
    d = _compare(baseline, _train("measure"))
    assert d, "an RNG-consuming reading must be visible"


def test_the_trainer_accepts_the_six_sealed_rows_and_the_r10_wps_term():
    rows = "13750,16250,18700,21250,23750,24950"
    assert GS.parse_keep("tac_v6,map_hires,r10_wps") == ("map_hires", "tac_v6", "r10_wps")
    at = GS.parse_at(rows, 50, 24956)
    assert at == frozenset({13750, 16250, 18700, 21250, 23750, 24950})
    assert all(T._logged_after(r - 1, 50, 24956) for r in at)                                          # each is a logged row: the trainer's `_gs_due` can fire
    with pytest.raises(ValueError):
        GS.parse_at("13751", 50, 24956)                                                                # the control: a non-multiple is refused
    ap = T.build_parser().parse_args(["--arm", "hier", "--out", "x", "--grad-share-every", "50", "--grad-share-terms", "tac_v6,map_hires,r10_wps", "--grad-share-at", rows, "--steps", "24956", "--log-every", "50"])
    assert ap.grad_share_at == rows
