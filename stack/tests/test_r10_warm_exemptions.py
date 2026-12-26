"""refcv10 R10-BEV / R10-WPS -- the ``--init-from`` warm start admits the training-only R10 heads (MM 2026-12-06).

MEASURED (gate_20c412c71f7d_nt-r10bev-s0, 2026-12-06T20:47Z): the launch gate's G-LIVE smoke has no ckpt.pt, so it comes through
``--init-from`` (theta_DEC), and ``refcv8_train.warm_start_from`` refused the 4 ``_perception.r10_bev_sem.*`` keys as "NOT refcv8 seams".
The real run never meets that path (it resumes A1's ckpt.pt through ``refcv10_bev_resume``, which admits the SAME prefix), so the smoke
could not run the arm it gates. ``refcv9_perc_rig.r10_exemptions`` names the built heads in the ONE exemption list both warm starts read.

Pinned here:
1. OFF (no head built) -> ``()``: the warm start is the tip's, check for check;
2. each built head is admitted under exactly the prefix its resume module admits (one list, two paths);
3. through the trainer's own ``warm_start_from``: a build carrying the BEV / WPS head loads a source without them, and the forward is
   still the source's bit for bit (the heads are training-only);
4. R10-SCR (``core.decoder.r10_scr.``) is admitted under its resume prefix, with no forward-identity claim (its heads feed the selector);
5. DELIBERATE REGRESSIONS: an unnamed new module still refuses; a head registered at the wrong path refuses.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import _refcv8_rig as R  # noqa: E402
from tanitad.refs import refcv9_perc_rig as RIG  # noqa: E402
from tanitad.refs import refcv10_bev_resume as BEVR  # noqa: E402
from tanitad.refs import refcv10_bevsem as BEV  # noqa: E402
from tanitad.refs import refcv10_resume as SCRR  # noqa: E402
from tanitad.refs import refcv10_wps as WPS  # noqa: E402
from tanitad.refs import refcv10_wps_resume as WPSR  # noqa: E402
from tanitad.refs import refcv10_s3_resume as S3R  # noqa: E402
from tanitad.refs import refcv10_tgp as TGP  # noqa: E402
from tanitad.train import refcv8_train as RT  # noqa: E402

KEYS = ("traj", "sel_idx", "sel_score_v3", "anchor_logits", "traj_base", "sel_idx_base")


def _perc(model):
    if getattr(model, "_perception", None) is None:
        model._perception = torch.nn.Module()
    return model._perception


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    T = R.trainer()
    cfg7, m7 = R.build(T, False)
    bt = R.batch(cfg7)
    o7 = R.forward(cfg7, m7, bt)
    p = tmp_path_factory.mktemp("r10warm") / "source_without_r10.pt"
    torch.save({"model": m7.state_dict(), "step": 12478}, str(p))
    return T, cfg7, m7, bt, o7, p


def test_the_prefixes_are_the_resume_modules_and_the_heads_own():
    assert BEVR.NEW_PREFIX == BEV.KEY_PREFIX == "_perception.r10_bev_sem."
    assert WPSR.NEW_PREFIX == WPS.KEY_PREFIX == "_perception.r10_wps."
    assert SCRR.NEW_PREFIX == "core.decoder.r10_scr."


def test_OFF_is_empty():
    m = torch.nn.Module()
    assert RIG.r10_exemptions(m) == ()
    _perc(m).other = torch.nn.Linear(2, 2)
    assert RIG.r10_exemptions(m) == ()


def test_each_built_head_is_named():
    m = torch.nn.Module()
    setattr(_perc(m), BEV.HEAD_ATTR, torch.nn.Linear(2, 2))
    assert RIG.r10_exemptions(m) == (BEVR.NEW_PREFIX,)
    setattr(_perc(m), WPS.HEAD_ATTR, torch.nn.ModuleList([torch.nn.Linear(2, 2)]))
    assert RIG.r10_exemptions(m) == (BEVR.NEW_PREFIX, WPSR.NEW_PREFIX)


def test_RED_a_head_registered_at_another_path_refuses():
    m = torch.nn.Module()
    head = torch.nn.Linear(2, 2)
    m.elsewhere = head                          # registered FIRST at another path: named_modules names it there
    setattr(_perc(m), BEV.HEAD_ATTR, head)
    with pytest.raises(SystemExit, match="is not registered there"):
        RIG.r10_exemptions(m)


@pytest.mark.parametrize("attr", [BEV.HEAD_ATTR, WPS.HEAD_ATTR])
def test_the_warm_start_admits_the_head_and_keeps_the_source_forward(src, attr):
    T, cfg7, m7, bt, o7, p = src
    cfg8, m8 = R.build(T, False, seed=7)
    setattr(_perc(m8), attr, torch.nn.Linear(3, 4))
    rec = RT.warm_start_from(m8, str(p))
    pfx = "_perception." + attr + "."
    assert rec["source_step"] == 12478
    assert rec["r9_declared_new"]["new_prefixes"] == [pfx] and rec["r9_declared_new"]["n_new_keys"] == 2
    o8 = R.forward(cfg8, m8, bt)
    for k in KEYS:
        if k in o7:
            assert torch.equal(o7[k], o8[k]), k


def test_RED_an_unnamed_new_module_still_refuses(src):
    T, cfg7, m7, bt, o7, p = src
    cfg8, m8 = R.build(T, False, seed=7)
    setattr(_perc(m8), BEV.HEAD_ATTR, torch.nn.Linear(3, 4))
    _perc(m8).r10_something_else = torch.nn.Linear(3, 4)
    with pytest.raises(SystemExit, match="NOT refcv8 seams"):
        RT.warm_start_from(m8, str(p))


def test_r10_scr_is_admitted_under_its_resume_prefix(src):
    """R10-SCR's heads feed the inference selector, so no forward identity is claimed for it -- only that --init-from admits exactly the prefix
    its warm restart (refcv10_resume) admits, and nothing else."""
    T, cfg7, m7, bt, o7, p = src
    cfg8, m8 = R.build(T, False, seed=7)
    m8.core.decoder.r10_scr = torch.nn.Linear(3, 4)
    assert RIG.r10_exemptions(m8) == (SCRR.NEW_PREFIX,)
    rec = RT.warm_start_from(m8, str(p))
    assert rec["r9_declared_new"]["new_prefixes"] == [SCRR.NEW_PREFIX] and rec["r9_declared_new"]["n_new_keys"] == 2
    m8.core.decoder.r10_scr_other = torch.nn.Linear(3, 4)
    with pytest.raises(SystemExit, match="NOT refcv8 seams"):
        RT.warm_start_from(m8, str(p))


def test_the_tgp_prefixes_are_the_s3_resume_modules():
    assert tuple(TGP.KEY_PREFIXES) == ("r10_tgp.", "core.decoder.r10_goal_mod.", "core.decoder.r10_goal_sel.")
    assert tuple(S3R._TGP_PREFIXES) == tuple(TGP.KEY_PREFIXES)


def test_r10_tgp_is_admitted_under_the_s3_resume_prefixes(src):
    """R10-H / R10-F (--r10-tgp): the launch gate's G-LIVE smoke warm-starts through --init-from, which refused the 60 TGP keys
    (gate_224b4290c76e_nt-r10s3h-s0, MM 2026-12-18). --init-from must admit exactly the prefixes refcv10_s3_resume admits, and nothing else."""
    T, cfg7, m7, bt, o7, p = src
    cfg8, m8 = R.build(T, False, seed=7)
    setattr(m8, TGP.HEAD_ATTR, torch.nn.Linear(3, 4))
    setattr(m8.core.decoder, TGP.MOD_ATTR, torch.nn.ModuleList([torch.nn.Linear(3, 4)]))
    setattr(m8.core.decoder, TGP.SEL_ATTR, torch.nn.Linear(3, 4))
    assert RIG.r10_exemptions(m8) == tuple(TGP.KEY_PREFIXES)
    rec = RT.warm_start_from(m8, str(p))
    assert sorted(rec["r9_declared_new"]["new_prefixes"]) == sorted(TGP.KEY_PREFIXES) and rec["r9_declared_new"]["n_new_keys"] == 6
    m8.core.decoder.r10_goal_other = torch.nn.Linear(3, 4)
    with pytest.raises(SystemExit, match="NOT refcv8 seams"):
        RT.warm_start_from(m8, str(p))
