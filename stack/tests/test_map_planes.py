"""refcv9 C1 -- the SCORER ADAPTER (``tanitad/eval/map_planes.py``): ONE code path for refcv8's 8-way raster and refcv9's banded
channels. The pin that matters: refcv8's output scores IDENTICALLY through the adapter and through the old path (MAPSEL's
``own_planes``, held verbatim in ``scripts/r9_e1_dump.py``), plane for plane and through the pinned ``nearfield_prec`` reader."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r9_e1_dump as D  # noqa: E402
import r9_e1_eval as E  # noqa: E402
from tanitad.eval import map_planes as MP  # noqa: E402
from tanitad.models import map_banded as MB  # noqa: E402
from tanitad.models import map_head_hires as H  # noqa: E402

W8 = torch.tensor([1.0, 0.5, 2.0, 3.0, 4.0, 5.0, 2.5, 0.7])


def _model(w=W8, rule="prior_corrected"):
    return SimpleNamespace(_map_hires_class_weight=w, _map_hires=SimpleNamespace(cfg=SimpleNamespace(decision_rule=rule)))


def test_refcv8_planes_are_byte_identical_to_the_old_path():
    g = torch.Generator().manual_seed(0)
    for seed in range(4):
        z = torch.randn(1, 8, 100, 60, generator=g) * 3.0
        old = D.own_planes(_model(), z)
        new = MP.to_u8(MP.planes_from_logits8(z, W8, "prior_corrected"))
        for a, b in zip(old, new[:4]):
            assert a.dtype == b.dtype and np.array_equal(a, b), seed
        assert new[4] is None                                   # no lift validity given: honestly absent, never all-observed
    zb = torch.randn(3, 8, 20, 12, generator=g) * 3.0           # a batch: every item equals the single-item original
    pl = MP.planes_from_logits8(zb, W8, "prior_corrected")
    for i in range(3):
        for a, b in zip(D.own_planes(_model(), zb[i:i + 1]), MP.to_u8(pl, i)[:4]):
            assert np.array_equal(a, b)


def test_refcv8_scores_identically_through_the_nearfield_reader(tmp_path):
    g = torch.Generator().manual_seed(1)
    ra, rb = tmp_path / "old", tmp_path / "new"
    for j in range(3):
        z = torch.randn(1, 8, 1000, 600, generator=g) * 3.0
        gt = torch.randint(0, 8, (1000, 600), generator=g, dtype=torch.uint8).numpy()
        gt[:, :40] = 255
        D.write_raster(ra, 1, 10 + 5 * j, D.own_planes(_model(), z), gt)
        D.write_raster(rb, 1, 10 + 5 * j, MP.to_u8(MP.planes_from_output({"map_hires_logits": z}, class_weight=W8,
                                                                         rule="prior_corrected"))[:4], gt)
    fa = sorted(str(p) for p in ra.glob("*.npz"))
    fb = sorted(str(p) for p in rb.glob("*.npz"))
    na, acca, ca = E.nearfield_per_file(fa)
    nb, accb, cb = E.nearfield_per_file(fb)
    # the accumulator carries NaN columns since the M1 map primary (3d5d5eb: the lift-valid counts, honestly absent without a mask):
    # equality is NaN-aware, and the 'something was counted' check reads the finite part only
    assert na == nb and np.array_equal(acca, accb, equal_nan=True) and np.array_equal(ca, cb, equal_nan=True) and np.nansum(acca) > 0
    assert MP.read_raster(fb[0])["unobs_source"] == "absent" and MP.read_raster(fb[0])["schema"] == "refcv8"


def test_refcv8_with_lift_validity_gets_the_same_unobs_the_branch_would_emit():
    z = torch.randn(1, 8, 1000, 600)
    lv = torch.ones(1, 400, 240, dtype=torch.bool)
    lv[0, :40, :100] = False
    pl = MP.planes_from_logits8(z, W8, "prior_corrected", lv)
    ref = MB.unobs_masks(lv, MB.band_geometry(100.0, 30.0))[0]            # the refcv9 near band's unobs for the same validity
    assert pl.unobs_source == "lift_valid" and torch.equal(pl.unobs[:, :100], ref)
    assert int(pl.unobs.sum()) == int(ref.sum()) > 0
    with pytest.raises(RuntimeError, match="prior_corrected"):
        MP.planes_from_logits8(z, W8, "raw")
    with pytest.raises(RuntimeError, match="absent"):
        MP.planes_from_logits8(z, None, "prior_corrected")


def _banded_out(drv_sidewalk_split=True):
    g = MB.band_geometry(100.0, 30.0)
    logits, unobs = [], []
    for b in g:
        z = torch.full((1, MB.N_CHANNELS, b.rows, b.cols), -30.0)
        z[:, 0, :, b.cols // 2:] = 30.0                         # drv on the left half (cols >= half), sdw on the other
        z[:, 2, :, :b.cols // 2] = 30.0
        logits.append(z)
        unobs.append(torch.zeros(1, b.rows, b.cols, dtype=torch.bool))
    unobs[0][:, :10] = True
    return {"logits": logits, "unobs": unobs}


def test_refcv9_planes_land_on_the_10cm_raster_with_unobs_and_a_derived_code():
    pl = MP.planes_from_output({"map_banded": _banded_out()}, x_max_m=100.0, y_half_m=30.0)
    assert pl.source == "refcv9" and pl.unobs_source == "head"
    assert tuple(pl.pdrv.shape) == (1, 1000, 600) and tuple(pl.unobs.shape) == (1, 1000, 600)
    assert float(pl.pdrv[0, 500, 450]) > 0.99 and float(pl.psw[0, 500, 450]) < 0.01
    assert float(pl.psw[0, 500, 100]) > 0.99
    assert int(pl.code[0, 500, 450]) == 1 and int(pl.code[0, 500, 100]) == 7 and int(pl.code[0, 500, 300]) in (1, 7)
    assert bool(pl.unobs[0, :10].all()) and not bool(pl.unobs[0, 10:].any())
    u8 = MP.to_u8(pl)
    assert u8[0].dtype == np.uint8 and u8[4].dtype == np.uint8 and u8[4][:10].all() and not u8[4][10:].any()
    with pytest.raises(ValueError, match="declared extent"):
        MP.planes_from_output({"map_banded": _banded_out()})
    with pytest.raises(ValueError, match="neither"):
        MP.planes_from_output({})


def test_refcv9_raster_is_read_by_the_same_reader_and_carries_its_unobs(tmp_path):
    pl = MP.planes_from_output({"map_banded": _banded_out()}, x_max_m=100.0, y_half_m=30.0)
    u8 = MP.to_u8(pl)
    p = tmp_path / "e001_w0010.npz"
    np.savez_compressed(p, pdrv=u8[0], pedge=u8[1], psw=u8[2], code=u8[3], unobs=u8[4])
    r = MP.read_raster(p)
    assert r["schema"] == "refcv9" and r["unobs_source"] == "raster" and r["unobs"].dtype == bool and r["gt"] is None
    assert r["psw"][500, 100] == 255


def test_RED_an_adapter_that_drops_the_class_prior_turns_the_old_path_identity_red(monkeypatch):
    real = MP.planes_from_logits8
    monkeypatch.setattr(MP, "planes_from_logits8", lambda z, cw, rule, lv=None: real(z, torch.ones(8), rule, lv))
    with pytest.raises(AssertionError):
        test_refcv8_planes_are_byte_identical_to_the_old_path()


# ---- MAP-5 scorer-adapter fix (PREREG_E3_MASKFIX B.1 / F2): `unobs` is NO EVIDENCE for psw / pedge / code ------------------------------

def _rand_banded(seed=0, B=2):
    """Random logits and a ~30 % random unobs mask per band (so both populations, observed and unobserved, are large)."""
    g = torch.Generator().manual_seed(seed)
    logits, unobs = [], []
    for b in MB.band_geometry(100.0, 30.0):
        logits.append(torch.randn(B, MB.N_CHANNELS, b.rows, b.cols, generator=g) * 2.0)
        unobs.append(torch.rand(B, b.rows, b.cols, generator=g) < 0.3)
    return {"logits": logits, "unobs": unobs}


def _perturb(mb, where, chans=("sdw", "edge_h", "drv"), amount=40.0):
    """+-40 on the named channels, only on unobs cells (where='unobs') or only on observed cells (where='obs')."""
    out = {"logits": [z.clone() for z in mb["logits"]], "unobs": mb["unobs"]}
    for z, u in zip(out["logits"], mb["unobs"]):
        m = u if where == "unobs" else ~u
        for c in chans:
            zc = z[:, MB.CHANNELS.index(c)]
            zc[m] = zc[m] + (-amount if c == "drv" else amount)
    return out


def _planes_unpatched(mb, x_max_m=100.0, y_half_m=30.0, near_m=None):
    """The adapter AS IT WAS before the fix (read commit e0a76f88): the same body with no unobs mask applied."""
    if near_m is None:
        near_m = round(int(mb["logits"][0].shape[-2]) * MB.BAND_CELL_M[0], 6)
    geom = MB.band_geometry(x_max_m, y_half_m, near_m)
    ci = {c: i for i, c in enumerate(MB.CHANNELS)}
    thr = {c: 0.5 for c in MB.PROB_CHANNELS}
    prob = {c: MP._to_raster([torch.sigmoid(z[:, ci[c]].detach().float()) for z in mb["logits"]], geom, x_max_m, y_half_m, 0.0)
            for c in MB.PROB_CHANNELS}
    un = MP._to_raster([u.float() for u in mb["unobs"]], geom, x_max_m, y_half_m, 1.0) > 0.5
    drv, sw = prob["drv"] >= thr["drv"], (prob["sdw"] >= thr["sdw"]) & (prob["sdw"] > prob["drv"])
    code = torch.zeros(drv.shape, dtype=torch.long, device=drv.device)
    code[drv] = MB.C_DRIVABLE
    code[sw] = MB.C_SIDEWALK
    for name, cc in (("hatch", MB.C_HATCH), ("xwalk", MB.C_XWALK), ("arrow", MB.C_ARROW), ("lane", MB.C_LANE)):
        code[(prob[name] >= thr[name]) & (code == MB.C_DRIVABLE)] = cc
    code[(prob["edge_h"] >= thr["edge_h"]) & (code != MB.C_SIDEWALK)] = MB.C_EDGE
    return MP.MapPlanes(prob["drv"], prob["edge_h"], prob["sdw"], code, un, "refcv9", "head")


def _identity_on_unobs(fn):
    """The MAP-5 identity: perturbing sdw / edge_h / drv on unobs cells leaves psw / pedge / code bit-identical."""
    mb = _rand_banded()
    a, b = fn(mb), fn(_perturb(mb, "unobs"))
    assert int(a.unobs.sum()) > 0 and int((~a.unobs).sum()) > 0          # both populations exist, else the check is vacuous
    for name in ("psw", "pedge", "code"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name


def _patched(mb):
    return MP.planes_from_banded(mb, x_max_m=100.0, y_half_m=30.0)


def test_map5_unobs_logits_cannot_reach_psw_pedge_code():
    _identity_on_unobs(_patched)
    mb = _rand_banded(seed=3)
    p = _patched(mb)
    assert float(p.psw[p.unobs].abs().max()) == 0.0 and float(p.pedge[p.unobs].abs().max()) == 0.0
    assert int(p.code[p.unobs].abs().max()) == 0                         # nocls = UNKNOWN on every unobs cell
    sw_flags = (p.psw >= 127.5 / 255) & p.unobs                          # MAP-5's count: sidewalk calls on unobs cells
    assert int(sw_flags.sum()) == 0
    assert int(((_planes_unpatched(mb).psw >= 127.5 / 255) & p.unobs).sum()) > 0   # ... and the unpatched adapter had them


def test_map5_CONTROL_the_same_perturbation_on_observed_cells_changes_them():
    mb = _rand_banded()
    a, b = _patched(mb), _patched(_perturb(mb, "obs"))
    for name in ("psw", "pedge", "code"):
        assert not torch.equal(getattr(a, name), getattr(b, name)), name  # the probe can see a change
    assert torch.equal(a.psw[a.unobs], b.psw[a.unobs])                    # ... and only on the observed side


def test_map5_RED_the_unpatched_adapter_fails_the_identity():
    with pytest.raises(AssertionError):
        _identity_on_unobs(_planes_unpatched)


def test_map5_pdrv_is_untouched_by_the_mask():
    """MAP-4's drivable IoU reads pdrv: patched == unpatched bit for bit (pdrv on unobs cells deliberately still follows the head)."""
    for seed in range(3):
        mb = _rand_banded(seed)
        a, b = _patched(mb), _planes_unpatched(mb)
        assert torch.equal(a.pdrv, b.pdrv) and torch.equal(a.unobs, b.unobs)
        on_obs = ~a.unobs                                                 # observed cells: every plane is unchanged too
        for name in ("psw", "pedge", "code"):
            assert torch.equal(getattr(a, name)[on_obs], getattr(b, name)[on_obs]), name
    pa, pb = _patched(_rand_banded()), _patched(_perturb(_rand_banded(), "unobs", chans=("drv",)))
    assert not torch.equal(pa.pdrv, pb.pdrv)                              # pdrv still reads the head on unobs cells
