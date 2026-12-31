"""HAct 2 with cameras all around (card H-HACT2-23): rows behind the car, the car's own motion hidden, side and rear tiles. CPU only, small widths.

Each test names the fault that turns it red. ``hact2_around`` (the side pictures) is stood in for here; one test runs against the real module where it is in the tree."""
import argparse
import dataclasses
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import types

import numpy as np
import pytest
import torch

from test_hact2 import ARGS, EYE, RIG, M, TR, batch, files, looking, model  # noqa: F401
from test_hact2p import both, labelled, tiles  # noqa: F401

import hact2_gate as G  # noqa: E402
import hact2_read as RD  # noqa: E402

STACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: the untouched tree this one was made from
BASE = os.environ.get("HACT_BASE_TREE", "/home/nvidia/hact/tree_06556e162ca7")
PARENT = os.environ.get("HACT_PARENT", "/home/nvidia/hact/runs2/young_Mf0_7779.pt")
BASIS = os.environ.get("HACT_BASIS", "/home/nvidia/hact/work2/p1/basis.npz")
NEW = dict(cams=0.5, w_far=0.1, w_man=0.1)
ALL = dict(NEW, around=0.7, back=20, hide=0.5)


def turned_rig(deg: float, at=(1.5, 0.0, 1.6)) -> list:
    """A camera that looks ``deg`` to the left of straight ahead."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    r = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ torch.tensor(RIG[:9]).reshape(3, 3)
    return r.reshape(-1).tolist() + list(at)


def side_tiles(b, yaws=(112.0, -112.0, 180.0), frames=(0, 1), seed=11):
    """Tiles of side and rear cameras as ``see`` appends them, beside the front ones."""
    g, n, out = torch.Generator().manual_seed(seed), len(b["ego"]), []
    for deg in yaws:
        for f in frames:
            c = torch.zeros(n, 96, 26, 64)
            ok = torch.zeros(n, 26, 64, dtype=torch.bool)
            c[:, :, 2:24, 13:51] = torch.randn(n, 96, 22, 38, generator=g)
            ok[:, 2:24, 13:51] = True
            out.append(dict(cells=c, ok=ok, rig=torch.tensor(turned_rig(deg)).expand(n, 12).clone(), scene=torch.arange(n), frame=torch.full((n,), f), side=torch.ones(n, dtype=torch.bool)))
    front = tiles(b)
    front["side"] = torch.zeros(len(front["scene"]), dtype=torch.bool)
    out.append(front)
    return {k: torch.cat([q[k] for q in out]) for k in front}


def rear_users(n: int, seed: int = 0) -> dict:
    """Road users far behind (13 to 30 m), standing, as ``Around.rear`` hands them on."""
    g = torch.Generator().manual_seed(seed)
    box = torch.zeros(n, 6, 11, 5)
    box[..., 0] = -(13 + 17 * torch.rand(n, 6, 1, generator=g))
    box[..., 1] = 16 * torch.rand(n, 6, 1, generator=g) - 8
    box[..., 3], box[..., 4] = 4.5, 2.0
    return dict(box=box, box_ok=torch.ones(n, 6, 11, dtype=torch.bool), kind=torch.zeros(n, 6, dtype=torch.long))


def around_batch(given=None, **k):
    b = labelled(batch(**k) if given is None else given)
    b["cams"] = side_tiles(b)
    b["rear"] = rear_users(len(b["ego"]))
    return b


# ---------------------------------------------------------------------------------------------- 1. rows behind the car
def test_the_rows_ahead_stay_and_the_rows_behind_are_found_again():
    """Red with: the rows behind in the other order, or ``ground_uv`` mirrored wrongly, or without ``back``."""
    old, new = M.ground_cells(40, 24), M.ground_cells(40, 24, 20)
    assert new.shape == (60, 24, 2) and torch.equal(new[20:], old) and torch.equal(M.ground_cells(40, 24, 0), old)
    a = torch.arange(19, -1, -1) + 0.5
    assert torch.allclose(new[:20, 0, 0], 2.0 - (1.2 * a + 0.0275 * a * a)) and new[:, 0, 0].diff().min() > 1 and -33 < new[0, 0, 0] < -30
    g, on = M.ground_uv(new.reshape(-1, 2), 40, 24, 20)
    x = torch.arange(1440.0).reshape(1, 1, 60, 24)
    assert on.all() and (torch.nn.functional.grid_sample(x, g[None, None], align_corners=False)[0, 0, 0] - x.flatten()).abs().max() < 1e-2
    assert M.ground_uv(torch.tensor([[-32.0, 0.0], [-34.0, 0.0]]), 40, 24, 20)[1].tolist() == [True, False] and not M.ground_uv(torch.tensor([[-3.0, 0.0]]), 40, 24)[1].any()


def test_a_thing_behind_the_car_lies_behind_on_the_map():
    """Red with: ``look`` reshaped to the rows ahead only, or cells behind laid out in another order."""
    m = model(back=20)
    thing, rig = torch.tensor([[-14.0, 2.0]]), torch.tensor([turned_rig(180.0, (-0.5, 0.0, 1.6))])
    g, vis = M.project(thing[None], torch.zeros(1), rig)
    assert vis.all()
    r, c = torch.meshgrid(torch.arange(26.0), torch.arange(64.0), indexing="ij")
    pic = torch.exp(-((r - ((g[0, 0, 1] + 1) / 2 * 26 - 0.5)) ** 2 + (c - ((g[0, 0, 0] + 1) / 2 * 64 - 0.5)) ** 2) / 0.5)
    m.emb = torch.nn.Identity()
    x, seen = m.look(pic.expand(1, 96, 26, 64), rig, torch.zeros(1, 3))
    at = m.cell_xy[x[0, 0] > 0.5 * x[0, 0].max()].mean(0)
    assert x.shape[-2:] == (60, 24) and (at - thing[0]).norm() < 2.0 and seen[0, 0, :20].any() and not seen[0, 0, 20:].any()


def test_maps_states_and_plan_reading_use_every_row_and_the_motion_head_those_ahead(monkeypatch):
    """Red with: 40 written into ``PlanRead``, ``states`` shaped by ``nx`` alone, or the motion head reading all rows."""
    m, seen, rows, old = model(back=20), [], [], M.ground_uv
    assert m.pos.shape[1:] == (60, 24) and m.pos_s.shape[1:] == (30, 12) and m.code.shape[0] == 1440 and m.code_s.shape[0] == 360 and m.idm[0].in_features == model().idm[0].in_features
    monkeypatch.setattr(M, "ground_uv", lambda p, *r: (seen.append(r), old(p, *r))[1])
    h = m.idm_in.register_forward_hook(lambda mod, i, o: rows.append(i[0].shape[-2]))
    lo = m.loss(batch())
    h.remove()
    assert seen == [(40, 24, 20)] * 3 and rows == [40, 40] and lo["out"]["z"][0].shape[-2:] == (60, 24) and lo["out"]["z"][2].shape[-2:] == (30, 12) and lo["out"]["fut"][0].shape[-2:] == (60, 24)


def test_the_parent_goes_into_the_rows_ahead(files, tmp_path):  # noqa: F811
    """Red with: the parent's rows put at the front of ``pos`` (offset 0), or a smaller ``back`` accepted."""
    c = TR.FitConfig.from_dict(ARGS)
    d = TR.Scenes(files[0], files[1], "cpu")
    m, opt, ema = TR.build(c, "cpu")
    TR.train_step(m, opt, ema, d, c, 0)
    p = str(tmp_path / "parent.pt")
    TR.save(p, m, opt, ema, c, 1, d.rec)
    k = torch.load(p, weights_only=False)
    for q in ("back", "hide", "around"):                                   # a parent of the older tree does not know these
        k["hact2"].pop(q)
    torch.save(k, p)
    child = dataclasses.replace(c, back=20, hide=0.5, start=TR.sha16(p))
    n, _, e = TR.build(child, "cpu", p)
    fresh = TR.build(dataclasses.replace(child, start="none"), "cpu")[0].state_dict()
    s = n.state_dict()
    assert torch.equal(s["pos"][:, 20:], ema["pos"]) and torch.equal(s["pos"][:, :20], fresh["pos"][:, :20]) and torch.equal(s["pos_s"][:, 10:], ema["pos_s"]) and torch.equal(s["pos_s"][:, :10], fresh["pos_s"][:, :10])
    assert all(torch.equal(s[q], v) for q, v in ema.items() if q not in ("pos", "pos_s")) and set(s) - set(ema) == {"no_ego"} and s["no_ego"].tolist() == pytest.approx([-0.3, 1.5, 1.5])
    long = str(tmp_path / "long.pt")
    TR.save(long, n, None, e, child, 1, d.rec)
    for want in (dataclasses.replace(c, hide=0.5), dataclasses.replace(c, back=20)):      # fewer rows than the parent; a parent that learned what the child cannot hold
        with pytest.raises(SystemExit):
            TR.build(dataclasses.replace(want, start=TR.sha16(long)), "cpu", long)


@pytest.mark.skipif(not (os.path.exists(PARENT) and os.path.exists(BASIS)), reason="the parent of the run is not on this machine")
def test_the_real_parent_loads_and_only_the_new_weights_are_drawn():
    """Red with: any weight of the parent left as drawn, or a new module not on the list of what may be new."""
    e = {**{p: "x" for p in TR.PATHS}, **G.PROFILES["h2-Vf0"]["expect"], "tap": "14"}
    c = TR.fit_config(TR.parser().parse_args([q for k, v in e.items() for q in ("--" + k, v)]))
    assert (c.back, c.hide, c.cams, c.around, c.w_far, c.w_man, c.own) == (20, 0.5, 0.5, 0.7, 0.05, 0.05, 0)
    m = TR.build(c, "cpu", PARENT, BASIS)[0]
    s, old = m.state_dict(), torch.load(PARENT, map_location="cpu", weights_only=False)["ema"]
    assert torch.equal(s["pos"][:, 20:], old["pos"]) and torch.equal(s["pos_s"][:, 10:], old["pos_s"]) and s["pos"].shape[1] == 60
    assert all(torch.equal(s[q], v) for q, v in old.items() if q not in ("pos", "pos_s"))
    assert {q.split(".")[0] for q in set(s) - set(old)} == {"eyes", "cams", "far", "man", "no_ego"} and not set(old) - set(s)


def test_sigreg_draws_no_place_behind_that_nobody_saw(monkeypatch):
    """Red with: the old draw over every place of the map (rows behind that no camera of the step looks at fill the sample)."""
    m, got, old = model(back=20), [], M.HAct2._seen

    def marked(self, b, f_, *a):
        e, vis, has, pose, nf = old(self, b, f_, *a)
        unseen = vis[:, :, :1] == 0                                         # one front camera: of the rows behind it sees only what lay ahead of it 0.5 s ago
        unseen[:, :, :, 20:] = False
        assert unseen[:, :, :, :20].float().mean() > 0.9
        e = torch.where(unseen, torch.full_like(e, 777.0), e)
        return e, vis, has, pose, nf
    monkeypatch.setattr(M.HAct2, "_seen", marked)
    m.sig.register_forward_pre_hook(lambda mod, x: got.append(x[0].detach()))
    m.loss(batch())
    assert len(got) == 1 and len(got[0]) == 2048 and not (got[0] == 777.0).any()


# ---------------------------------------------------------------------------------------------- 2. the car's own motion hidden
def scored(m, b, no_ego, cams=None, **change):
    q = {**TR.score_inputs(b), **change}
    if cams is not None:
        q.update(cells=None, rig=None, cams=cams)
    with torch.no_grad():
        return m.score(**q, no_ego_of=no_ego)


def computed(o) -> list:
    """Goals, maps, the belief over the reference's distance, what the levels say, and the scores."""
    return [*o["goal"], *o["g"], *o["z"], *o["fut"], o["p_ref"], o["score"], o["cond"], *o["levels"].values()]


@pytest.fixture()
def hiding():
    m, b = model(say="factors", **ALL).eval(), around_batch()
    with torch.no_grad():
        for p in (m.far[-1].weight, m.man[-1].weight, m.cams.ray[-1].weight):
            torch.nn.init.normal_(p, std=0.05)
        for r in m.read[:2]:
            r.haz.weight.normal_(std=0.3)
    return m, b


def test_with_acceleration_and_yaw_rate_hidden_their_true_values_change_nothing(hiding):
    """Red with: geometry (the place of 0.5 s ago) reading the true values, or any network reading ``ego`` in place of the "not given" numbers."""
    m, b = hiding
    ayr = torch.tensor([False, True]).expand(3, 2)
    other = b["ego"] + torch.tensor([0.0, 0.7, -0.9])
    a, c = scored(m, b, ayr, b["cams"]), scored(m, b, ayr, b["cams"], ego=other)
    assert all(torch.equal(x, y) for x, y in zip(computed(a), computed(c)))
    a, c = scored(m, b, None, b["cams"]), scored(m, b, None, b["cams"], ego=other)      # told, they count
    assert not torch.equal(a["z"][0], c["z"][0]) and not torch.equal(a["score"], c["score"]) and not torch.equal(a["p_ref"], c["p_ref"])
    faster = b["ego"] * torch.tensor([1.5, 1.0, 1.0])                        # the speed is still told
    assert not torch.equal(scored(m, b, ayr, b["cams"])["goal"][0], scored(m, b, ayr, b["cams"], ego=faster)["goal"][0])


def test_with_the_speed_hidden_too_its_true_value_changes_nothing(hiding):
    """Red with: the plans starting at the true speed (``plan_actions``), or the place of 0.5 s ago following from it."""
    m, b = hiding
    everything = torch.ones(3, 2, dtype=torch.bool)
    other = b["ego"] * torch.tensor([1.8, -1.0, 2.0]) + torch.tensor([0.2, 0.3, 0.4])
    a, c = scored(m, b, everything, b["cams"]), scored(m, b, everything, b["cams"], ego=other)
    assert all(torch.equal(x, y) for x, y in zip(computed(a), computed(c)))


def test_one_front_camera_hides_as_well():
    """Red with: the path without tiles (``look``) taking the true motion."""
    m, b = model(say="factors", hide=0.5).eval(), batch()
    everything = torch.ones(3, 2, dtype=torch.bool)
    a, c = scored(m, b, everything), scored(m, b, everything, ego=b["ego"] * 2 + 0.3)
    assert all(torch.equal(x, y) for x, y in zip(computed(a), computed(c)))


def test_a_hidden_speed_makes_each_plan_start_at_its_own_first_speed(monkeypatch):
    """Red with: the true speed handed to ``plan_actions``."""
    seen, old = [], M.plan_actions
    monkeypatch.setattr(M, "plan_actions", lambda xy, v0: (seen.append(v0), old(xy, v0))[1])
    m, b = model(hide=0.5).eval(), batch()
    flags = torch.tensor([[True, True], [False, True], [False, False]])
    scored(m, b, flags)
    v = seen[0].reshape(3, 5)
    assert torch.allclose(v[0], b["cand"][0, :, 0].norm(dim=-1) / 0.5) and torch.allclose(v[1:], (b["ego"][1:, :1] * 10).expand(2, 5)) and len(set(v[0].tolist())) == 5


def test_training_hides_half_and_half_of_those_the_speed():
    """Red with: the draw ignored by ``_seen`` or by ``score`` (a hidden scene's maps or goals then move with its true motion), or other shares."""
    m = model(say="factors", base_drop=0.0, **ALL).eval()
    with torch.random.fork_rng():
        torch.manual_seed(1)
        h = m.draw_hidden(40000, "cpu")
    assert abs(float(h[:, 1].float().mean()) - 0.5) < 0.01 and abs(float(h[:, 0].float().mean()) - 0.25) < 0.01 and not (h[:, 0] & ~h[:, 1]).any() and model().draw_hidden(5, "cpu") is None
    b = around_batch(b=6)
    def draw(seed):                                                         # the loss draws the hidden scenes first
        torch.manual_seed(seed)
        return m.draw_hidden(6, "cpu")[:, 1]
    seed = next(s for s in range(100) if draw(s).any() and not draw(s).all())
    los = []
    for ego in (b["ego"], b["ego"] + torch.tensor([0.0, 0.5, 0.5])):
        torch.manual_seed(seed)
        with torch.no_grad():
            los.append(m.loss({**b, "ego": ego}))
    x, y = (q["out"] for q in los)
    hid = x["hidden"][:, 1]
    assert torch.equal(x["hidden"], y["hidden"]) and hid.any() and (~hid).any()
    for u, v in zip([*x["goal"], *x["z"], *x["fut"], x["p_ref"]], [*y["goal"], *y["z"], *y["fut"], y["p_ref"]]):
        assert torch.equal(u[hid], v[hid]) and not torch.equal(u[~hid], v[~hid])


def test_what_hiding_and_the_other_two_refuse():
    """Red with: any of these refusals left out."""
    for bad in (dict(hide=0.5, path="driven", say="factors"), dict(hide=0.5, older=2), dict(hide=1.5), dict(back=2), dict(back=-4), dict(back=20, truth=1), dict(around=0.5), dict(around=1.5, cams=0.5)):
        with pytest.raises(ValueError):
            M.HAct2Config(**bad)
    b = batch()
    with pytest.raises(ValueError, match="hide"):
        scored(model(), b, torch.ones(3, 2, dtype=torch.bool))
    assert not hasattr(model(), "no_ego") and model(hide=0.5).built_levers()["hide"] == 0.5 and model().built_levers()["hide"] == 0.0


# ---------------------------------------------------------------------------------------------- 4. the maps beside and behind
def test_a_side_tile_looks_towards_the_cells_of_its_sector():
    """Red with: the sector taken without the tile's rotation, or from all columns instead of its ``ok`` ones, or from the picture of 0.5 s ago."""
    m, b = model(**ALL), around_batch()
    t = side_tiles(b, yaws=(90.0,), frames=(1,))
    s = m.side_cells(t, 3, None, "cpu")
    d = m.cell_xy - torch.tensor([1.5, 0.0])
    az = torch.rad2deg(torch.atan2(d[..., 1], d[..., 0]))
    half = math.degrees(19 * 16 / M.F_REF)                                   # 38 patches across
    inside, outside = (az - 90).abs() < half - 1.5, (az - 90).abs() > half + 1.5
    assert s.shape == (3, 60, 24) and inside.sum() > 100 and (s[0][inside] == 1).all() and (s[0][outside] == 0).all()
    assert not m.side_cells(side_tiles(b, yaws=(90.0,), frames=(0,)), 3, None, "cpu").any() and not m.side_cells(tiles(b), 3, None, "cpu").any() and not m.side_cells(None, 3, None, "cpu").any()
    less = {k: v[(t["scene"] != 1) | ~t["side"]] for k, v in t.items()}      # a scene without the side picture has none of its cells
    s = m.side_cells(less, 3, None, "cpu")
    assert not s[1].any() and s[0].any()


def test_the_side_loss_is_half_the_mean_over_the_side_cells_and_the_front_stays():
    """Red with: another weight than 0.5, a mean over all cells, cells of the front part counted again, the front divisor changed, or the road users behind read by the front part."""
    m, b = model(base_drop=0.0, **{**ALL, "hide": 0.0}).eval(), around_batch()
    b["box"] = b["box"] * 4 - 20                                             # road users all around
    with torch.no_grad():
        torch.manual_seed(0)
        lo = m.loss(b)
        torch.manual_seed(0)
        blind = m.loss({**b, "cams": {**b["cams"], "side": torch.zeros_like(b["cams"]["side"])}})
        torch.manual_seed(0)
        nobody = m.loss({**b, "rear": {**b["rear"], "box_ok": torch.zeros_like(b["rear"]["box_ok"])}})
    assert blind["m_side_occ_now"] == 0 and blind["m_side_occ_O"] == 0 and lo["m_side_occ_now"] > 0
    for k in ("occ_now", "occ_O", "occ_T"):
        assert torch.allclose(lo[k] - 0.5 * lo[f"m_side_{k}"], blind[k], atol=1e-6)
        assert torch.allclose(nobody[k] - 0.5 * nobody[f"m_side_{k}"], blind[k], atol=1e-6) and nobody[f"m_side_{k}"] != lo[f"m_side_{k}"]      # behind counts beside and behind only
    xy = m.cell_xy
    front = (xy[..., 1].abs() < 1.8 * xy[..., 0]) & (torch.arange(60) >= 20)[:, None]
    side = (m.side_cells(b["cams"], 3, None, "cpu") > 0) & ~front
    pack = M.occupancy(b["box"].float(), b["box_ok"], b["kind"], xy)
    union = torch.maximum(pack, M.occupancy(b["rear"]["box"], b["rear"]["box_ok"], b["rear"]["kind"], xy))
    tb = (0.0, 0.5, 1.0, 1.5, 2.0)
    for name, occ, cells in (("m_side_occ_O", union, side), ("occ_O", pack, front)):
        t = occ[:, [tb.index(q) for q in tb[1:]]].float()
        with torch.no_grad():
            x = m.occ(lo["out"]["fut"][0].flatten(0, 1)).reshape(t.shape)
        l = torch.nn.functional.binary_cross_entropy_with_logits(x, t, pos_weight=x.new_full((3, 1, 1), 3.0), reduction="none")
        if name == "occ_O":
            assert float(blind[name]) == pytest.approx(float(l[..., front].mean()), rel=1e-5)
        else:
            want = float(sum(l[i][..., side[i]].mean(1).sum() for i in range(3)) / (4 * side.sum()))
            assert float(lo[name]) == pytest.approx(want, rel=1e-5)
    assert side[:, :20].any() and union[:, :, :, :20].any()                   # rows behind teach, and road users stand there
    plain = model(base_drop=0.0).eval()
    assert not any(k.startswith("m_side") for k in plain.loss(batch()))


def test_the_road_users_behind_move_and_mirror_with_the_others(monkeypatch):
    """Red with: ``rear`` left where it was when the map is moved or the scene mirrored."""
    b, w = around_batch(), torch.tensor([True, False, True])
    q = M.mirrored(b, w)
    assert torch.equal(q["rear"]["box"][0][..., 1], -b["rear"]["box"][0][..., 1]) and torch.equal(q["rear"]["box"][1], b["rear"]["box"][1])
    seen, old = [], M.occupancy
    monkeypatch.setattr(M, "occupancy", lambda box, *a: (seen.append(box.detach().clone()), old(box, *a))[1])
    torch.manual_seed(0)
    model(turn=10.0, shift=2.0, **ALL).loss(b)
    assert len(seen) == 2 and seen[1].shape == b["rear"]["box"].shape
    assert not torch.allclose(seen[0][..., :2], b["box"][..., :2]) and not torch.allclose(seen[1][..., :2], b["rear"]["box"][..., :2])


def test_every_new_weight_gets_a_gradient_from_the_loss_the_arm_uses():
    """Red with: the rows behind cut off the gradient, ``no_ego`` never drawn, or a new head left out of the total."""
    m = model(say="factors", w_sel=0.0, **ALL)
    torch.nn.init.normal_(m.cams.ray[-1].weight, std=0.01)
    b = around_batch(b=6)
    torch.manual_seed(0)
    lo = m.loss(b)
    lo["total"].backward()
    assert lo["out"]["hidden"][:, 0].any()                                   # this draw hides a speed
    dead = {n.split(".")[0] for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or not p.grad.abs().sum() > 0)}
    assert dead <= {"res", "w_cmd", "mix", "no_prev"}, dead
    assert (m.no_ego.grad.abs() > 0).all() and m.pos.grad[:, :20].abs().sum(0).min() > 0 and m.pos_s.grad[:, :10].abs().sum(0).min() > 0


# ---------------------------------------------------------------------------------------------- 3. the steps that look around
def cfg(**k):
    return TR.FitConfig.from_dict({**EYE, **ALL, **k})


def test_the_shares_of_the_steps_and_what_each_sees():
    """Red with: other shares, a part without any front camera, an outer part without its camera, or a piece of odd width."""
    c, plain = cfg(), cfg(around=0.0)
    seen = [TR.cameras(c, s) for s in range(12000)]
    assert seen[:50] == [TR.cameras(c, s) for s in range(50)]
    kinds = [k for k, _, _ in seen]
    assert abs(kinds.count("six") / 12000 - 0.4) < 0.015 and abs(kinds.count("part") / 12000 - 0.3) < 0.015 and abs(kinds.count("today") / 12000 - 0.3) < 0.015
    assert all(lay == TR.FULL and sides == (0, 1, 2, 3, 4) for k, lay, sides in seen if k == "six")
    short = [TR.cameras(dataclasses.replace(c, around=0.55), s)[0] for s in range(12000)]      # the card's other mix, for slow steps: a quarter, three tenths, the rest
    assert abs(short.count("six") / 12000 - 0.25) < 0.015 and abs(short.count("part") / 12000 - 0.3) < 0.015
    assert all(lay == TR.layout(c, s) and sides == () for s, (k, lay, sides) in enumerate(seen) if k == "today")
    assert all(TR.cameras(plain, s) == ("today", TR.layout(plain, s), ()) for s in range(200))
    sets = {}
    for k, lay, sides in seen:
        if k == "part":
            assert lay and all(w % 2 == 0 and r == 0 and h == 26 and 0 <= a and a + w <= 64 for a, w, r, h in lay)
            sets.setdefault((lay, sides), 0)
            sets[lay, sides] += 1
            shows = [any(a <= col < a + w for a, w, _, _ in lay) for col in (30, 5, 55)]      # F0, L0, R0
            assert any(shows) and shows[1] == (0 in sides) and shows[2] == (1 in sides)
    assert len(sets) > 40
    for i in (2, 3, 4):                                                      # each rear camera in about 6 of 10 partial steps
        assert abs(sum(n for (_, s), n in sets.items() if i in s) / kinds.count("part") - 0.6) < 0.04
    assert TR.ring(("F0", "L0")) == (((0, 48, 0, 26),), (0,)) and TR.ring(("F0", "R0")) == (((16, 48, 0, 26),), (1,)) and TR.ring(("L0", "R0", "B0")) == (((0, 20, 0, 26), (44, 20, 0, 26)), (0, 1, 4))
    assert TR.ring(("F0", "L0", "R0")) == (TR.FULL, (0, 1)) and TR.ring(("F0",)) == (((15, 34, 0, 26),), ())


CAMS = ("L0", "R0", "L1", "R1", "B0")
WIDE, ROWS = {"L0": 20, "R0": 20, "L1": 38, "R1": 38, "B0": 38}, (2, 22)
SMALL_W = {"L0": 283, "R0": 283, "L1": 544, "R1": 544, "B0": 544}


class Standin:
    """``hact2_around.Around`` as the trainer codes against it, on made-up pictures: scene i has no picture of camera (i % 5) now and none of camera 4 at all for scene 2."""

    def __init__(self, files, tokens, device):
        n = len(tokens)
        where = np.arange(n * 10).reshape(n, 2, 5)
        for i in range(n):
            where[i, 1, i % 5] = -1
        where[2 % n, :, 4] = -1
        self.where, self.token, self.device = where.astype(np.int64), np.asarray(tokens), torch.device(device)
        self.cam = np.arange(n * 10) % 5
        yaws = (80.0, -80.0, 112.0, -112.0, 180.0)
        self.rig = torch.tensor([turned_rig(yaws[c]) for c in self.cam]).float().to(self.device)
        self.complete = True
        self.users = rear_users(n, 4)

    def rear(self, rows):
        r = torch.as_tensor(rows).cpu()
        return {k: v[r].to(self.device) for k, v in self.users.items()}

    def picture(self, i):
        g = torch.Generator().manual_seed(500 + int(i))
        w = SMALL_W[CAMS[self.cam[int(i)]]]
        return (torch.rand(9, 8, 3, generator=g).repeat_interleave(34, 0).repeat_interleave(w // 8 + 1, 1)[:, :w] * 255).to(torch.uint8)

    def tiles(self, cam, im, pics):
        name = CAMS[cam]
        assert all(self.cam[int(i)] == cam for i in pics) and im.shape[1:] == (306, SMALL_W[name], 3)
        w, (r0, h) = WIDE[name], ROWS
        x = torch.nn.functional.interpolate(im.permute(0, 3, 1, 2).float(), (16 * h, 16 * w), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        ok = torch.zeros(len(im), 26, 64, dtype=torch.bool, device=im.device)
        ok[:, r0:r0 + h, 32 - w // 2:32 + w // 2] = True
        return x, ok


@pytest.fixture()
def ringed(monkeypatch):
    mod = types.ModuleType("hact2_around")
    mod.CAMS, mod.WIDE, mod.ROWS, mod.Around = CAMS, WIDE, ROWS, Standin
    monkeypatch.setitem(sys.modules, "hact2_around", mod)
    return mod


def step_of(c, kind):
    return next(s for s in range(500) if TR.cameras(c, s)[0] == kind)


def scenes_of(looking, **k):  # noqa: F811
    return TR.Scenes(looking[0], looking[1], "cpu", pictures="there", stored=False, cams=True, **{"around": "lists", "back": 20, **k})


def rows_of(d, c, st):
    ep, i = divmod(st, d.n // c.batch)
    return TR.order(d.n, c, ep)[i * c.batch:(i + 1) * c.batch]


def test_the_side_pictures_reach_their_scene_and_learn_from_the_present_only(looking, ringed):  # noqa: F811
    """Red with: side tiles cut like the front ones, put into other rows or columns, given to another scene or time, gradient on the earlier picture, or a missing picture filled."""
    c = cfg()
    d = scenes_of(looking)
    m = TR.build(c, "cpu", basis=looking[3])[0]
    st = step_of(c, "six")
    k, im, at, sides = TR.Steps(d, c)[st]
    rows = rows_of(d, c, st)
    have = d.around.where[rows.numpy()]
    assert sum(len(q[3]) for q in sides) == int((have >= 0).sum()) < 40
    b = TR.see(m, looking[2], d.batch(rows), im, at, TR.cameras(c, st)[1], sides, d.around)
    t = b["cams"]
    assert int(t["side"].sum()) == int((have >= 0).sum()) and int((~t["side"]).sum()) == int(b["has"][:, :2].sum()) and t["ok"].shape[1:] == (26, 64)
    assert torch.equal(b["rear"]["box"], d.around.users["box"][rows])
    for cam, pim, pics, seen in sides:
        name = CAMS[cam]
        w = WIDE[name]
        tile, ok = d.around.tiles(cam, pim, pics)
        with torch.no_grad():
            want = TR.look(m.eyes, looking[2], tile).transpose(1, 2).reshape(len(tile), 96, 22, w)
        for j, (s, f) in enumerate(seen.tolist()):
            assert int(pics[j]) == d.around.where[rows[s], f, cam]
            hit = (t["side"] & (t["scene"] == s) & (t["frame"] == f) & (t["rig"] == d.around.rig[int(pics[j])]).all(1)).nonzero()[:, 0]
            assert len(hit) == 1
            x = t["cells"][hit[0]]
            assert torch.allclose(x[:, 2:24, 32 - w // 2:32 + w // 2].detach(), want[j], atol=1e-5) and torch.equal(t["ok"][hit[0]], ok[j]) and float(x.abs().sum()) == pytest.approx(float(x[:, 2:24, 32 - w // 2:32 + w // 2].abs().sum()))
            g = torch.autograd.grad(x.sum(), m.eyes.b, retain_graph=True, allow_unused=True)[0] if x.requires_grad else None
            assert (g is not None and bool(g.abs().sum() > 0)) == (f == 1)
    today = step_of(c, "today")
    k, im, at, sides = TR.Steps(d, c)[today]
    assert sides == () and not TR.see(m, looking[2], d.batch(rows_of(d, c, today)), im, at, TR.cameras(c, today)[1], sides, d.around)["cams"]["side"].any()
    with pytest.raises(SystemExit, match="ZZREFUSE_around"):
        TR.Steps(TR.Scenes(looking[0], looking[1], "cpu", pictures="there", stored=False, cams=True), c)


def test_training_looks_around_and_a_restart_goes_on(looking, ringed, tmp_path):  # noqa: F811
    """Red with: the side pictures of a step drawn from anything but (seed, step), or a term absent on steps without side tiles."""
    c, end = cfg(w_far=0.0, w_man=0.0), []
    kinds = [TR.cameras(c, s)[0] for s in range(4)]
    assert len(set(kinds)) > 1
    for split in (False, True):
        d = scenes_of(looking)
        m, opt, ema = TR.build(c, "cpu", basis=looking[3])
        keys = []
        for s in range(4):
            if split and s == 2:
                TR.save(str(tmp_path / "c.pt"), m, opt, ema, c, s, d.rec)
                k = torch.load(tmp_path / "c.pt", weights_only=False)
                m, opt, ema = TR.build(dataclasses.replace(c, seed=7), "cpu", basis=looking[3])
                m.load_state_dict(k["model"])
                opt.load_state_dict(k["opt"])
                ema = k["ema"]
            lo = TR.train_step(m, opt, ema, d, c, s)
            assert all(math.isfinite(float(v)) for v in lo.values())
            keys.append(set(lo))
        assert all(q == keys[0] for q in keys) and "m_side_occ_T" in keys[0]
        end.append(m.state_dict())
    assert all(torch.equal(end[0][n], end[1][n]) for n in end[0])


def test_rows_behind_without_their_road_users_are_refused(looking, ringed):  # noqa: F811
    """Red with: a step taken on batches that bring no road users far behind."""
    c = cfg(w_far=0.0, w_man=0.0)
    d = scenes_of(looking, back=0)
    m, opt, ema = TR.build(c, "cpu", basis=looking[3])
    with pytest.raises(SystemExit, match="ZZREFUSE_rear"):
        TR.train_step(m, opt, ema, d, c, 0)


@pytest.mark.skipif(sys.platform == "win32", reason="no fork")
def test_side_pictures_come_through_the_workers(looking, ringed):  # noqa: F811
    c = cfg()
    st = TR.Steps(scenes_of(looking), c)
    first = step_of(c, "six")
    for got in st.stream(first, first + 3, workers=2):
        want = st[got[0]]
        assert len(got[3]) == len(want[3]) and all(int(a[0]) == int(b[0]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]) and torch.equal(a[3], b[3]) for a, b in zip(got[3], want[3]))


def made_archive(tmp_path, tokens):
    """A list as ``hact2_around.py list`` writes it, over one made-up archive of small pictures."""
    from PIL import Image
    n, members = len(tokens), []
    for p in range(n * 10):
        name = CAMS[p % 5]
        buf = io.BytesIO()
        Image.fromarray(np.full((306, SMALL_W[name], 3), 30 + p % 200, np.uint8)).save(buf, "JPEG", quality=95)
        members.append((f"c/x/CAM_{name}/{p}.jpg", buf.getvalue()))
    with tarfile.open(tmp_path / "cam_000.tar", "w") as f:
        for name, data in members:
            q = tarfile.TarInfo(name)
            q.size = len(data)
            f.addfile(q, io.BytesIO(data))
    with tarfile.open(tmp_path / "cam_000.tar", "r:") as f:
        at = [(m.offset_data, m.size) for m in f]
    calib = [[1545.0, 1545.0, 960.0, 560.0, -0.356, 0.173, 0.0, 0.0, -0.05, *turned_rig((55.0, -55.0, 112.0, -112.0, 180.0)[p % 5])] for p in range(n * 10)]
    u = rear_users(n, 4)
    np.savez(tmp_path / "list.npz", token=np.asarray(tokens), where=np.arange(n * 10).reshape(n, 2, 5), tars=np.array([str(tmp_path / "cam_000.tar")]), pic_tar=np.zeros(n * 10, np.int64), pic_off=np.array([a for a, _ in at]), pic_size=np.array([b for _, b in at]),
             pic_cam=np.arange(n * 10) % 5, pic_path=np.array([m for m, _ in members]), pic_calib=np.array(calib), complete=np.array(True), counts=np.array("{}"), rear_box=u["box"].numpy().astype(np.float16), rear_ok=u["box_ok"].numpy(), rear_kind=u["kind"].numpy().astype(np.int8))
    return str(tmp_path / "list.npz")


@pytest.mark.skipif(not os.path.exists(os.path.join(STACK, "scripts", "hact2_around.py")), reason="the side pictures are not in this tree")
def test_a_step_runs_with_the_real_side_pictures(looking, files, tmp_path):  # noqa: F811
    """Red with: this side of the interface and ``hact2_around`` disagreeing on shapes, rows, camera numbers, the rig or the road users behind."""
    f = made_archive(tmp_path, files[2]["token"])
    c = cfg(w_far=0.0, w_man=0.0)
    d = scenes_of(looking, around=f)
    m, opt, ema = TR.build(c, "cpu", basis=looking[3])
    st = step_of(c, "six")
    k, im, at, sides = TR.Steps(d, c)[st]
    b = TR.see(m, looking[2], d.batch(rows_of(d, c, st)), im, at, TR.cameras(c, st)[1], sides, d.around)
    assert int(b["cams"]["side"].sum()) == c.batch * 10 and m.side_cells(b["cams"], c.batch, None, "cpu")[:, :20].any() and b["rear"]["box"].shape == (c.batch, 6, 11, 5)
    assert all(math.isfinite(float(v)) for v in TR.train_step(m, opt, ema, d, c, st).values())


# ---------------------------------------------------------------------------------------------- 5. the reader
def test_the_reader_looks_around_hides_and_writes_maps(looking, ringed, tmp_path):  # noqa: F811
    """Red with: a set of cameras that keeps a camera it should not, --hide not reaching the model, the labels of the maps taken from the pack alone, or a model that never looked around reading "six"."""
    c = cfg(w_far=0.0, w_man=0.0)
    d = scenes_of(looking)
    m, opt, ema = TR.build(c, "cpu", basis=looking[3])
    TR.train_step(m, opt, ema, d, c, step_of(c, "six"))
    os.makedirs(tmp_path / "run")
    TR.save(str(tmp_path / "run" / "final.pt"), m, None, ema, c, 1, d.rec)
    base = ["look", "--run", str(tmp_path / "run"), "--pack", looking[0], "--cells", looking[1], "--weights", "there", "--device", "cpu", "--workers", "0", "--batch", "4"]
    names = "six,front3,four,one,no_F0,no_L1,no_B0"
    assert RD.main([*base, "--cameras", names, "--around-files", "lists", "--maps", "--out", str(tmp_path / "a.npz")]) == 0
    z = np.load(tmp_path / "a.npz")
    assert all(np.isfinite(z[f"{n}_goals"]).all() for n in names.split(",")) and z["six_occ_now"].dtype == np.float16 and z["six_occ_2s"].shape == (9, 3, 60, 24) and z["cell_xy"].shape == (60, 24, 2) and int(z["rows_behind"]) == 20
    assert z["true_occ_now"].shape == (9, 3, 60, 24) and z["true_occ_now"][:, :, :14].any() and z["true_there_2s"].all()      # road users farther than 12 m behind
    seen = {n: z[f"{n}_seen"] for n in names.split(",")}
    assert seen["six"][:, :20].any() and not seen["one"][:, :20].any() and seen["four"][:, :20].sum() > seen["front3"][:, :20].sum() and seen["six"].sum() > seen["four"].sum() > seen["front3"].sum() > seen["one"].sum() * 0.99
    assert not np.array_equal(z["six_goals"], z["front3_goals"]) and not np.array_equal(z["six_goals"], z["no_B0_goals"]) and not np.array_equal(z["six_goals"], z["no_F0_goals"])
    assert RD.main([*base, "--hide", "all", "--out", str(tmp_path / "h.npz")]) == 0
    h = np.load(tmp_path / "h.npz")
    assert str(h["hide"]) == "all" and not np.array_equal(h["one_goals"], z["one_goals"])
    for bad in (["--cameras", "six"], ["--cameras", "one", "--around-files", "lists"], ["--cameras", "seven", "--around-files", "lists"], ["--maps"]):
        with pytest.raises(SystemExit, match="ZZREFUSE_look"):
            RD.main([*base, *bad, "--out", str(tmp_path / "x.npz")])
    p = TR.FitConfig.from_dict({**EYE, "cams": 0.5})
    q, _, e = TR.build(p, "cpu", basis=looking[3])
    TR.save(str(tmp_path / "run" / "final.pt"), q, None, e, p, 1, d.rec)
    for bad in (["--cameras", "six", "--around-files", "lists"], ["--hide", "ayr"]):
        with pytest.raises(SystemExit, match="ZZREFUSE_look"):
            RD.main([*base, *bad, "--out", str(tmp_path / "x.npz")])


# ---------------------------------------------------------------------------------------------- 6. the launch check
def argv(name="h2-Vf0", **change):
    e = {**{p: "x" for p in TR.PATHS}, **G.PROFILES[name]["expect"], "tap": "14", **change}
    return [q for k, v in e.items() for q in ("--" + k, v)]


def test_the_arm_is_the_adopted_recipe_and_the_cards_additions():
    """Red with: any other value in the profile."""
    t, v = G.PROFILES["h2-Tf0"], G.PROFILES["h2-Vf0"]
    assert v["expect"] == {**t["expect"], "around": "0.7", "back": "20", "hide": "0.5", "cams": "0.5", "w-far": "0.05", "w-man": "0.05"} and v["expect"]["own"] == "0" and v["scenes"] == t["scenes"]
    assert G.argv_refusals(v, argv(), "14") == [] and t["expect"]["around"] == "0.0" and t["expect"]["back"] == "0" and t["expect"]["hide"] == "0.0"
    for k in ("around", "back", "hide"):
        assert any(k in w for w in G.argv_refusals(v, argv(**{k: "0"}), "14"))
    c = TR.fit_config(TR.parser().parse_args(argv()))
    assert TR.model_config(c).back == 20 and {"far", "lat"} <= set(G.terms_of(c)) and not any(t.startswith("own_") for t in G.terms_of(c))


def test_lists_that_are_partial_or_hold_scenes_of_d_or_r1_are_refused(tmp_path):
    """Red with: the flag ``complete`` not read, the held-out packs not looked into, or rows behind accepted without road users behind."""
    for n, tok in (("d", ["d1", "d2"]), ("r1", ["r1"]), ("train", ["a", "b"])):
        np.savez(tmp_path / f"{n}.npz", token=np.array(tok))

    def lists(name, tok, complete=True, rear=True):
        np.savez(tmp_path / name, token=np.array(tok), complete=np.array(complete), tars=np.array([str(tmp_path / "t.tar")]), **({"rear_box": np.zeros(1)} if rear else {}))
        return str(tmp_path / name)
    (tmp_path / "t.tar").write_bytes(b"one")
    held, pk = f"{tmp_path / 'd.npz'},{tmp_path / 'r1.npz'}", str(tmp_path / "train.npz")
    good = lists("good.npz", ["a", "b"])
    assert G.around_refusals(good, held, pk, 20) == [] and G.around_refusals("none", "", pk) == []
    assert "behind" in G.around_refusals("none", "", pk, 20)[0] and "behind" in G.around_refusals(lists("n.npz", ["a"], rear=False), held, pk, 20)[0] and G.around_refusals(str(tmp_path / "n.npz"), held, pk) == []
    assert "--held-out" in G.around_refusals(good, "", pk)[0] and "--held-out" in G.around_refusals(good, str(tmp_path / "d.npz"), pk)[0]
    assert "partial" in G.around_refusals(lists("p.npz", ["a"], False), held, pk)[0]
    for tok in (["a", "d2"], ["r1"]):
        assert "D or R1" in G.around_refusals(lists("x.npz", tok), held, pk)[0]
    # scenes with front pictures only: their list says so and names no picture; one that says so and names some, or keeps quiet, is refused, and so is a run without any side picture
    def bare(name, says=True, tars=(), where=-1):
        np.savez(tmp_path / name, token=np.array(["b"]), complete=np.array(False), front_only=np.array(says), tars=np.array(tars, dtype=str), pic_off=np.zeros(len(tars), np.int64), where=np.full((1, 2, 5), where), rear_box=np.zeros(1))
        return str(tmp_path / name)
    two = f"{pk},{pk}"
    assert G.around_refusals(f"{good},{bare('b.npz')}", held, two, 20) == []
    for name, k in (("quiet", dict(says=False)), ("tar", dict(tars=("t.tar",))), ("where", dict(where=0))):
        assert "partial" in G.around_refusals(f"{good},{bare(name + '.npz', **k)}", held, two, 20)[0]
    assert G.around_refusals(bare("b.npz"), held, pk, 20) == ["no list names a side picture"]
    assert "training pack" in " ".join(G.around_refusals(good, held, str(tmp_path / "d.npz")))
    os.makedirs(tmp_path / "c")
    json.dump({"n": 1, "done": 1, "tap": "14", "patch_grid": "26x64", "sha": "x"}, open(tmp_path / "c" / "state.json", "w", encoding="utf-8"))
    (tmp_path / "c" / "rig.npy").write_bytes(b"r")
    np.save(tmp_path / "c" / "cells.npy", np.zeros((1, 2)))
    np.savez(tmp_path / "c" / "basis.npz", mu=np.zeros(2), v=np.zeros(2), sd=np.ones(2))
    a = type("A", (), dict(packs=pk, cells=str(tmp_path / "c" / "cells.npy"), start_file="none", weights="none", soft_file="none", levels="none", own_pack="none", around_files=good, free_plans="none"))
    x = G.data_print(a)
    assert x["around0"]["sha256"] == G.L.sha256_file(good) and x["around_archives"]["bytes"] == 3
    (tmp_path / "t.tar").write_bytes(b"other")                               # another archive under the same name
    assert G.data_print(a)["around_archives"] != x["around_archives"]


def test_each_new_option_has_its_planted_fault(tmp_path, monkeypatch):
    """Red with: ``back``, ``hide`` or ``around`` left out of the levers that are built otherwise than declared."""
    np.savez(tmp_path / "p.npz", token=np.array(["a"]))
    c = TR.fit_config(TR.parser().parse_args(argv()))
    built = []

    def measure(q, *r, **k):
        TR.model_config(q)
        built.append((q.back, q.hide, q.around))
        return {**dataclasses.asdict(q), "_model": dict(G.MODEL), "_steps": list(G.CLOCKS["ROLL"])}
    monkeypatch.setattr(G, "measure", measure)
    ev, bad = G.check_dvb(c, str(tmp_path / "p.npz"), "none", "cpu")
    assert ev["status"] == "PASS" and bad["caught"], bad
    assert {(0, 0.5, 0.7), (20, 0.0, 0.7), (20, 0.5, 0.45)} <= set(built)
    monkeypatch.setattr(G, "measure", lambda q, *r, **k: {**measure(q), "back": 20, "hide": 0.5, "around": 0.7})      # a measurement blind to the three
    missed = " ".join(G.check_dvb(c, str(tmp_path / "p.npz"), "none", "cpu")[1]["missed"])
    assert "back built as 0" in missed and "hide built as 0.0" in missed and "around built as 0.45" in missed


def test_the_three_options_are_measured_off_the_built_model(looking, ringed, monkeypatch):  # noqa: F811
    """The gate's own measurement on made-up data. Red with: rows read off the configuration, side tiles not appended, or ``no_ego`` not reaching the scores."""
    c = cfg(w_far=0.0, w_man=0.0)
    src = ("none", "there", "none", "none", "none", "lists", "none")
    run = lambda q: G.measure(q, looking[0], looking[1], "cpu", n=12, src=src)
    got = run(c)
    assert (got["back"], got["hide"], got["around"], got["cams"]) == (20, 0.5, 0.7, 0.5), {k: got[k] for k in ("back", "hide", "around", "cams")}
    for other, key in ((dict(back=0), "back"), (dict(hide=0.0), "hide"), (dict(around=0.45), "around")):
        q = run(dataclasses.replace(c, **other))
        assert any(w.startswith(key + ":") for w in G.compare(c, q)), (key, q[key])
    old = TR.see
    monkeypatch.setattr(TR, "see", lambda m, vit, b, im, at, lay=TR.FULL, sides=(), around=None: old(m, vit, b, im, at, lay, (), around))      # the side pictures never arrive
    assert run(c)["around"] == 0.0


def test_the_smoke_wants_a_gradient_for_the_new_weights_and_the_road_users_behind(looking, ringed, both, tmp_path):  # noqa: F811
    """The gate's smoke on made-up data. Red with: the rows behind or ``no_ego`` cut off the gradient, or the road users behind left out, and nothing said."""
    c = cfg(warmup=2, say="factors")
    paths = {"packs": looking[0], "cells": looking[1], "out": str(tmp_path / "o"), "yield-file": str(tmp_path / "Y"), "start-file": "none", "weights": "there", "soft-file": "none", "levels": str(tmp_path / "lev.npz"), "own-pack": "none", "around-files": "lists", "free-plans": "none"}
    v = [q for k, x in {**paths, **{f.name.replace("_", "-"): str(getattr(c, f.name)) for f in dataclasses.fields(TR.FitConfig)}, "device": "cpu"}.items() for q in ("--" + k, x)]
    args = TR.parser().parse_args(v)
    a = argparse.Namespace(args=args, out=str(tmp_path), prof={"scenes": (0, 100), "max_hours": 1e9})
    ev = G.live(a, TR.fit_config(args), 6)[0]
    assert not any("reaches" in w or "not finite" in w for w in ev["reasons"]), ev["reasons"]
    red = " | ".join(G.live(a, TR.fit_config(args), 3, "newdead")[0]["reasons"])
    assert "reaches pos (the rows behind)" in red and "reaches pos_s (the rows behind)" in red and "reaches no_ego" in red
    assert "ZZREFUSE_rear" in G.live(a, TR.fit_config(args), 2, "norear")[0]["reasons"][0]


# ---------------------------------------------------------------------------------------------- all three off: as before
TWIN = r"""
import dataclasses, json, os, sys
tree, tests, out, packs, cells, basis, extra = sys.argv[1:8]
sys.path[:0] = [os.path.join(tree, "stack", "scripts"), os.path.join(tree, "stack")]
import torch
torch.set_num_threads(3)
import hact2_train as TR
from tanitad.models import hact2 as H
assert os.path.realpath(TR.__file__).startswith(os.path.realpath(tree)) and os.path.realpath(H.__file__).startswith(os.path.realpath(tree))
sys.path.append(tests)
import test_hact2 as T
import hact_data as D
assert T.TR is TR
extra = json.loads(extra)
if extra.get("eye_rank"):
    D.Frames = T.Drawn
    vit = T.Patches()
    TR.encoder = lambda *a: vit
names = {f.name for f in dataclasses.fields(TR.FitConfig)}
c = TR.FitConfig.from_dict({k: v for k, v in {**T.ARGS, **extra}.items() if k in names})
data = TR.Scenes(packs, cells, "cpu", pictures="there" if c.eye_rank else "none", stored=not c.eye_rank, levels=extra.get("_levels", "none"), cams=c.cams > 0)
m, opt, ema = TR.build(c, "cpu", basis=basis or None)
first = {k: v.clone() for k, v in m.state_dict().items()}
losses = [TR.train_step(m, opt, ema, data, c, s) for s in range(2)]
torch.save({"first": first, "losses": losses, "after": m.state_dict(), "ema": ema}, out)
"""


def twin(tmp_path, tree, name, packs, cells, basis, extra):
    (tmp_path / "twin.py").write_text(TWIN, encoding="utf-8")
    out = str(tmp_path / f"{name}.pt")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(q for q in os.environ.get("PYTHONPATH", "").split(os.pathsep) if q and not os.path.realpath(q).startswith((os.path.realpath(os.path.dirname(STACK)), os.path.realpath(BASE))))}
    r = subprocess.run([sys.executable, str(tmp_path / "twin.py"), tree, os.path.join(STACK, "tests"), out, packs, cells, basis, json.dumps(extra)], env=env, capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return torch.load(out, weights_only=False)


def same(a, b):
    for part in ("first", "after", "ema"):
        assert set(a[part]) == set(b[part]) and all(torch.equal(a[part][k], b[part][k]) for k in a[part]), part
    for x, y in zip(a["losses"], b["losses"]):
        assert set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x), [k for k in x if k not in y or not torch.equal(x[k], y[k])]


@pytest.mark.skipif(not os.path.isdir(BASE), reason="the untouched tree is not on this machine")
@pytest.mark.parametrize("more", ({}, dict(mirror=0.5, turn=10.0, shift=2.0, drop=0.1, w_gap=0.2, ahead="corners", say="factors")))
def test_with_all_three_off_model_losses_and_two_steps_are_those_of_the_untouched_tree(files, tmp_path, more):  # noqa: F811
    """Red with: any weight, draw or operation that differs when the three are off."""
    same(*(twin(tmp_path, t, n, files[0], files[1], "", more) for t, n in ((BASE, "old"), (os.path.dirname(STACK), "new"))))


@pytest.mark.skipif(not os.path.isdir(BASE), reason="the untouched tree is not on this machine")
def test_the_same_with_cameras_as_a_set_and_the_levels(both, looking, tmp_path):  # noqa: F811
    """The path the arm builds on: an encoder that learns, cameras cut anew, the levels of J."""
    extra = dict(eye_rank=4, eye_blocks=2, eye_lr=5e-4, say="factors", cams=0.9, w_far=0.1, w_man=0.1, _levels=str(tmp_path / "lev.npz"))
    same(*(twin(tmp_path, t, n, looking[0], looking[1], looking[3], extra) for t, n in ((BASE, "old"), (os.path.dirname(STACK), "new"))))
