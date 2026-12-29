"""HAct 2: the ground map, the reading along plans, what inference may see, the labels' arithmetic, restart. CPU only, small widths."""
import dataclasses
import json
import pickle
import os
import sys

import numpy as np
import pytest
import torch

STACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (STACK, os.path.join(STACK, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import hact2_train as TR  # noqa: E402
from tanitad.models import hact2 as M  # noqa: E402

RIG = [0.0, 0, 1, -1, 0, 0, 0, -1, 0, 1.5, 0.0, 1.6]          # looks ahead, 1.5 m in front of the rear axle, 1.6 m up


def model(**k):
    torch.manual_seed(0)
    return M.HAct2(M.HAct2Config(d=64, dp=64, enc_depth=1, wm_depth=1, **k))


def batch(b=3, k=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)
    v, t = r(b, k, 1) * 8 + 2, torch.arange(1, 13) * 0.5
    x = v * t
    pose = torch.zeros(b, 6, 3)
    pose[:, :, 0] = torch.tensor([-2.5, 0, 5, 10, 20, 30.0])
    return dict(cells=torch.randn(b, 6, 96, 26, 64, generator=g), has=torch.ones(b, 6, dtype=torch.bool), rig=torch.tensor(RIG).expand(b, 6, 12).clone(), pose=pose, nav=torch.eye(4)[torch.arange(b) % 3],
                ego=torch.stack([r(b), 0.2 * r(b), 0.1 * r(b)], -1), cand=torch.stack([x, 0.01 * (r(b, k, 1) - 0.5) * x ** 2], -1), base=torch.randn(b, k, generator=g), off_cmd=(r(b, k) > 0.5).float(), pdms=r(b, k),
                ddc=(r(b, k) > 0.2).float(), t_fail=torch.randint(5, 80, (b, k, 4), generator=g), prog=r(b, k) * 20, ref=r(b) * 40, com=torch.ones(b, k), cand_ok=torch.ones(b, k),
                log_xy=torch.stack([5 * torch.arange(1, 17) * 0.5, torch.zeros(16)], -1).expand(b, 16, 2).clone(), log_ok=torch.ones(b, 16, dtype=torch.bool), box=torch.rand(b, 4, 11, 5, generator=g) * 10,
                box_t=torch.ones(b, 11, dtype=torch.bool), box_ok=torch.ones(b, 4, 11, dtype=torch.bool), kind=torch.zeros(b, 4, dtype=torch.long))


def test_map_lookup_gives_back_every_cell():
    c = M.ground_cells(40, 24)
    g, on = M.ground_uv(c.reshape(-1, 2), 40, 24)
    x = torch.arange(960.0).reshape(1, 1, 40, 24)
    assert on.all() and (torch.nn.functional.grid_sample(x, g[None, None], align_corners=False)[0, 0, 0] - x.flatten()).abs().max() < 1e-2
    assert c[:, 0, 0].diff().min() > 1 and 85 < c[-1, 0, 0] < 100 and (c[0, :, 1] + c[0].flip(0)[:, 1]).abs().max() < 1e-5
    assert not M.ground_uv(torch.tensor([[-3.0, 0.0], [20.0, 40.0]]), 40, 24)[1].any()


def test_projection_agrees_with_the_first_version():
    from tanitad.models import hact as H
    p, rig = torch.tensor([[[10.0, 2.0], [30.0, -4.0], [7.0, 0.0], [-5.0, 0.0]]]), torch.tensor([RIG])          # the lower image edge sees the road from 6 m ahead of the rear axle
    a, va = H.to_image(p, rig)
    b, vb = M.project(p, torch.zeros(4), rig)
    assert torch.equal(va, vb) and (a - b)[va].abs().max() < 1e-6 and va.tolist() == [[True, True, True, False]]
    up, _ = M.project(p[:, :1], torch.tensor([1.5]), rig)
    assert up[0, 0, 1] < b[0, 0, 1] and abs(float(up[0, 0, 0] - b[0, 0, 0])) < 1e-6          # higher above the road = higher in the picture, same column


def test_a_standing_thing_keeps_its_cell_when_the_car_moves():
    m = model()
    thing, m_pose = torch.tensor([20.0, 3.0]), torch.tensor([[0.0, 0, 0], [6.0, 1.0, 0.1]])
    maps = []
    for q in m_pose:                                                       # a picture that is 1 where the thing's foot is seen
        g, vis = M.project(M.into(q[None], thing[None])[:, None][0], torch.zeros(1), torch.tensor([RIG]))
        assert vis.all()
        u, v = (g[0, 0, 0] + 1) / 2 * 64 - 0.5, (g[0, 0, 1] + 1) / 2 * 26 - 0.5
        r, c = torch.meshgrid(torch.arange(26.0), torch.arange(64.0), indexing="ij")
        pic = torch.exp(-((r - v) ** 2 + (c - u) ** 2) / 0.5)
        n = m.cell_xy.reshape(-1, 2)
        gg, _ = M.project(M.into(q[None], n), torch.zeros(len(n)), torch.tensor([RIG]))
        s = torch.nn.functional.grid_sample(pic[None, None], gg[None], align_corners=False).reshape(40, 24)
        maps.append(m.cell_xy[s > 0.5 * s.max()].mean(0))
    assert (maps[0] - maps[1]).norm() < 3.0 and (maps[0] - thing).norm() < 3.0


def test_past_place_follows_from_speed_and_turning():
    p = M.past_pose(torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.05, 3.0, 0.0]]))
    assert torch.allclose(p[0], torch.tensor([-5.0, 0, 0])) and p[1, 2] == pytest.approx(-0.15) and p[1, 1] > 0 and p[2].abs().max() == 0 and p[3, 0] <= 0


def test_occupancy_is_where_the_box_is():
    c = M.ground_cells(40, 24)
    box = torch.tensor([[[[20.0, 3.0, 0.0, 5.0, 2.0], [40.0, -5.0, np.pi / 2, 12.0, 2.5]], [[20.0, -8.0, 0.0, 0.5, 0.5]] * 2]])
    o = M.occupancy(box, torch.tensor([[[1, 1], [1, 0]]]), torch.tensor([[0, 1]]), c)
    assert o.shape == (1, 2, 3, 40, 24) and not o[:, :, 2].any() and o[0, 0, 1].any() and not o[0, 1, 1].any()
    a, b = c[o[0, 0, 0]], c[o[0, 1, 0]]
    assert (a - torch.tensor([20.0, 3.0])).abs().max(0).values.lt(torch.tensor([4.5, 2.6])).all() and b[:, 1].max() - b[:, 1].min() > 8 and b[:, 0].max() - b[:, 0].min() < 8


def test_a_turned_box_lies_along_its_own_heading():
    c = M.ground_cells(40, 24)
    o = lambda h: c[M.occupancy(torch.tensor([[[[14.0, 0.0, h, 12.0, 1.5]]]]), torch.ones(1, 1, 1), torch.zeros(1, 1), c)[0, 0, 0]] - torch.tensor([14.0, 0.0])
    a, b = o(np.pi / 4), o(-np.pi / 4)                                      # heading to the left: what lies ahead lies left
    assert len(a) > 4 and len(b) > 4 and (a[:, 0] * a[:, 1]).mean() > 3 and (b[:, 0] * b[:, 1]).mean() < -3


def test_progress_belief_is_the_devkit_rule():
    p = torch.zeros(2, M.BINS)
    p[0, 10], p[1, 1] = 1, 1                                               # the reference gets 21 m; 3 m
    e = M.ref_belief_ep(p, torch.tensor([[10.5, 21.0, 42.0], [1.0, 4.9, 10.0]]))
    assert torch.allclose(e, torch.tensor([[0.5, 1.0, 1.0], [1.0, 1.0, 1.0]]), atol=1e-6)


def test_hazard_labels_stop_at_the_first_failure():
    t = torch.full((1, 1, 4), 255)
    t[0, 0, 1] = 12                                                        # a collision after 1.2 s: steps 0.5 and 1.0 clean, step 1.5 fails, later steps say nothing
    x = [torch.zeros(1, 1, 4, 4, requires_grad=True), torch.zeros(1, 1, 6, 4, requires_grad=True)]
    M.HAct2.hazard_loss(x, t, torch.ones(1, 1)).backward()
    g = torch.cat([x[0].grad, x[1].grad], 2)[0, 0, :, 1]
    assert g[0] > 0 and g[1] > 0 and g[2] < 0 and (g[3:] == 0).all() and (torch.cat([x[0].grad, x[1].grad], 2)[0, 0, :8, 0] > 0).all() and (x[1].grad[:, :, 4:] == 0).all()


def test_every_part_learns_and_the_control_has_frozen_parts():
    for fut in M.FUTURE_MODES:
        m, b = model(future=fut), batch()
        with torch.no_grad():
            for p in m.res:
                p.weight.normal_(0, 0.1)                                     # with equal scores for all plans the constant of this layer moves no choice: its gradient is 0 but for rounding
        b["has"][0, 0] = False                                               # one scene without the earlier picture: its stand-in must learn too
        lo = m.loss(b)
        lo["total"].backward()
        dead = {n.split(".")[0] for n, p in m.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0}
        assert dead == (set() if fut == "imagined" else {"wm", "see"}) and all(torch.isfinite(v).all() for k, v in lo.items() if k != "out")


def test_levels_that_speak_through_what_they_predict():
    """say = factors: the score is the predicted true score at the loss's own prices, nothing else; what the free correction holds is frozen and has no say; each level still counts."""
    m, b = model(say="factors", base_drop=0.0).eval(), batch()
    i = TR.score_inputs(b)
    with torch.no_grad():
        for r in m.read[:2]:
            r.haz.weight.normal_()
        o = m.score(**i)
        d = (b["cand"][:, :, 7] - o["goal"][1][:, None, :2]).norm(dim=-1).clamp_max(10)
        assert torch.allclose(o["score"], 4.5 * (o["u"] - 0.05 * b["off_cmd"] - 0.05 * (1 - o["ok"][..., 3]) - 0.01 * d + 0.05 * b["base"]), atol=1e-5)
        for lv in M.LEVELS:
            assert not torch.allclose(o["score"], m.score(**i, off=(lv,))["score"], atol=1e-4)
        for p in (*m.res.parameters(), *m.w_cmd.parameters(), m.mix):
            p.add_(1.0)
        assert torch.equal(m.score(**i)["score"], o["score"])
    c = TR.FitConfig.from_dict({**ARGS, "say": "factors"})
    m = TR.build(c, "cpu")[0]
    m.loss(batch())["total"].backward()
    quiet = {n.split(".")[0] for n, p in m.named_parameters() if not p.requires_grad}
    assert quiet == {"res", "w_cmd", "mix"} and all(p.grad is None for p in m.parameters() if not p.requires_grad) and all(p.grad.abs().sum() > 0 for n, p in m.named_parameters() if p.requires_grad and n != "no_prev")
    with pytest.raises(ValueError):
        M.HAct2Config(say="loud")


def test_room_is_the_metres_between_the_car_carried_on_and_the_nearest_road_user():
    pose = torch.zeros(1, 2, 8, 4)
    pose[0, 0, :, 0], pose[0, 0, :, 3] = torch.arange(1, 9) * 5.0, 10.0      # 10 m/s straight on; the second plan stands at the start
    def one(x, y, th=0.0, L=4.0, W=2.0, to=None, seen=slice(None)):
        b, o = torch.zeros(1, 1, 11, 5), torch.zeros(1, 1, 11, dtype=torch.bool)
        b[0, 0] = torch.tensor([x, y, th, L, W])
        if to is not None:
            b[0, 0, :, 0] = x + torch.tensor(M.T_BOX) * to
        o[0, 0, seen] = True
        return M.room(pose, b, o)[0]
    r = one(60.0, 0.0)                                                       # a standing car, its rear at 58 m: the front reaches 4.05 + 9 ahead of the axle within the check
    assert torch.allclose(r[0], (58 - 4.05 - 9 - pose[0, 0, :, 0]).clamp(0, 3)) and (r[1] == 3).all()
    assert torch.allclose(one(20.0, 1.15 + 1.0 + 0.7)[0, 2:4], torch.tensor([0.7, 0.7]), atol=1e-5)       # beside: only the gap between the sides counts
    assert torch.allclose(one(20.0, 1.15 + 2.0 + 0.4, th=np.pi / 2)[0, 2:4], torch.tensor([0.4, 0.4]), atol=1e-5)      # turned across: its length counts
    assert torch.allclose(one(4.05 + 2 + 2.0, 0.0, to=10.0)[0, :7], torch.tensor(2.0), atol=1e-4)         # 2 m ahead and as fast: the room stays; it moves while the car is carried on
    assert (one(20.0, 0.0, seen=slice(0, 0))[0] == 3).all()                  # nobody recorded there
    a, b = one(20.0, 2.5, th=0.3), M.rect_gap(torch.tensor([15.0 + (M.FRONT + M.REAR) / 2, 0.0]), torch.tensor(0.0), torch.tensor([(M.FRONT - M.REAR) / 2, M.HALF]), torch.tensor([20.0, 2.5]), torch.tensor(0.3), torch.tensor([2.0, 1.0]))
    assert a[0, 2] <= b + 1e-5


def test_a_plan_looks_where_the_cars_sides_will_be(monkeypatch):
    seen, old = [], M.ground_uv
    monkeypatch.setattr(M, "ground_uv", lambda p, *r: (seen.append(p.detach()), old(p, *r))[1])
    b = batch()
    b["cand"] = torch.stack([torch.arange(1, 13) * 4.0, torch.zeros(12)], -1).expand(3, 5, 12, 2).clone()     # 8 m/s straight on
    for ahead, want in (("middle", {(8.05, 0.0), (12.05, 0.0)}), ("corners", {(x, y) for x in (8.05, 12.05) for y in (-1.15, 0.0, 1.15)})):
        seen.clear()
        model(ahead=ahead).score(**TR.score_inputs(b))
        q = seen[0][0, 0, 0] - torch.tensor([4.0, 0.0])                      # first step of O, from the rear axle
        assert {(round(float(x), 2), round(float(y), 2) + 0.0) for x, y in q if x > 4.5} == want


def test_the_arm_with_room_learns_it_and_the_others_do_not_change():
    b = batch()
    m, g = model(say="factors", w_sel=0.0), model(say="factors", w_sel=0.0, ahead="corners", w_gap=0.2)
    lo = g.loss(b)
    assert "gap" not in m.loss(b) and torch.isfinite(lo["gap"]) and lo["out"]["gap"].shape == (3, 5, 8) and g.read[0].n_pt == 12 and m.read[0].n_pt == 8
    assert all(float(torch.autograd.grad(lo["gap"], r.p[0].weight, retain_graph=True)[0].abs().sum()) > 0 for r in g.read[:2]) and (lo["out"]["gap"].std(-1) > 0).all()      # it teaches what is read at every step
    lo["total"].backward()
    assert all(float(r.room.weight.grad.abs().sum()) > 0 for r in g.read[:2]) and g.read[2].room is None and all(r.room is None for r in m.read)
    assert not any(".room." in n for n, _ in m.named_parameters())
    with torch.no_grad():
        q = {**b, "box": b["box"] + 50, "box_ok": torch.zeros_like(b["box_ok"])}
        x, y = (g.score(**TR.score_inputs(v))["score"] for v in (b, q))
        assert torch.equal(x, y)                                             # recorded road users teach, they are never read
    with pytest.raises(ValueError):
        M.HAct2Config(ahead="sideways")


def test_a_plan_can_be_the_drive_the_car_makes_of_it():
    from tanitad.models import vehicle as V
    b = batch()
    m, d = model(say="factors", w_sel=0.0), model(say="factors", w_sel=0.0, path="driven")
    assert all(torch.equal(p, q) for p, q in zip(m.parameters(), d.parameters())) and len(list(m.parameters())) == len(list(d.parameters()))      # nothing to learn is added
    with torch.no_grad():
        x, y = (q.score(**TR.score_inputs(b)) for q in (m, d))
        w = V.driven(b["cand"], b["ego"][:, 0] * 10, b["ego"][:, 1] * 3)
        assert torch.equal(x["pose"][..., :2], b["cand"]) and torch.equal(y["pose"], w) and not torch.equal(x["score"], y["score"])
        assert torch.allclose(y["length"], torch.diff(w[:, :, :8, :2], dim=2, prepend=torch.zeros(3, 5, 1, 2)).norm(dim=-1).sum(-1))
        v = d.score(**TR.score_inputs({**b, "ego": b["ego"] * torch.tensor([1.3, 1, 1])}))["pose"]
        assert not torch.equal(v, w)                                         # a faster car makes another drive of the same plan
    d.loss(b)["total"].backward()
    assert all(float(r.p[0].weight.grad.abs().sum()) > 0 for r in d.read)
    with pytest.raises(ValueError):
        M.HAct2Config(path="dreamt")


def test_a_mirrored_scene_is_the_same_scene_with_left_and_right_exchanged():
    b, w = batch(), torch.tensor([True, False, True])
    q, twice = M.mirrored(b, w), M.mirrored(M.mirrored(b, w), w)
    assert all(torch.equal(b[k], twice[k]) for k in b) and all(torch.equal(b[k][1], q[k][1]) for k in b) and q["nav"][0].tolist() == [0, 0, 1, 0] and q["nav"][2].tolist() == [1, 0, 0, 0]
    turned = torch.tensor(RIG).clone()                                     # a camera that looks 3 degrees aside and stands 0.2 m beside the middle
    c, s = float(np.cos(0.05)), float(np.sin(0.05))
    turned[:9] = (torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ torch.tensor(RIG[:9]).reshape(3, 3)).reshape(-1)
    turned[10] = 0.2
    b["rig"][:] = turned
    q = M.mirrored(b, w)
    p, z = torch.rand(3, 50, 2) * torch.tensor([40.0, 20.0]) + torch.tensor([6.0, -10.0]), torch.rand(50) * 2
    (g, a), (h, d) = M.project(p, z, b["rig"][:, 1]), M.project(p * torch.tensor([1.0, -1.0]), z, q["rig"][:, 1])
    assert torch.equal(a[0], d[0]) and a[0].any() and torch.allclose(h[0][a[0]], g[0][a[0]] * torch.tensor([-1.0, 1.0]), atol=1e-5) and torch.linalg.det(q["rig"][0, 1, :9].reshape(3, 3)) == pytest.approx(1.0, abs=1e-5)
    m = model()                                                            # the whole look at the ground: the mirrored scene's map is the mirror image of the map
    (x, v), (y, u) = (m.look(e["cells"][:, 0], e["rig"][:, 0], M.past_pose(e["ego"])) for e in (b, q))
    assert torch.allclose(y[0], x[0].flip(-1), atol=2e-4) and torch.equal(u[0], v[0].flip(-1)) and torch.equal(x[1], y[1]) and not torch.allclose(y[0], x[0], atol=1e-2)
    o = [M.occupancy(e["box"], e["box_ok"], e["kind"], m.cell_xy) for e in (b, q)]
    assert torch.equal(o[1][0], o[0][0].flip(-1)) and o[0].any()


def test_a_moved_map_shows_the_same_world_at_other_places(monkeypatch):
    f, p = torch.tensor([[1.5, -0.7, 0.15], [0.0, 0.0, 0.0], [-2.0, 1.0, -0.1]]), torch.rand(3, 4, 5, 2) * 30
    assert torch.allclose(M.into(f, M.placed(f, p).flatten(1, 2)), p.flatten(1, 2), atol=1e-4) and torch.equal(M.placed(f, p)[1], p[1])
    m, b = model(), batch()
    thing = torch.tensor([20.0, 3.0])                                      # a picture that is 1 where the thing's foot is seen
    g, vis = M.project(thing.expand(3, 1, 2), torch.zeros(1), b["rig"][:, 0])
    u, v = (g[0, 0, 0] + 1) / 2 * 64 - 0.5, (g[0, 0, 1] + 1) / 2 * 26 - 0.5
    r, c = torch.meshgrid(torch.arange(26.0), torch.arange(64.0), indexing="ij")
    b["cells"][:, 0] = torch.exp(-((r - v) ** 2 + (c - u) ** 2) / 0.5)
    m.emb = torch.nn.Identity()
    x, _ = m.look(b["cells"][:, 0], b["rig"][:, 0], torch.zeros(3, 3), f)
    for i in range(3):
        at = m.cell_xy[x[i, 0] > 0.5 * x[i, 0].max()].mean(0)
        assert (at - M.placed(f[i:i + 1], thing[None, None])[0, 0]).norm() < 3.0      # a cell is up to 3 m long there; turned the wrong way it would be 5 m off
    box = torch.tensor([20.0, 3.0, 0.3, 5.0, 2.0]).expand(3, 1, 1, 5)       # the road user's box moves with the map
    moved = torch.cat([M.placed(f, box[..., :2]), box[..., 2:3] + f[:, None, None, 2:], box[..., 3:]], -1)
    big = torch.cat([box[..., :3], box[..., 3:] + 4.0], -1)
    for i in range(3):
        hit = m.cell_xy[M.occupancy(moved, torch.ones(3, 1, 1), torch.zeros(3, 1), m.cell_xy)[i, 0, 0]]
        d = M.into(big[i, 0, 0, :3][None], M.into(f[i:i + 1], hit))[0].abs()
        assert len(hit) and (d <= big[i, 0, 0, 3:] / 2).all()
    m, seen, old = model(turn=10.0, shift=2.0), [], M.project               # a plan on the moved map still looks into the picture where it did
    monkeypatch.setattr(M, "project", lambda q, *a: (seen.append(q.detach()), old(q, *a))[1])
    args, e = TR.score_inputs(batch()), torch.randn(3, 2, 64, 40, 24)
    a, o = m.score(**args, _e=e), m.score(**args, _e=e, _f=f)
    assert len(seen) == 6 and all(torch.allclose(x, y, atol=2e-3) for x, y in zip(seen[:3], seen[3:])) and torch.allclose(o["pose"][..., :2], M.placed(f, a["pose"][..., :2]), atol=1e-4)
    assert torch.equal(o["length"], a["length"]) and torch.allclose(o["pose"][0, ..., 2], a["pose"][0, ..., 2] + 0.15) and torch.equal(o["pose"][..., 3], a["pose"][..., 3]) and not torch.equal(o["score"][0], a["score"][0]) and torch.allclose(o["score"][1], a["score"][1], atol=1e-4)


def test_one_scene_judged_in_several_layouts(files):
    d, m = TR.Scenes(files[0], files[1], "cpu"), model(say="factors").eval()
    run = lambda *v: TR.infer(m, d, precision="fp32", batch=4, views=v)
    one, two = run("o"), run("m")
    both, same = run("o", "m"), TR.infer(m, d, precision="fp32", batch=4)
    f = np.isfinite(one["score"])
    assert all(np.array_equal(one[k], same[k]) for k in one) and set(both) == set(one) and not np.allclose(one["ep"], two["ep"], atol=1e-6)
    assert np.allclose(both["score"][f], (one["score"][f] + two["score"][f]) / 2, atol=1e-5) and np.allclose(both["ok"], (one["ok"] + two["ok"]) / 2, atol=1e-6) and np.array_equal(np.isfinite(both["score"]), f)
    b = d.batch(torch.arange(3), None, 2)                                    # a view is what training calls the same layout
    x, g = TR.seen_as(b, "ma")
    q = M.mirrored(b, torch.ones(3, dtype=torch.bool))
    assert torch.equal(x["cand"], q["cand"]) and torch.equal(x["cells"], q["cells"][:, :2]) and g[0].tolist() == pytest.approx([1.5, 0.7, 0.0]) and TR.seen_as(b, "o")[1] is None and torch.equal(TR.seen_as(b, "o")[0]["cells"], b["cells"][:, :2])
    pose = torch.stack([M.past_pose(x["ego"]), torch.zeros(3, 3)], 1)
    with torch.no_grad():
        e = torch.stack([m.look(x["cells"][:, i], x["rig"][:, i], pose[:, i], g)[0] for i in (0, 1)], 1)
        assert torch.allclose(m.score(**x, _f=g)["score"], m.score(**x, _e=e, _f=g)["score"], atol=1e-5) and not torch.allclose(m.score(**x, _f=g)["score"], m.score(**x)["score"], atol=1e-4)
    with pytest.raises(KeyError):
        run("upside down")


def test_scenes_are_laid_out_anew_only_while_training():
    on = dict(mirror=0.5, turn=10.0, shift=2.0, drop=0.1, say="factors", w_gap=0.2)
    m, plain = model(**on), model(say="factors", w_gap=0.2)
    assert [n for n, _ in m.named_parameters()] == [n for n, _ in plain.named_parameters()] and all(torch.equal(p, q) for p, q in zip(m.parameters(), plain.parameters()))
    m.eval(), plain.eval()
    with torch.no_grad():
        assert torch.equal(m.score(**TR.score_inputs(batch()))["score"], plain.score(**TR.score_inputs(batch()))["score"])
    m.train()
    los = []
    for s in (0, 0, 1):
        torch.manual_seed(s)
        los.append(m.loss(batch()))
    assert los[0]["total"].item() == los[1]["total"].item() != los[2]["total"].item()       # a function of the step's seed, so a restarted run goes on alike
    los[2]["total"].backward()
    dead = [n for n, p in m.named_parameters() if (p.grad is None or not p.grad.abs().sum() > 0) and not n.startswith(("res.", "w_cmd.", "mix", "no_prev"))]      # every scene here has its earlier picture
    assert not dead and torch.isfinite(los[2]["total"]), dead
    still = {**batch(), "pose": torch.zeros(3, 6, 3)}                      # a car that did not move: the motion between the two maps is none, however they lie
    for k in ("mirror", "turn", "shift", "drop"):
        with pytest.raises(ValueError):
            M.HAct2Config(**{k: -1.0})
    m = model(turn=10.0, shift=2.0)
    m.idm.forward = lambda x: torch.zeros(len(x), 4)
    torch.manual_seed(0)
    assert float(m.loss(still)["idm"]) < 1e-9 < float(m.loss(batch())["idm"])


def with_older(b, seed=5):
    g, n = torch.Generator().manual_seed(seed), len(b["base"])
    return {**b, "cells_old": torch.randn(n, 2, 96, 26, 64, generator=g), "rig_old": b["rig"][:, :2].clone(), "pose_old": torch.tensor([[-5.0, 0.2, 0.02], [-7.5, 0.4, 0.05]]).expand(n, 2, 3).clone(), "has_old": torch.tensor([[1, 1], [1, 0], [0, 0]]).bool()}


def test_two_older_pictures_are_read_where_the_car_stood_and_only_if_there(monkeypatch):
    m, plain, b = model(older=2).eval(), model().eval(), with_older(batch())
    a, p = dict(m.named_parameters()), dict(plain.named_parameters())
    assert set(a) - set(p) == {"no_older", "fuse_older.weight", "fuse_older.bias"} and all(torch.equal(a[k], p[k]) for k in p)       # nothing else differs, not even the first draw
    assert m.built_levers()["older"] == 2 and plain.built_levers()["older"] == 0
    q = TR.score_inputs(b)
    assert set(q) - set(TR.score_inputs(batch())) == {"older"} and torch.equal(q["older"][2], b["pose_old"])
    for net, x in ((plain, q), (m, TR.score_inputs(batch()))):
        with pytest.raises(ValueError):
            net.score(**x)
    with pytest.raises(ValueError):
        M.HAct2Config(older=1)
    with torch.no_grad():
        o = m.score(**q)["score"]
        for j, hit in ((0, [True, True, False]), (1, [True, False, False])):       # a picture counts in the scenes that have it, and in no other
            c = b["cells_old"].clone()
            c[:, j] += 1.0
            d = (m.score(**TR.score_inputs({**b, "cells_old": c}))["score"] - o).abs().amax(1)
            assert [float(v) > 1e-6 for v in d] == hit
        calls, old = [], m.look
        monkeypatch.setattr(m, "look", lambda cells, rig, pose, f=None: (calls.append((pose, f)), old(cells, rig, pose, f))[1])
        f = torch.tensor([[1.0, 0.5, 0.1]]).expand(3, 3)
        m.score(**q, _f=f)
    assert len(calls) == 2 and torch.equal(calls[1][0], b["pose_old"].flatten(0, 1)) and torch.equal(calls[1][1], f.repeat_interleave(2, 0))
    w = torch.tensor([True, False, True])
    x, y = M.mirrored(b, w), M.mirrored(M.mirrored(b, w), w)
    assert all(torch.equal(b[k], y[k]) for k in b) and torch.equal(x["cells_old"][0], b["cells_old"][0].flip(-1)) and x["pose_old"][0, 0].tolist() == pytest.approx([-5.0, -0.2, -0.02]) and torch.equal(x["cells_old"][1], b["cells_old"][1])


def test_a_standing_thing_lies_at_one_place_in_all_pictures():
    m, b = model(older=2), with_older(batch())
    thing, m.emb, m.fuse_older = torch.tensor([[13.0, 2.0]]), torch.nn.Identity(), torch.nn.Identity()
    m.no_older = torch.nn.Parameter(torch.zeros(2, 291))
    r, c = torch.meshgrid(torch.arange(26.0), torch.arange(64.0), indexing="ij")
    for j in range(2):                                                     # drawn into each picture where a camera at that place saw it
        g, _ = M.project(M.into(b["pose_old"][:1, j], thing), torch.zeros(1), b["rig_old"][:1, j])
        b["cells_old"][:, j] = torch.exp(-((r - ((g[0, 0, 1] + 1) / 2 * 26 - 0.5)) ** 2 + (c - ((g[0, 0, 0] + 1) / 2 * 64 - 0.5)) ** 2) / 0.5)
    with torch.no_grad():
        x = m.before(*(b[k] for k in M.OLDER))
    for j in range(2):
        e = x[0, j * 291]
        assert (m.cell_xy[e > 0.5 * e.max()].mean(0) - thing[0]).norm() < 2.0


def test_the_older_pictures_teach_their_own_weights():
    m = model(older=2, say="factors")
    torch.manual_seed(0)
    m.loss(with_older(batch()))["total"].backward()
    assert m.no_older.grad.abs().sum((1,)).min() > 0 and m.fuse_older.weight.grad.abs().sum() > 0
    m = model(older=2, say="factors", mirror=0.5, turn=10.0, shift=2.0, drop=0.1, future="copy")
    assert torch.isfinite(m.loss(with_older(batch()))["total"])


def test_the_loader_brings_the_older_rows(files, tmp_path):
    z, f = files[2], np.load(files[1])
    b = TR.Scenes(files[0], files[1], "cpu", older=2).batch(torch.arange(9))
    a = TR.Scenes(files[0], files[1], "cpu").batch(torch.arange(9))
    assert all(torch.equal(a[k], b[k]) for k in a) and set(b) - set(a) == set(M.OLDER) and np.array_equal(b["has_old"].numpy(), z["older"] >= 0) and 0 < (z["older"] < 0).sum() < 9
    for i, j in np.ndindex(9, 2):
        assert np.array_equal(b["cells_old"][i, j].numpy(), f[z["older"][i, j]].T.reshape(96, 26, 64).astype(np.float32) if z["older"][i, j] >= 0 else np.zeros((96, 26, 64)))
    np.savez(tmp_path / "q.npz", **{k: v for k, v in z.items() if not k.startswith("older")})
    with pytest.raises(SystemExit):
        TR.Scenes(str(tmp_path / "q.npz"), files[1], "cpu", older=2)


def test_older_rows_and_places_are_found_in_the_logs(tmp_path, monkeypatch):
    import hact2_data as D2
    t = 1_000_000 + np.arange(8) * 500_000
    t[7] += 200_000                                                        # a gap in the recording: 7 has no neighbours at the right distance
    yaw = 0.1 * np.arange(8)
    tab = {"t": t, "yaw": yaw, "xy": np.stack([np.arange(8) * 2.0, np.zeros(8)], -1)}
    monkeypatch.setattr(D2.D, "log_table", lambda log, logs: tab)
    pickle.dump([{"token": f"{i}"} for i in range(8)], open(tmp_path / "L.pkl", "wb"))
    for d, keys, sha in (("a", [["L", i] for i in range(8) if i != 2], "a"), ("b", [["L", i] for i in reversed(range(8)) if i != 2], "b")):
        (tmp_path / d).mkdir()
        json.dump({"keys": keys}, open(tmp_path / d / "keys.json", "w", encoding="utf-8"))
        json.dump({"sha": sha}, open(tmp_path / d / "state.json", "w", encoding="utf-8"))
    at = lambda i: -1 if i in (2, 8) or i < 0 else i - (i > 2)
    toks = [5, 3, 1, 7, 4]
    np.savez(tmp_path / "p.npz", token=np.array([str(i) for i in toks]), log=np.array(["L"] * 5), frames=np.array([[at(i - 1), at(i)] for i in toks]), frames_sha="a", v0=np.ones(5))
    D2.main(["older", "--pack", str(tmp_path / "p.npz"), "--frames", str(tmp_path / "a"), "--into", str(tmp_path / "b"), "--logs", str(tmp_path), "--out", str(tmp_path / "q.npz"), "--workers", "0"])
    z = np.load(tmp_path / "q.npz")
    k = json.load(open(tmp_path / "b" / "keys.json", encoding="utf-8"))["keys"]
    name = lambda q: k[q][1] if q >= 0 else None
    assert str(z["frames_sha"]) == "b" and [[name(q) for q in r] for r in z["frames"]] == [[4, 5], [None, 3], [0, 1], [6, 7], [3, 4]]
    assert [[name(q) for q in r] for r in z["older"]] == [[3, None], [1, 0], [None, None], [None, None], [None, 1]]
    c, si = np.cos(0.3), np.sin(0.3)                                       # scene 3, 1.5 s back: 6 m behind along the old x axis, seen from a car turned by 0.3
    assert z["older_pose"][1, 1] == pytest.approx([-6 * c, 6 * si, -0.3], abs=1e-5)
    with pytest.raises(SystemExit):
        D2.main(["older", "--pack", str(tmp_path / "q.npz"), "--frames", str(tmp_path / "b"), "--logs", str(tmp_path), "--out", str(tmp_path / "r.npz"), "--workers", "0"])


def test_inference_ignores_later_frames_and_labels():
    m, b = model(base_drop=0.0).eval(), batch()
    with torch.no_grad():
        for p in m.res:
            p.weight.normal_()
        a = m.loss(b)["out"]["score"]
        c = {**batch(seed=5), **{k: b[k] for k in ("nav", "ego", "cand", "base", "off_cmd")}, "rig": b["rig"], "has": b["has"], "cells": torch.cat([b["cells"][:, :2], batch(seed=6)["cells"][:, 2:]], 1)}
        assert torch.equal(m.loss(c)["out"]["score"], a) and torch.allclose(m.score(**TR.score_inputs(b))["score"], a, atol=1e-5)
        c["cells"] = c["cells"].clone()
        c["cells"][:, 1] = 0
        assert not torch.allclose(m.loss(c)["out"]["score"], a, atol=1e-4)


def test_score_does_not_depend_on_order_or_company():
    m, b = model().eval(), batch()
    i = TR.score_inputs(b)
    with torch.no_grad():
        for p in m.res:
            p.weight.normal_()
        a = m.score(**i)["score"]
        f = m.score(**{**i, **{k: i[k].flip(1) for k in ("cand", "base", "off_cmd")}})["score"].flip(1)
        s = torch.cat([m.score(**{k: v[j:j + 1] for k, v in i.items()})["score"] for j in range(3)])
        few = m.score(**{**i, **{k: i[k][:, :2] for k in ("cand", "base", "off_cmd")}})["score"]
    assert torch.allclose(a, f, atol=1e-5) and torch.allclose(a, s, atol=1e-5) and torch.allclose(a[:, :2], few, atol=1e-5)


def test_plans_read_the_imagined_future_and_each_level_counts():
    m, i = model().eval(), TR.score_inputs(batch())
    with torch.no_grad():
        for p in (*m.res, *(r.haz for r in m.read[:2])):
            p.weight.normal_()
        a = m.score(**i)
        assert not torch.allclose(a["score"], m.score(**i, swap=torch.tensor([1, 2, 0]))["score"], atol=1e-4)
        for lv in M.LEVELS:
            q = m.score(**i, off=(lv,))
            assert not torch.allclose(a["score"], q["score"], atol=1e-4) and not torch.allclose(a["res"], q["res"], atol=1e-4)
        assert m.score(**i, off=M.LEVELS)["res"] == 0.0
        assert not torch.allclose(a["fut"][1][:, 0], a["fut"][1][:, 3], atol=1e-3)
        m.cfg.future = "copy"
        c = m.score(**i)["fut"]
        assert all(torch.equal(f[:, 0], f[:, -1]) for f in c)


def test_the_planners_ranking_is_hidden_only_in_training():
    m, b = model(), batch(b=3)
    m.cfg.base_drop = 1.0
    assert m.loss(b)["out"]["base"].abs().max() == 0 and b["base"].abs().max() > 0
    m.eval()
    a = m.score(**TR.score_inputs(b))["score"]
    assert not torch.allclose(a, m.score(**{**TR.score_inputs(b), "base": b["base"] * 0})["score"], atol=1e-3)
    m.cfg.base_drop = 0.5
    torch.manual_seed(0)
    h = torch.cat([m.loss(b)["out"]["base"].abs().amax(-1) == 0 for _ in range(20)])
    assert 0.3 < h.float().mean() < 0.7


def test_the_goal_sees_what_hangs_above_the_road():
    m, i = model().eval(), TR.score_inputs(batch())
    with torch.no_grad():
        c = i["cells"].clone()
        c[:, 1, :, :3] += 3                                                # the top rows of the picture: no road point projects there
        a, b = m.score(**i), m.score(**{**i, "cells": c})
        assert torch.equal(a["z"][0], b["z"][0]) and all(not torch.allclose(x, y, atol=1e-4) for x, y in zip(a["g"], b["g"])) and not torch.allclose(a["p_ref"], b["p_ref"], atol=1e-6)


def test_times_between_steps_are_mixed():
    z, r = torch.zeros(1, 1), torch.arange(1.0, 7)[None, :, None]
    assert M.at_times(r, z, 1.0, (0.5, 1.0, 2.5, 6.0)).flatten().tolist() == [0.5, 1.0, 2.5, 6.0]


def test_the_map_of_road_users_is_read_as_it_was_trained():
    import hact2_read as RD
    m, b = model(base_drop=0.0).eval(), batch()
    with torch.no_grad():
        lo, u = m.loss(b), RD.users_later(m, b)
    assert torch.allclose(u["T"][:, 0].mean(), lo["occ_T"], rtol=1e-4) and torch.allclose(u["T"][:, 1].mean(), lo["m_occ_T_still"], rtol=1e-4) and torch.allclose(u["O"][:, 0].mean(), lo["occ_O"], rtol=1e-4)
    m.cfg.future = "copy"
    c = RD.users_later(m, b)
    assert all(torch.equal(v[:, 0], v[:, 1]) for v in c.values())


def test_an_ended_recording_is_not_an_empty_road():
    import hact2_read as RD
    m, b = model(base_drop=0.0).eval(), batch()
    b["box_t"][0, 7:] = False                                                # the first scene's recording ends after 3 s
    c = {**b, "box": b["box"].clone(), "box_ok": b["box_ok"].clone()}
    c["box"][0, :, 7:] += 5
    c["box_ok"][0, :, 7:] = False
    d = {**c, "box_ok": c["box_ok"].clone()}
    d["box_ok"][0, :, 3] = False
    with torch.no_grad():
        x, y, z = (m.loss(q) for q in (b, c, d))
        u = RD.users_later(m, b)["T"]
    assert x["occ_T"] == y["occ_T"] and x["occ_O"] == y["occ_O"] and x["occ_O"] != z["occ_O"] and u[0, 0].isnan().tolist() == [False] * 3 + [True] * 3 and not u[1:].isnan().any()


def test_both_arms_get_the_same_side_teaching():
    """What keeps the maps alive (spread, own motion) is computed from the two frames of inference in both arms; later frames reach the maps through no gradient."""
    a, b = model(future="imagined", base_drop=0.0), model(future="copy", base_drop=0.0)
    q, g = batch(), []
    for m in (a, b):
        torch.manual_seed(0)
        lo = m.loss(q)
        (lo["sig"] + lo["idm"]).backward()
        g.append((lo["sig"].item(), lo["idm"].item(), [p.grad.clone() for p in m.emb.parameters()]))
    assert g[0][:2] == g[1][:2] and all(torch.allclose(x, y, atol=1e-6) for x, y in zip(g[0][2], g[1][2]))
    a.zero_grad()
    c = q["cells"].clone().requires_grad_(True)
    a.loss({**q, "cells": c})["total"].backward()
    assert c.grad[:, 2:].abs().max() == 0 and c.grad[:, :2].abs().max() > 0
    p = {**q, "pose": q["pose"].clone()}
    p["pose"][:, 0, 0] += 3                                                  # another motion, the same pictures: only the motion term may notice
    assert a.loss(p)["idm"] != a.loss(q)["idm"]


def test_goal_is_not_rewritten_from_below():
    m, b = model(), batch()
    o = m.score(**TR.score_inputs(b))
    o["fut"][0].sum().backward()
    assert m.goal[0].g[0].weight.grad.abs().sum() > 0 and (m.goal[1].g[0].weight.grad is None or m.goal[1].g[0].weight.grad.abs().sum() == 0) and (m.goal[2].g[0].weight.grad is None or m.goal[2].g[0].weight.grad.abs().sum() == 0)


def test_side_data_go_to_the_scene_whose_plans_they_judge(tmp_path):
    """Two cars at the same microsecond: each scene gets its own record; none fits, or two different ones fit -> refused, never taken."""
    import pickle
    import hact2_data as D2
    g = np.random.default_rng(0)
    def rec(ref):
        return {"t_us": 7, "nc2": g.integers(0, 3, 149).astype(np.uint8), "t_dac": np.where(g.random(149) < .5, 255, 4).astype(np.uint8), "t_ttc": np.where(g.random(149) < .5, 255, 9).astype(np.uint8), "prog_ref": np.float32(ref)}
    terms = lambda x: np.stack([x["nc2"] / 2, x["t_dac"] == 255, x["t_ttc"] == 255, np.ones(149), np.ones(149)], -1).astype(np.float32)
    a, b, c = rec(33.6), rec(15.1), rec(5.0)
    for i, r in enumerate((a, b)):
        with open(tmp_path / f"{i}.pkl", "wb") as h:
            pickle.dump(r, h)
            h.write(b"cut")
    x = D2.extras_of([str(tmp_path)])
    assert list(x) == [7] and len(x[7]) == 2
    for r in (a, b):
        got, why = D2.extras_for(x[7], terms(r))
        assert why == "" and got["prog_ref"] == r["prog_ref"]
    assert D2.extras_for(x[7], terms(c)) == (None, "extras of other plans") and D2.extras_for(None, terms(a)) == (None, "no extras")
    assert D2.extras_for([a, dict(a)], terms(a))[1] == "" and D2.extras_for([a, dict(a, prog_ref=np.float32(20))], terms(a)) == (None, "extras of two scenes")


def test_the_packs_spline_is_the_models():
    import hact2_data as D2
    from tanitad.models.hact import resample_matrix
    assert np.abs(D2.spline() - resample_matrix().double().numpy()).max() < 1e-6


# ---- trainer
ARGS = dict(k_free=0, around=0.0, back=0, hide=0.0, w_spread=0.0, cams=0.0, w_far=0.0, w_man=0.0, p_goal=0.0, own=0, truth=0, soft=0.0, path="drawn", ahead="middle", w_gap=0.0, older=0, eye_rank=0, eye_blocks=0, eye_lr=0.0, start="none", mirror=0.0, turn=0.0, shift=0.0, drop=0.0, future="imagined", say="free", d=64, wm_depth=1, enc_depth=1, p_cmd=0.05, p_dir=0.05, p_hum=0.01, base_drop=0.5, w_sel=1.0, w_haz=0.2, w_occ=0.5, w_jepa=0.1, w_goal=0.1, w_ref=0.05, w_sig=1e-4, w_idm=0.02, tap="14", seed=0, passes=2, batch=4, k_top=3,
            k_rand=3, lr=1e-3, wd=0.01, warmup=2, clip=1.0, ema=0.99, precision="fp32")


@pytest.fixture()
def files(tmp_path):
    n, rg = 9, np.random.default_rng(0)
    np.save(tmp_path / "cells.npy", rg.normal(size=(20, 26 * 64, 96)).astype(np.float16))
    np.save(tmp_path / "rig.npy", np.tile(np.float32(RIG), (20, 1)))
    json.dump({"n": 20, "done": 20, "tap": "14", "patch_grid": "26x64", "sha": "list"}, open(tmp_path / "state.json", "w", encoding="utf-8"))
    t = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6])
    x = rg.uniform(2, 10, (n, 149, 1)) * t
    key = rg.normal(size=(n, 149))
    key[:, 100:] = -np.inf
    fr = rg.integers(0, 20, (n, 6))
    fr[0, 0] = fr[1, 3] = -1
    P = dict(token=np.array([f"t{i}" for i in range(n)]), log=np.array(["a"] * n), fan=np.stack([x, 0.01 * x ** 2 * rg.normal(size=(n, 149, 1))], -1).astype(np.float32), key=key, terms=rg.uniform(size=(n, 149, 5)).astype(np.float32),
             log_xy=np.stack([np.arange(1, 17) * 2.0, np.zeros(16)], -1)[None].repeat(n, 0).astype(np.float32), log_ok=np.ones((n, 16), bool), v0=np.full(n, 4, np.float32), a0=np.zeros(n, np.float32), yr=np.zeros(n, np.float32),
             cmd=np.arange(n) % 3, box=rg.uniform(1, 20, (n, 64, 11, 5)).astype(np.float16), box_t=np.ones((n, 11), bool), frames_sha="list", box_ok=np.ones((n, 64, 11), bool), kind=np.zeros((n, 64), np.int8), older=rg.integers(0, 20, (n, 2)) * np.where(np.arange(2 * n).reshape(n, 2) % 7 == 3, -1, 1) - (np.arange(2 * n).reshape(n, 2) % 7 == 3), older_pose=np.tile(np.float32([[-4, 0, 0], [-6, 0, 0]]), (n, 1, 1)), pose=np.zeros((n, 6, 3), np.float32), off_cmd=np.zeros((n, 149), np.uint8),
             ddc=np.ones((n, 149), np.float32), t_fail=np.full((n, 149, 4), 255, np.uint8), prog=x[:, :, 5, 0].astype(np.float32) if x.ndim == 4 else x[:, :, 5].astype(np.float32), ref=np.full(n, 20, np.float32), frames=fr)
    np.savez(tmp_path / "p.npz", **P)
    return str(tmp_path / "p.npz"), str(tmp_path / "cells.npy"), P


def test_plans_come_from_the_kept_ones_best_first(files):
    d = TR.Scenes(files[0], files[1], "cpu")
    c = d.choose(torch.arange(d.n), 3, 5, torch.Generator().manual_seed(0))
    assert c.shape == (9, 8) and d.ok.gather(1, c).all() and (c.sort(-1).values.diff(dim=-1) > 0).all() and torch.equal(c[:, :3], d.key.argsort(-1, descending=True)[:, :3])


def test_a_missing_frame_is_said_and_blank(files):
    d = TR.Scenes(files[0], files[1], "cpu")
    b = d.batch(torch.tensor([0, 1, 2]))
    assert b["has"].tolist()[0] == [False] + [True] * 5 and b["cells"][0, 0].abs().sum() == 0 and b["cells"][1, 3].abs().sum() == 0 and b["cells"][2].abs().sum((1, 2, 3)).min() > 0
    f = np.load(files[1])[files[2]["frames"][2, 1]]
    assert np.array_equal(b["cells"][2, 1].numpy(), f.T.reshape(96, 26, 64).astype(np.float32))


def test_two_packs_with_their_own_cell_files_give_the_same_scenes(files, tmp_path):
    import shutil
    one = TR.Scenes(files[0], files[1], "cpu")
    o = tmp_path / "b"
    o.mkdir()
    f, r = np.load(files[1]), np.load(tmp_path / "rig.npy")
    np.save(o / "cells.npy", f[::-1])                                      # the second file holds the same frames in another order
    np.save(o / "rig.npy", r[::-1])
    shutil.copy(tmp_path / "state.json", o / "state.json")
    fr = files[2]["frames"]
    for k, (n, w, g) in {"a": ("p1.npz", slice(0, 4), fr), "b": ("p2.npz", slice(4, 9), np.where(fr >= 0, 19 - fr, -1))}.items():
        np.savez(tmp_path / n, **{q: v if q == "frames_sha" else (g if q == "frames" else v)[w] for q, v in files[2].items()})
    two = TR.Scenes(f"{tmp_path / 'p1.npz'},{tmp_path / 'p2.npz'}", f"{files[1]},{o / 'cells.npy'}", "cpu")
    a, b = (d.batch(torch.arange(9)) for d in (one, two))
    assert all(torch.equal(a[k], b[k]) for k in a) and a["has"].tolist() == (fr >= 0).tolist()
    good = json.load(open(o / "state.json", encoding="utf-8"))
    for bad in ({"tap": "10"}, {"sha": "another list"}, {"done": 19}):       # another encoder block, another frame list, not finished
        json.dump({**good, **bad}, open(o / "state.json", "w", encoding="utf-8"))
        with pytest.raises(SystemExit):
            TR.Scenes(f"{tmp_path / 'p1.npz'},{tmp_path / 'p2.npz'}", f"{files[1]},{o / 'cells.npy'}", "cpu")


@pytest.mark.parametrize("more", ({}, dict(mirror=0.5, turn=10.0, shift=2.0, drop=0.1), dict(older=2), dict(truth=1)))
def test_restart_gives_the_same_weights(files, tmp_path, more):
    c, end = TR.FitConfig.from_dict({**ARGS, **more}), []
    d = TR.Scenes(files[0], files[1], "cpu", older=c.older, truth=c.truth)
    for split in (False, True):
        m, opt, ema = TR.build(c, "cpu")
        for s in range(4):
            if split and s == 2:
                TR.save(str(tmp_path / "c.pt"), m, opt, ema, c, s, d.rec)
                k = torch.load(tmp_path / "c.pt", weights_only=False)
                m, opt, ema = TR.build(dataclasses.replace(c, seed=7), "cpu")
                m.load_state_dict(k["model"])
                opt.load_state_dict(k["opt"])
                ema = k["ema"]
            TR.train_step(m, opt, ema, d, c, s)
        end.append({**{"m" + n: v.clone() for n, v in m.state_dict().items()}, **{"e" + n: v.clone() for n, v in ema.items()}})
    assert all(torch.equal(end[0][n], end[1][n]) for n in end[0])


@pytest.mark.parametrize("more", ({}, {"ahead": "corners", "w_gap": 0.2}, {"path": "driven"}, dict(mirror=0.5, turn=10.0, shift=2.0, drop=0.1), dict(older=2), dict(truth=1)))
def test_options_have_no_silent_values_and_the_reader_rebuilds_the_model(files, tmp_path, more):
    args = {**ARGS, **more}
    with pytest.raises(ValueError):
        TR.FitConfig.from_dict({k: v for k, v in args.items() if k != "p_dir"})
    with pytest.raises(SystemExit):
        TR.parser().parse_args(["--packs", "x"])
    c = TR.FitConfig.from_dict(args)
    m, opt, ema = TR.build(c, "cpu")
    d = TR.Scenes(files[0], files[1], "cpu", limit=3, older=c.older, truth=c.truth)
    TR.train_step(m, opt, ema, TR.Scenes(files[0], files[1], "cpu", older=c.older, truth=c.truth), c, 0)
    TR.save(str(tmp_path / "f.pt"), m, None, ema, c, 1, d.rec)
    r, k = TR.load_model(str(tmp_path / "f.pt"), "cpu")
    assert r.built_levers() == m.built_levers() and k["fit"] == args
    if not more:                                                             # a run made before these options existed is read as what it is
        torch.save({**k, "hact2": {a: b for a, b in k["hact2"].items() if a not in ("ahead", "w_gap", "path", "mirror", "turn", "shift", "drop", "older", "truth", "soft")}}, tmp_path / "old.pt")
        assert TR.load_model(str(tmp_path / "old.pt"), "cpu")[0].built_levers() == m.built_levers()
    o = TR.infer(r, d, precision="fp32", batch=2)
    assert ("gap" in o) == ("w_gap" in more) and ("gap" not in o or o["gap"].shape == (3, 149, 8))
    assert o["score"].shape == (3, 149) and np.isneginf(o["score"][:, 100:]).all() and np.isfinite(o["score"][:, :100]).all()
    q, f = TR.infer(r, TR.Scenes(files[0], files[1], "cpu", older=c.older, truth=c.truth), precision="fp32", batch=4), TR.infer(r, TR.Scenes(files[0], files[1], "cpu", older=c.older, truth=c.truth), precision="fp32", batch=4, swap=True)
    assert np.allclose(q["score"][:3, :100], o["score"][:, :100], atol=1e-5) and all((np.abs(q["ok"][i] - f["ok"][i]).max() > 1e-6) for i in range(9)) and np.allclose(q["prog"], f["prog"], atol=5)
    m.load_state_dict(ema)
    assert np.allclose(TR.infer(m.eval(), d, precision="fp32", batch=3)["score"][:, :100], o["score"][:, :100], atol=1e-5)


# ---- the picture encoder learns, too
class Patches(torch.nn.Module):
    """A small stand-in for the published encoder: 1024 numbers per patch, blocks with an attention that has one layer for queries, keys and values, five tokens in front of the patches."""

    def __init__(self, n=3):
        super().__init__()
        g = torch.Generator().manual_seed(5)
        self.first = torch.nn.Parameter(torch.randn(3, 1024, generator=g))
        self.blocks = torch.nn.ModuleList()
        for _ in range(n):
            k = torch.nn.Module()
            k.attn = torch.nn.Module()
            k.attn.qkv = torch.nn.Linear(1024, 3072)
            with torch.no_grad():
                k.attn.qkv.weight.copy_(torch.randn(3072, 1024, generator=g) / 32)
                k.attn.qkv.bias.zero_()
            self.blocks.append(k)
        self.requires_grad_(False)

    def forward_features(self, x):
        t = torch.nn.functional.avg_pool2d(x, 16).flatten(2).transpose(1, 2) @ self.first
        t = torch.cat([t[:, :5] * 0, t], 1)
        for k in self.blocks:
            q, key, v = k.attn.qkv(t).chunk(3, -1)
            t = t + torch.tanh(q * key) * v
        return t


class Drawn:
    """Stands in for the picture files: picture ``i`` of the list is a pattern of its own."""

    def __init__(self, items):
        self.items = items

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(int(self.items[i][0][1]))
        return i, (torch.rand(26, 64, 3, generator=g).repeat_interleave(16, 0).repeat_interleave(16, 1) * 255).to(torch.uint8), 0


@pytest.fixture()
def looking(files, tmp_path, monkeypatch):
    """The scenes of ``files`` with a list of pictures; stored numbers made by the stand-in from the same pictures, so that the start of an encoder that learns must give them again."""
    import hashlib
    import hact_data as D
    it = [[["log", i], ["v2ep", f"f{i}", 0]] for i in range(20)]
    json.dump({"items": it}, open(tmp_path / "frames.json", "w", encoding="utf-8"))
    sha = hashlib.sha256(json.dumps([[*k] for k, _ in it]).encode()).hexdigest()
    json.dump({"n": 20, "done": 20, "tap": "14", "patch_grid": "26x64", "sha": sha}, open(tmp_path / "state.json", "w", encoding="utf-8"))
    np.savez(files[0], **{**files[2], "frames_sha": sha})
    rg = np.random.default_rng(3)
    mu, v, sd = rg.normal(size=1024).astype(np.float32), np.linalg.qr(rg.normal(size=(1024, 96)))[0].astype(np.float32), rg.uniform(1, 3, 96).astype(np.float32)
    np.savez(tmp_path / "basis.npz", mu=mu, v=v, sd=sd)
    vit = Patches()
    monkeypatch.setattr(D, "Frames", Drawn)
    calls = []
    monkeypatch.setattr(TR, "encoder", lambda *a: (calls.append(0), torch.rand(len(calls)), vit)[2])      # building the real one draws random numbers, too: that must not reach the loss
    fr, mean, std = Drawn(it), torch.tensor(D.MEAN).view(1, 3, 1, 1), torch.tensor(D.STD).view(1, 3, 1, 1)
    with torch.no_grad():
        y = [D.reduced(vit.forward_features((fr[i][1][None].permute(0, 3, 1, 2).float() / 255 - mean) / std)[:, -1664:], *(torch.from_numpy(q) for q in (mu, v, sd)))[0] for i in range(20)]
    np.save(files[1], torch.stack(y).numpy().astype(np.float16))
    return files[0], files[1], vit, str(tmp_path / "basis.npz")


EYE = dict(ARGS, eye_rank=4, eye_blocks=2, eye_lr=5e-4)


def test_an_encoder_that_learns_starts_as_the_stored_numbers_and_only_where_it_looked(looking):
    c = TR.FitConfig(**EYE)
    d = TR.Scenes(looking[0], looking[1], "cpu", pictures="there")
    m = TR.build(c, "cpu", basis=looking[3])[0]
    k, im, at = TR.Steps(d, c)[0]
    rows = TR.order(d.n, c, 0)[: c.batch]
    b, plain = TR.see(m, looking[2], d.batch(rows), im, at), d.batch(rows)
    assert k == 0 and at[: c.batch].tolist() == [[i, 1] for i in range(c.batch)] and b["has"].sum() == len(at) and b["has"][:, 1].all() and not (b["has"] & ~plain["has"]).any()
    assert (b["has"][:, 2:].sum(1) == plain["has"][:, 2:].any(1)).all() and torch.equal(b["has"][:, 0], plain["has"][:, 0])      # one later picture per scene
    for i, f in at.tolist():
        assert torch.allclose(b["cells"][i, f], plain["cells"][i, f], atol=4e-3, rtol=2e-3)
    assert b["cells"][~b["has"]].abs().sum() == 0
    assert not any(k_.attn.qkv._forward_hooks for k_ in looking[2].blocks)          # the encoder is left as it was
    off = TR.Scenes(looking[0], looking[1], "cpu", pictures="there", stored=False).batch(rows)
    assert off["cells"].shape == plain["cells"].shape and off["cells"].abs().sum() == 0 and all(torch.equal(off[q], plain[q]) for q in plain if q != "cells")


def test_corrections_reach_the_last_blocks_only_and_leave_the_keys(looking):
    e, vit = M.Eyes(4, 2, 96), looking[2]
    x, seen = torch.rand(1, 3, 416, 1024), []
    h = [k.attn.qkv.register_forward_hook(lambda mod, i, o: seen.append(o.clone())) for k in vit.blocks]
    with torch.no_grad():
        e.out.normal_()
        a = e(vit, x)
        e.b.normal_(std=0.1)
        b = e(vit, x)
    for k in h:
        k.remove()
    assert torch.equal(seen[0], seen[3]) and torch.equal(seen[1], seen[4])          # this hook runs before the correction: the second block's input is still the same ...
    assert not torch.equal(seen[2], seen[5]) and not torch.equal(a, b)              # ... the third's is not
    y = vit.blocks[1].attn.qkv(torch.ones(1, 2, 1024))
    z = e.corrected(0)(None, (torch.ones(1, 2, 1024),), y)
    assert torch.equal(z[..., 1024:2048], y[..., 1024:2048]) and not torch.equal(z[..., :1024], y[..., :1024]) and not torch.equal(z[..., 2048:], y[..., 2048:])


def test_the_encoder_learns_from_the_present_picture_alone_and_the_published_one_never_changes(looking):
    c = TR.FitConfig(**EYE)
    d, was = TR.Scenes(looking[0], looking[1], "cpu", pictures="there"), {k: v.clone() for k, v in looking[2].state_dict().items()}
    m, opt, ema = TR.build(c, "cpu", basis=looking[3])
    assert len(opt.param_groups) == 3 and [id(p) for p in opt.param_groups[2]["params"]] == [id(p) for p in m.eyes.parameters()] and opt.param_groups[2]["weight_decay"] == 0
    im, at = TR.Steps(d, c)[0][1:]
    im = im.clone()
    b = TR.see(m, looking[2], d.batch(TR.order(d.n, c, 0)[: c.batch]), im, at)
    for f in range(6):
        w = at[:, 1] == f
        if w.any():
            s = b["cells"][at[w, 0], at[w, 1]].sum()
            g = torch.autograd.grad(s, m.eyes.b, retain_graph=True, allow_unused=True)[0] if s.requires_grad else None
            assert (g is not None and bool(g.abs().sum() > 0)) == (f == 1)
    first = {n: p.clone() for n, p in m.eyes.state_dict().items()}
    for s in range(2):
        lo = TR.train_step(m, opt, ema, d, c, s)
    assert opt.param_groups[2]["lr"] == pytest.approx(opt.param_groups[0]["lr"] * 0.5) and lo["m_eyes_grad_norm"] > 0
    now = m.eyes.state_dict()
    assert all(torch.equal(first[n], now[n]) == (n in ("mu", "sd")) for n in now) and all(not torch.equal(ema["eyes." + n], first[n]) for n in ("a", "b", "out"))
    assert all(torch.equal(v, was[k]) for k, v in looking[2].state_dict().items()) and {n for n in m.state_dict() if n.startswith("eyes.")} == {"eyes." + n for n in ("a", "b", "out", "mu", "sd")}


def test_a_restart_looks_at_the_same_pictures_and_ends_in_the_same_weights(looking, tmp_path):
    c = TR.FitConfig(**EYE)
    d, end = TR.Scenes(looking[0], looking[1], "cpu", pictures="there", stored=False), []
    a, b = TR.Steps(d, c)[3], TR.Steps(d, c)[3]
    assert torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]) and not (len(a[1]) == len(TR.Steps(d, c)[2][1]) and torch.equal(a[1], TR.Steps(d, c)[2][1]))
    for split in (False, True):
        m, opt, ema = TR.build(c, "cpu", basis=looking[3])
        for s in range(3):
            if split and s == 1:
                TR.save(str(tmp_path / "c.pt"), m, opt, ema, c, s, d.rec)
                k = torch.load(tmp_path / "c.pt", weights_only=False)
                m, opt, ema = TR.build(dataclasses.replace(c, seed=7), "cpu", basis=looking[3])
                m.load_state_dict(k["model"])
                opt.load_state_dict(k["opt"])
                ema = k["ema"]
            TR.train_step(m, opt, ema, d, c, s, pics=iter([TR.Steps(d, c)[s]]))
        end.append({**m.state_dict(), **{"e." + n: v for n, v in ema.items()}})
    assert all(torch.equal(end[0][n], end[1][n]) for n in end[0])
    with pytest.raises(SystemExit):
        TR.train_step(m, opt, ema, d, c, 4, pics=iter([TR.Steps(d, c)[3]]))


@pytest.mark.skipif(sys.platform == "win32", reason="no fork")
def test_pictures_decoded_ahead_of_time_are_those_of_their_step(looking):
    c = TR.FitConfig(**EYE)
    st = TR.Steps(TR.Scenes(looking[0], looking[1], "cpu", pictures="there", stored=False), c)
    got = list(st.stream(1, 5, workers=2))
    assert [g[0] for g in got] == [1, 2, 3, 4] and all(torch.equal(g[1], st[g[0]][1]) and torch.equal(g[2], st[g[0]][2]) for g in got)


def test_a_run_goes_on_from_the_averaged_weights_of_its_parent_and_of_no_other(looking, tmp_path):
    p, c = str(tmp_path / "parent.pt"), TR.FitConfig(**ARGS)
    d = TR.Scenes(looking[0], looking[1], "cpu")
    m, opt, ema = TR.build(c, "cpu")
    TR.train_step(m, opt, ema, d, c, 0)
    TR.save(p, m, opt, ema, c, 1, d.rec)
    k = torch.load(p, weights_only=False)
    for q in ("older", "eye_rank", "eye_blocks"):                          # a parent of an older tree does not know these
        k["hact2"].pop(q)
    torch.save(k, p)
    s = TR.sha16(p)
    for e in (dict(ARGS, start=s), dict(EYE, start=s)):
        q, _, a = TR.build(TR.FitConfig(**e), "cpu", p, looking[3])
        assert all(torch.equal(v, ema[n]) and torch.equal(a[n], v) for n, v in q.state_dict().items() if not n.startswith("eyes.")) and any(n.startswith("eyes.") for n in a) == (e["eye_rank"] > 0)
    for e, f in ((dict(ARGS, start="0" * 16), p), (dict(ARGS, start=s, d=96), p), (dict(ARGS, start=s, future="copy"), p), (ARGS, p)):
        with pytest.raises(SystemExit):
            TR.build(TR.FitConfig(**e), "cpu", f, looking[3])


def test_a_model_reads_only_the_numbers_of_the_encoder_it_learned_with(looking, tmp_path):
    c, p = TR.FitConfig(**EYE), str(tmp_path / "final.pt")
    d = TR.Scenes(looking[0], looking[1], "cpu", pictures="there")
    m, opt, ema = TR.build(c, "cpu", basis=looking[3])
    TR.train_step(m, opt, ema, d, c, 0)
    TR.save(p, m, None, ema, c, 1, d.rec)
    r, _ = TR.load_model(p, "cpu")
    e, s = TR.eyes_of(p, "cpu")
    x = TR.Steps(d, c)[0][1][:1]
    assert r.cfg.eye_rank == 4 and torch.equal(e.out, ema["eyes.out"]) and torch.equal(TR.look(e, looking[2], x), TR.look(r.eyes, looking[2], x))
    TR.same_eyes(r, {**d.rec, "eyes": s}, p)
    plain = TR.build(TR.FitConfig(**ARGS), "cpu")[0]
    TR.same_eyes(plain, d.rec, p)
    for a, b in ((r, d.rec), (r, {**d.rec, "eyes": "0" * 16}), (plain, {**d.rec, "eyes": s})):
        with pytest.raises(SystemExit):
            TR.same_eyes(a, b, p)


def test_an_encoder_learns_only_with_all_its_settings():
    for bad in (dict(eye_rank=4), dict(eye_rank=4, eye_blocks=2), dict(eye_blocks=2), dict(eye_lr=1e-4)):
        with pytest.raises(ValueError):
            TR.model_config(TR.FitConfig(**dict(ARGS, **bad)))


# ------------------------------------------------------------------------------------------------ simulated scenes
def _archive(folder, name, P, toks, logs, swap=False):
    """One finished archive as the Thor chain leaves it: a pack, its JPEGs in one file, the mark of completion. Picture ``n`` has a grey level of its own."""
    import io
    from PIL import Image
    key = [(f"sim:{t}", j) for t in toks for j in (-1, 0)]
    at, k = [0], len(toks)
    with open(folder / f"{name}.pics.bin", "wb") as f:
        for n in range(len(key)):
            b = io.BytesIO()
            Image.fromarray(np.full((416, 1024, 3), grey(name, n), np.uint8)).save(b, "JPEG", quality=95)
            f.write(b.getvalue())
            at.append(at[-1] + len(b.getvalue()))
    np.savez(folder / f"{name}.pics.npz", at=np.array(at), scene=np.array([q[0] for q in key]), moment=np.array([q[1] for q in key], np.int8), rig=np.tile(np.float32(RIG), (len(key), 1)) + np.arange(len(key))[:, None])
    fr = np.full((k, 6), -1, np.int64)
    fr[:, 0], fr[:, 1] = 2 * np.arange(k) + swap, 2 * np.arange(k) + 1 - swap
    np.savez(folder / f"{name}.pack.npz", **{**{a: (v[:k] if np.ndim(v) else v) for a, v in P.items()}, "token": np.array(toks), "log": np.array(logs), "frames": fr, "frames_sha": "own"})
    (folder / f"{name}.done").touch()


def grey(name, n):
    return 20 + 9 * n + 90 * int(name[-1])


@pytest.fixture()
def simulated(looking, files, tmp_path):
    P = {k: v for k, v in files[2].items() if k not in ("older", "older_pose")}
    q = tmp_path / "keep"
    q.mkdir()
    _archive(q, "sim_0", P, ["s0", "s1", "s2"], ["2021.05.12.19.36.12_veh-35_00005_00204-r0-000"] * 3)
    _archive(q, "sim_1", P, ["s3", "s4"], ["2021.05.13.19.36.12_veh-35_00005_00204-r3-000"] * 2)
    np.savez(tmp_path / "held.npz", token=np.array(["h"]), log=np.array(["2021.05.14.01.01.01_veh-35_1_2"]))
    np.savez(tmp_path / "real.npz", **{k: v for k, v in np.load(looking[0]).items() if k not in ("older", "older_pose")})
    return q, P, ["join", "--parts", str(q), "--out", str(tmp_path / "s.npz"), "--cells", str(tmp_path / "ps"), "--like", looking[1], "--keep-out", str(tmp_path / "held.npz"), "--beside", str(tmp_path / "real.npz")]


def test_simulated_scenes_come_as_one_more_pack_with_their_own_pictures(simulated, looking, tmp_path, monkeypatch):
    import hact2_data as D2
    q, P, argv = simulated
    assert D2.main(argv) == 0
    z = np.load(tmp_path / "s.npz")
    assert z["token"].tolist() == ["sim-s0", "sim-s1", "sim-s2", "sim-s3", "sim-s4"] and z["frames"][:, :2].tolist() == [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]] and (z["frames"][:, 2:] == -1).all()
    late = np.array(D2.T_BOX) > 8
    assert z["log_ok"][:, :8].all() and not z["log_ok"][:, 8:].any() and z["box_t"][:, ~late].all() and not z["box_t"][:, late].any() and z["box_ok"][:, :, ~late].all() and not z["box_ok"][:, :, late].any()
    assert np.load(tmp_path / "ps" / "rig.npy")[:, 0].tolist() == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]
    pk, ce = f"{tmp_path / 'real.npz'},{tmp_path / 's.npz'}", f"{looking[1]},{tmp_path / 'ps' / 'cells.npy'}"
    d = TR.Scenes(pk, ce, "cpu", pictures="there", stored=False)
    assert d.n == 14 and TR.cells_record(ce)["n"] == [20, 10]
    c = TR.FitConfig(**dict(EYE, batch=4))
    st, seen = TR.Steps(d, c), set()
    for k in range(TR.steps_total(d.n, c)):
        _, im, at = st[k]
        ep, i = divmod(k, d.n // c.batch)
        rows = TR.order(d.n, c, ep)[i * c.batch:(i + 1) * c.batch].tolist()
        for x, (s, f) in zip(im, at.tolist()):
            n = rows[s] - 9
            if n >= 0:
                name, m = ("sim_0", n) if n < 3 else ("sim_1", n - 3)
                assert abs(float(x.float().mean()) - grey(name, 2 * m + f)) < 2 and f < 2                     # the picture of this scene at this moment, and never a later one
                seen.add((n, f))
    assert len(seen) >= 6
    m, opt, ema = TR.build(c, "cpu", basis=looking[3])
    assert all(torch.isfinite(v).all() for v in TR.train_step(m, opt, ema, d, c, 0).values())
    with pytest.raises(SystemExit, match="pictures only"):                                                        # a run that reads stored numbers has none here
        TR.Scenes(pk, ce, "cpu")
    assert TR.Scenes(pk, ce, "cpu", limit=9).n == 9


def test_archives_are_held_back_or_taken_alone(simulated, tmp_path):
    import hact2_data as D2
    argv = simulated[2]
    tok = lambda *x: (D2.main([*argv, *x]), np.load(tmp_path / "s.npz")["token"].tolist())[1]
    a, b = tok("--without", "sim_1"), tok("--only", "sim_1")
    assert a == ["sim-s0", "sim-s1", "sim-s2"] and b == ["sim-s3", "sim-s4"] and tok() == a + b
    for x in (("--without", "sim_7"), ("--only", "sim_7"), ("--without", "sim_1", "--only", "sim_1"), ("--without", "sim_0,sim_1")):       # a name nobody finished must not pass as held back
        with pytest.raises(SystemExit, match="ZZREFUSE_join"):
            D2.main([*argv, *x])


def test_a_wrong_simulated_scene_is_refused(simulated, tmp_path):
    import hact2_data as D2
    q, P, argv = simulated
    _archive(q, "sin_2", P, ["s1"], ["2021.05.12.19.36.12_veh-35_00005_00204-r1-000"])                             # the same moment from another round is another scene
    assert D2.main(argv) == 0 and np.load(tmp_path / "s.npz")["token"].tolist()[-1] == "sin-s1"
    for name, toks, logs, swap, why in (("sim_2", ["s1"], ["2021.05.12.19.36.12_veh-35_00005_00204-r1-000"], False, "twice"),
                                        ("sim_2", ["s9"], ["2021.05.14.01.01.01_veh-35_00005_00204-r1-000"], False, "held-out"), ("sim_2", ["s9"], ["2021.05.12.19.36.12_veh-35_00005_00204-r1-000"], True, "belong together")):
        _archive(q, name, P, toks, logs, swap)
        with pytest.raises(SystemExit, match=why):
            D2.main(argv)


def test_recorded_moments_keep_what_was_recorded_after_4_s(simulated, looking, tmp_path):
    """Card H-HACT2-21: archives of real drives go on after 4 s, and that is what the tactical level learns from. Without --real the join would take it out."""
    import hact2_data as D2
    q, P, argv = simulated
    log = ["2021.05.12.19.36.12_veh-35_00005_00204"] * 3
    _archive(q, "cam_000", P, ["c0", "c1", "c2"], log)
    real = [*argv, "--only", "cam_000", "--real"]
    assert D2.main(real) == 0
    with np.load(tmp_path / "s.npz") as z:
        assert z["token"].tolist() == ["c0", "c1", "c2"] and all(np.array_equal(z[k], P[k][:3]) for k in ("log_ok", "log_xy", "box_t", "box_ok", "box")) and z["log_ok"][:, 8:].all() and z["box_ok"].all()
    keys = [tuple(k) for k, _ in json.load(open(tmp_path / "ps" / "frames.json", encoding="utf-8"))["items"]]
    assert keys == [(f"sim:c{i}", j) for i in range(3) for j in (-1, 0)]
    d = TR.Scenes(f"{tmp_path / 'real.npz'},{tmp_path / 's.npz'}", f"{looking[1]},{tmp_path / 'ps' / 'cells.npy'}", "cpu", pictures="there", stored=False)
    assert d.n == 12
    for x in (["--only", "cam_000"], ["--only", "sim_0", "--real"], ["--only", "cam_000,sim_0", "--real"], ["--only", "cam_000,sim_0"], [], ["--real"]):       # forgotten, wrongly given, or mixed
        with pytest.raises(SystemExit, match="with --real and on their own"):
            D2.main([*argv, *x])
    own = str(np.load(tmp_path / "real.npz")["token"][0])
    for name, change, toks, why in (("cam_001", {"log_xy": np.where(np.arange(16)[None, :, None] > 8, P["log_xy"] + 5, P["log_xy"])}, ["c3", "c4", "c5"], "do not go on after 4 s"), ("cam_002", {"log_ok": P["log_ok"] & (np.arange(16) < 8)}, ["c3", "c4", "c5"], "do not go on after 4 s"),
                                    ("cam_100", {}, [own, "c4", "c5"], "twice")):                                 # a record carried on by hand, one that ends, a moment that is a training scene already
        _archive(q, name, {**P, **change}, toks, log)
        with pytest.raises(SystemExit, match=why):
            D2.main([*argv, "--only", name, "--real"])


# ---- a teacher that is given where road users are, and the one that learns from it
def test_a_teacher_is_told_about_the_nearest_road_user():
    xy = M.ground_cells(40, 24).float()
    box = torch.zeros(1, 3, 2, 5)
    box[0, 0] = torch.tensor([[10.0, 2.0, 0.0, 4.0, 2.0], [12.0, 2.0, 0.0, 4.0, 2.0]])      # drives ahead at 4 m/s
    box[0, 1] = torch.tensor([[25.0, -6.0, 1.5708, 0.6, 0.6], [25.0, -5.0, 1.5708, 0.6, 0.6]])      # a person walks to the left at 2 m/s
    box[0, 2] = torch.tensor([10.0, 2.0, 0.0, 9.0, 9.0])                     # not there
    ok = torch.tensor([[[True, True], [True, False], [False, False]]])
    x = M.known(box, ok, torch.tensor([[0, 1, 2]]), xy)
    assert x.shape == (1, M.N_KNOWN, 40, 24)
    at = lambda p: tuple(int(q) for q in divmod(int((xy - torch.tensor(p)).norm(dim=-1).argmin()), 24))
    i, j = at([10.0, 2.0])
    a = x[0, :, i, j]
    assert torch.allclose(a[:2] * 10 + xy[i, j], torch.tensor([10.0, 2.0]), atol=1e-4) and a[2:11].tolist() == pytest.approx([1, 0, 0.8, 1.0, 0.4, 0, 1, 0, 0]) and a[11:].tolist() == pytest.approx([1, 1, 1])
    i, j = at([25.0, -6.0])
    a = x[0, :, i, j]
    assert torch.allclose(a[:2] * 10 + xy[i, j], torch.tensor([25.0, -6.0]), atol=1e-4) and a[6:11].tolist() == [0, 0, 0, 1, 0] and a[13] == 0      # its speed is not known
    assert M.known(box, ok & False, torch.tensor([[0, 1, 2]]), xy).abs().max() == 0


def test_what_a_teacher_is_told_counts_and_nobody_else_gets_it():
    m, b = model(truth=1).eval(), batch()
    b["truth"] = M.known(b["box"][:, :, :2], b["box_ok"][:, :, :2], b["kind"], m.cell_xy)
    plain = model().eval()
    assert torch.equal(m.score(**TR.score_inputs(b))["score"], plain.score(**TR.score_inputs({k: v for k, v in b.items() if k != "truth"}))["score"])      # before it learns, a teacher is its twin
    torch.nn.init.normal_(m.truth[2].weight, std=0.1)
    x, y = (m.score(**TR.score_inputs({**b, "truth": q}))["score"] for q in (b["truth"], b["truth"] * 0))
    assert not torch.equal(x, y)
    for q, bad in ((m, {k: v for k, v in b.items() if k != "truth"}), (plain, b)):
        with pytest.raises(ValueError):
            q.score(**TR.score_inputs(bad))
    for bad in (dict(truth=1, mirror=0.5), dict(truth=2), dict(soft=1.5), dict(soft=0.5, turn=5.0)):
        with pytest.raises(ValueError):
            M.HAct2Config(**bad)


def test_a_sure_teacher_teaches_what_the_labels_teach_and_soft_is_the_share():
    b, haz = batch(), [torch.randn(3, 5, 4, 4), torch.randn(3, 5, 6, 4)]
    end = (torch.arange(8) + 1).view(1, 1, 8, 1) * 5
    t = b["t_fail"][:, :, None]
    sure = torch.where((t <= end) & ((t > end - 5) | (end == 5)), 30.0, -30.0)
    assert torch.allclose(M.HAct2.hazard_soft(haz, sure, b["cand_ok"]), M.HAct2.hazard_loss(haz, b["t_fail"], b["cand_ok"]), rtol=1e-4)
    b.update(soft_haz=torch.randn(3, 5, 8, 4), soft_ref=torch.softmax(torch.randn(3, 40), -1))
    lo = {}
    for s in (0.0, 0.25, 1.0):
        torch.manual_seed(0)
        lo[s] = model(soft=s, base_drop=0.0).eval().loss(b)
    for k in ("haz", "ref"):
        assert float(lo[0.25][k].detach()) == pytest.approx(0.75 * float(lo[0.0][k].detach()) + 0.25 * float(lo[1.0][k].detach()), rel=1e-5) and float(lo[0.0][k].detach()) != pytest.approx(float(lo[1.0][k].detach()), rel=1e-3)
    assert float(lo[0.25]["m_haz_label"]) == pytest.approx(float(lo[0.0]["haz"].detach())) and float(lo[0.25]["m_haz_teacher"]) == pytest.approx(float(lo[1.0]["haz"].detach())) and lo[1.0]["m_haz_teacher"].requires_grad is False


def test_the_gate_reads_the_price_of_a_wish_off_a_student_too():
    """The gate cuts a scene down to two plans; a teacher's beliefs are held per plan and must be cut with them."""
    import hact2_gate as G
    b = batch()
    b.update(soft_haz=torch.randn(3, 5, 8, 4), soft_ref=torch.softmax(torch.randn(3, 40), -1))
    for s in (0.0, 0.8):
        m = model(soft=s, say="factors", p_cmd=0.05, p_dir=0.07).eval()
        with torch.no_grad():
            assert G.price(m, b, "p_cmd") == pytest.approx(0.05, rel=0.03) and G.price(m, b, "p_dir") == pytest.approx(0.07, rel=0.03)
    assert b["soft_haz"].shape == (3, 5, 8, 4)


def test_two_teachers_judge_each_others_drives_and_a_student_learns_from_them(files, tmp_path, capsys):
    import hact2_read as RD
    P = {**files[2], "log": np.array(list("aabbabbab"))}
    np.savez(files[0], **P)
    runs = []
    for j, own in enumerate("ab"):                                           # teacher 0 knows drive a, teacher 1 drive b
        w = P["log"] == own
        np.savez(tmp_path / f"h{j}.npz", **{k: v[w] if np.ndim(v) and len(v) == 9 else v for k, v in P.items()})
        c = TR.FitConfig.from_dict({**ARGS, "truth": 1, "seed": j, "say": "factors"})
        m, opt, ema = TR.build(c, "cpu")
        d = TR.Scenes(str(tmp_path / f"h{j}.npz"), files[1], "cpu", truth=1)
        assert d.n == int(w.sum())
        TR.train_step(m, opt, ema, d, c, 0)
        os.makedirs(tmp_path / f"r{j}")
        TR.save(str(tmp_path / f"r{j}" / "final.pt"), m, None, ema, c, 1, d.rec)
        json.dump({"argv": ["--packs", str(tmp_path / f"h{j}.npz")]}, open(tmp_path / f"r{j}" / "config.json", "w", encoding="utf-8"))
        runs.append(str(tmp_path / f"r{j}"))
    go = lambda r, out: RD.main(["soft", "--runs", ",".join(r), "--packs", files[0], "--cells", files[1], "--out", str(out), "--device", "cpu"])
    assert go(runs, tmp_path / "s.npz") == 0
    z = np.load(tmp_path / "s.npz")
    assert z["by"].tolist() == [1, 1, 0, 0, 1, 0, 0, 1, 0] and z["haz"].shape == (9, 149, 8, 4) and np.allclose(z["p_ref"].sum(1), 1, atol=1e-3) and z["token"].tolist() == P["token"].tolist()
    with pytest.raises(SystemExit):                                          # one teacher twice: half of the scenes strange to both, half to none
        go([runs[0], runs[0]], tmp_path / "bad.npz")
    d = TR.Scenes(files[0], files[1], "cpu", soft=str(tmp_path / "s.npz"))
    q = d.batch(torch.tensor([3, 0]), torch.tensor([[5, 1], [2, 7]]))
    assert np.allclose(q["soft_haz"][0, 0].numpy(), z["haz"][3, 5]) and np.allclose(q["soft_haz"][1, 1].numpy(), z["haz"][0, 7]) and np.allclose(q["soft_ref"][0].numpy(), z["p_ref"][3]) and "truth" not in q
    c = TR.FitConfig.from_dict({**ARGS, "soft": 0.8, "say": "factors"})
    m, opt, ema = TR.build(c, "cpu")
    lo = TR.train_step(m, opt, ema, d, c, 0)
    assert float(lo["haz"]) == pytest.approx(0.2 * float(lo["m_haz_label"]) + 0.8 * float(lo["m_haz_teacher"]), rel=1e-5)
    np.savez(tmp_path / "p2.npz", **{**P, "token": P["token"][::-1]})
    with pytest.raises(SystemExit):                                          # beliefs about other scenes
        TR.Scenes(str(tmp_path / "p2.npz"), files[1], "cpu", soft=str(tmp_path / "s.npz"))
    a = type("A", (), dict(run=runs[0], pack=files[0], cells=files[1], out="x", knows=False))
    with pytest.raises(SystemExit, match="never a car"):
        RD.cmd_infer(a)


def test_a_teacher_goes_on_from_its_parent_with_new_knowledge_only(files, tmp_path):
    c = TR.FitConfig.from_dict({**ARGS, "say": "factors"})
    m, opt, ema = TR.build(c, "cpu")
    d = TR.Scenes(files[0], files[1], "cpu")
    TR.train_step(m, opt, ema, d, c, 0)
    p = str(tmp_path / "parent.pt")
    TR.save(p, m, None, ema, c, 1, d.rec)
    for more in (dict(truth=1), dict(soft=0.8)):
        q = TR.build(dataclasses.replace(c, start=TR.sha16(p), **more), "cpu", p)[0].state_dict()
        assert all(torch.equal(q[k], v) for k, v in ema.items()) and all(k.startswith("truth.") for k in set(q) - set(ema)) and ("truth" in more) == bool(set(q) - set(ema))
