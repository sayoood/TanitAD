"""HAct 2: the ground map, the reading along plans, what inference may see, the labels' arithmetic, restart. CPU only, small widths."""
import dataclasses
import json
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
ARGS = dict(path="drawn", ahead="middle", w_gap=0.0, future="imagined", say="free", d=64, wm_depth=1, enc_depth=1, p_cmd=0.05, p_dir=0.05, p_hum=0.01, base_drop=0.5, w_sel=1.0, w_haz=0.2, w_occ=0.5, w_jepa=0.1, w_goal=0.1, w_ref=0.05, w_sig=1e-4, w_idm=0.02, tap="14", seed=0, passes=2, batch=4, k_top=3,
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
             cmd=np.arange(n) % 3, box=rg.uniform(1, 20, (n, 64, 11, 5)).astype(np.float16), box_t=np.ones((n, 11), bool), frames_sha="list", box_ok=np.ones((n, 64, 11), bool), kind=np.zeros((n, 64), np.int8), pose=np.zeros((n, 6, 3), np.float32), off_cmd=np.zeros((n, 149), np.uint8),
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


def test_restart_gives_the_same_weights(files, tmp_path):
    c, end = TR.FitConfig.from_dict(ARGS), []
    d = TR.Scenes(files[0], files[1], "cpu")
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


@pytest.mark.parametrize("more", ({}, {"ahead": "corners", "w_gap": 0.2}, {"path": "driven"}))
def test_options_have_no_silent_values_and_the_reader_rebuilds_the_model(files, tmp_path, more):
    args = {**ARGS, **more}
    with pytest.raises(ValueError):
        TR.FitConfig.from_dict({k: v for k, v in args.items() if k != "p_dir"})
    with pytest.raises(SystemExit):
        TR.parser().parse_args(["--packs", "x"])
    c = TR.FitConfig.from_dict(args)
    m, opt, ema = TR.build(c, "cpu")
    d = TR.Scenes(files[0], files[1], "cpu", limit=3)
    TR.train_step(m, opt, ema, TR.Scenes(files[0], files[1], "cpu"), c, 0)
    TR.save(str(tmp_path / "f.pt"), m, None, ema, c, 1, d.rec)
    r, k = TR.load_model(str(tmp_path / "f.pt"), "cpu")
    assert r.built_levers() == m.built_levers() and k["fit"] == args
    if not more:                                                             # a run made before the three options existed is read as what it is
        torch.save({**k, "hact2": {a: b for a, b in k["hact2"].items() if a not in ("ahead", "w_gap", "path")}}, tmp_path / "old.pt")
        assert TR.load_model(str(tmp_path / "old.pt"), "cpu")[0].built_levers() == m.built_levers()
    o = TR.infer(r, d, precision="fp32", batch=2)
    assert ("gap" in o) == ("w_gap" in more) and ("gap" not in o or o["gap"].shape == (3, 149, 8))
    assert o["score"].shape == (3, 149) and np.isneginf(o["score"][:, 100:]).all() and np.isfinite(o["score"][:, :100]).all()
    q, f = TR.infer(r, TR.Scenes(files[0], files[1], "cpu"), precision="fp32", batch=4), TR.infer(r, TR.Scenes(files[0], files[1], "cpu"), precision="fp32", batch=4, swap=True)
    assert np.allclose(q["score"][:3, :100], o["score"][:, :100], atol=1e-5) and all((np.abs(q["ok"][i] - f["ok"][i]).max() > 1e-6) for i in range(9)) and np.allclose(q["prog"], f["prog"], atol=5)
    m.load_state_dict(ema)
    assert np.allclose(TR.infer(m.eval(), d, precision="fp32", batch=3)["score"][:, :100], o["score"][:, :100], atol=1e-5)
