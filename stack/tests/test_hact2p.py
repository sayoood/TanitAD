"""HAct 2P: any set of cameras, the strategic level's word for 6 to 30 s, named manoeuvres, scenes without plans, the price of leaving the tactical goal. CPU only, small widths."""
import dataclasses
import json
import math

import numpy as np
import pytest
import torch

from test_hact2 import ARGS, EYE, RIG, M, TR, batch, files, looking, model  # noqa: F401

NEW = dict(cams=0.5, w_far=0.1, w_man=0.1)


def tiles(b, parts=((0, 64, 0, 26),), frames=(0, 1)):
    """The pictures of a batch as the cameras ``parts`` cut them into."""
    out = []
    for a, w, r0, h in parts:
        for f in frames:
            c = torch.zeros(len(b["cells"]), 96, 26, 64)
            ok = torch.zeros(len(c), 26, 64, dtype=torch.bool)
            c[:, :, r0:r0 + h, 32 - w // 2:32 + w // 2] = b["cells"][:, f, :, r0:r0 + h, a:a + w]
            ok[:, r0:r0 + h, 32 - w // 2:32 + w // 2] = True
            out.append(dict(cells=c, ok=ok, rig=M.cut(b["rig"][:, f], a, w), scene=torch.arange(len(c)), frame=torch.full((len(c),), f)))
    return {k: torch.cat([q[k] for q in out]) for k in out[0]}


def labelled(b, seed=0):
    g, n = torch.Generator().manual_seed(seed), len(b["ego"])
    b.update(cams=tiles(b), far_xy=torch.randn(n, 4, 2, generator=g) * 50, far_v=torch.rand(n, 4, generator=g) * 10, far_ok=torch.ones(n, 4, dtype=torch.bool), next=torch.arange(n) % 4, next_t=torch.full((n,), 9.0), next_m=torch.full((n,), 80.0),
             light=torch.arange(n) % 3, light_m=torch.full((n,), 40.0), lat=torch.arange(n) % 5, lat_lc=torch.ones(n, dtype=torch.bool), lon=torch.arange(n) % 7)
    return b


def own_of(b):
    return {k: b[k] for k in ("cells", "has", "rig", "pose", "nav", "ego", "log_xy", "log_ok", "box", "box_t", "box_ok", "kind", "cams", *TR.LEV, "next") if k in b} | {"kinds": torch.tensor([[1.0, 1.0, 0.0]]).expand(len(b["ego"]), 3)}


def test_a_ray_ends_in_the_patch_it_starts_from():
    rig = torch.tensor([RIG, [0.6, 0.0, 0.8, -0.8, 0.0, 0.6, 0.0, -1.0, 0.0, 0.5, 1.0, 1.4]])
    d = M.rays(rig)
    p = rig[:, None, 9:] + 7.0 * d.flatten(1, 2)
    for i in range(2):                                                       # height above the road is what ``project`` takes
        g, ok = M.project(p[i][:, None, :2], torch.zeros(1), rig[i:i + 1].expand(1664, 12).clone().index_copy(1, torch.tensor([11]), (rig[i, 11] - p[i][:, 2] + M.ROAD_Z)[:, None]))
        col, row = (g[:, 0, 0] + 1) / 2 * 64 - 0.5, (g[:, 0, 1] + 1) / 2 * 26 - 0.5
        assert ok.all() and torch.allclose(col.view(26, 64), torch.arange(64.0).expand(26, 64), atol=2e-3) and torch.allclose(row.view(26, 64), torch.arange(26.0)[:, None].expand(26, 64), atol=2e-3)


def test_a_part_of_a_picture_is_a_camera_of_its_own():
    rig, p = torch.tensor([RIG]), torch.tensor([[[12.0, 5.0], [20.0, -8.0], [9.0, 0.5]]])
    a = M.project(p, torch.tensor([0.0, 0.9, 0.0]), rig)[0]
    b = M.project(p, torch.tensor([0.0, 0.9, 0.0]), M.cut(rig, 10, 30))[0]
    assert torch.allclose((a[..., 0] - b[..., 0]) * 32, torch.full((1, 3), 10 + 15 - 32.0), atol=1e-4) and torch.allclose(a[..., 1], b[..., 1], atol=1e-6)
    assert torch.allclose(M.cut(rig, 0, 64), rig, atol=1e-7)


def places(m, t, b, n=400):
    g = torch.Generator().manual_seed(3)
    p = torch.stack([torch.rand(n, generator=g) * 50 + 4, torch.rand(n, generator=g) * 30 - 15], -1)
    x, ok = m.from_cams(t, b, p.expand(len(t["scene"]), n, 2), torch.zeros(n))
    col = (M.project(p[None], torch.zeros(n), torch.tensor([RIG]))[0][0, :, 0] + 1) * 32 - 0.5
    return x, ok, col


def test_a_place_does_not_care_how_many_cameras_show_it():
    m, b = model(**NEW), batch()
    one = {k: v[tiles(b)["frame"] == 1] for k, v in tiles(b).items()}
    x, ok, col = places(m, one, 3)
    pick = lambda q: {k: v[q["frame"] == 1] for k, v in q.items()}
    for parts in (((0, 32, 0, 26), (32, 32, 0, 26)), ((0, 24, 0, 26), (20, 24, 0, 26), (40, 24, 0, 26)), ((0, 64, 0, 26), (0, 64, 0, 26), (0, 64, 0, 26))):
        y, ok2, _ = places(m, pick(tiles(b, parts)), 3)
        far = torch.stack([(col - e).abs() for a, w, _, _ in parts for e in (a - 0.5, a + w - 0.5) if 0 < e < 63]).amin(0) > 1 if len({p[:2] for p in parts}) > 1 else torch.ones(400, dtype=torch.bool)
        assert far.sum() > 250 and torch.equal(ok, ok2) and torch.allclose(x[:, :, far], y[:, :, far], atol=1e-4)
    t = pick(tiles(b, ((0, 24, 0, 26), (20, 24, 0, 26), (40, 24, 0, 26))))
    i = torch.randperm(9, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(places(m, t, 3)[0], places(m, {k: v[i] for k, v in t.items()}, 3)[0], atol=1e-5)      # in any order
    back = {k: v.clone() for k, v in one.items()}
    back["rig"][:, :9] = back["rig"][:, :9] * torch.tensor([-1, 1, -1, -1, 1, -1, 1, 1, 1.0])                                                      # turned about: it sees nothing of what lies ahead
    both = {k: torch.cat([one[k], back[k]]) for k in one}
    assert torch.allclose(places(m, both, 3)[0], x, atol=1e-5)
    less = pick(tiles(b, ((0, 32, 0, 26),)))
    y, ok3, _ = places(m, less, 3)
    assert (ok3 & ~ok).sum() == 0 and ok3.float().mean() < 0.7 * ok.float().mean() and (y.transpose(1, 2)[~ok3] == 0).all()


def test_plans_are_scored_with_one_camera_or_many_and_the_same_weights():
    m, b = model(**NEW).eval(), batch()
    q = {k: b[k] for k in TR.INPUTS[2:]}
    with torch.no_grad():
        o = [m.score(None, None, b["has"][:, 0], **q, cams=tiles(b, p)) for p in (((0, 64, 0, 26),), ((0, 32, 0, 26), (32, 32, 0, 26)), ((18, 28, 3, 20),), tuple((i * 8, 16, 0, 26) for i in range(7)))]
    assert all(torch.isfinite(x["score"]).all() and x["score"].shape == (3, 5) for x in o)
    assert (o[0]["goal"][2] - o[1]["goal"][2]).abs().max() < 1e-3                                                                            # the same patches, told by their direction: the goal is the same
    assert (o[0]["score"] - o[1]["score"]).abs().max() < 0.2 < (o[0]["z"][0] - o[2]["z"][0]).abs().max()
    with pytest.raises(ValueError):
        m.score(b["cells"][:, :2], b["rig"][:, :2], b["has"][:, 0], **q)
    with pytest.raises(ValueError):
        model().score(None, None, b["has"][:, 0], **q, cams=tiles(b))


def test_goals_know_a_side_camera_from_a_front_one():
    m, b = model(**NEW).eval(), batch()
    q, t = {k: b[k] for k in TR.INPUTS[2:]}, tiles(b)
    side = M.cut(t["rig"], 30, 64)
    with torch.no_grad():
        a, c = m.score(None, None, b["has"][:, 0], **q, cams=t), m.score(None, None, b["has"][:, 0], **q, cams={**t, "rig": side})
        assert (a["goal"][2] - c["goal"][2]).abs().max() > 1e-3
        m.cams.ray[-1].bias.add_(1.0)                                        # what lies beyond the front view is learned on its own
        assert not torch.equal(m.score(None, None, b["has"][:, 0], **q, cams=t)["goal"][2], a["goal"][2])


def test_every_new_part_learns_and_scenes_without_plans_teach_no_plan_reading():
    m, b = model(p_goal=0.02, say="factors", **NEW), labelled(batch(7))
    b["cams"] = tiles(b, ((0, 40, 0, 26), (24, 40, 0, 26)))
    b["has"][0, 0] = False
    b["cams"] = {k: v[(b["cams"]["scene"] != 0) | (b["cams"]["frame"] != 0)] for k, v in b["cams"].items()}
    b["own"] = own_of(labelled(batch(5, seed=4)))
    torch.nn.init.normal_(m.cams.ray[-1].weight, std=0.01)                  # its last layer starts at 0: what lies before it learns from the second step on
    lo = m.loss(b)
    lo["total"].backward()
    dead = {n.split(".")[0] for n, p in m.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0}
    assert dead == {"res", "w_cmd", "mix"} and all(torch.isfinite(v).all() for k, v in lo.items() if k != "out")
    assert m.cams.weigh.weight.grad.abs().sum() > 0 and m.cams.ray[-1].weight.grad.abs().sum() > 0
    m.zero_grad()
    q = m.world_loss(b["own"])
    sum(v for k, v in q.items() if not k.startswith("m_")).backward()
    got = {n.split(".")[0] for n, p in m.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert not got & {"read", "comfort", "along", "ref", "res"} and {"emb", "enc", "wm", "goal", "far", "man", "occ", "see", "cams", "idm"} <= got


def test_what_is_not_known_teaches_nothing():
    m, b = model(**NEW), labelled(batch(4))
    for k in ("next", "light", "lat", "lon"):
        b[k] = torch.full((4,), -1)
    b["far_ok"][:], b["log_ok"][:, 11], b["far_xy"][:], b["next_m"][:] = False, False, float("nan"), float("nan")
    lo = m.loss(b)
    assert all(float(lo[k]) == 0 for k in ("far", "next", "light", "lat", "lon", "six")) and torch.isfinite(lo["total"])
    b = labelled(batch(4))
    b["lat"] = torch.zeros(4, dtype=torch.long)
    m.zero_grad()
    b["lat_lc"][:] = False                                                   # "keeps its lane" from a source that cannot tell a lane change: the two classes stay out of it
    m.loss(b)["lat"].backward()
    n = len(M.LAT)
    assert (m.man[-1].bias.grad[3:n] == 0).all() and m.man[-1].bias.grad[:3].abs().sum() > 0


def test_both_kinds_of_numbers_are_taken():
    """Training and reading on the graphics unit run in 16-bit numbers; the sums over cameras must take them, and say the same."""
    m, b = model(**NEW), labelled(batch())
    b.update(cams=tiles(b, ((0, 24, 0, 26), (20, 24, 0, 26), (40, 24, 0, 26))), own=own_of(labelled(batch(), 1)))
    out = []
    for on in (False, True):
        torch.manual_seed(0)
        m.zero_grad()
        with torch.autocast("cpu", torch.bfloat16, enabled=on):
            lo = m.loss(b)
        lo["total"].backward()
        assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in m.parameters())
        with torch.no_grad(), torch.autocast("cpu", torch.bfloat16, enabled=on):
            s = m.score(**TR.score_inputs(b))["score"]
        out.append((float(lo["total"].detach()), s.float()))
    assert abs(out[0][0] - out[1][0]) < 0.05 * abs(out[0][0]) and float((out[0][1] - out[1][1]).abs().max()) < 0.2


def test_the_launch_check_reads_the_same_prices_with_cameras():
    import hact2_gate as G
    m, b = model(**NEW), labelled(batch())
    want = {"p_cmd": m.cfg.p_cmd, "p_dir": m.cfg.p_dir, "p_hum": m.cfg.p_hum}
    b["own"] = own_of(labelled(batch(), 1))
    b["cams"] = tiles(b, ((32, 32, 0, 26), (0, 40, 0, 26)))
    with torch.no_grad():
        for k, v in want.items():
            assert v > 0 and G.price(m, b, k) == pytest.approx(v, abs=2e-4)


def test_kinds_a_set_does_not_name_are_no_empty_road():
    m, b = model(**NEW), labelled(batch(4))
    o = own_of(b)
    a = m.world_loss(o)["occ_now"]
    o2 = {**o, "kind": torch.full_like(o["kind"], 2)}                         # boxes of a kind this set does not name: as if they were not there
    o3 = {**o, "box_ok": torch.zeros_like(o["box_ok"])}
    assert torch.allclose(m.world_loss(o2)["occ_now"], m.world_loss(o3)["occ_now"]) and not torch.allclose(a, m.world_loss(o3)["occ_now"])


def test_labels_and_words_have_the_same_units():
    m = model(**NEW)
    b = labelled(batch(6))
    opt = torch.optim.Adam(list(m.far.parameters()) + list(m.man.parameters()), 2e-3)
    b["far_xy"] = torch.tensor(M.FAR_T)[:, None] * torch.tensor([6.0, 1.0]) * (1 + 0.2 * b["far_xy"] / 50)
    g = [torch.randn(6, 64, generator=torch.Generator().manual_seed(i)) for i in range(3)]
    b["log_xy"] = torch.stack([torch.arange(1, 17) * 1.5, torch.arange(1, 17) * 0.2], -1).expand(6, 16, 2)
    for _ in range(2500):
        opt.zero_grad()
        q = m.tell(g, b["ego"])
        sum(v for k, v in m._levels(b, q).items() if not k.startswith("m_")).backward()
        opt.step()
    q = m.tell(g, b["ego"])
    assert (q["far_xy"] - b["far_xy"]).abs().max() < 4 and (q["far_v"] - b["far_v"]).abs().max() < 0.7 and (q["next"].argmax(-1) == b["next"]).all() and (q["lat"].argmax(-1) == b["lat"]).all() and (q["lon"].argmax(-1) == b["lon"]).all()
    k = b["next"] > 0
    assert (q["next_t"][k] - 9).abs().max() < 0.6 and (torch.expm1(q["next_m"][k]) - 80).abs().max() < 8 and (q["six"][:, :2] - b["log_xy"][:, 11]).abs().max() < 0.7 and (q["six"][:, 2] - 1.5 * 2 * math.hypot(1, 0.2 / 1.5)).abs().max() < 0.7


def test_the_price_of_leaving_the_tactical_goal():
    b = batch()
    a, p = model(say="factors").eval(), model(say="factors", p_goal=0.02).eval()
    x = TR.score_inputs(b)
    with torch.no_grad():
        u, v = a.score(**x), p.score(**x)
        t = u["goal"][1][:, None, :2]
        d = (b["cand"][:, :, 7] - t).norm(dim=-1)
        assert torch.equal(u["goal"][1], v["goal"][1]) and torch.allclose(v["leave"], (d - 1.0 - 0.1 * t.norm(dim=-1)).clamp(0, 10), atol=1e-5)
        assert v["leave"].max() > 0.5 and torch.allclose(u["score"] - v["score"], 4.5 * 0.02 * v["leave"], atol=1e-4)
    with pytest.raises(ValueError):
        model(say="free", p_goal=0.02)
    for bad in (dict(cams=0.5, mirror=0.5), dict(cams=0.5, older=2), dict(cams=1.5)):
        with pytest.raises(ValueError):
            model(**bad)


def test_layouts_are_a_function_of_the_step_and_lie_in_the_picture():
    c = TR.FitConfig.from_dict({**EYE, **NEW})
    L = [TR.layout(c, s) for s in range(400)]
    assert L == [TR.layout(c, s) for s in range(400)] and 0.4 < np.mean([q == TR.FULL for q in L]) < 0.6
    assert {len(q) for q in L} == {1, 2, 3, 4, 5} and all(0 <= a and a + w <= 64 and w % 2 == 0 and w >= 8 and 0 <= r and r + h <= 26 and h >= 17 for q in L for a, w, r, h in q)
    assert all(TR.layout(dataclasses.replace(c, cams=1e-9), s) == TR.FULL for s in range(50))


@pytest.fixture()
def both(looking, files, tmp_path, monkeypatch):  # noqa: F811
    """The scenes with plans, their level labels, and five scenes of the other set whose pictures are patterns of their own."""
    n, rg = 9, np.random.default_rng(2)
    lev = lambda k: dict(far_xy=rg.normal(size=(k, 4, 2)).astype(np.float32) * 40, far_v=rg.uniform(0, 9, (k, 4)).astype(np.float32), far_ok=np.ones((k, 4), bool), next_id=np.arange(k) % 4, next_t=np.full(k, 8.0), next_m=np.full(k, 60.0), light=np.arange(k) % 3, light_m=np.full(k, 30.0),
                         lat=np.arange(k) % 3, lat_lc=np.ones(k, bool), lon=np.arange(k) % 7, lon_names=np.array(M.LON))
    np.savez(tmp_path / "lev.npz", token=files[2]["token"], **lev(n))
    k = 5
    fr = np.arange(30).reshape(5, 6)
    fr[2, 0] = fr[3, 4] = -1
    (tmp_path / "own").mkdir()
    np.save(tmp_path / "own" / "rig.npy", np.tile(np.float32(RIG), (30, 1)))
    np.savez(tmp_path / "own" / "own_t.npz", token=np.array([f"o{i}" for i in range(k)]), log=np.array(["c"] * k), v0=np.full(k, 5.0), a0=np.zeros(k), yr=np.zeros(k), cmd=np.arange(k) % 4, log_xy=np.stack([np.arange(1, 17) * 2.5, np.zeros(16)], -1)[None].repeat(k, 0), log_ok=np.ones((k, 16), bool),
             frames=fr, pose=np.tile(np.array([[-2.5, 0, 0], [0, 0, 0], [5, 0, 0], [10, 0, 0], [20, 0, 0], [30, 0, 0.0]]), (k, 1, 1)), box=rg.uniform(1, 20, (k, 8, 11, 5)), box_ok=np.ones((k, 8, 11), bool), kind=np.zeros((k, 8), np.int8), box_t=np.ones((k, 11), bool), **lev(k))
    json.dump({"items": [[["own:c", i], ["clip", "c", i]] for i in range(30)]}, open(tmp_path / "own" / "frames.json", "w", encoding="utf-8"))
    pat = lambda p, i: (torch.rand(26, 64, 3, generator=torch.Generator().manual_seed(1000 + i)).repeat_interleave(16, 0).repeat_interleave(16, 1) * 255).to(torch.uint8)
    monkeypatch.setattr(TR, "clip_picture", pat)
    c = TR.FitConfig.from_dict({**EYE, **NEW, "own": 2})

    def scenes():
        d = TR.Scenes(looking[0], looking[1], "cpu", pictures="there", stored=False, levels=str(tmp_path / "lev.npz"), cams=True)
        d.own = TR.Own(str(tmp_path / "own" / "own_t.npz"), "cpu")
        return d
    return c, scenes, looking, pat


def test_pictures_reach_their_scene_whichever_cameras_they_are_cut_into(both):
    c, scenes, looking_, pat = both  # noqa: F841
    d = scenes()
    m, _, _ = TR.build(c, "cpu", basis=looking_[3])
    vit = looking_[2]
    k, im, at = TR.Steps(d, c)[3]
    rows = TR.order(d.n, c, 3 // (d.n // c.batch))[(3 % (d.n // c.batch)) * c.batch:][:c.batch]
    r2 = d.own.rows(3, c.own, c.seed)
    assert (at[:, 1] == 1).sum() == c.batch + c.own and (at[:c.batch + c.own, 1] == 1).all()
    for x, (s, f) in zip(im, at.tolist()):
        if s >= c.batch:
            assert torch.equal(x, pat("c", int(d.own.where[r2[s - c.batch], f])))
    cols = d.choose(rows, c.k_top, c.k_rand, torch.Generator().manual_seed(0))
    got = []
    for lay in (TR.FULL, ((0, 32, 0, 26), (32, 32, 0, 26))):
        b = d.batch(rows, cols)
        b["own"] = d.own.batch(r2)
        b = TR.see(m, vit, b, im, at, lay)
        got.append(b)
        for q in (b, b["own"]):
            assert len(q["cams"]["scene"]) == len(lay) * int(q["has"][:, :2].sum()) and q["cells"][:, :2].abs().sum() == 0 and (q["cells"][:, 2:].flatten(2).abs().sum(-1) > 0).equal(q["has"][:, 2:])
    a, b = got
    for x, y in ((a, b), (a["own"], b["own"])):
        i, j = x["cams"], y["cams"]
        for s in range(len(x["ego"])):
            for f in range(2):
                w, v = (i["scene"] == s) & (i["frame"] == f), (j["scene"] == s) & (j["frame"] == f)
                if w.any():
                    assert torch.allclose(i["cells"][w][0], torch.cat([q[:, :, 16:48] for q in j["cells"][v]], -1), atol=1e-5)
    assert set(b["lat"].tolist()) <= {0, 1, 2} and torch.equal(b["own"]["far_xy"], d.own.lev["far_xy"][torch.as_tensor(r2)])


def test_a_restart_goes_on_with_both_sets_as_if_nothing_happened(both, tmp_path):
    c, scenes, looking_, _ = both
    end = []
    for split in (False, True):
        d = scenes()
        m, opt, ema = TR.build(c, "cpu", basis=looking_[3])
        for s in range(2):
            if split and s == 1:
                TR.save(str(tmp_path / "c.pt"), m, opt, ema, c, s, d.rec)
                k = torch.load(tmp_path / "c.pt", weights_only=False)
                m, opt, ema = TR.build(dataclasses.replace(c, seed=7), "cpu", basis=looking_[3])
                m.load_state_dict(k["model"])
                opt.load_state_dict(k["opt"])
                ema, d = k["ema"], scenes()
            lo = TR.train_step(m, opt, ema, d, c, s)
            assert all(math.isfinite(float(v)) for v in lo.values()) and {"own_far", "own_occ_T", "own_see_S", "own_lat", "far", "lon"} <= set(lo)
        end.append(m.state_dict())
    assert all(torch.equal(end[0][n], end[1][n]) for n in end[0])


def test_the_reader_rebuilds_it_and_reads_stored_numbers_as_one_camera(both, tmp_path):
    c, scenes, looking_, _ = both
    m, opt, ema = TR.build(c, "cpu", basis=looking_[3])
    TR.train_step(m, opt, ema, scenes(), c, 0)
    TR.save(str(tmp_path / "f.pt"), m, None, ema, c, 1, {})
    r, k = TR.load_model(str(tmp_path / "f.pt"), "cpu")
    assert r.built_levers() == m.built_levers() and k["fit"] == dataclasses.asdict(c)
    o = TR.infer(r, TR.Scenes(looking_[0], looking_[1], "cpu", cams=True), precision="fp32", batch=4)
    assert o["score"].shape == (9, 149) and np.isfinite(o["score"][:, :100]).all() and o["say_far_xy"].shape == (9, 4, 2) and o["say_lat"].shape == (9, 5) and o["leave"].shape == (9, 149) and o["goals"].shape == (9, 3, 4)


def test_a_run_goes_on_from_a_parent_without_the_new_parts(both, tmp_path):
    c, scenes, looking_, _ = both
    old = TR.FitConfig.from_dict(EYE)
    m, opt, ema = TR.build(old, "cpu", basis=looking_[3])
    TR.save(str(tmp_path / "old.pt"), m, None, ema, dataclasses.replace(old), 1, {})
    c2 = dataclasses.replace(c, start=TR.sha16(str(tmp_path / "old.pt")))
    n, _, e2 = TR.build(c2, "cpu", str(tmp_path / "old.pt"), looking_[3])
    assert all(torch.equal(n.state_dict()[k], v) for k, v in ema.items() if not k.startswith("eyes.")) and {k.split(".")[0] for k in set(n.state_dict()) - set(ema)} == {"cams", "far", "man"}


def test_labels_of_other_scenes_or_another_order_are_refused(both, files, tmp_path):  # noqa: F811
    z = dict(np.load(tmp_path / "lev.npz"))
    np.savez(tmp_path / "x.npz", **{**z, "token": z["token"][::-1]})
    np.savez(tmp_path / "y.npz", **{**z, "lon_names": z["lon_names"][::-1]})
    for f in ("x.npz", "y.npz"):
        with pytest.raises(SystemExit):
            TR.level_labels([str(tmp_path / f)], [files[2]["token"]], 0, "cpu")
    q = TR.level_labels(["-", str(tmp_path / "lev.npz")], [np.array(["s1", "s2"]), files[2]["token"]], 0, "cpu")
    assert len(q["lat"]) == 11 and (q["lat"][:2] == -1).all() and not q["far_ok"][:2].any() and q["far_ok"][2:].all()
