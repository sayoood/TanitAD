"""HAct 2, every level in a latent space of its own (``w_spread``): what is held against what, who learns from it, and what the terms against collapse see. CPU only, small widths."""
import dataclasses
import math

import pytest
import torch

from test_hact2 import ARGS, M, TR, batch, files, looking, model  # noqa: F401
from test_hact2p import both, labelled, own_of  # noqa: F401

OWN = dict(say="factors", w_spread=0.001)
TERMS = [f"{k}_{q}" for k in ("see", "spread", "keep") for q in "OTS"]


def test_every_new_part_learns_and_the_common_space_is_left():
    m, b = model(**OWN), batch(6)
    b["has"][0, 0] = False
    lo = m.loss(b)
    lo["total"].backward()
    dead = {n.split(".")[0] for n, p in m.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0}
    assert dead == {"see", "res", "w_cmd", "mix"} and all(torch.isfinite(v).all() for k, v in lo.items() if k != "out")
    assert all(p.grad.abs().sum() > 0 for k in ("space", "keep") for p in getattr(m, k).parameters())
    c = TR.FitConfig.from_dict({**ARGS, "say": "factors", "w_spread": 0.001})
    assert TR.dead_by_design("see.0.weight", c) and not TR.dead_by_design("space.0.weight", c) and not TR.dead_by_design("see.0.weight", TR.FitConfig.from_dict(ARGS))
    with pytest.raises(ValueError):
        model(future="copy", w_spread=0.001)


def parts(m, b):
    """What the levels' own spaces are taught on, off one batch: every argument of ``_own_spaces``."""
    kept, f = {}, m._own_spaces
    m._own_spaces = lambda *q: (kept.update(q=q), f(*q))[1]
    try:
        m.loss(b)
    finally:
        del m._own_spaces
    return list(kept["q"])


@pytest.mark.parametrize("lv", (0, 1, 2))
def test_both_sides_of_a_prediction_learn(lv):
    m, b = model(**OWN), batch(4)
    e, vis, has, fut, occ, q = parts(m, b)
    enc, cond = (m.enc, m.lift_t, m.lift_s), torch.cat([b["ego"], b["nav"]], -1)
    for side in ("the later picture's", "what was imagined"):
        m.zero_grad()
        f = [x.detach() for x in fut] if side[0] == "t" else m.imagine(m.states(e[:, :2].detach(), has[:, 0], cond), b["cells"][:, 1], cond)[0]
        m._own_spaces(e.detach(), vis, has, f, occ, q)[f"see_{'OTS'[lv]}"].backward()
        assert all(any(p.grad is not None and p.grad.abs().sum() > 0 for p in x.parameters()) for x in enc[:lv + 1]), side
        assert (sum(float(p.grad.abs().sum()) for p in m.wm[lv].parameters() if p.grad is not None) > 0) == (side[0] == "w"), side


def test_the_target_is_the_later_picture_and_nothing_else():
    m, b = model(**OWN), batch(4)
    e, vis, has, fut, occ, q = parts(m, b)
    got = []
    m.space[1].register_forward_hook(lambda mod, x, o: got.append(o.detach()))

    def target(e_, q_=q):
        got.clear()
        m._own_spaces(e_, vis, has, fut, occ, q_)
        return got[0]                                                        # the later pictures' side is asked first
    a = target(e)
    assert torch.equal(a, target(e, {**q, "ego": q["ego"] + 1, "nav": q["nav"].roll(1, 1)}))
    x = e.clone()
    x[:, :2] += 1.0                                                          # the pictures of inference
    assert torch.equal(a, target(x))
    x = e.clone()
    x[2, 4] += 1.0                                                           # the picture of 4 s of one scene
    s, j = has[:, 2:].nonzero(as_tuple=True)
    d = (target(x) - a).flatten(1).abs().sum(1) > 0
    assert d.tolist() == ((s == 2) & (j + 2 == 4)).tolist()


def test_each_picture_is_held_against_the_step_of_its_own_time():
    """Pictures and imagined maps that carry nothing but their time: the error is 0 for every level, and not when a level's clock is off."""
    m, b = model(**OWN), batch(4)
    e, vis, has, fut, occ, q = parts(m, b)
    e = e.new_tensor(M.FRAME_T)[None, :, None, None, None].expand_as(e).clone()
    m.states = lambda x, h, c, more=None: [x[:, 1], x[:, 1], torch.nn.functional.avg_pool2d(x[:, 1], 2)]
    own = [(torch.arange(f.shape[1]) + 1.0)[None, :, None, None, None] * M.CLOCK[lv] + 0 * f for lv, f in enumerate(fut)]
    base = m._own_spaces(e, vis, has, own, occ, q)
    assert all(float(base[f"see_{k}"]) < 1e-9 for k in "OTS")
    lo = m._own_spaces(e, vis, has, [f + 0.5 for f in own], occ, q)
    assert all(float(lo[f"see_{k}"]) > 1e-6 for k in "OTS")
    assert [M.T_BOX[i] for i in M.IN_BOX[1:]] == list(M.FRAME_T[1:])
    # road users at 4 s are told by the picture of 4 s: the strategic and the tactical level see a change there, the operative one (up to 2 s) does not; at 2.5 s there is no picture
    for i, hit in ((8, "TS"), (5, "")):
        z = occ.clone()
        z[:, i] = ~z[:, i]
        lo = m._own_spaces(e, vis, has, own, z, q)
        assert {k for k in "OTS" if float(lo[f"keep_{k}"]) != float(base[f"keep_{k}"])} == set(hit)


def test_a_space_that_only_knows_the_place_counts_as_collapsed():
    """What a place always shows is easy to foresee and worth nothing: such numbers are spread over the map and still do not pass the term against collapse, as little as one number everywhere does."""
    m, b = model(**OWN), batch(8)
    e, vis, has, fut, occ, q = parts(m, b)
    vis, n, g = torch.ones_like(vis), int(has[:, 2:].sum()), torch.Generator().manual_seed(0)
    for k in m.space:                                                        # numbers that are spread out going in are spread out coming out
        w = torch.nn.functional.normalize(torch.randn(k.weight.shape[:2], generator=g), dim=1)
        k.weight.data, k.bias.data = w[..., None, None], torch.zeros_like(k.bias)

    def spread(z):
        m.states = lambda x, h, c, more=None: [z[:len(x)], z[:len(x)], z[:len(x), :, ::2, ::2]]
        torch.manual_seed(1)
        lo = m._own_spaces(e, vis, has, fut, occ, q)
        return [float(lo[f"spread_{k}"].detach()) for k in "OTS"], [float(lo[f"m_spread_{k}"]) for k in "OTS"]
    place = torch.randn(1, 64, 40, 24, generator=g).expand(n, -1, -1, -1)
    (a, sa), (c, sc), (f, _) = spread(place), spread(torch.randn(n, 64, 40, 24, generator=g)), spread(place * 0)
    assert all(x > 10 * y for x, y in zip(a, c)) and all(abs(x - y) < 0.05 * y for x, y in zip(a, f)) and max(sa) < 1e-4 and 0.9 < min(sc) and max(sc) < 1.1


def test_the_parts_add_up_and_the_other_set_counts_by_its_scenes():
    m, b = model(**OWN, cams=0.5, w_far=0.1, w_man=0.1), labelled(batch(7))
    b["own"] = own_of(labelled(batch(5, seed=4)))

    def at(spread, occ):
        m.cfg.w_spread, m.cfg.w_occ = spread, occ
        torch.manual_seed(0)
        return {k: float(v) for k, v in m.loss(b).items() if k != "out"}
    x, y, z = at(0.002, 0.0), at(0.02, 0.0), at(0.02, 0.5)
    assert all(k in x and "own_" + k in x for k in TERMS)
    want = 0.018 * sum(x[f"spread_{q}"] + 5 / 7 * x[f"own_spread_{q}"] for q in "OTS")
    assert abs(y["total"] - x["total"] - want) < 1e-3 * want
    occ = lambda p: sum(z[p + k] for k in ("occ_now", "occ_O", "occ_T", "keep_O", "keep_T", "keep_S"))
    want = 0.5 * (occ("") + 5 / 7 * occ("own_"))
    assert abs(z["total"] - y["total"] - want) < 1e-3 * want


def test_a_batch_without_later_pictures_teaches_nothing_here_and_names_the_same_terms():
    m, b = model(**OWN), batch(3)
    full = set(m.loss(b))
    b["has"][:, 2:] = False
    lo = m.loss(b)
    assert set(lo) == full and all(float(lo[k]) == 0 for k in TERMS) and torch.isfinite(lo["total"])
    b["has"][1, 2] = True                                                    # one picture, of 1 s: a single scene has no spread
    lo = m.loss(b)
    assert set(lo) == full and float(lo["see_T"]) > 0 and float(lo["see_S"]) == 0 and torch.isfinite(lo["total"])
    lo["total"].backward()


def test_what_the_car_reads_does_not_depend_on_it():
    a, b = model(say="factors").eval(), model(**OWN).eval()
    x = TR.score_inputs(batch())
    assert {n.split(".")[0] for n in set(a.state_dict()) ^ set(b.state_dict())} == {"space", "keep"}
    with torch.no_grad():
        assert torch.equal(a.score(**x)["score"], b.score(**x)["score"])


@pytest.mark.parametrize("which", ("plain", "joint"))
def test_a_restart_goes_on_as_if_nothing_happened(which, both, files, tmp_path):  # noqa: F811
    j, scenes, looking_, _ = both
    c = TR.FitConfig.from_dict({**ARGS, "say": "factors", "w_spread": 0.001}) if which == "plain" else dataclasses.replace(j, w_spread=0.001, say="factors")
    mk = (lambda: TR.Scenes(files[0], files[1], "cpu")) if which == "plain" else scenes
    base, end = None if which == "plain" else looking_[3], []
    for split in (False, True):
        d = mk()
        m, opt, ema = TR.build(c, "cpu", basis=base)
        for s in range(2):
            if split and s == 1:
                TR.save(str(tmp_path / "c.pt"), m, opt, ema, c, s, d.rec)
                k = torch.load(tmp_path / "c.pt", weights_only=False)
                m, opt, ema = TR.build(dataclasses.replace(c, seed=7), "cpu", basis=base)
                m.load_state_dict(k["model"])
                opt.load_state_dict(k["opt"])
                ema, d = k["ema"], mk()
            lo = TR.train_step(m, opt, ema, d, c, s)
            assert all(math.isfinite(float(v)) for v in lo.values()) and set(TERMS) <= set(lo)
        end.append(m.state_dict())
    assert all(torch.equal(end[0][n], end[1][n]) for n in end[0])
    TR.save(str(tmp_path / "f.pt"), m, None, ema, c, 2, {})
    r, k = TR.load_model(str(tmp_path / "f.pt"), "cpu")
    assert r.built_levers() == m.built_levers() and r.built_levers()["w_spread"] == 0.001 and hasattr(r, "space")


def test_a_run_goes_on_from_a_parent_that_shared_one_space(files, tmp_path):  # noqa: F811
    old = TR.FitConfig.from_dict({**ARGS, "say": "factors"})
    m, _, ema = TR.build(old, "cpu")
    TR.save(str(tmp_path / "old.pt"), m, None, ema, old, 1, {})
    c = dataclasses.replace(old, w_spread=0.001, start=TR.sha16(str(tmp_path / "old.pt")))
    n, _, _ = TR.build(c, "cpu", str(tmp_path / "old.pt"))
    assert all(torch.equal(n.state_dict()[k], v) for k, v in ema.items()) and {k.split(".")[0] for k in set(n.state_dict()) - set(ema)} == {"space", "keep"}
    assert not any(p.requires_grad for q, p in n.named_parameters() if q.startswith("see.")) and all(p.requires_grad for q, p in n.named_parameters() if q.startswith(("space.", "keep.")))
