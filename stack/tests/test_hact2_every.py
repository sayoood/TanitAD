"""HAct 2 with every part at once (card H-HACT2-28, arm Uf0): cameras all around, rows behind, hidden motion, the levels' goals to 30 s and named manoeuvres, a latent space of its own per level, and plans of its own making. Each part has its own tests;
these ask whether they still do their work beside each other. CPU only, small widths, made-up pictures. Each test names the fault that turns it red."""
import argparse
import dataclasses
import math
import os

import numpy as np
import pytest
import torch

from test_hact2 import ARGS, EYE, TR, files, looking  # noqa: F401  (first: it puts the scripts on the path)
from test_hact2_free import free, shapes  # noqa: F401
from test_hact2p import both  # noqa: F401
from test_hact2x import ALL, BASIS, PARENT, ringed, step_of  # noqa: F401
import hact2_free as F
import hact2_gate as G

SPACES = {f"{k}_{q}" for k in ("spread", "keep") for q in "OTS"}


def cfg(**k):
    return TR.FitConfig.from_dict({**EYE, **ALL, "say": "factors", "w_spread": 0.002, "k_free": 6, **k})


def lev(tmp_path):
    return str(tmp_path / "lev.npz")


def scenes_of(looking, free, tmp_path, **k):  # noqa: F811
    return TR.Scenes(looking[0], looking[1], "cpu", pictures="there", stored=False, cams=True, levels=lev(tmp_path), free=free[0], **{"around": "lists", "back": 20, **k})


def argv(name="h2-Uf0", **change):
    e = {**{p: "x" for p in TR.PATHS}, **G.PROFILES[name]["expect"], "tap": "14", **change}
    return [q for k, v in e.items() for q in ("--" + k, v)]


def test_the_arm_is_the_six_camera_arm_and_two_additions():
    """Red with: any other value in the profile, or an option of the arm the gate would let go."""
    for s in "01":
        for q in ("", "-short"):
            u, v = G.PROFILES[f"h2-Uf{s}{q}"], G.PROFILES[f"h2-Vf{s}{q}"]
            assert u["expect"] == {**v["expect"], "w-spread": G.SPREAD, "k-free": "48"} and v["expect"]["w-spread"] == "0.0" and v["expect"]["k-free"] == "0" and u["scenes"] == v["scenes"] and G.argv_refusals(u, argv(f"h2-Uf{s}{q}"), "14") == []
    t, u = G.PROFILES["h2-Tf0"]["expect"], G.PROFILES["h2-Uf0"]["expect"]
    assert {k for k in u if u[k] != t[k]} == {"around", "back", "hide", "cams", "w-far", "w-man", "w-spread", "k-free"}
    for k in ("around", "back", "hide", "cams", "w-far", "w-man", "w-spread", "k-free"):
        assert any(k in w for w in G.argv_refusals(G.PROFILES["h2-Uf0"], argv(**{k: "0"}), "14")), k
    a, b = (set(G.terms_of(TR.fit_config(TR.parser().parse_args(argv(n))))) for n in ("h2-Uf0", "h2-Vf0"))
    assert a - b == SPACES and b < a and {"far", "next", "light", "lat", "lon", "six"} <= b
    c = TR.model_config(TR.fit_config(TR.parser().parse_args(argv())))
    assert (c.back, c.w_spread, c.future) == (20, 0.002, "imagined")


def test_every_part_does_its_work_in_one_step(looking, ringed, both, free, tmp_path):  # noqa: F811
    """Red with: a part that falls silent beside another one: side pictures, own plans, a level's own space or its word, on steps that look around and on those that do not."""
    c = cfg()
    d = scenes_of(looking, free, tmp_path)
    m, opt, ema = TR.build(c, "cpu", basis=looking[3])
    keys = []
    for kind in ("six", "part", "today"):
        kept, loss, got = [], m.loss, []
        m.loss = lambda q: (kept.append(q), loss(q))[1]
        try:
            lo = TR.train_step(m, opt, ema, d, c, step_of(c, kind), lambda mm, q, s: got.append(q))
        finally:
            del m.loss
        b = kept[0]
        assert b["base"].shape[1] == c.k_top + c.k_rand + 6 and (b["base"][:, -6:] == 0).all() and "rear" in b and bool(b["cams"]["side"].any()) == (kind != "today"), kind
        assert all(math.isfinite(float(v)) for v in lo.values()) and set(G.terms_of(c)) <= set(got[0])
        assert all(float(got[0][k]) > 0 for k in (*SPACES, "see_O", "see_T", "see_S", "far", "goal_S", "haz", "idm")), {k: float(got[0][k]) for k in SPACES}
        keys.append(set(lo))
    assert keys[0] == keys[1] and (keys[0] ^ keys[2]) <= {k for k in keys[0] | keys[2] if k.startswith("m_")}


def test_a_restart_goes_on_as_if_nothing_happened(looking, ringed, both, free, tmp_path):  # noqa: F811
    c, end = cfg(), []
    assert len({TR.cameras(c, s)[0] for s in range(4)}) > 1
    for split in (False, True):
        d = scenes_of(looking, free, tmp_path)
        m, opt, ema = TR.build(c, "cpu", basis=looking[3])
        for s in range(4):
            if split and s == 2:
                TR.save(str(tmp_path / "c.pt"), m, opt, ema, c, s, d.rec)
                k = torch.load(tmp_path / "c.pt", weights_only=False)
                m, opt, ema = TR.build(dataclasses.replace(c, seed=7), "cpu", basis=looking[3])
                m.load_state_dict(k["model"])
                opt.load_state_dict(k["opt"])
                ema = k["ema"]
            TR.train_step(m, opt, ema, d, c, s)
        end.append({n: v.clone() for n, v in m.state_dict().items()})
    assert all(torch.equal(end[0][n], end[1][n]) for n in end[0])


def test_the_gate_measures_all_of_them_together(looking, ringed, both, free, tmp_path):  # noqa: F811
    """The gate's own measurement on made-up data. Red with: one option read wrongly because another one is on, or a planted fault that the others hide."""
    c = cfg()
    src = ("none", "there", "none", lev(tmp_path), "none", "lists", free[0])
    run = lambda q: G.measure(q, looking[0], looking[1], "cpu", n=12, src=src)
    got, names = run(c), ("around", "back", "hide", "cams", "w_far", "w_man", "w_spread", "k_free")
    assert [w for w in G.compare(c, got) if w.split(":")[0] in (*names, "future", "say")] == [], {k: got[k] for k in names}
    other = dict(w_spread=0.004, back=0, around=0.45, k_free=9)                # each fault for itself is planted by the gate, on the real data
    q = run(dataclasses.replace(c, **other))
    assert {w.split(":")[0] for w in G.compare(c, q)} & set(names) == set(other), {k: q[k] for k in names}
    # without the hidden motion nothing but the scenes varies between the small batches the weights are read from, and nine scenes make three different ones: 7 of 11 weights are determined (measured), so only the options are asked here
    q = run(dataclasses.replace(c, hide=0.0))
    assert [k for k in ("around", "back", "hide", "cams", "k_free") if any(w.startswith(k + ":") for w in G.compare(c, q))] == ["hide"], {k: q[k] for k in names}


def test_the_smoke_wants_a_gradient_for_every_part(looking, ringed, both, free, tmp_path):  # noqa: F811
    """Red with: a level's own space, its road-user reading, the rows behind or ``no_ego`` without a gradient and nothing said."""
    c = cfg(warmup=2)
    paths = {"packs": looking[0], "cells": looking[1], "out": str(tmp_path / "o"), "yield-file": str(tmp_path / "Y"), "start-file": "none", "weights": "there", "soft-file": "none", "levels": lev(tmp_path), "own-pack": "none", "around-files": "lists", "free-plans": free[0]}
    args = TR.parser().parse_args([q for k, x in {**paths, **{f.name.replace("_", "-"): str(getattr(c, f.name)) for f in dataclasses.fields(TR.FitConfig)}, "device": "cpu"}.items() for q in ("--" + k, x)])
    a = argparse.Namespace(args=args, out=str(tmp_path), prof={"scenes": (0, 100), "max_hours": 1e9})
    ev = G.live(a, TR.fit_config(args), 6)[0]
    assert ev["reasons"] == [] or not any("reaches" in w or "not finite" in w or "absent" in w or "undeclared" in w for w in ev["reasons"]), ev["reasons"]
    assert SPACES <= set(ev["details"]["terms_first_last"])
    red = {k: " | ".join(G.live(a, TR.fit_config(args), s, k)[0]["reasons"]) for k, s in (("term", 2), ("dead", 3), ("blind", 3), ("newdead", 3), ("norear", 2))}
    assert "term haz" in red["term"] and "idm" in red["dead"] and "reaches eyes." in red["blind"] and "ZZREFUSE_rear" in red["norear"]
    assert all(w in red["newdead"] for w in ("reaches pos (the rows behind)", "reaches pos_s (the rows behind)", "reaches no_ego"))


def test_a_model_with_every_part_restarts_in_the_gates_own_check(looking, ringed, both, free, tmp_path):  # noqa: F811
    c, src = cfg(), ("none", "there", "none", lev(tmp_path), "none", "lists", free[0])
    a, b = (G.check_ckpt(c, looking[0], looking[1], forget, src) for forget in (False, True))
    assert a["status"] == "PASS" and b["status"] == "FAIL", (a["reasons"], b["reasons"])


def test_the_joined_run_goes_on_with_nothing_changed_but_its_start():
    """Red with: any other value in the profile, the old start let through, or the wrong scenes."""
    for s in "01":
        for q, of in (("", "Nu"), ("-known", "Uf")):
            g, u = G.PROFILES[f"h2-Ug{s}{q}"], G.PROFILES[f"h2-{of}{s}"]
            assert {k for k in u["expect"] if g["expect"][k] != u["expect"][k]} == {"start"} and g["expect"]["start"] == G.START_UG != G.START and g["scenes"] == u["scenes"]
            assert G.argv_refusals(g, argv(f"h2-Ug{s}{q}"), "14") == [] and any("start" in w for w in G.argv_refusals(g, argv(f"h2-{of}{s}"), "14"))
    assert G.PROFILES["h2-Ug0"]["scenes"][0] <= 146112 <= G.PROFILES["h2-Ug0"]["scenes"][1] and G.PROFILES["h2-Ug0-known"]["scenes"][0] <= 82977 <= G.PROFILES["h2-Ug0-known"]["scenes"][1] < 146112


def test_a_run_goes_on_from_one_that_has_every_part(looking, ringed, both, free, tmp_path):  # noqa: F811
    """Red with: a weight of the parent lost, the seed not read when every weight comes from the file, or a fault planted on weights that cannot take it. The size of the encoder's corrections is not read here: the stand-in's blocks are
    never called as a whole, so the gate reads 0 of them on made-up pictures whatever is built."""
    c, src = cfg(), ["none", "there", "none", lev(tmp_path), "none", "lists", free[0]]
    d = scenes_of(looking, free, tmp_path)
    m, opt, ema = TR.build(c, "cpu", basis=looking[3])
    for s in range(3):
        TR.train_step(m, opt, ema, d, c, s)
    src[0] = str(tmp_path / "parent.pt")
    TR.save(src[0], m, None, ema, c, 3, d.rec)
    g = dataclasses.replace(c, start=TR.sha16(src[0]), seed=1)
    n = TR.build(g, "cpu", src[0], looking[3])[0].state_dict()
    assert set(n) == set(ema) and all(torch.equal(n[k], v) for k, v in ema.items())
    run = lambda q: G.measure(q, looking[0], looking[1], "cpu", n=12, src=tuple(src))
    got = run(g)
    assert (got["start"], got["seed"]) == (g.start, 1) and [w for w in G.compare(g, got) if w.split(":")[0] in ("start", "seed", "back", "hide", "w_spread", "k_free")] == []
    assert any(w.startswith("seed:") for w in G.compare(g, run(dataclasses.replace(g, seed=0)))) and any(w.startswith("start:") for w in G.compare(g, run(dataclasses.replace(g, start="none"))))
    for k, x in (("eye_rank", c.eye_rank + 1), ("eye_blocks", c.eye_blocks + 1), ("back", 0)):
        bad = dataclasses.replace(g, **{k: x})
        with pytest.raises((RuntimeError, SystemExit)):                    # on the parent's weights such a run cannot be built at all
            TR.build(bad, "cpu", src[0], looking[3])
        assert G.from_the_beginning(k, g, src[0]) == {"start": "none"}, k
        assert getattr(TR.build(dataclasses.replace(bad, start="none"), "cpu", "none", looking[3])[0].cfg, k) == x
    assert any(w.startswith("back:") for w in G.compare(g, run(dataclasses.replace(g, back=0, start="none"))))
    plain = str(tmp_path / "plain.pt")                                      # the parent of the arms before: no corrections of its own, so the fault stays on it
    TR.save(plain, m, None, {k: v for k, v in ema.items() if not k.startswith("eyes.")}, c, 3, d.rec)
    assert G.from_the_beginning("eye_rank", g, plain) == {} == G.from_the_beginning("lr", g, src[0]) == G.from_the_beginning("back", c, "none")


@pytest.mark.skipif(not os.path.exists(PARENT) or not os.path.exists(BASIS), reason="the parent's weights are not on this machine")
def test_the_real_parent_loads_and_only_the_new_weights_are_drawn():
    e = {**{p: "x" for p in TR.PATHS}, **G.PROFILES["h2-Uf0"]["expect"], "tap": "14"}
    c = TR.fit_config(TR.parser().parse_args([q for k, v in e.items() for q in ("--" + k, v)]))
    a, b = (TR.build(dataclasses.replace(c, seed=s), "cpu", PARENT, BASIS)[0].state_dict() for s in (0, 1))
    drawn = {n.split(".")[0] for n in a if not torch.equal(a[n], b[n])}
    assert {"space", "keep"} <= drawn <= {"space", "keep", "eyes", "cams", "far", "man", "no_ego", "pos", "pos_s"}, drawn
    assert torch.equal(a["pos"][:, 20:], b["pos"][:, 20:]) and torch.equal(a["pos_s"][:, 10:], b["pos_s"][:, 10:])


def test_a_run_drives_alone_with_any_set_of_cameras(looking, ringed, both, free, files, tmp_path):  # noqa: F811
    """Its own plans, read with six cameras. Red with: the side pictures left out, given to other scenes, goals of another set of cameras than the plans, or a set this model cannot read let through."""
    c = cfg()
    d = scenes_of(looking, free, tmp_path)
    m, opt, ema = TR.build(c, "cpu", basis=looking[3])
    TR.train_step(m, opt, ema, d, c, step_of(c, "six"))
    os.makedirs(tmp_path / "r")
    TR.save(str(tmp_path / "r" / "final.pt"), m, None, ema, c, 1, d.rec)
    base = ["look", "--run", str(tmp_path / "r"), "--pack", looking[0], "--cells", looking[1], "--weights", "there", "--shapes", shapes(tmp_path), "--device", "cpu", "--batch", "4", "--workers", "2", "--decoders", "0"]
    out = {}
    for n, more in (("six", ["--cameras", "six", "--around-files", "lists"]), ("front3", ["--cameras", "front3", "--around-files", "lists"]), ("one", [])):
        assert F.main([*base, *more, "--out", str(tmp_path / f"{n}.npz")]) == 0
        out[n] = dict(np.load(tmp_path / f"{n}.npz"))
        assert str(out[n]["cameras"]) == n and np.array_equal(out[n]["token"], files[2]["token"]) and out[n]["plans"].shape == (9, 298, 8, 2)
    import hact2_read as RD
    assert RD.main(["look", *base[1:9], "--device", "cpu", "--workers", "0", "--batch", "4", "--cameras", "six,one", "--around-files", "lists", "--out", str(tmp_path / "rd.npz")]) == 0
    z = np.load(tmp_path / "rd.npz")
    for n in ("six", "one"):                                                 # the other reader sees the same goals with the same cameras
        assert np.allclose(z[f"{n}_goals"][..., :2], out[n]["goals"], atol=2e-3), n
    assert not np.allclose(out["six"]["goals"], out["one"]["goals"], atol=1e-3) and not np.allclose(out["six"]["goals"], out["front3"]["goals"], atol=1e-3)
    s = F.shapes_of(str(tmp_path / "shapes.npz"))
    assert all(np.allclose(out["six"]["plans"][i], F.all_plans(out["six"]["goals"][i], 4.0, s), atol=1e-4) for i in range(9))
    for bad in (["--cameras", "six"], ["--around-files", "lists"], ["--cameras", "seven", "--around-files", "lists"]):
        with pytest.raises(SystemExit, match="ZZREFUSE_look"):
            F.main([*base, *bad, "--out", str(tmp_path / "x.npz")])
    p = TR.FitConfig.from_dict({**EYE, "say": "factors"})
    q, _, e = TR.build(p, "cpu", basis=looking[3])
    TR.save(str(tmp_path / "r" / "final.pt"), q, None, e, p, 1, d.rec)
    for bad in (["--cameras", "six", "--around-files", "lists"], ["--cameras", "two"]):      # a model of one camera
        with pytest.raises(SystemExit, match="ZZREFUSE_look"):
            F.main([*base, *bad, "--out", str(tmp_path / "x.npz")])
