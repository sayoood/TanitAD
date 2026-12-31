"""The joined HAct 2 goes on learning from its own final weights (card H-HACT2-29, arm Ug1): the launch check knows the arm, reads its seed, and plants its faults where they can be built. CPU only, small widths, made-up pictures; what they
cannot show (the size of the encoder's corrections) is read on the real weights by ``thor/real_eyes.py``. Each test names the fault that turns it red."""
import dataclasses

import numpy as np
import pytest
import torch

from test_hact2 import TR, files, looking  # noqa: F401  (first: it puts the scripts on the path)
from test_hact2_every import argv, cfg, lev, scenes_of
from test_hact2_free import free  # noqa: F401
from test_hact2p import both  # noqa: F401
from test_hact2x import ringed  # noqa: F401
import hact2_gate as G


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
    assert G.from_the_beginning("eye_rank", g, "none") == G.from_the_beginning("eye_rank", g, plain) == {} == G.from_the_beginning("lr", g, src[0]) == G.from_the_beginning("back", c, "none")


def test_the_pictures_are_looked_at_without_what_the_start_file_learned(looking, tmp_path, monkeypatch):  # noqa: F811
    """A run that goes on from one whose encoder has learned was refused by its own launch check (2026-12-31: likeness 0.914 to the stored numbers, 0.999 without what was learned). Red with: the learned encoder held against the stored
    numbers, pictures of another time let through, or a start that is not the start file's own."""
    import argparse
    import hact2_data as D2
    from test_hact2 import EYE
    c, P = TR.FitConfig(**EYE), dict(np.load(looking[0]))
    np.savez(looking[0], **{**P, "frames": np.array([[1 + s % 7 + q for q in D2.STEPS] for s in range(len(P["token"]))])})      # scene s stands at place 1 + s % 7 of its drive

    def drawn(*a, **k):
        d = TR.Scenes(looking[0], looking[1], "cpu", pictures="there")
        d.own = None
        return d
    monkeypatch.setattr(G, "scenes", drawn)
    d = drawn()
    index = {str(t): {"log": "log", "pos": 1 + s % 7} for s, t in enumerate(d.token)}
    args = argparse.Namespace(packs=looking[0], cells=looking[1], device="cpu", weights="there", start_file="none", soft_file="none", levels="none", own_pack="none", around_files="none", free_plans="none")
    assert G.learned_eyes("none") == {} and G.check_pictures(c, args, index) == []      # an encoder that begins as published: as before
    m = TR.build(c, "cpu", basis=looking[3])[0]
    with torch.no_grad():
        m.eyes.out += torch.randn(m.eyes.out.shape, generator=torch.Generator().manual_seed(1)) * m.eyes.out.std() * 0.6
        m.eyes.b += 0.05
    args.start_file = str(tmp_path / "learned.pt")
    TR.save(args.start_file, m, None, {k: v.clone() for k, v in m.state_dict().items()}, c, 3, d.rec)
    g = dataclasses.replace(c, start=TR.sha16(args.start_file), seed=1)
    assert set(G.learned_eyes(args.start_file)) == set(m.eyes.state_dict()) and G.check_pictures(g, args, index) == []
    assert any("another log or time" in w for w in G.check_pictures(g, args, index, True))
    assert G.check_pictures(g, args, index, foreign=True) == ["the encoder at its start is not the one the start file holds"]
    monkeypatch.setattr(G, "as_published", lambda eyes, basis: eyes)        # the check as it was
    assert any("does not give the stored numbers" in w for w in G.check_pictures(g, args, index))
