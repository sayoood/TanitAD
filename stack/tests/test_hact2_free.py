"""Plans of HAct 2's own making (card H-HACT2-25): how they are made, labelled and joined, what the trainer does with them, and what the launch gate sees. CPU only, small widths."""
import argparse
import dataclasses
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from test_hact2 import ARGS, EYE, TR, files, looking  # noqa: F401  (first: it puts the scripts on the path)
import hact2_free as F
import hact2_gate as G
from tanitad.models import hact as H1

T8 = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6])


def first_fan(g, v0):
    """The plan maker of the cards H-HACT2-16 to -20 as it was written then (``thor/goalplans.py`` with the paces of ``free_d.py``), the reference."""
    def way(g, v0, bend):
        t = np.array([0.0, 2, 4, 6]); p = np.concatenate([[[0.0, 0.0]], g[:, :2] * [1, bend]]); m = np.empty((4, 2)); m[0] = [v0, 0]  # noqa: E702, F841
        for i in (1, 2): m[i] = (p[i + 1] - p[i - 1]) / 4  # noqa: E701
        m[3] = (p[3] - p[2]) / 2; u = np.arange(0, 6.001, 0.1); k = np.minimum((u // 2).astype(int), 2); s = (u - 2 * k)[:, None] / 2  # noqa: E702
        return (2 * s**3 - 3 * s**2 + 1) * p[k] + (s**3 - 2 * s**2 + s) * 2 * m[k] + (-2 * s**3 + 3 * s**2) * p[k + 1] + (s**3 - s**2) * 2 * m[k + 1]
    out = []
    for bend in (1.0, 0.85, 1.15):
        q = way(g, v0, bend); d = np.linalg.norm(np.diff(q, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(d)]) + np.arange(len(q)) * 1e-6; e = q[-1] - q[-6]; e = e / np.linalg.norm(e) if np.linalg.norm(e) > 0.3 else np.array([1.0, 0.0])  # noqa: E702
        st = np.gradient(q, axis=0); st = np.where(np.linalg.norm(st, axis=1, keepdims=True) > 0.02, st, e); nrm = np.stack([-st[:, 1], st[:, 0]], 1) / np.linalg.norm(st, axis=1, keepdims=True)  # noqa: E702
        sT = np.interp(T8, np.arange(0, 6.001, 0.1), s)
        for a in (0.0, 0.3, 0.6, 1.0, 1.5, 2.0, -0.3, -0.7, -1.3, -2.5):
            w = np.maximum.accumulate(np.maximum(sT + 0.5 * a * T8**2, 0)); c = np.stack([np.interp(w, s, q[:, i]) + np.maximum(w - s[-1], 0) * e[i] for i in (0, 1)], -1); n_ = np.stack([np.interp(w, s, nrm[:, i]) for i in (0, 1)], -1)  # noqa: E702
            for o in (0.0, 0.6, -0.6, 1.2, -1.2): r = np.clip(w / 25.0, 0, 1); out.append(c + n_ * (o * r * r * (3 - 2 * r))[:, None])  # noqa: E701, E702
    return np.asarray(out[:149], np.float32)


def shapes(tmp_path, n=7):
    rg = np.random.default_rng(5)
    np.savez(tmp_path / "shapes.npz", Y_E=np.zeros(3), **{f"E{q}": (rg.uniform(0, 3, (149, 1, 2)) * T8[:, None] * [1 + q, 0.1]).astype(np.float32) for q in range(n)})
    return str(tmp_path / "shapes.npz")


def test_the_plans_are_those_the_navtest_forms_were_read_with(tmp_path):
    """Red with: another pace, bend, place across or knot time."""
    rg = np.random.default_rng(0)
    for i in range(12):
        v0 = float(rg.uniform(0, 14)) * (i > 1)
        g = np.cumsum(rg.normal([2 * v0, 0], [2, 1], (3, 2)), 0) * (i != 1)      # the second car stands and stays
        assert np.array_equal(F.through_goals(g, v0), first_fan(g, v0))
    s = F.shapes_of(shapes(tmp_path))
    assert len(s) == 7 and np.array_equal(F.all_plans(g, 5.9, s)[149:], s[2]) and np.array_equal(F.all_plans(g, 40.0, s)[149:], s[6]) and F.all_plans(g, 0.0, s).shape == (298, 8, 2)
    np.savez(tmp_path / "gap.npz", E0=np.zeros(1), E2=np.zeros(1))
    with pytest.raises(SystemExit, match="ZZREFUSE_shapes"):
        F.shapes_of(str(tmp_path / "gap.npz"))


def test_the_best_stay_and_the_others_are_drawn_by_the_scenes_name():
    s = np.random.default_rng(1).normal(size=298)
    a, b = F.kept("one", s), F.kept("two", s)
    assert len(set(a.tolist())) == F.KEEP == 149 and np.array_equal(a[:32], np.argsort(-s)[:32]) and np.array_equal(a, F.kept("one", s)) and set(a[32:].tolist()) != set(b[32:].tolist())


def test_goals_are_pushed_away_from_the_human_by_the_factor():
    """Red with: a push towards the human, ahead and across exchanged, or a place that was never recorded used."""
    g, h, ok = np.array([[[10.0, 1], [20, 2], [30, 3]]] * 2), np.array([[[8.0, 0], [18, 0], [28, 0]]] * 2), np.array([[True] * 3, [True, False, True]])
    q = F.pushed(g, h, ok, (1, 2, 3, 1, 1.5, 2))
    assert np.allclose(q[0], [[10, 1], [22, 3], [34, 6]]) and np.allclose(q[1], [[10, 1], [20, 2], [34, 6]])


def consistent(P, seed=0):
    """Labels that fit each other and the pack's reference driver (20 m), as NAVSIM's scorer would give them for made-up plans."""
    rg, n = np.random.default_rng(seed), len(P["token"])
    hit, off, near = (rg.random((n, 149)) < q for q in (0.2, 0.2, 0.3))
    tf = np.full((n, 149, 4), 255, np.uint8)
    for i, w in enumerate((off, hit, near)):
        tf[..., i][w] = rg.integers(0, 40, int(w.sum()))
    prog, m = rg.uniform(0, 30, (n, 149)).astype(np.float32), ~hit & ~off
    top = np.maximum(prog * m, P["ref"][:, None])
    t = np.stack([~hit, ~off, ~near, rg.random((n, 149)) < 0.8, np.where(top > 5, prog * m / top, m)], -1).astype(np.float32)
    x = rg.uniform(2, 10, (n, 149, 1)) * T8
    key = rg.normal(size=(n, 149)).astype(np.float32)
    o = np.argsort(-key, 1)
    key = np.take_along_axis(key, np.concatenate([o[:, :32], np.sort(o[:, 32:], 1)], 1), 1)
    return dict(token=P["token"], fan=np.stack([x, 0.01 * x**2 * rg.normal(size=(n, 149, 1))], -1).astype(np.float32), key=key, which=np.tile(np.arange(149, dtype=np.int16), (n, 1)), goals=np.zeros((n, 3, 2), np.float32), made_by=np.array("x"),
                terms=t, t_fail=tf, ddc=rg.choice([0, 0.5, 1], (n, 149)).astype(np.float32), prog=prog, ref=P["ref"].copy(), off_cmd=rg.integers(0, 2, (n, 149)).astype(np.uint8))


@pytest.fixture()
def free(files, tmp_path):  # noqa: F811
    f = consistent(files[2])
    np.savez(tmp_path / "free.npz", **f)
    return str(tmp_path / "free.npz"), f


def test_labels_that_do_not_belong_together_are_refused(files, free):  # noqa: F811
    """Red with: any of the checks of ``refusals`` left out."""
    P, f = files[2], free[1]
    assert F.refusals(P, f) == []
    r = np.roll(np.arange(9), 1)
    bad = lambda **k: " ".join(F.refusals(P, {**f, **k}))
    assert "other scenes" in bad(token=f["token"][r]) and "another distance" in bad(ref=f["ref"] + np.float32(0.5)) and "failure times" in bad(terms=np.roll(f["terms"], 1, 1)) and "progress" in bad(prog=np.roll(f["prog"], 1, 1))
    w, k, x = f["which"].copy(), f["key"].copy(), f["fan"].copy()
    w[3, 5], k[2, 100], x[1, 1, 1, 1] = w[3, 6], 9.0, np.nan
    assert "twice" in bad(which=w) and "likes best" in bad(key=k) and "missing" in bad(fan=x)


def test_the_trainer_puts_them_behind_the_planners_plans(files, free):  # noqa: F811
    """Red with: labels of another plan, a planner's ranking for them, the planner's own draw changed, or the first third not the best."""
    d, plain = TR.Scenes(files[0], files[1], "cpu", free=free[0]), TR.Scenes(files[0], files[1], "cpu")
    rows, f = torch.tensor([4, 0, 7]), free[1]
    g, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    cols, own = d.choose(rows, 3, 3, g), d.choose_free(rows, 6, g)
    assert torch.equal(cols, plain.choose(rows, 3, 3, g2))
    b, a = d.batch(rows, cols, free=own), plain.batch(rows, cols)
    plans = ("cand", "base", "off_cmd", "pdms", "ddc", "t_fail", "prog", "com", "cand_ok", "terms")
    assert list(a) == list(plain.batch(rows, cols)) and set(a) == set(b) and all(torch.equal(b[k][:, :6] if k in plans else b[k], a[k]) for k in a) and all(b[k].shape[1] == 12 and b[k].dtype == a[k].dtype for k in plans)
    best = torch.from_numpy(f["key"])[rows].argsort(-1, descending=True)[:, :2]
    assert torch.equal(own[:, :2], best) and (own.sort(-1).values.diff(dim=-1) > 0).all() and own.max() > 31
    i, j = rows[:, None].numpy(), own.numpy()
    t = f["terms"][i, j]
    assert np.allclose(b["terms"][:, 6:], t) and np.allclose(b["pdms"][:, 6:], t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12, atol=1e-6) and np.array_equal(b["t_fail"][:, 6:], f["t_fail"][i, j]) and np.array_equal(b["com"][:, 6:], t[..., 3])
    assert np.allclose(b["prog"][:, 6:], f["prog"][i, j]) and np.allclose(b["ddc"][:, 6:], f["ddc"][i, j]) and np.array_equal(b["off_cmd"][:, 6:], f["off_cmd"][i, j]) and (b["base"][:, 6:] == 0).all() and (b["cand_ok"][:, 6:] == 1).all()
    assert torch.allclose(b["cand"][:, 6:], H1.resample_knots(torch.from_numpy(f["fan"][i, j])), atol=1e-5)


def test_plans_of_other_scenes_or_another_reference_are_refused(files, free, tmp_path):  # noqa: F811
    f = free[1]
    for name, k in (("other", dict(token=f["token"][::-1])), ("ref", dict(ref=f["ref"] + 1))):
        np.savez(tmp_path / f"{name}.npz", **{**f, **k})
        with pytest.raises(SystemExit, match="ZZREFUSE_free"):
            TR.Scenes(files[0], files[1], "cpu", free=str(tmp_path / f"{name}.npz"))
    with pytest.raises(SystemExit, match="one file of free plans per pack"):
        TR.Scenes(files[0], files[1], "cpu", free=f"{free[0]},{free[0]}")
    assert TR.Scenes(files[0], files[1], "cpu", limit=4, free=free[0]).free["key"].shape == (4, 149)


def cfg(**k):
    return TR.FitConfig.from_dict({**ARGS, "say": "factors", "k_free": 6, **k})


def argv_of(c, files, tmp_path, free="none", **more):  # noqa: F811
    p = {"packs": files[0], "cells": files[1], "out": str(tmp_path / "o"), "yield-file": str(tmp_path / "Y"), "start-file": "none", "weights": "none", "soft-file": "none", "levels": "none", "own-pack": "none", "around-files": "none", "free-plans": free, **more}
    return TR.parser().parse_args([q for k, x in {**p, **{f.name.replace("_", "-"): str(getattr(c, f.name)) for f in dataclasses.fields(TR.FitConfig)}, "device": "cpu"}.items() for q in ("--" + k, x)])


def test_a_run_needs_the_file_and_the_number_together(files, free, tmp_path):  # noqa: F811
    """Red with: a run that declares such plans and has none, or has them and does not learn from them."""
    for c, f in ((cfg(), "none"), (cfg(k_free=0), free[0]), (cfg(k_free=2), free[0])):
        a = argv_of(c, files, tmp_path, f)
        a.probe_steps = 1
        with pytest.raises(SystemExit, match="ZZREFUSE_free"):
            TR.run(a)
    a = argv_of(cfg(), files, tmp_path, free[0])
    a.probe_steps, seen = 2, []
    assert TR.run(a, lambda m, lo, s: seen.append(lo["out"]["score"].shape[1]))["step"] == 2 and seen == [ARGS["k_top"] + ARGS["k_rand"] + 6] * 2


def test_a_restart_goes_on_as_if_nothing_happened(files, free, tmp_path):  # noqa: F811
    c, end = cfg(), []
    d = TR.Scenes(files[0], files[1], "cpu", free=free[0])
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
        end.append({n: v.clone() for n, v in m.state_dict().items()})
    assert all(torch.equal(end[0][n], end[1][n]) for n in end[0])


# ---------------------------------------------------------------------------------------------- the steps of the maker
@pytest.mark.skipif(os.name == "nt", reason="the maker forks")
def test_the_maker_keeps_what_the_model_likes(files, tmp_path):  # noqa: F811
    """Red with: goals that depend on the plans, plans of another scene or speed, or keys without the price of doubt."""
    c = cfg(k_free=0)
    d = TR.Scenes(files[0], files[1], "cpu")
    m, _, ema = TR.build(c, "cpu")
    TR.save(str(tmp_path / "final.pt"), m, None, ema, c, 1, d.rec)
    assert F.main(["plans", "--run", str(tmp_path / "final.pt"), "--packs", files[0], "--cells", files[1], "--shapes", shapes(tmp_path), "--push", "1.5,1.5,1.5,2,2,2", "--out", str(tmp_path / "o"), "--device", "cpu", "--batch", "4", "--workers", "2"]) == 0
    z, (m, _) = np.load(tmp_path / "o" / "plans_0.npz"), TR.load_model(str(tmp_path / "final.pt"), "cpu")
    x, s = TR.score_inputs(d.batch(torch.arange(9), None, 2)), F.shapes_of(str(tmp_path / "shapes.npz"))
    with torch.inference_mode():
        o = m.score(**x)
        goals = torch.stack(o["goal"], 1)[..., :2].numpy()
        assert np.allclose(z["said"], goals, atol=1e-4) and np.allclose(z["goals"], F.pushed(goals, d.log_xy[:, [3, 7, 11]].numpy(), d.log_ok[:, [3, 7, 11]].numpy(), (1.5, 1.5, 1.5, 2, 2, 2)), atol=1e-3) and str(z["made_by"]) == TR.sha16(str(tmp_path / "final.pt"))
        full = np.stack([F.all_plans(g, 4.0, s) for g in z["goals"]])
        n = np.arange(9)[:, None]
        assert np.allclose(z["fan"], full[n, z["which"]], atol=1e-3)
        q = m.score(**{**x, "cand": H1.resample_knots(torch.from_numpy(full)), "base": torch.zeros(9, 298), "off_cmd": torch.zeros(9, 298)})
        key = (q["score"] - 4.5 * 1.2 * (1 - q["ok"][..., 0] * q["ok"][..., 1] * q["ok"][..., 2])).numpy()
    assert np.allclose(z["key"], key[n, z["which"]], atol=1e-3) and np.allclose(z["key"][:, 0], key.max(1), atol=1e-3)


def test_a_run_is_read_on_its_own_plans(looking, files, tmp_path):  # noqa: F811
    """Red with: another scene's plans, the planner's ranking left in, the price of the turn command left out, or rows out of order."""
    c = TR.FitConfig(**dict(EYE, say="factors"))
    d = TR.Scenes(looking[0], looking[1], "cpu", pictures="there", stored=False)
    m, _, ema = TR.build(c, "cpu", basis=looking[3])
    os.makedirs(tmp_path / "r")
    TR.save(str(tmp_path / "r" / "final.pt"), m, None, ema, c, 1, d.rec)
    assert F.main(["look", "--run", str(tmp_path / "r"), "--pack", looking[0], "--cells", looking[1], "--weights", "there", "--shapes", shapes(tmp_path), "--out", str(tmp_path / "l.npz"), "--device", "cpu", "--batch", "4", "--workers", "2", "--decoders", "0"]) == 0
    z, P = np.load(tmp_path / "l.npz"), files[2]
    assert np.array_equal(z["token"], P["token"]) and z["plans"].shape == (9, 298, 8, 2) and np.array_equal(np.isneginf(z["PL_score"]), ~np.isfinite(P["key"]))
    s = F.shapes_of(str(tmp_path / "shapes.npz"))
    assert all(np.allclose(z["plans"][i], F.all_plans(z["goals"][i], 4.0, s), atol=1e-4) for i in range(9)) and (z["F_off"][P["cmd"] == 1] == 0).all() and z["F_off"].any()
    st = TR.Scenes(looking[0], looking[1], "cpu")                           # the encoder learned nothing yet: the stored numbers say the same
    x = TR.score_inputs(st.batch(torch.arange(9), None, 2))
    m = TR.load_model(str(tmp_path / "r" / "final.pt"), "cpu")[0]
    with torch.inference_mode():
        for tag, y in (("PL", {"base": torch.zeros(9, 149)}), ("F", {"cand": H1.resample_knots(torch.from_numpy(z["plans"])), "base": torch.zeros(9, 298), "off_cmd": torch.from_numpy(z["F_off"]).float()})):
            o = m.score(**{**x, **y})
            w = np.isfinite(z[tag + "_score"])
            assert np.allclose(o["score"].numpy()[w], z[tag + "_score"][w], atol=0.05) and np.allclose(o["ok"].numpy(), z[tag + "_ok"], atol=0.02)


class Scorer:
    """Stands in for NAVSIM's scorer: every number says which scene and plan it is about."""
    _W = {"lru": {}, "conv": lambda k: k}

    def __init__(self, none=False):
        self.none, self._W = none, {"lru": {}, "conv": lambda k: k, "PT": self}

    def _job(self, kind, meta, fan):
        self._W["lru"][meta["path"]] = float(meta["path"])
        return {"labels": None if self.none else np.full((len(fan), 5), fan[:, 0, :1]), "reason": "why"}

    def extras(self, parts, plans):
        n = len(plans)
        return dict(t_dac=np.full(n, 1), t_nc=np.full(n, 2), t_ttc=np.full(n, 3), t_onc=np.arange(n), ddc2=np.arange(n) % 3, prog=plans[:, 0, 1], prog_ref=parts, mult_ref=0.5)


def test_a_scene_gets_its_own_labels(monkeypatch):
    monkeypatch.setitem(F._S, "RL", Scorer())
    i, t, tf, ddc, prog, ref = F._score((7, "12.0", np.random.default_rng(0).random((6, 8, 2))))
    assert i == 7 and t.shape == (6, 5) and tf[0].tolist() == [1, 2, 3, 0] and tf[2].tolist() == [1, 2, 3, 255] and ddc.tolist() == [0, 0.5, 1, 0, 0.5, 1] and ref == 6.0
    monkeypatch.setitem(F._S, "RL", Scorer(none=True))
    with pytest.raises(RuntimeError, match="no labels"):
        F._score((7, "12.0", np.zeros((6, 8, 2))))


def test_the_parts_come_back_in_the_packs_order(files, tmp_path):  # noqa: F811
    """Red with: rows left in the order of the drives, a part missing and nothing said, or labels that do not fit accepted."""
    P, o = {**files[2], "ref": np.arange(10, 19, dtype=np.float32)}, np.array([3, 1, 8, 0, 2, 7, 4, 6, 5])      # every scene has a reference distance of its own, as real ones do
    f = consistent(P)
    np.savez(tmp_path / "pack.npz", **P)
    np.savez(tmp_path / "plans.npz", **{k: f[k] for k in ("token", "fan", "key", "which", "goals", "made_by")})
    os.makedirs(tmp_path / "s")
    part = lambda name, r: np.savez(tmp_path / "s" / name, row=r, **{c: f[c][r] for c in F.COLS})

    def run():                                                               # a process of its own, as in real use: the join forks its workers, and a fork of a process whose torch threads already ran (the tests before this one) never comes back
        q = subprocess.run([sys.executable, F.__file__, "join", "--plans", str(tmp_path / "plans.npz"), "--pack", str(tmp_path / "pack.npz"), "--scores", str(tmp_path / "s"), "--out", str(tmp_path / "j.npz"), "--workers", "1"],
                           capture_output=True, text=True, encoding="utf-8", timeout=120)
        if q.returncode:
            raise SystemExit(q.stderr[-2000:])
        return 0
    part("part_000000.npz", o[:5])
    with pytest.raises(SystemExit, match="5 of 9"):
        run()
    part("part_000005.npz", o[5:])
    assert run() == 0
    z = np.load(tmp_path / "j.npz")
    assert all(np.array_equal(z[c], f[c]) for c in F.COLS) and z["off_cmd"].shape == (9, 149) and (z["off_cmd"][files[2]["cmd"] == 1] == 0).all()
    np.savez(tmp_path / "s" / "part_000005.npz", row=o[5:], **{c: f[c][o[5:][::-1]] for c in F.COLS})
    with pytest.raises(SystemExit, match="ZZREFUSE_free"):
        run()


# ---------------------------------------------------------------------------------------------- the launch gate
def argv(name="h2-Tp0", **change):
    e = {**{p: "x" for p in TR.PATHS}, **G.PROFILES[name]["expect"], "tap": "14", **change}
    return [q for k, v in e.items() for q in ("--" + k, v)]


def test_the_arm_is_the_adopted_recipe_and_one_addition():
    """Red with: any other value in the profile."""
    t, p = G.PROFILES["h2-Tf0"], G.PROFILES["h2-Tp0"]
    assert p["expect"] == {**t["expect"], "k-free": "48"} and t["expect"]["k-free"] == "0" and p["scenes"] == t["scenes"] and G.argv_refusals(p, argv(), "14") == []
    assert any("k-free" in w for w in G.argv_refusals(p, argv(**{"k-free": "24"}), "14")) and any("k-free" in w for w in G.argv_refusals(t, argv("h2-Tf0", **{"k-free": "48"}), "14"))


def test_the_gate_counts_them_off_a_real_step(files, free, monkeypatch):  # noqa: F811
    """Red with: the number read off the configuration, or labels, ranking, or the best third not looked at."""
    c, src = cfg(), ("none",) * 6 + (free[0],)
    run = lambda q: G.measure(q, files[0], files[1], "cpu", n=9, src=src)["k_free"]
    assert run(c) == 6 and run(dataclasses.replace(c, k_free=9)) == 9 and run(dataclasses.replace(c, k_free=0)) == 0
    old = TR.Scenes.batch

    def wrong(change):
        def batch(self, rows, cols=None, frames=6, free=None):
            b = old(self, rows, cols, frames, free)
            return change(b) if free is not None else b
        monkeypatch.setattr(TR.Scenes, "batch", batch)
        return str(run(c))
    late = lambda k, f: lambda b: {**b, k: torch.cat([b[k][:, :-6], f(b[k][:, -6:])], 1)}
    assert "other labels" in wrong(late("pdms", lambda v: v.roll(1, 1))) and "other labels" in wrong(late("t_fail", lambda v: v.roll(1, 0))) and "ranking" in wrong(late("base", lambda v: v + 1)) and "own list" in wrong(late("cand", lambda v: v + 1))
    assert wrong(lambda b: {k: v[:, :-6] if v.dim() > 1 and v.shape[1] == ARGS["k_top"] + ARGS["k_rand"] + 6 else v for k, v in b.items()}) == "0"
    monkeypatch.setattr(TR.Scenes, "batch", old)
    monkeypatch.setattr(TR.Scenes, "choose_free", lambda self, rows, k, g: torch.randperm(149, generator=g)[None, :k].expand(len(rows), k))
    assert "first third" in str(run(c))


def test_copies_in_the_list_are_no_plans_drawn_twice(files, free, tmp_path, monkeypatch):  # noqa: F811
    """The list holds exact copies (paces and places across that end in the same path). Red with: the number of different plans asked for, as it was, or a plan that stands twice in the loss but once in the list let through."""
    c, f = cfg(), {k: v.copy() for k, v in free[1].items()}
    for k in ("fan", "key", "terms", "t_fail", "ddc", "prog", "off_cmd"):
        f[k][:, 40:141] = f[k][:, 40:41]
    np.savez(tmp_path / "copies.npz", **f)
    run = lambda: G.measure(c, files[0], files[1], "cpu", n=9, src=("none",) * 6 + (str(tmp_path / "copies.npz"),))["k_free"]
    assert run() == 6
    for at, right in (([0, 1, 40, 41, 42, 145], True), ([0, 1, 143, 145, 145, 146], False)):
        monkeypatch.setattr(TR.Scenes, "choose_free", lambda self, rows, k, g, at=at: torch.tensor(at)[None].expand(len(rows), k))
        assert run() == 6 if right else "plans twice" in str(run())


def test_the_number_has_its_planted_fault(files, free, monkeypatch):  # noqa: F811
    c, built = cfg(), []

    def measure(q, *r, **k):
        built.append(q.k_free)
        return {**dataclasses.asdict(q), "_model": dict(G.MODEL), "_steps": list(G.CLOCKS["ROLL"])}
    monkeypatch.setattr(G, "measure", measure)
    ev, bad = G.check_dvb(c, files[0], files[1], "cpu", ("none",) * 6 + (free[0],))
    assert ev["status"] == "PASS" and 24 in built and "k_free" not in " ".join(bad["missed"])      # some other levers have the planted value already in this small configuration
    monkeypatch.setattr(G, "measure", lambda q, *r, **k: {**measure(q), "k_free": 6})
    assert "k_free built as 24" in " ".join(G.check_dvb(c, files[0], files[1], "cpu")[1]["missed"])


def test_the_labels_are_scored_again_and_the_three_faults_seen(files, free, monkeypatch):  # noqa: F811
    """Red with: one of the planted faults not refused."""
    f = free[1]
    lab = {f["fan"][i].tobytes(): f["terms"][i] for i in range(9)}
    again = lambda P, i: np.stack([lab.get(P["fan"][j].tobytes(), np.full((149, 5), 9.0)) for j in i]).astype(np.float64)
    monkeypatch.setattr(G, "contact", lambda P: {"share": 1.0})
    assert G.check_free(free[0], files[0], again) == []
    for k, change in G.FREE_FAULTS.items():
        assert G.check_free(free[0], files[0], again, change=change, n=6), k
    assert "scoring" in " ".join(G.check_free(free[0], files[0], again, change=G.FREE_FAULTS["own plans: the plans of the next scene"]))
    monkeypatch.setattr(G, "contact", lambda P: {"share": 0.5})
    assert "road user" in " ".join(G.check_free(free[0], files[0], again)) and G.check_free(f"{free[0]},{free[0]}", files[0], again) == ["one file of free plans per pack"]


def test_the_pass_is_bound_to_the_plans(files, free, tmp_path):  # noqa: F811
    np.savez(tmp_path / "basis.npz", mu=np.zeros(2), v=np.zeros(2), sd=np.ones(2))
    a = argparse.Namespace(**dict(packs=files[0], cells=files[1], start_file="none", weights="none", soft_file="none", levels="none", own_pack="none", around_files="none", free_plans=free[0]))
    x = G.data_print(a)
    assert x["free0"]["sha256"] == G.L.sha256_file(free[0]) and "free0" not in G.data_print(argparse.Namespace(**{**vars(a), "free_plans": "none"})) and G.sources(a)[6] == free[0]


def test_a_model_restarts_in_the_gates_own_check(files, free):  # noqa: F811
    c, src = cfg(), ("none",) * 6 + (free[0],)
    np.savez(os.path.join(os.path.dirname(files[1]), "basis.npz"), mu=np.zeros(2), v=np.zeros(2), sd=np.ones(2))
    assert G.check_ckpt(c, files[0], files[1], src=src)["status"] == "PASS" and G.check_ckpt(c, files[0], files[1], True, src)["status"] == "FAIL"


def test_the_record_of_a_run_names_the_plans(files, free, tmp_path):  # noqa: F811
    a = argv_of(cfg(), files, tmp_path, free[0])
    a.probe_steps = 1
    TR.run(a)
    assert json.load(open(tmp_path / "o" / "config.json", encoding="utf-8"))["fit"]["k_free"] == 6
