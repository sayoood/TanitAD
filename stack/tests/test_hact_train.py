"""HAct trainer, reader, data and gate on a small synthetic pack (CPU)."""
import dataclasses
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "scripts"), os.path.dirname(HERE)]
import hact_data as D  # noqa: E402
import hact_gate as G  # noqa: E402
import hact_read as R  # noqa: E402
import hact_train as T  # noqa: E402
from tanitad.models import hact as H  # noqa: E402

N, M = 24, 30


def fit(**k):
    d = dict(future="imagined", w_fut=1.0, w_lead=0.3, base_drop=0.5, shuffle_scores=0, seed=0, passes=2, batch=4, k_top=3, k_rand=3, lr=2e-4, wd=0.01, warmup=2, clip=1.0, ema=0.999,
             precision="fp32", grid="4x10", path="off", w_reg=1.0)
    return T.FitConfig.from_dict({**d, **k})


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    return make_pack(tmp_path_factory.mktemp("hact"))


@pytest.fixture(scope="module")
def fine(tmp_path_factory):
    return make_pack(tmp_path_factory.mktemp("hactv"), grid="8x20")


@pytest.fixture(scope="module")
def along(tmp_path_factory):
    return make_pack(tmp_path_factory.mktemp("hactp"), path=True)


RIG = [0, 0, 1, -1, 0, 0, 0, -1, 0, 1.65, 0, 1.52]                         # a level camera that looks straight ahead: columns right = -y, down = -z, ahead = +x; 1.65 m ahead, 1.52 m up


def make_pack(d, N=N, M=M, grid="4x10", path=False):
    """Scenes of one log, 0.5 s apart; the car drives 5 m/s straight on; the lead drives 4 m/s, 20 m ahead; 9 of 149 plans are dropped by the planner."""
    g = np.random.default_rng(0)
    kn = np.array(H.KNOT_T)
    fan = np.zeros((N, 149, 8, 2), np.float32)
    fan[..., 0] = g.uniform(0, 12, (N, 149, 1)) * kn
    fan[..., 1] = g.uniform(-0.3, 0.3, (N, 149, 1)) * kn
    key = g.normal(size=(N, 149))
    key[:, 140:] = -np.inf
    terms = g.uniform(size=(N, 149, 5)).astype(np.float32)
    t = np.arange(1, 17) * 0.5
    log_xy = np.stack([np.tile(5 * t, (N, 1)), np.zeros((N, 16))], -1).astype(np.float32)
    human = np.concatenate([log_xy[:, :8], np.zeros((N, 8, 1), np.float32)], -1)
    x0 = 20 + np.arange(N, dtype=np.float32) * 0.1
    lead = np.zeros((N, 7, 2), np.float32)
    lead[..., 0] = x0[:, None] + 4 * np.arange(7)
    lead_ok = np.ones((N, 7), bool)
    lead_ok[:, 6] = False
    lead[:, 6] = 0
    boxes = np.full((N, 48, 9, 2), np.nan, np.float32)
    boxes[:, 0, :, 0], boxes[:, 0, :, 1] = x0[:, None] + 4 * np.arange(9) * 0.5, 0
    fr = np.arange(N)[:, None] + np.arange(18)
    fr[fr >= M] = -1
    fr[5::6, 0] = -1                                                        # some scenes have no previous frame
    t0 = 1_600_000_000_000_000
    p = str(d / "pack_train.npz")
    np.savez(p, token=np.array([f"t{i:03d}" for i in range(N)]), log=np.array(["2021.01.01.00.00.00_veh-1_0_1"] * N), fan=fan, key=key, pick=key.argmax(1), terms=terms, log_xy=log_xy,
             log_yaw=np.zeros((N, 16), np.float32), log_ok=np.ones((N, 16), bool), human=human, v0=np.full(N, 5, np.float32), a0=np.zeros(N, np.float32), yr=np.zeros(N, np.float32),
             cmd=np.ones(N, np.int8), lead=lead, lead_ok=lead_ok, lead_length=np.full(N, 4.5, np.float32), lead_grid=boxes, lead_len=np.full((N, 48), 4.5, np.float32), lead_n=np.ones(N, np.int16),
             lead_truncated=np.zeros(N, bool), row=np.arange(N), t_us=t0 + np.arange(N) * 500_000, frames=fr)
    r, c = T.grid_of(grid)
    np.save(d / "feats.npy", g.normal(size=(M, r * c, 1024)).astype(np.float16))
    pf = "none"
    if path:                                                                # patches with 40 hidden directions, their cells, their reduction to 96 numbers, a camera per frame; two drives
        y = torch.from_numpy((g.normal(size=(M, 1664, 40)) @ g.normal(size=(40, 1024))).astype(np.float32)) + 0.5 * torch.randn(M, 1664, 1024)
        mu, v, sd, _ = D.basis_of(y[:4].flatten(0, 1), 96)
        np.save(d / "feats.npy", D.cells_of(y, (r, c)).numpy().astype(np.float16))
        np.savez(d / "basis.npz", mu=mu.numpy(), v=v.numpy(), sd=sd.numpy())
        np.save(d / "pfeats.npy", D.reduced(y, mu, v, sd).clamp(-50, 50).numpy().astype(np.float16))
        np.save(d / "rig.npy", np.tile(np.array(RIG, np.float32), (M, 1)))
        (d / "feats_state.json").write_text(json.dumps({"n": M, "done": M, "grid": grid, "patches": 96, "patch_grid": "26x64"}), encoding="utf-8")
        q = dict(np.load(p))
        q["log"] = np.array(["a_veh-1"] * (N // 2) + ["b_veh-2"] * (N - N // 2))
        np.savez(p, **q)
        pf = str(d / "pfeats.npy")
    if grid != "4x10":                                                      # files from before the record existed hold 4 x 10 and have none
        with open(d / "feats_state.json", "w", encoding="utf-8") as fh:
            json.dump({"n": M, "done": M, "grid": grid}, fh)
    np.save(d / "feats_ts.npy", t0 + (np.arange(M) - 1) * 500_000)
    return SimpleNamespace(p=p, f=str(d / "feats.npy"), pf=pf, ts=np.load(d / "feats_ts.npy"), z=dict(np.load(p)), d=str(d))


def argv(profile="hact-A0", pack="P", feats="F", out="O", pfeats="none"):
    e = G.PROFILES[profile]["expect"]
    a = ["--pack", pack, "--feats", feats, "--pfeats", pfeats, "--out", out, "--yield-file", "Y"]
    for k, v in e.items():
        a += ["--" + k, v]
    return a


# ------------------------------------------------------------------------------------------------ options and configuration
def test_no_option_has_a_default():
    full = argv()
    T.parser().parse_args(full)
    for i in range(0, len(full), 2):
        with pytest.raises(SystemExit):
            T.parser().parse_args(full[:i] + full[i + 2:])


def test_gate_refuses_every_departure_from_the_card():
    for name, prof in G.PROFILES.items():
        good = argv(name)
        assert G.argv_refusals(prof, good) == []
        for i in range(10, len(good), 2):
            assert any(good[i] in w for w in G.argv_refusals(prof, good[: i + 1] + ["7"] + good[i + 2:]))
        assert G.argv_refusals(prof, good + ["--probe-steps", "5"]) and G.argv_refusals(prof, good[:-2])


def test_card_arms_are_what_the_profiles_say():
    e = {k: v["expect"] for k, v in G.PROFILES.items()}
    assert {k: (v["path"], v["w-reg"]) for k, v in e.items() if (v["path"], v["w-reg"]) != ("off", "1.0")} == {
        "hact-P0": ("26x64", "1.0"), "hact-P1": ("26x64", "1.0"), "hact-PL0": ("26x64", G.W_REG_PL), "hact-PL1": ("26x64", G.W_REG_PL)}
    for t in "01":
        assert {k for k in e["hact-P" + t] if e["hact-P" + t][k] != e["hact-B" + t][k]} == {"path"}                      # P is B plus the reading along the path
        assert {k for k in e["hact-PL" + t] if e["hact-PL" + t][k] != e["hact-P" + t][k]} == {"w-reg"}                   # PL is P with other weights of the world-model terms
    assert {k: (v["future"], v["shuffle-scores"], v["seed"], v["grid"]) for k, v in e.items() if not k.startswith("hact-P")} == {
        "hact-A0": ("imagined", "0", "0", "4x10"), "hact-A1": ("imagined", "0", "1", "4x10"), "hact-B0": ("copy", "0", "0", "4x10"), "hact-B1": ("copy", "0", "1", "4x10"),
        "hact-X0": ("copy", "1", "0", "4x10"), "hact-V0": ("copy", "0", "0", "8x20"), "hact-V1": ("copy", "0", "1", "8x20")}
    for t in "01":
        assert {k for k in e["hact-V" + t] if e["hact-V" + t][k] != e["hact-B" + t][k]} == {"grid"}                      # V is B with one value changed
    assert dataclasses.asdict(T.model_config(T.fit_config(T.parser().parse_args(argv())))) == {**G.MODEL, "grid": (4, 10), "future": "imagined", "w_fut": (1.0,) * 3, "w_lead": 0.3, "base_drop": 0.5,
                                                                                                            "path": (0, 0), "beta": (0.08,) * 3, "gamma": (100.0,) * 3, "act_sigreg": 0.005}


def test_hygiene_check_and_its_planted_fault():
    assert G.check_hyg()["status"] == "PASS"
    assert G.check_hyg(G.LaxFit)["status"] == "FAIL"


def test_compare_names_the_lever_that_differs():
    c = fit(precision="bf16", passes=10, batch=32, k_top=16, k_rand=16, warmup=200)
    got = {**dataclasses.asdict(c), "_model": dataclasses.asdict(T.model_config(c))}
    assert G.compare(c, got) == []
    for k, v in {**G.ALT, "future": "copy", "shuffle_scores": 1, "passes": 9, "batch": 16, "grid": "8x5", "path": "26x64", "w_reg": 0.5}.items():
        assert [w for w in G.compare(c, {**got, k: v}) if w.startswith(k + ":")], k
    assert any("tau" in w for w in G.compare(c, {**got, "_model": {**got["_model"], "tau": 0.5}}))
    assert any("model value grid" in w for w in G.compare(c, {**got, "_model": {**got["_model"], "grid": (8, 5)}}))
    assert any("NOT MEASURED" in w for w in G.compare(c, {k: v for k, v in got.items() if k != "clip"}))


# ------------------------------------------------------------------------------------------------ the grid
def test_the_grid_is_read_off_the_built_model():
    for g in ("4x10", "8x20", "8x5", "4x40"):
        assert G.built_grid(T.build(fit(future="copy", grid=g), "cpu")[0]) == g
    m = T.build(fit(future="copy", grid="4x10"), "cpu")[0]
    m.cfg = dataclasses.replace(m.cfg, grid=(8, 5))                         # the configuration says one thing, the built parts another: the parts count
    assert G.built_grid(m) == "4x10"


def test_features_say_which_grid_they_hold(pack, fine, tmp_path):
    assert T.feats_grid(pack.f) == "4x10" and T.feats_grid(fine.f) == "8x20"
    f = tmp_path / "feats.npy"
    np.save(f, np.zeros((3, 160, 8), np.float16))
    for st in (None, {"n": 3, "done": 3}, {"n": 3, "done": 3, "grid": "4x10"}, {"n": 3, "done": 2, "grid": "8x20"}):                    # no record, no grid in it, the wrong one, an unfinished file
        if st is not None:
            (tmp_path / "feats_state.json").write_text(json.dumps(st), encoding="utf-8")
        with pytest.raises(SystemExit):
            T.feats_grid(str(f))
    (tmp_path / "feats_state.json").write_text(json.dumps({"n": 3, "done": 3, "grid": "8x20"}), encoding="utf-8")
    assert T.feats_grid(str(f)) == "8x20"


def test_a_run_on_features_of_another_grid_is_refused(fine, tmp_path):
    for g in ("4x10", "4x40"):                                              # 4 x 40 has as many cells: without the check it would train on scrambled places
        with pytest.raises(SystemExit, match="ZZREFUSE_grid"):
            T.run(argparse_ns(fine, str(tmp_path / g), fit(future="copy", passes=1, grid=g)))
        assert not os.path.exists(tmp_path / g)


def test_feature_cells_keep_their_place():
    """The builder's cells in the model's order: a mark in the image's lower right corner lands in the last cell, and pairs of rows are joined by the model, never pairs of columns."""
    class M:
        def forward_features(self, x):
            h, w = x.shape[-2] // 16, x.shape[-1] // 16
            r, c = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            return torch.cat([torch.full((1, 5, 2), -9.0), torch.stack([r, c], -1).reshape(1, h * w, 2).float()], 1)     # 5 leading tokens (class, registers)
    y = D.pooled(M(), torch.zeros(1, 3, 416, 1024), (8, 20))[0].reshape(8, 20, 2)
    assert (y[:, :, 0].diff(dim=0) > 0).all() and (y[:, :, 1].diff(dim=1) > 0).all() and torch.allclose(y[:, 0, 0], y[:, 19, 0]) and float(y.min()) >= 0
    assert D.pooled(M(), torch.zeros(1, 3, 416, 1024), (4, 10)).shape == (1, 40, 2) and D.grid_of("8x20") == (8, 20)
    m = H.HAct(H.HActConfig(grid=(8, 20)))
    m.enc[1] = torch.nn.Identity()
    z = y.reshape(1, 160, 2).repeat(1, 1, 128)
    t = m.lift(1, z).reshape(4, 20, 256)
    assert torch.allclose(t[..., 1], y[:4, :, 1]) and torch.allclose(t[..., 0], (y[0::2, :, 0] + y[1::2, :, 0]) / 2)


def test_coarsen_averages_neighbouring_cells_only():
    x = torch.arange(160.0).reshape(1, 160, 1).repeat(2, 1, 3)
    y = R.coarsen(x, (8, 20))
    assert y.shape == x.shape and float(y[0, 0, 0]) == float(x[0, [0, 1, 20, 21], 0].mean()) and float(y[0, 159, 0]) == float(x[0, [138, 139, 158, 159], 0].mean())
    assert torch.equal(R.coarsen(y, (8, 20)), y) and not torch.equal(y, x) and torch.allclose(y.mean(1), x.mean(1))


def test_the_finer_arm_trains_restarts_and_is_read(fine, tmp_path):
    c = fit(future="copy", passes=1, grid="8x20")
    assert G.check_ckpt(c, fine.p, fine.f)["status"] == "PASS"
    T.run(argparse_ns(fine, str(tmp_path / "v"), c))
    ck, out = str(tmp_path / "v" / "final.pt"), str(tmp_path / "x.npz")
    m, _ = T.load_model(ck, "cpu")
    assert m.cfg.grid == (8, 20) and m.n_tok == (160, 80, 40)
    q = ["--pack", fine.p, "--device", "cpu", "--limit", "5", "--fp32", "--out", out]
    R.main(["infer", "--ckpt", ck, "--feats", fine.f, "--coarse", *q])
    z = np.load(out)
    assert z["res_coarse"].shape == (5, 149, 3) == z["res"].shape and np.abs(z["res_coarse"] - z["res"]).max() > 0
    R.main(["infer", "--ckpt", "untrained", "--untrained-future", "copy", "--feats", fine.f, *q])
    assert np.abs(np.load(out)["res"]).max() == 0


def test_a_model_is_never_read_on_features_of_another_grid(pack, fine, tmp_path):
    T.run(argparse_ns(pack, str(tmp_path / "b"), fit(future="copy", passes=1)))
    with pytest.raises(SystemExit, match="ZZREFUSE_infer"):
        R.main(["infer", "--ckpt", str(tmp_path / "b" / "final.pt"), "--pack", fine.p, "--feats", fine.f, "--out", str(tmp_path / "x.npz"), "--device", "cpu", "--limit", "5", "--fp32"])


# ------------------------------------------------------------------------------------------------ reading along the path
def test_road_points_land_where_the_camera_shows_them():
    """Known geometry: a level camera 1.83 m above the road. Straight ahead stays in the middle column, the row follows f * height / distance; the column is linear in the angle."""
    rig = torch.tensor([RIG], dtype=torch.float32)
    f, up = 488.92398517830253, 1.52 + 0.31
    p = torch.tensor([[[11.65, 0.0], [41.65, 0.0], [11.65, 10.0], [11.65, -10.0], [-5.0, 0.0], [2.65, 0.0]]])
    g, vis = H.to_image(p, rig)
    col, row = (g[0, :, 0] + 1) / 2 * 1024 - 0.5, (g[0, :, 1] + 1) / 2 * 416 - 0.5
    assert torch.allclose(col[:4], torch.tensor([511.5, 511.5, 511.5 - f * np.pi / 4, 511.5 + f * np.pi / 4], dtype=torch.float32), atol=0.02)
    assert torch.allclose(row[:4], torch.tensor([207.5 + f * up / 10, 207.5 + f * up / 40] + [207.5 + f * up / 200 ** 0.5] * 2, dtype=torch.float32), atol=0.02)
    assert vis[0].tolist() == [True, True, True, True, False, False]                            # behind the camera; under the bonnet, below the lower edge
    a = np.deg2rad(2.0)                                                                         # the camera looks 2 degrees down: the far road rises towards the upper edge
    down = torch.tensor([[0, -np.sin(a), np.cos(a), -1, 0, 0, 0, -np.cos(a), -np.sin(a), 1.65, 0, 1.52]], dtype=torch.float32)
    far = (H.to_image(torch.tensor([[[2001.65, 0.0]]]), down)[0][0, 0, 1] + 1) / 2 * 416 - 0.5
    assert abs(float(far) - (207.5 - f * np.tan(a - up / 2000))) < 0.1


def test_front_bumper_follows_the_heading():
    t = torch.arange(1, 13) * 2.0
    e = H.front_edge(torch.stack([torch.stack([t, 0 * t], -1), torch.stack([0 * t, t], -1)]))     # straight ahead; straight to the left (heading 90 degrees)
    assert e.shape == (2, 12, 3, 2)
    assert torch.allclose(e[0, 0], torch.tensor([[6.05, 1.15], [6.05, 0.0], [6.05, -1.15]]), atol=1e-5) and torch.allclose(e[1, 0], torch.tensor([[-1.15, 6.05], [0.0, 6.05], [1.15, 6.05]]), atol=1e-5)


def path_batch(b=2, k=5):
    t = torch.arange(1, 13) * 0.5
    v = torch.linspace(3, 11, k)
    xy = torch.stack([v[:, None] * t, torch.linspace(-0.2, 0.2, k)[:, None] * v[:, None] * t], -1)
    return torch.randn(b, 96, 26, 64), torch.tensor([RIG] * b, dtype=torch.float32), xy.expand(b, k, 12, 2).contiguous(), torch.zeros(b, 3)


def test_every_level_sees_its_own_stretch_and_nothing_else():
    """The gradient of what a level says about ONE plan, taken on the image cells: it lies on the cells around that level's points of that plan, in the plan's own scene, and nowhere else."""
    torch.manual_seed(0)
    c = H.HActConfig(future="copy", path=(26, 64))
    m = H.HAct(c)
    assert [list(q.steps) for q in m.path] == G.PATH_STEPS
    cells, rig, xy, ego = path_batch()
    for lv, steps in enumerate(G.PATH_STEPS):
        x = cells.clone().requires_grad_(True)
        m.path[lv](x, rig, xy, ego)[1, 3].pow(2).sum().backward()
        hit = x.grad.abs().sum(1) > 0
        assert not hit[0].any() and hit[1].any()
        g, vis = H.to_image(H.front_edge(xy[1:, 3:4])[:, :, steps], rig[1:])
        want = torch.zeros(26, 64, dtype=torch.bool)
        for (u, v), ok in zip(g.reshape(-1, 2).tolist(), vis.reshape(-1).tolist()):
            a, b = (v + 1) / 2 * 26 - 0.5, (u + 1) / 2 * 64 - 0.5
            for i in {int(np.floor(a)), int(np.floor(a)) + 1}:
                for j in {int(np.floor(b)), int(np.floor(b)) + 1}:
                    if ok:
                        want[min(max(i, 0), 25), min(max(j, 0), 63)] = True
        assert not (hit[1] & ~want).any() and int(hit[1].sum()) >= len(steps)
    far, near = (H.to_image(H.front_edge(xy)[:, :, list(s)], rig)[0][..., 1].mean() for s in (m.path[2].steps, m.path[0].steps))
    assert far < near                                                       # the end of the plan lies higher in the image than its first two seconds


def test_the_path_arm_starts_as_the_arm_without_it_and_changes_no_score(along):
    c = fit(future="copy", path="26x64")
    a, b = T.build(c, "cpu")[0], T.build(fit(future="copy"), "cpu")[0]
    q = dict(a.named_parameters())
    assert all(torch.equal(p, q[n]) for n, p in b.named_parameters()) and {n.split(".")[0] for n in q if n not in dict(b.named_parameters())} == {"path"}
    d = T.Scenes(along.p, along.f, "cpu", limit=4, pfeats=along.pf)
    x = d.batch(torch.arange(4))
    o = a.score(x["x"][:, 1], x["x"][:, 0], x["x_ok"][:, 0].bool(), x["nav"], x["ego"], x["cand"], x["base"], cells=x["cells"], rig=x["rig"])
    assert torch.equal(o["score"], x["base"])
    for m, more in ((a, {}), (b, dict(cells=x["cells"], rig=x["rig"]))):    # cells without a reader, a reader without cells
        with pytest.raises(ValueError):
            m.score(x["x"][:, 1], x["x"][:, 0], x["x_ok"][:, 0].bool(), x["nav"], x["ego"], x["cand"], x["base"], **more)


def test_every_plan_is_judged_on_its_own_path(along):
    """Another order of the plans gives the same answers in that order."""
    m = T.build(fit(future="copy", path="26x64"), "cpu")[0].eval()
    b = T.Scenes(along.p, along.f, "cpu", limit=3, pfeats=along.pf).batch(torch.arange(3), torch.arange(7).expand(3, 7))
    o = torch.tensor([3, 0, 6, 1, 5, 2, 4])
    say = lambda cand, base: m.score(b["x"][:, 1], b["x"][:, 0], b["x_ok"][:, 0].bool(), b["nav"], b["ego"], cand, base, cells=b["cells"], rig=b["rig"])["sub"]
    with torch.no_grad():
        x, y = say(b["cand"], b["base"]), say(b["cand"][:, o], b["base"][:, o])
    for k in ("DAC", "NC", "EP"):
        assert torch.allclose(x[k][:, o], y[k], atol=1e-4) and float(x[k].std(1).min()) > 1e-3


def test_cells_and_camera_belong_to_the_present_frame_of_the_scene(along):
    raw, now = np.load(along.pf), along.z["frames"][:, 1]
    for d in (T.Scenes(along.p, along.f, "cpu", pfeats=along.pf), T.Scenes(along.p, along.f, "cpu", limit=9, pfeats=along.pf)):
        b = d.batch(torch.tensor([7, 2]))
        for i, r in enumerate((7, 2)):
            assert np.array_equal(b["cells"][i].numpy(), raw[now[r]].astype(np.float32).reshape(26, 64, 96).transpose(2, 0, 1))
        assert np.allclose(b["rig"].numpy(), [RIG] * 2)
    assert "cells" not in T.Scenes(along.p, along.f, "cpu", limit=9).batch(torch.tensor([1]))


def test_patch_file_and_declaration_must_agree(along, pack, tmp_path):
    assert T.path_grid("none") == "off" and T.path_grid(along.pf) == "26x64"
    for c, a in ((fit(future="copy", path="26x64"), pack), (fit(future="copy", path="13x128"), along)):
        ns = argparse_ns(a, str(tmp_path / "r"), c)
        with pytest.raises(SystemExit, match="ZZREFUSE_path"):
            T.run(ns)
    ns = argparse_ns(along, str(tmp_path / "r"), fit(future="copy"))
    ns.pfeats = along.pf                                                    # a patch file for an arm that declares none
    with pytest.raises(SystemExit, match="ZZREFUSE_path"):
        T.run(ns)
    with pytest.raises(ValueError):
        T.model_config(fit(w_reg=0.0))


def test_the_path_arm_trains_restarts_and_is_read(along, tmp_path):
    c = fit(future="copy", passes=1, path="26x64", w_reg=0.004)
    assert G.check_ckpt(c, along.p, along.f, pfeats=along.pf)["status"] == "PASS" and G.check_ckpt(c, along.p, along.f, True, along.pf)["status"] == "FAIL"
    T.run(argparse_ns(along, str(tmp_path / "p"), c))
    ck, out = str(tmp_path / "p" / "final.pt"), str(tmp_path / "x.npz")
    m, _ = T.load_model(ck, "cpu")
    assert m.cfg.path == (26, 64) and m.cfg.gamma == (100.0 * 0.004,) * 3 and m.cfg.beta == (0.08 * 0.004,) * 3 and m.cfg.act_sigreg == 0.005 * 0.004
    ns = SimpleNamespace(args=SimpleNamespace(pack=along.p, feats=along.f, pfeats=along.pf, device="cpu"))
    assert G.check_eval(ck, ns)["status"] == "PASS" and G.check_eval(ck, ns, True)["status"] == "FAIL"
    q = ["--pack", along.p, "--feats", along.f, "--device", "cpu", "--fp32", "--out", out]
    R.main(["infer", "--ckpt", ck, "--pfeats", along.pf, "--path-controls", *q])
    z = np.load(out)
    assert z["res"].shape == z["res_detail"].shape == z["res_elsewhere"].shape == (N, 149, 3)
    assert min(np.abs(z["res_detail"] - z["res"]).max(), np.abs(z["res_elsewhere"] - z["res"]).max()) > 0
    with pytest.raises(SystemExit, match="ZZREFUSE_infer"):
        R.main(["infer", "--ckpt", ck, *q])
    R.main(["infer", "--ckpt", "untrained", "--untrained-future", "copy", "--pfeats", along.pf, *q])
    assert np.abs(np.load(out)["res"]).max() == 0


def test_a_step_reaches_every_part_of_the_path_reading(along):
    c = fit(future="copy", path="26x64")
    m, opt, ema = T.build(c, "cpu")
    d, g = T.Scenes(along.p, along.f, "cpu", pfeats=along.pf), {}
    T.train_step(m, opt, ema, d, c, 0, lambda mm, lo, s: g.update({n: float(p.grad.abs().sum()) for n, p in mm.named_parameters() if n.startswith("path.")}))
    assert len(g) == 18 and min(g.values()) > 0


def test_the_gate_measures_what_is_read_along_the_path(along):
    d = T.Scenes(along.p, along.f, "cpu", pfeats=along.pf)
    m = T.build(fit(future="copy", path="26x64"), "cpu")[0]
    assert G.built_path(m, d) == "26x64" and G.built_path(T.build(fit(future="copy"), "cpu")[0], T.Scenes(along.p, along.f, "cpu")) == "off"
    old = m.path[1].forward
    m.path[1].forward = lambda c, r, x, e: old(c * 0, r, x, e)               # one level goes blind, the others still see
    assert G.built_path(m, d) == "a level that reads no cells"
    m.path[1].forward = old
    m.path[2].steps = (9, 10, 11)
    assert G.built_path(m, d) == "other stretches of the plan"


def test_the_gate_reads_the_new_levers_off_a_real_step(along, monkeypatch):
    """A run whose declared weight never reaches the loss, and one that declares a path reading it does not build, are both named."""
    c = fit(future="copy", path="26x64", w_reg=0.004, precision="bf16")
    got = G.measure(c, along.p, along.f, "cpu", along.pf)
    assert got["path"] == "26x64" and abs(got["w_reg"] - 0.004) < 1e-5 and abs(got["w_lead"] - 0.3) < 0.02
    assert got["clip"] == 1.0                                               # seen although this arm's own gradient may stay below it
    with monkeypatch.context() as q:
        q.setattr(H, "PATH_STEPS", ((0, 1), tuple(range(12)), (8, 9, 10, 11)))
        assert G.measure(c, along.p, along.f, "cpu", along.pf)["path"] == "other stretches of the plan"
    real = T.model_config
    monkeypatch.setattr(T, "model_config", lambda q: dataclasses.replace(real(q), gamma=(100.0,) * 3, beta=(0.08,) * 3, act_sigreg=0.005))
    got = G.measure(c, along.p, along.f, "cpu", along.pf)
    assert abs(got["w_reg"] - 1.0) < 0.01 and any(w.startswith("w_reg: declared 0.004") for w in G.compare(c, got))


def test_places_check_sees_every_planted_fault(along):
    kw = dict(frames=np.arange(20), feats=np.load(along.f), pfeats=np.load(along.pf), basis=dict(np.load(os.path.join(along.d, "basis.npz"))), rig=np.load(os.path.join(along.d, "rig.npy")),
              now=along.z["frames"][:, 1])
    assert G.check_places(**kw) == []
    got = {k: G.check_places(**v) for k, v in G.places_faults(kw).items()}
    assert "different frames" in got["patches of the next frame"][0] and "look ahead" in got["camera rotation the wrong way round"][0]


def test_another_drive_is_always_another_drive():
    log = np.array(["a"] * 30 + ["b"] * 25 + ["c"] * 15)
    p = R.elsewhere(log)
    assert (log[p] != log).all() and sorted(p) == list(range(70)) and np.array_equal(p, R.elsewhere(log))
    with pytest.raises(SystemExit):
        R.elsewhere(np.array(["a"] * 4))


def test_decision_table_of_the_path_reading():
    c = dict(K1=True, K2=True, K3=True, detail=True, place=True, PL_spread=True)
    b = lambda d, lo: {"delta": d, "lo": lo}
    use, gain = b(1.0, 0.1), b(0.5, 0.1)
    assert R.decide_path(use, gain, [], c) == "PATH-PASS" == R.decide_path(use, gain, [], {**c, "PL_spread": False})
    assert {R.decide_path(b(0.99, 0.5), gain, [], c), R.decide_path(b(1.3, -0.01), gain, [], c), R.decide_path(use, gain, ["TTC"], c)} == {"PATH-HELPS"}
    assert {R.decide_path(use, b(0.49, 0.2), [], c), R.decide_path(use, b(0.7, 0.0), [], c)} == {"PATH-WEAK"}
    for k in ("detail", "place"):
        assert R.decide_path(use, gain, [], {**c, k: False}) == "PATH-UNEXPLAINED" and R.decide_path(use, b(0.1, -0.1), [], {**c, k: False}) == "PATH-UNUSED"
    assert all(R.decide_path(use, gain, [], {**c, k: False}) == "PATH-NO-VERDICT" for k in ("K1", "K2", "K3"))
    assert set(R.PATH_NEXT) == {"PATH-PASS", "PATH-HELPS", "PATH-WEAK", "PATH-UNUSED", "PATH-UNEXPLAINED", "PATH-NO-VERDICT"}


def test_decision_table_of_the_finer_view():
    c = dict(K1=True, K2=True, K3=True, K7=True)
    b = lambda d, lo: {"delta": d, "lo": lo}
    up, use, no = b(0.6, 0.1), b(1.2, 0.1), b(0.4, -0.1)
    assert R.decide_view(up, use, [], c, 0.2) == "VIEW-PASS"
    assert R.decide_view(up, no, [], c, 0.5) == "VIEW-HELPS" == R.decide_view(up, use, ["EP"], c, 0.5) == R.decide_view(up, b(1.1, -0.1), [], c, 0.5)
    assert R.decide_view(no, use, [], c, 0.336) == "VIEW-DATA" and R.decide_view(no, use, [], c, 0.335) == "VIEW-FAIL" == R.decide_view(b(0.45, 0.2), use, [], c, 0.1)
    assert R.decide_view(up, use, [], {**c, "K7": False}, 0.5) == "VIEW-UNEXPLAINED" and R.decide_view(no, use, [], {**c, "K7": False}, 0.1) == "VIEW-FAIL"
    assert all(R.decide_view(up, use, [], {**c, k: False}, 0.5) == "VIEW-NO-VERDICT" for k in ("K1", "K2", "K3"))
    assert set(R.VIEW_NEXT) == {"VIEW-PASS", "VIEW-HELPS", "VIEW-DATA", "VIEW-FAIL", "VIEW-UNEXPLAINED", "VIEW-NO-VERDICT"}


# ------------------------------------------------------------------------------------------------ data
def test_the_base_score_is_scaled_over_all_kept_plans_and_never_by_the_sample(pack):
    s = T.Scenes(pack.p, pack.f, "cpu")
    rows = torch.arange(N)
    cols = s.choose(rows, 16, 16, torch.Generator().manual_seed(0))
    b = s.batch(rows, cols)
    want = R.std64(pack.z["key"])
    assert np.allclose(b["base"].numpy(), np.take_along_axis(want, cols.numpy(), 1), atol=1e-6)
    ok = np.isfinite(want)
    assert np.allclose([want[i, ok[i]].std(ddof=1) for i in range(N)], 1) and torch.isfinite(s.base).all()


def test_every_pass_and_seed_has_its_own_order_and_no_scene_twice():
    o = [T.order(101, fit(seed=s), e).tolist() for s in (0, 1) for e in range(10)]
    assert all(len(set(x)) == 100 for x in o) and len({tuple(x) for x in o}) == 20
    assert o[3] == T.order(101, fit(seed=0), 3).tolist() and T.steps_total(101, fit()) == 50
    assert T.lr_at(0, fit(warmup=200)) == pytest.approx(1e-6) and T.lr_at(199, fit(warmup=200)) == T.lr_at(9999, fit(warmup=200)) == 2e-4


def test_sampled_plans(pack):
    s = T.Scenes(pack.p, pack.f, "cpu")
    rows = torch.arange(N)
    a, b = (s.choose(rows, 16, 16, torch.Generator().manual_seed(k)) for k in (0, 1))
    top = np.argsort(-pack.z["key"], 1)[:, :16]
    assert np.array_equal(a[:, :16].numpy(), top) and np.array_equal(b[:, :16].numpy(), top)
    assert not torch.equal(a[:, 16:], b[:, 16:]) and int(a.max()) < 140
    assert all(len(set(r.tolist())) == 32 for r in a)


def test_batch_columns_belong_to_the_same_plan(pack):
    s = T.Scenes(pack.p, pack.f, "cpu")
    cols = torch.tensor([[5, 139], [7, 0]])
    b = s.batch(torch.tensor([3, 4]), cols)
    z = pack.z
    for i, r in enumerate((3, 4)):
        for j in range(2):
            c = int(cols[i, j])
            assert np.allclose(b["cand"][i, j, 1::2].numpy()[:3], z["fan"][r, c][[1, 3, 4]], atol=1e-4)
            assert np.allclose([float(b["sub"][n][i, j]) for n in T.TERMS], z["terms"][r, c])
            t = z["terms"][r, c]
            assert float(b["pdms"][i, j]) == pytest.approx(t[0] * t[1] * (5 * t[2] + 5 * t[4] + 2 * t[3]) / 12, abs=1e-6)
    assert np.array_equal(b["x_ok"].numpy()[0] > 0, z["frames"][3] >= 0) and float(s.batch(torch.tensor([N - 1]))["x"][0, -1].abs().max()) == 0
    assert np.allclose(b["x"][0, 2].numpy(), np.load(pack.f)[z["frames"][3, 2]])
    w = T.Scenes(pack.p, pack.f, "cpu")                                                      # as on the GPU: all frames in memory, a missing one points at row 0
    w.feat, w.slot = torch.from_numpy(np.load(pack.f)), w.frames.clamp_min(0)
    r = torch.arange(N)
    assert torch.equal(w.batch(r)["x"], s.batch(r)["x"]) and int((w.frames < 0).sum()) > 0


def test_shuffled_scores_stay_in_their_scene_and_in_one_piece(pack):
    a, x, y = T.Scenes(pack.p, pack.f, "cpu"), T.Scenes(pack.p, pack.f, "cpu", 1), T.Scenes(pack.p, pack.f, "cpu", 1)
    assert torch.equal(x.terms, y.terms) and torch.equal(a.base, x.base)
    assert torch.equal(a.terms[:, 140:], x.terms[:, 140:])
    for i in range(N):
        rows = {tuple(r) for r in a.terms[i, :140].tolist()}
        assert rows == {tuple(r) for r in x.terms[i, :140].tolist()}
        assert float((a.terms[i, :140] == x.terms[i, :140]).all(-1).float().mean()) < 0.1


def test_whole_logs_are_drawn_and_held_out_logs_never():
    ix = {f"{l}_{i}": {"log": f"log{l:02d}"} for l in range(40) for i in range(10)}
    a, b, bl = D.draw(ix, {"log03", "log07"}, 100, 50)
    assert (a, b) == D.draw(ix, {"log03", "log07"}, 100, 50)[:2] and len(a) == 10 and len(b) == 5
    assert not set(a) & set(b) and not {"log03", "log07"} & (set(a) | set(b))


def test_shards_are_joined_only_when_complete_and_of_one_source(tmp_path):
    w = str(tmp_path)
    json.dump({"tokens": ["a", "b", "c", "d", "e"]}, open(os.path.join(w, "tokens_r2.json"), "w", encoding="utf-8"))

    def shard(i, toks, lost=(), ck="x"):
        d = os.path.join(w, "fan_sh", f"r2.{i}")
        os.makedirs(d, exist_ok=True)
        json.dump({"schema": "s", "arm": "A", "ckpt": ck, "ckpt_bytes": 1, "config": "c", "no_metric_cache": list(lost)}, open(os.path.join(d, "meta_A.json"), "w", encoding="utf-8"))
        n = len(toks)
        np.savez(os.path.join(d, "part_A_0000.npz"), token=np.array(toks), log=np.array(["l"] * n), fan=np.zeros((n, 149, 8, 2)), key=np.zeros((n, 149)), pick=np.array([ord(t) for t in toks]),
                 terms=np.zeros((n, 149, 5)))
    shard(0, ["d", "a"])
    shard(1, ["c", "b"], ["e"])
    f, lost = D.read_fans(w, "r2")
    assert f["token"].tolist() == list("abcd") and f["pick"].tolist() == [ord(c) for c in "abcd"] and lost == 1
    for bad in (dict(toks=["c", "b", "z"], lost=["e"]), dict(toks=["c"], lost=["e"]), dict(toks=["c", "b", "a"], lost=["e"]), dict(toks=["c", "b"]), dict(toks=["c", "b"], lost=["e"], ck="y")):
        shard(1, **bad)
        with pytest.raises(SystemExit):
            D.read_fans(w, "r2")


def test_driven_path_turns_into_the_frame_of_t0_and_stops_at_a_gap():
    n, psi = 20, 0.7
    s = np.arange(n) * 3.0
    tab = {"row": {"a": 2}, "xy": np.stack([100 + s * np.cos(psi), 50 + s * np.sin(psi)], -1), "yaw": np.full(n, psi), "t": np.arange(n, dtype=np.int64) * 500_000}
    xy, yaw, ok = D.driven(tab, "a")
    assert ok.all() and np.allclose(xy[:, 0], 3.0 * np.arange(1, 17), atol=1e-4) and np.allclose(xy[:, 1], 0, atol=1e-4) and np.allclose(yaw, 0)
    tab["t"][9:] += 400_000
    ok = D.driven(tab, "a")[2]
    assert ok.tolist() == [True] * 6 + [False] * 10


# ------------------------------------------------------------------------------------------------ training
def test_frozen_parts(pack):
    for fut in H.FUTURE_MODES:
        m, opt, _ = T.build(fit(future=fut), "cpu")
        frozen = {n.split(".")[0] for n, p in m.named_parameters() if not p.requires_grad}
        assert frozen == ({"wm", "route"} if fut == "copy" else set())
        assert sum(len(g["params"]) for g in opt.param_groups) == sum(p.requires_grad for p in m.parameters())


def test_restart_continues_bit_for_bit_and_a_forgotten_optimiser_is_seen(pack):
    c = fit(future="copy")
    assert G.check_ckpt(c, pack.p, pack.f)["status"] == "PASS"
    assert G.check_ckpt(c, pack.p, pack.f, True)["status"] == "FAIL"


def test_run_writes_a_model_that_the_reader_loads(pack, tmp_path):
    a = argparse_ns(pack, str(tmp_path / "run"), fit(future="copy", passes=1))
    r = T.run(a)
    assert r["step"] == N // 4 and json.load(open(tmp_path / "run" / "summary.json", encoding="utf-8"))["done"]
    m, k = T.load_model(str(tmp_path / "run" / "final.pt"), "cpu")
    assert k["step"] == N // 4 and k["opt"] is None and m.cfg.future == "copy" and not m.training
    for fault, st in ((False, "PASS"), (True, "FAIL")):
        assert G.check_eval(str(tmp_path / "run" / "final.pt"), SimpleNamespace(args=SimpleNamespace(pack=pack.p, feats=pack.f, device="cpu")), fault)["status"] == st
    out = str(tmp_path / "x.npz")
    R.main(["infer", "--ckpt", str(tmp_path / "run" / "final.pt"), "--pack", pack.p, "--feats", pack.f, "--out", out, "--device", "cpu", "--limit", "5", "--fp32"])
    z = np.load(out)
    assert z["res"].shape == (5, 149, 3) and "res_foreign" not in z.files and np.abs(z["res"]).max() > 0


def argparse_ns(pack, out, c, probe=0):
    return SimpleNamespace(pack=pack.p, feats=pack.f, pfeats=pack.pf if c.path != "off" else "none", out=out, yield_file=os.path.join(pack.d, "YIELD"), device="cpu", probe_steps=probe, **dataclasses.asdict(c))


def test_run_gives_the_machine_back(pack, tmp_path):
    a = argparse_ns(pack, str(tmp_path / "run"), fit(future="copy", passes=1))
    a.yield_file = str(tmp_path / "Y")
    open(a.yield_file, "w", encoding="utf-8").close()
    assert T.run(a) == {"step": 1, "yield": True} and not os.path.exists(tmp_path / "run" / "final.pt")
    os.remove(a.yield_file)
    assert T.run(a)["step"] == N // 4 and os.path.exists(tmp_path / "run" / "final.pt")
    b = argparse_ns(pack, str(tmp_path / "whole"), fit(future="copy", passes=1))
    T.run(b)
    x, y = (torch.load(tmp_path / d / "final.pt", weights_only=False) for d in ("run", "whole"))
    assert all(torch.equal(x[k][n], y[k][n]) for k in ("model", "ema") for n in x[k])         # the interrupted run ends on the same weights


def test_a_real_run_needs_a_pass_file(pack, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("HACT_GATE_TOKEN", raising=False)
    assert T.main(argv(pack=pack.p, feats=pack.f, out=str(tmp_path / "r"))) == 5
    assert "no pass file" in capsys.readouterr().out and not os.path.exists(tmp_path / "r")


def test_pass_file_binds_argv_tree_and_data(pack, tmp_path, monkeypatch):
    monkeypatch.setenv("TANITAD_GATE_KEY_FILE", str(tmp_path / "k.key"))
    monkeypatch.setattr(G.L, "tree_manifest", lambda t: {"a": "0" * 64})
    key = G.L.load_key(None, create=True)
    av = argv(pack=pack.p, feats=pack.f)
    t = {"kind": "launch-gate-token", "runner": "hact_gate", "verdict": "PASS",
         "binding": {"argv": av, "argv_sha256": G.L.argv_sha256(av), "tree_sha256": G.L.tree_digest({"a": "0" * 64}), "data": G.data_print(T.parser().parse_args(av))}}
    p = str(tmp_path / "PASS.json")

    def put(d, sign=True):
        d = json.loads(json.dumps(d))
        if sign:
            d["hmac_sha256"] = G.L.sign(d, key)
        json.dump(d, open(p, "w", encoding="utf-8"))
        return G.token_refusals(p, av)
    assert put(t) == []
    assert G.token_refusals(p, argv("hact-B0", pack.p, pack.f)) and put({**t, "verdict": "FAIL"})
    assert any("tree" in w for w in put({**t, "binding": {**t["binding"], "tree_sha256": "1" * 64}}))
    assert any("data" in w for w in put({**t, "binding": {**t["binding"], "data": {}}}))
    f = tmp_path / "pf"
    f.mkdir()
    for n in ("pfeats.npy", "rig.npy"):
        (f / n).write_bytes(b"x")
    assert set(G.data_print(T.parser().parse_args(argv("hact-P0", pack.p, pack.f, pfeats=str(f / "pfeats.npy"))))) == {"pack", "feats", "pfeats", "rig"}
    json.dump({**json.load(open(p, encoding="utf-8")), "binding": t["binding"]}, open(p, "w", encoding="utf-8"))
    assert any("signature" in w for w in G.token_refusals(p, av))


# ------------------------------------------------------------------------------------------------ gate checks
def test_clock_check_sees_every_planted_fault(pack):
    P, truth = pack.z, pack.z["terms"].copy()
    rl = lambda q, i: truth[i]
    assert G.check_clock(P, pack.ts, rl)["reasons"] == []
    for name, q in G.clock_faults(P).items():
        if "driven" in name:
            q = {**q, "human": q["human"] + np.array([1.0, 0, 0], np.float32)}      # the toy car drives the same way in every scene
        assert G.check_clock(q, pack.ts, rl)["reasons"], name


def test_suite_judge():
    ok, old = {"rc": 0, "red": [], "last": "3 passed in 1 s"}, {"rc": 1, "red": ["FAILED a::b"], "last": "1 failed"}
    assert G.judge_suite({"o": ok}, {"f": ok, "g": old}, {"f": ok, "g": old}) == []
    assert G.judge_suite({"o": old}, {}, {}) and G.judge_suite({"o": {**ok, "last": "no tests ran"}}, {}, {})
    assert G.judge_suite({"o": ok}, {"f": old}, {"f": ok}) and G.judge_suite({"o": ok}, {"f": {"rc": 2, "red": [], "last": "error"}}, {"f": ok})


# ------------------------------------------------------------------------------------------------ the reader
def test_without_a_residual_the_pick_is_the_planners(pack):
    z = pack.z
    assert np.array_equal(R.pick(z["key"], None), z["pick"]) and np.array_equal(R.pick(z["key"], np.zeros((N, 149, 3), np.float32)), z["pick"])
    r = np.zeros((N, 149, 3), np.float32)
    r[:, 145, 0], r[:, 11, 1] = 50, 9
    assert (R.pick(z["key"], r) == 11).all() and np.array_equal(R.pick(z["key"], r, (0, 2)), z["pick"])      # a dropped plan can never be picked


def test_foreign_futures_come_from_another_kept_plan():
    ok = torch.ones(3, 20)
    ok[:, 15:] = 0
    s = R.foreign(ok, 1)
    assert (s[:, :15] < 15).all() and (s[:, :15] != torch.arange(15)).all() and all(sorted(r[:15].tolist()) == list(range(15)) for r in s)


def test_decision_table():
    c = dict(K1=True, K2=True, K3=True, K4=True, K5=True)
    b = lambda d, lo: {"delta": d, "lo": lo}
    good1, good2, no = b(1.2, 0.1), b(0.6, 0.1), b(0.2, -0.3)
    assert R.decide(good1, good2, [], c) == "HACT-PASS"
    assert R.decide(good1, no, [], c) == "HACT-SCORER-ONLY" == R.decide(good1, b(0.4, 0.1), [], c)
    assert R.decide(no, good2, [], c) == "HACT-NO-TRANSFER" == R.decide(b(0.9, 0.2), good2, [], c)
    assert R.decide(no, no, [], c) == "HACT-FAIL" == R.decide(no, no, ["EP"], c)
    assert R.decide(good1, good2, ["EP"], c) == "HACT-TRADE"
    assert R.decide(b(1.1, -0.1), good2, [], c) == "HACT-OPEN"
    for k in ("K1", "K2", "K3", "K4"):
        assert R.decide(good1, good2, [], {**c, k: False}) == "NO-VERDICT"
    dead = {**c, "K5": False}
    assert R.decide(good1, good2, [], dead) == "HACT-SCORER-HELPS-IMAGINATION-UNREAD" == R.decide(good1, no, [], dead)
    assert R.decide(no, good2, [], dead) == "HACT-NO-GAIN-IMAGINATION-UNREAD" == R.decide(no, no, [], dead)
    assert R.decide(good1, good2, ["NC"], dead) == "HACT-TRADE" and R.decide(b(1.1, -0.1), good2, [], dead) == "HACT-OPEN"
    assert len(R.OUTCOMES) == 9 and {R.decide(x, y, w, {**c, "K1": k1, "K5": k5}) for x in (good1, no, b(1.1, -0.1)) for y in (good2, no) for w in ([], ["EP"]) for k1 in (True, False)
                                     for k5 in (True, False)} == set(R.OUTCOMES)


def test_world_model_read_scores_a_known_model(pack):
    """A model whose dynamics are cut to "nothing changes" must read skill 0 at every horizon, and its lead must not depend on the plan."""
    torch.manual_seed(0)
    m = H.HAct(H.HActConfig()).eval()
    with torch.no_grad():
        for w in m.wm:
            w.out[1].weight.zero_()
            w.out[1].bias.zero_()
    s = T.Scenes(pack.p, pack.f, "cpu")
    b = s.batch(torch.arange(4), torch.arange(6).expand(4, 6))
    wm = R.WMRead()
    with torch.inference_mode():
        z = m.states(b["x"][:, 1], b["x"][:, 0], b["x_ok"][:, 0].bool())
        o = m.score(None, None, None, b["nav"], b["ego"], b["cand"], b["base"], _z=z)
        wm.step(m, b, z, o, o["lead"])
    r = wm.result()
    assert all(abs(v) < 1e-6 for v in r["skill"].values()) and abs(r["response"]["own"]) < 1e-6
    assert set(r["skill"]) == set(H.LEVELS) and r["frames_by_horizon"]["O@0.5s"] == 4 and min(r["spread"].values()) > 0
    assert r["lead"]["ahead_error_m_at_2s_if_lead_stood_still"] == pytest.approx(8.0, abs=0.5)
