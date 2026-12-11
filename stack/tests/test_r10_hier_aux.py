"""R10S3-HIER-AUX (WP16): `scripts/build_r10_hier_aux.py`, the producer of the `tanitad.r10_hier_aux/1` file `build_r10_hier_const.py --aux` consumes.

The rig is the repo's tiny REAL one: `_refcv8_rig.build` (a real `RefCV3Model`, refcv8 on) and the trainer's own `_synth_episodes` -> `V3Dataset` (real frames), long enough
(T >= 130) that the 6 s plan tags exist on the early windows. The producer is run over the SAME episodes with a pixel-free shim (so it reads poses / actions only).
  A1 the producer's window -> release row map is the trainer's own join; the stored row_k / row_sid are the release's
  A2 BIT-EQUAL: the producer's gt_lat3 / gt_lon6 / lat_t / lon_t equal what `r8_before_forward` returned inside a REAL `compute_losses_v3` step (a spy on the trainer's own call),
     goal2s equals `goal_tac[:, slot of tau 20, :2]` / `goal_tac_valid` of the same batch; the sample holds valid AND invalid-tag windows (no vacuous pass)
  A3 a release row that no trained window maps to carries the sentinel
  A4 `--window-starts first` keeps one window per episode; `--limit` fills only the first episodes and stamps it
  B1 `build_r10_hier_const.py` consumes the produced file (CLI): the table's counts equal the aux's own counts, the loader re-reads it with its md5
  B2 write/read-back, schema tag, md5 + provenance sidecars, never overwritten; the CLI end to end (providers faked)
  R1 RED: a shifted row order is refused by the A2 comparison (the builder alone would accept it: same length) ; a wrong-length aux is refused by the builder
  R2 RED: a wrong tagger argument (the slot times doubled) fails the A2 comparison
  R3 RED: a wrong 2 s slot (tau 40) fails the A2 goal comparison
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _refcv8_rig as R  # noqa: E402
import build_r10_hier_aux as A  # noqa: E402
import build_r10_hier_const as B  # noqa: E402
from tanitad.data import v9_labels as V9  # noqa: E402
from tanitad.data.v2_dataset import stable_episode_id  # noqa: E402
from tanitad.refs import refcv10_hier as H  # noqa: E402

CLIPS = ["clip-aux-a", "clip-aux-b", "clip-aux-c"]
N_EPS = 3


def _bits(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32)).view(np.uint32)


def write_release(tmp_path, ds, name="v9_labels_train.npz"):
    """A tiny release in the builder's on-disk format: per clip rows k = 0 .. T_out + raw_offset - 1, now_s on the trainer's OWN label clock (`ds._clock_for`)."""
    rows = {k: [] for k in ("k", "now_s", "lat_v7id_a", "lat_v7id_b", "lon_v7id", "goal_y", "goal_w")}
    sids, row0, nrows, k0s = [], [], [], []
    rng = np.random.default_rng(3)
    r = 0
    for ep in ds.episodes:
        off = ds._raw_offset(ep)
        g0, dt, _src = ds._clock_for(ep)
        n = int(ep.frames.shape[0]) + off
        ks = np.arange(n)
        rows["k"].append(ks.astype(np.int16))
        rows["now_s"].append(g0 + ks * dt)
        lat = rng.integers(0, 8, n).astype(np.int16)
        lon = rng.integers(0, 8, n).astype(np.int16)
        lat[::7] = -100
        rows["lat_v7id_a"].append(lat)
        rows["lat_v7id_b"].append(lat)
        rows["lon_v7id"].append(lon)
        rows["goal_y"].append(rng.integers(0, 1 << 22, n).astype(np.uint32))
        rows["goal_w"].append(np.full(n, (1 << 22) - 1, np.uint32))
        sids.append(int(ep.episode_id))
        row0.append(r)
        nrows.append(n)
        k0s.append(0)
        r += n
    flat = {"row__" + k: np.concatenate(v) for k, v in rows.items()}
    clips = {"clip__sid": np.array(sids, np.int64), "clip__sha12": np.array(["abcdef012345"] * len(sids)), "clip__row0": np.array(row0),
             "clip__n_rows": np.array(nrows), "clip__k0": np.array(k0s)}
    p = Path(tmp_path) / name
    np.savez_compressed(p, **flat, **clips)
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    (Path(tmp_path) / (name[:-4] + ".manifest.json")).write_text(json.dumps({"schema": V9.SCHEMA, "split": "train", "npz_md5": md5}))
    return str(p), md5


@pytest.fixture(scope="module")
def T():
    return R.trainer()


@pytest.fixture(scope="module")
def rig(T, tmp_path_factory):
    cfg, model = R.build(T, True, n_alloc=4)
    eps = T._synth_episodes(N_EPS, cfg.core, seed=0, min_frames=130, clip_ids=CLIPS)
    ds = T.V3Dataset(eps, window=cfg.core.window, max_horizon=20, channels=cfg.core.encoder.in_channels)
    ds.ego_history = True
    d = tmp_path_factory.mktemp("hieraux")
    path, md5 = write_release(d, ds)
    rel = V9.load_v9_release(path, expect_md5=md5)
    arrays, meta = A.compute_aux(eps, rel, window=int(cfg.core.window), max_horizon=20, window_starts="all", T=T, log=lambda *_: None)
    return {"cfg": cfg, "model": model, "eps": eps, "ds": ds, "rel": rel, "path": path, "md5": md5, "dir": d, "aux": arrays, "meta": meta}


def real_step(T, rig, idx):
    """ONE real trainer step (`compute_losses_v3`, training mode) on the REAL dataset's items; returns (the batch, the prep `r8_before_forward` returned inside it)."""
    from tanitad.train import refcv8_train as r8train
    batch = torch.utils.data.default_collate([rig["ds"][i] for i in idx])
    b = len(idx)
    batch["lat_v7"] = torch.full((b,), -100, dtype=torch.long)       # the v7 tactical targets of the tiny rig: all ignored (the tags under test do not use them)
    batch["lon_v7"] = torch.full((b,), -100, dtype=torch.long)
    cap = []
    orig = r8train.r8_before_forward

    def spy(*a, **k):
        p = orig(*a, **k)
        cap.append(p)
        return p

    r8train.r8_before_forward = spy
    try:
        rig["model"].train()
        T.compute_losses_v3(rig["model"], batch, "cpu", mode="diffusion")
    finally:
        r8train.r8_before_forward = orig
    assert len(cap) == 1, "the trainer step must call r8_before_forward exactly once"
    return batch, cap[0]


SAMPLE = [0, 40, 100, 150, 222, 310, 335]            # ep0 t 0 / 40 / 100, ep1 t 44, ep2 t 2 / 80: the tag exists for t <= T - w - 60


def mismatches(T, rig, aux, idx, batch, prep) -> list[str]:
    """Which aux keys DIFFER (bit level) from what the real step computed for windows `idx`."""
    rows = rig["meta_rows"] if "meta_rows" in rig else window_rows(rig, aux)
    r = rows[idx]
    slot = list(T.v3.GOAL_TAU_STEPS).index(20)
    nan = float("nan")
    lt = torch.where(prep["lat_v"].bool(), prep["lat_t"], torch.full_like(prep["lat_t"], nan)).numpy()      # NaN = undefined: where the trainer's own mask says so
    ot = torch.where(prep["lon_v"].bool(), prep["lon_t"], torch.full_like(prep["lon_t"], nan)).numpy()
    want = {"gt_lat3": prep["gt_lat3"].numpy(), "gt_lon6": prep["gt_lon6"].numpy(), "cons_lat_t": _bits(lt), "cons_lon_t": _bits(ot),
            "goal2s_xy": _bits(batch["goal_tac"][:, slot, :2].numpy()), "goal2s_valid": batch["goal_tac_valid"][:, slot].numpy()}
    got = {"gt_lat3": aux["gt_lat3"][r], "gt_lon6": aux["gt_lon6"][r], "cons_lat_t": _bits(aux["cons_lat_t"][r]), "cons_lon_t": _bits(aux["cons_lon_t"][r]),
           "goal2s_xy": _bits(aux["goal2s_xy"][r]), "goal2s_valid": aux["goal2s_valid"][r]}
    bad = [k for k in A.AUX_KEYS if not np.array_equal(want[k], got[k])]
    for k, pk in (("cons_lat_v", "lat_v"), ("cons_lon_v", "lon_v")):                  # the stored masks are the trainer's masks
        if not np.array_equal(prep[pk].numpy().astype(bool), aux[k][r]):
            bad.append(k)
    return bad


def window_rows(rig, aux) -> np.ndarray:
    """window i -> release row, from the aux's own row_window (the inverse map the producer stores)."""
    rw = aux["row_window"]
    n_win = int(rig["meta"]["n_windows"])
    rows = np.full(n_win, -1, np.int64)
    for r, w in enumerate(rw):
        if w >= 0:
            rows[int(w)] = r
    assert (rows >= 0).all()
    return rows


# ------------------------------------------------------------------------------------------------------------------------------ A1 / A2 / A3
def test_A1_the_row_map_is_the_trainers_join_and_the_stored_keys_are_the_releases(T, rig):
    ds, rel, aux = rig["ds"], rig["rel"], rig["aux"]
    rows = window_rows(rig, aux)
    assert len(rows) == len(ds.index) == rig["meta"]["n_windows"]
    for i, (e_i, t) in enumerate(ds.index):
        ep = ds.episodes[e_i]
        k = int(t) + int(ds.window) - 1 + ds._raw_offset(ep)
        want = V9.row_for_now(rel, int(ep.episode_id), k, ds._now_s(ep, t))          # the trainer's refusing lookup
        assert int(rows[i]) == want
        assert int(aux["row_k"][want]) == k and int(aux["row_sid"][want]) == int(ep.episode_id)
    assert (aux["row_k"] == np.asarray(rel.rows["k"], dtype=np.int64)).all()
    assert len(np.unique(rows)) == len(rows)


def test_A2_bit_equal_to_a_real_trainer_step(T, rig):
    aux = rig["aux"]
    batch, prep = real_step(T, rig, SAMPLE)
    assert mismatches(T, rig, aux, SAMPLE, batch, prep) == []
    # non-vacuous: the sample holds windows WITH a tag, windows WITHOUT, defined and undefined constraint targets, valid and invalid 2 s goals
    gl = prep["gt_lat3"].numpy()
    assert (gl >= 0).sum() >= 3 and (gl < 0).sum() >= 2
    assert prep["lat_v"].any() and prep["lon_v"].any()
    gv = batch["goal_tac_valid"][:, list(T.v3.GOAL_TAU_STEPS).index(20)].numpy()
    assert gv.all()          # tau 20 = max_horizon 20: every trained window has its 2 s goal (the sentinel rows are the invalid ones, A3)


def test_A2b_every_window_of_the_rig_matches_the_trainer_computation(T, rig):
    """Beyond the sampled step: ALL windows, through the trainer's own functions on the REAL dataset items in the trainer's call shape (a 342-window sweep in chunks)."""
    ds, aux = rig["ds"], rig["aux"]
    rows = window_rows(rig, aux)
    stub = A._stub_model(T)
    for a in range(0, len(ds.index), 64):
        idx = list(range(a, min(a + 64, len(ds.index))))
        items = [ds[i] for i in idx]
        blk = A.window_prep(T, stub, items)
        r = rows[idx]
        for k in A.AUX_KEYS:
            got = aux[k][r]
            if got.dtype == np.float32:
                assert np.array_equal(_bits(got), _bits(blk[k])), k
            else:
                assert np.array_equal(got, blk[k]), k
    assert int(rig["meta"]["n_hyp_rows"]) > 10
    nw = aux["row_window"] >= 0
    assert (~aux["cons_lat_v"][nw]).any() or (~aux["cons_lon_v"][nw]).any(), "the rig must exercise an undefined constraint target"
    assert np.isnan(aux["cons_lat_t"][nw & ~aux["cons_lat_v"][:, 0] & ~aux["cons_lat_v"][:, 1]]).all()
    assert np.isfinite(aux["cons_lat_t"][aux["cons_lat_v"]]).all()


def test_A3_rows_no_window_maps_to_carry_the_sentinel(rig):
    aux = rig["aux"]
    none = aux["row_window"] < 0
    assert none.any() and (~none).any()
    assert (aux["gt_lat3"][none] == -1).all() and (aux["gt_lon6"][none] == -1).all()
    assert np.isnan(aux["goal2s_xy"][none]).all() and np.isnan(aux["cons_lat_t"][none]).all() and np.isnan(aux["cons_lon_t"][none]).all()
    assert not aux["goal2s_valid"][none].any()
    assert rig["meta"]["n_release_rows"] == len(aux["gt_lat3"]) == int(rig["rel"].n_rows)


def test_A4_window_starts_first_and_limit(T, rig):
    cfg, eps, rel = rig["cfg"], rig["eps"], rig["rel"]
    a1, m1 = A.compute_aux(eps, rel, window=int(cfg.core.window), max_horizon=20, window_starts="first", T=T, log=lambda *_: None)
    assert m1["n_windows"] == N_EPS and int((a1["row_window"] >= 0).sum()) == N_EPS
    a2, m2 = A.compute_aux(eps, rel, window=int(cfg.core.window), max_horizon=20, window_starts="all", limit=1, T=T, log=lambda *_: None)
    assert m2["limit"] == 1 and m2["n_episodes"] == 1
    filled = a2["row_window"] >= 0
    assert filled.any() and set(a2["row_sid"][filled].tolist()) == {int(eps[0].episode_id)}
    assert m2["n_release_rows"] == int(rel.n_rows)                       # still one row per release row


# ------------------------------------------------------------------------------------------------------------------------------ B
def test_B1_the_const_builder_consumes_the_file(T, rig, tmp_path):
    aux, meta = rig["aux"], rig["meta"]
    out = tmp_path / "aux.npz"
    md5 = A.write_aux(out, aux, meta, {"schema": A.SCHEMA})
    tab = tmp_path / "const.json"
    rc = B.main(["--out", str(tab), "--aux", str(out), "--v9-release", rig["path"], "--v9-md5", rig["md5"]])
    assert rc == 0
    tm = (tmp_path / "const.json.md5").read_text().strip()
    t = H.load_table(tab, tm)
    doc = json.loads(tab.read_text())
    m = doc["meta"] if "meta" in doc else doc
    assert int(m["n_rows"]) == int(rig["rel"].n_rows)
    assert int(m["n_hyp_rows"]) == int(((aux["gt_lat3"] >= 0) & (aux["gt_lon6"] >= 0)).sum()) > 0
    ok = aux["goal2s_valid"] & np.isfinite(aux["goal2s_xy"]).all(1)
    assert int(m["n_goal2s_rows"]) == int(ok.sum()) > 0
    assert m["source"]["aux_md5"] == md5
    # the 2 s goal in the table is the mean of the valid goals: the aux's numbers reach the table
    want = aux["goal2s_xy"][ok].astype(np.float64).mean(0)
    assert np.allclose(np.asarray(t.arrays["goal2s_xy"] if hasattr(t, "arrays") else doc["arrays"]["goal2s_xy"], dtype=np.float64), want, atol=1e-6)


def test_B2_write_readback_sidecars_never_overwrite(rig, tmp_path):
    out = tmp_path / "a.npz"
    md5 = A.write_aux(out, rig["aux"], rig["meta"], {"schema": A.SCHEMA, "v9_release": {"md5": rig["md5"]}})
    z = np.load(out, allow_pickle=False)
    assert str(z["schema"]) == A.SCHEMA == H.AUX_SCHEMA and set(A.AUX_KEYS) <= set(z.files)
    assert (tmp_path / "a.npz.md5").read_text().strip() == md5 == hashlib.md5(out.read_bytes()).hexdigest()
    prov = json.loads((tmp_path / "a.npz.provenance.json").read_text())
    assert prov["v9_release"]["md5"] == rig["md5"] and prov["meta"]["n_windows"] == rig["meta"]["n_windows"] and prov["aux_md5"] == md5
    assert json.loads(str(z["provenance_json"]))["meta"]["n_release_rows"] == rig["meta"]["n_release_rows"]
    with pytest.raises(SystemExit, match="never overwritten"):
        A.write_aux(out, rig["aux"], rig["meta"], {})
    assert A.AUX_KEYS == B.AUX_KEYS


def test_B3_the_cli_end_to_end_with_faked_providers(T, rig, tmp_path, monkeypatch):
    import tanitad.data.v2_dataset as V2
    monkeypatch.setattr(V2, "build_v2_providers", lambda *a, **k: rig["eps"])
    out = tmp_path / "cli.npz"
    rc = A.main(["--out", str(out), "--v9-release", rig["path"], "--v9-md5", rig["md5"], "--v2-cache", "x", "--window", str(int(rig["cfg"].core.window)),
                 "--window-starts", "all"])
    assert rc == 0
    z = np.load(out, allow_pickle=False)
    for k in A.AUX_KEYS:
        assert np.array_equal(_bits(z[k]) if z[k].dtype == np.float32 else z[k], _bits(rig["aux"][k]) if rig["aux"][k].dtype == np.float32 else rig["aux"][k]), k
    prov = json.loads(str(z["provenance_json"]))
    assert prov["v9_release"]["md5"] == rig["md5"] and prov["sources"]["r8_before_forward_sha1"] and prov["builder_blob"]
    with pytest.raises(V9.V9LabelError):                                             # a wrong release md5 is refused before anything is read
        A.main(["--out", str(tmp_path / "bad.npz"), "--v9-release", rig["path"], "--v9-md5", "0" * 32, "--v2-cache", "x"])


# ------------------------------------------------------------------------------------------------------------------------------ RED arms
def test_R1_red_a_shifted_row_order_fails_A2_and_a_short_file_fails_the_builder(T, rig, tmp_path):
    aux = rig["aux"]
    batch, prep = real_step(T, rig, SAMPLE)
    assert mismatches(T, rig, aux, SAMPLE, batch, prep) == []                       # the control: the true file passes
    shifted = {k: np.roll(v, 1, axis=0) for k, v in aux.items() if k in A.AUX_KEYS}
    shifted.update({k: aux[k] for k in A.EXTRA_KEYS})
    bad = mismatches(T, rig, shifted, SAMPLE, batch, prep)
    assert bad, "a shifted row order must fail the bit comparison"
    # the builder alone cannot see it (same length): that is exactly why A2 exists
    arrays, _ = B.build_table({k: rig["rel"].rows[k] for k in ("lat_v7id_a", "lon_v7id", "goal_y", "goal_w")}, shifted)
    assert arrays["logp_lat3"].shape == (3,)
    short = {k: v[:-1] for k, v in aux.items() if k in A.AUX_KEYS}
    with pytest.raises(ValueError, match="not row-aligned"):
        B.build_table({k: rig["rel"].rows[k] for k in ("lat_v7id_a", "lon_v7id", "goal_y", "goal_w")}, short)


def test_R2_red_a_wrong_tagger_argument_fails_A2(T, rig, monkeypatch):
    batch, prep = real_step(T, rig, SAMPLE)
    orig = T.r8c.tag_paths

    def doubled(paths, v0, slot_t):                                                  # the wrong argument: every slot time x2
        return orig(paths, v0, [2.0 * s for s in slot_t])

    monkeypatch.setattr(T.r8c, "tag_paths", doubled)
    bad_aux, _ = A.compute_aux(rig["eps"], rig["rel"], window=int(rig["cfg"].core.window), max_horizon=20, window_starts="all", T=T, log=lambda *_: None)
    monkeypatch.undo()
    bad = mismatches(T, rig, bad_aux, SAMPLE, batch, prep)
    assert "gt_lat3" in bad or "gt_lon6" in bad, bad


def test_R3_red_a_wrong_2s_slot_fails_the_goal_comparison(T, rig, monkeypatch):
    batch, prep = real_step(T, rig, SAMPLE)
    real_index = list(T.v3.GOAL_TAU_STEPS).index
    assert real_index(20) == 0 and real_index(40) == 1
    # the producer reads the slot of tau 40 instead of 20: simulate by pointing the lookup at the wrong tau
    src = A.window_prep

    def wrong(T_, stub, items):
        blk = src(T_, stub, items)
        goal = torch.stack([it["goal_tac"] for it in items])
        gv = torch.stack([it["goal_tac_valid"] for it in items])
        blk["goal2s_xy"] = goal[:, 1, :2].numpy().astype(np.float32)
        blk["goal2s_valid"] = gv[:, 1].numpy().astype(bool)
        return blk

    monkeypatch.setattr(A, "window_prep", wrong)
    bad_aux, _ = A.compute_aux(rig["eps"], rig["rel"], window=int(rig["cfg"].core.window), max_horizon=20, window_starts="all", T=T, log=lambda *_: None)
    monkeypatch.undo()
    assert "goal2s_xy" in mismatches(T, rig, bad_aux, SAMPLE, batch, prep)


def test_R4_the_producer_reads_no_pixels(T, rig):
    """The shim hands the dataset zero 1 x 1 frames: the aux is identical whatever the real frames hold (here: ALL real frames zeroed)."""
    zeroed = []
    import types
    for e in rig["eps"]:
        zeroed.append(types.SimpleNamespace(frames=torch.zeros_like(e.frames), actions=e.actions, poses=e.poses, episode_id=e.episode_id))
    a2, _ = A.compute_aux(zeroed, rig["rel"], window=int(rig["cfg"].core.window), max_horizon=20, window_starts="all", T=T, log=lambda *_: None)
    for k in A.AUX_KEYS:
        x, y = rig["aux"][k], a2[k]
        assert np.array_equal(_bits(x) if x.dtype == np.float32 else x, _bits(y) if y.dtype == np.float32 else y), k
    f = A.pose_only(rig["eps"][0]).frames
    assert f.shape == rig["eps"][0].frames.shape and f[0:3].shape[2:] == (1, 1)
