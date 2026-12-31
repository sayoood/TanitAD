"""CPU tests for vdt_dump.py (PREREG_VDAC_TRK B2). Needs the REFe tip's refe/ dir: TANITAD_REFE_PKG=<dir containing refe/> (model.py, aux_drivable_head.py, field_loss.py).
    CUDA_VISIBLE_DEVICES=-1 TANITAD_REFE_PKG=... python -m pytest -q test_vdt_dump.py     
Integration (planner on real tokens) is NOT covered here: see B23_REPORT.md, "integration step"."""
import io
import json
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vdt_dump as V  # noqa: E402

ADH, FL = V._refe_modules()
NX, NY = 40, 32
XC = -8.0 + (np.arange(NX) + 0.5) * 2.0          # cell-centre x (m)
YC = -32.0 + (np.arange(NY) + 0.5) * 2.0
HL, HW, R2C = FL.HALF_LENGTH, FL.HALF_WIDTH, FL.REAR_AXLE_TO_CENTER


def field(fn):
    return torch.tensor(fn(XC[:, None], YC[None, :]), dtype=torch.float32)[None]          # [1, 40, 32]


def straight(y=0.0, x0=0.0, x1=10.0, h=0.0, T=41):
    t = np.linspace(0.0, 1.0, T)
    return torch.tensor(np.stack([x0 + (x1 - x0) * t, np.full(T, y), np.full(T, h)], -1), dtype=torch.float64)[None, None]   # [1,1,T,3]


def test_all_positive_field_no_veto():
    d, oob = V.min_sdf_tracked(field(lambda x, y: np.full((NX, NY), 3.0)), straight(y=4.0))
    assert d.shape == (1, 1) and float(d) == pytest.approx(3.0, abs=1e-6) and float(oob) == 0.0
    agg = np.random.default_rng(0).random(64)
    for pick in (0, 17, 63):
        assert V.veto_pick(agg, np.full(64, 3.0), 0.0, pick) == int(np.argmax(agg))        # nothing vetoed: the argmax over everyone


def test_hand_computed_linear_x():
    # sdf = 0.1 * x: bilinear of a linear field is exact inside the centre lattice; the minimum is the rear corner at t = 0: x = R2C - HL = -1.127 m
    d, _ = V.min_sdf_tracked(field(lambda x, y: 0.1 * x + 0 * y), straight(y=0.0, x0=0.0, x1=10.0))
    assert float(d) == pytest.approx(0.1 * (R2C - HL), abs=2e-6)
    assert float(d) == pytest.approx(-0.1127, abs=1e-6)


def test_hand_computed_linear_y_and_yflip_differs():
    f = field(lambda x, y: 0.1 * y + 0 * x)
    tr = straight(y=5.0)
    d, _ = V.min_sdf_tracked(f, tr)
    assert float(d) == pytest.approx(0.1 * (5.0 - HW), abs=2e-6)                      # 0.38515
    d_flip, _ = V.min_sdf_tracked(torch.flip(f, dims=[2]), tr)                         # y-flipped field: sdf'(y) = sdf(-y)
    assert float(d_flip) == pytest.approx(-0.1 * (5.0 + HW), abs=2e-6)                 # -0.61485
    assert abs(float(d) - float(d_flip)) > 0.9


def test_yaw_enters_the_footprint():
    # heading pi/2 swaps length and width in x: min corner x of a stationary footprint on the rear axle
    st = torch.tensor([[[[0.0, 0.0, np.pi / 2]]]], dtype=torch.float64)
    d, _ = V.min_sdf_tracked(field(lambda x, y: 0.1 * x + 0 * y), st)
    assert float(d) == pytest.approx(-0.1 * HW, abs=2e-6)                              # corners at x = ±HW (centre sits R2C ahead along +y)


def test_out_of_extent_is_plus_six_and_reported():
    d, oob = V.min_sdf_tracked(field(lambda x, y: np.full((NX, NY), -2.0)), straight(x0=100.0, x1=110.0))
    assert float(d) == 6.0 and float(oob) == 1.0


def test_equals_feed_scalars_min_on_the_planned_poses():
    # d_k on the 40 interpolated planned poses (t = 0.1..4.0) == feed_scalars' "min" bit for bit (same footprint, same sampler)
    g = torch.Generator().manual_seed(3)
    sdf = (torch.randn(1, NX, NY, generator=g) * 3.0).clamp(-6, 6)
    traj = torch.zeros(1, 2, 20, 3)
    traj[0, 0, :, 0] = torch.linspace(0.5, 30.0, 20)
    traj[0, 1, :, 0] = torch.linspace(0.5, 20.0, 20)
    traj[0, 1, :, 1] = torch.linspace(0.2, 6.0, 20)
    traj[0, 1, :, 2] = torch.linspace(0.0, 0.4, 20)
    feats, _ = ADH.feed_scalars(sdf, traj)
    poses = FL.poses_10hz_navsim(traj)[..., 1:, :]
    mine, _ = V.min_sdf_tracked(sdf, poses.to(torch.float32))
    assert torch.allclose(mine, feats[..., 0], atol=1e-5), (mine, feats[..., 0])


def test_to_ego_frame_consistent():
    rng = np.random.default_rng(1)
    x0, y0, h0 = 600.0, -1200.0, 2.3
    ego = np.concatenate([rng.uniform(0, 30, (41, 1)), rng.uniform(-3, 3, (41, 1)), rng.uniform(-0.3, 0.3, (41, 1))], -1)
    c, s = np.cos(h0), np.sin(h0)
    glob = np.stack([x0 + ego[:, 0] * c - ego[:, 1] * s, y0 + ego[:, 0] * s + ego[:, 1] * c, ego[:, 2] + h0], -1)
    assert np.allclose(V.to_ego_frame(glob, (x0, y0, h0)), ego, atol=1e-9)
    f = field(lambda x, y: 0.05 * x - 0.02 * y)
    a, _ = V.min_sdf_tracked(f, torch.tensor(ego)[None, None])
    b, _ = V.min_sdf_tracked(f, torch.tensor(V.to_ego_frame(glob, (x0, y0, h0)))[None, None])
    assert float(a) == float(b)


def test_veto_pick_rule():
    agg = np.array([0.1, 0.9, 0.5, 0.8])
    d = np.array([1.0, -1.0, 1.0, 1.0])
    assert V.veto_pick(agg, d, 0.0, 1) == 3                                            # the top one (k=1) is vetoed: next best survivor
    assert V.veto_pick(agg, np.full(4, -5.0), 0.0, 1) == 1                             # always-veto falls back to C1's pick
    assert V.veto_pick(agg, d, -2.0, 1) == 1                                           # margin below every d: nothing vetoed


def _head_sd(seed):
    h = ADH.build_head(ADH.AuxDrivableConfig(seed=seed))
    return h, {k: v.clone() for k, v in h.state_dict().items()}


def test_load_head_formats_and_run_heads(tmp_path):
    h, sd = _head_sd(0)
    for name, obj in (("bare", sd), ("wrapped", {"head": sd}), ("prefixed", {"state_dict": {"head." + k: v for k, v in sd.items()}})):
        p = str(tmp_path / f"{name}.pt")
        torch.save(obj, p)
        hh, sha = V.load_head(p, depth=2)
        assert len(sha) == 64 and not any(q.requires_grad for q in hh.parameters()) and not hh.training
    with pytest.raises(Exception):
        V.load_head(p, depth=1)                                                        # strict: a wrong depth does not load
    heads = {"s0": V.load_head(str(tmp_path / "bare.pt"))[0], "s1": V.load_head(str(tmp_path / "prefixed.pt"))[0]}
    ctx = torch.randn(1, 200, 256)
    before = ctx.clone()
    out = V.run_heads(heads, ctx)
    assert torch.equal(ctx, before) and not ctx.requires_grad
    lg, sdf = out["s0"]
    assert lg.shape == (40, 32) and sdf.shape == (40, 32) and sdf.dtype == np.float32 and np.abs(sdf).max() <= 6.0
    with torch.no_grad():
        ref_lg, ref_sd = h.eval()(ctx)
    assert np.array_equal(sdf, ref_sd[0].numpy()) and np.array_equal(lg, ref_lg[0].numpy())     # the loaded head IS the saved head
    assert np.array_equal(out["s0"][1], out["s1"][1])                                  # same weights -> same field; one tap feeds all heads


def _mk(n=5, seed=0):
    r = np.random.default_rng(seed)
    return ([f"t{i:02d}" for i in range(n)], r.normal(size=(n, 64, 6)).astype(np.float32), r.integers(0, 64, n).astype(np.int64),
            r.normal(size=(n, 64, 8, 3)).astype(np.float32))


def test_ctrl_plan_bit_identical_and_detects_one_ulp():
    tok, lg, pk, p8 = _mk()
    rp = {"token": np.array(tok), "logits": lg, "pick": pk, "proposals": p8}
    rt = {"token": np.array(tok[::-1]), "s_plan": lg[::-1].copy(), "k_ship": pk[::-1].copy()}
    r = V.ctrl_plan(tok, lg, pk, p8, rp, rt)
    assert r["pass_bit_identical"] and r["props"]["logits"]["n_bit_equal"] == 5 and r["trk"]["s_plan"]["max_abs_diff"] == 0.0
    lg2 = lg.copy()
    lg2[2, 5, 1] = np.nextafter(lg2[2, 5, 1], np.float32(10))
    r2 = V.ctrl_plan(tok, lg2, pk, p8, rp, rt)
    assert not r2["pass_bit_identical"] and r2["props"]["logits"]["n_bit_equal"] == 4 and 0 < r2["props"]["logits"]["max_abs_diff"] < 1e-5
    r3 = V.ctrl_plan(tok + ["zz"], np.concatenate([lg, lg[:1]]), np.concatenate([pk, pk[:1]]), np.concatenate([p8, p8[:1]]), rp, rt)
    assert not r3["pass_bit_identical"] and r3["props"]["n_missing_in_ref"] == 1                 # an absent token is counted, never skipped
    pk2 = pk.copy()
    pk2[0] = (pk2[0] + 1) % 64
    assert not V.ctrl_plan(tok, lg, pk2, p8, rp, rt)["pass_bit_identical"]


def test_save_npz_det_bytes_and_verify_dir(tmp_path):
    tok, lg, pk, p8 = _mk(4, 7)
    a, b = str(tmp_path / "a.npz"), str(tmp_path / "b.npz")
    V.save_npz_det(a, token=np.array(tok), logits=lg, pick=pk, props8=p8)
    V.save_npz_det(b, token=np.array(tok), logits=lg, pick=pk, props8=p8)
    assert open(a, "rb").read() == open(b, "rb").read()
    d = tmp_path / "dump"
    d.mkdir()
    os.replace(a, d / "L1.npz")
    ref = tmp_path / "ref.npz"
    np.savez(ref, token=np.array(tok), logits=lg, pick=pk, proposals=p8)
    reft = tmp_path / "reft.npz"
    np.savez(reft, token=np.array(tok), s_plan=lg, k_ship=pk)
    assert V.verify_dir(str(d), str(ref), str(reft))["pass_bit_identical"]



# ======================================================================================================================
# B5 CONTRACT: per-log dump (written by the dumper's own writer) + tracker parts -> V.assemble -> vdt_read.py's own loader
# ======================================================================================================================
def _reader():
    d = os.environ.get("VDT_READ_DIR") or HERE
    for cand in (d, os.path.join(HERE, "..", "..", "..", "b45", "raw", "2026-11-28-vdactrk")):
        if os.path.exists(os.path.join(cand, "vdt_read.py")):
            sys.path.insert(0, cand)
            import vdt_read as R
            return R
    pytest.skip("vdt_read.py not found (set VDT_READ_DIR)")


def _write_dump_log(dirp, log, toks, heads, seed):
    """what main() writes for one log: the SAME key set, through V.run_heads + V.save_npz_det."""
    r = np.random.default_rng(seed)
    n = len(toks)
    arrs = {"log": np.array(log), "split": np.array("navtest"), "token": np.array(toks), "props": r.normal(size=(n, 64, 20, 3)).astype(np.float32),
            "props8": r.normal(size=(n, 64, 8, 3)).astype(np.float32), "logits": r.normal(size=(n, 64, 6)).astype(np.float32), "pick": r.integers(0, 64, n).astype(np.int64),
            "ego": r.normal(size=(n, 7)).astype(np.float32), "cmd": r.normal(size=(n, 4)).astype(np.float32), "meta": np.array(json.dumps({"tool": V.TOOL}))}
    sd, lg = {k: [] for k in heads}, {k: [] for k in heads}
    for i in range(n):
        out = V.run_heads(heads, torch.randn(1, 300, 256, generator=torch.Generator().manual_seed(seed * 100 + i)))
        for k, (l, s) in out.items():
            sd[k].append(s); lg[k].append(l)
    for k in heads:
        arrs[f"sdf__{k}"] = np.stack(sd[k]); arrs[f"logit__{k}"] = np.stack(lg[k])
    V.save_npz_det(os.path.join(dirp, f"{log}.npz"), **arrs)
    return arrs


def _trk_parts(dirp, toks, seed=0):
    r = np.random.default_rng(seed)
    half = len(toks) // 2
    ref = {}
    for pi, tk in enumerate((toks[:half], toks[half:])):
        origin = np.concatenate([r.uniform(500, 700, (len(tk), 2)), r.uniform(-3, 3, (len(tk), 1))], 1)
        x = np.zeros((len(tk), 64, 41, 3))
        for j in range(len(tk)):                       # global tracks: ego-frame straight lines of random lateral offset, rotated into the global frame
            ego = np.stack([np.linspace(0, 20, 41)[None, :] * np.ones((64, 1)), r.uniform(-8, 8, (64, 1)) * np.ones((1, 41)), np.zeros((64, 41))], -1)
            c, s_ = np.cos(origin[j, 2]), np.sin(origin[j, 2])
            x[j] = np.stack([origin[j, 0] + ego[..., 0] * c - ego[..., 1] * s_, origin[j, 1] + ego[..., 0] * s_ + ego[..., 1] * c, ego[..., 2] + origin[j, 2]], -1)
            ref[tk[j]] = ego
        np.savez(os.path.join(dirp, f"trk_{pi}of2_part0000.npz"), idx=np.arange(len(tk)), token=np.array(tk, dtype="U16"), origin=origin, vp=np.zeros((len(tk), 6)), raw_xyh=x, trk_xyh=x,
                 d0=np.zeros((len(tk), 64)), d1=np.zeros((len(tk), 64)), sec=np.zeros(len(tk)))
    return ref


def test_assemble_matches_the_reader_contract(tmp_path):
    R = _reader()
    heads = {}
    for nm, sd_ in (("s0", 0), ("s1", 1), ("shuf", 2)):
        h, sdict = _head_sd(sd_)
        torch.save(sdict, str(tmp_path / f"{nm}.pt"))
        heads[nm] = V.load_head(str(tmp_path / f"{nm}.pt"))[0]
    dump = tmp_path / "dump"
    dump.mkdir()
    toks1, toks2 = [f"{i:016x}" for i in range(1, 5)], [f"{i:016x}" for i in range(5, 9)]
    a1 = _write_dump_log(str(dump), "logA", toks1, heads, 1)
    a2 = _write_dump_log(str(dump), "logB", toks2, heads, 2)
    trk_dir = tmp_path / "trk"
    trk_dir.mkdir()
    ego_ref = _trk_parts(str(trk_dir), toks2 + toks1)                       # tracker order differs from the dump's
    out = tmp_path / "nt.npz"
    V.assemble(str(dump), V.load_trk(str(trk_dir / "trk_*of2_part*.npz")), str(out))
    d = R.load_dump(str(out))
    N = 8
    assert sorted(d) == sorted(["token", "s_plan", "k_ship", "dk_HT_s0", "dk_HT_s1", "dk_HT_SHUF"])            # EXACTLY the navtest contract of vdt_read.py's docstring
    assert d["token"].astype(str).tolist() == toks1 + toks2 and d["s_plan"].shape == (N, 64, 6) and d["s_plan"].dtype == np.float32 and d["k_ship"].shape == (N,) and d["k_ship"].dtype.kind == "i"
    assert np.array_equal(d["s_plan"], np.concatenate([a1["logits"], a2["logits"]])) and np.array_equal(d["k_ship"], np.concatenate([a1["pick"], a2["pick"]]))
    for k in ("dk_HT_s0", "dk_HT_s1", "dk_HT_SHUF"):
        assert d[k].shape == (N, 64) and d[k].dtype == np.float32 and np.isfinite(d[k]).all()
    # d_k is the card's quantity: re-derive token 0's value straight from min_sdf_tracked on the ego-frame tracks
    sdf0 = torch.from_numpy(a1["sdf__s0"][0:1])
    want, _ = V.min_sdf_tracked(sdf0, torch.from_numpy(ego_ref[toks1[0]])[None])
    assert np.allclose(d["dk_HT_s0"][0], want[0].numpy(), atol=1e-5)
    assert not np.array_equal(d["dk_HT_s0"], d["dk_HT_s1"])                 # different heads -> different fields
    A = np.random.default_rng(0).random((N, 64))
    k = R.veto_pick(A, d["dk_HT_s0"], 0.0, d["k_ship"])                      # the reader's own rule runs on the assembled arrays
    assert k.shape == (N,) and ((k >= 0) & (k < 64)).all()
    # byte-determinism, and a dumped token without a tracker record is a hard failure
    out2 = tmp_path / "nt2.npz"
    V.assemble(str(dump), V.load_trk(str(trk_dir / "trk_*of2_part*.npz")), str(out2))
    assert open(out, "rb").read() == open(out2, "rb").read()
    with pytest.raises(SystemExit):
        V.assemble(str(dump), {t: v for t, v in V.load_trk(str(trk_dir / "trk_*of2_part*.npz")).items() if t != toks2[0]}, str(tmp_path / "bad.npz"))
    # HC40: + dk_HT_s0_flip, props8, log
    hc = tmp_path / "hc.npz"
    V.assemble(str(dump), V.load_trk(str(trk_dir / "trk_*of2_part*.npz")), str(hc), hc40=True)
    h = R.load_dump(str(hc))
    assert sorted(h) == sorted(["token", "s_plan", "k_ship", "dk_HT_s0", "dk_HT_s1", "dk_HT_SHUF", "dk_HT_s0_flip", "props8", "log"])
    assert h["props8"].shape == (N, 64, 8, 3) and h["props8"].dtype == np.float32 and h["log"].astype(str).tolist() == ["logA"] * 4 + ["logB"] * 4
    assert h["dk_HT_s0_flip"].shape == (N, 64) and not np.array_equal(h["dk_HT_s0_flip"], h["dk_HT_s0"]) and np.array_equal(h["dk_HT_s0"], d["dk_HT_s0"])
