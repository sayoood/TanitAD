"""Tests of card ADD158's tools (CPU, fake files): crop indices, token order check, store build (the build and the start-rule stop), every arm's dry run with the reference
read beside, and the head's two token types."""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "leadspeed"), os.path.join(HERE, "..", "leadacc"), HERE):
    sys.path.insert(0, p)
import build_store as B  # noqa: E402
import grid as G  # noqa: E402
import leadacc as A  # noqa: E402
import train_full_box2 as F  # noqa: E402
import train_grid_dev as TG  # noqa: E402

torch = pytest.importorskip("torch")
T = 40


def _grids(rng):
    t8 = (rng.normal(size=(T, 8, 20, 1024)) * 0.5).astype(np.float32)
    t4 = t8.reshape(T, 4, 2, 10, 2, 1024).mean((2, 4)).reshape(T, 40, 1024)
    return t4, t8.reshape(T, 160, 1024)


def _clip(path, rng):
    t4, t8 = _grids(rng)
    torch.save({"pool4x10": torch.from_numpy(t4).to(torch.float8_e4m3fn), "pool8x20": torch.from_numpy(t8).to(torch.float8_e4m3fn),
                "v": torch.from_numpy(rng.uniform(5, 15, T).astype(np.float32))}, path)


def _fake(tmp, rng, n_corpus=30, n_eval=4):
    corp, ev = os.path.join(tmp, "corpus"), os.path.join(tmp, "eval")
    shapes = {"pool4x10": [T, 40, 1024], "pool8x20": [T, 160, 1024]}
    man, sha, k, has, lead, gap = [], [], [], [], [], []
    for d in (corp, ev):
        os.makedirs(os.path.join(d, "clips"))
    for i in range(n_corpus):
        cid, s12 = "c%04d" % i, "s%011d" % i
        _clip(os.path.join(corp, "clips", cid + ".pt"), rng)
        man.append({"clip": cid, "sha12": s12, "file": "clips/%s.pt" % cid, "shapes": shapes})
        g0 = rng.uniform(10, 40)
        acc = rng.normal(0, 0.02)
        for kk in range(2 * T):
            sha.append(s12); k.append(kk); has.append(1); lead.append(1); gap.append(g0 + 0.05 * kk + acc * kk * kk)
    open(os.path.join(corp, "manifest.jsonl"), "w").write("\n".join(json.dumps(r) for r in man))
    lf = os.path.join(tmp, "lead.npz")
    np.savez(lf, sha12=np.array(sha), k=np.array(k), has=np.array(has), lead=np.array(lead), gap=np.array(gap, np.float32))
    em, off = [], []
    for i in range(n_eval):
        cid = "e%04d" % i
        p = os.path.join(ev, "clips", cid + ".pt")
        _clip(p, rng)
        em.append({"clip": cid, "file": "clips/%s.pt" % cid, "shapes": shapes, "md5": hashlib.md5(open(p, "rb").read()).hexdigest(), "bytes": os.path.getsize(p)})
        off.append(i * T)
    open(os.path.join(ev, "manifest.jsonl"), "w").write("\n".join(json.dumps(r) for r in em))
    jf = os.path.join(tmp, "join.npz")
    N = n_eval * T
    np.savez(jf, clip=np.array([r["clip"] for r in em]), off=np.array(off), n=np.full(n_eval, T), has=np.ones(N, bool), lead_valid=np.ones(N, np.int8),
             lead_gap=np.tile(20 + 0.1 * np.arange(T) + 0.002 * np.arange(T) ** 2, n_eval).astype(np.float32))
    return corp, ev, lf, jf


def test_crop_indices_and_frames():
    assert len(G.CROP_IDX) == 32 and G.CROP_IDX[0] == 2 * 20 + 6 and G.CROP_IDX[-1] == 5 * 20 + 13
    t4 = np.zeros((3, 40, 1024), np.uint8)
    t8 = np.zeros((3, 160, 1024), np.uint8)
    t8[:, :, 0] = np.arange(160)
    f = G.frames72(t4, t8)
    assert f.shape == (3, 72, 1024) and f[0, 40:, 0].tolist() == G.CROP_IDX.tolist()


def test_order_check_tells_row_from_column():
    rng = np.random.default_rng(0)
    t4, t8 = _grids(rng)
    rr, rc = G.order_check(t4, t8)
    assert rr > 0.999 and rc < 0.9


def test_head_types_and_reach():
    torch.manual_seed(0)
    h = G.make_grid_head(25, (1, 2, 4), (40, 32), d_in=16, width=8).eval()
    x = torch.randn(2, 25, 72, 16)
    v = torch.ones(2, 25, dtype=torch.bool)
    o = h(x, v)
    x2 = x.clone()
    x2[:, :, 40:] = torch.randn_like(x2[:, :, 40:])
    assert o.shape == (2, 4) and not torch.allclose(o, h(x2, v))                              # the crop tokens reach the output
    x3 = x.clone()
    x3[:, 0] = torch.randn_like(x3[:, 0])
    assert not torch.allclose(o, h(x3, v))                                                     # the first of 25 frames reaches it (receptive field 29)
    assert len(h.projs) == 2 and len(G.make_grid_head(25, (1, 2, 4), (32,), d_in=16, width=8).projs) == 1


def _build(tmp, rng, **kw):
    corp, ev, lf, jf = _fake(tmp, rng)
    root = os.path.join(tmp, "store")
    r = B.main(["--root", root, "--src-train", corp, "--src-eval", ev, "--leadf", lf, "--no-sha-pins", "--rule-min-gb", str(kw.get("min_gb", 0)), "--guard-gb", "0"])
    return r, root, lf, jf


def test_build_and_controls(tmp_path):
    r, root, lf, jf = _build(str(tmp_path), np.random.default_rng(1))
    assert r["status"] == "BUILT", r.get("traceback") or r
    assert r["rule"]["plan"] == "B2" and r["split"] == {"fit": 27, "held_out": 3, "eval": 4}
    assert all(v["PASS"] for v in r["controls"].values()), r["controls"]
    r2 = B.main(["--root", root, "--src-train", os.path.join(str(tmp_path), "corpus"), "--src-eval", os.path.join(str(tmp_path), "eval"), "--leadf", lf, "--no-sha-pins", "--guard-gb", "0"])
    assert r2["status"] == "BUILT" and r2["store_manifest_sha256"] == r["store_manifest_sha256"]          # resumable, same store


def test_build_start_rule_stops(tmp_path):
    r, root, lf, jf = _build(str(tmp_path), np.random.default_rng(2), min_gb=1e9)
    assert r["status"] == "STOPPED" and r["rule"]["plan"] == "STOP" and "START-RULE" in r["stopped"]
    assert not os.path.exists(os.path.join(root, "STORE_MANIFEST.jsonl"))


@pytest.mark.parametrize("arm", sorted(G.ARMS))
def test_dry_run_every_arm(tmp_path, arm):
    r, root, lf, jf = _build(str(tmp_path), np.random.default_rng(3))
    assert r["status"] == "BUILT"
    c = A.ARMS["K25D"]
    torch.manual_seed(5)
    ref = os.path.join(str(tmp_path), "k25d.pt")
    torch.save(A.make_acc_head(c["H"], c["dil"], c["motion"]).state_dict(), ref)
    out = os.path.join(str(tmp_path), "run")
    g = TG.main(["--arm", arm, "--out", out, "--root", root, "--leadf", lf, "--join", jf, "--steps", "6", "--ckpt-every", "3", "--no-guard", "--no-marker",
                 "--ref-ckpt", ref, "--ref-sha", F.sha_file(ref)[:16]])
    assert "error" not in g, g.get("traceback")
    for k in ("c1_run", "c2_disjoint", "c3_planted_read", "c4_checkpoint", "c5_store_bytes", "c6_window", "c7_d_trained", "k3_token_slice"):
        assert g["controls"][k]["PASS"], (k, g["controls"][k])
    assert g["held_out"]["n_A"] > 0 and g["eval141"]["n_A"] > 0
    assert "dA" in g["paired_vs_K25D_held_out"] and "dA" in g["paired_vs_K25D_eval141"]
    assert g["name"].startswith("GRID8X20-") and g["cfg"]["token_slice"] == ([0, 72] if arm == "G25DC" else [40, 72])


def test_trainer_refuses_unbuilt_store(tmp_path):
    root = os.path.join(str(tmp_path), "s")
    os.makedirs(root)
    json.dump({"status": "STOPPED"}, open(os.path.join(root, "BUILD.json"), "w"))
    g = TG.main(["--arm", "G25D", "--out", os.path.join(str(tmp_path), "o"), "--root", root, "--leadf", "x", "--join", "x", "--no-marker"])
    assert "store not built" in g["error"]


def test_box2_lock_semantics(tmp_path):
    import box2_lock as BL
    lock = os.path.join(str(tmp_path), "g", "BOX2_BUSY.txt")
    scan = (os.path.join(str(tmp_path), "BOX2_BUSY*"), os.path.join(str(tmp_path), "g", "BOX2_BUSY*"))
    other = os.path.join(str(tmp_path), "BOX2_BUSY.other.txt")
    open(other, "w").write("x")
    assert BL.take("me", lock=lock, scan=scan) is None and not os.path.exists(lock)       # another job holds box 2: nothing starts
    os.remove(other)
    c = BL.take("me", lock=lock, scan=scan)
    assert json.loads(open(lock).read())["job"] == "me" and BL.take("you", lock=lock, scan=scan) is None
    assert not BL.release("someone else", lock=lock) and os.path.exists(lock)
    assert BL.release(c, lock=lock) and not os.path.exists(lock)


def test_smoke_projection(tmp_path):
    import smoke_grid as S
    r, root, lf, jf = _build(str(tmp_path), np.random.default_rng(4))
    c = A.ARMS["K25D"]
    ref = os.path.join(str(tmp_path), "k.pt")
    torch.save(A.make_acc_head(c["H"], c["dil"], c["motion"]).state_dict(), ref)
    s = S.main(["--out", os.path.join(str(tmp_path), "sm"), "--ref-ckpt", ref, "--ref-sha", F.sha_file(ref)[:16],
                "--extra=" + " ".join(["--root", root, "--leadf", lf, "--join", jf, "--steps", "4", "--ckpt-every", "4", "--no-guard"])])
    assert "error" not in s, s.get("traceback")
    assert set(s["projection"]["hours_per_run"]) == {"G25DC", "G25D"}
    assert S.projection({"G25DC": {"s_per_step": 1.0, "load_s_per_clip": 0, "read_ho_s_per_clip": 0, "read_ev_s_per_clip": 0}})["stop"]
