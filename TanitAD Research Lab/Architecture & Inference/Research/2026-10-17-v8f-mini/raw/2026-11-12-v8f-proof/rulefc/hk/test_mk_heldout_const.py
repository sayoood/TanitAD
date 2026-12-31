"""Tests of mk_heldout_const.py (card ADD154 amendment 1). CPU, synthetic data only."""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
LS = os.path.normpath(os.path.join(HERE, "..", "leadspeed"))
os.environ.setdefault("LEADSPEED_DIR", LS)
for p in (HERE, LS):
    if p not in sys.path:
        sys.path.insert(0, p)
import mk_heldout_const as M  # noqa: E402


def test_constants_only_lead_frames_with_both_heads():
    nan = np.nan
    per = [{"c148": np.array([nan, -2.0, -2.0, -4.0]), "c149": np.array([nan, -4.0, 0.0, -4.0]), "lab": np.array([1.0, 1.0, nan, 0.0])}]
    c = M.constants(per)
    assert c["frames"] == 2 and c["K_HO"] == -3.5 and c["L_HO"] == 0.5 and c["B"] == -4.0
    assert c["beside_all_frames"] == 3 and abs(c["beside_all_frames_head_mean"] - (-3.0 - 1.0 - 4.0) / 3) < 1e-12


@pytest.fixture()
def fake(tmp_path):
    torch = pytest.importorskip("torch")
    import leadspeed as L
    rng = np.random.default_rng(1)
    cor = tmp_path / "train"
    (cor / "clips").mkdir(parents=True)
    man, shas, K, HAS, LEAD, GAP = [], [], [], [], [], []
    for i in range(10):
        c, s = "c%02d" % i, "s%011d" % i
        torch.save({"pool4x10": torch.from_numpy(rng.integers(0, 120, size=(101, 40, 1024), dtype=np.uint8)),
                    "v": torch.from_numpy(rng.uniform(0, 10, 101).astype(np.float32))}, str(cor / "clips" / (c + ".pt")))
        man.append({"clip": c, "sha12": s, "file": "clips/%s.pt" % c, "shapes": {"pool4x10": [101, 40, 1024]}})
        n = 202
        shas += [s] * n
        K += list(range(n))
        HAS += [1] * n
        LEAD += [1] * n
        GAP += list(20 + 5 * np.sin(np.arange(n) / (6.0 + i)))
    (cor / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in man) + "\n")
    lf = tmp_path / "lead.npz"
    np.savez(lf, sha12=np.array(shas), k=np.array(K), has=np.array(HAS), lead=np.array(LEAD), gap=np.array(GAP))
    ev = tmp_path / "eval"
    ev.mkdir()
    (ev / "manifest.jsonl").write_text(json.dumps({"clip": "e0", "file": "clips/e0.pt"}) + "\n")
    heads = []
    for name, seed in (("c148", 1), ("c149", 2)):
        torch.manual_seed(seed)
        p = tmp_path / ("%s.pt" % name)
        torch.save(L.make_head(1024, 64, temporal=True).state_dict(), str(p))
        heads.append("%s=%s=%s" % (name, p, hashlib.sha256(p.read_bytes()).hexdigest()))
    return tmp_path, cor, lf, ev, ",".join(heads)


def test_main_fake(fake, capsys):
    tmp, cor, lf, ev, heads = fake
    base = ["--corpus", str(cor), "--leadf", str(lf), "--evalc", str(ev), "--device", "cpu", "--heads", heads]
    rc = M.main(["--out", str(tmp / "o1")] + base + ["--want", "0.5,0.5,1,1"])
    r = json.load(open(tmp / "o1" / "HELDOUT.json"))
    assert "QUEUE-COMPLETE" in capsys.readouterr().out
    assert rc == 2 and r["controls"]["k1_split"]["PASS"] and r["controls"]["k1_split"]["held_out"] == 1 and not r["controls"]["k1_r"]["PASS"]
    s = r["held_out_S"]
    rc = M.main(["--out", str(tmp / "o2")] + base + ["--want", "%r,%r,%d,1" % (s["c148"]["S"], s["c149"]["S"], r["constants"]["frames"])])
    r2 = json.load(open(tmp / "o2" / "HELDOUT.json"))
    assert rc == 0 and r2["constants"]["frames"] == s["c148"]["n_S"] and np.isfinite(r2["constants"]["K_HO"])
