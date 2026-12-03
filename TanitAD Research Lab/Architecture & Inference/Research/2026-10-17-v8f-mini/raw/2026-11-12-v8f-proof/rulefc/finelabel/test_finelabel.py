"""Tests of card ADD172's tools (CPU, fake files): the fine label (identity with the coarse code, amendment 1's validity rule, the noise it removes), the trainer's
--label switch with control c8 and its deliberate-regression arm, and the five-head read job end to end with k-repro and the names of section 5."""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "leadspeed"), os.path.join(HERE, "..", "leadacc"), os.path.join(HERE, "..", "grid_b2"), HERE):
    sys.path.insert(0, os.path.abspath(p))
import finelabel as FL  # noqa: E402
import leadspeed as L  # noqa: E402

torch = pytest.importorskip("torch")


def _rows(rng, n=80, drop=0.1, bad=0.05):
    k = np.arange(n)
    keep = rng.random(n) > drop
    has = np.ones(n, int)
    lead = (rng.random(n) > bad).astype(int)
    gap = 20 + 0.3 * k + rng.normal(0, 0.4, n)
    gap[rng.random(n) < 0.03] = 70.0                                     # beyond 60 m
    return k[keep], has[keep], lead[keep], gap[keep]


def test_coarse_code_equals_token_labels():
    rng = np.random.default_rng(0)
    for _ in range(200):
        k, h, l_, g = _rows(rng)
        T = 40
        a = L.token_labels(k, h, l_, g, T)
        b = FL.coarse_labels(k, h, l_, g, T)
        assert np.array_equal(a[0], b[0])
        for x, y in ((a[1], b[1]), (a[2], b[2])):
            assert np.array_equal(np.isnan(x), np.isnan(y)) and np.allclose(np.nan_to_num(x), np.nan_to_num(y), rtol=0, atol=1e-12)


def test_valid_even_masks_rows_and_breaks_runs():
    k = np.arange(80)
    one = np.ones(80, int)
    gap = 20 + 0.1 * k
    p0, g0, c0 = FL.fine_labels(k, one, one, gap, 40)
    ve = np.ones(40, bool)
    ve[20] = False
    p1, g1, c1 = FL.fine_labels(k, one, one, gap, 40, valid_even=ve)
    assert p0[20] and not p1[20] and np.isnan(c1[20]) and np.isnan(g1[20])
    assert np.isfinite(c0[22]) and np.isnan(c1[21]) and np.isnan(c1[22]) and np.isfinite(c1[23])  # row 40 excluded: j 21 has 2 rows, j 22 has 4 (< 5), j 23 has 6
    assert np.allclose(c0[np.isfinite(c0) & np.isfinite(c1)], 1.0)                            # 0.1 m per 0.1 s = 1 m/s


def test_fine_label_has_less_noise_than_coarse():
    rng = np.random.default_rng(1)
    ec, ef = [], []
    for _ in range(300):
        T = 40
        k = np.arange(2 * T)
        one = np.ones(2 * T, int)
        gap = 30 + 0.2 * k + rng.normal(0, 0.3, 2 * T)                 # true closing 2.0 m/s
        ec.append(FL.coarse_labels(k, one, one, gap, T)[2][10:] - 2.0)
        ef.append(FL.fine_labels(k, one, one, gap, T)[2][10:] - 2.0)
    sc, sf = np.nanstd(np.concatenate(ec)), np.nanstd(np.concatenate(ef))
    assert sf < 0.85 * sc, (sf, sc)


def _store(tmp):
    import test_grid as TG0
    rng = np.random.default_rng(7)
    corp, ev, lf, jf = TG0._fake(tmp, rng)
    z = dict(np.load(lf))
    z["gap"] = (z["gap"] + rng.normal(0, 0.3, len(z["gap"]))).astype(np.float32)               # noise, so the fine and the coarse closing differ
    np.savez(lf, **z)
    em = [json.loads(x) for x in open(os.path.join(ev, "manifest.jsonl")) if x.strip()]
    for i, r in enumerate(em):
        r["sha12"] = "e%011d" % i
    open(os.path.join(ev, "manifest.jsonl"), "w").write("\n".join(json.dumps(r) for r in em))
    J = np.load(jf)
    sha, k, has, lead, gap = [], [], [], [], []
    for i, r in enumerate(em[:-1]):                                                          # the last eval clip has no 0.1 s rows
        o, n = int(J["off"][i]), int(J["n"][i])
        jg = np.asarray(J["lead_gap"][o:o + n], np.float64)
        for kk in range(2 * n):
            sha.append(r["sha12"]); k.append(kk); has.append(1); lead.append(1)
            gap.append(jg[kk // 2] if kk % 2 == 0 else 0.5 * (jg[kk // 2] + jg[min(n - 1, kk // 2 + 1)]))
    ef = os.path.join(tmp, "lead_eval.npz")
    np.savez(ef, sha12=np.array(sha), k=np.array(k), has=np.array(has), lead=np.array(lead), gap=np.array(gap))
    import build_store as B
    root = os.path.join(tmp, "store")
    r = B.main(["--root", root, "--src-train", corp, "--src-eval", ev, "--leadf", lf, "--no-sha-pins", "--rule-min-gb", "0", "--guard-gb", "0"])
    assert r["status"] == "BUILT", r
    return root, lf, ef, jf


def _ref(tmp):
    import leadacc as A
    import train_full_box2 as F
    c = A.ARMS["K25D"]
    torch.manual_seed(5)
    ref = os.path.join(tmp, "k25d.pt")
    torch.save(A.make_acc_head(c["H"], c["dil"], c["motion"]).state_dict(), ref)
    return ref, F.sha_file(ref)[:16]


def _train(root, lf, jf, out, label, seed, ref, rsha):
    import train_grid_fl as TF
    return TF.main(["--arm", "G25DC", "--label", label, "--out", out, "--root", root, "--leadf", lf, "--join", jf, "--steps", "6", "--ckpt-every", "3",
                    "--train-seed", str(seed), "--no-guard", "--no-marker", "--ref-ckpt", ref, "--ref-sha", rsha])


def test_trainer_label_switch_c8_and_regression(tmp_path, monkeypatch):
    tmp = str(tmp_path)
    root, lf, ef, jf = _store(tmp)
    ref, rsha = _ref(tmp)
    gf = _train(root, lf, jf, os.path.join(tmp, "f"), "fine", 148, ref, rsha)
    gc = _train(root, lf, jf, os.path.join(tmp, "c"), "coarse", 148, ref, rsha)
    for g in (gf, gc):
        assert "error" not in g, g.get("traceback")
        assert all(v["PASS"] for v in g["controls"].values()), g["controls"]
        assert g["name"].startswith("FINELABEL-")
    assert gf["controls"]["c8_label_reached_loss"]["d_differs_from_coarse"] > 0
    assert gc["controls"]["c8_label_reached_loss"]["d_differs_from_coarse"] == 0                # the zero control
    assert gf["train_label_digest"] != gc["train_label_digest"]
    import train_grid_fl as TF                                                               # deliberate regression: a "fine" arm that trains on the coarse label
    monkeypatch.setattr(TF.FL, "fine_labels", lambda k, h, l_, g, T, valid_even=None: L.token_labels(k, h, l_, g, T))
    gr = _train(root, lf, jf, os.path.join(tmp, "r"), "fine", 148, ref, rsha)
    assert gr["controls"]["c8_label_reached_loss"]["PASS"] is False


def test_read_job_end_to_end(tmp_path):
    tmp = str(tmp_path)
    root, lf, ef, jf = _store(tmp)
    ref, rsha = _ref(tmp)
    import train_full_box2 as F
    runs = {}
    for tag, label, seed in (("F25DC_s148", "fine", 148), ("F25DC_s149", "fine", 149), ("R25DC_s150", "coarse", 150), ("C25DC_s148", "coarse", 148), ("C25DC_s149", "coarse", 149)):
        out = os.path.join(tmp, tag)
        g = _train(root, lf, jf, out, label, seed, ref, rsha)
        assert "error" not in g, g.get("traceback")
        runs[tag] = out
    import read_heads as RH
    args = ["--root", root, "--out", os.path.join(tmp, "READ.json"), "--leadf", lf, "--evalf", ef, "--join", jf, "--n-boot", "50"]
    for tag, out in runs.items():
        p = os.path.join(out, "head_6.pt")
        args += ["--head", "%s=%s:%s" % (tag, p, F.sha_file(p)[:8])]
    for tag in ("C25DC_s148", "C25DC_s149"):
        args += ["--repro", "%s=%s" % (tag, os.path.join(runs[tag], "GRID.json"))]
    r = RH.main(args)
    assert "error" not in r, r.get("traceback")
    assert r["controls"]["k_repro"]["PASS"] and r["controls"]["c9_planted_fine"]["PASS"], r["controls"]
    assert r["clips"]["eval_R2"] == r["clips"]["eval_R1"] - 1 and len(r["clips"]["no_fine_rows"]) == 1
    assert set(r["label_effect"]["R1"]["eval"]) == {"F25DC_s148", "F25DC_s149"}
    assert r["floor_N"]["R1"]["held_out"] >= 0
    d = r["decision"]
    assert d["card_name"].startswith("FINELABEL-") and d["consequence"][:3] in ("(a)", "(b)", "(c)", "(d)")
    bad = list(args)
    i = bad.index("--head") + 1
    bad[i] = bad[i].rsplit(":", 1)[0] + ":deadbeef"                                            # a wrong head sha refuses the read
    r2 = RH.main(bad)
    assert "error" in r2 and "sha256" in r2["error"]
