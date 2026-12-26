"""Q1 / Q1-MUT (q_identity.py) and Q2 (q_roll_identity.py) on synthetic arrays and a real torch checkpoint file."""
import json

import numpy as np
import pytest
import torch

import q_identity as QI
import q_roll_identity as QR

N, C, D = 12, 149, 16


def synth_q(graft=0.0, seed=0):
    rng = np.random.RandomState(seed)
    q = rng.normal(size=(N, C, D)).astype(np.float32)
    w = rng.normal(size=(1, D)).astype(np.float32) * 0.3
    b = rng.normal(size=(1,)).astype(np.float32)
    cp = QI.apply_head(q, w, b)
    refined = (cp + graft * rng.normal(size=cp.shape)).astype(np.float32)
    return q, w, b, cp, refined


def test_q1_passes_on_consistent_data_and_mut_goes_red():
    q, w, b, cp, ref = synth_q()
    r = QI.q1_seed(q, ref, cp, w, b, form="strict", tol=1e-5, expect_n=N)
    assert r["Q1_pass"] and r["Q1_MUT_pass"] and r["pass"]
    assert r["Q1_MUT"]["max_abs"] > 0.1 and r["Q1_MUT"]["frac_tokens_over_tol"] == 1.0


def test_q1_fails_when_one_token_is_off_and_when_the_head_is_wrong():
    q, w, b, cp, ref = synth_q()
    bad = ref.copy()
    bad[3, 7] += 1e-3
    assert not QI.q1_seed(q, bad, cp, w, b, form="strict", tol=1e-5, expect_n=N)["Q1_pass"]
    assert not QI.q1_seed(q, ref, cp, w * 1.01, b, form="strict", tol=1e-5, expect_n=N)["Q1_pass"]
    assert not QI.q1_seed(q, ref, cp, w, b, form="strict", tol=1e-5, expect_n=N + 1)["Q1_pass"]            # token count not as expected
    with pytest.raises(QI.Q1Refused):
        QI.q1_seed(q, ref, cp, w[:, :5], b, form="strict", tol=1e-5, expect_n=N)


def test_strict_vs_pre_graft_forms():
    q, w, b, cp, ref = synth_q(graft=0.5)
    s = QI.q1_seed(q, ref, cp, w, b, form="strict", tol=1e-5, expect_n=N)
    p = QI.q1_seed(q, ref, cp, w, b, form="pre_graft", tol=1e-5, expect_n=N)
    assert not s["Q1_pass"] and p["Q1_pass"] and p["pass"]
    assert s["Q1_pre_graft_vs_conf_pre"]["pass"] and not s["Q1_strict_vs_refined_logits"]["pass"]


def test_pick_head_finds_the_last_cascade_head_not_conf_head():
    sd = {}
    for i in range(3):
        sd[f"core.decoder.cascade.conf_heads.{i}.weight"] = torch.full((1, 4), float(i))
        sd[f"core.decoder.cascade.conf_heads.{i}.bias"] = torch.full((1,), float(i))
    sd["core.decoder.conf_head.weight"] = torch.full((1, 4), 99.0)
    sd["core.decoder.conf_head.bias"] = torch.full((1,), 99.0)
    w, b, pfx = QI.pick_head(sd)
    assert pfx == "core.decoder.cascade.conf_heads.2." and float(w[0, 0]) == 2.0
    with pytest.raises(QI.Q1Refused):                                    # two different cascade prefixes
        sd2 = dict(sd)
        sd2["module.core.decoder.cascade.conf_heads.0.weight"] = torch.zeros(1, 4)
        sd2["module.core.decoder.cascade.conf_heads.0.bias"] = torch.zeros(1)
        QI.pick_head(sd2)
    with pytest.raises(QI.Q1Refused):
        QI.pick_head({"core.decoder.conf_head.weight": torch.zeros(1, 4), "core.decoder.conf_head.bias": torch.zeros(1)})
    w2, _, p2 = QI.pick_head(sd, prefix="core.decoder.conf_head.")        # explicit override works
    assert float(w2[0, 0]) == 99.0


def test_q1_cli_end_to_end_with_a_real_checkpoint_file(tmp_path):
    q, w, b, cp, ref = synth_q()
    sd = {f"core.decoder.cascade.conf_heads.{i}.weight": torch.from_numpy(w * (1 if i == 2 else 0.5)) for i in range(3)}
    sd.update({f"core.decoder.cascade.conf_heads.{i}.bias": torch.from_numpy(b * (1 if i == 2 else 0.5)) for i in range(3)})
    torch.save({"model": sd, "step": 12478}, tmp_path / "ck.pt")
    for sdn in ("s0", "s1"):
        np.savez(tmp_path / f"q_{sdn}.npz", token=np.asarray([f"t{i:02d}" for i in range(N)]), q=q, refined_logits=ref, conf_pre=cp)
    args = ["--ckpt", str(tmp_path / "ck.pt"), "--q-s0", str(tmp_path / "q_s0.npz"), "--q-s1", str(tmp_path / "q_s1.npz"), "--expect-n", str(N), "--out", str(tmp_path / "Q1.json")]
    assert QI.main(args) == 0
    j = json.load(open(tmp_path / "Q1.json"))
    assert j["pass"] and j["head_key_prefix"].endswith("conf_heads.2.") and len(j["seeds"]["s0"]["file_sha256"]) == 64
    # a different checkpoint head -> RED
    sd["core.decoder.cascade.conf_heads.2.weight"] = torch.from_numpy(w * 1.2)
    torch.save({"model": sd}, tmp_path / "ck2.pt")
    assert QI.main(["--ckpt", str(tmp_path / "ck2.pt")] + args[2:]) == 3
    # synthetic q refused
    np.savez(tmp_path / "q_syn.npz", token=np.asarray(["a"]), q=q[:1], refined_logits=ref[:1], conf_pre=cp[:1], synthetic=np.asarray(True))
    assert QI.main(["--ckpt", str(tmp_path / "ck.pt"), "--q-s0", str(tmp_path / "q_syn.npz"), "--expect-n", "0", "--out", str(tmp_path / "Q1s.json")]) == 3
    assert "SYNTHETIC" in json.load(open(tmp_path / "Q1s.json"))["refused"]


def synth_fan(n=10, seed=0):
    rng = np.random.RandomState(seed)
    return {"token": np.asarray([f"t{i:03d}" for i in range(n)]), "seed": np.arange(n), "sel_idx": rng.randint(0, 149, n).astype(np.int64),
            "anchor_traj": rng.normal(size=(n, 149, 8, 2)).astype(np.float32), "refined_logits": rng.normal(size=(n, 149)).astype(np.float32),
            "sel_score": rng.normal(size=(n, 149)).astype(np.float32), "reach_keep": np.ones((n, 149), bool), "traj": rng.normal(size=(n, 8, 2)).astype(np.float32)}


def test_q2_equal_subset_and_the_red_arms():
    banked = synth_fan()
    new = {k: v.copy() for k, v in banked.items()}
    assert QR.compare_fans(new, banked, expect_n=10)["pass"]
    assert not QR.compare_fans(QR.mutate_fan(new), banked, expect_n=10)["pass"]                    # one-ULP nudge of one logit
    for k in ("sel_idx", "anchor_traj", "sel_score"):
        m = {kk: vv.copy() for kk, vv in new.items()}
        m[k].reshape(-1)[0] = m[k].reshape(-1)[0] + (1 if k == "sel_idx" else 1e-7)
        r = QR.compare_fans(m, banked, expect_n=10)
        assert not r["pass"] and r["keys"][k]["equal"] is False
    sub = {k: (v[:4].copy() if hasattr(v, "shape") and v.shape[:1] == (10,) else v) for k, v in new.items()}
    assert not QR.compare_fans(sub, banked, expect_n=10)["pass"]                                   # full read: 4 of 10 tokens is a failure
    assert QR.compare_fans(sub, banked, expect_n=10, subset_ok=True)["pass"]                       # smoke
    extra = {k: v.copy() for k, v in new.items()}
    extra["token"] = np.asarray(["zzz"] + list(extra["token"][1:]))
    assert not QR.compare_fans(extra, banked, expect_n=10, subset_ok=True)["pass"]                 # a token the banked fan lacks
    m = {k: v.copy() for k, v in new.items()}
    del m["refined_logits"]
    assert not QR.compare_fans(m, banked, expect_n=10)["pass"]                                     # missing gating key


def test_q2_cli(tmp_path):
    f = synth_fan()
    np.savez(tmp_path / "a.npz", **f)
    np.savez(tmp_path / "b.npz", **f)
    args = ["--new-s0", str(tmp_path / "a.npz"), "--banked-s0", str(tmp_path / "b.npz"), "--new-s1", str(tmp_path / "a.npz"), "--banked-s1", str(tmp_path / "b.npz"), "--expect-n", "10"]
    assert QR.main(args + ["--out", str(tmp_path / "Q2.json")]) == 0
    assert QR.main(args + ["--mutate", "--out", str(tmp_path / "Q2m.json")]) == 3
    assert QR.main(["--new-s0", str(tmp_path / "a.npz"), "--banked-s0", str(tmp_path / "b.npz"), "--expect-n", "10", "--out", str(tmp_path / "Q2one.json")]) == 0
    assert set(json.load(open(tmp_path / "Q2one.json"))["seeds"]) == {"s0"}
