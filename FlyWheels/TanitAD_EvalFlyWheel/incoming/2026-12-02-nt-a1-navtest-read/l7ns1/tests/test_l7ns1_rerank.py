"""The L7-NS-1 read (l7ns1_rerank.py) on synthetic data: feature names = 23 sealed + q columns, builder signatures, Q1/Q2/Q3 gating, paired G1 - G0, q-only ablation, smoke, refusals, no-CRLF."""
import inspect
import json
import os
import sys

import numpy as np
import pytest
import torch

import fan_headroom as FH
import l7ns0_rerank as R0
import l7ns1_rerank as R1
import q_identity as QI
import q_roll_identity as QR
from conftest import BUILD, NAVSIM_CI

sys.path.insert(0, os.path.join(os.path.dirname(BUILD), "l7ns0_build", "tests"))
import test_l7ns0_rerank as T0  # noqa: E402  (its synthetic fan / score writers)

D = 4


def test_feature_names_are_the_23_sealed_plus_q_columns():
    fan, _, _ = T0.synth(n_logs=2, per_log=3)
    q = np.random.RandomState(0).normal(size=(6, R0.N_CAND, D)).astype(np.float32)
    X, names = R1.build_all_features(fan, q)
    assert names == T0.PREREG_NAMES + ["q_000", "q_001", "q_002", "q_003"] and X.shape == (6 * R0.N_CAND, 23 + D)
    X23, _ = R0.build_features(fan)
    assert np.array_equal(X[:, :23], X23)                                        # the sealed block is bit-identical to L7-NS-0's
    assert np.array_equal(X[:, 23:].reshape(6, R0.N_CAND, D), q.astype(np.float64))   # row = token * 149 + candidate, q aligned with it
    assert R1.c4_features_q(names, D)["pass"]
    assert not R1.c4_features_q(names[::-1], D)["pass"]
    assert not R1.c4_features_q(names[:-1], D)["pass"]
    assert list(inspect.signature(R1.build_q_features).parameters) == ["q"]


def test_q3_shape_control():
    q = np.zeros((5, 149, 3), np.float32)
    assert R1.q3_shape(q, 5)["pass"]
    assert not R1.q3_shape(q, 6)["pass"] and not R1.q3_shape(q[:, :148], 5)["pass"]
    q2 = q.copy()
    q2[0, 0, 0] = np.inf
    assert not R1.q3_shape(q2, 5)["pass"]
    assert not R1.q3_shape(q, 5, d_other=4)["pass"]
    assert not R1.q3_shape(q, 5, tokens=["a"] * 5, fan_tokens=["b"] * 5)["pass"]


def test_paired_difference_is_the_per_token_difference():
    ci = FH.load_navsim_ci(NAVSIM_CI)
    rng = np.random.RandomState(0)
    n = 240
    g0 = rng.normal(0, 1, n)
    g1 = g0 + 0.5
    logs = [f"log_{i // 8:02d}" for i in range(n)]
    r = R1.paired_cell(g1, g0, logs, ci)
    assert abs(r["mean_diff_G1_minus_G0"] - 0.5) < 1e-12 and r["interval"]["status"] == "OK"
    assert r["interval"]["lo"] > 0.49 and r["interval"]["hi"] < 0.51                   # a constant paired shift has a degenerate interval
    r2 = R1.paired_cell(g0, g1, logs, ci)
    assert r2["interval"]["hi"] < 0


def _write(tmp_path, q_graft=0.0):
    """synthetic fans + scores + q consistent with a known head, Q1.json / Q2.json from the real tools, fake L7-NS-0 picks"""
    n, h = T0._write_synth(tmp_path)
    rng = np.random.RandomState(3)
    w = rng.normal(size=(1, D)).astype(np.float32)
    b = rng.normal(size=(1,)).astype(np.float32)
    torch.save({"model": {"core.decoder.cascade.conf_heads.0.weight": torch.from_numpy(w * 0), "core.decoder.cascade.conf_heads.0.bias": torch.from_numpy(b * 0),
                          "core.decoder.cascade.conf_heads.1.weight": torch.from_numpy(w), "core.decoder.cascade.conf_heads.1.bias": torch.from_numpy(b)}}, tmp_path / "ck.pt")
    for sd in ("s0", "s1"):
        fan = {k: v for k, v in np.load(tmp_path / f"fan_{sd}.npz").items()}
        q = np.random.RandomState(5 if sd == "s0" else 6).normal(size=(n, R0.N_CAND, D)).astype(np.float32)
        cp = QI.apply_head(q, w, b)
        fan["refined_logits"] = (cp + q_graft).astype(np.float32)
        np.savez(tmp_path / f"fan_{sd}.npz", **fan)
        np.savez(tmp_path / f"q_{sd}.npz", token=fan["token"], seed=np.zeros(n, np.int64), q=q, refined_logits=fan["refined_logits"], conf_pre=cp)
    assert QI.main(["--ckpt", str(tmp_path / "ck.pt"), "--q-s0", str(tmp_path / "q_s0.npz"), "--q-s1", str(tmp_path / "q_s1.npz"), "--expect-n", str(n),
                    "--out", str(tmp_path / "Q1.json")]) in (0, 3)
    assert QR.main(["--new-s0", str(tmp_path / "fan_s0.npz"), "--banked-s0", str(tmp_path / "fan_s0.npz"), "--new-s1", str(tmp_path / "fan_s1.npz"),
                    "--banked-s1", str(tmp_path / "fan_s1.npz"), "--expect-n", str(n), "--out", str(tmp_path / "Q2.json")]) == 0
    pd = tmp_path / "l7ns0_picks"
    pd.mkdir()
    for ts in (0, 1):
        for sd in ("s0", "s1"):
            z = np.load(tmp_path / f"fan_{sd}.npz")
            np.savez(pd / f"picks_train{ts}_{sd}.npz", token=z["token"], pick_idx=np.random.RandomState(ts * 2 + (sd == "s1")).randint(0, 149, n), sel_idx=z["sel_idx"])
    return n, h


def _args(tmp_path, n, out, extra=()):
    return ["--fan-s0", str(tmp_path / "fan_s0.npz"), "--fan-s1", str(tmp_path / "fan_s1.npz"), "--q-s0", str(tmp_path / "q_s0.npz"), "--q-s1", str(tmp_path / "q_s1.npz"),
            "--scores-s0", str(tmp_path / "scores_s0"), "--scores-s1", str(tmp_path / "scores_s1"), "--tokens-json", str(tmp_path / "tok.json"), "--navsim-ci", NAVSIM_CI,
            "--banked-verdict", str(tmp_path / "banked.json"), "--q1-json", str(tmp_path / "Q1.json"), "--q2-json", str(tmp_path / "Q2.json"),
            "--l7ns0-picks", str(tmp_path / "l7ns0_picks"), "--expected-n", str(n), "--out", str(out), *extra]


@pytest.fixture()
def fast(monkeypatch):
    monkeypatch.setattr(R0, "HGB_PARAMS", dict(R0.HGB_PARAMS, max_iter=15, min_samples_leaf=50))


def test_end_to_end_full_read_draws_an_outcome_with_every_beside_item(tmp_path, fast):
    n, h = _write(tmp_path)
    out = tmp_path / "out"
    assert R1.main(_args(tmp_path, n, out)) == 0
    v = json.load(open(out / "L7NS1_VERDICT.json"))
    assert v["controls_all_pass"] is True, [k for k, c in v["controls"].items() if not c["pass"]]
    assert {"Q1_q_identity", "Q2_roll_identity", "Q3_s0", "Q3_s1", "C4_features", "C4_leak_arm", "C1_s0", "C1_MUT_s1", "C2_s0", "C3_folds_s0", "C5_s1"} <= set(v["controls"])
    assert v["outcome"] in ("PASS", "WEAK", "FAIL") and v["d"] == D
    line = open(out / "read.out").read().strip()
    assert line.startswith("ZZL7NS1 ") and json.loads(line[8:])["outcome"] == v["outcome"]
    for cell in ("train0_s0", "train0_s1", "train1_s0", "train1_s1"):
        c = v["cells"][cell]
        assert c["paired_vs_l7ns0"]["status"] == "OK" and c["paired_vs_l7ns0"]["interval"]["status"] == "OK" and c["q_only_ablation"]["status"] == "OK"
        assert {"G", "interval", "captured_share_G_over_H", "frac_pick_ne_own", "per_subscore_gap_pick_minus_own_x100", "own_score_only_baseline"} <= set(c)
        assert abs(c["paired_vs_l7ns0"]["mean_diff_G1_minus_G0"] - (c["paired_vs_l7ns0"]["G1"] - c["paired_vs_l7ns0"]["G0"])) < 1e-9
        assert c["paired_vs_l7ns0"]["l7ns0_sel_idx_equal"] is True
        z = np.load(out / f"picks_{cell}.npz")
        assert len(z["token"]) == n and z["pick_idx"].shape == (n,)
    assert v["fit_seconds"]["n_fits"] > 0 and v["controls"]["Q1_q_identity"]["q_file_binding"]["s0"]["equal"] is True


@pytest.mark.parametrize("which", ["Q1", "Q2"])
def test_a_red_q_control_withholds_the_outcome_but_writes_everything(tmp_path, fast, which):
    n, h = _write(tmp_path)
    j = json.load(open(tmp_path / f"{which}.json"))
    j["pass"] = False
    json.dump(j, open(tmp_path / f"{which}.json", "w"))
    out = tmp_path / "out"
    R1.main(_args(tmp_path, n, out, ["--skip-q-only"]))
    v = json.load(open(out / "L7NS1_VERDICT.json"))
    key = "Q1_q_identity" if which == "Q1" else "Q2_roll_identity"
    assert v["controls_all_pass"] is False and not v["controls"][key]["pass"] and v["outcome"] == "NO_OUTCOME_DRAWN_CONTROL_FAILED"
    assert len(list(out.glob("picks_*.npz"))) == 4 and v["cells"]["train0_s0"]["q_only_ablation"]["status"].startswith("SKIPPED")


def test_q1_json_bound_to_a_different_q_file_is_red(tmp_path, fast):
    n, _ = _write(tmp_path)
    z = {k: v for k, v in np.load(tmp_path / "q_s0.npz").items()}
    z["q"] = z["q"] + 0                                                         # same values ...
    np.savez(tmp_path / "q_s0.npz", **z, extra=np.asarray(1))                   # ... different bytes -> the sha256 in Q1.json no longer matches
    out = tmp_path / "out"
    R1.main(_args(tmp_path, n, out, ["--skip-q-only"]))
    v = json.load(open(out / "L7NS1_VERDICT.json"))
    assert v["controls"]["Q1_q_identity"]["q_file_binding"]["s0"]["equal"] is False and not v["controls"]["Q1_q_identity"]["pass"]


def test_missing_q1_q2_jsons_fail_a_full_read_but_not_a_smoke(tmp_path, fast):
    n, _ = _write(tmp_path)
    out = tmp_path / "out"
    a = _args(tmp_path, n, out)
    a = [x for i, x in enumerate(a) if x not in ("--q1-json", "--q2-json") and (i == 0 or a[i - 1] not in ("--q1-json", "--q2-json"))]
    R1.main(a)
    v = json.load(open(out / "L7NS1_VERDICT.json"))
    assert not v["controls"]["Q1_q_identity"]["pass"] and not v["controls"]["Q2_roll_identity"]["pass"] and v["outcome"] == "NO_OUTCOME_DRAWN_CONTROL_FAILED"
    R1.main(a + ["--smoke"])
    v = json.load(open(out / "L7NS1_VERDICT.json"))
    assert v["outcome"] == "SMOKE_NO_OUTCOME" and v["controls"]["Q1_q_identity"]["status"] == "NOT_RUN_SMOKE"


def test_synthetic_q_is_refused_outside_smoke(tmp_path, fast):
    n, _ = _write(tmp_path)
    z = {k: v for k, v in np.load(tmp_path / "q_s0.npz").items()}
    np.savez(tmp_path / "q_s0.npz", **z, synthetic=np.asarray(True))
    out = tmp_path / "out"
    assert R1.main(_args(tmp_path, n, out)) == 2
    assert "SYNTHETIC" in json.load(open(out / "L7NS1_VERDICT.json"))["refused"]
    assert R1.main(_args(tmp_path, n, out, ["--smoke"])) == 0


def test_smoke_never_draws_an_outcome(tmp_path, fast):
    n, _ = _write(tmp_path)
    out = tmp_path / "out"
    R1.main(_args(tmp_path, n, out, ["--smoke"]))
    v = json.load(open(out / "L7NS1_VERDICT.json"))
    assert v["outcome"] == "SMOKE_NO_OUTCOME" and v["smoke"] is True


def test_the_leak_arm_runs_on_the_23_plus_d_features(tmp_path, fast):
    n, _ = _write(tmp_path)
    out = tmp_path / "out"
    R1.main(_args(tmp_path, n, out, ["--smoke", "--skip-q-only"]))
    c = json.load(open(out / "L7NS1_VERDICT.json"))["controls"]["C4_leak_arm"]
    assert c["n_features"] == 23 + D + 1 and c["names"][-1] == "LEAK_true_pdms" and c["pass"]


# ---------------------------------------------------------------------------------------------------- pod scripts
POD = os.path.join(BUILD, "pod")


def _sh(name):
    return open(os.path.join(POD, name), "rb").read()


@pytest.mark.parametrize("name", ["roll_q.sh", "pod_l7ns1_q.sh", "l7ns1_chain.sh", "pod_l7ns1_fam.sh"])
def test_pod_scripts_are_lf_only_and_parse(name):
    raw = _sh(name)
    assert b"\r" not in raw and raw.startswith(b"#!/bin/bash\n")
    import subprocess
    bash = r"C:\Program Files\Git\bin\bash.exe"
    if os.path.exists(bash):
        r = subprocess.run([bash, "-n", os.path.join(POD, name).replace("\\", "/")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def test_pod_script_constants_are_pinned_to_the_real_inputs():
    import hashlib
    txt = _sh("pod_l7ns1_q.sh").decode()
    assert "0dcb5056cde01233cb43185d52cb0118" in txt and "e3190a46" not in txt                           # the EMA, never the RAW ckpt
    cfg = hashlib.md5(open(os.path.join(BUILD, "inputs", "config.json"), "rb").read()).hexdigest()
    assert f"CFG_MD5={cfg}" in txt
    fd = hashlib.sha256(open(os.path.join(os.path.dirname(BUILD), "fanhead_build", "code", "fan_dump.py"), "rb").read()).hexdigest()
    assert f"FANDUMP_SHA8={fd[:8]}" in txt
    pr = hashlib.sha256(open(os.path.join(BUILD, "PREREG_L7NS1_QRERANK.md"), "rb").read()).hexdigest()
    assert f"PREREG_SHA8={pr[:8]}" in txt
    assert "__" not in "".join(ln for ln in txt.splitlines() if "MD5=" in ln or "SHA8=" in ln)
    assert "nt-a1-s0/ckpt_ema_$CH.pt" in txt and "/home/nvidia/r8ns/ckpt/config.json" in txt
    for mk in ("ZZQ2_SMOKE_PASS", "ZZQ2_MUTATE_RED", "ZZQ1_SMOKE_PASS", "ZZL7NS1_POD_DONE", "GO_L7NS1.txt", "stage_mark smoke", "stage_mark rolls", "R8_LEGAL,R8_LEGAL_s1"):
        assert mk in txt, mk
    order = [txt.index(x) for x in ("# ---- 1. SMOKE", "# ---- 2. FULL rolls", "# ---- 3. Q2 and Q1")]
    assert order == sorted(order)


def test_runner_never_touches_the_priority_lock_and_the_chain_is_token_guarded():
    import re
    for name in ("pod_l7ns1_q.sh", "roll_q.sh", "pod_l7ns1_fam.sh"):
        for ln in _sh(name).decode().splitlines():
            if not ln.lstrip().startswith("#"):
                assert "PRIORITY_refcv9" not in ln and not re.search(r"\brm\b|\bmv\b|rmdir", ln), (name, ln)
    ch = _sh("l7ns1_chain.sh").decode()
    assert "pod_gatek.roll_4.done" in ch and 'grep -q "token=$TOKEN" $PRI' in ch and "trap release EXIT" in ch and "nvidia-smi --query-compute-apps" in ch
    assert "token=$TOKEN" in ch.split("trap release EXIT")[0] and "pod_l7ns1_q.rolls.done" in ch


def test_roll_q_uses_the_q_tap_with_the_banked_bridge_argv():
    txt = _sh("roll_q.sh").decode()
    rec = json.load(open(os.path.join(os.path.dirname(BUILD), "fanhead_out", "workspace", "r8ns", "nt", "x2x3", "fanhead", "roll_fh12478", "bridge",
                                       "fan_dump_record.json"))) if os.path.exists(os.path.join(os.path.dirname(BUILD), "fanhead_out")) else None
    assert "fan_dump_q.py" in txt and "--fan-dump on" in txt and "--q-expect-passes" in txt and "ZZQROLLED_" in txt and "ZZREFUSE_dedup_differs_from_banked_roll" in txt
    if rec:                                                                            # every banked flag (except the label / out / lock token) is on our command line
        flags = [a for a in rec["bridge_argv"] if a.startswith("--") and a not in ("--label", "--out", "--gpu-lock-token")]
        for fl in flags:
            assert fl in txt, fl
        assert "--exact-dedup" not in rec["bridge_argv"]
