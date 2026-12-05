"""NAVSIM-venv tests of vagt_check_run on FIXTURES (GT-derived heads; no trained head exists).  Real metric caches, read-only.

  set PYTHONPATH=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896;C:/Users/Admin/navsim-crun/nuplan-devkit
  set CUDA_VISIBLE_DEVICES=-1
  C:/Users/Admin/navsim-crun/venv/Scripts/python.exe -m pytest -q tests/test_navsim.py

The HC40 metric caches were deleted by the B2B driver after tracked scoring; 16 tokens (2 logs) were rebuilt under fixtures/mc_hc40 with mc_build_hc40.py (own temp, see REPORT).
Navtest subset ("SUBSET40"): the first 20 sorted tokens + the first 20 tokens on which gate F2's d0m / agg32 pick differs from C1's (so the identity has switched tokens to bite on).
"""
import glob
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
READ = Path(__file__).resolve().parents[1]
os.environ.setdefault("VAGT_HC40_MC", str(READ / "fixtures" / "mc_hc40"))
sys.path.insert(0, str(READ))
import numpy as np
import pytest

import vagt_check_run as V
import vagt_checker as K
import make_fixtures as MF

LOGS = READ / "logs"


@pytest.fixture(scope="module")
def d0m():
    out = {}
    for f in sorted(glob.glob(V.F2_MERGED + "ttc_*of*_part*.npz")):
        z = np.load(f, allow_pickle=True)
        for i, t in enumerate(z["token"]):
            out[str(t)] = {k: z[k][i] for k in ("nc_d0", "ttc_d0", "nc_d0m", "ttc_d0m")}
    return out


@pytest.fixture(scope="module")
def subset40(d0m):
    toks = sorted(d0m)
    c1 = V.load_navtest(toks)
    nc = np.stack([d0m[t]["nc_d0m"] for t in toks]); ttc = np.stack([d0m[t]["ttc_d0m"] for t in toks])
    k = V.pick_from(V.survive(nc, ttc), V.agg32(c1.S), c1.kship)
    sw = [toks[i] for i in np.nonzero(k != c1.kship)[0]][:20]
    return sorted(set(toks[:20]) | set(sw))


@pytest.fixture(scope="module")
def dumps(subset40, tmp_path_factory):
    d = tmp_path_factory.mktemp("dumps")
    return {k: MF.gt_head_dump("navtest", subset40, str(d / f"{k}.npz"), kind=k) for k in ("perfect", "null")} | {"dir": d}


def test_gt0_adapter_equals_f2_d0_on_100_percent_and_regression_arm_breaks(d0m):
    sd, lab = V.SetData("navtest"), V.LabelSource("navtest")
    toks = sd.tokens[:12]                                        # includes 000926dd (a token whose future crosses a scene_token boundary)
    eq = tot = eq_reg = 0
    for t in toks:
        ctx = V.open_token("navtest", sd.log[t], t, sd.props(t), True)
        ag = lab.agents(sd.log[t], t)
        nc, ttc = V.bits_for(ctx, ag, "gt_sc", False)
        eq += int((nc == d0m[t]["nc_d0"]).sum() + (ttc == d0m[t]["ttc_d0"]).sum()); tot += 128
        nc2, ttc2 = V.bits_for(ctx, V.shift_agents(ag, 0.0, 3.0), "gt_sc", False)
        eq_reg += int((nc2 == d0m[t]["nc_d0"]).sum() + (ttc2 == d0m[t]["ttc_d0"]).sum())
    assert eq == tot
    assert eq_reg < tot


def test_empty_agent_shortcut_equals_the_loops():
    sd = V.SetData("navtest")
    t = sd.tokens[3]
    ctx = V.open_token("navtest", sd.log[t], t, sd.props(t), False)
    obs = K.build_observation(ctx["ob"], ctx["ego_xyh"], [], "gt_sc", keep_base_red_lights=False)
    nc, _ = K.nc_run(ctx["sc"], obs, mapfree=True)
    ttc, _ = K.ttc_run(ctx["sc"], obs, ctx["geo"], mapfree=True)
    sn, st = V.bits_for(ctx, [], "fut", True)
    assert np.array_equal(nc, sn) and np.array_equal(ttc, st) and (sn == 1).all()


def test_agents_from_dump_is_the_numpy_twin_of_agents_from_pred(tmp_path):
    import torch
    rng = np.random.default_rng(0)
    N, Q = 2, 64
    z = {"token": np.array(["a", "b"]), "presence_logit": rng.normal(size=(N, Q)).astype(np.float32), "cls_logits": rng.normal(size=(N, Q, 4)).astype(np.float32),
         "box": rng.normal(size=(N, Q, 4)).astype(np.float32), "yaw_vec": rng.normal(size=(N, Q, 2)).astype(np.float32), "vel": rng.normal(size=(N, Q, 2)).astype(np.float32),
         "fut": rng.normal(size=(N, Q, 8, 3)).astype(np.float32)}
    np.savez(tmp_path / "h.npz", **z)
    h = V.HeadDump(tmp_path / "h.npz")
    pred = {k: torch.from_numpy(v) for k, v in z.items() if k != "token"}
    for tau in (0.05, 0.5, 0.9):
        a = K.agents_from_pred(pred, 1, tau)
        b = h.agents("b", tau)
        assert [x["id"] for x in a] == [x["id"] for x in b]
        for x, y in zip(a, b):
            assert x["cls"] == y["cls"] and np.allclose(x["box"], y["box"]) and np.allclose(x["vel"], y["vel"]) and np.allclose(x["fut"], y["fut"])


def test_perfect_null_and_shifted_heads_vs_gate_f2_cell(subset40, dumps, d0m, tmp_path):
    spec = {"set": "navtest", "arms": [
        {"name": "GT0-MFT", "src": "gt0", "mode": "gt_sc", "mapfree": True, "control": True},
        {"name": "PERFECT", "src": "head", "head": dumps["perfect"], "tau": 0.5, "mode": "fut", "mapfree": True, "control": True},
        {"name": "PERFECT-SHIFT3", "src": "head", "head": dumps["perfect"], "tau": 0.5, "mode": "fut", "mapfree": True, "shift_y": 3.0, "control": True},
        {"name": "NULL", "src": "head", "head": dumps["null"], "tau": 0.5, "mode": "fut", "mapfree": True, "control": True},
        {"name": "PERFECT-MAPLOGIC", "src": "head", "head": dumps["perfect"], "tau": 0.5, "mode": "fut", "mapfree": False, "control": True}]}
    tf = tmp_path / "toks.txt"
    tf.write_text("\n".join(subset40))
    out = tmp_path / "bits"
    V.run_bits("navtest", spec, out, tokens_file=str(tf), chunk=15)
    b = V.load_bits(out)
    assert b["tokens"] == subset40
    c1 = V.load_navtest(subset40)
    B = V.Boot(c1.logs)
    ref_nc = np.stack([d0m[t]["nc_d0m"] for t in subset40]); ref_ttc = np.stack([d0m[t]["ttc_d0m"] for t in subset40])
    assert np.array_equal(b["nc"]["GT0-MFT"], ref_nc) and np.array_equal(b["ttc"]["GT0-MFT"], ref_ttc)         # the adapter == F2's d0m, bit for bit
    row = {}
    for rn in ("agg32", "pdac*p_ep"):
        ref = V.arm_eval(c1, V.survive(ref_nc, ref_ttc), rn, B)
        row[rn] = {"F2_d0m": (ref["pdms"]["point"], ref["n_switched"])}
        for n in ("GT0-MFT", "PERFECT", "PERFECT-SHIFT3", "NULL"):
            e = V.arm_eval(c1, V.survive(b["nc"][n], b["ttc"][n]), rn, B)
            row[rn][n] = (e["pdms"]["point"], e["n_switched"])
    fm = {n: {"nc_eq_d0m": float((b["nc"][n] == ref_nc).mean()), "ttc_eq_d0m": float((b["ttc"][n] == ref_ttc).mean())} for n in ("GT0-MFT", "PERFECT", "PERFECT-SHIFT3", "NULL")}
    (LOGS / "PERFECT_HEAD_REPRO.json").write_text(json.dumps({"subset": "SUBSET40 = first 20 sorted + first 20 d0m/agg32-switching navtest tokens", "tokens": len(subset40), "unit": "mean dPDMS x100 over the subset (NOT the 12,146 population)",
                                                              "cells": row, "bit_match_vs_d0m": fm, "gate_f2_population_cell_d0m_agg32": json.load(open(V.F2_JSON))["cells"]["d0m|agg32"]["point"]}, indent=1))
    g = row["agg32"]
    assert g["NULL"] == (0.0, 0)                                                      # a null head gives exactly C1's picks
    assert g["GT0-MFT"][0] == g["F2_d0m"][0] and g["GT0-MFT"][1] == g["F2_d0m"][1]
    assert g["F2_d0m"][0] > 0.5 and g["F2_d0m"][1] >= 15                              # the subset is not vacuous
    assert g["PERFECT"][0] >= 0.7 * g["F2_d0m"][0]                                    # sanity guard (not a card bar): the perfect head through the head path (8 key frames, CV tail, never absent) keeps most of the oracle gain; MEASURED 0.83 on SUBSET40, see PERFECT_HEAD_REPRO.json
    assert g["PERFECT-SHIFT3"][0] < 0.5 * g["PERFECT"][0]                             # +3 m loses most of it (C-SHIFT shape)
    # map-logic arm only differs from MF-T by false alarms the other way round (monotone): its veto set is a subset
    assert not ((~V.survive(b["nc"]["PERFECT-MAPLOGIC"], b["ttc"]["PERFECT-MAPLOGIC"])) & V.survive(b["nc"]["PERFECT"], b["ttc"]["PERFECT"])).any()


def test_ctrl_plan_and_ctrl_det_on_fixture_dump(subset40, dumps, tmp_path):
    h = V.HeadDump(dumps["perfect"])
    c1 = V.load_navtest(subset40)
    sd = V.SetData("navtest")
    ref = np.stack([sd.props(t) for t in subset40])
    assert all(V.ctrl_plan(h, c1, ref)[k] for k in ("logits_bit_equal", "pick_equal", "proposals_bit_equal"))
    z = dict(h.z)
    z["s_plan"] = z["s_plan"].copy(); z["s_plan"][0, 0, 0] += 1e-6
    np.savez(tmp_path / "bad.npz", **z)
    assert not V.ctrl_plan(V.HeadDump(tmp_path / "bad.npz"), c1, ref)["logits_bit_equal"]
    bits = {"nc": np.ones((3, 64), np.float32), "ttc": np.ones((3, 64), np.float32)}
    assert V.ctrl_det(h, h, bits, bits, subset40[:3])["PASS"]
    z2 = dict(h.z)
    z2["box"] = z2["box"] + 1e-3
    np.savez(tmp_path / "det.npz", **z2)
    assert not V.ctrl_det(h, V.HeadDump(tmp_path / "det.npz"), bits, bits, subset40[:3])["PASS"]


def test_hc40_calibration_smoke_on_16_cached_tokens(tmp_path):
    toks = V.hc40_cached_tokens()
    assert len(toks) == 16
    d = {k: MF.gt_head_dump("hc40", toks, str(tmp_path / f"{k}.npz"), kind="graded", seed=s) for k, s in (("s0", 1), ("s1", 2))}
    spec = V.make_spec(1, "hc40", s0=d["s0"], s1=d["s1"])
    assert len(spec["arms"]) == 3 + 20
    tf = tmp_path / "toks.txt"
    tf.write_text("\n".join(toks))
    out = tmp_path / "hc40bits"
    V.run_bits("hc40", spec, out, tokens_file=str(tf), chunk=8)
    b = V.load_bits(out)
    # CTRL-MONO (ii) on the graded head: the veto set grows monotonically as tau falls
    by_nc = {float(n.split("@")[1]): b["nc"][n] for n in b["nc"] if n.startswith("HA-s0@")}
    by_ttc = {float(n.split("@")[1]): b["ttc"][n] for n in b["ttc"] if n.startswith("HA-s0@")}
    assert V.ctrl_mono_tau(by_nc, by_ttc)["PASS"]
    # CTRL-MONO (i): GT0 MF-T veto set contains the map-logic veto set
    assert V.ctrl_mono_map(b["nc"]["GT0-map"], b["ttc"]["GT0-map"], b["nc"]["VA-GT0"] * 0 + 1, b["ttc"]["VA-GT0"] * 0 + 1)["PASS"] is False    # vacuous-MF-T regression arm: a checker that vetoes nothing must FAIL
    # calibrate (subset): refuses without --subset-ok, runs with it
    with pytest.raises(SystemExit, match="subset-ok|SUBSET|full list"):
        V.calibrate(out, tmp_path / "CALIB.json")
    r = V.calibrate(out, tmp_path / "CALIB.json", subset_ok=True)
    assert r["full_hc40_list"] is False and r["tokens"] == 16
    assert r["hc40_status"] in ("TARGET", "TARGET_MISSED") or r["hc40_status"].startswith("CAL-NULL")
    side = (tmp_path / "CALIB.sha256").read_text().split()[0]
    assert side == V.sha256_file(tmp_path / "CALIB.json") == r["_sha256"]
    assert len(r["heads"]["s0"]["curve"]) == 10
    assert r["navtest_allowed"] is (r["R_star"] is not None)
    # the real read refuses this FIXTURE calibration (subset)
    if r["navtest_allowed"]:
        with pytest.raises(SystemExit, match="SUBSET"):
            V.require_calib(tmp_path / "CALIB.json", r["_sha256"])
    (LOGS / "HC40_SMOKE_CALIB.json").write_text((tmp_path / "CALIB.json").read_text())


def test_navtest_read_end_to_end_on_fixture_and_refusals(subset40, dumps, tmp_path):
    """hand-written CALIB (FIXTURE) -> navtest bits for VA / VA-r / VA-SHUF / VA-GT0 -> read.  The read must refuse a wrong sha and a bits dir built under another calib."""
    calib = {"card_sha256": V.CARD_SHA, "navtest_allowed": True, "full_hc40_list": False, "hc40_status": "TARGET", "R_star": "agg32", "tau_star_0": 0.5, "tau_star_1": 0.4, "hc40_gains_x100": "FIXTURE"}
    cp = tmp_path / "CALIB.json"
    cp.write_text(json.dumps(calib))
    sha = V.sha256_file(cp)
    spec = V.make_spec(0, "navtest", s0=dumps["perfect"], s1=dumps["perfect"], shuf=dumps["null"], calib=str(cp), calib_sha=sha, allow_fixture=True)
    assert [a["name"] for a in spec["arms"]] == ["VA", "VA-r", "VA-SHUF", "VA-GT0"]
    assert all(a["mapfree"] for a in spec["arms"])
    tf = tmp_path / "t.txt"
    tf.write_text("\n".join(subset40))
    out = tmp_path / "ntbits"
    V.run_bits("navtest", spec, out, tokens_file=str(tf), chunk=20, allow_fixture=True)
    with pytest.raises(SystemExit, match="mismatch"):
        V.run_read(out, cp, "0" * 64, tmp_path / "r.json", allow_subset=True)
    with pytest.raises(SystemExit, match="SUBSET|full"):
        V.run_read(out, cp, sha, tmp_path / "r.json")                                   # a fixture calib / subset is not a read
    res = V.run_read(out, cp, sha, tmp_path / "READ.json", allow_subset=True)
    assert res["R_star"] == "agg32" and res["full_navtest"] is False
    assert res["arms"]["VA-SHUF"]["n_switched"] == 0                                    # the null "SHUF" head picks C1's
    assert res["flags"]["VA"]["P2"] in (True, False) and res["outcome"]["outcome"]
    assert "PENDING" in str(res["CTRL-T"]) and "PENDING" in str(res["families"])
    assert (tmp_path / "picks_navtest.npz").exists()
    assert res["outcome"]["notes"]                                                      # controls absent -> PROVISIONAL, never PASS
    # tampering: a tau in the spec that differs from CALIB is refused by the read
    sp = json.loads((out / "SPEC.json").read_text())
    sp["arms"][0]["tau"] = 0.9
    (out / "SPEC.json").write_text(json.dumps(sp, sort_keys=True, indent=1))
    with pytest.raises(SystemExit, match="tau"):
        V.run_read(out, cp, sha, tmp_path / "R2.json", allow_subset=True)
    (LOGS / "NAVTEST_FIXTURE_READ.json").write_text(json.dumps(res, indent=1, default=str))
