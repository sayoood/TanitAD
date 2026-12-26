"""R10S3-MECH (opt-in ``--s3-tgp``; PREREG_XTAC_AMENDMENT4_DRAFT.md): the O-TGP4 arm and the TGP feed (F6: ``tgp_xy`` / ``tgp_b`` / ``tgp_valid``) on a tiny REAL L8-live RefCV3Model (WP7's builders
in stack/tests/test_r10_l8_wiring.py) behind the fake bridge of the banked call structure, plus the pure stop-rule functions of xtac_read. Each new mode has a RED arm; the OFF-identity of the
sealed A1 read (FEED_NAMES, the A1 dump keys, the A1 probe's counters, the build_xtac_gt keys) is pinned. Run the WHOLE file (module fixtures)."""
import dataclasses
import json
import os

import numpy as np
import pytest
import torch

import _tiny as TN
import conftest as CF
import tac_probe as TP
import xtac_read as XR

W = None


def _w():
    global W
    if W is None:
        pytest.importorskip("timm")
        try:
            import test_r10_l8_wiring as W_
        except Exception as e:      # noqa: BLE001
            pytest.skip(f"WP7's L8 rig is not importable under {CF.ROOT}: {e}")
        W = W_
    return W


class S3Bridge(TN.FakeBridge):
    """The fake bridge whose forward passes the measured ego window the TGP needs (an L8 model raises without it)."""

    def __init__(self, cfg, model, arm_seeds=(0, 1)):
        super().__init__(cfg, model, arm_seeds)
        W_ = _w()

        def run_model8(model, rows_u8, decl, nav, vmax, hist_poses, grid, valid, steps, seed, device, r8_nav=None):
            tok, aseed = self.state["tok"], self.state["arm_seed"]
            bt = W_.batch(self.cfg, 1, seed=TN.tok_seed(tok))
            bt["nav_cmd"] = torch.tensor([TN.tok_seed(tok) % 3])
            torch.manual_seed(int(seed) % (2 ** 31))
            with torch.no_grad():
                out = model(bt["frames"], nav_cmd=bt["nav_cmd"], v0=bt["v0"], steps=self.cfg.core.decoder.diffusion_steps, ego_poses=bt["ego_poses"], ego_n_past=bt["n_past"])
            self.outs[(aseed, tok)] = out
            traj = out["traj"].float()[0].numpy().astype(np.float32)
            return {"traj": traj.astype(np.float64), "traj_f32": traj, "diag": {"sel_idx": int(out["sel_idx"][0])}, "v0": float(bt["v0"][0])}
        self.run_model8 = run_model8


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    W_ = _w()
    T = W_.trainer()
    cfg0, m0 = W_.build(T, 0)
    base = {k: v.clone() for k, v in m0.state_dict().items()}
    table = W_.table_file(tmp_path_factory.mktemp("s3tab"))
    cfg, mh, _ = W_.l8_model(T, base, W_.l8_args("live", table=table))
    W_.warm(mh)
    mh.eval()
    return {"cfg": cfg, "mh": mh, "T": T, "base": base, "table": table, "a1": (cfg0, m0)}


def _gt(path, goal4_vals=None, untag=(), tokens=TN.TOKENS, logs=TN.LOGS, with_goal4=True):
    TN.write_gt(path, tokens=tokens, logs=logs, untag=untag)
    if with_goal4:
        z = dict(np.load(path))
        n = len(tokens)
        g4 = np.asarray(np.random.default_rng(11).normal(size=(n, 2)) * 4 + np.array([20.0, 0.0]) if goal4_vals is None else goal4_vals, np.float64)
        for i in untag:
            g4[i] = np.nan
        z["goal4"] = g4
        np.savez(path, **z)
    return path


def _model(rig):
    """A fresh identical L8-live model per run (weights from the module fixture)."""
    W_ = _w()
    m = W_.twin(rig["T"], rig["mh"])
    m.eval()
    return rig["cfg"], m


def run_s3(rig, arm, out_dir, *, gt=None, donor=None, tokens=TN.TOKENS, s3=True, model=None):
    cfg, m = model or _model(rig)
    fb = S3Bridge(cfg, m)
    probe = TP.Probe(arm, out_dir, gt=TP.GT(gt) if gt else None, donors=TP.DonorSet(donor) if donor else None, s3=s3)
    TP.install(fb, probe)
    fb.roll(tokens, (0, 1))
    rec = probe.store.finish()
    return probe, fb, rec


@pytest.fixture(scope="module")
def env(rig, tmp_path_factory):
    d = str(tmp_path_factory.mktemp("s3mech"))
    gt = _gt(os.path.join(d, "gt.npz"))
    probe, fb, rec = run_s3(rig, "OWN", os.path.join(d, "OWN"), gt=gt)
    return {"d": d, "gt": gt, "own": {"probe": probe, "outs": fb.outs, "dir": os.path.join(d, "OWN")}}


def plans_equal(a, b, keys=None):
    return all(torch.equal(a[k]["traj"], b[k]["traj"]) and torch.equal(a[k]["sel_idx"], b[k]["sel_idx"]) for k in (keys or a))


# ---- OFF-identity of the sealed A1 read ------------------------------------------------------------------------------------------------------
def test_OFF_feed_names_the_arm_table_and_the_a1_probe_are_unchanged(tmp_path):
    assert TP.FEED_NAMES == ("lat_prior", "lon_prior", "behaviour_term", "logp_lat3", "logp_lon6", "cons_lat8", "cons_lon8", "target_latent", "bank_speed_pred", "g_tac")
    assert TP.ARMS == ("OWN", "SELF", "K-CUT", "K-SHUF", "O-SHARP", "O-HYP", "O-GOAL2", "O-ALL") and TP.KCUT_FEEDS == TP.SCENE_KEYS + TP.R8_KEYS + ("target_latent", "g_tac")
    assert TP.FEED_NAMES_S3 == TP.FEED_NAMES + ("tgp_xy", "tgp_b", "tgp_valid") and TP.ARMS_S3_ONLY == ("O-TGP4",)
    p = TP.Probe("OWN", str(tmp_path))
    assert p.s3 is False and p.feeds is TP.FEED_NAMES and "tgp4_edits" not in p.counts and "tgp4_untagged" not in p.counts
    assert XR.ARMS_SCORED == ("OWN", "K-CUT", "K-SHUF", "O-SHARP", "O-HYP", "O-GOAL2", "O-ALL")
    with pytest.raises(TP.ProbeRefused, match="O-TGP4 needs --s3-tgp"):
        TP.Probe("O-TGP4", str(tmp_path))                                             # the A1 read cannot name the S3 arm
    assert TP.main(["code_dir", "--xtac-arm", "O-TGP4", "--", "--out", "x"]) == 2      # the CLI too: the flag is mandatory AND O-TGP4 needs --s3-tgp


def test_OFF_an_a1_dump_has_exactly_the_a1_keys_and_a_donor_read_of_it_is_unchanged(tmp_path):
    cfg, m = TN.build_model()
    fb = TN.FakeBridge(cfg, m)
    pr = TP.Probe("OWN", str(tmp_path / "own"))
    TP.install(fb, pr)
    fb.roll(TN.TOKENS, (0, 1))
    pr.store.finish()
    z = np.load(str(tmp_path / "own" / "tac_OWN_s0.npz"))
    assert sorted(set(z.files) - {"token", "seed", "arm", "slot2s"}) == sorted(TP.FEED_NAMES)
    ds = TP.DonorSet(str(tmp_path / "own"))
    assert set(next(iter(ds.get(0).values()))) == set(TP.FEED_NAMES)


@pytest.mark.skipif(not os.path.isdir(os.path.join(CF.ROOT, "taniteval", "taniteval")), reason="no taniteval under the tree")
def test_OFF_build_xtac_gt_writes_goal4_only_when_asked():
    import build_xtac_gt as G
    doc = {f"t{i}": {"log_name": f"log{i // 2}", "human_future_poses": [[float(k), 0.0, 0.0] for k in range(1, 9)]} for i in range(8)}
    a, b = G.build(doc, sorted(doc)), G.build(doc, sorted(doc), goal4=True)
    assert "goal4" not in a and set(b) - set(a) == {"goal4"}
    assert np.allclose(b["goal4"][0], [8.0, 0.0]) and np.allclose(b["goal2"][0], [4.0, 0.0]) and G.GOAL4_ROW == 7 and G.GOAL_ROW == 3
    for k in a:
        if not k.startswith("_") and k != "definition":
            same = np.array_equal(a[k], b[k], equal_nan=True) if a[k].dtype.kind == "f" else np.array_equal(a[k], b[k])
            assert same, k


def test_a1_mode_refuses_an_s3_checkpoint_rather_than_silently_skipping_f6(rig, tmp_path):
    with pytest.raises(TP.ProbeRefused, match="--s3-tgp is off"):
        run_s3(rig, "OWN", str(tmp_path / "x"), s3=False)


# ---- the TGP feed is dumped (OWN) -----------------------------------------------------------------------------------------------------------
def test_own_dumps_the_tgp_feed_per_token_and_it_is_the_live_prediction(env):
    z = np.load(os.path.join(env["own"]["dir"], "tac_OWN_s0.npz"))
    assert {"tgp_xy", "tgp_b", "tgp_valid"} <= set(z.files) and z["tgp_xy"].shape == (len(TN.TOKENS), 2) and np.all(z["tgp_valid"] == 1.0)       # eval feeds the prediction, valid 1
    assert len({tuple(r) for r in z["tgp_xy"].round(6)}) > 1                       # a per-token prediction, not a constant
    assert env["own"]["probe"].counts["tgp4_edits"] == 0 and env["own"]["probe"].counts["feed_edits"] == 0


def test_the_dumped_tgp_row_is_paired_to_its_token(rig, env, tmp_path):
    """A bridge rolling the tokens in the REVERSE order dumps the same row for the same token (a swapped pairing would differ)."""
    run_s3(rig, "OWN", str(tmp_path / "rev"), gt=env["gt"], tokens=tuple(reversed(TN.TOKENS)))
    a, b = np.load(os.path.join(env["own"]["dir"], "tac_OWN_s0.npz")), np.load(str(tmp_path / "rev" / "tac_OWN_s0.npz"))
    ia, ib = {str(t): i for i, t in enumerate(a["token"])}, {str(t): i for i, t in enumerate(b["token"])}
    assert set(ia) == set(ib) and all(np.array_equal(a["tgp_xy"][ia[t]], b["tgp_xy"][ib[t]]) for t in ia)


def test_s3_probe_on_an_a1_model_is_refused_not_silent(tmp_path):
    cfg, m = TN.build_model()
    fb = TN.FakeBridge(cfg, m)
    pr = TP.Probe("OWN", str(tmp_path), s3=True)
    TP.install(fb, pr)
    with pytest.raises(TP.ProbeRefused, match="no 'tgp'"):
        fb.roll(TN.TOKENS[:1], (0,))


# ---- O-TGP4 ---------------------------------------------------------------------------------------------------------------------------------
def test_o_tgp4_writes_the_gt_4s_pose_with_valid_1_and_reads_it_back_exactly(rig, env):
    p, fb, rec = run_s3(rig, "O-TGP4", os.path.join(env["d"], "O-TGP4"), gt=env["gt"])
    n = 2 * len(TN.TOKENS)
    assert p.counts["tokens"] == n and p.counts["tgp4_edits"] == n and p.counts["tgp4_untagged"] == 0 and p.counts["readbacks_ok"] == n and p.counts["feed_edits"] == 0
    g = TP.GT(env["gt"])
    z, o = np.load(os.path.join(env["d"], "O-TGP4", "tac_O-TGP4_s0.npz")), np.load(os.path.join(env["own"]["dir"], "tac_OWN_s0.npz"))
    io = {str(t): i for i, t in enumerate(o["token"])}
    for i, t in enumerate(z["token"]):
        assert np.array_equal(z["tgp_xy"][i], g.goal4[g.row(str(t))].astype(np.float32)) and z["tgp_valid"][i] == 1.0
        assert np.array_equal(z["tgp_b"][i], o["tgp_b"][io[str(t)]])                    # b is the model's own (the selection's scale)
        for k in TP.FEED_NAMES:                                                          # F1-F5 untouched: only F6 differs (and what it moves downstream)
            if k in ("logp_lat3", "logp_lon6", "lat_prior", "lon_prior", "behaviour_term", "cons_lat8", "cons_lon8"):
                assert np.array_equal(z[k][i], o[k][io[str(t)]]), k
    assert not plans_equal(env["own"]["outs"], fb.outs), "control: the oracle goal moves the plan on this build (a no-op edit would leave it identical)"


def test_RED_o_tgp4_refusals(rig, env, tmp_path):
    no4 = _gt(str(tmp_path / "gt_no4.npz"), with_goal4=False)
    with pytest.raises(TP.ProbeRefused, match="goal4"):
        TP.Probe("O-TGP4", str(tmp_path), gt=TP.GT(no4), s3=True)
    with pytest.raises(TP.ProbeRefused, match="goal4"):
        TP.Probe("O-TGP4", str(tmp_path), s3=True)
    with pytest.raises(TP.ProbeRefused, match="K-CUT is not defined"):
        TP.Probe("K-CUT", str(tmp_path), table={"x": 1}, s3=True)


def test_RED_o_tgp4_whose_edit_never_fires_is_refused(rig, env, tmp_path, monkeypatch):
    monkeypatch.setattr(TP.Probe, "_on_tgp", lambda self, r8: self.tap.update(tgp_xy=np.zeros(2, np.float32), tgp_b=np.zeros(2, np.float32), tgp_valid=np.float32(1)))
    with pytest.raises(TP.ProbeRefused, match="edit 'tgp4' fired 0 times"):
        run_s3(rig, "O-TGP4", str(tmp_path / "unreach"), gt=env["gt"], tokens=TN.TOKENS[:1])


def test_RED_o_tgp4_readback_catches_a_wrong_value(rig, env, tmp_path, monkeypatch):
    real = dataclasses.replace

    def bad_replace(obj, **kw):
        if "goal" in kw:
            kw["goal"] = kw["goal"] + 1e-3
        return real(obj, **kw)
    monkeypatch.setattr(dataclasses, "replace", bad_replace)
    with pytest.raises(TP.ProbeRefused, match="C4: the fed TGP read back"):
        run_s3(rig, "O-TGP4", str(tmp_path / "rb"), gt=env["gt"], tokens=TN.TOKENS[:1])


def test_o_tgp4_untagged_tokens_are_not_edited_and_are_counted(rig, env, tmp_path):
    gt = _gt(str(tmp_path / "gt_untag.npz"), untag=(1, 5))
    p, fb, _ = run_s3(rig, "O-TGP4", str(tmp_path / "ut"), gt=gt)
    assert p.counts["tgp4_untagged"] == 4 and p.counts["tgp4_edits"] == 12
    for (aseed, tok), out in fb.outs.items():                                       # an untagged token's plan equals OWN's (nothing was written)
        if tok in (TN.TOKENS[1], TN.TOKENS[5]):
            assert torch.equal(out["traj"], env["own"]["outs"][(aseed, tok)]["traj"])


# ---- K-SHUF shuffles the TGP feed -------------------------------------------------------------------------------------------------------------
def test_kshuf_replaces_the_tgp_feed_by_the_donors_bit_for_bit_and_marginals_are_exact(rig, env):
    p, fb, _ = run_s3(rig, "K-SHUF", os.path.join(env["d"], "K-SHUF"), gt=env["gt"], donor=env["own"]["dir"])
    g = TP.GT(env["gt"])
    z, o = np.load(os.path.join(env["d"], "K-SHUF", "tac_K-SHUF_s0.npz")), np.load(os.path.join(env["own"]["dir"], "tac_OWN_s0.npz"))
    io = {str(t): i for i, t in enumerate(o["token"])}
    for i, t in enumerate(z["token"]):
        dt = g.donor[g.row(str(t))]
        for k in TP.FEED_NAMES_S3:
            assert np.array_equal(z[k][i], o[k][io[dt]]), (t, k)
    for k in TP.TGP_NAMES:
        a, b = sorted(map(bytes, z[k].reshape(len(z["token"]), -1).astype(np.float32))), sorted(map(bytes, o[k].reshape(len(o["token"]), -1).astype(np.float32)))
        assert a == b
    assert p.counts["feed_edits"] == 13 * 2 * len(TN.TOKENS)                        # the 10 A1 feeds + the 3 TGP feeds, each exactly once per forward
    assert any(not torch.equal(env["own"]["outs"][k]["g_tac"], fb.outs[k]["g_tac"]) for k in fb.outs)      # the shuffle reached the model (the tiny build's selected plan can still be the same candidate)


def test_RED_kshuf_that_skips_the_tgp_replacement_is_refused(rig, env, tmp_path, monkeypatch):
    """A K-SHUF whose F6 replacement never happens (the S3 path unreachable) is REFUSED by the per-feed fire count, never a silent no-op."""
    monkeypatch.setattr(TP.Probe, "_on_tgp", lambda self, r8: self.tap.update(tgp_xy=r8["tgp"]["feed"].goal[0].numpy(), tgp_b=r8["tgp"]["feed"].b[0].numpy(), tgp_valid=np.float32(1)))
    with pytest.raises(TP.ProbeRefused, match="edit 'feed:tgp_xy' fired 0 times"):
        run_s3(rig, "K-SHUF", str(tmp_path / "skip"), gt=env["gt"], donor=env["own"]["dir"], tokens=TN.TOKENS[:1])


def test_RED_kshuf_with_a_donor_dump_that_lacks_the_tgp_keys_is_refused(rig, env, tmp_path):
    d = str(tmp_path / "donor_a1")
    os.makedirs(d)
    for s in (0, 1):
        z = dict(np.load(os.path.join(env["own"]["dir"], f"tac_OWN_s{s}.npz")))
        for k in TP.TGP_NAMES:
            z.pop(k)
        np.savez(os.path.join(d, f"tac_OWN_s{s}.npz"), **z)
    with pytest.raises(TP.ProbeRefused, match="donor dump has no"):
        run_s3(rig, "K-SHUF", str(tmp_path / "ks"), gt=env["gt"], donor=d, tokens=TN.TOKENS[:1])


def test_self_equals_own_bit_for_bit_on_the_s3_model(rig, env, tmp_path):
    p, fb, _ = run_s3(rig, "SELF", str(tmp_path / "self"))
    assert plans_equal(env["own"]["outs"], fb.outs) and p.counts["self_forces"] == 2 * len(TN.TOKENS)


# ---- the stop rule (pure) ---------------------------------------------------------------------------------------------------------------------
def rec(delta, lo, hi):
    return {"delta_x100": delta, "interval": {"status": "OK", "lo": lo, "hi": hi, "n_clusters": 30}}


def two(a, b=None):
    return {"s0": a, "s1": a if b is None else b}


def test_tgp4_reading_needs_lt_1_at_both_seeds():
    assert XR.decide_tgp4(two(rec(0.4, -0.2, 1.0)))["verdict"] == "NO-HEADROOM-LT1"
    assert XR.decide_tgp4(two(rec(0.99, 0.5, 1.5)))["verdict"] == "NO-HEADROOM-LT1"
    assert XR.decide_tgp4(two(rec(1.0, 0.5, 1.5)))["verdict"] == "HEADROOM-GE1-AT-A-SEED"            # exactly 1.0 is not "< 1.0"
    assert XR.decide_tgp4(two(rec(0.2, 0.0, 0.4), rec(1.2, 0.6, 1.8)))["verdict"] == "HEADROOM-GE1-AT-A-SEED"
    with pytest.raises(ValueError):
        XR.decide_tgp4(two({"delta_x100": 1.0, "interval": {"status": "UNAVAILABLE", "reason": "x"}}))


@pytest.mark.parametrize("cost,tgp4,stop,split", [
    (two(rec(0.0, 0.0, 0.0)), two(rec(0.0, 0.0, 0.0)), True, False),                                   # decorative at both AND < 1.0 at both: STOP
    (two(rec(0.1, -0.2, 0.4)), two(rec(0.5, 0.0, 1.0)), True, False),
    (two(rec(1.2, 0.4, 2.0)), two(rec(0.0, 0.0, 0.0)), False, False),                                    # load-bearing: continue
    (two(rec(1.2, 0.4, 2.0), rec(0.1, -0.2, 0.4)), two(rec(0.0, 0.0, 0.0)), False, True),               # decorative at ONE seed: MM 9.1 -> reported, continue
    (two(rec(0.0, 0.0, 0.0)), two(rec(0.0, 0.0, 0.0), rec(1.4, 0.8, 2.0)), False, False),               # headroom at one seed: continue
    (two(rec(-1.2, -2.0, -0.4)), two(rec(0.0, 0.0, 0.0)), False, False),                                 # ADVERSE: continue
])
def test_s3_stop_rule_truth_table(cost, tgp4, stop, split):
    r = XR.s3_stop_rule(XR.decide_tack(cost), XR.decide_tgp4(tgp4))
    assert r["stop"] is stop and r["split_across_inference_seeds_report_to_PI"] is split
    assert ("STOPPED-BY-RULE" in r["consequence"]) is stop


def test_s3_c6_passes_and_each_mutated_rule_goes_red(monkeypatch):
    assert XR.c6_control_s3()["pass"] is True
    real = XR.s3_stop_rule

    def any_instead_of_all(tack, tgp4):
        inc = [v["ci_includes_0"] for v in tack["per_seed"].values()]
        lt1 = [v["lt_1"] for v in tgp4["per_seed"].values()]
        return {**real(tack, tgp4), "stop": bool(any(inc) and all(lt1)), "split_across_inference_seeds_report_to_PI": False}      # the PRE-9.1 "decorative at EITHER seed" reading
    monkeypatch.setattr(XR, "s3_stop_rule", any_instead_of_all)
    assert XR.c6_control_s3()["pass"] is False
    monkeypatch.setattr(XR, "s3_stop_rule", lambda tack, tgp4: {**real(tack, tgp4), "stop": False})                                    # a rule that never stops
    assert XR.c6_control_s3()["pass"] is False
    monkeypatch.setattr(XR, "s3_stop_rule", lambda tack, tgp4: {**real(tack, tgp4), "stop": True})                                     # a rule that always stops
    assert XR.c6_control_s3()["pass"] is False


def test_OFF_the_a1_c6_control_is_unchanged():
    assert XR.c6_control()["pass"] is True and set(XR.c6_control()) == {"pass", "taco", "tack"}


# ---- the read: the S3 hook of analyse and the artifact controls over real S3 rolls ----------------------------------------------------------------
@pytest.fixture(scope="module")
def B():
    X = XR._load(XR.X2READ, "x2_read_for_xtac_s3test")
    return X.load_bars8(CF.BARS8, CF.NAVSIM_CI)


def _frames(shift, arms=XR.ARMS_SCORED_S3, n_logs=12, per=6):
    import pandas as pd
    rng = np.random.default_rng(0)
    toks = [f"t{i:03d}" for i in range(n_logs * per)]
    logs = [f"log{i // per}" for i in range(len(toks))]
    base = np.clip(rng.normal(0.7, 0.15, len(toks)), 0.05, 1.0)
    out = {}
    for arm in arms:
        out[arm] = {}
        for s in XR.SEEDS:
            noise = np.random.default_rng(100 + (s == "s1")).normal(0, 0.004, len(toks))
            p = np.clip(base + shift.get(arm, 0.0) + noise, 0, 1)
            df = pd.DataFrame({"NC": 1.0, "DAC": 1.0, "TTC": p, "EP": p, "C": p, "DDC": 1.0}, index=pd.Index(toks, name="token"))
            df["PDMS"] = df["NC"] * df["DAC"] * (5 * df["TTC"] + 5 * df["EP"] + 2 * df["C"]) / 12.0
            out[arm][s] = df
    return out, toks, logs


CFG = {"n_boot": 2000, "seed": 0}


@pytest.mark.parametrize("shift,stop,tack,tgp4", [
    ({"K-SHUF": 0.0, "O-TGP4": 0.0}, True, "DECORATIVE", "NO-HEADROOM-LT1"),                  # nothing carries information and the oracle goal buys nothing: STOP
    ({"K-SHUF": -0.04, "O-TGP4": 0.0}, False, "LOAD-BEARING", "NO-HEADROOM-LT1"),              # the hierarchy is used: continue
    ({"K-SHUF": 0.0, "O-TGP4": 0.05}, False, "DECORATIVE", "HEADROOM-GE1-AT-A-SEED"),          # the wiring can carry a correct goal: continue
])
def test_real_estimator_s3_stop_rule_both_outcomes(B, shift, stop, tack, tgp4):
    fr, toks, logs = _frames(shift)
    r = XR.analyse(fr, toks, logs, B, CFG)
    assert r["X-TACK"]["verdict"] == tack and r["O-TGP4"]["verdict"] == tgp4 and r["S3_stop_rule"]["stop"] is stop
    assert r["controls"]["C6c_s3_stop_rule_decision_fed_OWN"]["pass"] is True and "X-TACO" not in r      # no O-ALL arm in the S3 check: X-TACO is not computed, never invented


def test_OFF_the_a1_analyse_has_no_s3_keys():
    import pandas as pd  # noqa: F401
    X = XR._load(XR.X2READ, "x2_read_for_xtac_s3off")
    Bb = X.load_bars8(CF.BARS8, CF.NAVSIM_CI)
    fr, toks, logs = _frames({}, arms=XR.ARMS_SCORED)
    r = XR.analyse(fr, toks, logs, Bb, CFG)
    assert "O-TGP4" not in r and "S3_stop_rule" not in r and "C6c_s3_stop_rule_decision_fed_OWN" not in r["controls"]


def _roll_s3(rig, root, arm, **kw):
    d = os.path.join(root, f"roll_{arm}", "bridge")
    probe, fb, _ = run_s3(rig, arm, d, **kw)
    for s, name in ((0, "R8_LEGAL"), (1, "R8_LEGAL_s1")):
        toks = [t for (sd, t) in fb.outs if sd == s]
        np.savez(os.path.join(d, f"seam_{name}.npz"), token=np.asarray(toks), poses=np.stack([fb.outs[(s, t)]["traj"].float().numpy()[0] for t in toks]))
    json.dump({"rc": 0, "counts": probe.counts}, open(os.path.join(d, TP.RECORD_NAME), "w"))
    return d


def test_artifact_controls_s3_pass_on_real_s3_rolls_and_go_red_when_a_tgp_feed_is_not_the_donors(rig, tmp_path):
    root = str(tmp_path)
    gt = _gt(os.path.join(root, "gt.npz"))
    g = TP.GT(gt)
    own = _roll_s3(rig, root, "OWN", gt=gt)
    _roll_s3(rig, root, "SELF")
    _roll_s3(rig, root, "K-SHUF", gt=gt, donor=own)
    _roll_s3(rig, root, "O-TGP4", gt=gt)
    c = XR.artifact_controls(root, g, list(TN.TOKENS), s3=True)
    failed = {k: v for k, v in c.items() if isinstance(v, dict) and v.get("pass") is False}
    assert not failed, failed
    assert "C3_record_O-TGP4" in c and c["C3_record_O-TGP4"]["pass"] and "C3_record_K-CUT" not in c and c["C4_kshuf_fed_equals_donor_s0"]["pass"]
    # RED: a K-SHUF dump whose TGP rows are OWN's own (the F6 shuffle did not happen) -> the donor control fails
    kd = os.path.join(root, "roll_K-SHUF", "bridge")
    for s in (0, 1):
        z = dict(np.load(os.path.join(kd, f"tac_K-SHUF_s{s}.npz")))
        o = np.load(os.path.join(own, f"tac_OWN_s{s}.npz"))
        io = {str(t): i for i, t in enumerate(o["token"])}
        z["tgp_xy"] = np.stack([o["tgp_xy"][io[str(t)]] for t in z["token"]])
        np.savez(os.path.join(kd, f"tac_K-SHUF_s{s}.npz"), **z)
    assert XR.artifact_controls(root, g, list(TN.TOKENS), s3=True)["C4_kshuf_fed_equals_donor_s0"]["pass"] is False
    # RED: the same S3 dump read in A1 mode is not checked for the TGP keys (A1's control is unchanged): the A1 path ignores them
    assert XR.artifact_controls(root, g, list(TN.TOKENS), s3=False)["C4_kshuf_fed_equals_donor_s0"]["pass"] is True
