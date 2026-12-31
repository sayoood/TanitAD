"""CPU tests of forecast_dump.py (B-F4): fixtures only (tiny random REFe trunk, synthetic frames, deterministic stand-in plan outputs; heads random, NEVER trained).
Run (whole file, not -k):  PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 VAGT_DUMP_FIXTURE=1 python -m pytest -q -p no:cacheprovider forecast/build/dump/tests/test_forecast_dump.py
Deliberate-regression arms (each must FAIL its check): a partner map with a fixed point; a head asked for the wrong mode; a perturbed re-dump (CTRL-DET); a perturbed CTRL-PLAN reference."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["VAGT_DUMP_FIXTURE"] = "1"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import forecast_dump as F  # noqa: E402

D, FH = F.D, F.FH
AH, VT, _ = D._boot()
C1SHA = "ab" * 32
LOGS = [["logA", ["0000000000000001", "0000000000000002", "0000000000000003"]], ["logB", ["0000000000000004", "0000000000000005"]]]
MISSING = ["0000000000000003"]
ALL_TOK = sorted(t for _, tk in LOGS for t in tk)
READY = [(lg, t) for lg, tk in LOGS for t in tk if t not in MISSING]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def save_head(path, cfg, seed_meta=0, hist_mode=None, update=7):
    """hist_frames=0 is saved EXACTLY as the parent trainer saves HA (AH.VagtConfig dict, AH.build_head): the parent loader and this tool must both read it."""
    if cfg.hist_frames == 0:
        pc = AH.VagtConfig(**{k: getattr(cfg, k) for k in AH.VagtConfig.__dataclass_fields__})
        h, hc = AH.build_head(pc), dataclasses.asdict(pc)
    else:
        h, hc = FH.build_forecast_head(cfg), dataclasses.asdict(cfg)
    meta = {"head_config": hc, "weights": {}, "ckpt_sha256": C1SHA, "tool": "forecast_train/test", "seed": seed_meta, "label_derange": 0}
    if hist_mode:
        meta["hist_mode"] = hist_mode
    torch.save({"format": D.FORMAT, "head": {k: v.clone() for k, v in h.state_dict().items()}, "opt": {}, "update": update, "meta": meta}, str(path))
    return str(path)


def hcfg(frames, ego, seed):
    return FH.ForecastConfig(ctx_dim=256, width=64, heads=4, depth=2, n_queries=64, fut_steps=8, seed=seed, hist_frames=frames, hist_ego=ego)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    t = tmp_path_factory.mktemp("fd")
    heads = {"ha": save_head(t / "ha.pt", hcfg(0, 0, 0)), "f0": save_head(t / "f0.pt", hcfg(3, 1, 0), hist_mode="true"),
             "f1": save_head(t / "f1.pt", hcfg(3, 1, 1), hist_mode="true"), "frep": save_head(t / "frep.pt", hcfg(3, 1, 0), hist_mode="repeat")}
    spec = t / "spec.json"
    spec.write_text(json.dumps({"logs": LOGS, "seed": 7, "missing": MISSING}))
    ready = t / "ready.txt"
    ready.write_text("".join(f"{lg} {tk}\n" for lg, tk in READY))
    pm = F.shist_partner_map(READY)
    pmf = t / "partner.tsv"
    pmf.write_text(F.partner_map_text(pm))
    plans = [D.fixture_plan(x) for x in ALL_TOK]
    rp = t / "ref_props.npz"
    np.savez(rp, token=np.array(ALL_TOK), logits=np.stack([p[0] for p in plans]), pick=np.array([p[1] for p in plans], np.int64), proposals=np.stack([p[2] for p in plans]))
    # the PARENT dump of HA-s0 on ALL tokens (parent tool, parent format) = the fallback source
    pd = t / "parent_dump"
    assert D.main(["dump", "--set", "fixture", "--fixture-spec", str(spec), "--no-expect", "--device", "cpu", "--c1-sha256", C1SHA, "--out-dir", str(pd), "--head", f"s0={heads['ha']}"]) == 0
    assert D.main(["assemble", "--dump-dir", str(pd), "--set", "hc40fix", "--out-dir", str(t / "parent_asm")]) == 0
    return {"t": t, "heads": heads, "spec": str(spec), "ready": str(ready), "pmf": str(pmf), "rp": str(rp), "parent": str(t / "parent_asm" / "hc40fix__s0.npz")}


def dump_args(env, out, heads, extra=()):
    a = ["dump", "--set", "fixture", "--fixture-spec", env["spec"], "--no-expect", "--device", "cpu", "--c1-sha256", C1SHA, "--out-dir", str(out), "--ready-list", env["ready"],
         "--partner-map", env["pmf"]]
    for n, m in heads:
        a += ["--head", f"{n}={env['heads'][n]}@{m}"]
    return a + list(extra)


@pytest.fixture(scope="module")
def run1(env):
    out = env["t"] / "dump1"
    heads = [("f0", "true"), ("f1", "true"), ("frep", "repeat"), ("f0s", "shist"), ("ha0", "slot0"), ("ha1", "slot1")]
    # names f0s / ha0 / ha1 re-use files: f0s = f0's file, ha0 / ha1 = ha's file
    a = ["dump", "--set", "fixture", "--fixture-spec", env["spec"], "--no-expect", "--device", "cpu", "--c1-sha256", C1SHA, "--out-dir", str(out), "--ready-list", env["ready"], "--partner-map", env["pmf"],
         "--head", f"f0={env['heads']['f0']}@true", "--head", f"f1={env['heads']['f1']}@true", "--head", f"frep={env['heads']['frep']}@repeat", "--head", f"f0s={env['heads']['f0']}@shist",
         "--head", f"ha0={env['heads']['ha']}@slot0", "--head", f"ha1={env['heads']['ha']}@slot1", "--head", f"ha2={env['heads']['ha']}@slot2", "--ref-props", env["rp"], "--require-bit-identical"]
    assert F.main(a) == 0
    asm = env["t"] / "asm1"
    assert F.main(["assemble", "--dump-dir", str(out), "--set", "hc40fix", "--out-dir", str(asm), "--parent-dump", env["parent"]]) == 0
    return {"out": out, "asm": asm}


def fixture_src(env):
    src = D.FixtureSource(json.load(open(env["spec"])))
    src.setup("cpu")
    return src


def manual(env, name, mode, log, tok, partner_tok=None):
    """the independent reference: build the ctx slots and call the head by hand."""
    src = fixture_src(env)
    hist = F.FixtureHistIndex({"missing": MISSING})
    own = hist.resolve(log, tok)
    h, _ = F.load_forecast_head(env["heads"][name])
    t0 = src.tap_ctx(log, tok).float()
    if mode == "true":
        ctx = torch.stack([t0, src.tap_ctx(log, own.slots[1].key).float(), src.tap_ctx(log, own.slots[2].key).float()], 1)
        ego = torch.from_numpy(own.ego_array())[None]
    elif mode == "repeat":
        ctx, ego = torch.stack([t0, t0.clone(), t0.clone()], 1), torch.from_numpy(own.ego_array())[None]
    elif mode == "shist":
        plog, ptok = partner_tok
        pr = hist.resolve(plog, ptok)
        ctx = torch.stack([t0, src.tap_ctx(plog, pr.slots[1].key).float(), src.tap_ctx(plog, pr.slots[2].key).float()], 1)
        ego = torch.from_numpy(np.stack([own.ego_array()[0], pr.ego_array()[1], pr.ego_array()[2]]).astype(np.float32))[None]
    else:
        ctx, ego = t0, None
    with torch.no_grad():
        return {k: v[0].numpy() for k, v in h(ctx, ego).items()}


# ------------------------------------------------------------------------------------------------ the derangement
@pytest.mark.parametrize("n", [2, 3, 10, 257])
def test_sattolo_is_a_single_cycle_without_fixed_points(n):
    p = F.sattolo_perm(n, F.SEED_SHIST)
    assert sorted(p) == list(range(n)) and all(p[i] != i for i in range(n))
    assert p == F.sattolo_perm(n, F.SEED_SHIST) and (n < 4 or p != F.sattolo_perm(n, F.SEED_SHIST + 1))
    keys = [f"k{i}" for i in range(n)]
    assert F.check_derangement(keys, {keys[i]: keys[p[i]] for i in range(n)})["ok"]


def test_sattolo_refuses_n_below_2():
    with pytest.raises(D.Refused):
        F.sattolo_perm(1, 1)


def test_derangement_check_catches_a_fixed_point_and_a_two_cycle():
    """DELIBERATE REGRESSION: a fixed point; two disjoint cycles (a derangement but not Sattolo's one cycle); a non-bijection."""
    keys = [f"k{i}" for i in range(6)]
    p = F.sattolo_perm(6, 1)
    m = {keys[i]: keys[p[i]] for i in range(6)}
    assert F.check_derangement(keys, m)["ok"]
    bad = dict(m)
    a = keys[0]
    b = next(k for k in keys if m[k] == a)
    bad[b], bad[a] = b, m[a]                                   # b now maps to itself
    assert not F.check_derangement(keys, bad)["ok"]
    two = {keys[0]: keys[1], keys[1]: keys[0], keys[2]: keys[3], keys[3]: keys[2], keys[4]: keys[5], keys[5]: keys[4]}
    assert "not one cycle" in " ".join(F.check_derangement(keys, two)["problems"])
    assert not F.check_derangement(keys, {k: keys[0] for k in keys})["ok"]


def test_real_partner_map_matches_the_recomputation():
    """the committed map is the pure function of (HC40_F_READY.txt, seed 20261201)."""
    ready = F.read_ready_list(F.HC40_READY, F.HC40_READY_SHA)
    assert len(ready) == 2247
    m = F.shist_partner_map(ready)
    assert all(a != b for a, b in m.items()) and F.check_derangement(sorted(ready, key=lambda k: f"{k[0]} {k[1]}"), m)["ok"]
    p = HERE.parent / "SHIST_PARTNER_MAP.tsv"
    if p.exists():
        assert F.read_partner_map(str(p)) == m
        assert open(str(p) + ".sha256").read().split()[0] == sha(p)


def test_cli_refuses_a_partner_map_with_a_fixed_point(env, tmp_path):
    ks = sorted(READY, key=lambda k: f"{k[0]} {k[1]}")
    m = F.shist_partner_map(READY)
    a, b = ks[0], m[ks[0]]
    bad = dict(m)
    bad[a] = a
    bad[next(k for k in ks if m[k] == a)] = b                   # a -> a, and its old predecessor takes a's old target: a bijection with a fixed point
    pf = tmp_path / "bad.tsv"
    pf.write_text(F.partner_map_text(bad))
    a = dump_args(env, tmp_path / "o", [("f0", "shist")])
    a[a.index("--partner-map") + 1] = str(pf)
    assert F.main(a) == 2


# ------------------------------------------------------------------------------------------------ the head loader and the mode guard
def test_loader_round_trip_and_parent_head_is_hist0(env):
    h, info = F.load_forecast_head(env["heads"]["f0"])
    assert info["round_trip_ok"] and info["n_hist_params"] == 1792 and info["cfg"]["hist_frames"] == 3
    hp, ip = F.load_forecast_head(env["heads"]["ha"])
    assert ip["cfg"]["hist_frames"] == 0 and ip["n_hist_params"] == 0
    ph, pi = D.load_vagt_head(env["heads"]["ha"])                              # the PARENT loader on the same file: identical state
    assert pi["state_sha256"] == ip["state_sha256"]
    c = torch.randn(2, 40, 256, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        a, b = hp(c), ph(c)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_mode_guard_refuses_wrong_shapes_and_modes(env):
    for name, mode, msg in (("f0", "slot0", "single-frame"), ("ha", "true", "hist_frames=3"), ("frep", "true", "trained in hist mode"), ("f0", "repeat", "trained in hist mode"), ("f0", "bogus", "unknown mode")):
        h, info = F.load_forecast_head(env["heads"][name])
        with pytest.raises(D.Refused, match=msg):
            F.check_mode(name, mode, info)
    h, info = F.load_forecast_head(env["heads"]["f0"])
    F.check_mode("f0", "shist", info)                                           # shist re-uses a true-mode head
    F.check_mode("f0", "true", info)


# ------------------------------------------------------------------------------------------------ the dump
def test_ready_rows_equal_the_independent_manual_forward_bit_for_bit(env, run1):
    z = {n: np.load(run1["out"] / "logA.npz", allow_pickle=False) for n in ("x",)}["x"]
    toks = [str(t) for t in z["token"]]
    assert toks == ["0000000000000001", "0000000000000002"]                      # the MISSING token 3 was never forwarded
    for i, t in enumerate(toks):
        for name, mode in (("f0", "true"), ("f1", "true"), ("frep", "repeat"), ("ha0", "slot0"), ("ha1", "slot1")):
            ref = manual(env, {"ha0": "ha", "ha1": "ha"}.get(name, name), mode, "logA", t) if mode not in ("slot1",) else None
            if mode == "slot1":
                src = fixture_src(env)
                own = F.FixtureHistIndex({"missing": MISSING}).resolve("logA", t)
                h, _ = F.load_forecast_head(env["heads"]["ha"])
                with torch.no_grad():
                    ref = {k: v[0].numpy() for k, v in h(src.tap_ctx("logA", own.slots[1].key).float()).items()}
            for k in D.HEAD_FIELDS:
                assert np.array_equal(z[f"{name}__{k}"][i], ref[k]), (name, mode, t, k)


def test_modes_differ_from_each_other(run1):
    z = np.load(run1["out"] / "logA.npz")
    assert not np.array_equal(z["f0__presence_logit"], z["frep__presence_logit"])      # true vs repeat: the head reads the history content (same weights are NOT the same file, but the arms differ)
    assert not np.array_equal(z["f0__vel"], z["f0s__vel"])                           # shist differs from true
    assert not np.array_equal(z["ha0__vel"], z["ha1__vel"])


def test_shist_uses_the_partner_history_and_partner_ego(env, run1):
    pm = F.read_partner_map(env["pmf"])
    z = np.load(run1["out"] / "logB.npz")
    for i, t in enumerate([str(x) for x in z["token"]]):
        pk = pm[("logB", t)]
        assert pk != ("logB", t) and str(z["f0s__partner"][i]) == f"{pk[0]}/{pk[1]}"
        ref = manual(env, "f0", "shist", "logB", t, partner_tok=pk)
        for k in D.HEAD_FIELDS:
            assert np.array_equal(z[f"f0s__{k}"][i], ref[k]), (t, k)
        own = F.FixtureHistIndex({}).resolve("logB", t)
        part = F.FixtureHistIndex({}).resolve(*pk)
        assert np.array_equal(z["f0s__ego_used"][i][0], np.zeros(3)) and np.array_equal(z["f0s__ego_used"][i][1:], part.ego_array()[1:]) and not np.array_equal(own.ego_array()[1:], part.ego_array()[1:])
        assert np.array_equal(z["ego_true"][i], own.ego_array())


def test_repeat_mode_slots_are_the_t0_tensor_and_the_true_ego(env, run1):
    """CTRL-REP-ID at the dump: the head's output on repeat equals a hand-built forward on three clones of the t0 tensor with the TRUE ego (manual(), independent code path)."""
    z = np.load(run1["out"] / "logA.npz")
    ref = manual(env, "frep", "repeat", "logA", "0000000000000001")
    assert np.array_equal(z["frep__vel"][0], ref["vel"])
    own = F.FixtureHistIndex({}).resolve("logA", "0000000000000001")
    assert np.array_equal(z["frep__ego_used"][0], own.ego_array())


def test_assemble_adds_parent_ha_s0_rows_as_fallback_and_nothing_substituted(env, run1):
    asm = run1["asm"]
    par = np.load(env["parent"], allow_pickle=True)
    rep = json.load(open(asm / "hc40fix__FALLBACK.json"))
    assert rep["n_tokens"] == 5 and rep["n_fallback"] == 1 and rep["n_ready"] == 4
    for name in ("f0", "f1", "frep", "f0s", "ha0", "ha1", "ha2"):
        z = np.load(asm / f"hc40fix__{name}.npz", allow_pickle=True)
        toks = [str(t) for t in z["token"]]
        assert toks == sorted(toks) == ALL_TOK
        fb = z["fallback"]
        assert fb.dtype == np.int8 and [t for t, f in zip(toks, fb) if f] == MISSING
        i, j = toks.index(MISSING[0]), [str(t) for t in par["token"]].index(MISSING[0])
        for k in (*D.HEAD_FIELDS, *F.SHARED):
            assert np.array_equal(z[k][i], par[k][j]), (name, k)                 # the fallback row IS HA-s0's, bit for bit
        assert np.isnan(z["slot_ctx_mean_abs"][i]).all() and np.isnan(z["ego_true"][i]).all()
        for r, t in enumerate(toks):
            if t not in MISSING:
                assert not np.isnan(z["ego_true"][r]).any()
        assert D.verify_loadable(str(asm / f"hc40fix__{name}.npz")) == 5          # the READ DRIVER's own loader opens it


def test_slot0_dump_equals_the_parent_dump_of_the_same_head(env, run1):
    """CTRL-TRK3-T0: HA-s0 on slot 0 through THIS tool equals the parent tool's dump bit for bit (same tap, same head, same cpu fp32)."""
    z = np.load(run1["asm"] / "hc40fix__ha0.npz", allow_pickle=True)
    par = np.load(env["parent"], allow_pickle=True)
    assert [str(t) for t in z["token"]] == [str(t) for t in par["token"]]
    for k in (*D.HEAD_FIELDS, *F.SHARED):
        assert np.array_equal(z[k], par[k]), k


def test_ctrl_plan_reference_perturbed_gives_rc4(env, tmp_path):
    z = dict(np.load(env["rp"]))
    z["logits"] = z["logits"].copy()
    z["logits"][0, 0, 0] = np.nextafter(z["logits"][0, 0, 0], np.float32(1e9))
    bad = tmp_path / "bad_ref.npz"
    np.savez(bad, **z)
    a = dump_args(env, tmp_path / "o", [("f0", "true")], ("--ref-props", str(bad), "--require-bit-identical"))
    assert F.main(a) == 4
    assert os.listdir(tmp_path / "o" / "failed")


def test_ctrl_det_rerun_agrees_and_a_perturbed_rerun_fails(env, run1, tmp_path):
    out = tmp_path / "det"
    a = ["dump", "--set", "fixture", "--fixture-spec", env["spec"], "--no-expect", "--device", "cpu", "--c1-sha256", C1SHA, "--out-dir", str(out), "--ready-list", env["ready"],
         "--partner-map", env["pmf"], "--first-sorted", "2", "--head", f"f0={env['heads']['f0']}@true", "--head", f"frep={env['heads']['frep']}@repeat",
         "--head", f"f0s={env['heads']['f0']}@shist"]
    assert F.main(a) == 0
    assert F.main(["assemble", "--dump-dir", str(out), "--set", "hc40fix", "--out-dir", str(tmp_path / "asm2"), "--parent-dump", env["parent"]]) == 0
    full, rerun = str(run1["asm"] / "hc40fix__f0.npz"), str(tmp_path / "asm2" / "hc40fix__f0.npz")
    r = F.det_compare(full, rerun)
    assert r["pass"] and r["n_tokens"] == 2, r                                  # only the 2 re-run tokens are compared (the parent rows are not)
    for n in ("f0", "frep", "f0s"):
        assert F.det_compare(str(run1["asm"] / f"hc40fix__{n}.npz"), str(tmp_path / "asm2" / f"hc40fix__{n}.npz"))["pass"]
    z = {k: v for k, v in np.load(rerun, allow_pickle=True).items()}
    z["vel"] = z["vel"].copy()
    z["vel"][0, 0, 0] += 1e-3                                                   # DELIBERATE REGRESSION: a drift above 1e-5 on the agents
    np.savez(tmp_path / "bad.npz", **z)
    assert not F.det_compare(full, str(tmp_path / "bad.npz"))["pass"]
    z["vel"][0, 0, 0] -= 1e-3
    z["slot_ctx_mean_abs"] = z["slot_ctx_mean_abs"].copy()
    z["slot_ctx_mean_abs"][0, 2] += 1e-3                                        # the THIRD slot's ctx digest drifts: also caught
    np.savez(tmp_path / "bad2.npz", **z)
    assert not F.det_compare(full, str(tmp_path / "bad2.npz"))["pass"]


def test_finalize_shifts_fallback_rows_to_the_same_agent_set(env, run1, tmp_path):
    src = run1["asm"] / "hc40fix__f0.npz"
    out = tmp_path / "fin.npz"
    tau0, tauF = 0.5, 0.3
    r = F.finalize_fallback(str(src), tau0, tauF, str(out))
    assert r["n_fallback_rows_shifted"] == 1
    a = D_head(src)
    b = D_head(out)
    par = np.load(env["parent"], allow_pickle=True)
    for i, t in enumerate(a.tokens):
        want = D_head_parent(env["parent"]).agents(t, tau0) if t in MISSING else None
        if t in MISSING:
            got = b.agents(t, tauF)
            assert [x["id"] for x in got] == [x["id"] for x in want]               # the identical agent set at tau_F as HA-s0 at tau_0
        else:
            assert np.array_equal(a.z["presence_logit"][i], b.z["presence_logit"][i])   # ready rows untouched
    with pytest.raises(D.Refused):
        F.finalize_fallback(str(src), 0.0, 0.5, str(out))


def D_head(p):
    import vagt_check_run as V
    return V.HeadDump(str(p))


def D_head_parent(p):
    return D_head(p)


# ------------------------------------------------------------------------------------------------ expect
def test_expect_from_registered_argv(tmp_path):
    av = ["x", "--vagt-ctx-dim", "256", "--vagt-width", "64", "--vagt-heads", "4", "--vagt-depth", "2", "--vagt-queries", "64", "--vagt-fut-steps", "8", "--vagt-seed", "0",
          "--vagt-hist-frames", "3", "--vagt-hist-mode", "repeat", "--vagt-hist-ego", "1", "--vagt-max-updates", "3894", "--vagt-ckpt-sha256", C1SHA, "--vagt-label-derange", "0"]
    (tmp_path / "argv.json").write_text(json.dumps({"argv": av}))
    td = tmp_path / "train"
    td.mkdir()
    (td / "done.json").write_text(json.dumps({"trunk_unchanged": True, "vagt_head_sha256": "cd" * 32}))
    x = F.make_expect_forecast(str(tmp_path / "argv.json"), str(td), "repeat")
    assert x["cfg"]["hist_frames"] == 3 and x["hist_mode"] == "repeat" and x["update"] == 3894 and x["meta"]["ckpt_sha256"] == C1SHA
    with pytest.raises(D.Refused, match="hist-mode"):
        F.make_expect_forecast(str(tmp_path / "argv.json"), str(td), "true")
    (td / "done.json").write_text(json.dumps({"trunk_unchanged": False, "vagt_head_sha256": "cd" * 32}))
    with pytest.raises(D.Refused, match="trunk_unchanged"):
        F.make_expect_forecast(str(tmp_path / "argv.json"), str(td), "repeat")


def test_ready_list_disagreement_with_the_loader_is_refused(env, tmp_path):
    """a token in the ready list that the history loader calls MISSING stops the dump (no silent fallback of a listed token)."""
    rl = tmp_path / "ready_bad.txt"
    rl.write_text("".join(f"{lg} {tk}" + chr(10) for lg, tk in READY + [("logA", MISSING[0])]))
    a = ["dump", "--set", "fixture", "--fixture-spec", env["spec"], "--no-expect", "--device", "cpu", "--c1-sha256", C1SHA, "--out-dir", str(tmp_path / "o"), "--ready-list", str(rl),
         "--head", f"f0={env['heads']['f0']}@true"]
    assert F.main(a) == 2


def test_dump_without_a_ctrlctx_report_is_refused_for_real_sources():
    with pytest.raises(D.Refused, match="CTRL-CTX"):
        F._ctrlctx_ok(None, {"applied": False})


def test_three_slot_dumps_feed_trk3_end_to_end(env, run1, tmp_path):
    """forecast_dump slot0/1/2 (assembled) -> trk3.build_trk3: runs, keeps the fallback row's HA-s0 bits, and the result opens in the read driver's loader."""
    import trk3 as T
    z = [{k: v for k, v in np.load(run1["asm"] / f"hc40fix__ha{s}.npz", allow_pickle=True).items()} for s in range(3)]
    out = T.build_trk3(*z, tau0=0.5)
    i = [str(t) for t in out["token"]].index(MISSING[0])
    assert out["fallback"][i] == 1 and all(np.array_equal(out[k][i], z[0][k][i]) for k in T.FIELDS)
    assert out["trk3_npts"].shape == out["presence_logit"].shape and np.isfinite(out["fut"]).all()
    p = tmp_path / "trk3.npz"
    T.save_npz_det(str(p), **out)
    assert D.verify_loadable(str(p)) == 5
