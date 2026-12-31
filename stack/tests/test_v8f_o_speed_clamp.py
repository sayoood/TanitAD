"""H-V8F-PROOF-292 training card: ``--o-speed-feat-clamp X`` -- the bound on the ego speed in O's ego-conditioning features, at training AND inference, built INSIDE the model.

The a196 card (inference-only hook, ``v8f_t1_eval_ovr.py`` ``_ego_clamped``) cut highway ADE6 by bounding the speed O reads at 19.4 m/s; its committed next step is the same bound during training.
THIS file proves the lever is REACHABLE from the real caller, hop by hop:

  argv --o-speed-feat-clamp -> make_config -> cfg -> the BUILT model (V8FMini.run_o: ONE line) -> declared_vs_built (bad_ospeed, FLAG_CHECKS) -> o_speed_clamp_probe (G-LIVE)
  -> the training forward (model.loss) -> the checkpoint's cfg (M.ckpt_cfg) -> the evaluators' ``V8FMiniConfig(**ck["cfg"])`` -> v8f_t1_eval.py's built model (the tool itself is unchanged: four scripts pin its sha256).

  1. OFF == TIP: a frozen snapshot of the base tip's model module (sha256 pinned) and the new one, same seed: state dict, built_levers, loss terms, gradients, forward_infer -- bit for bit.
  2. ON: rows with ego speed <= X are bit-identical, faster rows change (inference AND the training forward); S, T and P10's prior are untouched on every row; the features equal the a196 hook's arithmetic.
  3. The checkpoint round-trip keeps X (and a flag-off checkpoint keeps the tip's cfg key set); ``--init-ckpt`` of a bounded checkpoint into an unbounded argv is refused.
  4. The evaluator (v8f_t1_eval.py, unchanged) builds the bound from the checkpoint's cfg; the cfg is the record.
  5. The gate: a declared bound the built model lacks is REFUSED (G-DVB), a bound that does not reach O is REFUSED (G-LIVE), both through ``main``; the deleted-line mutation goes RED.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "stack", REPO / "taniteval", REPO / "stack" / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from tanitad.data import v8f_mini_data as D  # noqa: E402
from tanitad.models import v8f_mini as M  # noqa: E402
import v8f_mini_train as TR  # noqa: E402
import v8f_t1_eval as T1  # noqa: E402

torch.set_num_threads(1)
TINY = dict(d=32, ff=64, heads=4, n_q=2, depth_s=1, depth_t=1, depth_o=1, nb=6)
SNAP = Path(__file__).with_name("v8f_mini_tip_snapshot_ospeed.txt")
SNAP_SHA = "5fd4baea4d08a5400fc73cfd283c546d0bef528e71459f9845e6442244fc4d57"      # sha256 of the base tip's (171293b4) stack/tanitad/models/v8f_mini.py (git blob 6666ef94)
MODEL_P = REPO / "stack" / "tanitad" / "models" / "v8f_mini.py"
CLAMP_LINE_MARK = "H-V8F-PROOF-292: ONE line"
RUN = ["--synthetic", "--batch", "16", "--d", "32", "--n-q", "2", "--log-every", "1", "--warmup", "2", "--ckpt-every", "100", "--threads", "1", "--kin-mode", "yaw", "--seed", "5", "--arm", "M2b"]


# ------------------------------------------------------------------------------------------------ fixtures / helpers
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("ospworld")
    w = D.make_synthetic_world(root, n_train=6, n_eval=2, T=60, seed=0)
    return {"root": root, **w}


def make_batch(world, n=16, seed=0, hmax=10):
    J = D.load_join(Path(world["root"]) / "join_train.npz")
    store = D.ClipStore(world["root"], "train", lru=8)
    wins = D.train_windows(store, J, world["names"]["train"])
    ds = D.V8FMiniWindows(store, J, wins, hmax=hmax)
    idx = np.random.default_rng(seed).choice(len(wins), n, replace=False)
    return D.collate([ds.item(wins[i][0], wins[i][1], 1, 3) for i in idx]), J


def build(J, mod=M, seed=0, wake=True, **kw):
    cfg = mod.V8FMiniConfig(**{**TINY, **kw})
    mu, sd = M.cons_stats(J)
    torch.manual_seed(seed)
    m = mod.V8FMini(cfg, mod.P10Prior.synthetic(0), mu, sd)
    if wake:                                                   # the residual head is zero-init: wake it so a change at O's input can be seen at its output
        with torch.no_grad():
            w = m.head_o[2].weight
            w.copy_(torch.randn(w.shape, generator=torch.Generator().manual_seed(11)) * 0.05)
    return m


def tip_module():
    name = "v8f_mini_tip_snapshot_ospeed"
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    mod.__file__ = str(SNAP)
    sys.modules[name] = mod                                   # dataclasses resolves string annotations through sys.modules
    exec(compile(SNAP.read_text(encoding="utf-8"), str(SNAP), "exec"), mod.__dict__)
    return mod


def mutant_module():
    """The model module with the ONE clamp line deleted (the mutation the reach test must catch)."""
    name = "v8f_mini_mut_ospeed_line"
    if name in sys.modules:
        return sys.modules[name]
    src = MODEL_P.read_text(encoding="utf-8").splitlines(keepends=True)
    hits = [i for i, ln in enumerate(src) if CLAMP_LINE_MARK in ln]
    assert len(hits) == 1, f"the clamp line must be exactly one line of {MODEL_P.name}: {hits}"
    del src[hits[0]]
    mod = types.ModuleType(name)
    mod.__file__ = str(MODEL_P)
    sys.modules[name] = mod
    exec(compile("".join(src), str(MODEL_P), "exec"), mod.__dict__)
    return mod


def run_loss(m, b, seed=3):
    torch.manual_seed(seed)
    return m.loss(b, p_gt=0.5, gen=torch.Generator().manual_seed(seed))


def speeds(b):
    return b["p10f"][:, -1, 0].double()


def rows_moved(a, b):
    return (a != b).reshape(a.shape[0], -1).any(1)


def infer(m, b):
    m.eval()
    with torch.no_grad():
        return m.forward_infer(b)


def reach(mod, world, X=None):
    """Bounded vs unbounded model (same weights): which rows of O's plan moved, and the S/T/prior outputs of both. X = the batch's median speed unless given."""
    b, J = make_batch(world)
    v = speeds(b)
    X = float(v.median()) if X is None else X
    free = build(J, mod)
    bnd = build(J, mod, o_speed_feat_clamp=X)
    bnd.load_state_dict(free.state_dict())
    of, ob = infer(free, b), infer(bnd, b)
    return types.SimpleNamespace(b=b, J=J, v=v, X=X, of=of, ob=ob, over=v > X, moved=rows_moved(ob["traj60"], of["traj60"]), free=free, bnd=bnd)


def args(extra=()):
    return TR.build_parser().parse_args(["--out", "x", "--d", "32", "--n-q", "2", *extra])


def built(a, J, **over):
    cfg = TR.make_config(a)
    keep = {k: v for k, v in TINY.items() if k not in ("nb", "n_q", "d", "ff")}
    cfg = M.V8FMiniConfig(**{**cfg.__dict__, **keep, "d": 32, "ff": 64, **over})
    mu, sd = M.cons_stats(J)
    model = M.V8FMini(cfg, M.P10Prior.synthetic(0), mu, sd)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    info = {"n_clips": 6, "n_clips_expected": 6, "batch": a.batch, "md5_overridden": True, "kin_mode": a.kin_mode, "p10_units": None}
    return cfg, model, opt, info


def _js(out, name):
    return json.loads((Path(out) / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ 1. off == the tip
def test_the_snapshot_is_the_tip_module():
    assert hashlib.sha256(SNAP.read_bytes()).hexdigest() == SNAP_SHA


@pytest.mark.parametrize("wm", ["off", "b"])
def test_off_is_the_tip_bit_for_bit(world, wm):
    hmax = 16 if wm != "off" else 10
    b, J = make_batch(world, hmax=hmax)
    T0 = tip_module()
    tip, new = build(J, T0, wm=wm, hmax=hmax), build(J, M, wm=wm, hmax=hmax)
    assert new.cfg.o_speed_feat_clamp is None and not hasattr(tip.cfg, "o_speed_feat_clamp")
    sa, sb = tip.state_dict(), new.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa), "state dict"
    assert tip.built_levers() == new.built_levers(), "built_levers: an off model keeps the tip's key set"
    oa, ob = run_loss(tip, b), run_loss(new, b)
    assert list(oa["terms"]) == list(ob["terms"]) and all(torch.equal(oa["terms"][k], ob["terms"][k]) for k in oa["terms"]), "the loss terms"
    oa["terms"]["total"].backward()
    ob["terms"]["total"].backward()
    ga, gb = dict(tip.named_parameters()), dict(new.named_parameters())
    assert all((ga[k].grad is None and gb[k].grad is None) or torch.equal(ga[k].grad, gb[k].grad) for k in ga), "the gradients"
    ia, ib = infer(tip, b), infer(new, b)
    assert set(ia) == set(ib) and all(torch.equal(ia[k], ib[k]) for k in ia if torch.is_tensor(ia[k])), "forward_infer, every tensor output"


# ------------------------------------------------------------------------------------------------ 2. on: the rows it names, and no other
def test_clamp_feats_is_the_a196_arithmetic_on_a_hand_case():
    f = torch.tensor([[25.0, 0.5, 0.01], [10.0, -1.0, 0.02], [19.4, 0.3, -0.01]], dtype=torch.float32)
    f8 = torch.tensor(np.stack([np.r_[v, a, k, v * v, v * a, v * k, v * v * k, a * k] for v, a, k in f.double().numpy()]), dtype=torch.float32)
    g = M.clamp_speed_feats(f8, 19.4)
    v = float(np.float64(19.4))                                     # min(25, 19.4), in float64 as the a196 hook computes it
    a, k = float(f8[0, 1].double()), float(f8[0, 2].double())        # the input's own (float32) a and k
    want0 = torch.tensor([v, a, k, v * v, v * a, v * k, v * v * k, 0.0], dtype=torch.float64).float()
    want0[7] = f8[0, 7]                                              # a*k: the input's own value
    assert torch.equal(g[0], want0) and float(g[0, 0]) == float(torch.tensor(19.4))
    assert torch.equal(g[1], f8[1]) and torch.equal(g[2], f8[2]), "rows at or below the bound (19.4 itself included) are the input, bit for bit"


def test_on_rows_at_or_below_X_are_bit_identical_and_faster_rows_change(world):
    r = reach(M, world)
    assert 0 < int(r.over.sum()) < r.v.shape[0], "the batch straddles the bound"
    assert torch.equal(r.moved, r.over), f"moved rows {r.moved.tolist()} != rows above X {r.over.tolist()}"
    for k in ("p10", "ckpt", "cons_pred", "goal_logits", "lat_logits", "lon_logits", "code"):          # P10's prior, S and T: never bounded
        assert torch.equal(r.of[k], r.ob[k]), k


def test_the_training_forward_is_bounded_too(world):
    r = reach(M, world)
    torch.manual_seed(7)
    lf = r.free.forward(r.b, p_gt=0.5, gen=torch.Generator().manual_seed(7))
    torch.manual_seed(7)
    lb = r.bnd.forward(r.b, p_gt=0.5, gen=torch.Generator().manual_seed(7))
    assert torch.equal(rows_moved(lb["traj60"], lf["traj60"]), r.over) and torch.equal(lb["p10"], lf["p10"])
    tf, tb = run_loss(r.free, r.b)["terms"], run_loss(r.bnd, r.b)["terms"]
    assert float(tb["total"].detach()) != float(tf["total"].detach()), "the bound reaches the loss the trainer backpropagates"


def test_a_bound_above_every_row_is_the_unbounded_model_exactly(world):
    b, _ = make_batch(world)
    r = reach(M, world, X=float(speeds(b).max()) + 1.0)
    assert not r.moved.any() and all(torch.equal(r.of[k], r.ob[k]) for k in r.of if torch.is_tensor(r.of[k]))


def test_mutation_the_clamp_line_deleted_goes_red(world):
    r = reach(mutant_module(), world)
    assert int(r.over.sum()) > 0
    assert not torch.equal(r.moved, r.over) and not r.moved.any(), "with the line deleted no row moves: the reach test above would be RED"


def test_config_refuses_a_bad_bound():
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, "19.4"):
        with pytest.raises(ValueError, match="o_speed_feat_clamp"):
            M.V8FMiniConfig(**TINY, o_speed_feat_clamp=bad)
    assert M.V8FMiniConfig(**TINY, o_speed_feat_clamp=19.4).o_speed_feat_clamp == 19.4


# ------------------------------------------------------------------------------------------------ 3. the checkpoint
def test_ckpt_cfg_records_the_field_only_when_set_and_rebuilds_the_config():
    off, on = M.V8FMiniConfig(**TINY), M.V8FMiniConfig(**TINY, o_speed_feat_clamp=19.4)
    assert set(M.ckpt_cfg(off)) == set(off.__dict__) - set(M.OSPEED_CFG_FIELDS)
    assert set(tip_module().V8FMiniConfig().__dict__) == set(M.ckpt_cfg(M.V8FMiniConfig())), "a flag-off checkpoint keeps the tip's cfg key set"
    assert M.ckpt_cfg(on)["o_speed_feat_clamp"] == 19.4
    assert M.V8FMiniConfig(**M.ckpt_cfg(on)) == on and M.V8FMiniConfig(**M.ckpt_cfg(off)) == off


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("osptrain")
    off, on = root / "off", root / "on"
    assert TR.main(["--out", str(off), *RUN, "--steps", "2"]) == 0
    assert TR.main(["--out", str(on), *RUN, "--steps", "2", "--o-speed-feat-clamp", "3.0"]) == 0
    return types.SimpleNamespace(root=root, off=off, on=on)


def test_the_checkpoint_round_trip_keeps_the_bound_and_rebuilds_the_identical_model(trained, world):
    ck = torch.load(trained.on / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert ck["cfg"]["o_speed_feat_clamp"] == 3.0 and ck["o_speed_clamp_totals"]["rows"] == 32
    cfg = M.V8FMiniConfig(**ck["cfg"])                                                     # G-EVAL: the evaluators build V8FMiniConfig(**ck["cfg"])
    model = M.V8FMini(cfg, M.P10Prior.synthetic(5), ck["cons_mu"], ck["cons_sd"])
    model.load_state_dict(ck["model"], strict=True)
    assert model.cfg.o_speed_feat_clamp == 3.0 and model.built_levers()["o_speed_feat_clamp"] == 3.0
    sc, sm = _js(trained.on, "selfcheck.json"), _js(trained.on, "summary.json")
    p = sc["o_speed_clamp_probe"]
    assert p["pass"] and p["forced_rows_moved"] == p["forced_rows_over"] > 0 and p["forced_rows_under_moved"] == 0 and p["control_max_abs_diff"] == 0.0 and p["prior_max_abs_diff_forced"] == 0.0
    assert sc["levers"]["o_speed_feat_clamp"] == 3.0 and sm["levers"]["o_speed_feat_clamp"] == 3.0
    assert sm["o_speed_feat_clamp"] == 3.0 and sm["o_speed_clamp_rows"] == 32 and 0 <= sm["o_speed_clamp_over"] <= 32
    assert "--o-speed-feat-clamp" in _js(trained.on, "argv.json")["argv"]


def test_flag_off_records_keep_their_key_sets(trained):
    ck = torch.load(trained.off / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert "o_speed_feat_clamp" not in ck["cfg"] and "o_speed_clamp_totals" not in ck
    assert set(ck["cfg"]) == set(tip_module().V8FMiniConfig().__dict__) - {"wm_strides"} | ({"wm_strides"} & set(ck["cfg"]))
    sc, sm = _js(trained.off, "selfcheck.json"), _js(trained.off, "summary.json")
    assert "o_speed_clamp_probe" not in sc and "o_speed_feat_clamp" not in sc["levers"]
    assert not {k for k in sm if k.startswith("o_speed")} and "o_speed_feat_clamp" not in sm["levers"]


def test_init_ckpt_bounded_into_unbounded_is_refused_and_the_reverse_is_allowed(trained, tmp_path):
    with pytest.raises(SystemExit) as e:
        TR.main(["--out", str(tmp_path / "x"), *RUN, "--steps", "1", "--init-ckpt", str(trained.on / "ckpt_last.pt")])
    assert "ZZDVB-REFUSEDZZ" in str(e.value) and "o_speed_feat_clamp" in str(e.value), str(e.value)[:600]
    assert TR.main(["--out", str(tmp_path / "y"), *RUN, "--steps", "1", "--o-speed-feat-clamp", "3.0", "--init-ckpt", str(trained.off / "ckpt_last.pt")]) == 0
    assert TR.main(["--out", str(tmp_path / "z"), *RUN, "--steps", "1", "--o-speed-feat-clamp", "3.0", "--init-ckpt", str(trained.on / "ckpt_last.pt")]) == 0
    assert "o_speed_feat_clamp" in TR.INIT_CKPT_MATCH


# ------------------------------------------------------------------------------------------------ 4. the evaluator builds the bound from the checkpoint's cfg
@pytest.fixture(scope="module")
def evworld(tmp_path_factory):
    root = tmp_path_factory.mktemp("osp_t1")
    w = D.make_synthetic_world(root, n_train=2, n_eval=3, T=80, seed=3)
    return {"root": root, **w}


def test_the_evaluator_builds_the_bound_from_the_checkpoint(evworld, tmp_path, monkeypatch):
    root = Path(evworld["root"])
    J = D.load_join(root / "join_eval.npz")
    torch.manual_seed(0)
    prior = M.P10Prior.synthetic(0)
    with torch.no_grad():
        for q in prior.parameters():
            q.mul_(0.02)
    built_cfgs = []
    Orig = M.V8FMini                                          # the test builds its checkpoints with the class itself; only the evaluator's builds are recorded

    class Rec(Orig):
        def __init__(self, cfg, *a, **k):
            built_cfgs.append(cfg)
            super().__init__(cfg, *a, **k)

    monkeypatch.setattr(T1.M, "V8FMini", Rec)
    heads, out = {}, tmp_path / "out"

    def ev(tag, X):
        cfg = M.V8FMiniConfig(**TINY, kin_mode="yaw", o_speed_feat_clamp=X)
        mu, sd = M.cons_stats(J)
        torch.manual_seed(0)
        model = Orig(cfg, prior, mu, sd)
        with torch.no_grad():
            torch.nn.init.normal_(model.head_o[2].weight, std=0.02, generator=torch.Generator().manual_seed(1))
        torch.save({"cfg": M.ckpt_cfg(cfg), "model": model.state_dict(), "grid": "pool4x10"}, tmp_path / f"{tag}.pt")
        rc = T1.main(["run", "--ckpt", str(tmp_path / f"{tag}.pt"), "--tag", tag, "--tracks", str(root / "native_tracks.pt"),
                      "--eval-cache", str(root), "--eval-grid", str(root / "eval_grid_windows.json"), "--eval-join", str(root / "join_eval.npz"),
                      "--out-dir", str(out), "--replan-steps", "5", "--batch", "6", "--max-windows", "12", "--n-boot", "20"])
        assert rc == 0
        heads[tag] = json.load(open(out / f"t1v8f_{tag}.json", encoding="utf-8"))

    def arr(tag, key):
        return np.concatenate([np.load(out / f"dump_{tag}" / e)[key] for e in sorted(p.name for p in (out / f"dump_{tag}").glob("ep*.npz"))])

    ev("free", None)
    v0 = arr("free", "v0")                                    # the logged ego speed at t0 of each window (the evaluator's own column)
    X = float(np.median(v0))                                  # a bound the eval windows straddle
    ev("bnd", X)
    assert [c.o_speed_feat_clamp for c in built_cfgs] == [None, X], "the evaluator built exactly the checkpoint's bound"
    assert "o_speed_feat_clamp" not in heads["free"]["t1v8f"] and "o_speed_feat_clamp" not in heads["bnd"]["t1v8f"], "the pinned tool's header is unchanged"
    assert 0 < int((v0 > X).sum()) < len(v0), "the eval windows straddle the bound"
    moved = np.abs(arr("bnd", "ol") - arr("free", "ol")).reshape(len(v0), -1).max(1) > 0
    assert np.array_equal(moved, v0 > X), f"open-loop tick-0 plans: exactly the windows above the bound moved ({moved.tolist()} vs {(v0 > X).tolist()})"
    cl = {t: arr(t, "cl") for t in ("free", "bnd")}
    assert not np.array_equal(cl["free"], cl["bnd"]), "the bound changes the closed-loop plans"


# ------------------------------------------------------------------------------------------------ 5. the launch gate
def test_every_flag_has_an_entry():
    assert TR.FLAG_CHECKS["o_speed_feat_clamp"] == "lever:o_speed_feat_clamp"
    dests = {act.dest for act in TR.build_parser()._actions if act.dest != "help"}
    assert "o_speed_feat_clamp" in dests and dests == set(TR.FLAG_CHECKS)
    assert args([]).o_speed_feat_clamp is None


def test_the_gate_refuses_a_bound_declared_and_not_built_and_built_and_not_declared(world):
    _, J = make_batch(world)
    a = args(["--o-speed-feat-clamp", "19.4"])
    cfg, model, opt, info = built(a, J)
    assert TR.declared_vs_built(a, cfg, model, opt, info) == [] and model.cfg.o_speed_feat_clamp == 19.4
    cfg, model, opt, info = built(a, J, o_speed_feat_clamp=None)                            # declared, not built: the deliberate-regression arm
    assert any("lever o_speed_feat_clamp: declared 19.4 but built None" in m for m in TR.declared_vs_built(a, cfg, model, opt, info))
    cfg, model, opt, info = built(a, J, o_speed_feat_clamp=25.0)                            # built at another value
    assert any("declared 19.4 but built 25.0" in m for m in TR.declared_vs_built(a, cfg, model, opt, info))
    a0 = args([])
    cfg, model, opt, info = built(a0, J, o_speed_feat_clamp=19.4)                           # built, not declared
    assert any("declared None but built 19.4" in m for m in TR.declared_vs_built(a0, cfg, model, opt, info))
    cfg, model, opt, info = built(a0, J)
    assert TR.declared_vs_built(a0, cfg, model, opt, info) == []                           # the default argv still passes
    with pytest.raises(ValueError, match="o_speed_feat_clamp"):
        TR.make_config(args(["--o-speed-feat-clamp", "0"]))


def test_the_launch_refuses_a_bound_the_built_model_lacks_through_main(tmp_path, monkeypatch):
    real = TR.make_config

    def drops(a):                                             # the argv declares the bound; the build forgets it
        return dataclasses.replace(real(a), o_speed_feat_clamp=None)

    monkeypatch.setattr(TR, "make_config", drops)
    with pytest.raises(SystemExit) as e:
        TR.main(["--out", str(tmp_path / "r1"), *RUN, "--steps", "1", "--o-speed-feat-clamp", "3.0"])
    assert "ZZDVB-REFUSEDZZ" in str(e.value) and "lever o_speed_feat_clamp: declared 3.0 but built None" in str(e.value), str(e.value)[:600]


def test_the_launch_refuses_a_bound_that_does_not_reach_O_through_main(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "clamp_speed_feats", lambda f8, vmax: f8)                       # built and recorded, but the clamp does nothing
    with pytest.raises(SystemExit) as e:
        TR.main(["--out", str(tmp_path / "r2"), *RUN, "--steps", "1", "--o-speed-feat-clamp", "3.0"])
    assert "ZZDVB-REFUSEDZZ o-speed-clamp" in str(e.value) and "does not reach O's plan" in str(e.value), str(e.value)[:600]


def test_the_probe_reads_off_as_off_and_passes_on_the_built_model(world):
    b, J = make_batch(world)
    assert TR.o_speed_clamp_probe(build(J, wake=False), b, M.V8FMiniConfig(**TINY))["o_speed_feat_clamp"] is None
    m = build(J, wake=False, o_speed_feat_clamp=float(speeds(b).median()))
    sd0 = copy.deepcopy(m.state_dict())
    r = TR.o_speed_clamp_probe(m, b, m.cfg)
    assert r["pass"] and r["forced_rows_moved"] == r["forced_rows_over"] > 0 and r["declared_rows_under_moved"] == 0
    assert all(torch.equal(sd0[k], v) for k, v in m.state_dict().items()), "the probe works on a COPY (O's head is woken on the copy only)"
