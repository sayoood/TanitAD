"""DEEPBANK kit tests (CPU, small). Evidence: SYNTHETIC stand-in world (``v8f_mini_data.make_synthetic_world``: 4 train clips, T = 90, the tiny model of
``test_v8f_dagger.py``), NOT the real union cache (the box had < 2 GiB free commit when this was written).

(a) the patched generator with the default ``--ticks`` (omitted, and spelled ``1,2``) is BYTE-identical to the unpatched generator (shard bytes and bank.json bytes);
(b) ``--ticks 1,2,3``: the tick-1 and tick-2 rows equal the default run's rows exactly, tick-3 rows exist at j = t0 + 30, and they are the T1 rollout's own executed path;
(c) a mutation that shifts tick 3's offset makes (b)'s check go RED;
(d) reachability: --ticks, argparse -> parse_ticks -> cmd_gen -> run_windows -> rollout_chunk -> Capture / TwoTickPlanner -> stored rows; and deleting one hop makes the 3-tick check go RED.

Run:  CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 python -I -m pytest -p no:cacheprovider --basetemp=<kit>/tmp_basetemp test_deepbank.py
Env ``DEEPBANK_MUTATE=1`` applies the (c) mutation to the main 3-tick fixture, to show the red run of (b).
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

KIT = Path(__file__).resolve().parent
TREE = Path("C:/Users/Admin/lever3/tree_cdb")
for p in (TREE / "stack", TREE / "taniteval", TREE / "stack" / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from tanitad.data import v8f_dagger as G  # noqa: E402
from tanitad.data import v8f_mini_data as D  # noqa: E402
from tanitad.models import v8f_mini as M  # noqa: E402
import v8f_t1_eval as T1  # noqa: E402

torch.set_num_threads(1)
PATCHED_PATH = KIT / "tree_patch" / "stack" / "scripts" / "v8f_dagger_bank.py"
ORIG_PATH = TREE / "stack" / "scripts" / "v8f_dagger_bank.py"
TINY = dict(d=32, ff=64, heads=4, n_q=2, depth_s=1, depth_t=1, depth_o=1, nb=6, kin_mode="yaw")


def load_mod(path, name, source=None):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    if source is None:
        spec.loader.exec_module(mod)
    else:                                                    # a MUTATED copy of the source, compiled under the real file name (so __file__ and REPO stay right)
        mod.__dict__["__file__"] = str(path)
        exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


BO = load_mod(ORIG_PATH, "v8f_dagger_bank_orig")
BP = load_mod(PATCHED_PATH, "v8f_dagger_bank_patched")


# ------------------------------------------------------------------------------------------------ fixtures (the shape of test_v8f_dagger.py's)
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn_deep")
    w = D.make_synthetic_world(root, n_train=4, n_eval=3, T=90, seed=3)
    return {**w, "root": Path(root)}


def tiny_model(J, hmax=10, seed=0, residual=0.05):
    cfg = M.V8FMiniConfig(**{**TINY, "hmax": hmax, "wm": "off"})
    mu, sd = M.cons_stats(J)
    torch.manual_seed(seed)
    prior = M.P10Prior.synthetic(0)
    with torch.no_grad():
        for q in prior.parameters():
            q.mul_(0.02)
    model = M.V8FMini(cfg, prior, mu, sd).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.head_o[2].weight, std=residual)
    return model, cfg


class Fx:
    pass


@pytest.fixture(scope="module")
def fx(world):
    f = Fx()
    root = world["root"]
    f.J = D.load_join(root / "join_train.npz")
    f.model, f.cfg = tiny_model(f.J)
    f.ck = root / "ck.pt"
    torch.save({"cfg": dataclasses.asdict(f.cfg), "model": f.model.state_dict(), "grid": "pool4x10"}, f.ck)
    f.av = root / "argv.json"
    json.dump({"argv": ["--arm", "M2b", "--seed", "0", "--out", "x", "--kin-mode", "yaw", "--batch", "8", "--d", "32", "--n-q", "2"]}, open(f.av, "w", encoding="utf-8"))
    f.tracks = D.load_native_tracks(root / "native_tracks.pt")
    f.store = D.ClipStore(root, "train", lru=8, kin_mode="yaw", tracks=f.tracks)
    f.wins = D.train_windows(f.store, f.J, D.select_train_clips(world["names"]["train"], 1.0))
    f.ds = D.V8FMiniWindows(f.store, f.J, f.wins, hmax=10)
    return f


def gen_args(world, fx, out, *extra):
    r = world["root"]
    return ["gen", "--ckpt", str(fx.ck), "--m2b-argv", str(fx.av), "--cache-dir", str(r), "--tracks", str(r / "native_tracks.pt"), "--join-train", str(r / "join_train.npz"),
            "--eval-grid", str(r / "eval_grid_windows.json"), "--out-dir", str(out), "--batch", "8", "--replay-frac", "0.2", "--device", "cpu", *extra]      # cpu: test_b's reference rollout runs on cpu; with "auto" a visible GPU put the generator on cuda (4e-7 m off, 2026-12-01)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_gen(mod, world, fx, out, *extra):
    assert mod.main(gen_args(world, fx, out, *extra)) == 0
    return Path(out)


def load_arrays(out):
    bank = G.DaggerBank.load(out, clip_names=fx_clip_names(out))
    return bank


def fx_clip_names(out):
    return None


def arrays_of(out):
    a, h = G.load_shard(str(Path(out) / "shard_000of001.npz"))
    return a, h


@pytest.fixture(scope="module")
def bank_orig(world, fx, tmp_path_factory):
    return run_gen(BO, world, fx, tmp_path_factory.mktemp("orig"))


@pytest.fixture(scope="module")
def bank_default(world, fx, tmp_path_factory):
    return run_gen(BP, world, fx, tmp_path_factory.mktemp("patched_default"))


@pytest.fixture(scope="module")
def bank_default_explicit(world, fx, tmp_path_factory):
    return run_gen(BP, world, fx, tmp_path_factory.mktemp("patched_t12"), "--ticks", "1,2")


def mutate_tick3_offset(mod):
    """THE MUTATION of (c): the tick-3 snapshot is taken 10 rows early (a shifted offset: j = t0 + 20 instead of t0 + 30)."""
    orig = mod.Capture.__call__

    def shifted(self, n, batch, plan, states):
        if n == 3:
            for st in states:
                st.j -= 10
            try:
                return orig(self, n, batch, plan, states)
            finally:
                for st in states:
                    st.j += 10
        return orig(self, n, batch, plan, states)
    mod.Capture.__call__ = shifted
    return lambda: setattr(mod.Capture, "__call__", orig)


@pytest.fixture(scope="module")
def bank_three(world, fx, tmp_path_factory):
    undo = mutate_tick3_offset(BP) if os.environ.get("DEEPBANK_MUTATE") == "1" else (lambda: None)
    try:
        return run_gen(BP, world, fx, tmp_path_factory.mktemp("patched_t123"), "--ticks", "1,2,3")
    finally:
        undo()


# ------------------------------------------------------------------------------------------------ (a)
def test_a_default_ticks_is_byte_identical_to_the_unpatched_generator(bank_orig, bank_default, bank_default_explicit):
    for other in (bank_default, bank_default_explicit):
        assert sha(bank_orig / "shard_000of001.npz") == sha(other / "shard_000of001.npz"), "shard bytes differ from the unpatched generator"
        assert sha(bank_orig / "bank.json") == sha(other / "bank.json"), "bank.json bytes differ from the unpatched generator"
    h = json.load(open(bank_default / "bank.json"))
    assert "ticks" not in h["common"] and "ticks" not in json.load(open(bank_default / "PROVENANCE.json")), "a default bank must not carry the new key"


# ------------------------------------------------------------------------------------------------ (b), the check factored so that (c) can show it red
FIELDS = list(G.RECORD_FIELDS)


def check_three_tick(bank_default_dir, bank_three_dir, fx):
    a2, h2 = arrays_of(bank_default_dir)
    a3, h3 = arrays_of(bank_three_dir)
    n_win = len(fx.wins)
    assert h3.get("ticks") == [1, 2, 3] and "ticks" not in h2
    assert set(np.unique(a3["tick"]).tolist()) == {1, 2, 3}
    keep = a3["tick"] < 3
    for k in FIELDS:                                            # tick-1 and tick-2 rows are EXACTLY the default run's rows (same order: chunks, window, tick)
        x, y = np.asarray(a3[k])[keep], np.asarray(a2[k])
        assert x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), f"field {k}: the tick-1/2 rows moved"
    t3 = a3["tick"] == 3
    assert int(t3.sum()) == n_win, "one tick-3 row per window, cut or not"
    assert np.array_equal(a3["j"][t3], a3["t0"][t3] + 30), "tick-3 rows are at j = t0 + 30"
    assert np.array_equal(a3["j"][keep], a3["t0"][keep] + 10 * a3["tick"][keep].astype(np.int32))
    return a3, t3


def test_b_three_ticks_keep_the_two_tick_rows_and_add_tick3_at_j_t0_plus_30(bank_default, bank_three, fx):
    a3, t3 = check_three_tick(bank_default, bank_three, fx)
    # independent of the snapshot: a plain T1 rollout (3 ticks, no hook) gives the executed path; the tick-3 own pose rows after t0 must be its last knots
    hmax = fx.cfg.hmax
    chunk = list(fx.wins[:8])                                     # EXACTLY the generator's first chunk (a batched forward is not invariant to the batch composition)
    states = T1.make_states(fx.store, fx.tracks, fx.J, chunk, "deadreckon")
    proxy = T1._OneClipStore()
    ds_own = D.V8FMiniWindows(proxy, fx.J, [], hist=fx.cfg.hist, hmax=hmax, max_age_t=fx.cfg.max_age_t, max_age_s=fx.cfg.max_age_s, window_start=fx.cfg.window_start)
    _, exe = T1.rollout(T1.model_planner(fx.model, "cpu"), states, ds_own, proxy, m=10, device="cpu", limit="causal")
    idx = np.nonzero(t3)[0]
    n_checked = 0
    for i in idx:
        t0, ci = int(a3["t0"][i]), int(a3["ci"][i])
        w = [q for q, c in enumerate(chunk) if c[1] == t0 and c[0] == ci]
        if not w:
            continue
        lg = fx.store.get(str(fx.J["clip"][ci]))["pose"]
        now = lg[t0, :3]
        c, s = math.cos(-now[2]), math.sin(-now[2])
        rows = np.arange(t0 + 30 - hmax + 1, t0 + 31)
        d = a3["pose"][i][:, :2] - now[None, :2]
        ego = np.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c], 1)
        np.testing.assert_allclose(ego, exe[w[0]][rows - t0 - 1], atol=1e-9)
        n_checked += 1
    assert n_checked >= 4, "the independent rollout check must actually cover tick-3 rows"


# ------------------------------------------------------------------------------------------------ (c)
def test_c_a_shifted_tick3_offset_makes_the_check_go_red(world, fx, bank_default, tmp_path_factory):
    undo = mutate_tick3_offset(BP)
    try:
        bad = run_gen(BP, world, fx, tmp_path_factory.mktemp("mutated_t123"), "--ticks", "1,2,3")
    finally:
        undo()
    with pytest.raises(AssertionError, match=r"j = t0 \+ 30|moved"):
        check_three_tick(bank_default, bad, fx)


# ------------------------------------------------------------------------------------------------ (d)
HOPS = [
    ("argparse declares --ticks (default 1,2)", r'add_argument\("--ticks", default="1,2"'),
    ("cmd_gen parses it", r'ticks = parse_ticks\(getattr\(a, "ticks"'),
    ("cmd_gen -> run_windows", r"log=log, kb5=kb5, ticks=ticks, resume=resume\)"),      # DEEPBANK AM2 added resume=resume to the call
    ("run_windows -> rollout_chunk kw", r"state_cls=state_cls, ticks=ticks\)"),
    ("rollout_chunk -> Capture", r"tick0_check=tick0_check, ticks=ticks\)"),
    ("rollout_chunk -> planner forwards", r"TwoTickPlanner\(planner, n_forward=max\(ticks\)\)"),
    ("Capture stores the rows", r"if n in self\.ticks:"),
    ("tick n_roll taken after the loop", r"cap\(cap\.n_roll, None, None, states\)"),
    ("header / plan / provenance record (non-default only)", r'\*\*\(\{\} if ticks_rec is None else \{"ticks": ticks_rec\}\)'),
]


def test_d_reachability_trace_file_line_at_each_hop(tmp_path):
    lines = PATCHED_PATH.read_text(encoding="utf-8").split("\n")
    out = []
    for name, rx in HOPS:
        hit = [i + 1 for i, ln in enumerate(lines) if re.search(rx, ln)]
        assert hit, f"hop missing: {name}"
        out.append(f"{PATCHED_PATH.name}:{hit[0]}  {name}  (matches at lines {hit})")
    (KIT / "REACH_TRACE.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def test_d_deleting_the_run_windows_hop_makes_the_three_tick_check_go_red(world, fx, bank_default, tmp_path_factory):
    """MUTATE, do not inspect: with ``ticks=ticks`` removed from cmd_gen's call, the flag is parsed and recorded but never reaches the rollout, so no tick-3 row exists."""
    src = PATCHED_PATH.read_text(encoding="utf-8")
    old = "log=log, kb5=kb5, ticks=ticks, resume=resume)"
    assert src.count(old) == 1
    bm = load_mod(PATCHED_PATH, "v8f_dagger_bank_cut_hop", source=src.replace(old, "log=log, kb5=kb5, resume=resume)"))
    bad = run_gen(bm, world, fx, tmp_path_factory.mktemp("cut_hop"), "--ticks", "1,2,3")
    a, _ = arrays_of(bad)
    assert 3 not in set(np.unique(a["tick"]).tolist()), "the cut hop must silently drop tick 3 (this is the failure the trace guards)"
    with pytest.raises(AssertionError):
        check_three_tick(bank_default, bad, fx)


def test_d_bad_ticks_are_refused():
    for bad in ("0,1", "1,4", "", "a"):
        with pytest.raises(SystemExit):
            BP.parse_ticks(bad)
    assert BP.parse_ticks("3,1,2,2") == (1, 2, 3) and BP.parse_ticks("1,2") == tuple(G.TICKS)
