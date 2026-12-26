"""R10-RL WP1: the stage-0 probe runner.  CPU, tiny refcv8-type model, the SYNTHETIC labeller (a control: the real runner forbids it).

The model/scene source is injected through the runner's test seam (`--source-factory`); everything else is the real `main`.
REACHABILITY (the class of the four 2026-09-10/11 defects): the probe's `main` must really call the binding; the test proves it by
spying the binding's functions AND by running the same test on a copy of the probe source with the call deleted -- that must go RED.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

import _refcv8_rig as R
from tanitad.rl import ddv2_refcv10 as V

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "r10rl_probe.py"
_CACHE: dict = {}


def _rig():
    if "m" not in _CACHE:
        T = R.trainer()
        cfg, m = R.build(T, True, n_alloc=8)
        dec = m.core.decoder
        g = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for p in dec.r8_mod.parameters():
                p.add_(0.05)
            for h in dec.cascade.control_heads:
                h.weight.copy_(torch.randn(h.weight.shape, generator=g) * 0.02)
        m.eval()
        _CACHE.update(m=m, cfg=cfg)
    return _CACHE["cfg"], _CACHE["m"]


class TinySource:
    """Stands in for `BridgeSource`: same attributes (`tokens`, `decoder`) and `forward(tok) -> (out, rec, res)`."""

    def __init__(self, a):
        self.cfg, self.m = _rig()
        self.decoder = self.m.core.decoder
        n = int(a.limit) if a.limit else 5
        self.tokens = [f"tok{i:03d}" for i in range(n)]

    def forward(self, tok):
        bt = R.batch(self.cfg, b=1, seed=int(tok[3:]) + 1)
        with V.capture_sampler_inputs(self.decoder) as recs:
            out = R.forward(self.cfg, self.m, bt, seed=int(tok[3:]) + 2)
        return out, recs[0], {"traj_f32": out["traj"][0].detach().numpy()}


def make_source(a):
    return TinySource(a)


def _argv(out, *extra, limit=3):
    return ["--out", str(out), "--source-factory", "test_r10rl_probe:make_source", "--label-backend", "synthetic", "--label-workers", "2",
            "--limit", str(limit), "--parity-n", "2", "--part-every", "2", *extra]


def _load_probe(src_text=None):
    spec = importlib.util.spec_from_file_location("r10rl_probe_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    if src_text is not None:
        code = compile(src_text, str(SCRIPT), "exec")
        sys.modules["r10rl_probe_under_test"] = mod
        exec(code, mod.__dict__)
    else:
        sys.modules["r10rl_probe_under_test"] = mod
        spec.loader.exec_module(mod)
    return mod


def _rows(out):
    import glob
    parts = sorted(glob.glob(os.path.join(str(out), "part_*.npz")))
    cols: dict = {}
    for p in parts:
        z = np.load(p, allow_pickle=False)
        for k in z.files:
            cols.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in cols.items()}


class Spy:
    """Counts the binding's calls made through the probe module's `V`."""

    def __init__(self, mod):
        self.n = {"run_chain": 0, "parity_report": 0, "capture": 0}
        v = mod.V
        self._o = (v.run_chain, v.parity_report, v.capture_sampler_inputs)
        self.mod = mod

    def __enter__(self):
        v, o = self.mod.V, self._o

        def rc(*a, **k):
            self.n["run_chain"] += 1
            return o[0](*a, **k)

        def pr(*a, **k):
            self.n["parity_report"] += 1
            return o[1](*a, **k)

        def cap(*a, **k):
            self.n["capture"] += 1
            return o[2](*a, **k)
        v.run_chain, v.parity_report, v.capture_sampler_inputs = rc, pr, cap
        return self

    def __exit__(self, *e):
        v = self.mod.V
        v.run_chain, v.parity_report, v.capture_sampler_inputs = self._o


def _assert_reaches(mod, out):
    """The reachability claim as ONE function so the mutated copy can be required to fail it."""
    with Spy(mod) as spy:
        rc = mod.main(_argv(out))
    assert rc == 0
    assert spy.n["capture"] >= 3 and spy.n["parity_report"] >= 1 and spy.n["run_chain"] >= 3 * 3, spy.n    # 3 tokens x 3 doses
    rows = _rows(out)
    assert rows["lab_chain"].shape == (3, 3, 96, 5)


# --------------------------------------------------------------------------- #
def test_plan_layout_and_chain_columns():
    mod = _load_probe()
    lay = mod.plan_layout(True, 3)
    assert lay["moves"] == (0, 9) and lay["cand"] == (9, 29) and lay["human"] == (29, 30) and lay["dose0"] == (30, 126)
    assert lay["dose2"] == (222, 318) and lay["n"] == 318
    assert mod.plan_layout(False, 3)["n"] == 9
    cols = mod.chain_cols(np.arange(20), 7)
    assert cols.shape == (96,) and cols[:4].tolist() == [0, 0, 0, 0] and cols[76:80].tolist() == [19] * 4 and cols[80:].tolist() == [7] * 16


def test_refuses_without_the_go_file_and_creates_nothing(tmp_path):
    mod = _load_probe()
    out = tmp_path / "o"
    assert mod.main(["--out", str(out), "--label-backend", "pdm"]) == 10
    assert not out.exists()
    empty = tmp_path / "go.txt"
    empty.write_text("")
    assert mod.main(["--out", str(out), "--go-file", str(empty)]) == 10
    assert not mod.read_go(str(empty)) and not mod.read_go("")


def test_no_script_of_the_kit_writes_a_go_file():
    for f in ("r10rl_probe.py", "r10rl_probe_read.py", "r10rl_hold.py"):
        p = SCRIPT.parent / f
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        assert "open(a.go_file" not in txt and "GO_R10RL" not in txt and "go_file, \"w\"" not in txt
    assert "os.path.getsize(path) > 0" in SCRIPT.read_text(encoding="utf-8")        # it only TESTS the file


def test_synthetic_labels_are_refused_without_the_test_seam(tmp_path):
    mod = _load_probe()
    assert mod.main(["--out", str(tmp_path / "o"), "--label-backend", "synthetic", "--go-file", __file__]) == 9


def test_pool_mode_refuses_chains():
    mod = _load_probe()
    assert mod.main(["--out", "x", "--mode", "pool", "--chains", "on"]) == 9


def test_dry_run_prints_the_plan_and_writes_nothing(tmp_path, capsys):
    mod = _load_probe()
    assert mod.main(["--out", str(tmp_path / "o"), "--dry"]) == 0
    assert "plans_per_token=318" in capsys.readouterr().out and not (tmp_path / "o").exists()


def test_end_to_end_tiny_writes_the_raw_material_and_parity_passes(tmp_path):
    mod = _load_probe()
    assert mod.main(_argv(tmp_path / "o")) == 0
    rows = _rows(tmp_path / "o")
    assert rows["token"].tolist() == ["tok000", "tok001", "tok002"]
    assert rows["lab_chain"].shape == (3, 3, 96, 5) and rows["lab_moves"].shape == (3, 9, 5) and rows["lab_cand"].shape == (3, 20, 5)
    assert rows["cand_idx"].shape == (3, 20) and rows["feat_gaps"].shape == (3, 4) and rows["feat_plan"].shape == (3, 16)
    assert rows["feat_q"].shape[0] == 3 and rows["feat_q"].shape[1] > 1
    assert rows["parity_checked"].tolist() == [True, True, False] and rows["parity_ok"].all()
    assert not rows["human_present"].any()
    assert (rows["lab_chain"] >= 0).all() and (rows["lab_chain"] <= 1).all()
    pj = [json.loads(x) for x in open(tmp_path / "o" / "parity_R8_LEGAL.jsonl", encoding="utf-8")]
    assert len(pj) == 2 and all(r["ok"] for r in pj)
    meta = json.load(open(tmp_path / "o" / "meta_R8_LEGAL.json", encoding="utf-8"))
    assert meta["plans_per_token"] == 318 and meta["g"] == 4
    assert (rows["subset_zero_max_abs"][:2] >= 0).all() and (rows["subset_zero_max_abs"][:2] < 1e-4).all() and rows["subset_zero_max_abs"][2] == -1.0
    assert (rows["chain_end_shift_m"] > 0).all() and rows["chain_end_shift_m"][0, 2] > rows["chain_end_shift_m"][0, 0]   # bigger dose, bigger shift


def test_a_parity_failure_aborts_the_run_and_writes_no_part(tmp_path, monkeypatch):
    """P0 is not a reading: one differing bit (here the H3 regression `drop_phi`) must stop the probe before anything is banked."""
    mod = _load_probe()
    monkeypatch.setenv(V.MUTATE_ENV, "drop_phi")
    with pytest.raises(SystemExit) as ei:
        mod.main(_argv(tmp_path / "o"))
    assert "ZZR10RL_PARITY_FAIL" in str(ei.value)
    import glob
    assert not glob.glob(os.path.join(str(tmp_path / "o"), "part_*.npz"))


def test_resume_skips_done_tokens_and_does_not_duplicate(tmp_path):
    mod = _load_probe()
    out = tmp_path / "o"
    assert mod.main(_argv(out, limit=2)) == 0
    assert mod.main(_argv(out, limit=4)) == 0
    rows = _rows(out)
    assert rows["token"].tolist() == ["tok000", "tok001", "tok002", "tok003"]
    n_parts = len(list(out.glob("part_*.npz")))
    assert mod.main(_argv(out, limit=4)) == 0
    assert len(list(out.glob("part_*.npz"))) == n_parts


def test_pool_mode_dumps_features_and_move_labels_only(tmp_path):
    mod = _load_probe()
    assert mod.main(_argv(tmp_path / "x", "--mode", "pool", "--chains", "off")) == 12 and not (tmp_path / "x").exists()      # no hold list: refused
    hold = tmp_path / "hold.txt"
    hold.write_text("a-held-out-log\n")
    assert mod.main(_argv(tmp_path / "o", "--mode", "pool", "--chains", "off", "--hold-file", str(hold))) == 0
    rows = _rows(tmp_path / "o")
    assert "lab_chain" not in rows and rows["lab_moves"].shape == (3, 9, 5)


def test_pool_mode_skips_the_hold_logs_and_pdm_refuses_a_missing_token(tmp_path):
    mod = _load_probe()
    root = tmp_path / "mc"
    for tok, log in (("tok000", "logA"), ("tok001", "logB"), ("tok002", "logA")):
        d = root / log / "stype" / tok
        d.mkdir(parents=True)
        (d / "metric_cache.pkl").write_bytes(b"x")
    hold = tmp_path / "hold.txt"
    hold.write_text("logA\n")
    assert mod.main(_argv(tmp_path / "o", "--mode", "pool", "--chains", "off", "--metric-cache", str(root), "--hold-file", str(hold))) == 0
    assert _rows(tmp_path / "o")["token"].tolist() == ["tok001"]
    idx = mod.index_metric_cache(str(root))
    assert idx["tok001"][0] == "logB" and set(idx) == {"tok000", "tok001", "tok002"}
    rc = mod.main(["--out", str(tmp_path / "o2"), "--source-factory", "test_r10rl_probe:make_source", "--label-backend", "pdm",
                   "--metric-cache", str(root), "--limit", "5"])
    assert rc == 11                                                           # tok003, tok004 have no cache entry


def test_a_stale_label_is_refused(tmp_path, monkeypatch):
    mod = _load_probe()
    monkeypatch.setenv("REFCV10_LAB_MUTATE", "stale")
    with pytest.raises(RuntimeError, match="IDENTITY"):
        mod.main(_argv(tmp_path / "o", limit=4))                              # two full batches of 2: the stale fan has the same shape


# ---- tokens are scored in batches, in the background (2026-12-13: one token at a time kept 9 of 10 workers idle)
def _spy_labeller(mod, monkeypatch, fail_on_call=None):
    calls, make = [], mod.make_labeller

    def made(a):
        lab = make(a)
        real = lab.label

        def label(metas, knots):
            calls.append([m["token"] for m in metas])
            if fail_on_call is not None and len(calls) == fail_on_call:
                raise RuntimeError("worker died")
            return real(metas, knots)
        lab.label = label
        return lab
    monkeypatch.setattr(mod, "make_labeller", made)
    return calls


def _assert_batching_changes_no_number(mod, tmp):
    rows = {}
    for b in (1, 2, 3, 10):
        assert mod.main(_argv(tmp / f"b{b}", "--label-batch", str(b), limit=5)) == 0
        rows[b] = _rows(tmp / f"b{b}")
        assert rows[b]["token"].tolist() == [f"tok{i:03d}" for i in range(5)]
    for b in (2, 3, 10):
        assert set(rows[b]) == set(rows[1])
        for k in rows[1]:
            assert np.array_equal(rows[b][k], rows[1][k]), (b, k)


def test_batching_changes_no_number(tmp_path):
    _assert_batching_changes_no_number(_load_probe(), tmp_path)


def test_tokens_are_scored_label_workers_at_a_time(tmp_path, monkeypatch):
    mod = _load_probe()
    calls = _spy_labeller(mod, monkeypatch)
    assert mod.main(_argv(tmp_path / "o", limit=5)) == 0                      # default batch = --label-workers (2)
    assert calls == [["tok000", "tok001"], ["tok002", "tok003"], ["tok004"]]


def test_a_label_error_stops_the_run_and_a_rerun_completes_it(tmp_path, monkeypatch):
    mod = _load_probe()
    with monkeypatch.context() as m:
        _spy_labeller(mod, m, fail_on_call=2)
        with pytest.raises(RuntimeError, match="worker died"):
            mod.main(_argv(tmp_path / "o", limit=5))
    assert _rows(tmp_path / "o")["token"].tolist() == ["tok000", "tok001"]
    assert mod.main(_argv(tmp_path / "o", limit=5)) == 0
    rows = _rows(tmp_path / "o")
    assert rows["token"].tolist() == [f"tok{i:03d}" for i in range(5)]
    mod.main(_argv(tmp_path / "ref", limit=5))
    assert np.array_equal(rows["lab_chain"], _rows(tmp_path / "ref")["lab_chain"])


@pytest.mark.parametrize("old,new", [
    ("return list(zip(rows, labels, mask))", "return list(zip(rows, labels[::-1], mask))"),                          # a score lands on another token
    ("        if self.open:\n            self._send()\n            done += self._collect()\n", ""),                    # the last batch is lost
])
def test_breaking_the_label_pipe_turns_the_batch_test_red(tmp_path, old, new):
    txt = SCRIPT.read_text(encoding="utf-8")
    assert txt.count(old) == 1, old
    with pytest.raises((AssertionError, ValueError, KeyError)):
        _assert_batching_changes_no_number(_load_probe(txt.replace(old, new)), tmp_path)


def test_missing_labels_are_refused_not_skipped(tmp_path, monkeypatch):
    mod = _load_probe()
    monkeypatch.setenv("REFCV10_LAB_MUTATE", "no_labels")
    with pytest.raises(SystemExit, match="no labels"):
        mod.main(_argv(tmp_path / "o"))


def test_human_plan_is_used_when_given(tmp_path):
    mod = _load_probe()
    h = tmp_path / "h.json"
    h.write_text(json.dumps({"tok000": (np.zeros((8, 2)) + np.arange(8)[:, None] * 0.1).tolist()}))
    assert mod.main(_argv(tmp_path / "o", "--human-knots", str(h), limit=2)) == 0
    rows = _rows(tmp_path / "o")
    assert rows["human_present"].tolist() == [True, False]


def test_main_reaches_the_binding(tmp_path):
    _assert_reaches(_load_probe(), tmp_path / "o")


@pytest.mark.parametrize("old,new", [
    ("ch = V.run_chain(dec, rec, lay_s, e)", "ch = types.SimpleNamespace(fan=torch.zeros(1, 96, 8, 2))"),
    ("pr = V.parity_report(dec, rec)", "pr = {'ok': True}"),
])
def test_deleting_a_binding_call_from_the_probe_turns_the_reachability_test_red(tmp_path, old, new):
    txt = SCRIPT.read_text(encoding="utf-8")
    assert txt.count(old) == 1, old
    mod = _load_probe(txt.replace(old, new).replace("import torch  # noqa: E402", "import torch  # noqa: E402\nimport types"))
    with pytest.raises((AssertionError, SystemExit, RuntimeError, KeyError, IndexError, TypeError)):
        _assert_reaches(mod, tmp_path / "o")


def test_asked_tokens_missing_from_the_inputs_are_a_refusal():
    mod = _load_probe()
    assert mod.ask_tokens({"a": 1, "b": 2, "c": 3}, {"c", "a"}) == ["a", "c"] and mod.ask_tokens({"a": 1, "b": 2}, {"a", "b"}, 1) == ["a"]
    with pytest.raises(SystemExit, match="ZZREFUSE_tokens_not_in_inputs: 1 of 2"):
        mod.ask_tokens({"a": 1}, {"a", "zz"})
    txt = SCRIPT.read_text(encoding="utf-8")
    assert txt.count("self.tokens = ask_tokens(self.doc, keep, a.limit)") == 1             # the real source uses it


def test_a_resume_with_other_settings_is_refused_and_writes_nothing(tmp_path, capsys):
    """Parts of two checkpoints or dose sets in one folder would be read as one run."""
    mod = _load_probe()
    out = tmp_path / "o"
    assert mod.main(_argv(out, limit=2)) == 0
    n = len(list(out.glob("part_*.npz")))
    assert mod.main(_argv(out, "--ckpt", "another.pt", limit=4)) == 13 and "ckpt" in capsys.readouterr().out
    assert mod.main(_argv(out, "--doses", "D1", limit=4)) == 13 and len(list(out.glob("part_*.npz"))) == n
    assert mod.main(_argv(out, limit=4)) == 0                                             # the same settings resume


def test_part_store_is_atomic_and_resumable(tmp_path):
    mod = _load_probe()
    s = mod.PartStore(str(tmp_path), "A", part_every=2)
    for t in ("a", "b", "c"):
        s.add({"token": t, "x": np.arange(3)})
    s.flush()
    assert not list(tmp_path.glob("*.tmp.npz"))
    s2 = mod.PartStore(str(tmp_path), "A", part_every=2)
    assert s2.done == {"a", "b", "c"}


def test_the_real_source_wraps_the_bridge_forward_in_the_capture():
    """`BridgeSource` needs the NAVSIM bridge and cannot run here; its binding call is pinned as text (control: the count is 1, and the
    capture sits INSIDE `forward`, around `run_model8`)."""
    txt = SCRIPT.read_text(encoding="utf-8")
    fwd = txt[txt.index("    def forward(self, tok: str):"):txt.index("def load_source")]
    assert fwd.count("V.capture_sampler_inputs(self.decoder)") == 1
    assert fwd.index("V.capture_sampler_inputs") < fwd.index("self.B.run_model8(") and "len(recs) != 1" in fwd
