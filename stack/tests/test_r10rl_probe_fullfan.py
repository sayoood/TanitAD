"""R10-RL stage 0 probe, `--full-fan` mode: the stage-2 reader's columns (`fan_terms` [K,5], `feat_plan`, `gt_plan`, `human_present`).

CPU, the tiny refcv8-type model of `test_r10rl_probe.py`, the SYNTHETIC labeller.  Synthetic tokens and logs only.
Pins: OFF mode writes exactly the stage-0 rows; ON mode scores every plan of the fan in stage-0 order (checked against the model's own
`anchor_traj` and the pick's own labelled score); a labeller that loses a plan is a refusal; and the probe's output is read end to end by
`r10rl_read.read_all` (no FAIL-BUILD, G + S = total), proven by MUTATION (the fan written in the wrong order must fail the same check).
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import _refcv8_rig as R
import test_r10rl_probe as TP
from tanitad.refs import refcv10_labeller as L
from tanitad.rl import ddv2_refcv10 as V

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
TEV = str(Path(__file__).resolve().parent.parent.parent / "taniteval")
CFG = {"seed_off": 0, "arm_off": 0}                      # which "arm" (weights/noise) and which inference seed the fake source emulates
STAGE0_KEYS = {"token", "seed", "pick", "pick_matches_masked_argmax", "feat_q", "feat_plan", "feat_gaps", "log_name", "lab_moves", "cand_idx",
               "parity_ok", "parity_checked", "human_present", "subset_zero_max_abs", "chain_end_shift_m", "lab_cand", "lab_human", "lab_chain"}


class FanSource(TP.TinySource):
    """TinySource whose forward noise depends on the emulated arm and inference seed, so two arms give two different fans and picks."""

    def forward(self, tok):
        bt = R.batch(self.cfg, b=1, seed=int(tok[3:]) + 1)
        with V.capture_sampler_inputs(self.decoder) as recs:
            out = R.forward(self.cfg, self.m, bt, seed=int(tok[3:]) + 2 + 1000 * CFG["arm_off"] + 17 * CFG["seed_off"])
        return out, recs[0], {"traj_f32": out["traj"][0].detach().numpy()}


def make_source(a):
    return FanSource(a)


def _argv(out, *extra, limit=3, arm="R8_LEGAL"):
    return ["--out", str(out), "--arm", arm, "--source-factory", "test_r10rl_probe_fullfan:make_source", "--label-backend", "synthetic",
            "--label-workers", "2", "--limit", str(limit), "--parity-n", "2", "--part-every", "2", *extra]


def _mod(txt=None):
    return TP._load_probe(txt)


# --------------------------------------------------------------------------- OFF mode is stage 0, unchanged
def test_off_mode_writes_exactly_the_stage0_rows(tmp_path):
    mod = _mod()
    assert mod.main(_argv(tmp_path / "off")) == 0
    assert mod.main(_argv(tmp_path / "on", "--full-fan")) == 0
    off, on = TP._rows(tmp_path / "off"), TP._rows(tmp_path / "on")
    assert set(off) <= STAGE0_KEYS and {"fan_terms", "gt_plan"}.isdisjoint(off)
    assert set(off) == set(on) - {"fan_terms", "gt_plan", "fan_end_xy"}                         # ON adds only the two columns (human_present exists in both with chains on)
    for k in off:
        assert np.array_equal(off[k], on[k]), k                                   # every stage-0 column is bit-identical: the fan block changed no other score
    meta_off = json.load(open(tmp_path / "off" / "meta_R8_LEGAL.json", encoding="utf-8"))
    assert "full_fan" not in meta_off and meta_off["plans_per_token"] == 318      # the stage-0 meta file is unchanged too


def test_off_mode_chains_off_has_no_reader_columns(tmp_path):
    mod = _mod()
    assert mod.main(_argv(tmp_path / "o", "--chains", "off")) == 0
    rows = TP._rows(tmp_path / "o")
    assert {"fan_terms", "gt_plan", "human_present"}.isdisjoint(rows)


# --------------------------------------------------------------------------- ON mode
def test_on_mode_scores_every_plan_of_the_fan_in_stage0_order(tmp_path):
    mod = _mod()
    h = tmp_path / "h.json"
    plan = (np.zeros((8, 2)) + np.arange(8)[:, None] * 0.25).tolist()
    h.write_text(json.dumps({"tok000": plan}))
    assert mod.main(_argv(tmp_path / "o", "--full-fan", "--human-knots", str(h))) == 0
    rows = TP._rows(tmp_path / "o")
    n, k = 3, rows["fan_terms"].shape[1]
    assert rows["fan_terms"].shape == (n, k, 5) and k > 1 and np.isfinite(rows["fan_terms"]).all()
    pick = rows["pick"]
    for i in range(n):                                                           # the pick's own labelled score, and the plan the pick denotes
        assert np.array_equal(rows["fan_terms"][i, pick[i]], rows["lab_moves"][i, 0])
    src = FanSource(type("A", (), {"limit": 3})())
    for i in range(n):                                                           # the ORDER is the model's own anchor_traj order, scored plan by plan
        out, _rec, _res = src.forward(f"tok{i:03d}")
        fan = out["anchor_traj"][0].detach().numpy().astype(np.float64)
        assert fan.shape[0] == k
        assert np.allclose(rows["fan_terms"][i], L.synthetic_labels(fan), atol=1e-6)
        assert np.array_equal(rows["feat_plan"][i], fan[pick[i]].reshape(-1).astype(np.float32))
    assert rows["gt_plan"].shape == (n, 16) and rows["human_present"].tolist() == [True, False, False]
    assert np.allclose(rows["gt_plan"][0], np.asarray(plan, np.float32).reshape(-1)) and not rows["gt_plan"][1:].any()
    meta = json.load(open(tmp_path / "o" / "meta_R8_LEGAL.json", encoding="utf-8"))
    assert meta["full_fan"] is True and meta["plans_per_token"] == 318


def test_on_mode_works_without_chains_and_a_resume_with_the_other_mode_is_refused(tmp_path, capsys):
    mod = _mod()
    assert mod.main(_argv(tmp_path / "o", "--full-fan", "--chains", "off")) == 0
    rows = TP._rows(tmp_path / "o")
    assert rows["fan_terms"].shape[0] == 3 and rows["human_present"].tolist() == [False] * 3 and rows["gt_plan"].shape == (3, 16)
    assert mod.main(_argv(tmp_path / "o", "--chains", "off", limit=4)) == 13 and "full_fan" in capsys.readouterr().out   # parts of two modes never mix


def test_a_labeller_that_drops_one_plan_makes_the_run_refuse(tmp_path, monkeypatch):
    mod = _mod()
    make = mod.make_labeller

    def made(a):
        lab = make(a)
        real = lab.label

        def label(metas, knots):
            labels, mask, info = real(metas, knots)
            return labels[:, :-1], mask, info                                     # the last fan plan comes back unscored
        lab.label = label
        return lab
    monkeypatch.setattr(mod, "make_labeller", made)
    with pytest.raises(SystemExit, match="refused, not skipped"):
        mod.main(_argv(tmp_path / "o", "--full-fan"))
    assert not glob.glob(os.path.join(str(tmp_path / "o"), "part_*.npz"))


def test_a_missing_label_still_refuses_in_full_fan_mode(tmp_path, monkeypatch):
    mod = _mod()
    monkeypatch.setenv("REFCV10_LAB_MUTATE", "no_labels")
    with pytest.raises(SystemExit, match="no labels"):
        mod.main(_argv(tmp_path / "o", "--full-fan"))


# --------------------------------------------------------------------------- end to end: probe -> reader
def _cache(root, n=16, n_logs=8):
    for i in range(n):
        d = root / f"logfx{i % n_logs}" / "stype" / f"tok{i:03d}"
        d.mkdir(parents=True)
        (d / "metric_cache.pkl").write_bytes(b"x")
    return str(root)


def _read(mod, tmp, tag="e2e", n=16):
    """Two fake arms (other weights' noise) x two inference seeds, each written by the probe in --full-fan mode, read by the real reader."""
    cache = _cache(tmp / f"mc_{tag}", n)
    human = tmp / f"human_{tag}.json"                    # the reader's families need human plans (with none present it crashes on an empty reshape: noted in the report)
    human.write_text(json.dumps({f"tok{i:03d}": (np.stack([np.arange(1, 9) * (1.5 + 0.1 * i), np.zeros(8)], 1)).tolist() for i in range(n)}))
    dumps = {}
    for arm_name, arm_off in (("base", 0), ("rl", 1)):
        for seed in (0, 1):
            CFG["arm_off"], CFG["seed_off"] = arm_off, seed
            out = tmp / f"{tag}_{arm_name}_s{seed}"
            assert mod.main(_argv(out, "--full-fan", "--chains", "off", "--metric-cache", cache, "--parity-n", "0", "--human-knots", str(human), "--part-every", "4", limit=n,
                                  arm=f"ARM_{arm_name.upper()}")) == 0
            rows = TP._rows(out)
            for st in ("sample", "hold"):
                dumps[(st, arm_name, seed)] = rows
    CFG["arm_off"] = CFG["seed_off"] = 0
    spec = importlib.util.spec_from_file_location("r10rl_read_fullfan_e2e", SCRIPTS / "r10rl_read.py")
    rm = importlib.util.module_from_spec(spec)
    sys.modules["r10rl_read_fullfan_e2e"] = rm
    spec.loader.exec_module(rm)
    res = rm.read_all(dumps, None, None, n_boot=100, taniteval_dir=TEV)
    return res, dumps


def _assert_read_is_clean(res, dumps):
    """ONE function so the mutated probe can be required to fail it."""
    assert res["inputs"]["defects"] == [] and res["inputs"]["missing"] == []
    assert res["problems"] == [], res["problems"]
    assert res["outcome"].get("outcome", res["outcome"].get("verdict")) != "FAIL-BUILD"
    assert set(res["sets"]) == {"sample", "hold"}
    assert len(res["controls"]) == 4
    for key, c in res["controls"].items():
        assert abs(c["identity"]["residual"]) < 1e-9, (key, c["identity"])
        assert c["identity"]["ok"] and c["self_read_zero"]["ok"]


def test_two_probe_arms_are_read_end_to_end_with_no_fail_build_and_g_plus_s_equals_total(tmp_path):
    res, dumps = _read(_mod(), tmp_path)
    _assert_read_is_clean(res, dumps)
    assert res["sets"]["sample"]["n_tokens"] == 16 and res["sets"]["sample"]["n_logs"] == 8


@pytest.mark.parametrize("old,new", [
    ("plans += [fan0[i].astype(np.float64) for i in range(fan0.shape[0])]",
     "plans += [fan0[i].astype(np.float64) for i in range(fan0.shape[0] - 1, -1, -1)]"),            # the fan is scored in the wrong plan order
    ("row[\"fan_terms\"] = lab[lay[\"n\"]:].astype(np.float32)", "row[\"fan_terms\"] = lab[lay[\"n\"]:][::-1].astype(np.float32)"),   # or written back reversed
])
def test_a_fan_in_the_wrong_plan_order_fails_the_end_to_end_read(tmp_path, old, new):
    txt = (SCRIPTS / "r10rl_probe.py").read_text(encoding="utf-8")
    assert txt.count(old) == 1, old
    res, dumps = _read(_mod(txt.replace(old, new)), tmp_path, tag="mut")
    with pytest.raises(AssertionError):
        _assert_read_is_clean(res, dumps)
    assert any("lab_moves" in p for p in res["problems"]), res["problems"]
