"""T8 build check (BRIEF 2026-12-06, CPU): ``--dagger-label speed_v1`` is reachable on T7's trainer tree (tree_recov).

(r)  flag -> argparse -> labeller -> bank.rl / rl_has -> swap -> gt -> loss -> gradient: a NON-ZERO gradient difference against the human label;
(z)  zero control: human vs human = exactly 0 replacements (gt the very same object), exactly 0.0 ade and gradient difference;
(m)  mutation: delete the single install line in a copy of v8f_dagger.py and (r) must go RED;
(d)  the flag's default is human; a declared-but-unbuilt speed_v1 is refused by G-DVB; the trainer needs NO --dagger-label-cache for speed_v1;
(s)  the trainer's own run counts label replacements > 0 under speed_v1 and none under human.
Run the whole file, never with -k. Helpers are the tree's own tests' (imported, not copied); nothing in the tree is modified.
Env: PYTHONPATH = <tree>/stack;<tree>/stack/tests (see run_t8_tests.cmd).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from test_v8f_dagger_train import pack, DAG, GATE_ARGV, TR, DG, D, M, dvb, _woken, TINY  # noqa: E402,F401
from test_v8f_recovery_wiring import gate_parts_rl  # noqa: E402,F401
from test_v8f_recov_v1 import _grads, _mutant_module, INSTALL_MARK  # noqa: E402
from tanitad.data import v8f_recovery as RV  # noqa: E402

KIND = "speed_v1"


def _as_mutant(dag, mut):
    return mut.DaggerSwap(dag.bank, p=dag.p, seed=dag.seed, kin_mode=dag.kin_mode, mode=dag.mode, base=dag.base)


def reach(pack, mut=None, human_vs_human=False):
    r = gate_parts_rl(pack, [*DAG(pack, 1.0, 3), *([] if human_vs_human else ["--dagger-label", KIND])])
    h = gate_parts_rl(pack, DAG(pack, 1.0, 3))
    a, cfg, _, _, info, dag_r, J, wins, clips, store = r
    dag_h = h[5]
    want = "human" if human_vs_human else KIND
    assert a.dagger_label == want, "argparse"
    assert dag_r.bank.label_kind == want and dag_r.built_levers()["dagger_label"] == want, "built lever"
    assert dvb(r[:9]) == [] and dvb(h[:9]) == [], "G-DVB"
    if not human_vs_human:
        ctl = info["dagger"]["speed_label"]
        assert ctl["label"] == KIND and ctl["n_emitted"] > 0 and int(dag_r.bank.rl["has"].sum()) == ctl["n_emitted"], "labels attached"
        assert ctl["n_eligible_after"] == ctl["n_eligible"], "speed_v1 leaves the eligible index unchanged"
    if mut is not None:
        sw = _as_mutant(dag_r, mut)
    else:
        sw = dag_r
    ds = D.V8FMiniWindows(store, J, wins, hmax=16)
    el = [w for w in wins if dag_r.bank.candidates([w[0]], [w[1]])[0][0] > 0][:24]
    b = D.collate([ds.item(w[0], w[1], 1, 3) for w in el])
    cfg16 = M.V8FMiniConfig(**{**TINY, "hmax": 16, "wm": "b"})
    mu, sd = M.cons_stats(J)
    model = _woken(M.V8FMini(cfg16, M.P10Prior.synthetic(0), mu, sd))
    named = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
    out_r, out_h = sw.apply(b, 1), dag_h.apply(b, 1)
    n_r = int((out_r["gt"] != b["gt"]).reshape(len(el), -1).any(1).sum())
    n_h = int((out_h["gt"] != b["gt"]).reshape(len(el), -1).any(1).sum())
    assert n_h == 0 and dag_h.last["n_label_replaced"] == 0 and out_h["gt"] is b["gt"] and out_h["s_h"] is b["s_h"], "control human: exactly 0"
    ade_h, g_h = _grads(model, named, out_h)
    ade_h2, g_h2 = _grads(model, named, out_h)
    assert ade_h2 - ade_h == 0.0 and float(sum((g_h2[n] - g_h[n]).abs().sum() for n in g_h)) == 0.0, "control: the same human batch twice reads exactly 0.0"
    if human_vs_human:                                                                      # arm built as human: replacements exactly 0, gradient difference exactly 0.0
        ade_r, g_r = _grads(model, named, out_r)
        gd = float(sum((g_r[n] - g_h[n]).abs().sum() for n in g_r))
        assert sw.last["n_label_replaced"] == 0 and n_r == 0 and ade_r == ade_h and gd == 0.0, "human vs human: exactly 0 replacements and exactly 0.0"
        return {"n_replaced": 0, "n_rows_label_changed": 0, "grad_diff": gd, "ade_diff": ade_r - ade_h}
    n_replaced = int(sw.last["n_label_replaced"])
    assert n_replaced > 0, "swap counted label replacements"
    assert n_r > 0, "gt of the swapped rows differs from the human label: the label reached the batch (install line)"
    assert not torch.equal(out_r["s_h"], b["s_h"]), "s_h re-derived"
    ade_r, g_r = _grads(model, named, out_r)
    assert ade_r != ade_h, "the label reaches the loss term"
    gd = float(sum((g_r[n] - g_h[n]).abs().sum() for n in g_r))
    assert gd > 0.0, "the label reaches the gradient"
    assert float(sum(x.abs().sum() for x in g_r.values())) > 0.0, "non-zero gradient under speed_v1"
    if mut is None:
        res = TR.dagger_probe(model, b, cfg16, dag_r)
        assert res.get("rl_label_rows_changed", 0) > 0, "G-LIVE probe"
    return {"n_replaced": n_replaced, "n_rows_label_changed": n_r, "grad_diff": gd, "ade_speed_v1": ade_r, "ade_human": ade_h,
            "n_emitted": ctl["n_emitted"], "n_eligible": ctl["n_eligible"], "status_counts": ctl["status_counts"], "n_windows": len(el)}


def test_r_reachability_flag_to_gradient_nonzero_and_control_exactly_zero(pack):
    out = reach(pack)
    print("REACH_SPEED_V1", out)
    assert out["grad_diff"] > 0.0 and out["n_replaced"] > 0


def test_z_zero_control_human_vs_human_exactly_zero(pack):
    out = reach(pack, human_vs_human=True)
    print("ZERO_CONTROL", out)
    assert out["n_replaced"] == 0 and out["grad_diff"] == 0.0 and out["ade_diff"] == 0.0


def test_m_mutation_deleting_the_install_line_turns_the_check_red(pack):
    assert reach(pack)["n_rows_label_changed"] > 0                                          # real code: green
    mut = _mutant_module(INSTALL_MARK)
    with pytest.raises(AssertionError, match="gt of the swapped rows differs from the human label"):
        reach(pack, mut=mut)
    with open(Path(__file__).with_name("MUTANT_RED.txt"), "w") as f:
        f.write("install-line mutant of v8f_dagger.py: reach() raised AssertionError('gt of the swapped rows differs from the human label ...') = RED, as required\n")


def test_d_default_is_human_and_speed_v1_needs_no_cache_flag(pack):
    a = TR.build_parser().parse_args(["--out", "x"])
    assert a.dagger_label == "human" and a.dagger_label_cache == ""
    r = gate_parts_rl(pack, [*DAG(pack, 0.5, 3), "--dagger-label", KIND])                  # no --dagger-label-cache: builds, labels attached, G-DVB clean
    assert r[5].bank.label_kind == KIND and r[5].bank.label_cache is None and dvb(r[:9]) == []
    assert r[4]["dagger"]["speed_label"]["n_emitted"] > 0
    h = gate_parts_rl(pack, DAG(pack, 0.5, 3))
    assert any("lever dagger_label" in m and KIND in m for m in dvb(r[:9], dag=h[5])), "declared speed_v1, swap built human"
    assert any("lever dagger_label" in m for m in dvb(h[:9], dag=r[5])), "declared human, swap built speed_v1"
    a0 = gate_parts_rl(pack, ["--dagger-label", KIND])
    assert any("dagger-label" in m and "declared and does nothing" in m for m in dvb(a0[:9])), "p=0 with the label declared is refused"


def test_s_trainer_run_counts_replacements_under_speed_v1_and_none_under_human(pack, tmp_path):
    from test_v8f_dagger_train import _run, _summary
    runs = {}
    for kind in (KIND, "human"):
        out = tmp_path / kind
        argv = _run(out, [*DAG(pack, 1.0, 3), "--steps", "3", *(["--dagger-label", kind] if kind != "human" else [])])
        assert TR.main(argv) == 0
        runs[kind] = _summary(out)
    assert runs[KIND].get("dagger_label_replaced", 0) > 0, runs[KIND]
    assert runs["human"].get("dagger_label_replaced", 0) == 0
    assert runs["human"]["dagger_rows"] > 0
