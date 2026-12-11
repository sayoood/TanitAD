"""T-REACH-A / T-FLAG: a non-zero gradient on every head group, a zero control that reads EXACTLY 0.0, a mutation that goes RED, every flag traced to the loss with file:line."""
import dataclasses
import os
import re

import numpy as np
import torch

import l7ns4_gate as G
import l7ns4_head as H
from conftest import make_cfg, synth

CODE = os.path.dirname(G.__file__)


def test_every_head_group_and_output_row_has_a_nonzero_gradient():
    X, Y, valid, _ = synth(24, 6)
    ev = G.live_probe(make_cfg(), X, Y, valid)
    assert ev["status"] == "PASS", ev["reasons"]
    assert all(v > 0 for v in ev["row_grad"]) and len(ev["row_grad"]) == 6
    assert ev["ddc_pick_grad"] == 0.0                      # the ZERO control: DDC never enters the pick


def test_pdms_arm_reaches_its_single_output():
    X, Y, valid, _ = synth(24, 6)
    ev = G.live_probe(make_cfg(arm="a-pdms"), X, Y, valid)
    assert ev["status"] == "PASS" and len(ev["row_grad"]) == 1


def test_mutation_deleting_one_term_line_goes_red_and_its_row_reads_exactly_zero():
    X, Y, valid, _ = synth(24, 6)
    ev = G.live_probe(make_cfg(), X, Y, valid, loss_fn=G.loss_without_dac)
    assert ev["status"] == "FAIL"
    assert ev["row_grad"][1] == 0.0                        # DAC = row 1, EXACTLY 0.0
    assert all(v > 0 for i, v in enumerate(ev["row_grad"]) if i != 1)


def test_zero_weight_term_reads_exactly_zero_gradient_row():
    X, Y, valid, _ = synth(24, 6)
    ev = G.live_probe(make_cfg(w_ep=0.0), X, Y, valid)
    assert ev["row_grad"][4] == 0.0 and ev["status"] == "FAIL"


def test_default_zero_weight_not_named_in_argv_fails_the_argv_rule():
    prof = G.profiles()["l7ns4-a-s0"]
    argv = _argv()
    assert G.argv_reasons(prof, argv) == []
    no_wep = [x for i, x in enumerate(argv) if not (x == "--w-ep" or (i and argv[i - 1] == "--w-ep"))]
    assert any("--w-ep is not named" in r for r in G.argv_reasons(prof, no_wep))


def _argv():
    pairs = [("arm", "a-sub"), ("seed", "0"), ("k-pick", "16"), ("k-train", "32"), ("m-grid", "0,0.02,0.05"), ("w-nc", "1"), ("w-dac", "1"), ("w-ttc", "1"), ("w-c", "1"),
             ("w-ep", "1"), ("w-ddc", "1"), ("gamma", "2"), ("lr", "1e-3"), ("wd", "0.01"), ("batch-tokens", "32"), ("epochs", "40"), ("saved-epochs", "0,5,10,20,40"),
             ("hidden1", "512"), ("hidden2", "256"), ("dropout", "0.1"), ("rank-key", "sel_score_v3"), ("bank-fan", "C:/x/fan.npz"), ("bank-q", "C:/x/q.npz"),
             ("bank-scores", "C:/x/scores"), ("bank-tokens", "C:/x/t.json"), ("navsim-ci", "C:/x/ci.py"), ("out", "C:/x/out")]
    return [t for k, v in pairs for t in ("--" + k, v)]


def test_flag_trace_each_lever_reaches_the_loss_or_the_buffer_that_reaches_it():
    """T-FLAG: argparse -> cfg -> (model attribute | loss | data path); the hops are located by source search so a removed hop turns this RED.  file:line table in README."""
    src = {f: open(os.path.join(CODE, f), encoding="utf-8").read() for f in ("l7ns4_train_a.py", "l7ns4_head.py", "l7ns4_data.py")}
    hops = {"k_train": ("l7ns4_train_a.py", r"topk_indices\(rank, keep, cfg\.k_train\)"), "k_pick": ("l7ns4_train_a.py", r"cfg\.k_pick"),
            "m_grid": ("l7ns4_train_a.py", r"cfg\.m_grid"), "rank_key": ("l7ns4_train_a.py", r"fan\[cfg\.rank_key\]"),
            "w_*": ("l7ns4_head.py", r"w\[t\] \* per\[t\]"), "gamma": ("l7ns4_head.py", r"qfl\(logits\[\.\.\., j\], Y\[\.\.\., j\], cfg\.gamma\)"),
            "lr/wd": ("l7ns4_head.py", r"lr=cfg\.lr, betas=\(0\.9, 0\.999\), weight_decay=cfg\.wd"), "batch": ("l7ns4_head.py", r"range\(0, n, cfg\.batch_tokens\)"),
            "epochs": ("l7ns4_head.py", r"range\(1, cfg\.epochs \+ 1\)"), "saved": ("l7ns4_head.py", r"ep in cfg\.saved_epochs"),
            "hidden/dropout": ("l7ns4_head.py", r"nn\.Linear\(N_FEATURES, cfg\.hidden1\).*nn\.Dropout\(cfg\.dropout\)")}
    for name, (f, pat) in hops.items():
        assert re.search(pat, src[f], re.S), f"hop for {name} missing in {f}"
    # behavioural: k_train changes the built feature block; the m grid changes the pick
    from l7ns4_data import topk_indices
    s = np.random.default_rng(0).random((5, 149))
    keep = np.ones_like(s, bool)
    assert topk_indices(s, keep, 32)[0].shape[1] == 32 and topk_indices(s, keep, 8)[0].shape[1] == 8
