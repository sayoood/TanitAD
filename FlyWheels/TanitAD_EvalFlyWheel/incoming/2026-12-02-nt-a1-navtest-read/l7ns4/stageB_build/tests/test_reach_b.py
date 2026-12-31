"""T-REACH-B / T-FLAG-B: every trainable group a non-zero gradient, zero controls reading EXACTLY 0.0, three mutations that go RED, every flag traced to the loss / the object it builds."""
import dataclasses
import os
import re

import numpy as np
import pytest
import torch

pytest.importorskip("timm")
import l7ns4_gate as G  # noqa: E402
import l7ns4b_gate as GB  # noqa: E402
import l7ns4b_train as TB  # noqa: E402

CODE = os.path.dirname(GB.__file__)


@pytest.fixture(scope="module")
def data():
    return GB.toy_data(n=20)


def test_live_probe_passes_every_group_and_row_non_zero_and_zero_controls_exact(data):
    ev = GB.live_probe(data["cfg"], data)
    assert ev["status"] == "PASS", ev["reasons"]
    assert ev["ddc_pick_grad"] == 0.0
    assert all(v > 0 for v in ev["row_grad"]) and len(ev["row_grad"]) == 6
    assert ev["dropped_rows"] > 0 and ev["kept_rows"] > 0
    assert {"score_dec.traj_proj", "score_dec.time_mlp", "score_dec.r8_mod", "score_dec.layers.0", "score_dec.adaln.0", "head.net"} <= set(ev["group_grad"])


def test_mutation_deleting_the_dac_loss_line_goes_red_and_its_row_reads_zero(data):
    ev = GB.live_probe(data["cfg"], data, loss_fn=G.loss_without_dac)
    assert ev["status"] == "FAIL" and ev["row_grad"][1] == 0.0
    assert all(v > 0 for i, v in enumerate(ev["row_grad"]) if i != 1)


def test_mutation_re_adding_the_cascade_detach_goes_red_with_dead_groups(data):
    ev = GB.live_probe(data["cfg"], data, detach_between=True)
    assert ev["status"] == "FAIL"
    assert any("score_dec.traj_proj" in r or "score_dec.layers.0" in r for r in ev["reasons"])


def test_mutation_deleting_candidate_dropout_goes_red(data):
    ev = GB.live_probe(data["cfg"], data, no_dropout=True)
    assert ev["status"] == "FAIL" and any("dropout" in r for r in ev["reasons"])


def test_dropped_candidates_gradient_is_exactly_zero(data):
    """the zero control behind the dropout check, read directly."""
    cfg, rd = data["cfg"], data["reader"]
    sd = data["make_score_dec"]()
    md = TB.BModel(cfg, sd, data["X_all"].mean((0, 1)), data["X_all"].std((0, 1)), data["q_cols"])
    sc = {k: v.clone() for k, v in rd.get(np.arange(8)).items()}
    sc["x32"].requires_grad_(True)
    keep = TB.cand_keep_mask(0, 0, 8, 6, 0.5)
    logits = md(sc)
    from l7ns4_head import head_loss
    loss, _ = head_loss(cfg.head_cfg(), logits, torch.as_tensor(data["Ytr"]["b-sub"][:8]), keep.float())
    loss.backward()
    g = sc["x32"].grad.abs().sum((-1, -2))
    assert float(g[~keep].max()) == 0.0 and float(g[keep].max()) > 0.0


def test_zero_weight_term_reads_exactly_zero_head_row(data):
    ev = GB.live_probe(dataclasses.replace(data["cfg"], w_ep=0.0), data)
    assert ev["row_grad"][4] == 0.0 and ev["status"] == "FAIL"


def test_a_default_zero_lever_not_named_in_the_argv_fails_the_argv_rule():
    if not _have_gate():
        pytest.skip("L7NS4_LAUNCH_GATE_DIR not set")
    prof = GB.profiles_b()["l7ns4-b-s0red"]
    argv = _argv()
    assert GB.argv_reasons(prof, argv) == []
    no_dropout = [x for i, x in enumerate(argv) if not (x == "--cand-dropout" or (i and argv[i - 1] == "--cand-dropout"))]
    assert any("--cand-dropout is not named" in r for r in GB.argv_reasons(prof, no_dropout))
    off = [("0" if argv[i - 1] == "--cand-dropout" else x) for i, x in enumerate(argv)]
    assert any("--cand-dropout 0 != the sealed recipe 0.5" in r for r in GB.argv_reasons(prof, off))


def _have_gate():
    return bool(os.environ.get("L7NS4_LAUNCH_GATE_DIR")) and os.path.isdir(os.environ["L7NS4_LAUNCH_GATE_DIR"])


def _argv(profile="l7ns4-b-s0red"):
    import build_argv_b as BA
    return BA.build(profile, {p: f"C:/x/{p}" for p in TB.PATHS})


def test_flag_trace_each_lever_reaches_the_loss_or_the_object_it_builds():
    """T-FLAG-B: the hops are located by source search so a removed hop turns this RED.  file:line table in BUILD_PLAN sec. 5."""
    src = {f: open(os.path.join(CODE, f), encoding="utf-8").read() for f in ("l7ns4b_train.py", "l7ns4b_scoredec.py", "l7ns4_head.py")}
    hops = {"lr_dec/lr_head": ("l7ns4b_train.py", r"\"lr\": cfg\.lr_dec.*\"lr\": cfg\.lr_head"), "wd": ("l7ns4b_train.py", r"weight_decay=cfg\.wd"),
            "warmup": ("l7ns4b_train.py", r"lr \* warm_scale\(s, cfg\.warmup\)"), "cand_dropout": ("l7ns4b_train.py", r"cand_keep_mask\(cfg\.seed, s, len\(ix\), cfg\.k_train, cfg\.cand_dropout\)"),
            "dropout_into_loss": ("l7ns4b_train.py", r"valid\[tix\].*keep_all\[pos\]"), "batch": ("l7ns4b_train.py", r"batch_stream\(T, cfg\.batch_tokens, cfg\.epochs, cfg\.seed\)"),
            "saved_steps": ("l7ns4b_train.py", r"\(s \+ 1\) in cfg\.saved_steps"), "n_folds": ("l7ns4b_train.py", r"range\(cfg\.n_folds \+ 1\)"),
            "w_*/gamma": ("l7ns4_head.py", r"w\[t\] \* per\[t\]"), "hidden/head_dropout": ("l7ns4b_train.py", r"nn\.Linear\(n_in, cfg\.hidden1\).*nn\.Dropout\(cfg\.dropout\)"),
            "dec_heads": ("l7ns4b_train.py", r"from_checkpoint\(a\.a1_ckpt, n_heads=cfg\.dec_heads\)"), "k_train": ("l7ns4b_train.py", r"\[:, :cfg\.k_train\]"),
            "rank_key": ("l7ns4b_train.py", r"head_cfg\(\)"), "m_grid": ("l7ns4b_train.py", r"cfg\.m_grid"), "no_detach": ("l7ns4b_scoredec.py", r"detach_between_layers and i < len")}
    for name, (f, pat) in hops.items():
        assert re.search(pat, src[f], re.S), f"hop for {name} missing in {f}"
    assert src["l7ns4b_train.py"].count("torch.optim.AdamW") == 1                    # ONE optimiser construction site (G-DVB reads it back)


def test_every_lever_flag_has_a_cfg_field_and_a_recipe_literal():
    assert {l.replace("-", "_") for l in TB.LEVERS} == {f.name for f in dataclasses.fields(TB.BCfg)}
    assert set(GB.RECIPE_B) | {"arms", "seed"} == set(TB.LEVERS)
