"""PREREG_V8F_PROOF_ADD183 (draft card), the trainer half: ``--train-only <prefix>`` (every case runs the REAL trainer ``v8f_mini_train.main`` on its synthetic world with tiny dimensions).

* r1 reach: after one real-batch step every ``adapter.*`` parameter has a NON-ZERO gradient; every other parameter has NO gradient and its weights are EXACTLY the init's; the exact-zero control reads 0.0.
* r2 mutation: the filter removed -> r1 / G-DVB go RED (and the probe alone, with G-DVB removed too, goes RED).
* r3: phase 2's step-0 weights are phase 1's checkpoint bit for bit (the trainer's own read-back: every tensor ``torch.equal``).
* G-DVB: the flag has an entry; the BUILT trainable set and the BUILT optimiser equal the flag's; every lie is refused.
* Flag off: no new key in selfcheck.json / levers.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "stack", REPO / "taniteval", REPO / "stack" / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import v8f_mini_train as TR  # noqa: E402

torch.set_num_threads(1)
BASE = ["--synthetic", "--batch", "16", "--d", "32", "--n-q", "2", "--kin-mode", "yaw", "--seed", "5", "--arm", "M2b", "--threads", "1", "--warmup", "2"]
ADAPTER = ["adapter.0.bias", "adapter.0.weight", "adapter.1.bias", "adapter.1.weight"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def init(tmp_path_factory):
    root = tmp_path_factory.mktemp("trainonly")
    assert TR.main(["--out", str(root / "m2b"), *BASE, "--log-every", "1", "--ckpt-every", "100", "--steps", "2"]) == 0
    return {"root": root, "ck": root / "m2b" / "ckpt_last.pt"}


def gate(init, name, extra=(), ck=True):
    try:
        rc = TR.main(["--out", str(init["root"] / name), *BASE, *(["--init-ckpt", str(init["ck"])] if ck else []), *extra, "--selfcheck-only"])
    except SystemExit as e:
        rc = e.code
    return rc


def sc_of(init, name):
    return json.loads((init["root"] / name / "selfcheck.json").read_text(encoding="utf-8"))


def test_flag_has_a_declared_vs_built_entry_and_defaults_off():
    dests = {act.dest for act in TR.build_parser()._actions if act.dest != "help"}
    assert "train_only" in dests and dests == set(TR.FLAG_CHECKS) and TR.FLAG_CHECKS["train_only"] == "lever:train_only"
    assert TR.build_parser().parse_args(["--out", "x"]).train_only == ""


def test_r1_reach_through_the_real_gate(init):
    assert gate(init, "g_adapter", ["--train-only", "adapter"]) == 0
    sc = sc_of(init, "g_adapter")
    pr = sc["train_only_probe"]
    assert pr["pass"] and pr["trainable_equals_want"] and pr["n_trainable"] == 4 == pr["n_want"]
    assert pr["adapter_like_grad_zero_or_none"] == [] and pr["n_other_with_grad"] == 0 and pr["n_other_weights_changed"] == 0 and pr["trainable_not_moved"] == []
    assert pr["control_nontrainable_grad_sum"] == 0.0 and pr["grad_abs_sum_trainable"] > 0.0 and pr["n_other"] > 20
    lv = sc["levers"]["train_only"]
    assert lv["trainable"] == ADAPTER and lv["n_trainable_tensors"] == 4 and 0 < lv["n_frozen_tensors"] <= pr["n_other"]
    assert lv["n_trainable_params"] > 0 and lv["n_trainable_params"] < lv["n_params_total"] and lv["optimiser_holds_exactly_trainable"] is True
    assert sc["levers"]["n_params_trainable"] == lv["n_trainable_params"]               # the built model's own count agrees
    assert sc["code_mix_probe"] != {"skipped": "wm_only"} and sc["live"]["pass"]       # the earlier probes ran on the thawed model


def test_flag_off_keeps_the_key_set(init):
    assert gate(init, "g_off") == 0
    sc = sc_of(init, "g_off")
    assert "train_only_probe" not in sc and "train_only" not in sc["levers"]


def test_gdvb_names_every_lie(init):
    def refused(name, extra, ck=True):
        rc = gate(init, name, extra, ck)
        return isinstance(rc, str) and "ZZDVB-REFUSEDZZ" in rc
    assert refused("l_none", ["--train-only", "zzz_no_such_prefix"])
    assert refused("l_wmonly", ["--train-only", "adapter", "--hmax", "28", "--wm-only"])
    assert refused("l_freeze", ["--train-only", "adapter", "--freeze", "S"])


def test_bad_train_only_reads_the_built_model_and_optimiser():
    class A:  # a bare namespace of what the clause reads
        train_only, wm_only, freeze, encoder = "adapter", False, [], "cache"
    m = torch.nn.Module()
    m.adapter = torch.nn.Linear(2, 2)
    m.head = torch.nn.Linear(2, 2)
    m.prior = torch.nn.Linear(2, 2)
    for p in m.head.parameters():
        p.requires_grad_(False)
    for p in m.prior.parameters():
        p.requires_grad_(False)
    ok_opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad])
    assert TR.bad_train_only(A, m, ok_opt) == []
    # a lie 1: head trainable too
    for p in m.head.parameters():
        p.requires_grad_(True)
    assert any("BUILT model has" in b for b in TR.bad_train_only(A, m, torch.optim.AdamW(list(m.parameters())[:2] + list(m.head.parameters()))))
    for p in m.head.parameters():
        p.requires_grad_(False)
    # a lie 2: the optimiser was built over everything (before the freeze)
    assert any("optimiser holds" in b for b in TR.bad_train_only(A, m, torch.optim.AdamW(list(m.parameters()))))
    # a lie 3: the frozen set is right but the optimiser misses a trainable tensor
    assert any("optimiser holds" in b for b in TR.bad_train_only(A, m, torch.optim.AdamW([m.adapter.weight])))


def test_a_phase1_run_trains_only_the_adapter_and_phase2_starts_from_it_bit_for_bit(init):
    root = init["root"]
    assert TR.main(["--out", str(root / "p1"), *BASE, "--init-ckpt", str(init["ck"]), "--train-only", "adapter", "--steps", "4", "--lr", "3e-4", "--warmup", "2", "--log-every", "1", "--ckpt-every", "100"]) == 0
    a = torch.load(init["ck"], map_location="cpu", weights_only=False)["model"]
    b = torch.load(root / "p1" / "ckpt_last.pt", map_location="cpu", weights_only=False)["model"]
    assert set(a) == set(b)
    moved = sorted(k for k in a if not torch.equal(a[k], b[k]))
    assert moved == ADAPTER, moved                                                      # r1: only the adapter's tensors moved; every other weight is EXACTLY the init's
    summ = json.loads((root / "p1" / "summary.json").read_text(encoding="utf-8"))
    assert summ["steps"] == 4 and summ["levers"]["train_only"]["trainable"] == ADAPTER
    # r3: phase 2 = the recipe with --init-ckpt = phase 1's checkpoint; its step-0 weights are that checkpoint bit for bit (the trainer's read-back compares every tensor)
    assert gate({"root": root, "ck": root / "p1" / "ckpt_last.pt"}, "p2_gate") == 0
    ic = sc_of(init, "p2_gate")["info"]["init_ckpt"]
    assert ic["applied"] is True and ic["n_mismatch_after_load"] == 0 and ic["n_tensors"] > 20 and ic["sha256"] == sha(root / "p1" / "ckpt_last.pt")
    assert ic["sha256"] != sha(init["ck"])
    # phase 2 trains everything
    assert TR.main(["--out", str(root / "p2"), *BASE, "--init-ckpt", str(root / "p1" / "ckpt_last.pt"), "--steps", "2", "--log-every", "1", "--ckpt-every", "100"]) == 0
    c = torch.load(root / "p2" / "ckpt_last.pt", map_location="cpu", weights_only=False)["model"]
    assert len([k for k in b if not torch.equal(b[k], c[k])]) > 4


def test_r2_mutation_filter_removed_goes_red(init, monkeypatch):
    # (1) the filter replaced by "keep everything": the whole gate refuses (G-DVB: the built trainable set is not the flag's)
    monkeypatch.setattr(TR, "_train_only_keep", lambda n, p: True)
    rc = gate(init, "m_gdvb", ["--train-only", "adapter"])
    assert isinstance(rc, str) and "ZZDVB-REFUSEDZZ" in rc and "BUILT model has" in rc
    # (2) G-DVB's clause also removed: r1 itself (the probe) must still go RED
    monkeypatch.setattr(TR, "bad_train_only", lambda a, m, o: [])
    with pytest.raises(AssertionError, match="train-only probe"):
        TR.main(["--out", str(init["root"] / "m_probe"), *BASE, "--init-ckpt", str(init["ck"]), "--train-only", "adapter", "--selfcheck-only"])


def test_the_probe_alone_goes_red_on_a_thawed_model_and_on_a_dead_adapter():
    """Unit form on a tiny stand-in: the probe's four failure arms (extra trainable, a dead trainable, a moved frozen weight)."""
    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.adapter = torch.nn.Linear(3, 3)
            s.head = torch.nn.Linear(3, 1)
            s.prior = torch.nn.Linear(3, 1)
            for p in s.prior.parameters():
                p.requires_grad_(False)

        def loss(s, b, p_gt=0.5, gen=None):
            y = s.head(torch.tanh(s.adapter(b["x"]))).pow(2).mean() + 0.0 * s.prior(b["x"]).sum()
            return {"terms": {"total": y}}
    b = {"x": torch.randn(8, 3)}
    m = Net()
    for p in m.head.parameters():
        p.requires_grad_(False)
    r = TR.train_only_probe(m, b, None, "adapter")
    assert r["pass"] and r["n_trainable"] == 2 and r["control_nontrainable_grad_sum"] == 0.0
    for p in m.head.parameters():
        p.requires_grad_(True)                                                         # filter removed: the head trains too
    with pytest.raises(AssertionError):
        TR.train_only_probe(m, b, None, "adapter")
    for p in m.head.parameters():
        p.requires_grad_(False)
    m2 = copy.deepcopy(m)
    with pytest.raises(AssertionError):
        TR.train_only_probe(m2, b, None, "nonexistent")                                # no parameter starts with it
    m3 = copy.deepcopy(m)
    m3.adapter.weight.requires_grad_(False)                                            # a declared-trainable tensor that is frozen: the built set differs
    with pytest.raises(AssertionError):
        TR.train_only_probe(m3, b, None, "adapter")


def test_apply_thaw_refreeze_leave_the_prior_frozen():
    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.adapter = torch.nn.Linear(2, 2)
            s.head = torch.nn.Linear(2, 2)
            s.prior = torch.nn.Linear(2, 2)
            for p in s.prior.parameters():
                p.requires_grad_(False)
    m = Net()
    froze = TR.train_only_apply(m, "adapter")
    assert froze == ["head.weight", "head.bias"] and not any(n.startswith("prior") for n in froze)
    TR.train_only_thaw(m, froze)
    assert all(p.requires_grad for n, p in m.named_parameters() if not n.startswith("prior")) and not any(p.requires_grad for p in m.prior.parameters())
    TR.train_only_refreeze(m, froze)
    assert [n for n, p in m.named_parameters() if p.requires_grad] == ["adapter.weight", "adapter.bias"]


# ------------------------------------------------------------------------------------------------ K-B2 lineage (decision not in the draft card)
from test_v8f_dagger_train import pack, DAG, COMMON as DCOMMON  # noqa: E402,F401  (the DATA generator's synthetic bank fixture, reused unchanged)


def test_k_b2_reads_one_hop_through_a_train_only_checkpoint_and_nothing_else(pack):
    """The ADD176 arms run a DAgger bank generated by RH_s<b>; phase 2's init is phase 1's checkpoint, whose non-adapter weights are RH's bit for bit. K-B2 must accept exactly that hop, record it,
    and still refuse every other init (the earlier K-B2 test in test_v8f_dagger_train.py is the control for the plain refusal)."""
    out1, out2 = pack.root / "ta_p1", pack.root / "ta_p2"
    assert TR.main(["--out", str(out1), *DCOMMON, *DAG(pack, 0.1), "--train-only", "adapter", "--steps", "3"]) == 0       # phase 1: init = the bank's generator
    ck1 = out1 / "ckpt_last.pt"
    blob = torch.load(ck1, map_location="cpu", weights_only=False)
    assert blob["train_only"] == {"prefix": "adapter"} and blob["init_ckpt"]["sha256"] == sha(pack.ck)
    # phase 2 (the recipe's argv, only --init-ckpt moved): the gate passes and the record says HOW K-B2 was read
    assert TR.main(["--out", str(out2), *DCOMMON, *DAG(pack, 0.1, ck=ck1), "--selfcheck-only"]) == 0
    sc = json.loads((out2 / "selfcheck.json").read_text(encoding="utf-8"))
    kb2 = sc["info"]["dagger"]["kb2"]
    assert kb2["via_train_only_parent"] is True and kb2["parent_sha256"] == sha(pack.ck) and kb2["ckpt_sha256"] == sha(pack.ck) and kb2["init_ckpt_sha256"] == sha(ck1)
    ic = sc["info"]["init_ckpt"]
    assert ic["source_train_only"] == "adapter" and ic["source_init_sha256"] == sha(pack.ck) and ic["n_mismatch_after_load"] == 0
    # control 1: a train-only checkpoint whose PARENT is not the bank's generator is refused
    outx = pack.root / "ta_px"
    assert TR.main(["--out", str(outx), *DCOMMON, "--init-ckpt", str(pack.ck_other), "--train-only", "adapter", "--steps", "2"]) == 0
    with pytest.raises(SystemExit, match=r"K-B2: the bank was generated by checkpoint"):
        TR.main(["--out", str(pack.root / "ta_px2"), *DCOMMON, *DAG(pack, 0.1, ck=outx / "ckpt_last.pt"), "--selfcheck-only"])
    # control 2: a checkpoint that is NOT a train-only run's, whatever its parent, is refused as before
    with pytest.raises(SystemExit, match=r"K-B2: the bank was generated by checkpoint"):
        TR.main(["--out", str(pack.root / "ta_py"), *DCOMMON, *DAG(pack, 0.1, ck=pack.ck_other), "--selfcheck-only"])
    # control 3: a flag-off phase-1-shaped run (no --train-only) from the generator, then used as an init: refused (no lineage claimed)
    outz = pack.root / "ta_pz"
    assert TR.main(["--out", str(outz), *DCOMMON, *DAG(pack, 0.1), "--steps", "2"]) == 0
    assert "train_only" not in torch.load(outz / "ckpt_last.pt", map_location="cpu", weights_only=False)
    with pytest.raises(SystemExit, match=r"K-B2: the bank was generated by checkpoint"):
        TR.main(["--out", str(pack.root / "ta_pz2"), *DCOMMON, *DAG(pack, 0.1, ck=outz / "ckpt_last.pt"), "--selfcheck-only"])
