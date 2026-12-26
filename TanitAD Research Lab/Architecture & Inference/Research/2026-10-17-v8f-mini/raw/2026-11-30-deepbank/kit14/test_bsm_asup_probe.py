"""test_bsm_asup_probe.py -- CPU, the trainer's own synthetic fixtures (tree_bsm/stack/tests: test_v8f_dagger_train's pack, test_v8f_along_sup's model builder): the along_sup_probe (kit14/bsm_asup.py) that the GPU smoke runs on
the REAL argv's model / probe batch / bank, exercised here on the fixture world, and judged by the checker's own rule (bsm_asup_problems). Control green in the same breath as every mutant. Run as a WHOLE FILE, with
PYTHONPATH = tree_bsm/stack;tree_bsm/stack/scripts;tree_bsm/taniteval (the chain sets nothing: this file inserts them itself). Nothing trains and nothing is written outside pytest's basetemp."""
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.dont_write_bytecode = True
KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
TREE = Path("F:/TanitAD-scratch/rollhist/deepbank/tree_bsm")
for p in (str(TREE / "stack" / "tests"), str(TREE / "taniteval"), str(TREE / "stack" / "scripts"), str(TREE / "stack"), KIT14, "F:/TanitAD-scratch/rollhist/lever3/kit"):
    if p not in sys.path:
        sys.path.insert(0, p)
import test_v8f_along_sup as AS  # noqa: E402  (the trainer's own tests for the term: _model_with_head)
import test_v8f_dagger_train as DT  # noqa: E402  (the DAgger fixtures: a trainer-written checkpoint, a bank, the synthetic world)
import v8f_mini_train as TR  # noqa: E402
import bsm_asup  # noqa: E402

pack = DT.pack                                                       # the module fixture, re-exported (pytest resolves fixtures by name in THIS module)
torch.set_num_threads(1)
assert os.path.realpath(TR.__file__).replace("\\", "/").startswith(os.path.realpath(TREE).replace("\\", "/") + "/stack/"), TR.__file__
SHA = "ab" * 32


@pytest.fixture(scope="module")
def ck():
    spec = importlib.util.spec_from_file_location("chk_bsm_asup_test", KIT14 + "/dscale10k_check_bsm.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    spec.loader.exec_module(m)
    return m


def record(probe, lc, w=1.0, windows="swap"):
    return {"schema": "bsm-asup-v1", "arm": "BSM_s0", "mode": "real", "selfcheck_sha256": SHA, "w": w, "windows": windows, "probe": probe, "label_check": lc}


def run(pack_, w=1.0, windows="swap", steps=6):
    model, _ = AS._model_with_head(pack_)
    _, b, _, dag = DT.probe_parts(pack_, p=1.0, n=24)
    return bsm_asup.along_sup_probe(TR, torch, model, b, dag, w, windows, steps=steps)


def test_green_swap_windows_judged_by_the_checkers_own_rule(pack, ck):
    probe, lc = run(pack)
    assert ck.bsm_asup_problems(record(probe, lc), "BSM_s0", SHA) == [], (probe, lc)
    assert probe["n_swapped"] > 1 and probe["term"] > 0.0 and probe["term_logged"] is True and probe["n_ok_rows"] == probe["n_swapped"]
    assert probe["head_grad_term_only"] > 0.0 and probe["n_head_params_zero_grad"] == 0
    assert probe["control_prior_grad"] == 0.0 and probe["control_head_o2_grad"] == 0.0 and probe["zero_mask_term"] == 0.0 and probe["zero_mask_head_grad"] == 0.0
    assert probe["n_control_params"]["prior"] > 0 and probe["n_control_params"]["head_o.2"] == 2 and probe["n_control_params"]["along_head"] == 4, "the controls must name parameters that exist"
    assert lc["n"] > 0 and lc["max_abs_diff"] <= 1e-5 and lc["median_abs_dv_tgt"] > 0.0 and np.isfinite(lc["mean_dv_tgt"])
    assert abs(probe["total_minus_total_without"] - 1.0 * probe["term"]) <= 1e-4 * (1 + probe["term"])


def test_green_all_windows_and_another_weight(pack, ck):
    probe, lc = run(pack, w=0.25, windows="all")
    assert probe["n_ok_rows"] == probe["n_rows"] > probe["n_swapped"], "windows all: every finite row is in the mask"
    assert abs(probe["total_minus_total_without"] - 0.25 * probe["term"]) <= 1e-4 * (1 + probe["term"])
    c = ck.BSM_W, ck.BSM_K
    try:
        ck.BSM_W, ck.BSM_K = "0.25", "all"
        assert ck.bsm_asup_problems(record(probe, lc, 0.25, "all"), "BSM_s0", SHA) == []
    finally:
        ck.BSM_W, ck.BSM_K = c


def test_mutants_are_refused_with_a_green_control(pack, ck, monkeypatch):
    probe, lc = run(pack)
    assert ck.bsm_asup_problems(record(probe, lc), "BSM_s0", SHA) == []                                   # control, same breath
    # M1 the loss line deleted: the term is logged but never reaches the total
    monkeypatch.setattr(TR.AlongSup, "add", lambda self, T, y, ok: ({**T, "along_sup": TR.along_sup_term(self.cap.pop(), y, ok).detach()}))
    p1, l1 = run(pack)
    assert ck.bsm_asup_problems(record(p1, l1), "BSM_s0", SHA), "a term that never reaches the total was not refused"
    monkeypatch.undo()
    # M2 the term cut from the head's graph: no gradient reaches along_head.*
    orig = TR.along_sup_term
    monkeypatch.setattr(TR, "along_sup_term", lambda dv, y, ok: orig(dv.detach().requires_grad_(), y, ok))
    p2, l2 = run(pack)
    r = ck.bsm_asup_problems(record(p2, l2), "BSM_s0", SHA)
    assert r and p2["head_grad_term_only"] == 0.0, r
    monkeypatch.undo()
    # M3 the label's sign flipped
    orig_l = TR.along_sup_labels

    def flipped(v, b, windows, sel=None):
        y, ok = orig_l(v, b, windows, sel)
        return -y, ok
    monkeypatch.setattr(TR, "along_sup_labels", flipped)
    p3, l3 = run(pack)
    assert ck.bsm_asup_problems(record(p3, l3), "BSM_s0", SHA) and l3["max_abs_diff"] > 1e-5
    monkeypatch.undo()
    # M4 the logged speed lost (the label read from the post-stage batch twice: logged minus logged = 0 on every row)
    monkeypatch.setattr(TR, "along_sup_labels", lambda v, b, windows, sel=None: orig_l(b["kin3"][:, 0].float(), b, windows, sel))
    p4, l4 = run(pack)
    assert ck.bsm_asup_problems(record(p4, l4), "BSM_s0", SHA), "a label that is zero on swapped rows was not refused"
    monkeypatch.undo()
    # M5 no row swapped
    p5, l5 = run(pack, steps=0)
    assert ck.bsm_asup_problems(record(p5, l5), "BSM_s0", SHA) and p5["n_swapped"] == 0
    # M6 a mask that is all-true under swap windows (the unswapped rows' zero label leaks in)
    monkeypatch.setattr(TR, "along_sup_labels", lambda v, b, windows, sel=None: orig_l(v, b, "all", sel))
    p6, l6 = run(pack)
    assert ck.bsm_asup_problems(record(p6, l6), "BSM_s0", SHA), "an all-rows mask under swap windows was not refused"
    monkeypatch.undo()
    # control again after the undo
    p7, l7 = run(pack)
    assert ck.bsm_asup_problems(record(p7, l7), "BSM_s0", SHA) == []


def test_the_bank_side_of_the_label_check_is_independent_of_the_trainers_label_path(pack):
    """the probe's expected value reads bank.a['kin3'][record_idx, 0] and the batch's logged kin3 BEFORE the swap; it never calls along_sup_labels or reads the post-swap batch"""
    import inspect
    src = inspect.getsource(bsm_asup.along_sup_probe)
    own = [ln for ln in src.splitlines() if ln.strip().startswith("own64 =")]
    exp = [ln for ln in src.splitlines() if ln.strip().startswith("exp =")]
    assert len(own) == 1 and len(exp) == 1 and "bank.a[" in own[0] and "kin3" in own[0] and "v_log[rows]" in exp[0]
    assert "along_sup_labels" not in own[0] + exp[0] and "b2" not in own[0] + exp[0]
