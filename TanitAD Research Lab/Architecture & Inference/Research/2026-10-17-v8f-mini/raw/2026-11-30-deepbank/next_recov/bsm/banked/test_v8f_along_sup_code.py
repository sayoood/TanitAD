"""PREREG_L2_BSM (H-ST-BSM-1): ``--along-sup-code {any, own}`` in ``stack/scripts/v8f_mini_train.py`` -- the along head's supervised term counts, at ``own``, only the rows where the code O READ in that loss call
equals T's OWN code in that call (the teacher-forced rows of T are left out). Reachability, hop by hop:

  argv --along-sup-code -> make_along_sup -> AlongSupCode (wrappers on run_t / run_o of the LIVE model) -> bad_along_sup (declared vs built) -> the loop's asup.add -> mask = ok AND own_row -> along_sup_term -> total -> backward
  (+ the log key along_sup_tf, the lever record, and the G-LIVE probe ``along_sup_code_probe``)

  (a) at ``any`` the stage IS B-s's class and a real trainer run equals tree_bs's, log line for log line (bit for bit), and its loss / gradients equal the unmasked term's
  (b) at ``own`` with p_gt 0.5 the mask equals an independent own-row classification exactly, removes >= 1 swapped row and keeps >= 1
  (c) at ``own`` with p_gt 0.0 no row is teacher-forced: the term equals ``any``'s exactly
  (d) the head gets a non-zero gradient from the masked term; a parameter it cannot reach reads exactly 0.0
  (e) every refusal of the brief is listed by ``bad_along_sup``
  (f) the probe passes on a correct model and FAILS when the mask is replaced by all-True
  (g) end to end through ``main``: along_sup_tf in the log, the lever record, the probe in selfcheck.json
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "stack", REPO / "taniteval", REPO / "stack" / "scripts", REPO / "stack" / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import v8f_mini_train as TR  # noqa: E402
import test_v8f_dagger_train as DT  # noqa: E402  (the DAgger fixtures)
from test_v8f_along_sup import _model_with_head, _gate_args, _Dag, _built, _run_trainer, HEAD_KEYS  # noqa: E402,F401  (helpers only: pytest collects nothing from these names)

pack = DT.pack                                                    # the module fixture, re-exported (pytest resolves fixtures by name in THIS module)
torch.set_num_threads(1)
BS_TRAIN = Path(os.environ.get("BS_TRAIN", "F:/TanitAD-scratch/rollhist/deepbank/tree_bs/stack/scripts/v8f_mini_train.py"))
OWN_TRAIN = REPO / "stack" / "scripts" / "v8f_mini_train.py"
SEEDS = tuple(range(8))


def _prep(pack_, n=24):
    model, cfg = _model_with_head(pack_)
    _, b, _, dag = DT.probe_parts(pack_, p=1.0, n=n)
    v_log = b["kin3"][:, 0].float().clone()
    b2 = dag.apply(b, 0)
    y, ok = TR.along_sup_labels(v_log, b2, "swap", dag.last["sel"])
    return model, cfg, b2, y, ok, dag.last["sel"].bool()


def _classify(model, b, p_gt, seed):
    """An INDEPENDENT own-row classification on a deep copy (the way code_mix_probe reads it): True where the row is unlabelled, or read exactly T's own code and not the label code."""
    m = copy.deepcopy(model)
    cap = {}
    t0 = m.run_t

    def run_t(*a, **k):
        o = t0(*a, **k)
        cap["own"] = m._code_pred(o).detach().clone()
        return o
    m.run_t = run_t
    torch.manual_seed(1234)
    with torch.no_grad():
        out = m._forward(b, p_gt, True, torch.Generator().manual_seed(seed))
        gt = m._code_gt(b["lab_t"])
    read, own = out["code"], cap["own"]
    has = b["lab_t"]["has"].bool()
    return ~has | ((read == own).all(-1) & ~(read == gt).all(-1)), has


def _stage_run(model, b, p_gt, seed, code="own"):
    st = TR.AlongSupCode(1.0, "swap", code).attach(model)
    st.clear()
    torch.manual_seed(1234)
    with torch.no_grad():
        model._forward(b, p_gt, True, torch.Generator().manual_seed(seed))
    return st


# ------------------------------------------------------------------------------------------------ flags
def test_flag_exists_defaults_to_any_and_has_a_gate_entry():
    a = TR.build_parser().parse_args(["--out", "x"])
    assert a.along_sup_code == "any" and TR.ALONG_SUP_CODES == ("any", "own")
    dests = {act.dest for act in TR.build_parser()._actions if act.dest != "help"}
    assert "along_sup_code" in dests and dests == set(TR.FLAG_CHECKS)
    assert TR.FLAG_CHECKS["along_sup_code"] == "alongsup:along_sup_code" and "along_sup_code" in TR.WM_ONLY_DEFAULT_DESTS
    with pytest.raises(SystemExit):
        TR.build_parser().parse_args(["--out", "x", "--along-sup-code", "bogus"])


# ------------------------------------------------------------------------------------------------ (a) any == B-s
def test_a_any_builds_the_bs_class_and_its_loss_and_gradients_are_the_unmasked_terms(pack):
    a = _gate_args(["--along-head", "on", "--w-along-sup", "0.5"])
    st0 = TR.make_along_sup(a)
    assert type(st0) is TR.AlongSup and st0.built_levers() == {"w_along_sup": 0.5, "along_sup_windows": "swap"}, "at any the stage is B-s's own class and its lever record is B-s's"
    a_own = _gate_args(["--along-head", "on", "--w-along-sup", "0.5", "--along-sup-code", "own"])
    assert type(TR.make_along_sup(a_own)) is TR.AlongSupCode and TR.make_along_sup(a_own).built_levers() == {"w_along_sup": 0.5, "along_sup_windows": "swap", "along_sup_code": "own"}
    model, cfg, b2, y, ok, sel = _prep(pack)
    grads = []
    for _ in range(2):                                                                       # the stage run twice from the same seed vs the term written out by hand
        model.zero_grad(set_to_none=True)
        st = TR.make_along_sup(a).attach(model)
        st.clear()
        torch.manual_seed(5)
        T = model.loss(b2, p_gt=0.5, gen=torch.Generator().manual_seed(7))["terms"]
        T2 = st.add(T, y, ok)
        T2["total"].backward()
        grads.append((float(T2["total"]), {k: p_.grad.clone() for k, p_ in model.named_parameters() if p_.grad is not None}))
        st.detach()
    assert grads[0][0] == grads[1][0] and grads[0][1].keys() == grads[1][1].keys() and all(torch.equal(grads[0][1][k], grads[1][1][k]) for k in grads[0][1])
    model.zero_grad(set_to_none=True)
    hook = TR.AlongSup(0.5, "swap").attach(model)
    hook.clear()
    torch.manual_seed(5)
    T = model.loss(b2, p_gt=0.5, gen=torch.Generator().manual_seed(7))["terms"]
    by_hand = T["total"] + 0.5 * TR.along_sup_term(hook.cap[0], y, ok)                        # the unmasked B-s term, written out
    by_hand.backward()
    assert float(by_hand) == grads[0][0], "any: the total is the unmasked B-s total, bit for bit"
    assert all(torch.equal(p_.grad, grads[0][1][k]) for k, p_ in model.named_parameters() if p_.grad is not None), "any: every gradient is the unmasked B-s gradient, bit for bit"
    hook.detach()


@pytest.mark.skipif(not BS_TRAIN.exists(), reason="tree_bs's trainer is not on this machine")
def test_a_any_run_equals_the_tree_bs_run_log_line_for_log_line(pack, tmp_path):
    common = ["--steps", "3", *DT.DAG(pack, p=0.5), "--along-head", "on", "--dagger-label", "human", "--w-along-sup", "1.0", "--along-sup-windows", "swap"]
    log_bs = _run_trainer(BS_TRAIN, tmp_path / "bs", common)
    log_bsm = _run_trainer(OWN_TRAIN, tmp_path / "bsm", [*common, "--along-sup-code", "any"])
    strip = lambda L: [{k: v for k, v in r.items() if k not in ("sec", "along_sup_tf")} for r in L]                    # noqa: E731
    assert len(log_bs) == len(log_bsm) == 3
    assert strip(log_bs) == strip(log_bsm), "any: every logged number (the total and the grad norm included) is tree_bs's, bit for bit"
    assert all(r["along_sup_tf"] == 0 for r in log_bsm) and not any("along_sup_tf" in r for r in log_bs), "along_sup_tf is 0 at any, on lever-ON runs only"
    lv_bs, lv_bsm = (json.loads((tmp_path / n / "summary.json").read_text(encoding="utf-8"))["levers"]["along_sup"] for n in ("bs", "bsm"))
    assert lv_bs == lv_bsm == {"w_along_sup": 1.0, "along_sup_windows": "swap"}


# ------------------------------------------------------------------------------------------------ (b) the mask
def test_b_own_mask_equals_the_independent_own_row_classification_and_removes_and_keeps_swapped_rows(pack):
    model, cfg, b2, y, ok, sel = _prep(pack)
    removed = kept = 0
    for seed in SEEDS:
        want, has = _classify(model, b2, 0.5, seed)
        st = _stage_run(model, b2, 0.5, seed)
        got = st.own_row()
        assert torch.equal(got, want), f"seed {seed}: the mask is not the own-row classification"
        removed += int((ok & ~got).sum())
        kept += int((ok & got).sum())
        st.detach()
    assert removed >= 1 and kept >= 1, f"the mask must remove >= 1 swapped row and keep >= 1 (removed {removed}, kept {kept})"
    assert not any(n in model.__dict__ for n in ("run_t", "run_o")), "detach removes both wrappers"


def test_b_add_reports_the_removed_rows_and_masks_the_term(pack):
    model, cfg, b2, y, ok, sel = _prep(pack)
    for seed in SEEDS:
        st = TR.AlongSupCode(1.0, "swap", "own").attach(model)
        st.clear()
        torch.manual_seed(1234)
        T = model.loss(b2, p_gt=0.5, gen=torch.Generator().manual_seed(seed))["terms"]
        own = st.own_row().clone()
        dv = st.cap[0].detach().clone()
        T2 = st.add(T, y, ok)
        assert st.last_tf == int((ok & ~own).sum())
        assert float(T2["along_sup"]) == float(TR.along_sup_term(dv, y, ok & own))
        st.detach()


def test_b_the_wrappers_demand_exactly_one_capture_of_each(pack):
    model, cfg, b2, y, ok, sel = _prep(pack)
    st = TR.AlongSupCode(1.0, "swap", "own").attach(model)
    st.clear()
    with pytest.raises(RuntimeError, match="ZZALONGSUPCODE-NOT-REACHEDZZ"):
        st.own_row()                                                                          # nothing captured yet
    torch.manual_seed(1234)
    with torch.no_grad():
        model._forward(b2, 0.5, True, torch.Generator().manual_seed(3))
        model._forward(b2, 0.5, True, torch.Generator().manual_seed(4))                       # a second loss call without a clear
    with pytest.raises(RuntimeError, match="ZZALONGSUPCODE-NOT-REACHEDZZ"):
        st.own_row()
    st.detach()


# ------------------------------------------------------------------------------------------------ (c) p_gt 0: nothing is teacher-forced
def test_c_at_p_gt_zero_own_equals_any_exactly(pack):
    model, cfg, b2, y, ok, sel = _prep(pack)
    st = TR.AlongSupCode(1.0, "swap", "own").attach(model)
    st.clear()
    torch.manual_seed(1234)
    T = model.loss(b2, p_gt=0.0, gen=torch.Generator().manual_seed(7))["terms"]
    assert bool(st.own_row().all()), "p_gt 0: every row reads T's own code"
    dv = st.cap[0].detach().clone()
    T2 = st.add(T, y, ok)
    assert st.last_tf == 0
    assert torch.equal(T2["along_sup"], TR.along_sup_term(dv, y, ok)), "own at p_gt 0 is the unmasked term, exactly"
    st.detach()


# ------------------------------------------------------------------------------------------------ (d) gradients
def test_d_the_head_gets_a_nonzero_gradient_from_the_masked_term_and_an_unreachable_parameter_reads_zero(pack):
    model, cfg, b2, y, ok, sel = _prep(pack)
    for seed in SEEDS:
        model.zero_grad(set_to_none=True)
        st = TR.AlongSupCode(1.0, "swap", "own").attach(model)
        st.clear()
        torch.manual_seed(1234)
        model.loss(b2, p_gt=0.5, gen=torch.Generator().manual_seed(seed))
        m = ok & st.own_row()
        if not bool(m.any()):
            st.detach()
            continue
        term = TR.along_sup_term(st.cap[0], y, m)
        assert float(term) > 0.0
        term.backward()
        named = dict(model.named_parameters())
        for k in HEAD_KEYS:
            g = named[k].grad
            assert g is not None and float(g.abs().sum()) > 0.0, f"{k}: no gradient from the masked term"
        for k in ("head_o.2.weight", "head_o.2.bias"):
            g = named[k].grad
            assert g is None or float(g.abs().sum()) == 0.0, f"{k} must read exactly 0.0"
        model.zero_grad(set_to_none=True)                                                    # control: an all-false mask reads exactly 0.0 term and 0.0 head gradient
        st.clear()
        torch.manual_seed(1234)
        model.loss(b2, p_gt=0.5, gen=torch.Generator().manual_seed(seed))
        t0 = TR.along_sup_term(st.cap[0], y, torch.zeros_like(ok))
        assert float(t0) == 0.0
        t0.backward()
        assert all(named[k].grad is None or float(named[k].grad.abs().sum()) == 0.0 for k in HEAD_KEYS)
        st.detach()
        return
    pytest.fail("no draw left a swapped own row to carry the term")


# ------------------------------------------------------------------------------------------------ (e) refusals
OWN = ["--along-head", "on", "--w-along-sup", "0.5", "--along-sup-code", "own"]


def _bad(extra, with_head=True, dag=None, stage="make"):
    a, m, _ = _built(extra, with_head, dag or _Dag())
    s = TR.make_along_sup(a) if stage == "make" else stage
    return TR.bad_along_sup(a, s, m, dag or _Dag())


def test_e_each_refusal_is_listed_and_the_control_passes():
    assert _bad(OWN) == [], "the control: own beside W 0.5, the default schedule, o_interface full, code_mix whole"
    assert any("--along-sup-code own declared with --w-along-sup 0" in x for x in _bad(["--along-head", "on", "--along-sup-code", "own"])), "own with W 0"
    assert any("p_gt schedule constant at 0" in x for x in _bad([*OWN, "--p-gt-start", "0.0", "--p-gt-end", "0.0"])), "own with p_gt constant 0"
    assert not any("p_gt schedule constant" in x for x in _bad([*OWN, "--p-gt-start", "0.0", "--p-gt-end", "0.2"])), "a schedule that reaches > 0 is allowed"
    assert any("--o-interface cut" in x for x in _bad([*OWN, "--o-interface", "cut"])), "own with o_interface cut"
    assert any("--code-mix kind" in x for x in _bad([*OWN, "--code-mix", "kind"])), "own with code_mix kind"
    a, _, _ = _built(OWN, True, _Dag())
    assert any("lever along_sup_code: declared own but built any" in x for x in _bad(OWN, stage=TR.AlongSup(0.5, "swap"))), "declared own, a B-s stage built"
    a2, _, _ = _built(["--along-head", "on", "--w-along-sup", "0.5"], True, _Dag())
    assert any("lever along_sup_code: declared any but built own" in x for x in _bad(["--along-head", "on", "--w-along-sup", "0.5"], stage=TR.AlongSupCode(0.5, "swap", "own"))), "declared any, a masked stage built"


def test_e_the_real_trainer_refuses_own_without_a_weight(tmp_path, pack):
    with pytest.raises(SystemExit, match="ZZDVB-REFUSEDZZ"):
        TR.main(["--out", str(tmp_path / "r1"), *DT.COMMON, "--steps", "1", *DT.DAG(pack, p=0.5), "--along-head", "on", "--along-sup-code", "own"])


# ------------------------------------------------------------------------------------------------ (f) the probe
def test_f_the_probe_passes_on_a_correct_model_and_fails_when_the_mask_is_all_true(pack, monkeypatch):
    model, cfg, b2, y, ok, sel = _prep(pack)
    res = TR.along_sup_code_probe(model, b2, cfg)
    assert res["n_own_rows"] >= 1 and res["n_label_rows"] >= 1 and res["max_abs_term_diff"] <= 1e-6
    monkeypatch.setattr(TR.AlongSupCode, "own_row", lambda self: torch.ones(self.cap_read[0].shape[0], dtype=torch.bool))
    with pytest.raises(AssertionError, match="mask is not True exactly"):
        TR.along_sup_code_probe(model, b2, cfg)


# ------------------------------------------------------------------------------------------------ (g) end to end
def test_g_end_to_end_the_tf_key_the_levers_and_the_probe(pack, tmp_path):
    out = tmp_path / "own"
    assert TR.main(["--out", str(out), *DT.COMMON, "--steps", "4", *DT.DAG(pack, p=0.5), "--along-head", "on", "--w-along-sup", "1.0", "--along-sup-windows", "swap", "--along-sup-code", "own", "--lr", "1e-3"]) == 0
    log = DT._log(out)
    assert all("along_sup_tf" in r and "along_sup_n" in r and math.isfinite(r["along_sup"]) for r in log)
    assert sum(r["along_sup_tf"] for r in log) > 0, "at p_gt 1.0 -> 0.2 some swapped rows are teacher-forced and removed"
    for fname in ("summary.json", "selfcheck.json"):
        lv = json.loads((out / fname).read_text(encoding="utf-8"))["levers"]
        assert lv["along_sup"] == {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}, fname
    sc = json.loads((out / "selfcheck.json").read_text(encoding="utf-8"))
    assert sc["along_sup_code_probe"]["n_own_rows"] >= 1 and sc["along_sup_code_probe"]["n_label_rows"] >= 1
