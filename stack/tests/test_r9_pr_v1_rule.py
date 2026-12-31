"""test_r9_pr_v1_rule.py -- the V1 rule evaluator (`stack/ops/r9e3_read/r9_pr_v1_rule.py`): every outcome of the sealed V1 table reachable on a synthetic input, the controls that must read
a known value, and the deliberate-regression arms that must go RED.  Pure JSON, CPU, no model."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[1] / "ops" / "r9e3_read"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))
import r9_pr_v1_rule as R  # noqa: E402


def row(kind):
    """kind: 'lower' (separated, delta<0) | 'higher' | 'none' (not separated) | 'nc' (not computable)."""
    if kind == "lower":
        return {"ok": True, "delta": -0.05, "lo": -0.08, "hi": -0.02, "separated": True}
    if kind == "higher":
        return {"ok": True, "delta": 0.05, "lo": 0.02, "hi": 0.08, "separated": True}
    if kind == "none":
        return {"ok": True, "delta": 0.001, "lo": -0.02, "hi": 0.02, "separated": False}
    return {"ok": False, "delta": None, "separated": None}


def evidence(fd_d="lower", fd_s="lower", fd_k="none", ade_d="none", ade_k="none", fdk_tss="none", drop=0.05, v0=(True, True)):
    seed = {"fd_vs_e3": {"TS-D": row(fd_d), "TS-S": row(fd_s), "K-DER": row(fd_k)}, "ade_vs_tss": {"TS-D": row(ade_d), "K-DER": row(ade_k)}, "fd_vs_tss": {"K-DER": row(fdk_tss)}}
    return {"schema": "r9-pr-v1-evidence-v1", "seeds": {"0": copy.deepcopy(seed), "1": copy.deepcopy(seed)},
            "o2": {"TS-D": {"mean_drop": drop}, "TS-S": {"mean_drop": 0.0}}, "v0": {"go_w1": v0[0], "go_w5": v0[1]}, "r2": {}, "fit_info_sha256": "x"}


def out(**kw):
    return R.evaluate(evidence(**kw))["outcome"]


def test_g_control_known_value():
    v = R.evaluate(evidence())
    assert v["outcome"] == "V1-G" and v["v2_form"] == "PR with lambda_z = 0" and v["go_to_thor_if_queue_reaches"] is True
    assert v["clauses"]["O2_signature"] is False and v["clauses"]["O2_mean_drop"] == 0.05 and v["clauses"]["O2_bar"] == 0.20


def test_m_via_o2_signature():
    assert out(drop=0.25) == "V1-M"


def test_m_via_ade_worse_than_tss():
    assert out(ade_d="higher") == "V1-M"


def test_n_neither_lowers_fd():
    assert out(fd_d="none", fd_s="none") == "V1-N"
    assert R.evaluate(evidence(fd_d="none", fd_s="none"))["go_to_thor_if_queue_reaches"] is None


def test_undefined_case_a_and_b_are_named_not_forced():
    v = R.evaluate(evidence(fd_d="lower", fd_s="none", drop=0.3))          # TS-D lowers FD but memorises, TS-S does not lower
    assert v["outcome"] == "V1-UNDEFINED" and v["reading"].startswith("case A") and v["amendment2_outcome"] == "V1-N"
    v = R.evaluate(evidence(fd_d="none", fd_s="lower"))                    # TS-S lowers, TS-D not, no signature
    assert v["outcome"] == "V1-UNDEFINED" and v["reading"].startswith("case B") and v["amendment2_outcome"] == "V1-M"


def test_both_seeds_must_hold():
    e = evidence()
    e["seeds"]["1"]["fd_vs_e3"]["TS-D"] = row("none")                       # TS-D fails FD at seed 1 -> not G; TS-S still lowers at both -> case B
    assert R.evaluate(e)["outcome"] == "V1-UNDEFINED"
    e["seeds"]["1"]["fd_vs_e3"]["TS-S"] = row("none")
    assert R.evaluate(e)["outcome"] == "V1-N"


def test_k_der_invalid():
    assert out(ade_k="lower") == "V1-INVALID"
    assert out(fdk_tss="lower") == "V1-INVALID"
    assert out(ade_k="higher") == "V1-G"                                   # K-DER worse than TS-S is what a valid probe does


def test_incomplete_never_a_pass():
    e = evidence()
    e["seeds"]["0"]["fd_vs_e3"]["TS-D"] = row("nc")
    e["seeds"]["0"]["fd_vs_e3"]["TS-S"] = row("nc")
    assert R.evaluate(e)["outcome"] == "V1-INCOMPLETE"
    e = evidence()
    e["o2"]["TS-D"] = {"mean_drop": None}
    assert R.evaluate(e)["outcome"] == "V1-INCOMPLETE"


def test_go_no_go_needs_v0():
    v = R.evaluate(evidence(v0=(False, False)))
    assert v["outcome"] == "V1-G" and v["go_to_thor_if_queue_reaches"] is False
    assert R.evaluate(evidence(v0=(False, True)))["go_to_thor_if_queue_reaches"] is True


def test_refusals():
    e = evidence()
    e["bars"] = {"O2": 0.9}
    with pytest.raises(R.Refused):
        R.evaluate(e)
    e = evidence()
    e["o2"]["TS-D"]["O2_bar"] = 0.9
    with pytest.raises(R.Refused):
        R.evaluate(e)
    e = evidence()
    del e["seeds"]["1"]
    with pytest.raises(R.Refused):
        R.evaluate(e)
    e = evidence()
    e["seeds"]["0"]["fd_vs_e3"]["TS-D"] = {"ok": True, "delta": -0.05, "lo": -0.02, "hi": 0.02, "separated": True}      # flag contradicts its interval
    with pytest.raises(R.Refused):
        R.evaluate(e)


def test_regression_arm_bar_is_live(monkeypatch):
    """DELIBERATE REGRESSION: the O2 bar is read from the module constant. drop 0.25 is a signature at the sealed 0.20 (-> V1-M); moving the constant to 0.30 must flip it (-> V1-G)."""
    assert out(drop=0.25) == "V1-M"
    monkeypatch.setattr(R, "O2_BAR", 0.30)
    assert out(drop=0.25) == "V1-G"        # RED if the evaluator ignored the constant (it would still say V1-M)


def test_regression_arm_flag_is_rederived_not_trusted():
    """A hand-set 'separated_better' claim cannot make a non-separated row a lowering."""
    e = evidence(fd_d="none")
    for s in "01":
        e["seeds"][s]["fd_vs_e3"]["TS-D"]["separated_better"] = True
    assert R.evaluate(e)["clauses"]["TS-D_FD_lower_than_E3_both_seeds"] is False


def test_cli_roundtrip(tmp_path):
    p = tmp_path / "e.json"
    p.write_text(json.dumps(evidence(drop=0.4)))
    assert R.main(["--evidence", str(p), "--out-dir", str(tmp_path / "o")]) == 0
    assert json.loads((tmp_path / "o" / "V1_VERDICT.json").read_text())["outcome"] == "V1-M"
    p.write_text(json.dumps(evidence(fd_d="lower", fd_s="none", drop=0.4)))
    assert R.main(["--evidence", str(p), "--out-dir", str(tmp_path / "o2")]) == 1
