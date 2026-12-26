"""BOX1-LEVER (PREREG_BOX1_LEVER_2026-11-30, H-R9-BOX1-LEVER-1): the four BX arms' verdict specs in ``r9_e1_verdict.py``.

KNOWN ANSWERS (literal rows through ``judge`` -- the function the CLI calls), per arm, vs C0, the PREREG's numbering:
  (1) boxes_per_object_noNMS separated LOWER and beyond 2 x floor; (2) ap2m_all separated HIGHER, beyond 2 x floor AND by >= +0.07;
  (3) VETO: any AP row (ap2m_all / 0_20 / 20_40 / 40_60 / 20_60, ap1m_all) separated worse beyond 2 x floor; (4) tp_class_acc separated worse beyond 2 x floor.
  A row separated worse INSIDE 2 x floor does not veto; a non-AP, non-class row (a map row, dx) separated worse does NOT veto a BX arm (the veto is scoped to the PREREG);
  the veto keys add nothing to any other arm's clause 3 (``table_keys``).
DELIBERATE REGRESSION: (a) a synthetic arm that misses each bar must DROP naming that clause; (b) the verdict SOURCE with each bar's check removed (mutate, do not inspect)
  must make the matching case go RED.
READ GATE: BXDNL6 is REFUSED unless BXDN and BXL6 verdict files (vs C0, status OK) both carry prereg clause 1 PASS.
"""
import json
import sys
from pathlib import Path

import pytest

_STACK = Path(__file__).resolve().parents[1]
for _p in (_STACK / "scripts", _STACK / "ops" / "r9e1_read", Path(__file__).resolve().parent):
    sys.path.insert(0, str(_p))
import r9_e1_verdict as V                                # noqa: E402
import test_r9_e1_verdict as TV                          # noqa: E402  (the literal-row helpers + the end-to-end Rig)

BX = ("BXDN", "BXL6", "BXDNL6", "BXQ")
AP_KEYS = tuple(k for k, _ in V.BX_AP_VETO)


def _floor():
    """The test floor with ap2m_all 0.330 -> 0.335 (floor 0.005, 2 x floor 0.010) so the +0.07 margin, not 2 x floor, is what binds clause 2."""
    return TV.base_floor(ap2m_all=TV.frow("ap2m_all", 0.330, 0.335))


def _win(fl, boxes=-0.75, ap2=0.075):
    """A pair that clears every bar: boxes / object -0.75 (floor 0.25, 2 x floor 0.5, lower is better), AP@2 m +0.075 (>= +0.07, > 2 x 0.005)."""
    p = TV.with_delta(TV.neutral(fl), "boxes_per_object_noNMS", boxes)
    return TV.with_delta(p, "ap2m_all", ap2)


def _cl(v):
    return sorted(f["clause"] for f in v["failing_clauses"])


# ------------------------------------------------------------------------------------------------------------------ the spec table
@pytest.mark.parametrize("arm", BX)
def test_spec_shape_and_defaults(arm):
    s = V.ARMS[arm]
    assert s["kind"] == "lever" and s["ref"] == "C0" and s["allowed"] == ("C0",) and s["scheme"] == "prereg4"
    prim = [m for m in s["metrics"] if m["role"] == "primary"]
    assert [m["keys"] for m in prim] == [("boxes_per_object_noNMS",)] and prim[0]["better"] == "lower" and prim[0]["clause"] == 1
    bar = [m for m in s["metrics"] if m["role"] == "bar"]
    assert [(m["keys"], m["margin"], m["clause"]) for m in bar] == [(("ap2m_all",), 0.07, 2)]
    vetoes = [m for m in s["metrics"] if m["role"] == "veto"]
    assert {m["keys"][0] for m in vetoes if m["clause"] == 3} == {"ap2m_all", "ap2m_0_20", "ap2m_20_40", "ap2m_40_60", "ap2m_20_60", "ap1m_all"}
    assert [m["keys"] for m in vetoes if m["clause"] == 4] == [("tp_class_acc",)]
    assert V.resolve_ref(arm, None) == "C0" and V.main(["ref", "--arm", arm]) == 0
    with pytest.raises(V.Refused):
        V.resolve_ref(arm, "B3")
    assert V.resolve_ref("BX-DN", None) == "C0" and V.canonical_arm("BX-DNL6") == "BXDNL6" and V.canonical_arm("B3") == "B3"
    assert set(V.BX_ALIASES.values()) == set(BX)


def test_argv_flags_match_the_argv_files_and_the_veto_keys_touch_no_other_arm():
    flags = {a: V.ARMS[a]["argv_flags"] for a in BX}
    assert flags == {"BXDN": ("--r9-box-dn",), "BXL6": ("--r9-box-layers",), "BXDNL6": ("--r9-box-dn", "--r9-box-layers"), "BXQ": ("--r9-box-quality",)}
    assert "tp_class_acc" not in V.table_keys() and "tp_class_acc" not in V.clause3_scope()         # the arm-scoped veto does not widen anyone else's clause 3
    fl = TV.base_floor()
    good = TV.with_delta(TV.neutral(fl), "dx_0_40_mean", -0.75)
    assert V.judge("B1", "C0", fl, TV.with_delta(good, "tp_class_acc", -0.625))["verdict"] == "KEEP"   # B1 is not vetoed by the class row (unchanged)


# ------------------------------------------------------------------------------------------------------------------ the four clauses, literal
@pytest.mark.parametrize("arm", BX)
def test_clean_win_keeps_with_all_four_clauses_passing(arm):
    fl = _floor()
    v = V.judge(arm, "C0", fl, _win(fl))
    assert v["verdict"] == "KEEP" and v["failing_clauses"] == [] and v["not_computable"] == [], (v["failing_clauses"], v["not_computable"])
    assert {n: c["pass"] for n, c in v["bx_clauses"].items()} == {"1": True, "2": True, "3": True, "4": True}
    assert v["bx_clauses"]["2"]["gain"] == pytest.approx(0.075) and v["bx_clauses"]["2"]["margin"] == 0.07


@pytest.mark.parametrize("arm", BX)
def test_clause1_boxes_per_object_must_be_separated_lower_and_beyond_2x_floor(arm):
    fl = _floor()
    for label, p in (("not separated", TV.with_delta(_win(fl), "boxes_per_object_noNMS", -0.75, separated=False)),
                     ("inside 2 x floor (-0.5 is exactly 2 x)", TV.with_delta(_win(fl), "boxes_per_object_noNMS", -0.5)),
                     ("wrong direction (more duplicates)", TV.with_delta(_win(fl), "boxes_per_object_noNMS", +0.75))):
        v = V.judge(arm, "C0", fl, p)
        assert v["verdict"] == "DROP" and _cl(v) == [1], (label, _cl(v))
        assert v["bx_clauses"]["1"]["pass"] is False and v["bx_clauses"]["2"]["pass"] is True


@pytest.mark.parametrize("arm", BX)
def test_clause2_ap2m_needs_the_plus_007_margin_and_separation_and_2x_floor(arm):
    fl = _floor()
    cases = ((0.0699, True, 2, "one ulp-ish under the margin"), (0.05, True, 2, "beyond 2 x floor but under +0.07"), (0.075, False, 2, "not separated"),
             (0.009, True, 2, "inside 2 x floor"), (-0.2, True, 2, "wrong direction"), (0.07, True, None, "exactly the margin passes"), (0.5, True, None, "far over"))
    for delta, sep, bad, label in cases:
        v = V.judge(arm, "C0", fl, TV.with_delta(_win(fl, ap2=0.0), "ap2m_all", delta, separated=sep))
        if bad == 2:
            assert 2 in _cl(v) and v["bx_clauses"]["2"]["pass"] is False, label
        else:
            assert 2 not in _cl(v) and v["bx_clauses"]["2"]["pass"] is True, label
    v = V.judge(arm, "C0", fl, TV.with_delta(_win(fl, ap2=0.0), "ap2m_all", 0.05))
    assert v["bx_clauses"]["2"]["meets_margin"] is False and v["bx_clauses"]["2"]["exceeds_2x_floor"] is True        # the margin is what failed, not the floor


@pytest.mark.parametrize("arm", BX)
@pytest.mark.parametrize("key", AP_KEYS)
def test_clause3_every_ap_row_vetoes_when_separated_worse_beyond_2x_floor(arm, key):
    fl = _floor()
    floor_abs = abs(fl["rows"][key]["c1"] - fl["rows"][key]["c0"])
    beyond = TV.with_delta(_win(fl), key, -(2 * floor_abs + 0.001)) if key != "ap2m_all" else TV.with_delta(_win(fl, ap2=0.0), key, -0.05)
    v = V.judge(arm, "C0", fl, beyond)
    assert v["verdict"] == "DROP" and 3 in _cl(v) and key in [x["metric"] for x in v["clause3"]["vetoes"]], (key, _cl(v))
    assert v["bx_clauses"]["3"]["pass"] is False and v["bx_clauses"]["4"]["pass"] is True
    if key != "ap2m_all":                                                                                  # a veto alone: the win on clauses 1-2 does not rescue it
        assert _cl(v) == [3]
        inside = V.judge(arm, "C0", fl, TV.with_delta(_win(fl), key, -(2 * floor_abs - 0.001)))
        assert inside["verdict"] == "KEEP" and inside["bx_clauses"]["3"]["pass"] is True                    # worse but inside 2 x floor: no veto
        unsep = V.judge(arm, "C0", fl, TV.with_delta(_win(fl), key, -(2 * floor_abs + 0.001), separated=False))
        assert unsep["verdict"] == "KEEP"                                                                   # not separated: no veto


@pytest.mark.parametrize("arm", BX)
def test_clause4_tp_class_accuracy(arm):
    fl = _floor()
    v = V.judge(arm, "C0", fl, TV.with_delta(_win(fl), "tp_class_acc", -0.625))
    assert v["verdict"] == "DROP" and _cl(v) == [4] and [x["metric"] for x in v["clause3"]["vetoes"]] == ["tp_class_acc"]
    assert v["bx_clauses"]["3"]["pass"] is True and v["bx_clauses"]["4"]["pass"] is False
    assert V.judge(arm, "C0", fl, TV.with_delta(_win(fl), "tp_class_acc", -0.375))["verdict"] == "KEEP"          # inside 2 x floor
    assert V.judge(arm, "C0", fl, TV.with_delta(_win(fl), "tp_class_acc", +0.625))["verdict"] == "KEEP"          # better is not a veto


@pytest.mark.parametrize("arm", BX)
def test_the_veto_is_scoped_to_the_prereg_other_rows_are_informative(arm):
    fl = TV.base_floor(lv=True, ap2m_all=TV.frow("ap2m_all", 0.330, 0.335))
    p = TV.with_delta(_win(fl), "nf_prec_5_10", -0.625)
    p = TV.with_delta(p, "dx_0_40_mean", +0.75)                                                           # a localisation row separated worse (lower is better)
    p = TV.with_delta(p, "nf_swedge_prec_lv_5_20", -0.625)
    v = V.judge(arm, "C0", fl, p)
    assert v["verdict"] == "KEEP" and v["clause3"]["vetoes"] == []
    assert {"nf_prec_5_10", "dx_0_40_mean", "nf_swedge_prec_lv_5_20"} <= {x["metric"] for x in v["clause3"]["informative_worse"]}   # reported, never a veto


def test_a_drop_from_a_veto_stands_over_a_not_computable_and_unread_rows_are_never_a_keep():
    fl = _floor()
    unread = {k: v for k, v in _win(fl).items() if k != "ap2m_40_60"}
    v = V.judge("BXDN", "C0", fl, unread)
    assert v["verdict"] == "NOT-COMPUTABLE" and v["bx_clauses"]["3"]["pass"] is None and "ap2m_40_60" in v["bx_clauses"]["3"]["incomplete"]
    assert V.judge("BXDN", "C0", fl, TV.with_delta(unread, "tp_class_acc", -0.625))["verdict"] == "DROP"     # a read veto still drops
    old = TV.base_floor(omit=("tp_class_acc",), ap2m_all=TV.frow("ap2m_all", 0.330, 0.335))
    v = V.judge("BXDN", "C0", old, _win(old))
    assert v["verdict"] == "NOT-COMPUTABLE" and "tp_class_acc" in " ".join(v["not_computable"])          # a floor without the class row: incomplete, never a KEEP
    nop = {k: v for k, v in _win(fl).items() if k != "boxes_per_object_noNMS"}
    n = V.judge("BXDN", "C0", fl, nop)
    assert n["verdict"] == "NOT-COMPUTABLE" and n["bx_clauses"]["1"]["pass"] is None


def test_beside_rows_are_reported_and_never_decide():
    fl = _floor()
    p = _win(fl)
    v = V.judge("BXDN", "C0", fl, p)
    assert [r["key"] for r in v["beside_bx"]] == ["ap2m_all_NMS", "prec_gate_noNMS", "rec_gate_noNMS", "boxes_per_object_NMS"]
    assert all(r["state"] == "NOT-COMPUTABLE" for r in v["beside_bx"]) and v["verdict"] == "KEEP"        # absent in this literal pair: reported as such, no effect
    p["ap2m_all_NMS"] = {"ref": 0.469, "arm": 0.40, "delta": -0.069, "ci_lo": -0.08, "ci_hi": -0.06, "separated": True, "undefined": False}
    v = V.judge("BXDN", "C0", fl, p)
    nm = next(r for r in v["beside_bx"] if r["key"] == "ap2m_all_NMS")
    assert nm["state"] == "READ" and nm["reading"] == "SEPARATED WORSE" and v["verdict"] == "KEEP"       # a separated-worse beside row does not decide


# ------------------------------------------------------------------------------------------------------------------ DELIBERATE REGRESSION (mutate the source)
_mut = TV._mutant_judge


def case_margin_is_enforced(judge):
    fl = _floor()
    v = judge("BXDN", "C0", fl, TV.with_delta(_win(fl, ap2=0.0), "ap2m_all", 0.05))                      # beyond 2 x floor, separated, under +0.07
    assert v["verdict"] == "DROP" and 2 in _cl(v)


def case_clause1_is_enforced(judge):
    fl = _floor()
    v = judge("BXDN", "C0", fl, TV.with_delta(_win(fl), "boxes_per_object_noNMS", +0.75))
    assert v["verdict"] == "DROP" and 1 in _cl(v)


def case_clause2_separation_is_enforced(judge):
    fl = _floor()
    v = judge("BXDN", "C0", fl, TV.with_delta(_win(fl), "ap2m_all", 0.075, separated=False))
    assert v["verdict"] == "DROP" and 2 in _cl(v)


def case_ap_veto_is_enforced(judge):
    fl = _floor()
    v = judge("BXDN", "C0", fl, TV.with_delta(_win(fl), "ap2m_20_60", -0.625))
    assert v["verdict"] == "DROP" and _cl(v) == [3]


def case_class_veto_is_enforced(judge):
    fl = _floor()
    v = judge("BXDN", "C0", fl, TV.with_delta(_win(fl), "tp_class_acc", -0.625))
    assert v["verdict"] == "DROP" and _cl(v) == [4]


_NO_VETOES = ('c3 = {"vetoes": [], "unread": [], "undefined_in_pair": [], "no_floor": [], "checked": 0, "excluded": [], '
              '"missing_from_floor": [], "missing_covered": [], "missing_uncovered": []}')
_MARGIN = 'ok_margin = True if margin is None else bool(gain >= float(margin) - 1e-12)'
_C1 = 'ok = bool(lr["separated_good_direction"] and lr["exceeds_2x_floor"])'
_C2 = '"pass": bool(lr["separated_good_direction"] and lr["exceeds_2x_floor"] and ok_margin),'
_C3 = 'c3 = clause3_vetoes(floor, pair_rows, set(), scope[3] | scope[4])'
_ROUTE4 = 'by[4 if x["metric"] in scope[4] else 3].append(x)'


@pytest.mark.parametrize("case,old,new", [
    (case_margin_is_enforced, _MARGIN, "ok_margin = True"),                                                # drop the +0.07 margin
    (case_clause1_is_enforced, _C1, "ok = True"),                                                          # drop clause 1
    (case_clause2_separation_is_enforced, _C2, '"pass": bool(ok_margin),'),                                # clause 2 ignores separation / 2 x floor
    (case_ap_veto_is_enforced, _C3, _NO_VETOES),                                                           # skip the veto sweep
    (case_class_veto_is_enforced, _ROUTE4, "by[3].append(x)"),                                             # route the class veto into the AP clause
])
def test_regression_arm_each_bar_check_removed_goes_red(case, old, new):
    case(V.judge)                                                                                          # GREEN on the real verdict
    case(_mut(old, old))                                                                                   # GREEN on an identity mutation (the harness works)
    with pytest.raises(AssertionError):
        case(_mut(old, new))                                                                               # RED on the mutation


# ------------------------------------------------------------------------------------------------------------------ the BXDNL6 read gate
def _gate_file(tmp, arm, *, ok=True, ref="C0", status="OK"):
    p = Path(tmp) / ("VERDICT_%s_%s.json" % (arm, "ok" if ok else "bad"))
    p.write_text(json.dumps({"arm": arm, "ref": ref, "status": status, "bx_clauses": {"1": {"pass": ok}}}), encoding="utf-8")
    return str(p)


def test_bxdnl6_is_read_only_if_both_singles_pass_clause1(tmp_path):
    assert V.ARMS["BXDNL6"]["read_gate"] == {"arms": ("BXDN", "BXL6"), "clause": 1}
    assert all(V.ARMS[a]["read_gate"] is None for a in ("BXDN", "BXL6", "BXQ")) and V.bx_read_gate("BXDN", None) is None and V.bx_read_gate("B3", None) is None
    with pytest.raises(V.Refused, match="--gate-verdict"):
        V.bx_read_gate("BXDNL6", None)                                                                     # never silently ungated
    dn, l6 = _gate_file(tmp_path, "BXDN"), _gate_file(tmp_path, "BXL6")
    g = V.bx_read_gate("BXDNL6", [dn, l6])
    assert g["requires"] == ["BXDN", "BXL6"] and set(g["gates"]) == {"BXDN", "BXL6"} and all(x["clause_pass"] for x in g["gates"].values())
    with pytest.raises(V.Refused, match="no verdict file for BXL6"):
        V.bx_read_gate("BXDNL6", [dn])
    with pytest.raises(V.Refused, match="BXL6"):
        V.bx_read_gate("BXDNL6", [dn, _gate_file(tmp_path, "BXL6", ok=False)])                             # a single that failed clause 1
    with pytest.raises(V.Refused, match="BXDN"):
        V.bx_read_gate("BXDNL6", [_gate_file(tmp_path, "BXDN", ref="B3"), l6])                             # not a read vs C0
    with pytest.raises(V.Refused, match="BXDN"):
        V.bx_read_gate("BXDNL6", [_gate_file(tmp_path, "BXDN", status="REFUSED"), l6])


# ------------------------------------------------------------------------------------------------------------------ end to end through the CLI path (real eval -> floor -> verdict)
@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    r = TV.Rig(tmp_path_factory.mktemp("verdict_bx"))
    r.arm("BXDN", {"miss": []})                            # AP@2 m 0.85 -> 1.00 (+0.15 > 2 x 0.05); the stub has no duplicate boxes, so boxes / object is unchanged
    r.arm("BXDNL6", {"miss": []})
    return r


def test_end_to_end_the_cli_path_reads_a_bx_arm_and_the_hyphen_spelling_works(rig):
    rc, v, md = rig.verdict("BXDN", "C0")
    assert rc == 0 and v["status"] == "OK" and v["arm"] == "BXDN" and v["ref"] == "C0"
    c = v["bx_clauses"]
    assert c["2"]["pass"] is True and c["2"]["gain"] == pytest.approx(0.15, abs=1e-9) and c["1"]["pass"] is False      # no duplicates in the stub: clause 1 cannot clear
    assert v["verdict"] == "DROP" and _cl(v) == [1] and v["next_lever_on_drop"].startswith("PREREG_BOX1_LEVER committed outcomes")
    assert "PREREG_BOX1_LEVER clauses" in md and "| 2 | PASS |" in md and "| 1 | FAIL |" in md and "Beside (never deciding)" in md and "FAILING CLAUSE 1" in md
    od = rig.tmp / "v_hyphen"
    pair = TV._eval_pair(rig.tmp, "BXDN", "C0", rig.dumps["BXDN"], rig.dumps["C0"], rig.split)
    rc2 = V.main(["--floor", str(rig.floor), "--floor-eval-c0", str(rig.eval0), "--paired", str(pair), "--eval-arm", str(rig.evals["BXDN"]), "--eval-ref", str(rig.evals["C0"]),
                  "--arm", "BX-DN", "--ref", "C0", "--out-dir", str(od), "--rast-arm", str(rig.dumps["BXDN"] / "rast"), "--rast-ref", str(rig.dumps["C0"] / "rast")])
    assert rc2 == 0 and (od / "VERDICT_BXDN.json").is_file()                                               # BX-DN is read as BXDN, files named BXDN


def test_end_to_end_bxdnl6_is_refused_without_its_gates_and_read_with_them(rig, tmp_path):
    rc, v, md = rig.verdict("BXDNL6", "C0", out=tmp_path / "v_refused")
    assert rc == 2 and v["status"] == "REFUSED" and "--gate-verdict" in " ".join(v["problems"]) and "STATUS: REFUSED" in md
    dn, l6 = _gate_file(tmp_path, "BXDN"), _gate_file(tmp_path, "BXL6")
    rc, v, md = rig.verdict("BXDNL6", "C0", out=tmp_path / "v_ok", extra=("--gate-verdict", dn, "--gate-verdict", l6))
    assert rc == 0 and v["status"] == "OK" and set(v["read_gate"]["gates"]) == {"BXDN", "BXL6"} and "Read gate (BXDNL6 read only if BXDN and BXL6" in md
    rc, v, md = rig.verdict("BXDNL6", "C0", out=tmp_path / "v_bad", extra=("--gate-verdict", dn, "--gate-verdict", _gate_file(tmp_path, "BXL6", ok=False)))
    assert rc == 2 and v["verdict"] == "REFUSED"
