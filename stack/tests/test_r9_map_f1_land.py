"""refcv9 F1 phase 2 (PREREG_F1_MAP_LEVER_2026-11-30 s3 / s3a): the COUPLED landing pieces around the F1 trainer flags.

  (1) the arms F1N20 / F1N20W10: committed argv == the tool's output == M1N20's argv + the F1 tokens + --out, nothing else; the pins refuse every wrong variant;
  (2) G-LIVE: the `w_map_pv_aux` rule (coupled to the trainer's REFC_WEIGHT_GATES entry), live iff the weight > 0, the flag and the 10 cm map are on;
  (3) the own /2-banded record, both ways: an F1 argv needs a record that stamps fpn / pv_aux, an M1N20 argv is not covered by one that does;
  (4) the overfit harness builds the FPN branch exactly as the trainer does and feeds it s16 / s32 (R2 / detach controls included);
  (5) the verdict: every bar of s3 has a literal case and a deliberate-regression arm (the verdict SOURCE mutated -> RED); the W10 read gate;
  (6) the drv IoU veto: adapter known answers, parity with r9e3_map_paired, NOT-COMPUTABLE (never clean) without its inputs, end to end through the real rig.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests"), str(ROOT / "ops" / "r9e1_read"), str(ROOT / "ops" / "r9e3_read")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

np = pytest.importorskip("numpy")
import launch_gate as LG  # noqa: E402
import r9_e1_make_argv as MK  # noqa: E402
import r9_e1_verdict as V  # noqa: E402
import test_launch_gate_e1rig_own_record as OR  # noqa: E402
import test_r9_e1_verdict as TV  # noqa: E402

RUNS = ROOT / "ops" / "runs.d"
RIG = LG.PROFILES["refcv9-e1rig"]
COMMIT = "ef" * 20


def _argv(arm):
    return list(json.loads((RUNS / f"r9e1_{arm}.argv.json").read_text(encoding="utf-8"))["argv"])


def _diff(a, b):
    da, db = dict(LG.flag_pairs(a)), dict(LG.flag_pairs(b))
    return {f for f in set(da) | set(db) if da.get(f) != db.get(f)}


F1_FLAGS = {"--r9-map-fpn", "--r9-map-pv-aux", "--w-map-pv-aux", "--out"}


# =========================================================================== (1) the arms
@pytest.mark.parametrize("arm,w", [("F1N20", "1.0"), ("F1N20W10", "10")])
def test_arm_argv_is_M1N20_plus_exactly_the_F1_tokens_and_is_the_tools_output(arm, w, tmp_path):
    a, m = _argv(arm), _argv("M1N20")
    assert _diff(m, a) == F1_FLAGS
    assert dict(LG.flag_pairs(a))["--w-map-pv-aux"] == [w]
    i = a.index("--r9-map-fpn")
    assert a[i:i + 4] == ["--r9-map-fpn", "--r9-map-pv-aux", "--w-map-pv-aux", w] and a[i - 2:i] == ["--r9-map-banded-near-m", "20"]
    out = tmp_path / "x.json"
    assert MK.main(["--base", str(RUNS / "r9e1_C0.argv.json"), "--map-arm", arm, "--write", str(out)]) == 0
    assert out.read_bytes() == (RUNS / f"r9e1_{arm}.argv.json").read_bytes()
    assert a[-1].endswith("r9e1-" + arm)


def test_the_tool_still_rederives_M1N20_and_refuses_wrong_F1_variants():
    c0 = json.loads((RUNS / "r9e1_C0.argv.json").read_text(encoding="utf-8"))["argv"]
    assert MK.map_arm_argv(c0, "M1N20") == _argv("M1N20")
    a = _argv("F1N20")
    MK.check_map_arm_pins(a, "F1N20")
    with pytest.raises(SystemExit, match="F1 flags must be present exactly"):
        MK.check_map_arm_pins(_argv("M1N20") + ["--r9-map-fpn"], "M1N20")                      # an F1 flag on a non-F1 arm
    with pytest.raises(SystemExit):
        MK.check_map_arm_pins([t for t in a if t != "--r9-map-fpn"], "F1N20")                 # missing flag on an F1 arm
    i = a.index("--w-map-pv-aux")
    with pytest.raises(SystemExit):
        MK.check_map_arm_pins(a[:i + 1] + ["0.0"] + a[i + 2:], "F1N20")                       # weight 0 = a head trained on nothing
    with pytest.raises(SystemExit, match="did not parse as on with weight"):
        MK.check_map_arm_pins(a[:i + 1] + ["10"] + a[i + 2:], "F1N20")                        # the W10 weight on the 1.0 arm
    with pytest.raises(SystemExit):
        MK.map_arm_argv(a, "F1N20")                                                           # not derivable from an argv that already carries the flags


# =========================================================================== (2) G-LIVE
def test_GLIVE_rule_is_live_only_with_weight_flag_and_map_on_and_demands_the_loss_key():
    pred, keys, _mn, _why = LG.LIVE_WEIGHT_RULES["w_map_pv_aux"]
    ns = lambda **k: types.SimpleNamespace(**{"w_map_pv_aux": 1.0, "r9_map_pv_aux": True, "map_hires": "on", **k})  # noqa: E731
    assert pred(ns()) and keys == ("map_pv_aux",)
    assert not pred(ns(w_map_pv_aux=0.0)) and not pred(ns(r9_map_pv_aux=False)) and not pred(ns(map_hires="off"))
    import refc_v3_train as T
    assert "w_map_pv_aux" in T.REFC_WEIGHT_GATES and set(T.REFC_WEIGHT_GATES) <= set(LG.LIVE_WEIGHT_RULES)      # exhaustive: the coupling


# =========================================================================== (3) the own record
def test_own_record_covers_the_F1_argv_both_ways(tmp_path):
    from tanitad.models import map_head_hires as H
    a, m1 = _argv("F1N20"), _argv("M1N20")
    assert {"--r9-map-fpn", "--r9-map-pv-aux"} <= set(LG.E1_OWN_RECORDS["E1-MAP-OWN-RECORD"]["flags"])

    def rec(argv, *, f1):
        cfg = H.MapHiresConfig(w_map_hires=1.0, x_max_m=100.0, y_half_m=30.0, near_lift_x_m=20.0, near_refine_blocks=1, banded=True, banded_near_m=20.0,
                               fpn=f1, pv_aux=f1)
        br = (H.MapHiresBranch(cfg, d_image=512, image_hw=(52, 128), d_s16=1024, d_s32=2048) if f1 else H.MapHiresBranch(cfg, d_image=512, image_hw=(52, 128)))
        kw = dict(near_lift_m=20.0, bands=[{"name": n, "gate_rows": r} for n, r in {"near": 200, "mid": 0, "far": 0}.items()], branch_config=cfg.as_dict(),
                  branch_params=br.param_breakdown())
        if f1:
            kw.update(fpn=True, pv_aux=True)
        return OR._record(argv, **kw)
    good = rec(a, f1=True)
    assert good["branch_params"]["fpn"] > 0 and good["branch_config"]["fpn"] is True
    assert OR._judge(tmp_path, good, a) == [] and OR._closes(tmp_path, good, a) == (True, [])

    def why(r, argv=a):
        reasons = OR._judge(tmp_path, r, argv)
        assert reasons and not OR._closes(tmp_path, r, argv)[0]
        return " | ".join(reasons)
    assert "fpn" in why(rec(m1, f1=False))                                                   # M1N20's record on the F1 argv
    assert "fpn" in why({k: v for k, v in good.items() if k != "fpn"})                       # stamp missing
    assert "pv_aux" in why(dict(good, pv_aux=False))
    assert "fpn" in why(dict(good, branch_config={k: v for k, v in good["branch_config"].items() if k != "fpn"}))
    assert "FPN parameters" in why(dict(good, branch_params=dict(good["branch_params"], fpn=0)))
    assert "fpn" in why(good, argv=m1) or "bound to argv" in why(good, argv=m1)              # the F1 record does not cover M1N20
    assert OR._judge(tmp_path, rec(m1, f1=False), m1) == []                                  # UNSET: M1N20's own record still passes
    assert "without --r9-map-fpn" in why(good, argv=[t for t in a if t != "--r9-map-fpn"])


# =========================================================================== (4) the overfit harness
def test_harness_facts_flags_and_refusals():
    import map_hires_overfit as O
    from tanitad.train import map_f1_flag as F1
    assert (O.F1_FPN_FLAG, O.F1_PV_FLAG) == (F1.FLAG_FPN, F1.FLAG_PV)
    f = O.launch_argv_facts(RUNS / "r9e1_F1N20.argv.json")
    assert f["fpn"] and f["pv_aux"] and f["banded"] and O.resolve_f1(f) == (True, True)
    for a in ("M1N20", "M3N20L64"):
        fa = O.launch_argv_facts(RUNS / f"r9e1_{a}.argv.json")
        assert not fa["fpn"] and not fa["pv_aux"] and O.resolve_f1(fa) == (False, False)
    assert O.resolve_f1(None) == (False, False)
    with pytest.raises(SystemExit, match="without --r9-map-banded"):
        O.resolve_f1(dict(f, banded=False))
    with pytest.raises(SystemExit, match="without --r9-map-fpn"):
        O.resolve_f1(dict(f, fpn=False))


def test_identity_build_facts_unchanged_for_other_arms_and_carry_f1():
    import map_hires_overfit as O
    h = {"other_args": {"banded": True, "arms": "healthy", "decision_rule": "prior_corrected", "near_lift_m": 20.0, "near_refine_blocks": 1, "x_max_m": 100.0,
                        "y_half_m": 30.0, "grad_ckpt": "on", "device": "cuda", "launch_commit": COMMIT}, "own_enc_manual": False, "roots": {}}
    m1 = O.identity_block(_argv("M1N20"), h)
    assert m1["build_facts"] == {"banded": True, "own_enc": False}
    f1 = O.identity_block(_argv("F1N20"), h)
    assert f1["build_facts"] == {"banded": True, "own_enc": False, "fpn": True, "pv_aux": True} and f1["identity_sha256"] != m1["identity_sha256"]
    with pytest.raises(SystemExit):
        O.identity_block(_argv("F1N20"), dict(h, other_args=dict(h["other_args"], banded=False)))


class _FakeTrunk:
    def normalise(self, x):
        return x

    def s8_from_normalised(self, xn, rows):
        import torch
        return torch.ones(xn.shape[0], 4, 3, 3)

    def forward_features(self, xn, already_normalised=False):
        import torch
        assert already_normalised
        return torch.ones(xn.shape[0], 5, 2, 2, requires_grad=True), torch.full((xn.shape[0], 6, 1, 1), 2.0, requires_grad=True), None


class _FakeBranch:
    def __init__(self, fpn):
        self.fpn, self.seen = fpn, None

    def __call__(self, s8, grid, valid, **kw):
        self.seen = kw
        return {"map_banded": {"logits": [s8], "unobs": [s8]}}


@pytest.mark.parametrize("arm", ["healthy", "s8_zeros", "s8_detached"])
def test_banded_forward_feeds_s16_s32_only_to_an_FPN_branch_and_keeps_the_controls_honest(arm):
    torch = pytest.importorskip("torch")
    import map_hires_overfit as O
    data = {"x": torch.zeros(2, 9, 8, 8), "grid": torch.zeros(2, 1), "valid": torch.zeros(2, 1)}
    b = _FakeBranch(fpn=object())
    O._banded_forward(_FakeTrunk(), b, data, torch.tensor([0, 1]), "cpu", arm)
    assert set(b.seen) == {"fmap_s16", "fmap_s32"}
    if arm == "s8_zeros":
        assert float(b.seen["fmap_s16"].abs().sum()) == 0.0 and float(b.seen["fmap_s32"].abs().sum()) == 0.0       # R2 keeps 'no image information'
    else:
        assert float(b.seen["fmap_s16"].abs().sum()) > 0 and b.seen["fmap_s16"].requires_grad == (arm == "healthy")
    b0 = _FakeBranch(fpn=None)
    O._banded_forward(_FakeTrunk(), b0, data, torch.tensor([0, 1]), "cpu", arm)
    assert b0.seen == {}                                                                                           # OFF: the tip's call exactly


# =========================================================================== (5) the verdict
BAND_FLOOR_KEYS = V.F1_DRV_KEYS


def _floor(drv=True):
    fl = TV.base_floor(lv=True)
    if drv:
        fl["rows"].update({k: TV.frow(k, 0.5, 0.6, family="MAP") for k in BAND_FLOOR_KEYS})      # floor 0.1, 2 x floor 0.2
    return fl


def _win(fl):
    """primary +0.75 (2 x floor 0.5), nf_prec_5_10 +0.75 separated better, everything else neutral."""
    p = TV.with_delta(TV.neutral(fl), "nf_swedge_prec_lv_5_20", 0.75)
    return TV.with_delta(p, "nf_prec_5_10", 0.75)


def _cl(v):
    return sorted(f["clause"] for f in v["failing_clauses"])


ARMS_F1 = ("F1N20", "F1N20W10")


def test_spec_shape_and_the_scoped_keys_touch_no_other_arm():
    for arm in ARMS_F1:
        s = V.ARMS[arm]
        assert s["kind"] == "lever" and s["ref"] == "M1N20" and s["allowed"] == ("M1N20",) and s["scheme"] == "prereg_f1"
        assert {m["keys"][0] for m in s["metrics"] if m["role"] == "mapshape"} == {"nf_prec_5_10", "nf_prec_10_20"}
        assert {k for m in s["metrics"] if m["role"] == "veto" for k in m["keys"]} == {"nf_prec_0_10", "ap2m_all", "boxes_per_object_noNMS", *V.F1_DRV_KEYS}
        assert V.resolve_ref(arm, None) == "M1N20" and V.main(["ref", "--arm", arm]) == 0
        with pytest.raises(V.Refused):
            V.resolve_ref(arm, "C0")
    assert not (set(V.F1_DRV_KEYS) & (V.table_keys() | V.clause3_scope()))
    assert V.ARMS["F1N20W10"]["f1_read_gate"] == {"arm": "F1N20"} and V.ARMS["F1N20"]["f1_read_gate"] is None


@pytest.mark.parametrize("arm", ARMS_F1)
def test_clean_win_keeps_with_all_three_clauses(arm):
    fl = _floor()
    v = V.judge(arm, "M1N20", fl, _win(fl))
    assert v["verdict"] == "KEEP" and v["failing_clauses"] == [] and v["not_computable"] == [], (v["failing_clauses"], v["not_computable"])
    assert {n: c["pass"] for n, c in v["f1_clauses"].items()} == {"1": True, "2": True, "3": True}


def test_clause1_primary_must_be_separated_higher_beyond_2x_floor():
    fl = _floor()
    for label, p in (("not separated", TV.with_delta(_win(fl), "nf_swedge_prec_lv_5_20", 0.75, separated=False)),
                     ("exactly 2 x floor", TV.with_delta(_win(fl), "nf_swedge_prec_lv_5_20", 0.5)),
                     ("wrong direction", TV.with_delta(_win(fl), "nf_swedge_prec_lv_5_20", -0.75))):
        v = V.judge("F1N20", "M1N20", fl, p)
        assert v["verdict"] == "DROP" and _cl(v) == [1] and v["f1_clauses"]["1"]["pass"] is False and v["f1_clauses"]["3"]["pass"] is True, (label, _cl(v))


def test_clause2_conjunction_neither_worse_and_one_better():
    fl = _floor()
    base = TV.with_delta(TV.neutral(fl), "nf_swedge_prec_lv_5_20", 0.75)
    cases = (("only 10-20 better", TV.with_delta(base, "nf_prec_10_20", 0.75), True),
             ("both better", TV.with_delta(TV.with_delta(base, "nf_prec_5_10", 0.75), "nf_prec_10_20", 0.75), True),
             ("neither better", base, False),
             ("one better, other worse beyond 2 x floor", TV.with_delta(TV.with_delta(base, "nf_prec_5_10", 0.75), "nf_prec_10_20", -0.75), False),
             ("one better, other worse INSIDE 2 x floor", TV.with_delta(TV.with_delta(base, "nf_prec_5_10", 0.75), "nf_prec_10_20", -0.4), True),
             ("better but not separated", TV.with_delta(base, "nf_prec_5_10", 0.75, separated=False), False),
             ("better only inside 2 x floor", TV.with_delta(base, "nf_prec_5_10", 0.4), False))
    for label, p, ok in cases:
        v = V.judge("F1N20", "M1N20", fl, p)
        assert v["f1_clauses"]["2"]["pass"] is ok and (2 in _cl(v)) is (not ok), label
        assert v["verdict"] == ("KEEP" if ok else "DROP"), label


@pytest.mark.parametrize("key,delta", [("nf_prec_0_10", -0.75), ("ap2m_all", -0.75), ("boxes_per_object_noNMS", +0.75), ("drv_iou_0_5", -0.25), ("drv_iou_5_10", -0.25),
                                       ("drv_iou_10_20", -0.25), ("drv_iou_20_40", -0.25)])
def test_clause3_each_veto_fires_only_beyond_2x_floor_and_separated(key, delta):
    fl = _floor()
    v = V.judge("F1N20", "M1N20", fl, TV.with_delta(_win(fl), key, delta))
    assert v["verdict"] == "DROP" and _cl(v) == [3] and v["f1_clauses"]["3"]["vetoes"] == [key]
    assert V.judge("F1N20", "M1N20", fl, TV.with_delta(_win(fl), key, delta / 5))["verdict"] == "KEEP"                  # inside 2 x floor
    assert V.judge("F1N20", "M1N20", fl, TV.with_delta(_win(fl), key, delta, separated=False))["verdict"] == "KEEP"    # not separated
    assert V.judge("F1N20", "M1N20", fl, TV.with_delta(_win(fl), key, -delta))["verdict"] == "KEEP"                     # the good direction


def test_a_veto_outside_the_F1_scope_does_not_veto():
    fl = _floor()
    assert V.judge("F1N20", "M1N20", fl, TV.with_delta(_win(fl), "tp_class_acc", -0.75))["verdict"] == "KEEP"


def test_drv_veto_without_rows_is_NOT_COMPUTABLE_never_clean_and_never_KEEP():
    fl = _floor(drv=False)
    v = V.judge("F1N20", "M1N20", fl, _win(fl), ctx={"drv_iou": {"state": "NOT-COMPUTABLE", "why": "REASON-X"}})
    assert v["verdict"] == "NOT-COMPUTABLE" and v["f1_clauses"]["3"]["pass"] is None and set(v["f1_clauses"]["3"]["incomplete"]) == set(V.F1_DRV_KEYS)
    assert any("REASON-X" in n and "drv IoU" in n for n in v["not_computable"])
    p = TV.with_delta(_win(fl), "nf_prec_0_10", -0.75)                                  # another veto still DROPs it
    assert V.judge("F1N20", "M1N20", fl, p)["verdict"] == "DROP"
    p = TV.with_delta(_win(fl), "nf_swedge_prec_lv_5_20", 0.0)
    v = V.judge("F1N20", "M1N20", fl, p)
    assert v["verdict"] == "DROP" and v["f1_clauses"]["3"]["pass"] is None             # clause 1 fails, clause 3 stays incomplete (not 'clean')


def _gate(tmp, c1, c3, ref="M1N20", status="OK", arm="F1N20"):
    p = Path(tmp) / f"VERDICT_{arm}_{c1}_{c3}_{ref}_{status}.json"
    p.write_text(json.dumps({"arm": arm, "ref": ref, "status": status, "f1_clauses": {"1": {"pass": c1}, "3": {"pass": c3}}}), encoding="utf-8")
    return str(p)


def test_W10_is_read_only_if_F1N20_failed_clause1_with_clause3_clean(tmp_path):
    assert V.f1_read_gate("F1N20", None) is None and V.f1_read_gate("M1N20", None) is None
    with pytest.raises(V.Refused, match="--gate-verdict"):
        V.f1_read_gate("F1N20W10", None)
    g = V.f1_read_gate("F1N20W10", [_gate(tmp_path, False, True)])
    assert g["clause_1_pass"] is False and g["clause_3_pass"] is True and len(g["sha256"]) == 64
    for bad in (_gate(tmp_path, True, True), _gate(tmp_path, False, None), _gate(tmp_path, False, False), _gate(tmp_path, None, True),
                _gate(tmp_path, False, True, ref="C0"), _gate(tmp_path, False, True, status="REFUSED"), _gate(tmp_path, False, True, arm="F1N20W10")):
        with pytest.raises(V.Refused):
            V.f1_read_gate("F1N20W10", [bad])


# ---- deliberate regression: the verdict SOURCE with each check removed makes the matching case RED
_mut = TV._mutant_judge


def case_c1(judge):
    fl = _floor()
    v = judge("F1N20", "M1N20", fl, TV.with_delta(_win(fl), "nf_swedge_prec_lv_5_20", -0.75))
    assert v["verdict"] == "DROP" and 1 in _cl(v)


def case_c2_worse(judge):
    fl = _floor()
    p = TV.with_delta(TV.with_delta(_win(fl), "nf_prec_10_20", -0.75), "nf_prec_5_10", 0.75)
    v = judge("F1N20", "M1N20", fl, p)
    assert v["verdict"] == "DROP" and _cl(v) == [2]


def case_c2_better(judge):
    fl = _floor()
    v = judge("F1N20", "M1N20", fl, TV.with_delta(_win(fl), "nf_prec_5_10", 0.0))
    assert v["verdict"] == "DROP" and _cl(v) == [2]


def case_c3(judge):
    fl = _floor()
    v = judge("F1N20", "M1N20", fl, TV.with_delta(_win(fl), "drv_iou_10_20", -0.25))
    assert v["verdict"] == "DROP" and _cl(v) == [3]


def case_incomplete(judge):
    fl = _floor(drv=False)
    v = judge("F1N20", "M1N20", fl, _win(fl))
    assert v["verdict"] == "NOT-COMPUTABLE"


_NO_V = 'c3 = {"vetoes": [], "unread": [], "undefined_in_pair": [], "no_floor": [], "checked": 0, "excluded": [], "missing_from_floor": [], "missing_covered": [], "missing_uncovered": []}'
_WORSE = 'worse = [r["key"] for r in shape if r["lever_read"]["separated_bad_direction"] and r["lever_read"]["exceeds_2x_floor"]]'
_BETTER = 'better = [r["key"] for r in shape if r["lever_read"]["separated_good_direction"] and r["lever_read"]["exceeds_2x_floor"]]'


@pytest.mark.parametrize("case,old,new", [
    (case_c1, 'ok = bool(lr["exceeds_2x_floor"] and lr["separated_good_direction"])  # F1.c1', "ok = True"),
    (case_c2_worse, _WORSE, "worse = []"),
    (case_c2_better, _BETTER, 'better = [r["key"] for r in shape]'),
    (case_c3, "c3 = clause3_vetoes(floor, pair_rows, set(), scope)", _NO_V),
    (case_incomplete, 'incomplete = sorted(set(c3["unread"] + c3["undefined_in_pair"] + c3["no_floor"] + c3["missing_uncovered"]) & scope)', "incomplete = []"),
])
def test_regression_arm_each_bar_check_removed_goes_red(case, old, new):
    case(V.judge)
    case(_mut(old, old))
    with pytest.raises(AssertionError):
        case(_mut(old, new))


def test_regression_arm_a_gate_that_ignores_clause3_goes_red(tmp_path):
    src = Path(V.__file__).read_text(encoding="utf-8")
    old = 'c1 is not False or c3 is not True'
    assert src.count(old) == 1
    ns = {"__name__": "mut", "__file__": V.__file__}
    exec(compile(src.replace(old, "c1 is not False"), "mut.py", "exec"), ns)
    ns["f1_read_gate"]("F1N20W10", [_gate(tmp_path, False, None)])                  # the mutant admits an incomplete clause 3 ...
    with pytest.raises(V.Refused):
        V.f1_read_gate("F1N20W10", [_gate(tmp_path, False, None)])                  # ... the real gate does not


# =========================================================================== (6) the drv IoU adapter
import r9_e1_drv_iou as DI  # noqa: E402


def _rasters(d, pred_cols, *, pdrv=True, names=("e0_w0000", "e0_w0001", "e1_w0000", "e2_w0000")):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        gt = np.zeros((400, 60), np.uint8)
        gt[:, :30] = 1                                   # drivable
        gt[:, 50:] = 255                                 # unseen
        z = {"gt": gt}
        if pdrv:
            p = np.zeros((400, 60), np.uint8)
            p[:, :pred_cols] = 200
            z["pdrv"] = p
        np.savez_compressed(d / (n + ".npz"), **z)
    return d


def test_adapter_known_answers_floor_and_parity_with_r9e3(tmp_path):
    ref, arm, c0, c1 = (_rasters(tmp_path / n, k) for n, k in (("ref", 15), ("arm", 30), ("c0", 15), ("c1", 18)))
    r = DI.drv_rows(ref, arm, c0, c1, boot=50)
    for k in DI.KEYS:                                     # tp = pred cols, fn = 30 - pred, fp = 0 -> IoU = pred / 30
        p, f = r["pair"][k], r["floor"][k]
        assert (p["c0"], p["c1"], p["delta"]) == (pytest.approx(0.5), pytest.approx(1.0), pytest.approx(0.5)) and p["separated"] is True
        assert f["floor"] == pytest.approx(0.1) and f["keep_threshold"] == pytest.approx(0.2) and f["higher_is_better"] is True
    assert r["meta"]["n_files"] == 4 and r["meta"]["n_episodes"] == 3 and set(r["meta"]["levels"]) == {"ref", "arm", "c0", "c1"}
    import r9e3_map_paired as P
    files = sorted(str(p) for p in Path(ref).glob("*.npz"))
    names, cnt = DI.counts_per_file(files, {b: 128 for b in DI.BANDS})
    n3, c3 = P.drv_counts_per_file(files, 128)
    assert names == n3 and np.array_equal(cnt, c3)
    assert DI.iou_stat(list(cnt)) == pytest.approx(P.iou_keys(cnt.sum(0)), nan_ok=True)


def test_adapter_levels_from_thresholds_and_refusals(tmp_path):
    import r9_e1_eval as ev
    thr = ev.MapThresholds({"pdrv": [100, 150, 200]}, [[0, 10], [10, 40], [40, 100]], "ab" * 32, "t.json")
    assert DI.levels_of(thr) == {(0, 5): 100, (5, 10): 100, (10, 20): 150, (20, 40): 150} and set(DI.levels_of(None).values()) == {128}
    good = [_rasters(tmp_path / n, 15) for n in ("a", "b", "c", "d")]
    with pytest.raises(DI.DrvIouError, match="pdrv"):
        DI.drv_rows(_rasters(tmp_path / "np", 15, pdrv=False), good[1], good[2], good[3], boot=10)
    with pytest.raises(DI.DrvIouError, match="different file names"):
        DI.drv_rows(good[0], good[1], good[2], _rasters(tmp_path / "x", 15, names=("e0_w0000", "e9_w0000")), boot=10)


def test_add_drv_iou_reads_or_marks_not_computable_with_the_reason(tmp_path):
    ref, arm, c0, c1 = (_rasters(tmp_path / n, k) for n, k in (("ref", 15), ("arm", 30), ("c0", 15), ("c1", 18)))
    fl = _floor(drv=False)
    out, pr = {}, {}
    f2, ctx = V._add_drv_iou(fl, pr, out, str(arm), str(ref), str(c0), str(c1), None, 1, None, None, None, None, 50, 0)
    assert ctx == {"state": "READ"} and set(V.F1_DRV_KEYS) <= set(pr) and set(V.F1_DRV_KEYS) <= set(f2["rows"]) and not (set(V.F1_DRV_KEYS) & set(fl["rows"]))
    assert out["drv_iou"]["state"] == "READ"
    for kw, frag in ((dict(c0=None, c1=None), "--drv-floor-rast-c0"), (dict(arm=None, ref=None), "--rast-arm")):
        a = dict(arm=str(arm), ref=str(ref), c0=str(c0), c1=str(c1))
        a.update(kw)
        out = {}
        f3, ctx = V._add_drv_iou(fl, {}, out, a["arm"], a["ref"], a["c0"], a["c1"], None, 1, None, None, None, None, 50, 0)
        assert ctx["state"] == "NOT-COMPUTABLE" and frag in ctx["why"] and f3 is fl and out["drv_iou"]["state"] == "NOT-COMPUTABLE"


# ---- end to end through the REAL eval -> floor -> verdict rig (rasters carry pdrv = 0)
from test_r9_e1_verdict import mrig  # noqa: E402,F401


def test_end_to_end_drv_not_computable_then_read_then_the_W10_gate(mrig, tmp_path):
    for name in ("M1N20", "F1N20", "F1N20W10"):
        mrig.arm(name, {"miss": [7, 8, 9]}, profile="M1")
    rc, v, md = mrig.verdict("F1N20", "M1N20", out=tmp_path / "v_nodrv")
    assert rc == 0 and v["status"] == "OK" and v["drv_iou"]["state"] == "NOT-COMPUTABLE" and v["f1_clauses"]["3"]["pass"] is None
    assert v["verdict"] == "DROP" and 1 in [f["clause"] for f in v["failing_clauses"]] and any("drv IoU veto is NOT-COMPUTABLE" in n for n in v["not_computable"])
    assert "PREREG_F1_MAP_LEVER clauses" in md and "NOT-COMPUTABLE" in md
    rc, w, _ = mrig.verdict("F1N20W10", "M1N20", out=tmp_path / "w_refused")
    assert rc == 2 and w["verdict"] == "REFUSED" and "--gate-verdict" in " ".join(w["problems"])
    rc, w, _ = mrig.verdict("F1N20W10", "M1N20", out=tmp_path / "w_still", extra=("--gate-verdict", str(tmp_path / "v_nodrv" / "VERDICT_F1N20.json")))
    assert rc == 2 and "clause 3 pass None" in " ".join(w["problems"])                      # incomplete clause 3 does not open the gate
    drv = ("--drv-floor-rast-c0", str(mrig.dumps["C0"] / "rast"), "--drv-floor-rast-c1", str(mrig.dumps["C1"] / "rast"))
    rc, v2, md2 = mrig.verdict("F1N20", "M1N20", out=tmp_path / "v_drv", extra=drv)
    assert rc == 0 and v2["drv_iou"]["state"] == "READ" and v2["f1_clauses"]["3"]["pass"] is True and v2["f1_clauses"]["1"]["pass"] is False and "drv IoU veto rows: **READ**" in md2
    rc, w, md3 = mrig.verdict("F1N20W10", "M1N20", out=tmp_path / "w_ok", extra=(*drv, "--gate-verdict", str(tmp_path / "v_drv" / "VERDICT_F1N20.json")))
    assert rc == 0 and w["status"] == "OK" and w["f1_read_gate"]["requires"] == "F1N20" and "Read gate (F1N20W10" in md3
