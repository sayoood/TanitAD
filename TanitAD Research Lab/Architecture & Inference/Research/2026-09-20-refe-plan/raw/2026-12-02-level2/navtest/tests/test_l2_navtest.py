"""Level 2 navtest stage: CPU tests on the tiny REAL REFe + a fake planner (dry/dry_fixture.py), 20 tokens.  No GPU, no navtest, no network.

DELIBERATE-REGRESSION arms (each must turn its control RED): a swapped scorer (identity), a perturbed proposal (CTRL-DET), a table/CSV disagreement (CTRL-T c), an arm that updates nothing is not applicable here.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
NAVD = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(NAVD))
sys.path.insert(0, str(NAVD / "dry"))
import numpy as np  # noqa: E402

import dry_fixture as FX  # noqa: E402
import l2_nav_arms as ARMS  # noqa: E402
import l2_nav_common as NC  # noqa: E402
import l2_navtest_read as RD  # noqa: E402

P5C = str(NC.BUILD / "_parent" / "eval" / "p5c")


def _z(p):
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("l2nav_world")
    cfg = FX.build(root)
    run = Path(cfg["run"])
    out = root / "seam_c1pass"
    argv = ["seam", "--fx", str(root / "fx"), "--out", str(out), "--scorer", f"s0={run}/runs/l2_seed0/ckpt/step00500.pt::s0", "--scorer", f"s1={run}/runs/l2_seed1/ckpt/step00250.pt::s1",
            "--scorer-precision", "fp32"]
    assert FX.main(argv) == 0
    return {"root": root, "cfg": cfg, "run": run, "out": out, "data": root / "data"}


def arms_argv(w, tag, dump=None, new_props=None, seams=None):
    return ["arms", "--banked-seam", str(w["data"] / "seams/stage2_p5c_c1.npz"), "--banked-props", str(w["data"] / "seams/stage2_p5c_c1.proposals.npz"), "--new-seam", str(w["out"] / "seam.npz"),
            "--new-props", str(new_props or (w["out"] / "seam.proposals.npz")), "--dump", str(dump or (w["out"] / "l2_dump.npz")), "--labels", "s0,s1", "--names", f"l2_s0{tag},l2_s1{tag}",
            "--seams-dir", str(seams or (w["root"] / f"seams_{tag}")), "--out-dir", str(w["root"] / f"out_{tag}"), "--report-src", str(w["data"] / "seams/stage2_p5c_c1.report.json"), "--expect-n", "20"]


# ------------------------------------------------------------------------------------------------ identity control reproduces the picks; CTRL-DET passes on the unperturbed pass
def test_identity_control_reproduces_every_banked_pick_and_ctrl_det_passes(world):
    bp, d = _z(world["data"] / "seams/stage2_p5c_c1.proposals.npz"), _z(world["out"] / "l2_dump.npz")
    ic = NC.identity_control(bp["pick"], bp["logits"], d["logits_id"])
    assert ic["pass"] is True and ic["n_pick_mismatch"] == 0 and ic["n"] == 20
    assert ic["logits_within_tol"], ic["max_abs_dlogit_vs_banked"]
    assert np.array_equal(NC.picks_from_logits(d["logits_id"]), bp["pick"])
    det = NC.ctrl_det(_z(world["data"] / "seams/stage2_p5c_c1.npz"), bp, _z(world["out"] / "seam.npz"), _z(world["out"] / "seam.proposals.npz"), d)
    assert det["pass"] is True, {k: v for k, v in det["per_check"].items() if not v["equal"]}
    assert int(d["k_s0"].shape[0]) == 20 and (d["k_s0"] != d["k_ship"]).any() and (d["k_s1"] != d["k_ship"]).any()      # the fixture's scorers really change picks


def test_arms_stage_builds_ens_consumable_arm_seams(world):
    w = world
    assert ARMS.main(arms_argv(w, "ok")) == 0
    seam = _z(w["root"] / "seams_ok/stage2_l2_s0ok.npz")
    prop = _z(w["root"] / "seams_ok/stage2_l2_s0ok.proposals.npz")
    banked = _z(w["data"] / "seams/stage2_p5c_c1.proposals.npz")
    pk = _z(w["root"] / "out_ok/picks.npz")
    ar = np.arange(20)
    assert np.array_equal(seam["poses"], banked["proposals"][ar, pk["k_s0"]])                 # the executed plan IS proposals[k]
    assert np.array_equal(prop["pick"], pk["k_s0"]) and np.array_equal(prop["pick20"], _z(w["out"] / "l2_dump.npz")["props20"][ar, pk["k_s0"]])
    assert np.array_equal(prop["pick20"][:, FX.NAV_IDX], seam["poses"])                       # the convert step's pick20 -> to_navsim == poses bit for bit (fixture to_navsim)
    rep = json.load(open(w["root"] / "seams_ok/stage2_l2_s0ok.report.json"))
    assert rep["misses"] == 0 and rep["rows"] == 20
    assert json.load(open(w["root"] / "out_ok/ctrl_det.json"))["stage"] == "PASS"


def test_pick_is_float32_argmax_of_agg32_not_float64():
    L = np.zeros((1, 64, 6), np.float64)
    L[0, :, 0] = L[0, :, 1] = 8.0
    L[0, 0, 2] = 0.5
    L[0, 1, 2] = 0.5 + 1e-9                                       # a tie in float32, a win for proposal 1 in float64
    f64 = (1 / (1 + np.exp(-L)))
    a64 = (f64[..., 0] * f64[..., 1]) * (5 * f64[..., 2] + 5 * f64[..., 3] + 2 * f64[..., 4]) / 12.0
    assert int(a64[0, :2].argmax()) == 1
    assert int(NC.picks_from_logits(L)[0]) == int(NC.D.agg32(L).argmax(-1)[0]) == int(NC.D.select(L)[0])
    assert NC.D.agg32(L).dtype == np.float32 and int(NC.picks_from_logits(L)[0]) != 1


# ------------------------------------------------------------------------------------------------ DELIBERATE REGRESSION arms
def test_regression_swapped_scorer_turns_the_identity_control_red(world, tmp_path):
    w = world
    d = _z(w["out"] / "l2_dump.npz")
    d["logits_id"] = d["logits_s0"].copy()                         # the identity arm is silently the L2_s0 scorer
    np.savez(tmp_path / "swapped.npz", **d)
    rc = ARMS.main(arms_argv(w, "swap", dump=tmp_path / "swapped.npz"))
    assert rc == ARMS.RC_DET_FAIL
    j = json.load(open(w["root"] / "out_swap/ctrl_det.json"))
    assert j["CTRL-IDENTITY"]["pass"] is False and j["CTRL-IDENTITY"]["n_pick_mismatch"] > 0 and j["stage"] == "FAIL"
    assert not (w["root"] / "seams_swap").exists()                  # nothing built on a failed stage


def test_regression_perturbed_proposal_turns_ctrl_det_red(world, tmp_path):
    w = world
    p = _z(w["out"] / "seam.proposals.npz")
    p["proposals"] = p["proposals"].copy()
    p["proposals"][3, 7, 2, 0] = np.nextafter(p["proposals"][3, 7, 2, 0], np.float32(9))      # ONE float32 ulp in one proposal of one token
    np.savez(tmp_path / "pert.npz", **p)
    rc = ARMS.main(arms_argv(w, "pert", new_props=tmp_path / "pert.npz"))
    assert rc == ARMS.RC_DET_FAIL
    j = json.load(open(w["root"] / "out_pert/ctrl_det.json"))
    assert j["CTRL-DET"]["pass"] is False and j["CTRL-DET"]["per_check"]["proposals_8pose"]["equal"] is False
    assert j["CTRL-DET"]["per_check"]["planner_pick"]["equal"] is True


def test_regression_a_different_c1_set_fails_det_on_the_20_pose_cross_check(world, tmp_path):
    d = _z(world["out"] / "l2_dump.npz")
    d["props20"] = d["props20"].copy()
    bp = _z(world["data"] / "seams/stage2_p5c_c1.proposals.npz")
    d["props20"][5, int(bp["pick"][5])] += 1e-4
    det = NC.ctrl_det(_z(world["data"] / "seams/stage2_p5c_c1.npz"), bp, _z(world["out"] / "seam.npz"), _z(world["out"] / "seam.proposals.npz"), d)
    assert det["pass"] is False and det["per_check"]["dump_props20_at_banked_pick_vs_banked_pick20"]["equal"] is False


# ------------------------------------------------------------------------------------------------ NULL-CV never opens navtest
def test_null_cv_gate_never_opens_a_navtest_path(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    json.dump({"chosen_step": 0, "eligible_steps": [], "ctrl_cv": {"pass": True}}, open(run / "cv_select_s0.json", "w"))
    json.dump({"chosen_step": 250, "eligible_steps": [250], "ctrl_cv": {"pass": True}}, open(run / "cv_select_s1.json", "w"))
    json.dump({"chosen_step": 0, "eligible_steps": [], "ctrl_cv": {"pass": True}}, open(run / "cv_select_red.json", "w"))
    def boom(*a, **k):
        raise AssertionError("the NULL-CV path touched navtest data")
    for target, name in ((np, "load"), (NC, "sha256_file"), (NC, "load_tables"), (NC, "ctrl_det"), (NC, "identity_control"), (ARMS, "build_arm_files"), (ARMS, "cmd_arms")):
        monkeypatch.setattr(target, name, boom)                     # any read of a seam / dump / table / checkpoint, or any arm build, would raise
    rc = ARMS.main(["gate", "--cv-s0", str(run / "cv_select_s0.json"), "--cv-s1", str(run / "cv_select_s1.json"), "--cv-red", str(run / "cv_select_red.json"), "--out", str(tmp_path / "gate.json")])
    assert rc == ARMS.RC_NULL_CV
    assert json.load(open(tmp_path / "gate.json"))["verdict"] == "NULL-CV"
    # the READER on a NULL-CV gate: its verdict is NULL-CV and it needs no table, no seam, no picks (config points at nothing)
    cfg = {"tbl": [str(tmp_path / "does_not_exist_0.jsonl"), str(tmp_path / "does_not_exist_1.jsonl")], "rehearsal": "null-cv test"}
    json.dump(cfg, open(tmp_path / "c.json", "w"))
    assert RD.main(["--p5c-dir", P5C, "--out-dir", str(tmp_path), "--config", str(tmp_path / "c.json")]) == 0
    out = json.load(open(tmp_path / "read_L2.json"))
    assert out["outcome"] == "NULL-CV" and "NOT read" in out["note"]


def test_gate_eligibility_rule():
    assert NC.chosen_step({"chosen_step": 500, "eligible_steps": [250, 500]})["eligible"] is True
    assert NC.chosen_step({"chosen_step": 0, "eligible_steps": []})["eligible"] is False
    assert NC.chosen_step({"chosen_step": 500, "eligible_steps": []})["eligible"] is False        # a chosen step that is not eligible is not CV-eligible
    with pytest.raises(ValueError):
        NC.chosen_step({"chosen_step": 0})


# ------------------------------------------------------------------------------------------------ reader: bars and outcomes on synthetic numbers
def ci(p, lo, hi):
    return {"point": p, "lo": lo, "hi": hi}


def deltas(pd, subs=None):
    d = {m: ci(0.0, -0.1, 0.1) for m in RD.SUBS}
    d["pdms"] = pd
    d.update(subs or {})
    return d


def test_bars_p2_uses_the_larger_of_F_and_F_refe():
    d0 = deltas(ci(0.30, 0.05, 0.55))
    assert RD.bars_from_deltas(d0, deltas(ci(0.2, 0.0, 0.4)), 0.05)["P2_threshold"] == pytest.approx(0.2316)     # F below F_REFe: 2*0.1158
    b = RD.bars_from_deltas(d0, deltas(ci(0.2, 0.0, 0.4)), 0.20)
    assert b["P2_threshold"] == pytest.approx(0.40) and b["P2"] is False and b["P1"] is True
    assert RD.bars_from_deltas(d0, deltas(ci(0.2, 0.0, 0.4)), 0.14)["P2"] is True                              # 0.30 >= 0.28


def test_bars_g_and_r():
    d0 = deltas(ci(0.5, 0.1, 0.9), {"ttc": ci(-0.5, -0.9, -0.1)})
    b = RD.bars_from_deltas(d0, deltas(ci(0.3, 0.1, 0.5)), 0.1)
    assert b["G"] is False and b["G_separated_adverse"] == ["ttc"]
    assert RD.bars_from_deltas(deltas(ci(0.5, 0.1, 0.9), {"ddc": ci(-1, -2, -0.5)}), deltas(ci(0.3, 0.1, 0.5)), 0.1)["G"] is True    # DDC is reported, not judged
    assert RD.bars_from_deltas(deltas(ci(0.5, 0.1, 0.9)), deltas(ci(-0.1, -0.3, 0.1)), 0.1)["R"] is False                           # D1 <= 0
    assert RD.bars_from_deltas(deltas(ci(0.5, 0.1, 0.9)), deltas(ci(0.3, 0.1, 0.5), {"ep": ci(-0.4, -0.7, -0.1)}), 0.1)["R"] is False   # separated-adverse sub-score on s1
    assert RD.bars_from_deltas(deltas(ci(0.5, 0.1, 0.9)), deltas(ci(0.3, 0.1, 0.5)), 0.1)["R"] is True


def _oc(d0, d1, F, **kw):
    b = RD.bars_from_deltas(d0, d1, F)
    k = dict(null_cv=False, invalid=False, families_ok=True, ctrl_t_pass=True, pending=False)
    k.update(kw)
    return RD.outcome_of(b, **k)[0]


def test_outcomes_in_the_cards_precedence_order():
    good0, good1 = deltas(ci(0.6, 0.2, 1.0)), deltas(ci(0.5, 0.1, 0.9))
    assert _oc(good0, good1, 0.1) == "ADOPT"
    assert _oc(good0, good1, 0.1, invalid=True, null_cv=True) == "INVALID"                    # 1 beats 2
    assert _oc(good0, good1, 0.1, null_cv=True) == "NULL-CV"                                    # 2 beats 3..6
    assert _oc(deltas(ci(-0.6, -1.0, -0.2)), good1, 0.1) == "ADVERSE"                          # CI-hi < 0
    assert _oc(deltas(ci(0.6, 0.2, 1.0), {"nc": ci(-0.5, -0.9, -0.1)}), good1, 0.1) == "ADVERSE"   # G fails although P1 holds
    assert _oc(deltas(ci(0.1, -0.2, 0.4)), good1, 0.1) == "NULL"
    assert _oc(deltas(ci(0.15, 0.02, 0.3)), good1, 0.1) == "SEPARATED-SMALL"                  # P2 fails
    assert _oc(good0, deltas(ci(-0.1, -0.3, 0.1)), 0.1) == "SEPARATED-SMALL"                   # R fails
    assert _oc(good0, good1, 0.1, ctrl_t_pass=None).startswith("PENDING")                      # CTRL-T not run: ADOPT is withheld, never a pass
    assert _oc(good0, good1, 0.1, families_ok=None).startswith("PENDING")
    assert _oc(good0, good1, 0.1, pending=True).startswith("PENDING")
    assert _oc(good0, good1, 0.1, ctrl_t_pass=False) .startswith("PENDING")


# ------------------------------------------------------------------------------------------------ reader end to end on the fixture (REHEARSAL), and CTRL-T(c) regression
def _read(w, tag, mutate_csv=False, picks_src=None):
    out = w["root"] / f"read_{tag}"
    out.mkdir(exist_ok=True)
    src = w["root"] / "out_ok"
    for f in ("ctrl_det.json", "picks.npz"):
        (out / f).write_bytes((src / f).read_bytes())
    cfg = dict(w["cfg"])
    gate = ARMS.main(["gate", "--cv-s0", str(w["run"] / "cv_select_s0.json"), "--cv-s1", str(w["run"] / "cv_select_s1.json"), "--cv-red", str(w["run"] / "cv_select_red.json"), "--out", str(out / "gate.json")])
    assert gate == 0
    pk = _z(src / "picks.npz")
    tabs = cfg["tbl"]
    for lab, nm in (("s0", "l2_s0"), ("s1", "l2_s1")):
        FX.write_csv(w["data"] / f"score/refe_stage2_{nm}/refe_stage2_{nm}.csv", [str(t) for t in pk["token"]], tabs, pk["k_" + lab])
    if mutate_csv:
        p = w["data"] / "score/refe_stage2_l2_s0/refe_stage2_l2_s0.csv"
        lines = p.read_text().splitlines()
        f = lines[3].split(",")
        f[-1] = repr(float(f[-1]) + 0.01)                                     # one token's harness PDMS disagrees with the table by 0.01
        lines[3] = ",".join(f)
        p.write_text("\n".join(lines) + "\n")
    json.dump(cfg, open(out / "cfg.json", "w"))
    assert RD.main(["--p5c-dir", P5C, "--out-dir", str(out), "--config", str(out / "cfg.json")]) == 0
    return json.load(open(out / "read_L2.json")), out


def test_reader_end_to_end_on_the_fixture_is_a_rehearsal_and_never_adopts(world):
    r, out = _read(world, "e2e")
    assert r["run_stamp"].startswith("REHEARSAL") and r["n_tokens"] == 20 and r["n_logs"] == 4
    assert not r["outcome"].startswith("ADOPT")
    assert r["controls"]["CTRL-DET"]["status"] == "PASS" and r["controls"]["CTRL-IDENTITY"]["status"] == "PASS" and r["controls"]["CTRL-T-c"]["status"] == "PASS"
    assert r["controls"]["CTRL-T-b"]["status"] == "PENDING"                                  # pass-1 not run: PENDING, never a pass
    assert r["families"]["families"]["longitudinal"]["status"] == "PENDING" and r["families"]["ok"] is None
    assert r["variance"]["inference"].startswith("zero by CTRL-DET") and r["tier"].startswith("T1")
    # the numbers equal an independent recomputation from the tables
    pk = _z(out / "picks.npz")
    T = RD.load_tables(world["cfg"]["tbl"])
    tok = [str(t) for t in pk["token"]]
    d = np.array([(T[t]["tr"]["pdms"][pk["k_s0"][i]] - T[t]["tr"]["pdms"][pk["k_c1_banked"][i]]) * 100 for i, t in enumerate(tok)])
    assert r["D0_s0_minus_c1"]["pdms"]["point"] == pytest.approx(float(d.mean()))
    # Amendment 4 sec 3: the harness-CSV delta is printed beside the judged one; with CTRL-T-c PASS it equals the table delta
    assert r["descriptive_harness_csv_delta"]["s0"]["pdms"]["point"] == pytest.approx(float(d.mean()), abs=1e-4)
    assert (out / "VERDICT_L2.txt").read_text().startswith("L2-NAVTEST-READ REHEARSAL")


def test_regression_table_vs_harness_disagreement_turns_ctrl_t_red_and_the_stage_invalid(world):
    r, _ = _read(world, "badcsv", mutate_csv=True)
    assert r["controls"]["CTRL-T-c"]["status"] == "FAIL"
    assert r["outcome"] == "INVALID" or r["run_stamp"].startswith("REHEARSAL")                # the stamp is REHEARSAL on the fixture; the outcome is what decides
    assert r["outcome"] == "INVALID"


# ------------------------------------------------------------------------------------------------ the launcher: caches cleared, scorers on the planner's own context, seam row stays C1's pick
def test_launcher_clears_caches_keeps_c1_pick_in_the_seam_row_and_records_meta(world):
    d = _z(world["out"] / "l2_dump.npz")
    meta = json.loads(str(d["meta"]))
    assert meta["caches_cleared_before_first_forward"] >= 0 and meta["scorer_precision"] == "fp32" and set(meta["scorers"]) == {"s0", "s1"}
    assert meta["scorers"]["s0"]["step"] == 500 and meta["scorers"]["s1"]["step"] == 250 and len(meta["scorers"]["s0"]["ckpt_sha256"]) == 64
    bp = _z(world["data"] / "seams/stage2_p5c_c1.proposals.npz")
    assert np.array_equal(d["k_ship"], bp["pick"]) and meta["id_pick_match"] == 20
    assert meta["tf32_read_back"] == {"cudnn_allow_tf32": True, "matmul_allow_tf32": False}


def test_launcher_refuses_a_reserved_scorer_label_and_a_wrong_step_file(world, tmp_path):
    import l2_select as SEL
    with pytest.raises(SystemExit):
        SEL.parse_scorer("id=x/step00500.pt::s0")
    with pytest.raises(SystemExit):
        SEL.step_of("model_final.pt")
    sc = world["run"] / "runs/l2_seed0/ckpt/step00500.pt"
    with pytest.raises(SystemExit):
        NC.load_full_scorer(FX.tiny_c1(), sc, "s0", 250)                                         # the file holds step 500
    with pytest.raises(SystemExit):
        NC.load_full_scorer(FX.tiny_c1(), sc, "s1", 500)                                         # no s1/full in that file
