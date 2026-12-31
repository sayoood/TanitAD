"""test_r9_d1_verdict.py -- the refcv9 D1 early-read judge (REFCV9_DESIGN 4.4 / E3), on SYNTHETIC JSONs.  CPU only, no model, no GPU, no scipy.

CONTINUE case; each of the three sealed clauses failing ALONE -> STOP-DIAGNOSE naming exactly that clause; ties PASS; NOT-COMPUTABLE -> STOP (never dropped); every REFUSED
case (HOLD / non-DEV, missing split or tier stamp, one planner file on both seeds, bad estimator, keys outside the closed set, bars in INPUTS); the four families are REPORTED
BESIDE the verdict and cannot change it; STRATEGIC is REPORT-ONLY (PI 2026-11-16); a control that must read an exact known value; and DELIBERATE-REGRESSION arms: the judge is mutated in a temp copy
(`>=` -> `>`, clause (c) dropped, the HOLD refusal removed) and the SAME inputs must then give the wrong answer (the arm goes RED).
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SCRIPT = SCRIPTS / "r9_d1_verdict.py"


def load(path, name="r9_d1_verdict_mod"):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V = load(SCRIPT)


def row(delta, better="lower", sep=False):
    lo, hi = (delta - 0.01, delta + 0.01) if sep else (delta - 1.0, delta + 1.0)
    return {"delta": delta, "lo": lo, "hi": hi, "separated": bool(sep), "better": better, "n": 100}


def good_docs(seed):
    """D1 beats K2 on all three clauses; the families have no separated-worse row."""
    ev_d1 = {"tier": "T0 (label level)", "split": "dev", "boxes": {"ap2m_all": {"point": 0.40}}, "nearfield": {"ci": {V.MAP_KEY: {"point": 0.80}}}, "n_windows": 900, "n_clips": 70,
             "estimator": "episode-cluster bootstrap over clips, B=2000 seed=0"}
    ev_k2 = {"tier": "T0 (label level)", "split": "dev", "boxes": {"ap2m_all": {"point": 0.33}}, "nearfield": {"ci": {V.MAP_KEY: {"point": 0.55}}}}

    def s6c(rate, arm):
        return {"rate": rate, "n": 400, "tier": "T1 self-action open loop", "split": "x/DEV_HOLD_SPLIT.json", "split_sha256": "ab" * 32,
                "dev_filter": {"trace_windows": 400}, "infer_seed": int(seed), "trace": f"/o/E2_{arm}_mapsel/trace_s{seed}.npz"}
    fams = {"tier": "T1 self-action open loop", "windows": "DEV (DEV_HOLD_SPLIT.json); HOLD is never read", "mode": "families",
            "rows": {"LONGITUDINAL": {"ade_m": row(-0.2, "lower", True), "speed_err": row(0.0)}, "LATERAL": {"curv_err": row(-0.01, "lower")},
                     "TACTICAL": {"decision_acc": row(0.02, "higher")}}}
    return {"eval_d1": ev_d1, "eval_k2": ev_k2, "s6c_d1": s6c(0.08, "K2"), "s6c_k2": s6c(0.18, "K0"), "families": fams}


def all_docs():
    return {"0": good_docs("0"), "1": good_docs("1")}


def both(f):
    d = all_docs()
    for s in d:
        f(d[s])
    return d


def write(tmp, docs, extra_top=None, mutate_paths=None):
    """docs = {seed: {key: doc|None}} -> INPUTS.json.  eval files are shared by both seeds (deterministic perception); the planner files are per seed."""
    tmp.mkdir(parents=True, exist_ok=True)
    seeds = {}
    for s, d in docs.items():
        seeds[s] = {}
        for k, doc in d.items():
            if doc is None:
                seeds[s][k] = None
                continue
            p = tmp / (f"{k}.json" if k.startswith("eval") else f"{k}_s{s}.json")
            p.write_text(json.dumps(doc), encoding="utf-8")
            seeds[s][k] = p.as_posix()
    if mutate_paths:
        mutate_paths(seeds)
    inp = tmp / "INPUTS.json"
    inp.write_text(json.dumps({"schema": "r9d1-inputs-v1", "seeds": seeds, **(extra_top or {})}), encoding="utf-8")
    return inp


def run(tmp, docs, mod=None, **kw):
    mod = mod or V
    out = tmp / "out"
    rc = mod.main(["--inputs", str(write(tmp, docs, **kw)), "--out-dir", str(out)])
    if not (out / "D1_VERDICT.json").is_file():
        return rc, None, None
    return rc, json.loads((out / "D1_VERDICT.json").read_text(encoding="utf-8")), (out / "D1_VERDICT.md").read_text(encoding="utf-8")


def refused(tmp, docs, **kw):
    out = tmp / "out"
    rc = V.main(["--inputs", str(write(tmp, docs, **kw)), "--out-dir", str(out)])
    return rc, out.exists()


def test_rule_is_sealed_verbatim_and_has_three_clauses():
    assert V.RULE == ("**D1 early branch** at stable step 30,000 decayed over 6,000 steps, read on DEV: continue iff D1's map primary and box AP@2 m are ≥ K2's and its "
                      "sidewalk rate ≤ K2's; else stop the stable phase and diagnose. D1 is a monitor, never a deliverable.")
    assert [c[0] for c in V.CLAUSES] == ["a", "b", "c"]


def test_continue_case_and_exact_control_values(tmp_path):
    rc, v, md = run(tmp_path, all_docs())
    assert rc == 0 and v["verdict"] == "CONTINUE" and v["failing_clauses"] == []
    assert [c["status"] for c in v["clauses"]] == ["PASS"] * 3
    # CONTROL: the three deltas must read their exact known values (0.80-0.55, 0.40-0.33, 0.08-0.18)
    a, b, c = (cl["per_seed"]["0"] for cl in v["clauses"])
    assert a["delta"] == pytest.approx(0.25, abs=1e-12) and b["delta"] == pytest.approx(0.07, abs=1e-12) and c["delta"] == pytest.approx(-0.10, abs=1e-12)
    assert "D1 early-read verdict: CONTINUE" in md and "sha256" in md and "T0" in md and "T1" in md and "DEV" in md
    assert a["sources"]["eval_d1"]["sha256"] and a["sources"]["eval_d1"]["path"].endswith("eval_d1.json")


def flip_a(d): d["eval_d1"]["nearfield"]["ci"][V.MAP_KEY]["point"] = 0.50          # below K2's 0.55
def flip_b(d): d["eval_d1"]["boxes"]["ap2m_all"]["point"] = 0.30                    # below K2's 0.33
def flip_c(d): d["s6c_d1"]["rate"] = 0.20                                           # above K2's 0.18 (lower is better)


@pytest.mark.parametrize("cid,flip", [("a", flip_a), ("b", flip_b), ("c", flip_c)])
def test_each_clause_failing_alone_names_that_clause(tmp_path, cid, flip):
    rc, v, md = run(tmp_path, both(flip))
    assert rc == 1 and v["verdict"] == "STOP-DIAGNOSE"
    assert [f["id"] for f in v["failing_clauses"]] == [cid] and v["failing_clauses"][0]["next_lever"].startswith("stop the stable phase")
    assert f"({cid})" in md and "STOP-DIAGNOSE names clause" in md


def test_planner_clause_must_hold_at_both_seeds(tmp_path):
    d = all_docs()
    d["1"]["s6c_d1"]["rate"] = 0.25
    rc, v, _ = run(tmp_path, d)
    assert rc == 1 and [f["id"] for f in v["failing_clauses"]] == ["c"] and v["failing_clauses"][0]["seeds"] == ["1"]
    assert v["clauses"][2]["per_seed"]["0"]["status"] == "PASS" and v["clauses"][2]["per_seed"]["1"]["status"] == "FAIL"


def tie(d):
    d["eval_d1"]["nearfield"]["ci"][V.MAP_KEY]["point"] = d["eval_k2"]["nearfield"]["ci"][V.MAP_KEY]["point"]
    d["eval_d1"]["boxes"]["ap2m_all"]["point"] = d["eval_k2"]["boxes"]["ap2m_all"]["point"]
    d["s6c_d1"]["rate"] = d["s6c_k2"]["rate"]


def test_ties_pass(tmp_path):
    rc, v, _ = run(tmp_path, both(tie))
    assert rc == 0 and v["verdict"] == "CONTINUE"
    assert all(cl["per_seed"]["0"]["delta"] == 0.0 for cl in v["clauses"])


def test_not_computable_is_stop_never_dropped(tmp_path):
    d = all_docs()
    for s in d:
        del d[s]["eval_d1"]["nearfield"]
        d[s]["s6c_k2"] = None                                           # no S6c file for that arm
    rc, v, _ = run(tmp_path / "a", d)
    assert rc == 1 and [(f["id"], f["status"]) for f in v["failing_clauses"]] == [("a", "NOT-COMPUTABLE"), ("c", "NOT-COMPUTABLE")]
    d = all_docs()
    for s in d:                                                         # the eval file is ONE file shared by both seeds (written last-wins by the fixture)
        d[s]["eval_k2"]["boxes"]["ap2m_all"]["point"] = float("nan")
    rc, v, _ = run(tmp_path / "b", d)
    assert rc == 1 and [(f["id"], f["status"]) for f in v["failing_clauses"]] == [("b", "NOT-COMPUTABLE")]


def test_refuses_hold_and_non_dev_and_missing_stamps(tmp_path):
    def hold(d): d["eval_d1"]["split"] = "hold"
    assert refused(tmp_path / "h", both(hold)) == (2, False)
    cases = [("eval_d1", "split", None), ("eval_k2", "tier", None), ("s6c_d1", "tier", None), ("s6c_k2", "split_sha256", None),
             ("families", "windows", "HOLD (eval139 odd half)"), ("families", "tier", None), ("s6c_d1", "dev_filter", None)]
    for i, (key, field, bad) in enumerate(cases):
        def f(d, key=key, field=field, bad=bad):
            if bad is None:
                d[key].pop(field)
            else:
                d[key][field] = bad
        assert refused(tmp_path / f"m{i}", both(f)) == (2, False), (key, field)


def test_refuses_a_path_that_names_a_hold_input(tmp_path):
    def rename(seeds):
        for s in seeds:
            src = Path(seeds[s]["s6c_d1"])
            dst = src.with_name(f"S6C_hold_s{s}.json")
            src.rename(dst)
            seeds[s]["s6c_d1"] = dst.as_posix()
    assert refused(tmp_path / "p", all_docs(), mutate_paths=rename) == (2, False)
    d = all_docs()
    d["0"]["s6c_d1"]["trace"] = "/o/E2_K2_mapsel/trace_hold_s0.npz"
    assert refused(tmp_path / "q", d) == (2, False)


def test_refuses_seed_swap_one_planner_file_on_both_seeds_and_same_arm_twice(tmp_path):
    d = all_docs()
    d["1"]["s6c_d1"]["infer_seed"] = 0                                    # a seed-1 slot holding a seed-0 score
    assert refused(tmp_path / "swap", d) == (2, False)
    for k in ("s6c_d1", "s6c_k2", "families"):
        def same(seeds, k=k):
            seeds["1"][k] = seeds["0"][k]
        assert refused(tmp_path / k, all_docs(), mutate_paths=same) == (2, False), k

    def same_arm(seeds):
        for s in seeds:
            seeds[s]["eval_k2"] = seeds[s]["eval_d1"]
    assert refused(tmp_path / "arm", all_docs(), mutate_paths=same_arm) == (2, False)


@pytest.mark.parametrize("bad", ["overlapping_holdout_se", "8-split episode-disjoint jackknife"])
def test_refuses_a_non_decision_grade_estimator(tmp_path, bad):
    d = all_docs()
    d["0"]["families"]["rows"]["LATERAL"]["curv_err"]["estimator"] = bad
    assert refused(tmp_path / "f", d) == (2, False)
    d = all_docs()
    for s in d:                                                         # the eval file is shared by both seeds (written last-wins by the fixture)
        d[s]["eval_d1"]["estimator"] = bad
    assert refused(tmp_path / "e", d) == (2, False)


def test_refuses_keys_outside_the_closed_set_and_any_bar(tmp_path, capsys):
    assert refused(tmp_path / "x", all_docs(), extra_top={"surprise": 1}) == (2, False)
    for i, extra in enumerate([{"bar": 0.5}, {"map_threshold": 0.9}, {"margin": 0.01}]):
        capsys.readouterr()
        assert refused(tmp_path / f"b{i}", all_docs(), extra_top=extra) == (2, False)
        assert "bars / thresholds" in capsys.readouterr().err
    d = all_docs()
    d["0"]["bar"] = None
    capsys.readouterr()
    assert refused(tmp_path / "sk", d) == (2, False) and "bars / thresholds" in capsys.readouterr().err
    assert refused(tmp_path / "one", {"0": good_docs("0")}) == (2, False)
    assert V.main(["--inputs", str(tmp_path / "nonexistent.json"), "--out-dir", str(tmp_path / "o")]) == 2


def test_families_are_reported_beside_the_verdict_and_never_change_it(tmp_path):
    def bad_family(d):
        d["families"]["rows"]["LATERAL"]["curv_err"] = row(0.05, "lower", True)       # separated WORSE: E2 would clause-fail it; the sealed D1 rule has no such clause
    rc, v, md = run(tmp_path, both(bad_family))
    assert rc == 0 and v["verdict"] == "CONTINUE"
    for s in ("0", "1"):
        fam = v["four_families_beside_the_verdict"][s]
        assert fam["LATERAL"]["status"] == "REPORTED" and fam["LATERAL"]["n_separated_worse"] == 1 and fam["LATERAL"]["rows"]["curv_err"]["separated_worse"] is True
        assert fam["LONGITUDINAL"]["n_separated_better"] == 1
    assert "curv_err" in md and "NOT a clause" in md and "D1 - K2" in md


def test_a_family_without_rows_is_not_computable_with_a_reason(tmp_path):
    def drop(d): del d["families"]["rows"]["TACTICAL"]
    rc, v, md = run(tmp_path, both(drop))
    t = v["four_families_beside_the_verdict"]["0"]["TACTICAL"]
    assert rc == 0 and t["status"] == "NOT-COMPUTABLE" and "no rows" in t["reason"] and t["n_rows"] == 0
    assert "TACTICAL: NOT-COMPUTABLE" in md


def test_strategic_is_report_only_never_a_clause_never_omitted(tmp_path):
    def sup(d): d["families"]["rows"]["STRATEGIC"] = {"x": row(-9.0, "lower", True)}      # a supplied strategic row is SHOWN but can never change the verdict
    rc, v, md = run(tmp_path, both(sup))
    (tmp_path / "none").mkdir()
    rc0, v0, md0 = run(tmp_path / "none", both(lambda d: None))
    assert v["verdict"] == v0["verdict"] and rc == rc0                                     # report-only: the verdict is identical with and without the row
    for s in ("0", "1"):
        st = v["four_families_beside_the_verdict"][s]["STRATEGIC"]
        assert st["status"] == "REPORT-ONLY" and "2026-11-16" in st["reason"] and set(st["rows"]) == {"x"}
        assert v0["four_families_beside_the_verdict"][s]["STRATEGIC"]["status"] == "NOT-SUPPLIED"      # none supplied: stated, never silently omitted, never a pass
    assert "STRATEGIC/x" in md or "- x:" in md
    assert v["strategic"].startswith("REPORT-ONLY")


def test_per_window_rows_use_the_e2_row_scorer_ci_paired_bootstrap(tmp_path):
    eid = [e for e in range(12) for _ in range(5)]
    a = [2.0 + 0.01 * i for i in range(len(eid))]

    def pw(d): d["families"]["rows"]["LATERAL"]["curv_err"] = {"a": a, "b": [x - 1.0 for x in a], "eid": eid, "better": "lower"}
    rc, v, _ = run(tmp_path, both(pw))
    r = v["four_families_beside_the_verdict"]["0"]["LATERAL"]["rows"]["curv_err"]
    assert rc == 0 and r["src"].startswith("ci.paired_episode_cluster_bootstrap") and r["separated_worse"] is True and r["delta"] == pytest.approx(1.0)


def test_the_judge_and_the_inputs_builder_import_no_scipy():
    ops = SCRIPTS.parent / "ops" / "r9d1_read" / "r9d1_inputs.py"
    for p in (SCRIPT, ops):
        src = p.read_text(encoding="utf-8")
        assert "import scipy" not in src and "from scipy" not in src


# ------------------------------------------------------------------------------------------------------------ DELIBERATE-REGRESSION arms
def mutant(tmp, old, new, name):
    d = tmp / name
    d.mkdir(parents=True)
    for f in ("r9_d1_verdict.py", "r9_e2_verdict.py"):
        shutil.copy(SCRIPTS / f, d / f)
    t = (d / "r9_d1_verdict.py").read_text(encoding="utf-8")
    assert t.count(old) == 1, old
    (d / "r9_d1_verdict.py").write_text(t.replace(old, new), encoding="utf-8")
    return load(d / "r9_d1_verdict.py", "mut_" + name)


def test_RED_strict_comparison_mutant_fails_the_ties_case(tmp_path):
    M = mutant(tmp_path, "ok = (d1 >= k2) if higher_better else (d1 <= k2)", "ok = (d1 > k2) if higher_better else (d1 < k2)", "strict")
    rc, v, _ = run(tmp_path / "w", both(tie), mod=M)
    assert rc == 1 and {f["id"] for f in v["failing_clauses"]} == {"a", "b", "c"}    # the real judge reads CONTINUE on exactly this input (test_ties_pass): the arm goes RED


def test_RED_dropping_clause_c_mutant_lets_a_sidewalk_regression_continue(tmp_path):
    M = mutant(tmp_path, '    bad = [c for c in clauses if c["status"] != "PASS"]', '    bad = [c for c in clauses if c["status"] != "PASS" and c["id"] != "c"]', "dropc")
    rc, v, _ = run(tmp_path / "w", both(flip_c), mod=M)
    assert rc == 0 and v["verdict"] == "CONTINUE"                                    # the real judge STOPs on this input (below): the arm goes RED
    rc, v, _ = run(tmp_path / "r", both(flip_c))
    assert rc == 1 and [f["id"] for f in v["failing_clauses"]] == ["c"]


def test_RED_removing_the_hold_refusal_lets_a_hold_eval_through(tmp_path):
    M = mutant(tmp_path, '            if sp.strip().lower() != "dev":', '            if False:', "nohold")

    def hold(d): d["eval_d1"]["split"] = "hold"
    rc, v, _ = run(tmp_path / "w", both(hold), mod=M)
    assert rc == 0 and v is not None                                                 # the real judge REFUSES (rc 2) on this input (below): the arm goes RED
    assert refused(tmp_path / "r", both(hold)) == (2, False)
