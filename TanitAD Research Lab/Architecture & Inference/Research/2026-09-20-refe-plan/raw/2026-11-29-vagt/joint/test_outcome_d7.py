#!/usr/bin/env python3
"""test_outcome_d7.py -- outcome() defects found 2026-12-01: (1) ctrl_t False fell through to ADOPT-CANDIDATE (sec. 5: a CTRL-J-T FAIL = INVALID);
(2) families False fell through to ADOPT-CANDIDATE (no sec. 6 outcome names it -> UNNAMED).  Plain asserts, no pytest.  Exit non-zero on any FAIL."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joint_read as J  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (("  " + str(detail)) if detail != "" else ""), flush=True)


def gb(**over):
    """bars of an arm that clears everything up to the ADOPT rung"""
    b = {"P1": True, "P2": True, "P2_bar": J.P2_BAR, "J_pdms_hi": 2.0, "G_separated_worse": [], "G": True, "R": True, "X_shuf_meets_P1": False, "X": True}
    b.update(over)
    return b


def O(b, **kw):
    try:
        return J.outcome(b, **kw)
    except TypeError:                       # unfixed code has no families_rows kwarg: still show the outcome assertions
        kw.pop("families_rows", None)
        return J.outcome(b, **kw)


def main():
    # ---- defect 1: CTRL-J-T FAIL = INVALID
    r = O(gb(), controls_ok=True, ctrl_t=False, families=True)
    check("D1: ctrl_t False (all else clears) -> INVALID", r["outcome"] == "INVALID", r)
    check("D1: INVALID says CTRL-J-T failed", "CTRL-J-T failed" in r.get("why", ""), r.get("why"))
    r = O(gb(), controls_ok=True, ctrl_t=False, families=None)
    check("D1: ctrl_t False, families pending -> INVALID", r["outcome"] == "INVALID", r)
    r = O(gb(J_pdms_hi=-1.0, G=False, G_separated_worse=["dac"]), controls_ok=True, ctrl_t=False, families=True)
    check("D1: ctrl_t False outranks ADVERSE (INVALID is rule 1)", r["outcome"] == "INVALID", r)
    r = O(gb(), controls_ok=True, ctrl_t=False, families=True, parents_blocked=["VAGT"])
    check("D1: ctrl_t False outranks BLOCKED", r["outcome"] == "INVALID", r)
    r = O(gb(), controls_ok=True, ctrl_t=None, families=True)
    check("D1 control: ctrl_t None stays ADOPT-CANDIDATE with CTRL-J-T pending", r["outcome"] == "ADOPT-CANDIDATE" and r["pending"] == ["CTRL-J-T"], r)
    # ---- defect 2: families False -> UNNAMED
    r = O(gb(), controls_ok=True, ctrl_t=True, families=False, families_rows=["VT.TACTICAL.fam_ci.x"])
    check("D2: families False (all else clears) -> UNNAMED", r["outcome"] == "UNNAMED", r)
    check("D2: why names families + no sec. 6 outcome", "families fail" in r.get("why", "") and "no §6 outcome names this" in r.get("why", ""), r.get("why"))
    check("D2: failing rows are included when passed in", r.get("families_rows") == ["VT.TACTICAL.fam_ci.x"], r.get("families_rows"))
    r = O(gb(), controls_ok=True, ctrl_t=None, families=False)
    check("D2: families False with CTRL-J-T pending -> UNNAMED (never ADOPT-CANDIDATE), pending kept", r["outcome"] == "UNNAMED" and r["pending"] == ["CTRL-J-T"], r)
    r = O(gb(), controls_ok=True, ctrl_t=True, families=False)
    check("D2: families False without rows still UNNAMED", r["outcome"] == "UNNAMED", r)
    for nm, b, exp in (("ADVERSE", gb(J_pdms_hi=-1.0), "ADVERSE"), ("SHORT", gb(P2=False), "SHORT"), ("SINGLE-SEED", gb(R=False), "SINGLE-SEED")):
        check(f"D2: {nm} keeps precedence over families False", O(b, controls_ok=True, ctrl_t=True, families=False)["outcome"] == exp)
    check("D2: BLOCKED keeps precedence", O(gb(), controls_ok=True, ctrl_t=True, families=False, parents_blocked=["VAGT"])["outcome"] == "BLOCKED")
    check("D2: INVALID (control False) keeps precedence", O(gb(), controls_ok=False, ctrl_t=True, families=False)["outcome"] == "INVALID")
    check("D2: INVALID (X meets P1) keeps precedence", O(gb(X_shuf_meets_P1=True, X=False), controls_ok=True, ctrl_t=True, families=False)["outcome"] == "INVALID")
    check("D2: X not read keeps its UNNAMED (why unchanged)", O(gb(X=None), controls_ok=True, ctrl_t=True, families=False)["why"] == "X not read")
    # ---- unchanged ladder
    check("all pass -> ADOPT", O(gb(), controls_ok=True, ctrl_t=True, families=True)["outcome"] == "ADOPT")
    check("families pending -> ADOPT-CANDIDATE", O(gb(), controls_ok=True, ctrl_t=True, families=None)["outcome"] == "ADOPT-CANDIDATE")
    nf = sum(1 for _, ok in RESULTS if not ok)
    print(f"\n{len(RESULTS) - nf} / {len(RESULTS)} PASS, {nf} FAIL")
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
