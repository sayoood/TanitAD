#!/usr/bin/env python3
"""test_d7_final.py -- d7_final.py finalize on SYNTHETIC fixtures (tiny C1 set, fake families reports in vagt_confirm.families_report's shape).  Plain asserts, no pytest.
The real vdt_confirm.to_vdt_families and vdt_read.check_families run unmodified; only the chain-output reader (families_report) and the p5c polarity module are faked.
usage: test_d7_final.py [--scratch DIR]"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d7_final as D  # noqa: E402
import joint_read as J  # noqa: E402
from test_adapters import make_c1  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (("  " + str(detail)) if detail != "" else ""), flush=True)
    return bool(cond)


class FakeP:
    @staticmethod
    def fam_direction(name):
        return "higher"


def comp(point=0.0, lo=-1.0, hi=1.0):
    return {"diff": {"point": point, "lo": lo, "hi": hi}, "adverse": bool(hi < 0)}


def rep(arm, n=D.N_FULL, drop=None, worse=None, rehearsal=False):
    """one arm's families_report in vagt_confirm.families_report's shape.  drop = family name left empty; worse = (family, component) separated worse."""
    fams = {}
    for f in ("LONGITUDINAL", "LATERAL"):
        cs = {"a": comp(), "b": comp()}
        if worse and worse[0] == f:
            cs[worse[1]] = comp(-2.0, -3.0, -1.0)
        fams[f] = {"present": f != drop, "components": cs if f != drop else {}}
    ds = {"x": {"point": 0.0, "ci95": [-1.0, 1.0]}}
    if worse and worse[0] == "TACTICAL":
        ds["adh"] = {"point": -2.0, "ci95": [-3.0, -1.0]}
    fams["TACTICAL"] = {"present": "TACTICAL" != drop, "components": {"t": comp()}, "command_adherence": {"paired_deltas": ds, "rehearsal": rehearsal},
                        "selection_quality": {"paired_vs_C1pick": {"q": {"point": 0.0, "ci95": [-1.0, 1.0], "direction": "higher"}}}}
    fams["STRATEGIC"] = {"present": "STRATEGIC" != drop, "paired_deltas": {"s": {"point": 0.0, "ci95": [-1.0, 1.0]}} if "STRATEGIC" != drop else {}}
    if worse and worse[0] == "STRATEGIC":
        fams["STRATEGIC"]["paired_deltas"]["s2"] = {"point": -2.0, "ci95": [-3.0, -1.0]}
    allp = all(v["present"] for v in fams.values())
    nw = bool(worse is None)
    return {"arm": arm, "window": {"n_tokens": n}, "families": fams, "all_four_present": allp, "none_worse_on_binding_components": nw}


def reporter_for(**kw):
    def r(fam_dir, arm, P, base="C1pick"):
        # the finalize labels are VT (= J) and VTr (= J-r); faults are injected on J (VT) only, as the guard arm
        return rep(arm, **(kw if arm == "VT" else {k: v for k, v in kw.items() if k == "n"}))
    return r


def good_bars():
    return {"P1": True, "P2": True, "P2_bar": J.P2_BAR, "J_pdms_hi": 2.0, "G_separated_worse": [], "G": True, "R": True, "X_shuf_meets_P1": False, "X": True}


def write_read(path, **over):
    rd = {"tool": "joint_read/1", "R_star_J": "agg32", "bars": good_bars(), "controls": {"CTRL-J-REG": {"pass": True}}, "controls_ok": True, "parents_blocked": [],
          "outcome": {"outcome": "ADOPT-CANDIDATE"}, "goal_status": {"goal": 94.55}}
    rd.update(over)
    Path(path).write_text(json.dumps(rd), encoding="utf-8")


def write_csv(path, c1, k, perturb=0.0):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["token"] + list(J._CSV_COLS))
        for i, t in enumerate(c1.tokens):
            w.writerow([t] + [float(c1.T[m][i, k[i]]) + (perturb if cn == "score" else 0.0) for cn, m in J._CSV_COLS.items()])
        w.writerow(["average"] + [0.0] * len(J._CSV_COLS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default="F:/vagt_run/tmp/d7final_test")
    a = ap.parse_args()
    sc = Path(a.scratch)
    shutil.rmtree(sc, ignore_errors=True)
    sc.mkdir(parents=True)
    c1 = make_c1(N=60, full=True)
    rng = np.random.default_rng(1)
    kJ = rng.integers(0, 64, c1.N)
    read = sc / "READ_JOINT.json"
    write_read(read)
    J.export_seam_picks(sc / "joint_picks.npz", c1, {"J": kJ, "J-r": (kJ + 1) % 64})
    write_csv(sc / "h.csv", c1, kJ)
    write_csv(sc / "h_bad.csv", c1, (kJ + 1) % 64)
    fd = sc / "fam"
    (fd / "families").mkdir(parents=True)
    (fd / "families" / "famci_VT_vs_C1pick.json").write_text("{}")

    def run(tag, csvp=None, fam=False, reporter=None, **kw):
        return D.finalize(read, sc / f"final_{tag}.json", csv_path=csvp, fam_dir=(fd if fam else None), picks_path=sc / "joint_picks.npz", c1=c1, P=FakeP, reporter=reporter, **kw)

    r = run("absent")
    check("all absent -> ADOPT-CANDIDATE with CTRL-J-T and FAMILIES pending", r["outcome"]["outcome"] == "ADOPT-CANDIDATE" and r["outcome"]["pending"] == ["CTRL-J-T", "FAMILIES"], r["outcome"])
    check("all absent: evidence is PROVISIONAL", r["evidence"].startswith("PROVISIONAL"))
    r = run("csvbad", csvp=sc / "h_bad.csv", fam=True, reporter=reporter_for())
    check("CSV mismatch -> INVALID, why CTRL-J-T failed", r["outcome"]["outcome"] == "INVALID" and "CTRL-J-T failed" in r["outcome"]["why"], r["outcome"])
    r = run("fam_missing", csvp=sc / "h.csv", fam=True, reporter=reporter_for(drop="STRATEGIC"))
    check("one family missing -> UNNAMED naming the missing row", r["outcome"]["outcome"] == "UNNAMED" and any("STRATEGIC" in x for x in r["outcome"]["families_rows"]), r["outcome"])
    r = run("fam_worse", csvp=sc / "h.csv", fam=True, reporter=reporter_for(worse=("LATERAL", "b")))
    check("a binding component separated worse -> UNNAMED naming it", r["outcome"]["outcome"] == "UNNAMED" and any("LATERAL" in x and "WORSE" in x for x in r["outcome"]["families_rows"]), r["outcome"])
    r = run("fam_worse_tac", csvp=sc / "h.csv", fam=True, reporter=reporter_for(worse=("TACTICAL", "adh")))
    check("worse on a command-adherence component -> UNNAMED", r["outcome"]["outcome"] == "UNNAMED", r["outcome"])
    r = run("fam_worse_strat", csvp=sc / "h.csv", fam=True, reporter=reporter_for(worse=("STRATEGIC", "s2")))
    check("worse on a STRATEGIC component -> UNNAMED (strategic in full)", r["outcome"]["outcome"] == "UNNAMED", r["outcome"])
    r = run("all_pass", csvp=sc / "h.csv", fam=True, reporter=reporter_for())
    check("all pass -> ADOPT", r["outcome"]["outcome"] == "ADOPT" and r["outcome"]["pending"] == [] and r["evidence"] == "MEASURED on this run", r["outcome"])
    check("ADOPT output: sha256 of read, picks, csv and families files recorded", {"read_json", "joint_picks", "harness_csv", "families_files"} <= set(r["inputs"]) and all(len(v) == 64 for v in r["inputs"]["families_files"].values()) and len(r["inputs"]["harness_csv"]["sha256"]) == 64)
    check("output file written and parses", json.loads((sc / "final_all_pass.json").read_text())["outcome"]["outcome"] == "ADOPT")
    r = run("csv_only", csvp=sc / "h.csv")
    check("CSV pass, families absent -> ADOPT-CANDIDATE, FAMILIES pending", r["outcome"]["outcome"] == "ADOPT-CANDIDATE" and r["outcome"]["pending"] == ["FAMILIES"], r["outcome"])
    r = run("fam_only", fam=True, reporter=reporter_for())
    check("families pass, CSV absent -> ADOPT-CANDIDATE, CTRL-J-T pending", r["outcome"]["outcome"] == "ADOPT-CANDIDATE" and r["outcome"]["pending"] == ["CTRL-J-T"], r["outcome"])
    r = run("fam_subset", csvp=sc / "h.csv", fam=True, reporter=reporter_for(n=50))
    check("families on a 50-token window never decide (PENDING, not ADOPT)", r["families_ok"] is None and r["outcome"]["outcome"] == "ADOPT-CANDIDATE", r["outcome"])
    r = run("fam_rehearsal", csvp=sc / "h.csv", fam=True, reporter=reporter_for(rehearsal=True))
    check("a rehearsal window never decides", r["families_ok"] is None and r["outcome"]["outcome"] == "ADOPT-CANDIDATE", r["outcome"])
    # outcome precedence is the stored bars': a SHORT read stays SHORT whatever the families say
    write_read(read, bars=dict(good_bars(), P2=False))
    r = run("short", csvp=sc / "h.csv", fam=True, reporter=reporter_for(drop="LATERAL"))
    check("stored bars decide precedence: P2 fail stays SHORT over a families failure", r["outcome"]["outcome"] == "SHORT", r["outcome"])
    write_read(read, parents_blocked=["VAGT"])
    check("stored parents_blocked is honoured -> BLOCKED", run("blocked", csvp=sc / "h.csv", fam=True, reporter=reporter_for())["outcome"]["outcome"] == "BLOCKED")
    bad = json.loads(read.read_text())
    del bad["parents_blocked"]
    read.write_text(json.dumps(bad))
    try:
        run("old_read")
        refused = False
    except SystemExit as e:
        refused = "parents_blocked" in str(e)
    check("a READ json lacking parents_blocked is REFUSED (fail loud, not defaulted)", refused)
    # cmd prints, never runs
    t = D.cmd_text()
    check("cmd text names seams, run_fam_chain_ds.sh, the harness CSV and finalize", all(s in t for s in ("vdt_confirm.py seams", "run_fam_chain_ds.sh", "harness_vt.csv", "d7_final.py finalize", "joint_picks.npz")))
    nf = sum(1 for _, ok in RESULTS if not ok)
    print(f"\n{len(RESULTS) - nf} / {len(RESULTS)} PASS, {nf} FAIL")
    shutil.rmtree(sc, ignore_errors=True)
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
