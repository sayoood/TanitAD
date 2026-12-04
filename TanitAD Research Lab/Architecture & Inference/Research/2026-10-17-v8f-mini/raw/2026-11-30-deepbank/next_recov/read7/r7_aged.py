"""r7_aged.py -- lever 3's l3_aged.py (aged read engine, STRATEGIC family, age-cost pairs) as a wrapper for the recov_v1 pair T7 - T6 (port of deepbank/read/db_aged.py).
KINDS = (T6, T7, D3K).  Pairs (A minus B, primary first):  T7-T6 (primary at 'aged'),  T7-D3K (beside).  Floor = spread of T6 (the B arm of the primary pair) over seeds, for every pair
of the engine read (the card: "the spread of the B arm (T6) over seeds"; the frozen readers' decide uses each pair's own B arm, and names which in floor_source).
Staging: junctions (no copies): T6 -> deepbank/read/out/t1 (banked) or read7/out/t1 (re-roll fallback), T7 -> read7/out/t1, D3K -> lever 3's out/t1.
identity=True: the T7 slot is a RENAMED COPY of T6's banked dumps (file content untouched, only I10T6 -> I10T7 in names: l3_aged.copy_renamed): the key control, D must read exactly 0."""
import argparse
import io
import json
import os

import r7_common as D
import l3_aged as AG  # noqa: E402

AG.KINDS = D.KINDS
C = AG.C
key, lname, FORMS = AG.key, AG.lname, AG.FORMS


def stage(stage_root, t7_root=None, t6_root=None, identity=False, seeds=(0, 1), ages=("fresh", "aged")):
    """junctions for T6, T7, D3K under stage_root.  identity=True: T7 = renamed copy of T6's banked dumps."""
    t7_root, t6_root = t7_root or D.T7_T1, t6_root or D.T6_T1
    rec = {}
    for age in ages:
        for k in seeds:
            for kd in D.KINDS:
                dst = f"{stage_root}/{key(kd, age, k)}"
                if kd == "T7" and identity:
                    src = f"{t6_root}/{key('T6', age, k)}"
                    if not os.path.isdir(dst):
                        rec[os.path.basename(dst)] = AG.copy_renamed(src, key("T6", age, k), dst, key("T7", age, k))
                    continue
                AG.link_dir(dst, f"{ {'T7': t7_root, 'T6': t6_root, 'D3K': D.L3_T1}[kd] }/{key(kd, age, k)}")
    return rec


def setup(pull, seeds=(0, 1)):
    return AG.setup(pull, seeds, kinds=D.KINDS)


def aged_read(st, log=print):
    """AG.aged_read with the arm slots of this card."""
    K = D.KINDS
    A = {k: lname(k, "aged") for k in K}
    F = {k: lname(k, "fresh") for k in K}
    pa = {"aged:T7_minus_T6": (A["T7"], A["T6"]), "aged:T7_minus_D3K": (A["T7"], A["D3K"])}
    runs_a = [A["T7"], A["T6"], A["D3K"]]
    g = AG.read_group(st, runs_a, pa, A["T6"], log)
    res = {"aged": g}
    pr = {nm: AG.named_cells(g, nm, A["T6"]) for nm in pa} if g["engine_controls_pass"] else None
    s = AG.strategic(st, runs_a, pa, A["T6"], {r: 30 for r in A.values()}, True, log)
    res["aged_strategic"] = s
    if pr and s.get("ALL_PASS"):
        for nm in pr:
            pr[nm]["families"]["STRATEGIC"] = s["pairs"][nm]["family"]
    res["aged_pairs"] = pr
    pc = {f"agecost:{k}": (A[k], F[k]) for k in K}
    g2 = AG.read_group(st, [A[k] for k in K] + [F[k] for k in K], pc, F["T6"], log)
    res["agecost"] = g2
    ac = {nm: AG.named_cells(g2, nm, F["T6"]) for nm in pc} if g2["engine_controls_pass"] else None
    res["agecost_strategic"] = {}
    for k in K:
        s2 = AG.strategic(st, [A[k], F[k]], {f"agecost:{k}": (A[k], F[k])}, F[k], {A[k]: 30, F[k]: 0}, False, log)
        res["agecost_strategic"][k] = s2
        if ac and s2.get("ALL_PASS"):
            ac[f"agecost:{k}"]["families"]["STRATEGIC"] = s2["pairs"][f"agecost:{k}"]["family"]
    res["agecost_pairs"] = ac
    pf = {"fresh:T7_minus_T6": (F["T7"], F["T6"]), "fresh:T7_minus_D3K": (F["T7"], F["D3K"])}
    sf = AG.strategic(st, [F["T7"], F["T6"], F["D3K"]], pf, F["T6"], {F[k]: 0 for k in K}, False, log, grid=False)
    res["fresh_strategic"] = sf
    res["fresh_strategic_families"] = {nm: sf["pairs"][nm]["family"] for nm in pf} if sf.get("ALL_PASS") else None
    res["ALL_CONTROLS_PASS"] = bool(g["engine_controls_pass"] and g2["engine_controls_pass"] and s.get("ALL_PASS") and all(v.get("ALL_PASS") for v in res["agecost_strategic"].values())
                                    and sf.get("ALL_PASS"))
    return res


conv = AG.conv


def __getattr__(name):                     # everything not changed here is l3_aged's, unchanged (strat_decide, named_cells, read_group, step1_check, ...)
    return getattr(AG, name)
