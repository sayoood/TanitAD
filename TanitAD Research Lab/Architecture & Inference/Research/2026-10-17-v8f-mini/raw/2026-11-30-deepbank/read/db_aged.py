"""db_aged.py -- lever 3's l3_aged.py (the aged read engine, STRATEGIC family, age-cost pairs) as a wrapper: KINDS and the pair set change, nothing else.
Pairs (A minus B, primary first; the order keeps lever 3's relative order of the pairs it had): T6-D3K, D3K-RH, then beside T6-D9K.
Staging: D3K, D9K, RH dumps are junctions to lever 3's folders (read in place); T6 is junctioned to deepbank/read/out/t1 (the new rollouts) or, with
identity=True, is a RENAMED COPY of lever 3's D9K dumps (file content untouched, only I10D9K -> I10T6 in names: l3_aged.copy_renamed, the same
operation lever 3 used for RH)."""
import argparse
import io
import json
import os

import db_common as D
import l3_aged as AG  # noqa: E402

AG.KINDS = D.KINDS
C = AG.C
key, lname, FORMS = AG.key, AG.lname, AG.FORMS


def stage(stage_root, t6_root=None, identity=False, seeds=(0, 1), ages=("fresh", "aged")):
    """junctions (D3K, D9K from lever 3; RH from lever 3's rh_dumps; T6 from t6_root) under stage_root.  identity=True: T6 = renamed copy of D9K."""
    rec = {}
    for age in ages:
        for k in seeds:
            for kd in D.KINDS:
                dst = f"{stage_root}/{key(kd, age, k)}"
                if kd == "T6" and identity:
                    src = f"{D.L3_T1}/{key('D9K', age, k)}"
                    if not os.path.isdir(dst):
                        rec[os.path.basename(dst)] = AG.copy_renamed(src, key("D9K", age, k), dst, key("T6", age, k))
                    continue
                root = D.L3_RH if kd == "RH" else (t6_root if kd == "T6" else D.L3_T1)
                AG.link_dir(dst, f"{root}/{key(kd, age, k)}")
    return rec


def setup(pull, seeds=(0, 1)):
    return AG.setup(pull, seeds, kinds=D.KINDS)


def aged_read(st, swap_pair=False, log=print):
    """AG.aged_read with the arm slots of this card.  swap_pair=True is the MUTANT (T6 - D3K read as D3K - T6): the identity comparison must go RED."""
    K = D.KINDS
    A = {k: lname(k, "aged") for k in K}
    F = {k: lname(k, "fresh") for k in K}
    P = (lambda a, b: (b, a)) if swap_pair else (lambda a, b: (a, b))
    pa = {"aged:T6_minus_D3K": P(A["T6"], A["D3K"]), "aged:D3K_minus_RH": (A["D3K"], A["RH"]), "aged:T6_minus_D9K": P(A["T6"], A["D9K"])}
    runs_a = [A["T6"], A["D3K"], A["RH"], A["D9K"]]
    g = AG.read_group(st, runs_a, pa, A["D3K"], log)
    res = {"aged": g}
    pr = {nm: AG.named_cells(g, nm, A["D3K"]) for nm in pa} if g["engine_controls_pass"] else None
    s = AG.strategic(st, runs_a, pa, A["D3K"], {r: 30 for r in A.values()}, True, log)
    res["aged_strategic"] = s
    if pr and s.get("ALL_PASS"):
        for nm in pr:
            pr[nm]["families"]["STRATEGIC"] = s["pairs"][nm]["family"]
    res["aged_pairs"] = pr
    pc = {f"agecost:{k}": (A[k], F[k]) for k in K}
    g2 = AG.read_group(st, [A[k] for k in K] + [F[k] for k in K], pc, F["D3K"], log)
    res["agecost"] = g2
    ac = {nm: AG.named_cells(g2, nm, F["D3K"]) for nm in pc} if g2["engine_controls_pass"] else None
    res["agecost_strategic"] = {}
    for k in K:
        s2 = AG.strategic(st, [A[k], F[k]], {f"agecost:{k}": (A[k], F[k])}, F[k], {A[k]: 30, F[k]: 0}, False, log)
        res["agecost_strategic"][k] = s2
        if ac and s2.get("ALL_PASS"):
            ac[f"agecost:{k}"]["families"]["STRATEGIC"] = s2["pairs"][f"agecost:{k}"]["family"]
    res["agecost_pairs"] = ac
    pf = {"fresh:T6_minus_D3K": P(F["T6"], F["D3K"]), "fresh:D3K_minus_RH": (F["D3K"], F["RH"]), "fresh:T6_minus_D9K": P(F["T6"], F["D9K"])}
    sf = AG.strategic(st, [F["T6"], F["D3K"], F["RH"], F["D9K"]], pf, F["D3K"], {F[k]: 0 for k in K}, False, log, grid=False)
    res["fresh_strategic"] = sf
    res["fresh_strategic_families"] = {nm: sf["pairs"][nm]["family"] for nm in pf} if sf.get("ALL_PASS") else None
    res["ALL_CONTROLS_PASS"] = bool(g["engine_controls_pass"] and g2["engine_controls_pass"] and s.get("ALL_PASS") and all(v.get("ALL_PASS") for v in res["agecost_strategic"].values())
                                    and sf.get("ALL_PASS"))
    return res


conv = AG.conv


def __getattr__(name):                     # everything not changed here is l3_aged's, unchanged (strat_decide, named_cells, read_group, step1_check, ...)
    return getattr(AG, name)
