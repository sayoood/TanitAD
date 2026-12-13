r"""read_acfam_b2.py -- ADD185 AM2 (box-2 arms) four-family reader, bar 3 of card section 5 and the machine check of AM2 section 3. Derived from read_acfam_a185.py (unedited; itself from read_acfam_a179.py / a157 / axc1d): the engines, the pinned
family rule (rhacc10k/read/read_rhacc10k.py sha256 0a4408b1..., imported as a module, sha asserted) and the cell conventions are the same; only the arm tables differ. CPU only; reads the box-2 T1-kin dumps <pull>/AC_<ARM>_s<m>/ ; trains and rolls out nothing.

  python read_acfam_b2.py --pull C:/Users/Admin/v8proof_reads_a185b2/fam/pull --out C:/Users/Admin/v8proof_reads_a185b2/fam/read/acfam_b2

Lever pairs (bar 3; A minus B, ONE base = RH_s0, two-level bootstrap B 2,000 with one seed level): V2DB-C0R0B and V2DBb-C0R0Bb (each box-2 arm against its own-seed BOX-2 control).
Floor pair (beside every lever cell; AM2 cost floor pair): FLOOR C0R0Bb-C0R0B.
Machine pairs (AM2 section 3, beside, decide no name): MACH C0R0B-C0R0, MACH C0R0Bb-C0R0b, MACH V2TB-V2T (box-2 minus POD dump of ADD157 / ADD184).
Beside pairs (decide no name): V2DB-V2TB (same machine) and V2DB-U2D10 (ADD182's pod dump: cross-machine, valid to read only if the machine check does not say not-to-pool).
The pull folder holds the five new dumps (box 2) AND verified copies of the pod dumps of ADD157 (C0R0_s0, C0R0b_s0), ADD184 (V2T_s0) and ADD182 (U2D10_s0) (run_assemble_b2.sh step 0).
Families: LONGITUDINAL / LATERAL / TACTICAL cells from q3_read_r3.py (--same-sign) through read_rhacc10k.sub_read; STRATEGIC (route goal, PI ruling 11-16) read in full through read_rhacc10k.strategic_engine, pos cell at 30/50/80 m, third tick.
Bar 3 (card section 5): "no cell of the four families separated worse than its C0 arm" = the pooled paired interval lies entirely on the worse side (every cell is an error: lower bound > 0). The module's own verdict is printed beside, never used for the bar.
Headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py (run_assemble_b2.sh) and carried BESIDE by assemble_b2.py; it does not decide bar 3.
Missing inputs are reported per family with the reason and n, never dropped silently. Exit 0 whenever the file was written."""
import argparse
import hashlib
import importlib.util
import io
import json
import os
import sys
import time

MODULE_PATH = "F:/TanitAD-scratch/v8proof/rhacc10k/read/read_rhacc10k.py"
MODULE_SHA = "0a4408b1f6abbc9ca635568ae2a0ac258d3ade8a12b9957eaae7a66567c08c73"
DEFAULT_PULL = "C:/Users/Admin/v8proof_reads_a185b2/fam/pull"
B_BOOT = 2000
TIER = "T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance"
EST_FAM = "two-level bootstrap (seeds = bases, then episodes), paired window differences A minus B, B %d, rng 0 (q3_read_r3.py / hierrep_read.py, unchanged), 95%% percentile interval" % B_BOOT
EST_STRAT = "paired episode-cluster bootstrap pooled over bases, B %d, rng 0 (strat_roll_read.boot, unchanged), 95%% percentile interval" % B_BOOT
FAMS = ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC")
EXPECT_FILES = 141
# arm suffixes (without the AC_ prefix) and their bases
SEEDS_ALL = {"C0R0B": (0,), "V2DB": (0,), "C0R0Bb": (0,), "V2DBb": (0,), "V2TB": (0,), "C0R0": (0,), "C0R0b": (0,), "V2T": (0,), "U2D10": (0,)}          # box-2 runs; C0R0 / C0R0b / V2T = POD dumps (machine check), U2D10 = ADD182 pod dump (beside)
LEVER_PAIRS = {"V2DB-C0R0B": ("V2DB", "C0R0B"), "V2DBb-C0R0Bb": ("V2DBb", "C0R0Bb")}          # each arm against its OWN-seed box-2 control (AM2 section 3): seed 0 and seed 100
BASE0_PAIRS = {"FLOOR C0R0Bb-C0R0B": ("C0R0Bb", "C0R0B")}                                         # the AM2 cost floor pair, on box 2
MACHINE_PAIRS = {"MACH C0R0B-C0R0": ("C0R0B", "C0R0"), "MACH C0R0Bb-C0R0b": ("C0R0Bb", "C0R0b"), "MACH V2TB-V2T": ("V2TB", "V2T")}          # AM2 machine check: box-2 minus pod; beside
BESIDE_PAIRS = {"V2DB-V2TB": ("V2DB", "V2TB"), "V2DB-U2D10": ("V2DB", "U2D10")}          # card section 5 beside: the dose's own effect (same machine) and the target form's (vs ADD182's scalar twin, pod); decide no name
ROLE = {"V2DB-C0R0B": "named arm V2DB_s0 against C0R0B_s0 (box 2, seed 0; bar 3 of ACTCONS-V2D)", "V2DBb-C0R0Bb": "seed replicate V2DBb_s0 against C0R0Bb_s0 (box 2, fine-tune seed 100; bar 3 of ACTCONS-V2D)",
        "FLOOR C0R0Bb-C0R0B": "beside (the AM2 floor pair: fine-tune seed 100 minus seed 0 of the C0 recipe, both trained on box 2)",
        "MACH C0R0B-C0R0": "AM2 machine check, beside: box-2 C0R0B_s0 minus pod C0R0_s0 (decides no name)", "MACH C0R0Bb-C0R0b": "AM2 machine check, beside: box-2 C0R0Bb_s0 minus pod C0R0b_s0 (decides no name)",
        "MACH V2TB-V2T": "AM2 machine check, beside: box-2 V2TB_s0 minus pod V2T_s0 (decides no name)",
        "V2DB-V2TB": "beside: V2DB_s0 minus V2TB_s0, both box 2 (the dose's own effect; decides no name)", "V2DB-U2D10": "beside: V2DB_s0 (box 2) minus ADD182's U2D10_s0 (pod; cross-machine, see the machine check; decides no name)"}
SPREAD = "C0R0B"


def load_module(path=MODULE_PATH):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    if h.hexdigest() != MODULE_SHA:
        raise SystemExit("REFUSED: %s sha256 %s != card pin %s" % (path, h.hexdigest(), MODULE_SHA))
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec = importlib.util.spec_from_file_location("read_rhacc10k_pinned", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, h.hexdigest()


def inventory(M, pull, prefix, arms_seeds):
    """per (arm, seed): dump files, ticks file, reason when absent"""
    inv = {}
    for arm, seeds in arms_seeds.items():
        for m in seeds:
            nm = M.key_of(prefix + arm, m)
            n = len(M.dump_files(pull, prefix + arm, m))
            tick = os.path.join(pull, nm, "ticks", "ticks_%s_m10_causal_heads.npz" % nm)
            ent = {"dump_files": n, "dump_ok": n == EXPECT_FILES, "ticks_ok": os.path.isfile(tick)}
            why = []
            if not os.path.isdir(M.run_dir(pull, prefix + arm, m)):
                why.append("run folder %s absent" % M.run_dir(pull, prefix + arm, m))
            elif n != EXPECT_FILES:
                why.append("dump has %d ep files, expected %d" % (n, EXPECT_FILES))
            if not ent["ticks_ok"]:
                why.append("ticks file absent")
            ent["reason"] = "; ".join(why)
            inv[nm] = ent
    return inv


def cell_row(c, fam, est, tier=TIER):
    """one cell of the output: numbers carry tier, estimator, B and n episodes"""
    lo, hi = c["interval"]
    return {"family": fam, "D": c["D"], "interval": [lo, hi], "per_seed": c["per_seed"], "module_verdict": c["verdict"],
            "separated_worse": bool(lo is not None and lo > 0), "separated_better": bool(hi is not None and hi < 0),
            "n_episodes": c.get("n_episodes"), "n_windows_per_seed": c.get("n_windows_per_seed"), "estimator": est, "B": B_BOOT, "tier": tier}


def fam_cells_of(M, q3pair):
    cells = M.cells_of(q3pair["families"])
    out = {}
    for k, c in cells.items():
        raw = q3pair["families"][k]
        c = dict(c)
        c["n_episodes"], c["n_windows_per_seed"] = raw.get("n_episodes"), raw.get("n_windows_per_seed")
        out[k] = cell_row(c, k.split(":")[0], EST_FAM)
    return out


def strat_cells_of(sp, n_ep=None):
    out = {}
    for p in sp["pos_30_50_80m_third_tick"]:
        c = {"D": p["mean"], "interval": [p["lo"], p["hi"]], "per_seed": p["per_seed"], "verdict": p["verdict"], "n_windows_per_seed": p.get("n_per_seed"), "n_episodes": n_ep}
        out["STRATEGIC:pos_%dm_tick3" % int(p["arc_m"])] = cell_row(c, "STRATEGIC", EST_STRAT)
    return out


def run_q3(M, a, pull, prefix, out_dir, pairs, seeds, spread_arm):
    """q3_read_r3.py through the module's sub_read (subprocess, CPU). returns (rc, result dict or None)"""
    M.SPREAD_ARM = prefix + spread_arm                                                         # sub_read takes the spread arm from this module global
    ns = argparse.Namespace(q3_dir=a.q3_dir, stageb_dir=a.stageb_dir, tev_dir=a.tev_dir, join=a.join, bank=a.bank, pull=pull, seeds=tuple(seeds))
    pr = ",".join("%s%s:%s%s" % (prefix, x, prefix, y) for x, y in pairs)
    rc, cmd = M.sub_read(ns, a.q3_dir, "q3_read_r3.py", out_dir, pr, os.path.basename(out_dir) + ".log", extra=("--same-sign",))
    return rc, M.jl(os.path.join(out_dir, "RESULT_Q3.json")), cmd


def run_strat(M, a, pull, prefix, runs, pairs, s3, seeds, log):
    ns = argparse.Namespace(seeds=tuple(seeds), pull=pull, tracks=a.tracks, join=a.join, tree_ov=a.tree_ov)
    # p_of: s5 of the engine compares first-tick cells across the runs of one GROUP (run[0]); all AC arms start with 'A' although they are different models,
    # so only the s3 arm stays in the group (s5 then has n_comparisons 0, "not judged", stated in the output); p_of > 0 for the others only drops them from s2/s5.
    p_of = {prefix + r: (0 if r == s3 else 1) for r in runs} if a.s5_solo else {}
    return M.strategic_engine(ns, [prefix + r for r in runs], {nm: (prefix + x, prefix + y) for nm, (x, y) in pairs.items()}, prefix + s3, p_of, None, log)




def q3_tag(prefix, pair):
    return "%s_minus_%s" % tuple(prefix + x for x in pair)


def build(a):
    t0 = time.time()
    M, msha = load_module(a.module)
    prefix, pull = a.prefix, a.pull
    os.makedirs(a.out, exist_ok=True)
    seeds = (0,)                                                                        # one base (card section 0)
    inv = inventory(M, pull, prefix, SEEDS_ALL)
    res = {"reader": "read_acfam_b2.py", "cards": ["PREREG_V8F_PROOF_ADD185 (section 5, bar 3)", "PREREG_V8F_PROOF_ADD185_AM2 (section 3)"], "tier": TIER, "B": B_BOOT,
           "estimators": {"LONGITUDINAL/LATERAL/TACTICAL": EST_FAM, "STRATEGIC": EST_STRAT},
           "module": {"path": a.module, "sha256": msha, "pinned": MODULE_SHA, "functions_used": ["sub_read", "strategic_engine", "cells_of", "reading", "key_of", "dump_files", "jl", "conv"]},
           "pull": pull, "seeds_pooled": list(seeds), "inventory": inv, "families": {f: {} for f in FAMS}, "pairs": {}, "floor": {}, "bar3": {}, "controls": {}, "gaps": []}
    ok_arm = {arm: [m for m in SEEDS_ALL[arm] if inv[M.key_of(prefix + arm, m)]["dump_ok"]] for arm in SEEDS_ALL}
    ok_tick = {arm: [m for m in SEEDS_ALL[arm] if inv[M.key_of(prefix + arm, m)]["ticks_ok"] and inv[M.key_of(prefix + arm, m)]["dump_ok"]] for arm in SEEDS_ALL}
    pair_seeds = {nm: seeds for nm in LEVER_PAIRS}; pair_seeds.update({nm: (0,) for nm in BASE0_PAIRS}); pair_seeds.update({nm: (0,) for nm in MACHINE_PAIRS}); pair_seeds.update({nm: (0,) for nm in BESIDE_PAIRS})
    ALLP = dict(LEVER_PAIRS); ALLP.update(BASE0_PAIRS); ALLP.update(MACHINE_PAIRS); ALLP.update(BESIDE_PAIRS)
    # ---- the three cell families (q3 engine): lever pairs on both bases, then the base-0 pairs on seed 0
    for grp, sd, sub in ((LEVER_PAIRS, seeds, "q3"), (BASE0_PAIRS, (0,), "q3_base0"), (MACHINE_PAIRS, (0,), "q3_machine"), (BESIDE_PAIRS, (0,), "q3_beside")):
        ready = {nm: p for nm, p in grp.items() if all(set(sd) <= set(ok_arm[x]) for x in p)}
        for nm, p in grp.items():
            if nm not in ready:
                miss = [M.key_of(prefix + x, m) for x in p for m in sd if m not in ok_arm[x]]
                for f in FAMS[:3]:
                    res["families"][f][nm] = {"status": "NOT-READ", "reason": "dump absent or incomplete: " + ", ".join("%s (%s)" % (k, inv[k]["reason"]) for k in miss), "n": 0}
        if not ready:
            continue
        d = os.path.join(a.out, sub)
        rc, q3, cmd = run_q3(M, a, pull, prefix, d, [grp[n] for n in ready], sd, SPREAD)
        res.setdefault("q3_engine", {})[sub] = {"rc": rc, "cmd": cmd, "controls": (q3 or {}).get("controls"), "window_counts": (q3 or {}).get("window_counts"), "missing": (q3 or {}).get("missing")}
        for nm in ready:
            if q3 is None:
                for f in FAMS[:3]:
                    res["families"][f][nm] = {"status": "NOT-READ", "reason": "q3 engine rc %s, no RESULT_Q3.json (see %s.log)" % (rc, d), "n": 0}
                continue
            pr = q3["pairs"][q3_tag(prefix, grp[nm])]
            if not pr.get("families"):
                for f in FAMS[:3]:
                    res["families"][f][nm] = {"status": "NOT-READ", "reason": pr.get("note", "no families"), "n": 0}
                continue
            cells = fam_cells_of(M, pr)
            res["pairs"].setdefault(nm, {"cells": {}})["cells"].update(cells)
            res["pairs"][nm]["seeds_read"] = pr["seeds_read"]
            for f in FAMS[:3]:
                res["families"][f][nm] = {"status": "READ", "n_cells": sum(1 for c in cells.values() if c["family"] == f), "reading_named_cells": M.reading({k: {"verdict": v["module_verdict"]} for k, v in cells.items()}, f) if f in M.NAMED else None}
    # ---- strategic: lever pairs on both bases, base-0 pairs on seed 0
    for grp, sd in ((LEVER_PAIRS, seeds), (BASE0_PAIRS, (0,)), (MACHINE_PAIRS, (0,)), (BESIDE_PAIRS, (0,))):
        s_arms = [x for x in SEEDS_ALL if set(sd) <= set(SEEDS_ALL[x]) and set(sd) <= set(ok_tick[x])]
        s_pairs = {nm: p for nm, p in grp.items() if p[0] in s_arms and p[1] in s_arms}
        for nm, p in grp.items():
            if nm not in s_pairs:
                miss = [M.key_of(prefix + x, m) for x in p for m in sd if m not in ok_tick[x]]
                res["families"]["STRATEGIC"][nm] = {"status": "NOT-READ", "reason": "dump or ticks absent: " + ", ".join("%s (%s)" % (k, inv[k]["reason"]) for k in miss), "n": 0}
        if a.skip_strategic:
            res["gaps"].append("STRATEGIC skipped by --skip-strategic")
            for nm in s_pairs:
                res["families"]["STRATEGIC"][nm] = {"status": "NOT-READ", "reason": "--skip-strategic", "n": 0}
            continue
        if not s_pairs or SPREAD not in s_arms:
            continue
        run_arms = sorted({x for p in s_pairs.values() for x in p} | {SPREAD})
        try:
            sres = run_strat(M, a, pull, prefix, run_arms, s_pairs, SPREAD, sd, lambda s: print(s, flush=True))
        except BaseException as ex:                                                             # noqa: BLE001
            sres = {"ALL_PASS": False, "error": "%s: %s" % (type(ex).__name__, str(ex)[:400])}
        res.setdefault("strategic_engine", {})["bases_" + "".join(str(s) for s in sd)] = {"ALL_PASS": sres.get("ALL_PASS"), "stage_A_pass": sres.get("stage_A_pass"), "error": sres.get("error"), "controls": M.conv(sres.get("controls")),
                                   "s5_solo_note": "s5 (first-tick equality across one group) is not judged across different models: only C0R0 is in the group" if a.s5_solo else "s5 judged over all arms (module as written)"}
        for nm in s_pairs:
            sp = (sres.get("pairs") or {}).get(nm)
            if sp:
                cells = strat_cells_of(sp, ((sres.get("controls") or {}).get("episode_map") or {}).get("n_episodes"))
                res["pairs"].setdefault(nm, {"cells": {}})["cells"].update(cells)
                res["families"]["STRATEGIC"][nm] = {"status": "READ", "reading": sp["reading"], "n_cells": len(cells)}
            else:
                res["families"]["STRATEGIC"][nm] = {"status": "NOT-READ", "reason": "strategic engine controls did not pass (ALL_PASS %s%s)" % (sres.get("ALL_PASS"), "; " + sres["error"] if sres.get("error") else ""), "n": 0}
    # ---- the noise floor beside every lever cell
    fl = res["pairs"].get("FLOOR C0R0Bb-C0R0B", {"cells": {}})["cells"]
    res["floor"]["cells"] = fl
    if not fl:
        res["floor"]["note"] = "C0R0Bb or C0R0B seed 0 dump absent or the floor pair was not read: " + "; ".join(inv[M.key_of(prefix + x, 0)]["reason"] for x in ("C0R0Bb", "C0R0B") if inv[M.key_of(prefix + x, 0)]["reason"])
    for nm, pr in res["pairs"].items():
        for k, c in pr["cells"].items():
            f = fl.get(k)
            c["floor_C0R0Bb_minus_C0R0B"] = None if f is None else {"D": f["D"], "interval": f["interval"], "base": "RH_s0 (seed 0 only)", "abs_D_below_floor": (None if c["D"] is None or f["D"] is None else bool(abs(c["D"]) <= abs(f["D"])))}
    # ---- bar 3 per pair (card section 5.3: no cell separated worse than C0R0 of the same base, pooled paired interval)
    out = {}
    for nm in ALLP:
        pr = res["pairs"].get(nm, {"cells": {}})
        worse = sorted(k for k, c in pr["cells"].items() if c["separated_worse"])
        fam_status = {f: res["families"][f].get(nm, {}).get("status", "NOT-READ") for f in FAMS}
        complete = all(s == "READ" for s in fam_status.values()) and sorted(pr.get("seeds_read", [])) == sorted(pair_seeds[nm]) and bool(pr["cells"])
        st = "FAIL" if worse else ("PASS" if complete else "INCOMPLETE")
        out[nm] = {"role": ROLE[nm], "bar3": st, "separated_worse_cells": worse, "n_separated_worse": len(worse), "n_cells_read": len(pr["cells"]), "family_status": fam_status,
                   "note": ("FAIL is definite even if some families are NOT-READ" if worse and not complete else None)}
    res["bar3"]["ADD185"] = {"PASS_or_FAIL": {nm: out[nm]["bar3"] for nm in LEVER_PAIRS}, "pairs": out, "beside_pairs": sorted(BESIDE_PAIRS), "machine_pairs": sorted(MACHINE_PAIRS), "floor_pair": sorted(BASE0_PAIRS),
                           "note": "the MACH pairs (AM2 machine check), V2DB-V2TB and V2DB-U2D10 are BESIDE (they decide no name); their cells read as D = first minus second"}
    res["gaps"].append("headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py (run_assemble_b2.sh) and carried beside by assemble_b2.py; this file carries the family cell tables of bar 3")
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


def md(res):
    L = ["# READ_ACFAM -- four families, bar 3 of ADD185 on box 2 + the AM2 machine check (one base, RH_s0)", "", "TIER: " + res["tier"], "", "B %d; seeds (bases) pooled: %s; module sha256 %s" % (res["B"], res["seeds_pooled"], res["module"]["sha256"][:16]), ""]
    for card, b in res["bar3"].items():
        L.append("## %s bar 3: **%s**" % (card, b["PASS_or_FAIL"]))
        for nm, p in b["pairs"].items():
            L.append("* %s (%s): %s; separated-worse cells (%d): %s; cells read %d; families %s" % (nm, p["role"], p["bar3"], p["n_separated_worse"], ", ".join(p["separated_worse_cells"]) or "none", p["n_cells_read"], p["family_status"]))
        L.append("")
    L.append("## Cells (D, 95% interval, floor C0R0Bb-C0R0B D)")
    for nm, pr in res["pairs"].items():
        L += ["", "### " + nm, "| cell | D | interval | module verdict | worse | floor D |", "|---|---|---|---|---|---|"]
        for k, c in pr["cells"].items():
            f = c.get("floor_C0R0Bb_minus_C0R0B")
            L.append("| %s | %.4f | [%.4f, %.4f] | %s | %s | %s |" % (k, c["D"], c["interval"][0], c["interval"][1], c["module_verdict"], "YES" if c["separated_worse"] else "", "n/a" if not f else "%.4f" % f["D"]))
    L += ["", "## Not read"]
    for f, d in res["families"].items():
        for nm, s in d.items():
            if s.get("status") != "READ":
                L.append("* %s %s: %s" % (f, nm, s.get("reason")))
    L += ["", "## Gaps"] + ["* " + g for g in res["gaps"]]
    return "\n".join(L) + "\n"


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", default=DEFAULT_PULL)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--prefix", default="AC_")
    ap.add_argument("--module", default=MODULE_PATH)
    ap.add_argument("--skip-strategic", action="store_true")
    ap.add_argument("--s5-all", action="store_true", help="judge the engine's s5 over all arms (module as written); default keeps only CTL in its first-tick group, because the AC arms are different models, not one model's runs")
    ap.add_argument("--tracks", default="F:/TanitAD-scratch/v8proof/rhacc10k/inputs/tracks/native_tracks.pt")
    ap.add_argument("--join", default="F:/TanitAD-scratch/v8proof/rhacc10k/pins/join_eval141.npz")
    ap.add_argument("--bank", default="F:/TanitAD-scratch/v8proof/res/cache/frames.npz")
    ap.add_argument("--tree-ov", default="F:/TanitAD-scratch/v8proof/rhacc10k/tree")
    ap.add_argument("--q3-dir", default="F:/TanitAD-scratch/v8proof/spatial/q3")
    ap.add_argument("--stageb-dir", default="F:/TanitAD-scratch/v8proof/pod/stageB")
    ap.add_argument("--tev-dir", default="F:/TanitAD-scratch/v8proof/rhacc10k/tree/taniteval")
    a = ap.parse_args(argv)
    a.s5_solo = not a.s5_all
    return a


def _np(o):
    import numpy as np
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def main(argv=None):
    a = parse(argv)
    res = build(a)
    with io.open(os.path.join(a.out, "READ_ACFAM.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, default=_np)
    with io.open(os.path.join(a.out, "READ_ACFAM.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md(res))
    for card, b in res["bar3"].items():
        print("%s bar 3: %s" % (card, b["PASS_or_FAIL"]), {nm: (p["bar3"], p["n_separated_worse"]) for nm, p in b["pairs"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
