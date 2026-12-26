r"""read_acfam_a187.py -- ADD187 four-family reader: ADD186's cells and bars (section 2 of the card: readers, cells and bars unchanged), applied to THREE own-seed pairs. Derived from read_acfam_a186.py (the engines, the pinned family rule
(rhacc10k/read/read_rhacc10k.py sha256 0a4408b1..., imported as a module, sha asserted) and the cell conventions are the same; only the arm tables and the floor differ). CPU only; reads the box-2 T1-kin dumps <pull>/AC_<ARM>_s<m>/ ; trains and rolls out nothing.

  python read_acfam_a187.py --pull C:/Users/Admin/v8proof_reads_a187/fam/pull --out C:/Users/Admin/v8proof_reads_a187/fam/read/acfam_a187 [--pooled-root C:/Users/Admin/v8proof_reads_a187/fam/hw3root]

Lever pairs (bar 3; A minus B, ONE base = RH_s0, two-level bootstrap B 2,000 with one seed level): V2F-C0R0B (fine-tune seed 0), V2Fb-C0R0Bb (seed 100), V2Fc-C0R0Bc (seed 200), each arm against its own-seed control.
Control pairs (BASE0_PAIRS in the code; beside every lever cell, they define the cost floor): C0R0Bb-C0R0B, C0R0Bc-C0R0B, C0R0Bc-C0R0Bb. The cost floor of a family cell is the LARGEST |D| among the three control pairs on that cell (card section 2); res["floor"]["cells"] carries it with the per-pair D.
The pull folder holds the two new dumps AND verified copies of ADD186's AC_V2F_s0 / AC_V2Fb_s0 and of the controls AC_C0R0B_s0 / AC_C0R0Bb_s0 (run_assemble_a187.sh step 0); nothing is rolled out again.
POOLED READ (beside, decides no name; card section 4): all family cells pooled over the three pairs, paired episode-cluster bootstrap, B 2,000, with the per-seed D of each. The three arms are the seeds 0, 1, 2 of the arm AC_V2FX and the three controls the seeds 0, 1, 2 of AC_CTRB in the
renamed-copy root --pooled-root (build_hw3root_a187.py; seed index 0 = fine-tune seed 0, 1 = seed 100, 2 = seed 200): the same two engines read it. This interval answers "another draw of episodes", not "another training run".
Families: LONGITUDINAL / LATERAL / TACTICAL cells from q3_read_r3.py (--same-sign) through read_rhacc10k.sub_read; STRATEGIC (route goal, PI ruling 11-16) read in full through read_rhacc10k.strategic_engine, pos cell at 30/50/80 m, third tick.
Bar 3 (ADD185 card section 5): "no cell of the four families separated worse than its C0 arm" = the pooled paired interval lies entirely on the worse side (every cell is an error: lower bound > 0). The module's own verdict is printed beside, never used for the bar.
Headway / time-gap (LONGITUDINAL distance keeping) is the three-seed read of headway_read_r2.py (run_assemble_a187.sh, folder fam/hw3root) and is carried BESIDE by assemble_a187.py; it does not decide bar 3.
Missing inputs are reported per family with the reason and n, never dropped silently. Exit 0 whenever the file was written."""
import argparse
import hashlib
import importlib.util
import io
import json
import os
import sys
import time

KIT = os.environ.get("A187_KIT", "F:/TanitAD-scratch/v8proof")          # ONE variable: the kit root (a copy of the kit on C: works when F: drops out)
MODULE_PATH = KIT + "/rhacc10k/read/read_rhacc10k.py"
MODULE_SHA = "0a4408b1f6abbc9ca635568ae2a0ac258d3ade8a12b9957eaae7a66567c08c73"
DEFAULT_PULL = "C:/Users/Admin/v8proof_reads_a187/fam/pull"
DEFAULT_POOLED = "C:/Users/Admin/v8proof_reads_a187/fam/hw3root"          # renamed copies AC_V2FX_s0..2 / AC_CTRB_s0..2 (build_hw3root_a187.py)
POOLED_PAIR = {"POOLED V2F-CTR": ("V2FX", "CTRB")}
POOLED_SEEDS = (0, 1, 2)          # 0 = fine-tune seed 0, 1 = seed 100, 2 = seed 200
B_BOOT = 2000
TIER = "T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance"
EST_FAM = "two-level bootstrap (seeds = bases, then episodes), paired window differences A minus B, B %d, rng 0 (q3_read_r3.py / hierrep_read.py, unchanged), 95%% percentile interval" % B_BOOT
EST_STRAT = "paired episode-cluster bootstrap pooled over bases, B %d, rng 0 (strat_roll_read.boot, unchanged), 95%% percentile interval" % B_BOOT
FAMS = ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC")
EXPECT_FILES = 141
# arm suffixes (without the AC_ prefix) and their bases
SEEDS_ALL = {"C0R0B": (0,), "C0R0Bb": (0,), "C0R0Bc": (0,), "V2F": (0,), "V2Fb": (0,), "V2Fc": (0,)}          # the three controls (C0R0B, C0R0Bb of ADD185 and C0R0Bc of this card) and the three arms (V2F, V2Fb of ADD186 and V2Fc of this card), one dump each
LEVER_PAIRS = {"V2F-C0R0B": ("V2F", "C0R0B"), "V2Fb-C0R0Bb": ("V2Fb", "C0R0Bb"), "V2Fc-C0R0Bc": ("V2Fc", "C0R0Bc")}          # each arm against its OWN-seed control (fine-tune seeds 0, 100, 200)
BASE0_PAIRS = {"CTL C0R0Bb-C0R0B": ("C0R0Bb", "C0R0B"), "CTL C0R0Bc-C0R0B": ("C0R0Bc", "C0R0B"), "CTL C0R0Bc-C0R0Bb": ("C0R0Bc", "C0R0Bb")}          # the three control pairs: the cost floor of a cell is the largest |D| among them
MACHINE_PAIRS = {}                                                                                 # none: controls and arms ran on the same machine, tree and environment
BESIDE_PAIRS = {}
ROLE = {"V2F-C0R0B": "dose F (x3 sqrt(3)) seed 0: V2F_s0 (ADD186) against C0R0B_s0 (ADD185), both box 2 (bar 3 of the seed)", "V2Fb-C0R0Bb": "dose F seed 100: V2Fb_s0 (ADD186) against C0R0Bb_s0 (ADD185), both box 2 (bar 3 of the seed)",
        "V2Fc-C0R0Bc": "dose F seed 200: V2Fc_s0 against C0R0Bc_s0, both this card, box 2 (bar 3 of the seed)",
        "CTL C0R0Bb-C0R0B": "beside (control pair: fine-tune seed 100 minus seed 0 of the C0 recipe, ADD185 controls)", "CTL C0R0Bc-C0R0B": "beside (control pair: seed 200 minus seed 0 of the C0 recipe)",
        "CTL C0R0Bc-C0R0Bb": "beside (control pair: seed 200 minus seed 100 of the C0 recipe)"}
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




def pooled_read(M, a, msha):
    """beside: the family cells pooled over the three own-seed pairs by the SAME two engines, on the renamed-copy root (AC_V2FX_s0..2 against AC_CTRB_s0..2). NOT-READ with the reason when the root, a dump or a ticks file is absent; never raises."""
    root, prefix = a.pooled_root, a.prefix
    out = {"root": root, "seeds": list(POOLED_SEEDS), "seed_meaning": {"0": "fine-tune seed 0 (V2F_s0 - C0R0B_s0)", "1": "fine-tune seed 100 (V2Fb_s0 - C0R0Bb_s0)", "2": "fine-tune seed 200 (V2Fc_s0 - C0R0Bc_s0)"}, "estimators": {"LONGITUDINAL/LATERAL/TACTICAL": EST_FAM, "STRATEGIC": EST_STRAT},
           "status": "NOT-READ", "cells": {}, "note": "all family cells pooled over the three pairs; the interval answers 'another draw of episodes', not 'another training run' (card section 4)"}
    arms = {"V2FX": POOLED_SEEDS, "CTRB": POOLED_SEEDS}
    if not os.path.isdir(root):
        out["reason"] = "pooled root %s absent" % root
        return out
    inv = inventory(M, root, prefix, arms)
    out["inventory"] = inv
    bad = {k: v["reason"] for k, v in inv.items() if not v["dump_ok"]}
    if bad:
        out["reason"] = "dump absent or incomplete: " + "; ".join("%s (%s)" % (k, r) for k, r in sorted(bad.items()))
        return out
    pair = list(POOLED_PAIR.values())[0]
    nm = list(POOLED_PAIR)[0]
    d = os.path.join(a.out, "q3_pooled")
    rc, q3, cmd = run_q3(M, a, root, prefix, d, [pair], POOLED_SEEDS, "CTRB")
    out["q3_engine"] = {"rc": rc, "cmd": cmd, "controls": (q3 or {}).get("controls"), "window_counts": (q3 or {}).get("window_counts"), "missing": (q3 or {}).get("missing")}
    fam_status = {}
    cells = {}
    if q3 is not None and (q3["pairs"].get(q3_tag(prefix, pair)) or {}).get("families"):
        cells.update(fam_cells_of(M, q3["pairs"][q3_tag(prefix, pair)]))
        for f in FAMS[:3]:
            fam_status[f] = "READ"
    else:
        for f in FAMS[:3]:
            fam_status[f] = "NOT-READ"
    if a.skip_strategic:
        fam_status["STRATEGIC"] = "NOT-READ (--skip-strategic)"
    elif all(v["ticks_ok"] for v in inv.values()):
        try:
            sres = run_strat(M, a, root, prefix, ["V2FX", "CTRB"], {nm: pair}, "CTRB", POOLED_SEEDS, lambda s: print(s, flush=True))
        except BaseException as ex:                                                             # noqa: BLE001
            sres = {"ALL_PASS": False, "error": "%s: %s" % (type(ex).__name__, str(ex)[:400])}
        out["strategic_engine"] = {"ALL_PASS": sres.get("ALL_PASS"), "error": sres.get("error"), "controls": M.conv(sres.get("controls"))}
        sp = (sres.get("pairs") or {}).get(nm)
        if sp:
            cells.update(strat_cells_of(sp, ((sres.get("controls") or {}).get("episode_map") or {}).get("n_episodes")))
            fam_status["STRATEGIC"] = "READ"
        else:
            fam_status["STRATEGIC"] = "NOT-READ (strategic engine controls did not pass)"
    else:
        fam_status["STRATEGIC"] = "NOT-READ (ticks file absent)"
    out["family_status"] = fam_status
    out["cells"] = cells
    out["n_cells"] = len(cells)
    out["n_separated_worse"] = sum(1 for c in cells.values() if c["separated_worse"])
    out["separated_worse_cells"] = sorted(k for k, c in cells.items() if c["separated_worse"])
    out["status"] = "READ" if cells and all(v == "READ" for v in fam_status.values()) else ("PARTIAL" if cells else "NOT-READ")
    return out


def q3_tag(prefix, pair):
    return "%s_minus_%s" % tuple(prefix + x for x in pair)


def build(a):
    t0 = time.time()
    M, msha = load_module(a.module)
    prefix, pull = a.prefix, a.pull
    os.makedirs(a.out, exist_ok=True)
    seeds = (0,)                                                                        # one base (card section 0)
    inv = inventory(M, pull, prefix, SEEDS_ALL)
    res = {"reader": "read_acfam_a187.py", "cards": ["PREREG_V8F_PROOF_ADD187 (section 2: ADD186 readers, cells and bars; bar 3 as ADD185)"], "tier": TIER, "B": B_BOOT,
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
    # ---- the cost floor beside every lever cell: the LARGEST |D| among the three control pairs on that cell (card section 2); a control pair that was not read is named, and the floor is then marked incomplete
    ctl_pairs = {nm: res["pairs"][nm]["cells"] for nm in BASE0_PAIRS if nm in res["pairs"] and res["pairs"][nm]["cells"]}
    fl = {}
    for nm, cells in ctl_pairs.items():
        for k, c in cells.items():
            if c["D"] is None:
                continue
            e = fl.setdefault(k, {"D": c["D"], "interval": c["interval"], "max_abs_D": abs(c["D"]), "from_pair": nm, "per_pair": {}, "separated_worse": False})
            e["per_pair"][nm] = c["D"]
            if abs(c["D"]) > e["max_abs_D"]:
                e.update({"D": c["D"], "interval": c["interval"], "max_abs_D": abs(c["D"]), "from_pair": nm})
            e["separated_worse"] = bool(e["separated_worse"] or c["separated_worse"])
    res["floor"]["cells"] = fl
    res["floor"]["control_pairs_read"] = sorted(ctl_pairs)
    res["floor"]["control_pairs_missing"] = sorted(set(BASE0_PAIRS) - set(ctl_pairs))
    res["floor"]["complete"] = len(ctl_pairs) == len(BASE0_PAIRS)
    if not res["floor"]["complete"]:
        res["floor"]["note"] = "control pair(s) not read: " + ", ".join(res["floor"]["control_pairs_missing"]) + " (a floor from fewer than three pairs is partial; a cell without a floor counts as OUTSIDE in the assembler)"
    for nm, pr in res["pairs"].items():
        for k, c in pr["cells"].items():
            f = fl.get(k)
            c["cost_floor"] = None if f is None else {"D": f["D"], "max_abs_D": f["max_abs_D"], "from_pair": f["from_pair"], "n_control_pairs": len(f["per_pair"]), "base": "RH_s0 (seed 0 only)",
                                                      "abs_D_below_floor": (None if c["D"] is None or f["D"] is None else bool(abs(c["D"]) <= f["max_abs_D"]))}
    # ---- the pooled read (beside, decides no name)
    res["pooled"] = pooled_read(M, a, msha)
    # ---- bar 3 per pair (card section 5.3: no cell separated worse than C0R0 of the same base, pooled paired interval)
    out = {}
    for nm in ALLP:
        pr = res["pairs"].get(nm, {"cells": {}})
        worse = sorted(k for k, c in pr["cells"].items() if c["separated_worse"])
        fam_status = {f: res["families"][f].get(nm, {}).get("status", "NOT-READ") for f in FAMS}
        complete = all(s == "READ" for s in fam_status.values()) and sorted(pr.get("seeds_read", [])) == sorted(pair_seeds[nm]) and bool(pr["cells"])
        st = "FAIL" if worse else ("PASS" if complete else "INCOMPLETE")
        out[nm] = {"role": ROLE[nm], "bar3": st, "separated_worse_cells": worse, "n_separated_worse": len(worse), "n_cells_read": len(pr["cells"]), "family_status": fam_status, "complete": bool(complete),
                   "note": ("FAIL is definite even if some families are NOT-READ" if worse and not complete else None)}
    res["bar3"]["ADD187"] = {"PASS_or_FAIL": {nm: out[nm]["bar3"] for nm in LEVER_PAIRS}, "pairs": out, "beside_pairs": sorted(BESIDE_PAIRS), "machine_pairs": sorted(MACHINE_PAIRS), "control_pairs": sorted(BASE0_PAIRS),
                           "note": "cells read as D = first minus second; the control pairs are BESIDE (they define the cost floor and decide no name)"}
    res["gaps"].append("headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py (three seeds, run_assemble_a187.sh) and carried beside by assemble_a187.py; this file carries the family cell tables of bar 3")
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


def md(res):
    L = ["# READ_ACFAM -- four families, bar 3 of ADD187 on box 2 (one base, RH_s0)", "", "TIER: " + res["tier"], "", "B %d; seeds (bases) pooled: %s; module sha256 %s" % (res["B"], res["seeds_pooled"], res["module"]["sha256"][:16]), ""]
    for card, b in res["bar3"].items():
        L.append("## %s bar 3: **%s**" % (card, b["PASS_or_FAIL"]))
        for nm, p in b["pairs"].items():
            L.append("* %s (%s): %s; separated-worse cells (%d): %s; cells read %d; families %s" % (nm, p["role"], p["bar3"], p["n_separated_worse"], ", ".join(p["separated_worse_cells"]) or "none", p["n_cells_read"], p["family_status"]))
        L.append("")
    L.append("## Cells (D, 95% interval, cost floor = largest |D| among the three control pairs)")
    for nm, pr in res["pairs"].items():
        L += ["", "### " + nm, "| cell | D | interval | module verdict | worse | floor D |", "|---|---|---|---|---|---|"]
        for k, c in pr["cells"].items():
            f = c.get("cost_floor")
            L.append("| %s | %.4f | [%.4f, %.4f] | %s | %s | %s |" % (k, c["D"], c["interval"][0], c["interval"][1], c["module_verdict"], "YES" if c["separated_worse"] else "", "n/a" if not f else "%.4f" % f["max_abs_D"]))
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
    ap.add_argument("--pooled-root", default=DEFAULT_POOLED)
    ap.add_argument("--s5-all", action="store_true", help="judge the engine's s5 over all arms (module as written); default keeps only CTL in its first-tick group, because the AC arms are different models, not one model's runs")
    ap.add_argument("--tracks", default=KIT + "/rhacc10k/inputs/tracks/native_tracks.pt")
    ap.add_argument("--join", default=KIT + "/rhacc10k/pins/join_eval141.npz")
    ap.add_argument("--bank", default=KIT + "/res/cache/frames.npz")
    ap.add_argument("--tree-ov", default=KIT + "/rhacc10k/tree")
    ap.add_argument("--q3-dir", default=KIT + "/spatial/q3")
    ap.add_argument("--stageb-dir", default=KIT + "/pod/stageB")
    ap.add_argument("--tev-dir", default=KIT + "/rhacc10k/tree/taniteval")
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
