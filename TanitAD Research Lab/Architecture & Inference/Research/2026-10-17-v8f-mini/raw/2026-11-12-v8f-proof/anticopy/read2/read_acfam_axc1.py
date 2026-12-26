r"""read_acfam_axc1.py -- derived copy of read_acfam_axrk4.py (itself derived from read_acfam.py, unedited) for ADD177: four-family reader for the lever arm NEW (default AXC1), bar 3, pairs NEW-CTL (deciding), NEW-RKHI and NEW-<dose> for each dose reference (default AXRK4 = the FORM effect at equal dose, and AXRK = form plus dose) beside; floor CTLb-CTL.
Arguments: --arm AXC1 --dose-ref AXRK4,AXRK (comma list). Pull dir needs AC_<arm>_s0/s1 plus the reused AC_CTL, AC_CTLb, AC_RKHI and AC_<dose-ref> dumps.
CPU only; reads the 11 box-2 T1-kin dumps <pull>/AC_<ARM>_s<m>/ ; trains and rolls out nothing.

  python read_acfam_axc1.py --pull C:/Users/Admin/v8proof_reads/fam/pull --out C:/Users/Admin/v8proof_reads/fam/read/acfam

Family rule: rhacc10k/read/read_rhacc10k.py (card pin sha256 0a4408b1...), imported AS A MODULE, unedited, sha256 asserted at import.
  LONGITUDINAL / LATERAL / TACTICAL cells : q3_read_r3.py (the family engine) through read_rhacc10k.sub_read, --same-sign, B 2,000, two-level bootstrap
                                            (seeds = the two bases, then episodes), paired window differences A minus B; cells_of() / reading() of the module.
  STRATEGIC (route goal, PI ruling 11-16)  : read_rhacc10k.strategic_engine (strat_roll_read.py, card ADD66), pos cell at 30/50/80 m, third tick,
                                            paired episode-cluster bootstrap pooled over the bases, B 2,000.
Bar 3 (cards): a cell is "separated worse" when its pooled paired interval lies entirely on the worse side (every cell is an error, lower is better,
so lower bound > 0). The module's own verdict (which also asks the spread and the same-sign rules) is printed beside, never used for the bar.
Pairs: RKHI-CTL, RKLO-CTL (ADD156); AXRK-CTL, AX1-CTL (ADD174, deciding); AXRK-RKHI (beside); noise floor CTLb-CTL (base RH_s0, seed 0 only) beside every lever cell.
Missing inputs are reported per family with the reason and n, never dropped silently. Exit 0 always when the file was written (the bar statuses are in the JSON).
"""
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
DEFAULT_PULL = "C:/Users/Admin/v8proof_reads/fam/pull"
B_BOOT = 2000
TIER = "T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance"
EST_FAM = "two-level bootstrap (seeds = bases, then episodes), paired window differences A minus B, B %d, rng 0 (q3_read_r3.py / hierrep_read.py, unchanged), 95%% percentile interval" % B_BOOT
EST_STRAT = "paired episode-cluster bootstrap pooled over bases, B %d, rng 0 (strat_roll_read.boot, unchanged), 95%% percentile interval" % B_BOOT
FAMS = ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC")
EXPECT_FILES = 141
# pair name -> (A, B); suffix names are the arm names without the AC_ prefix
NEW, DOSES = "AXC1", ["AXRK4", "AXRK"]          # set from --arm / --dose-ref by parse() before build()
LEVER_PAIRS = {}
FLOOR_PAIR = ("CTLb", "CTL")
# bar 3 per card: the arm whose family cells are judged (A minus CTL); `named` decides the card name, the other is beside
CARDS = {}
SEEDS_ALL = {}


def configure(new, doses):
    global NEW, DOSES
    NEW, DOSES = new, list(doses)
    LEVER_PAIRS.clear(); LEVER_PAIRS.update({"%s-CTL" % new: (new, "CTL"), "%s-RKHI" % new: (new, "RKHI")}); LEVER_PAIRS.update({"%s-%s" % (new, d): (new, d) for d in DOSES})
    CARDS.clear(); CARDS.update({"ADD177": {"named": "%s-CTL" % new, "beside": ["%s-RKHI" % new] + ["%s-%s" % (new, d) for d in DOSES]}})
    SEEDS_ALL.clear(); SEEDS_ALL.update({"CTL": (0, 1), "RKHI": (0, 1), new: (0, 1), "CTLb": (0,)}); SEEDS_ALL.update({d: (0, 1) for d in DOSES})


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


def build(a):
    t0 = time.time()
    M, msha = load_module(a.module)
    prefix, pull = a.prefix, a.pull
    os.makedirs(a.out, exist_ok=True)
    seeds = tuple(int(x) for x in a.seeds.split(","))
    arms_seeds = {k: tuple(s for s in v if s in seeds) for k, v in SEEDS_ALL.items()}
    inv = inventory(M, pull, prefix, arms_seeds)
    res = {"reader": "read_acfam_axc1.py", "arm": NEW, "dose_ref": DOSES, "cards": ["PREREG_V8F_PROOF_ADD177 (section 5, bar 3)"], "tier": TIER, "B": B_BOOT,
           "estimators": {"LONGITUDINAL/LATERAL/TACTICAL": EST_FAM, "STRATEGIC": EST_STRAT},
           "module": {"path": a.module, "sha256": msha, "pinned": MODULE_SHA, "functions_used": ["sub_read", "strategic_engine", "cells_of", "reading", "ucf(not needed: no headway)", "key_of", "dump_files", "jl", "conv"]},
           "pull": pull, "seeds_pooled": list(seeds), "inventory": inv, "families": {f: {} for f in FAMS}, "pairs": {}, "floor": {}, "bar3": {}, "controls": {}, "gaps": []}
    ok_arm = {arm: [m for m in arms_seeds[arm] if inv[M.key_of(prefix + arm, m)]["dump_ok"]] for arm in arms_seeds}
    ok_tick = {arm: [m for m in arms_seeds[arm] if inv[M.key_of(prefix + arm, m)]["ticks_ok"] and inv[M.key_of(prefix + arm, m)]["dump_ok"]] for arm in arms_seeds}
    # ---- the three cell families (q3 engine)
    pairs_ready = {nm: p for nm, p in LEVER_PAIRS.items() if all(set(seeds) <= set(ok_arm[x]) for x in p)}
    for nm, p in LEVER_PAIRS.items():
        if nm not in pairs_ready:
            miss = [M.key_of(prefix + x, m) for x in p for m in seeds if m not in ok_arm[x]]
            for f in FAMS[:3]:
                res["families"][f][nm] = {"status": "NOT-READ", "reason": "dump absent or incomplete: " + ", ".join("%s (%s)" % (k, inv[k]["reason"]) for k in miss), "n": 0}
    q3 = None
    if pairs_ready:
        d = os.path.join(a.out, "q3")
        rc, q3, cmd = run_q3(M, a, pull, prefix, d, [LEVER_PAIRS[n] for n in pairs_ready], seeds, "CTL")
        res["q3_engine"] = {"rc": rc, "cmd": cmd, "controls": (q3 or {}).get("controls"), "window_counts": (q3 or {}).get("window_counts"), "missing": (q3 or {}).get("missing")}
        if q3 is None:
            for nm in pairs_ready:
                for f in FAMS[:3]:
                    res["families"][f][nm] = {"status": "NOT-READ", "reason": "q3 engine rc %s, no RESULT_Q3.json (see %s.log)" % (rc, d), "n": 0}
        else:
            for nm in pairs_ready:
                pr = q3["pairs"]["%s_minus_%s" % tuple(prefix + x for x in LEVER_PAIRS[nm])]
                if not pr.get("families"):
                    for f in FAMS[:3]:
                        res["families"][f][nm] = {"status": "NOT-READ", "reason": pr.get("note", "no families"), "n": 0}
                    continue
                cells = fam_cells_of(M, pr)
                res["pairs"].setdefault(nm, {"cells": {}})["cells"].update(cells)
                res["pairs"][nm]["seeds_read"] = pr["seeds_read"]
                for f in FAMS[:3]:
                    res["families"][f][nm] = {"status": "READ", "n_cells": sum(1 for c in cells.values() if c["family"] == f), "reading_named_cells": M.reading({k: {"verdict": v["module_verdict"]} for k, v in cells.items()}, f) if f in M.NAMED else None}
    fl_ready = all(0 in ok_arm[x] for x in FLOOR_PAIR) and 0 in seeds
    if fl_ready:
        d = os.path.join(a.out, "q3_floor")
        rc, qf, cmd = run_q3(M, a, pull, prefix, d, [FLOOR_PAIR], (0,), "CTL")
        pr = ((qf or {}).get("pairs") or {}).get("%s_minus_%s" % tuple(prefix + x for x in FLOOR_PAIR), {})
        if pr.get("families"):
            res["floor"]["cells"] = fam_cells_of(M, pr)
        res["floor"]["q3_rc"] = rc
    else:
        res["floor"]["note"] = "CTLb or CTL seed 0 dump absent: " + "; ".join(inv[M.key_of(prefix + x, 0)]["reason"] for x in FLOOR_PAIR if M.key_of(prefix + x, 0) in inv and inv[M.key_of(prefix + x, 0)]["reason"])
    # ---- strategic
    s_arms = [x for x in ["CTL", "RKHI", NEW] + DOSES if set(seeds) <= set(ok_tick[x])]
    s_pairs = {nm: p for nm, p in LEVER_PAIRS.items() if p[0] in s_arms and p[1] in s_arms}
    for nm, p in LEVER_PAIRS.items():
        if nm not in s_pairs:
            miss = [M.key_of(prefix + x, m) for x in p for m in seeds if m not in ok_tick[x]]
            res["families"]["STRATEGIC"][nm] = {"status": "NOT-READ", "reason": "dump or ticks absent: " + ", ".join("%s (%s)" % (k, inv[k]["reason"]) for k in miss), "n": 0}
    sres = None
    if a.skip_strategic:
        res["gaps"].append("STRATEGIC skipped by --skip-strategic")
        for nm in s_pairs:
            res["families"]["STRATEGIC"][nm] = {"status": "NOT-READ", "reason": "--skip-strategic", "n": 0}
    elif s_pairs and "CTL" in s_arms:
        try:
            sres = run_strat(M, a, pull, prefix, s_arms, s_pairs, "CTL", seeds, lambda s: print(s, flush=True))
        except BaseException as ex:                                                             # noqa: BLE001
            sres = {"ALL_PASS": False, "error": "%s: %s" % (type(ex).__name__, str(ex)[:400])}
        res["strategic_engine"] = {"ALL_PASS": sres.get("ALL_PASS"), "stage_A_pass": sres.get("stage_A_pass"), "error": sres.get("error"), "controls": M.conv(sres.get("controls")),
                                   "s5_solo_note": "s5 (first-tick equality across one group) is not judged across different models: only CTL is in the group" if a.s5_solo else "s5 judged over all arms (module as written)"}
        for nm in s_pairs:
            sp = (sres.get("pairs") or {}).get(nm)
            if sp:
                cells = strat_cells_of(sp, ((sres.get("controls") or {}).get("episode_map") or {}).get("n_episodes"))
                res["pairs"].setdefault(nm, {"cells": {}})["cells"].update(cells)
                res["families"]["STRATEGIC"][nm] = {"status": "READ", "reading": sp["reading"], "n_cells": len(cells)}
            else:
                res["families"]["STRATEGIC"][nm] = {"status": "NOT-READ", "reason": "strategic engine controls did not pass (ALL_PASS %s%s)" % (sres.get("ALL_PASS"), "; " + sres["error"] if sres.get("error") else ""), "n": 0}
    if all(0 in ok_tick[x] for x in FLOOR_PAIR) and not a.skip_strategic and 0 in seeds:
        try:
            fs = run_strat(M, a, pull, prefix, list(FLOOR_PAIR), {"FLOOR": FLOOR_PAIR}, "CTL", (0,), lambda s: print(s, flush=True))
            if (fs.get("pairs") or {}).get("FLOOR"):
                res["floor"].setdefault("cells", {}).update(strat_cells_of(fs["pairs"]["FLOOR"], ((fs.get("controls") or {}).get("episode_map") or {}).get("n_episodes")))
            else:
                res["floor"]["strategic_note"] = "strategic floor not read: ALL_PASS %s %s" % (fs.get("ALL_PASS"), fs.get("error", ""))
        except BaseException as ex:                                                             # noqa: BLE001
            res["floor"]["strategic_note"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
    elif "cells" in res["floor"]:
        res["floor"]["strategic_note"] = "CTLb or CTL ticks absent, or strategic skipped"
    # ---- floor beside every lever cell
    fcells = res["floor"].get("cells", {})
    for nm, pr in res["pairs"].items():
        for k, c in pr["cells"].items():
            f = fcells.get(k)
            c["floor_CTLb_minus_CTL"] = None if f is None else {"D": f["D"], "interval": f["interval"], "base": "RH_s0 (seed 0 only)", "abs_D_below_floor": (None if c["D"] is None or f["D"] is None else bool(abs(c["D"]) <= abs(f["D"])))}
    # ---- bar 3
    for card, spec in CARDS.items():
        out = {}
        for nm in [spec["named"]] + spec["beside"]:
            pr = res["pairs"].get(nm, {"cells": {}})
            worse = sorted(k for k, c in pr["cells"].items() if c["separated_worse"])
            fam_status = {f: res["families"][f].get(nm, {}).get("status", "NOT-READ") for f in FAMS}
            complete = all(s == "READ" for s in fam_status.values()) and sorted(pr.get("seeds_read", [])) == sorted(seeds) and bool(pr["cells"])
            st = "FAIL" if worse else ("PASS" if complete else "INCOMPLETE")
            out[nm] = {"role": "named (decides bar 3)" if nm == spec["named"] else "beside (decides nothing)", "bar3": st, "separated_worse_cells": worse, "n_separated_worse": len(worse),
                       "n_cells_read": len(pr["cells"]), "family_status": fam_status,
                       "note": ("FAIL is definite even if some families are NOT-READ" if worse and not complete else None)}
        res["bar3"][card] = {"PASS_or_FAIL": out[spec["named"]]["bar3"], "pairs": out}
    res["gaps"].append("headway / time-gap (LONGITUDINAL distance keeping) is read by headway_read_r2.py in reads_acfam.sh, not here; this file carries the four family cell tables of bar 3")
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


def md(res):
    L = ["# READ_ACFAM -- four families, bar 3 of ADD177", "", "TIER: " + res["tier"], "", "B %d; seeds (bases) pooled: %s; module sha256 %s" % (res["B"], res["seeds_pooled"], res["module"]["sha256"][:16]), ""]
    for card, b in res["bar3"].items():
        L.append("## %s bar 3: **%s**" % (card, b["PASS_or_FAIL"]))
        for nm, p in b["pairs"].items():
            L.append("* %s (%s): %s; separated-worse cells (%d): %s; cells read %d; families %s" % (nm, p["role"], p["bar3"], p["n_separated_worse"], ", ".join(p["separated_worse_cells"]) or "none", p["n_cells_read"], p["family_status"]))
        L.append("")
    L.append("## Cells (D, 95% interval, floor CTLb-CTL D)")
    for nm, pr in res["pairs"].items():
        L += ["", "### " + nm, "| cell | D | interval | module verdict | worse | floor D |", "|---|---|---|---|---|---|"]
        for k, c in pr["cells"].items():
            f = c.get("floor_CTLb_minus_CTL")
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
    ap.add_argument("--arm", default="AXRK4")
    ap.add_argument("--dose-ref", default="AXRK4,AXRK", help="comma list of beside references")
    ap.add_argument("--pull", default=DEFAULT_PULL)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1")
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
    configure(a.arm, [x for x in a.dose_ref.split(",") if x])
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
