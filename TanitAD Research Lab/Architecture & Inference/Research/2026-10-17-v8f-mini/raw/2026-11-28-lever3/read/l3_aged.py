"""l3_aged.py -- the AGED read engine, the STRATEGIC family and the age-cost pairs of the LEVER3 read (card PREREG_V8F_LEVER3_V2 section 5, AM3).
Nothing of the fork's readers is edited: ref/read_longroll10k_n4.py (-> _n3 -> read_longroll10k.py, with hierrep_read.py, headway_read_r2.py, q3_read_r3.py) is imported and driven in memory exactly as
read_rhk10k.r3_engine (card ADD140 R3, the reader of record of ADD143 / ADD147) and read_rhacc10k.c5_engine (card ADD139 C5) drive it; ref/strat_roll_read.py (card ADD66) is driven through
read_rhacc10k.strategic_engine with the three source replacements of read_rhk10k (s2, s3 waived when every run of a call is pre-rolled) and, by card Amendment 5,
a fourth: the s5 control groups runs by model name, not first letter. Amendment 5 also adds the FRESH STRATEGIC read of D9K - D3K on all of eval-141.
Layout: one STAGE root with folders I10<KIND>_<FORM>_s<k>/{dump_<key>_m10_causal_heads, ticks/}; KIND = D3K | D9K | RH, FORM = RR50E1 (fresh) | RR50E1P30 (aged).  The l3 rollouts are native to it; the RH rollouts of the
fork (box 2, rows ADD145 / ADD147) are copied under that naming by build_rh_view (content identical, only the key inside file names changes).
Step-1 handling: the aged runs' tracks start at p0 (the carried offset), not at the origin; read_longroll10k_n4 moves every step-derived quantity to the track's own start (note N4).  `step1_check` runs that on a
planted offset track through the real engines; the test file mutates it away and requires RED.
Usage (CLI): python l3_aged.py --stage STAGE --out RESULT_AGED.json [--seeds 0,1] [--which aged,agecost] ; library use from l3_read.py."""
import argparse
import glob
import hashlib
import inspect
import io
import json
import os
import shutil
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import l3_read_common as C  # noqa: E402

if C.RH_READ not in sys.path:                                                            # rh_read (cell_verdict, family_of) is imported HERE, not only through
    sys.path.insert(0, C.RH_READ)                                                        # l3_read: plumb_rh.py imports l3_aged alone (STOP_PLUMB 2026-11-30)
REF = HERE + "/ref"
V8 = "F:/TanitAD-scratch/v8proof"
CODE = C.RH_READ + "/code"
FORMS = {"fresh": "RR50E1", "aged": "RR50E1P30"}
KINDS = ("D3K", "D9K", "RH")
SPEC = {"fresh": ("RR", "K", 0, "deadreckon", "30", "plan", 1, 0.2), "aged": ("RR", "K", 30, "deadreckon", "30", "plan", 1, 0.2)}   # as read_rhk10k.R3_SPEC with rule every 1 (ADD147)
NAMED = {"LONGITUDINAL": ["LONGITUDINAL:speed_mae_mps", "LONGITUDINAL:along_mae_m", "HEADWAY:U"], "LATERAL": ["LATERAL:heading_mae_deg", "LATERAL:yaw_rate_mae_degps"], "TACTICAL": ["TACTICAL:ade_tac_m"]}
ARCS = (30.0, 50.0, 80.0)
RH_SRC = {"fresh": V8 + "/rulefc/e1r/pull/H_RQ50KE1_s%d", "aged": V8 + "/rulefc/e1a/pull/H_RQ50KE1_P30_s%d"}       # the fork's pulls of cards ADD145 and ADD147 (dev box)
RH_SRC_KEY = {"fresh": "H_RQ50KE1_s%d", "aged": "H_RQ50KE1_P30_s%d"}
_S = {}


def lname(kind, age):
    return f"{kind}_{FORMS[age]}"


def key(kind, age, k):
    return f"I10{lname(kind, age)}_s{k}"


def sha(p):
    return C.sha256_file(p)


# ---------------------------------------------------------------------------------------------- staging
def copy_renamed(src_dir, src_key, dst_dir, dst_key):
    """copy a run folder of the fork under the stage naming; file CONTENT is untouched, only src_key -> dst_key in file / folder names.  Returns [(rel_dst, sha_src, sha_dst)]"""
    rec = []
    for root, _, fs in os.walk(src_dir):
        for f in fs:
            sp = os.path.join(root, f)
            rel = os.path.relpath(sp, src_dir).replace("\\", "/").replace(src_key, dst_key)
            dp = os.path.join(dst_dir, rel)
            os.makedirs(os.path.dirname(dp), exist_ok=True)
            shutil.copyfile(sp, dp)
            rec.append((rel, sha(sp), sha(dp)))
    return rec


def build_rh_view(dest, seeds=(0, 1), ages=("fresh", "aged"), kind="RH"):
    """RH rollouts (fresh H_RQ50KE1, aged H_RQ50KE1_P30) -> dest/I10<kind>_<FORM>_s<k>/ ; returns the copy record (every file's source and copy sha256)"""
    rec = {}
    for age in ages:
        for k in seeds:
            src = RH_SRC[age] % k
            d = os.path.join(dest, key(kind, age, k))
            rec[os.path.basename(d)] = copy_renamed(src, RH_SRC_KEY[age] % k, d, key(kind, age, k))
    return rec


def link_dir(link, target):
    """a directory junction (no copy); the stage never holds a second copy of an l3 rollout"""
    import subprocess
    if os.path.lexists(link):
        return
    os.makedirs(os.path.dirname(link), exist_ok=True)
    r = subprocess.run(["cmd", "/c", "mklink", "/J", link.replace("/", "\\"), target.replace("/", "\\")], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError("mklink failed: " + r.stdout + r.stderr)


def unlink_dir(link):
    """removes a junction made by link_dir WITHOUT touching its target (rmdir, never a recursive delete)"""
    import subprocess
    if os.path.lexists(link):
        subprocess.run(["cmd", "/c", "rmdir", link.replace("/", "\\")], capture_output=True)


def stage(stage_root, l3_t1, rh_root, kinds=KINDS, ages=("fresh", "aged"), seeds=(0, 1)):
    """junctions for D3K / D9K (from l3_t1) and RH (from rh_root) under stage_root"""
    for kd in kinds:
        for age in ages:
            for k in seeds:
                link_dir(f"{stage_root}/{key(kd, age, k)}", f"{(rh_root if kd == 'RH' else l3_t1)}/{key(kd, age, k)}")


# ---------------------------------------------------------------------------------------------- engine set-up
def setup(pull, seeds=(0, 1), kinds=KINDS):
    """env, paths, the fork's modules (read_longroll10k_n4 and read_rhacc10k) pointed at `pull`; returns a state dict (cached per pull)"""
    st = _S.get(pull)
    if st:
        return st
    os.environ.update(HEADWAY_Q3DIR=CODE + "/q3", HIERREP_STAGEB=REF, TANITEVAL_ROOT=V8 + "/rhacc10k/tree/taniteval", HEADWAY_JOIN=C.INPUTS["eval_join"][0], HEADWAY_BANK=V8 + "/res/cache/frames.npz",
                      CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2")
    for d in (REF, CODE + "/headway", CODE + "/q3"):
        if d not in sys.path:
            sys.path.insert(0, d)
    import read_longroll10k_n4 as N4
    import read_rhacc10k as B
    R = N4.R
    R.SEEDS = tuple(seeds)
    B.INTEG = REF
    B.key_of = lambda arm, m: "I10%s_s%d" % (arm, m)                                       # the stage naming (the fork's own pull uses H_..._s<m>)
    for kd in kinds:
        for age in ("fresh", "aged"):
            R.ALL_RUNS[lname(kd, age)] = SPEC[age]
    ns = argparse.Namespace(pull=pull, code=CODE, n_boot=2000, n_boot_control=300, w=pull, tree=C.TREE, seeds=tuple(seeds), tracks=C.INPUTS["tracks"][0], join=C.INPUTS["eval_join"][0], tree_ov=C.TREE)
    E = R.engine(ns)
    grid = json.load(io.open(C.INPUTS["grid_p30"][0], encoding="utf-8"))
    clip_names = [str(c) for c in np.load(C.INPUTS["eval_join"][0], allow_pickle=True)["clip"]]
    keys = R.grid_keys(grid, clip_names)
    st = _S[pull] = {"N4": N4, "R": R, "B": B, "E": E, "ns": ns, "keys": keys, "H": E[0], "RH": E[2]}
    return st


def _free(fn, name):
    return dict(zip(fn.__code__.co_freevars, [c.cell_contents for c in fn.__closure__]))[name]


def step1_check(st):
    """the planted check of note N4 on the engines as they stand: a straight 6 m/s track that starts 5 m behind the logged origin reads speed, heading and yaw-rate error 0 and along-track error 5 m
    (PASS), and the engines as they were read speed error above 0.1 m/s.  The originals are the callables the patch wrapped (closure of the patched engine)."""
    N4, H, RH = st["N4"], st["H"], st["RH"]
    return N4.planted_n3(H, RH, _free(RH.comps, "oc"), _free(H.window_cells, "ow"))


# ---------------------------------------------------------------------------------------------- decision layer (pure)
def lvl_pair(levels, kind="U"):
    return abs(float(levels[1]) - float(levels[0]))


def named_cells(out, pair, spread_run):
    """the named cells of one pair of a read_grid result with the card's verdict (rh_read.cell_verdict, floor = spread of the spread arm over the two seeds)"""
    import rh_read as RR
    P, lv, sp = out["pairs"][pair], out["levels"][spread_run], out["spread"]["family"]
    cells = {}
    for fam, cl in NAMED.items():
        for cell in cl:
            if cell == "HEADWAY:U":
                cells[cell] = RR.cell_verdict(P["headway"]["U"], lvl_pair(lv["U"]))
            else:
                cells[cell] = RR.cell_verdict(P["family"][cell], lvl_pair(sp[cell.split(":")[1] + "|all"]["levels"]))
            cells[cell]["floor_source"] = f"spread of {spread_run} over seeds"
    fams = {f: RR.family_of([cells[c]["verdict"] for c in cl]) for f, cl in NAMED.items()}
    beside = {c: {k: float(P["headway"][c][k]) if k != "d_s" else [float(x) for x in P["headway"][c][k]] for k in ("D", "A_lo", "A_hi", "d_s")} for c in ("C", "F")}
    return {"A": P["A"], "B": P["B"], "cells": cells, "families": fams, "beside": beside}


def strat_decide(pos, level_b):
    """STRATEGIC family from the three arcs (30, 50, 80 m, third tick) of a pair: pos = [{mean, lo, hi, per_seed}] x3, level_b = B arm's per-seed levels [[arc30_s0, arc30_s1], ..] (floor = spread over seeds)"""
    import rh_read as RR
    cells = []
    for m, arc in enumerate(ARCS):
        b = pos[m]
        F = None if level_b is None else abs(float(level_b[m][1]) - float(level_b[m][0]))
        if b.get("mean") is None:
            cells.append({"arc_m": arc, "verdict": "NOT-COMPUTABLE", "F": F})
            continue
        v = RR.cell_verdict({"d_s": b["per_seed"], "D": b["mean"], "A_lo": b["lo"], "A_hi": b["hi"]}, F)
        v["arc_m"], v["instrument_verdict"] = arc, b.get("verdict")
        cells.append(v)
    return {"family": RR.family_of([c["verdict"] for c in cells]), "cells": cells}


# ---------------------------------------------------------------------------------------------- engines
def read_group(st, runs, pairs, spread_run, log=print):
    """headway + four-family cells of the aged-form engine (note N4) on the 1,271-window grid; runs may mix pre-rolled and fresh runs (fresh rows are cut to the grid windows)"""
    R, N4 = st["R"], st["N4"]
    out = R.read_grid(st["ns"], st["E"], "30", st["keys"], list(runs), spread_run, pairs, {}, log)
    cn = N4.controls_n4()
    N1 = "n1_no_preroll_runs_start_at_the_origin"
    aged_names = {lname(k, "aged") for k in KINDS}
    if not [r for r in runs if r not in aged_names] and not (cn.get(N1) or {}).get("runs"):
        # n1 reads PASS only over at least one fresh run (`ok1 and all(ok1)`); a group of pre-rolled runs only has none, so n1 has nothing to check
        # here and is NOT APPLICABLE (PASS None), never a pass.  The age-cost group holds every fresh run and checks n1 on all of them (note 3, 2026-11-30).
        cn[N1] = {"runs": {}, "PASS": None, "why": "no fresh run in this group: n1 has nothing to check here; the age-cost group checks it on every fresh run"}
    eng = bool((out.get("controls") or {}).get("ALL_PASS") is True and all(v.get("PASS") is True or (k == N1 and v.get("PASS") is None) for k, v in cn.items()))
    res = {"restriction": out.get("restriction"), "counts": out.get("counts"), "controls_engines": out.get("controls"), "controls_n4": cn, "levels": out.get("levels"), "spread": out.get("spread"),
           "pairs": out.get("pairs"), "engine_controls_pass": eng, "windows": int(len(st["keys"]))}
    return res


def make_strategic(B, waive):
    """read_rhacc10k.strategic_engine, source-replaced as read_rhk10k does (waive s2, s3 for calls whose runs are all pre-rolled) and with the cells captured (CAP)"""
    src = inspect.getsource(B.strategic_engine)
    reps = [("def strategic_engine(a, runs, pairs, s3_arm, p_of, keys=None, log=print):", "def strategic_engine_l3(a, runs, pairs, s3_arm, p_of, keys=None, log=print, waive=False):"),
            ("            cells[(run, k)] = c\n", "            cells[(run, k)] = c\n            CAP[(run, k)] = c\n"),
            ('and s2["n_rows_anchor_not_t0"] == 0 and s2["files"])', 'and s2["n_rows_anchor_not_t0"] == 0 and (bool(s2["files"]) or waive))'),
            ("    if nm3 in inputs:\n", '    if waive:\n        C["s3"] = {"pass": True, "waived": True, "reason": "every run of this call is pre-rolled: no run starts at the logged state, so s2 and s3 cannot run"}\n    elif nm3 in inputs:\n'),
            # AM5 (MM 2026-11-30): s5 groups "the runs of one model" by the run's FIRST LETTER, the fork's naming convention. Here D3K and D9K share
            # the letter D, so the fresh D9K - D3K call would compare two different models. The group key becomes the model name (before "_").
            # Calls that hold one fresh run per model (every call of this card) read the same groups either way.
            ("            groups.setdefault(run[0], []).append(run)\n", '            groups.setdefault(run.split("_")[0], []).append(run)\n')]
    for o, n in reps:
        assert src.count(o) == 1, o
        src = src.replace(o, n)
    ns = dict(vars(B))
    cap = {}
    ns["CAP"] = cap
    exec(compile(src, "<strategic_engine_l3 from read_rhacc10k.strategic_engine>", "exec"), ns)
    return ns["strategic_engine_l3"], cap


def full_grid_module():
    """strat_roll_read re-executed, so its eval-141 constants (2,399 windows, 7,197 rows, 141 episodes) and its own load_ticks hold again: every
    restricted call (read_rhacc10k.strategic_engine with keys, read_longroll10k.strategic_grid) sets them on the shared module and never resets them."""
    import importlib
    if REF not in sys.path:
        sys.path.insert(0, REF)
    import strat_roll_read as S
    importlib.reload(S)
    assert (S.N_WIN, S.N_ROWS, S.N_EP) == (2399, 7197, 141), (S.N_WIN, S.N_ROWS, S.N_EP)
    return S


def strategic(st, runs, pairs, s3_arm, p_of, waive, log=print, grid=True):
    """the route-goal family (30, 50, 80 m at the third tick) for the pairs; grid=True: the 1,271 windows of grid_p30, grid=False: all of eval-141
    -> {controls, pairs: {name: {..strat_decide}}}"""
    B = st["B"]
    fn, cap = make_strategic(B, waive)
    a = argparse.Namespace(pull=st["ns"].pull, seeds=st["ns"].seeds, tracks=st["ns"].tracks, join=st["ns"].join, tree_ov=st["ns"].tree_ov)
    if not grid:
        full_grid_module()
    out = fn(a, list(runs), dict(pairs), s3_arm, dict(p_of), keys=st["keys"] if grid else None, log=log, waive=waive)
    out["grid"] = "grid_p30 (1,271 windows)" if grid else "eval-141 (2,399 windows)"
    if not out.get("ALL_PASS"):
        return out
    seeds = st["ns"].seeds
    lv = {r: [[float(np.nanmean(np.asarray(cap[(r, k)]["pos"][2])[:, m])) for k in seeds] for m in range(3)] for r in runs}
    for nm, (A, Bn) in pairs.items():
        out["pairs"][nm] = dict(strat_decide(out["pairs"][nm]["pos_30_50_80m_third_tick"], lv[Bn]), instrument=out["pairs"][nm])
    out["levels_pos_tick2"] = lv
    return out


def aged_read(st, spread_age="aged", log=print):
    """the card's pairs: AGED D9K - D3K (primary) and D3K - RH, with the STRATEGIC family; the age cost of each arm (aged - fresh, same 1,271 windows) with its own STRATEGIC read"""
    A = {k: lname(k, "aged") for k in KINDS}
    F = {k: lname(k, "fresh") for k in KINDS}
    pa = {"aged:D9K_minus_D3K": (A["D9K"], A["D3K"]), "aged:D3K_minus_RH": (A["D3K"], A["RH"])}
    g = read_group(st, [A["D9K"], A["D3K"], A["RH"]], pa, A["D3K"], log)
    res = {"aged": g}
    pr = {nm: named_cells(g, nm, A["D3K"]) for nm in pa} if g["engine_controls_pass"] else None
    s = strategic(st, [A["D9K"], A["D3K"], A["RH"]], pa, A["D3K"], {r: 30 for r in A.values()}, True, log)
    res["aged_strategic"] = s
    if pr and s.get("ALL_PASS"):
        for nm in pr:
            pr[nm]["families"]["STRATEGIC"] = s["pairs"][nm]["family"]
    res["aged_pairs"] = pr
    pc = {f"agecost:{k}": (A[k], F[k]) for k in KINDS}
    g2 = read_group(st, [A[k] for k in KINDS] + [F[k] for k in KINDS], pc, F["D3K"], log)
    res["agecost"] = g2
    ac = {nm: named_cells(g2, nm, F["D3K"]) for nm in pc} if g2["engine_controls_pass"] else None
    res["agecost_strategic"] = {}
    for k in KINDS:                                                                         # one call per kind: the first-tick check s5 groups runs by their first letter
        s2 = strategic(st, [A[k], F[k]], {f"agecost:{k}": (A[k], F[k])}, F[k], {A[k]: 30, F[k]: 0}, False, log)
        res["agecost_strategic"][k] = s2
        if ac and s2.get("ALL_PASS"):
            ac[f"agecost:{k}"]["families"]["STRATEGIC"] = s2["pairs"][f"agecost:{k}"]["family"]
    res["agecost_pairs"] = ac
    # AM5: the FRESH STRATEGIC family of D9K - D3K (and D3K - RH beside), on all of eval-141, as the fresh frozen readers read the other three families
    # there. Card section 6 names HELPS only if no family is WORSE fresh or aged, and the frozen readers do not read STRATEGIC (l3_read.decide).
    pf = {"fresh:D9K_minus_D3K": (F["D9K"], F["D3K"]), "fresh:D3K_minus_RH": (F["D3K"], F["RH"])}
    sf = strategic(st, [F["D9K"], F["D3K"], F["RH"]], pf, F["D3K"], {F[k]: 0 for k in KINDS}, False, log, grid=False)
    res["fresh_strategic"] = sf
    res["fresh_strategic_families"] = {nm: sf["pairs"][nm]["family"] for nm in pf} if sf.get("ALL_PASS") else None
    res["ALL_CONTROLS_PASS"] = bool(g["engine_controls_pass"] and g2["engine_controls_pass"] and s.get("ALL_PASS") and all(v.get("ALL_PASS") for v in res["agecost_strategic"].values())
                                    and sf.get("ALL_PASS"))
    return res


def conv(o):
    return json.loads(json.dumps(o, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1")
    a = ap.parse_args()
    seeds = tuple(int(x) for x in a.seeds.split(","))
    st = setup(a.stage, seeds)
    res = aged_read(st)
    json.dump(conv(res), io.open(a.out, "w", encoding="utf-8", newline="\n"), indent=1)
    return 0 if res["ALL_CONTROLS_PASS"] else 2


if __name__ == "__main__":
    sys.exit(main())
