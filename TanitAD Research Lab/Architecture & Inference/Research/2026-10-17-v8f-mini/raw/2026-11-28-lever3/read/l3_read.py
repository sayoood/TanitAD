"""l3_read.py -- the LEVER3 read (card PREREG_V8F_LEVER3_V2 section 5, Amendment 3).  numpy only; it decides nothing the frozen readers do not measure.
Pipeline (rollouts of l3_roll.py land in OUT/t1/I10<KIND>_<FORM>_s<k>/, KIND = D3K | D9K | RH, FORM = RR50E1 (fresh) | RR50E1P30 (aged)):
  1. `frozen`  : prints/runs the UNCHANGED frozen readers on those folders: headway_read_r2.py (U, C, F) and q3_read_r3.py (LONGITUDINAL / LATERAL / TACTICAL cells), both from the RH read package copy
                 (F:/TanitAD-scratch/rollhist/read/code), `--same-sign`, `--spread-arm I10D3K_<FORM>`.  They carry the paired episode-cluster bootstrap (B 2,000, seed 0), pooled over the two seeds.
  2. `decide`  : applies the card's rule to their RESULT_Q3.json / RESULT_HEADWAY.json:
        cell BETTER / WORSE  = the pooled paired interval excludes 0 on that side, every seed's mean agrees in sign, and |D| > F  (rh_read.cell_verdict, imported UNEDITED);  else NOT-SEPARATED
        F (floor)            = the spread of D3K over the two seeds, |level(D3K_s1) - level(D3K_s0)|, per cell (the card's floor; the RH read used the larger of two arms' spreads)
        family               = rh_read.family_of over the named cells (LONGITUDINAL speed_mae_mps, along_mae_m, HEADWAY:U; LATERAL heading_mae_deg, yaw_rate_mae_degps; TACTICAL ade_tac_m); STRATEGIC and the aged/age-cost reads are l3_aged.py (`aged` command)
        primary              = AGED pair D9K - D3K, cell TACTICAL:ade_tac_m (tactical track error, C5 form).  Beside, naming nothing: FRESH D9K - D3K, D3K - RH at both ages, each arm's own age cost (aged - fresh on the same 1,271 windows).
  3. `--selftest`: planted arms on synthetic per-window data through `boot_pair` (a pooled paired episode-cluster bootstrap with the same estimator as the frozen readers; used ONLY by the self-test, never on rollout data).
A separated interval from two training seeds is necessary and not sufficient (H-ESTIM-SEED-1); the floor is the seed term, the bootstrap answers "another draw of episodes" only.
Usage:  python l3_read.py frozen --t1-root OUT/t1 --out-dir OUT/read [--run]   |   python l3_read.py decide --q3 .. --hw .. --out RESULT_LEVER3.json   |   python l3_read.py --selftest"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import l3_read_common as C  # noqa: E402

sys.path.insert(0, C.RH_READ)
import rh_read as RR  # noqa: E402   (the RH read package's decision cells, unedited)

FORMS = {"fresh": "RR50E1", "aged": "RR50E1P30"}
SEEDS = (0, 1)
CODE = C.RH_READ + "/code"
PRIMARY = ("aged", "D9K_minus_D3K", "TACTICAL:ade_tac_m")
NAMED = {"LONGITUDINAL": ["LONGITUDINAL:speed_mae_mps", "LONGITUDINAL:along_mae_m", "HEADWAY:U"], "LATERAL": ["LATERAL:heading_mae_deg", "LATERAL:yaw_rate_mae_degps"], "TACTICAL": ["TACTICAL:ade_tac_m"]}


def run(kind, age):
    return f"{kind}_{FORMS[age]}"


def pairs_list():
    """the pairs of the card as (name, A_run, B_run); A minus B.  RH folders are the fork's box-2 rollouts of rows 211 / ADD147 pulled under the same folder scheme (I10RH_<FORM>_s<k>)."""
    P = []
    for age in ("aged", "fresh"):
        P.append((f"{age}:D9K_minus_D3K", run("D9K", age), run("D3K", age)))
        P.append((f"{age}:D3K_minus_RH", run("D3K", age), run("RH", age)))
    for k in ("D3K", "D9K"):
        P.append((f"agecost:{k}", run(k, "aged"), run(k, "fresh")))       # same 1,271 windows: the fresh dumps are cut to the grid_p30 windows by the aged-read engine (read_longroll10k_n4); NOT wired here
    return P


def frozen_cmds(t1_root, out_dir, pairs=None):
    """the commands of the two unchanged frozen readers.  The headway/q3 readers take pairs 'A:B' over run names (folders I10<A>_s<k>) and one spread arm; floors are recomputed in `decide` (spread of D3K)."""
    cmds = []
    for age in ("fresh", "aged"):
        ps = ",".join(f"I10{a}:I10{b}" for n, a, b in (pairs or pairs_list()) if n.startswith(age + ":"))   # the readers' arm = the folder name less _s<k> (I10<run>), as the spread arm and rh_read.pk
        sp = f"I10{run('D3K', age)}"
        for name, d, script, extra in (("hw", "headway", "headway_read_r2.py", []), ("q3", "q3", "q3_read_r3.py", ["--same-sign"])):
            cmds.append((f"{name}_{age}", [C.PY, "-u", f"{CODE}/{d}/{script}", "read", "--t1-root", t1_root, "--pairs", ps, "--seeds", "0,1", "--spread-arm", sp, "--spread-seeds", "0,1"] + extra
                         + ["--out-dir", f"{out_dir}/{name}_{age}"], f"{CODE}/{d}"))
    return cmds


AGED_GRID = {"n_windows": 1271, "n_episodes": 141}                 # grid_p30: the windows with a 30-step pre-roll (card section 5)


def q1_only_on_aged_grid(name, rc, out):
    """(accepted, why) for one frozen-reader exit.  The frozen q3 reader's control q1 compares its window count with eval-141's (2,399); the AGED
    runs are on the 1,271-window grid by design, so q1 fails on every aged read and the reader exits 2 with its pair cells written.  That read is
    beside only (Amendment 5: it names nothing).  Accepted: exactly that, the aged q3 read with q1 the ONLY failing control and its read count
    the grid's.  Anything else (a fresh reader, another control, another count, no result file) is not accepted (note 4, 2026-11-30)."""
    if rc == 0:
        return True, "exit 0"
    if not (name == "q3_aged" and rc == 2):
        return False, f"exit {rc}"
    import glob
    f = sorted(glob.glob(f"{out}/**/RESULT_Q3*.json", recursive=True))
    if len(f) != 1:
        return False, f"exit 2 and {len(f)} result files"
    c = json.load(open(f[0], encoding="utf-8")).get("controls") or {}
    failing = sorted(k for k, v in c.items() if isinstance(v, dict) and v.get("PASS") is not True)
    rd = (c.get("q1_window_counts") or {}).get("read") or {}
    if failing == ["q1_window_counts"] and all(rd.get(k) == v for k, v in AGED_GRID.items()):
        return True, "beside-only aged read: q1 (eval-141 window count) fails by construction on the 1,271-window grid; every other control PASS"
    return False, f"exit 2, failing controls {failing}, q1 read {rd}"


def decide(q3, hw, A, B, seeds=SEEDS):
    """one pair A minus B from the frozen readers' JSON -> cells with verdicts, floor = spread of B (the D3K side) over seeds"""
    key = RR.pk(A, B)
    P, H = (q3.get("pairs") or {}).get(key), (hw.get("pairs") or {}).get(key)
    out = {"A": A, "B": B, "cells": {}, "families": {}, "beside": {}}
    for fam, cells in NAMED.items():
        vs = []
        for cell in cells:
            if cell == "HEADWAY:U":
                F = RR.spread(lambda r, s: RR.lvl_hw(hw, r, s), B, seeds)
                v = RR.cell_verdict(None if H is None else H["cells"].get("U"), F)
            else:
                F = RR.spread(lambda r, s, c=cell: RR.lvl_q3(q3, r, s, c), B, seeds)
                v = RR.cell_verdict(None if P is None else P["families"].get(cell), F)
            v["floor_source"] = "spread of the B arm (D3K) over seeds 0,1"
            out["cells"][cell] = v
            vs.append(v["verdict"])
        out["families"][fam] = RR.family_of(vs)
    out["families"]["STRATEGIC"] = "NOT-READ-HERE"
    out["beside"] = {c: None if H is None or c not in H["cells"] else {k: H["cells"][c][k] for k in ("D", "A_lo", "A_hi", "d_s")} for c in ("C", "F")}
    return out


def decide_all(q3_by_age, hw_by_age):
    res = {}
    for age in ("fresh", "aged"):
        for n, a, b in pairs_list():
            if n.startswith(age + ":"):
                res[n] = decide(q3_by_age[age], hw_by_age[age], a, b)
    prim = res["aged:D9K_minus_D3K"]["cells"].get(PRIMARY[2])
    return {"primary": {"pair": "aged:D9K_minus_D3K", "cell": PRIMARY[2], "read": prim}, "pairs": res,
            "note": "primary = age cost, C5 form; separated interval from two seeds is necessary, not sufficient (H-ESTIM-SEED-1); agecost pairs and STRATEGIC are read by their own engines"}


# ---- the self-test stand-in of the frozen bootstrap: pooled paired episode-cluster bootstrap, same draw of episodes for every seed
def boot_pair(a, b, ep, B=1000, seed=0):
    """a, b: {seed: per-window array (same windows)}; ep: episode id per window.  -> {D, d_s, A_lo, A_hi}"""
    ids = np.unique(ep)
    idx = {e: np.nonzero(ep == e)[0] for e in ids}
    seeds = sorted(a)
    S = {s: np.array([(a[s][idx[e]] - b[s][idx[e]]).sum() for e in ids]) for s in seeds}
    N = np.array([len(idx[e]) for e in ids])
    rng = np.random.default_rng(seed)
    Ds = []
    for _ in range(B):
        j = rng.integers(0, len(ids), len(ids))
        Ds.append(np.mean([S[s][j].sum() / N[j].sum() for s in seeds]))
    d_s = [float(S[s].sum() / N.sum()) for s in seeds]
    return {"D": float(np.mean(d_s)), "d_s": d_s, "A_lo": float(np.percentile(Ds, 2.5)), "A_hi": float(np.percentile(Ds, 97.5))}


def _synth(shift_by_seed, rng, n_ep=141, w=6, noise=0.5, base=(2.0, 2.1)):
    """per-window tactical track error for D3K and D9K, two seeds.  D3K seed levels differ by base (floor 0.1 m); D9K = D3K + shift + noise."""
    ep = np.repeat(np.arange(n_ep), w)
    epfx = rng.normal(0, 0.8, n_ep)[ep]
    a, b = {}, {}
    for s in SEEDS:
        b[s] = base[s] + epfx + rng.normal(0, noise, ep.size)
        a[s] = b[s] + shift_by_seed[s] + rng.normal(0, noise * 0.3, ep.size)           # D9K = D3K on the same windows, plus the lever effect
    return a, b, ep


def synth_json(shift_by_seed, seed=7):
    """frozen-reader-shaped JSON for the pair aged:D9K_minus_D3K on TACTICAL:ade_tac_m (every other cell planted 0), from per-window data via boot_pair"""
    rng = np.random.default_rng(seed)
    a, b, ep = _synth(shift_by_seed, rng)
    cell = boot_pair(a, b, ep)
    A, B = run("D9K", "aged"), run("D3K", "aged")
    zero = {"D": 0.0, "d_s": [0.0, 0.0], "A_lo": -0.05, "A_hi": 0.05}
    cells = [c for f in NAMED.values() for c in f if c != "HEADWAY:U"]
    q3 = {"pairs": {RR.pk(A, B): {"families": {c: dict(zero) for c in cells}}}, "arm_levels": {}}
    q3["pairs"][RR.pk(A, B)]["families"]["TACTICAL:ade_tac_m"] = cell
    for r, d in ((A, a), (B, b)):
        for s in SEEDS:
            q3["arm_levels"][f"I10{r}_s{s}"] = {c.split(":")[1] + "|all": (float(d[s].mean()) if c == "TACTICAL:ade_tac_m" else 1.0 + 0.01 * s) for c in cells}
    hw = {"pairs": {RR.pk(A, B): {"cells": {"U": dict(zero), "C": dict(zero)}}}, "levels": {f"I10{r}": {"cells": {"U": {"per_seed": [0.1, 0.11]}}} for r in (A, B)}}
    return q3, hw, A, B


def selftest():
    res, ok = {}, True

    def prim(shift):
        q3, hw, A, B = synth_json(shift)
        return decide(q3, hw, A, B)["cells"]["TACTICAL:ade_tac_m"]
    p1 = prim({0: 1.0, 1: 1.0})
    z0 = prim({0: 0.0, 1: 0.0})
    one = prim({0: 1.0, 1: 0.0})          # one seed only: the same-sign rule refuses a lever read
    small = prim({0: 0.05, 1: 0.05})       # below the 0.1 m floor of D3K over seeds (base 2.0 vs 2.1)
    res["planted_plus1m_both_seeds"] = {"verdict": p1["verdict"], "D": round(p1["D"], 3), "interval": [round(x, 3) for x in p1["interval"]], "F": round(p1["F"], 3)}
    res["zero_shift"] = {"verdict": z0["verdict"], "D": round(z0["D"], 3), "interval": [round(x, 3) for x in z0["interval"]]}
    res["plus1m_one_seed_only"] = {"verdict": one["verdict"]}
    res["plus0.05m_below_floor"] = {"verdict": small["verdict"], "F": round(small["F"], 3)}
    ok &= p1["verdict"] == "WORSE" and abs(p1["D"] - 1.0) < 0.05          # D9K - D3K > 0 on an error metric = worse
    ok &= z0["verdict"] == "NOT-SEPARATED"
    ok &= one["verdict"] == "NOT-SEPARATED"
    ok &= small["verdict"] == "NOT-SEPARATED"
    # a -1 m shift reads BETTER (sign of the verdict follows the sign of D)
    q3, hw, A, B = synth_json({0: -1.0, 1: -1.0})
    neg = decide(q3, hw, A, B)["cells"]["TACTICAL:ade_tac_m"]
    res["planted_minus1m"] = {"verdict": neg["verdict"]}
    ok &= neg["verdict"] == "BETTER"
    # mutation: floor switched off must make the below-floor arm straddle-read separated (the instrument sees the floor)
    q3, hw, A, B = synth_json({0: 0.05, 1: 0.05})
    c = q3["pairs"][RR.pk(A, B)]["families"]["TACTICAL:ade_tac_m"]
    mut = RR.cell_verdict(c, 0.0)
    res["mutation_floor_zero_reads_separated"] = mut["verdict"]
    ok &= mut["verdict"] == "WORSE"
    # the family reading over the planted cell
    q3, hw, A, B = synth_json({0: 1.0, 1: 1.0})
    res["families_plus1m"] = decide(q3, hw, A, B)["families"]
    ok &= res["families_plus1m"]["TACTICAL"] == "WORSE" and res["families_plus1m"]["LATERAL"] == "NOT-SEPARATED"
    res["PASS"] = bool(ok)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=("frozen", "decide", "aged", "stage"))
    ap.add_argument("--stage")
    ap.add_argument("--l3-t1")
    ap.add_argument("--rh-root")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--t1-root")
    ap.add_argument("--out-dir")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--q3")
    ap.add_argument("--hw")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        r = selftest()
        print(json.dumps(r, indent=1))
        return 0 if r["PASS"] else 1
    if a.cmd == "frozen":
        status = {}
        for name, cmd, cwd in frozen_cmds(a.t1_root, a.out_dir):
            print(name, " ".join(cmd), "(cwd " + cwd + ")")
            if a.run:
                rc = subprocess.run(cmd, cwd=cwd).returncode
                ok, why = q1_only_on_aged_grid(name, rc, f"{a.out_dir}/{name}")
                status[name] = {"rc": rc, "accepted": ok, "why": why}
                json.dump(status, open(f"{a.out_dir}/FROZEN_STATUS.json", "w", encoding="utf-8", newline="\n"), indent=1)
                if rc and not ok:
                    return rc
        return 0
    if a.cmd == "stage":                                  # junctions for the l3 runs + the RH copies (rh_dumps) under one root
        import l3_aged as AG
        AG.stage(a.stage, a.l3_t1, a.rh_root, seeds=tuple(int(x) for x in a.seeds.split(",")))
        return 0
    if a.cmd == "aged":                                   # AGED pairs (primary), STRATEGIC family, age-cost pairs: the fork's note-N4 engine, l3_aged.py
        import l3_aged as AG
        seeds = tuple(int(x) for x in a.seeds.split(","))
        res = AG.aged_read(AG.setup(a.stage, seeds))
        pr = (res.get("aged_pairs") or {}).get("aged:D9K_minus_D3K")
        res["primary"] = {"pair": "aged:D9K_minus_D3K", "cell": PRIMARY[2], "read": None if pr is None else pr["cells"][PRIMARY[2]]}
        json.dump(AG.conv(res), open(a.out, "w"), indent=1)
        return 0 if res["ALL_CONTROLS_PASS"] else 2
    if a.cmd == "decide":
        q3, hw = json.load(open(a.q3)), json.load(open(a.hw))
        age = "aged" if "P30" in json.dumps(list(q3.get("pairs", {}))[:1]) else "fresh"
        res = decide_all({age: q3, "fresh" if age == "aged" else "aged": {}}, {age: hw, "fresh" if age == "aged" else "aged": {}})
        res["reader_controls"] = {nm: {"ALL_PASS": (d.get("controls") or {}).get("ALL_PASS"),
                                       "failing": sorted(k for k, v in (d.get("controls") or {}).items() if isinstance(v, dict) and v.get("PASS") is not True)}
                                  for nm, d in (("q3", q3), ("headway", hw))}                  # the aged q3 read fails q1 by construction (note 4); shown, not hidden
        json.dump(res, open(a.out, "w"), indent=1)
        return 0
    ap.error("a command or --selftest")


if __name__ == "__main__":
    sys.exit(main())
