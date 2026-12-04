"""r7_read.py -- lever 3's l3_read.py (frozen-reader commands, decide, selftest) as a wrapper for the recov_v1 pair (port of deepbank/read/db_read.py).  Pairs per age (A minus B):
T7-T6 (primary at 'aged'), T7-D3K (beside).  The frozen readers get `--spread-arm I10T6_<FORM>` (floor = spread of T6 over seeds, the card's B arm); `decide` takes the floor from each
pair's own B arm (T6 for the primary, D3K for the beside pair) and says so in floor_source.  Everything else (cell verdicts, the unchanged frozen readers) is l3_read's.
  python r7_read.py stage  --stage DIR [--identity] [--t6-t1 DIR] [--t7-t1 DIR] [--mutant-1e9]
  python r7_read.py aged   --stage DIR --out RESULT_AGED.json
  python r7_read.py frozen --t1-root DIR --out-dir DIR [--run]
  python r7_read.py decide --q3 .. --hw .. --out ..
  python r7_read.py --selftest"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # python -I does not put the script folder on the path

import r7_common as D
import r7_aged as DA
import l3_read as LR  # noqa: E402

RR = LR.RR
C = D.C
PRIMARY = D.PRIMARY
SEEDS, NAMED, run, synth_json = LR.SEEDS, LR.NAMED, LR.run, LR.synth_json
q1_only_on_aged_grid, selftest = LR.q1_only_on_aged_grid, LR.selftest


def pairs_list():
    """(name, A_run, B_run); A minus B"""
    P = []
    for age in ("aged", "fresh"):
        P.append((f"{age}:T7_minus_T6", run("T7", age), run("T6", age)))
        P.append((f"{age}:T7_minus_D3K", run("T7", age), run("D3K", age)))
    return P


LR.pairs_list = pairs_list


def frozen_cmds(t1_root, out_dir, pairs=None):
    """the commands of the two unchanged frozen readers; same as l3_read.frozen_cmds except the spread arm, which is T6 (not D3K)"""
    cmds = []
    for age in ("fresh", "aged"):
        ps = ",".join(f"I10{a}:I10{b}" for n, a, b in (pairs or pairs_list()) if n.startswith(age + ":"))
        sp = f"I10{run('T6', age)}"
        for name, d, script, extra in (("hw", "headway", "headway_read_r2.py", []), ("q3", "q3", "q3_read_r3.py", ["--same-sign"])):
            cmds.append((f"{name}_{age}", [C.PY, "-u", f"{LR.CODE}/{d}/{script}", "read", "--t1-root", t1_root, "--pairs", ps, "--seeds", "0,1", "--spread-arm", sp, "--spread-seeds", "0,1"] + extra
                         + ["--out-dir", f"{out_dir}/{name}_{age}"], f"{LR.CODE}/{d}"))
    return cmds


LR.frozen_cmds = frozen_cmds


def decide(q3, hw, A, B, seeds=SEEDS):
    out = LR.decide(q3, hw, A, B, seeds)
    for v in out["cells"].values():
        v["floor_source"] = f"spread of the B arm ({B.split('_')[0]}) over seeds 0,1"
    return out


def decide_all(q3_by_age, hw_by_age):
    res = {}
    for age in ("fresh", "aged"):
        for n, a, b in pairs_list():
            if n.startswith(age + ":"):
                res[n] = decide(q3_by_age[age], hw_by_age[age], a, b)
    prim = res["aged:T7_minus_T6"]["cells"].get(PRIMARY[2])
    return {"primary": {"pair": "aged:T7_minus_T6", "cell": PRIMARY[2], "read": prim}, "pairs": res,
            "note": "primary = aged T7 - T6 tactical track error; a separated interval from two seeds is necessary, not sufficient (H-ESTIM-SEED-1)"}


def mutate_one_window(run_dir, key_, delta=1e-9):
    """the MUTANT of the identity control: +delta on the tracks (cl, ol, fl) of window 0 of the first dump file of a COPIED run folder (never a junction).  Returns what was changed."""
    import glob
    import numpy as np
    fs = sorted(glob.glob(f"{run_dir}/dump_{key_}_m10_causal_heads/ep*.npz"))
    assert fs and not D.is_reparse(run_dir) and not os.path.islink(fs[0]), f"{run_dir}: a mutant is only ever planted in a COPY, never through a junction onto banked dumps"
    z = dict(np.load(fs[0]))
    before = {k: float(z[k][0].ravel()[0]) for k in ("cl", "ol", "fl")}
    for k in ("cl", "ol", "fl"):
        z[k] = z[k].copy()
        z[k][0] = z[k][0] + delta
    np.savez(fs[0], **z)
    return {"file": fs[0], "window": 0, "delta": delta, "arrays": ["cl", "ol", "fl"], "first_value_before": before}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=("frozen", "decide", "aged", "stage"))
    ap.add_argument("--stage")
    ap.add_argument("--t6-t1", default=D.T6_T1)
    ap.add_argument("--t7-t1", default=D.T7_T1)
    ap.add_argument("--identity", action="store_true", help="T7 slot = renamed copy of T6's banked dumps (the key control)")
    ap.add_argument("--mutant-1e9", action="store_true", help="with --identity: +1e-9 on one window of the aged s0 and of the fresh s0 T7-slot copies (the compare must go RED)")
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
    seeds = tuple(int(x) for x in a.seeds.split(","))
    if a.cmd == "stage":
        rec = DA.stage(a.stage, t7_root=a.t7_t1, t6_root=a.t6_t1, identity=a.identity, seeds=seeds)
        muts = []
        if a.mutant_1e9:
            assert a.identity
            for age in ("aged", "fresh"):
                k7 = DA.key("T7", age, 0)
                muts.append(mutate_one_window(f"{a.stage}/{k7}", k7))
        json.dump({"identity": a.identity, "copied": {k: len(v) for k, v in rec.items()}, "mutations": muts}, open(a.stage + "/STAGE_RECORD.json", "w"), indent=1)
        return 0
    if a.cmd == "frozen":
        os.makedirs(a.out_dir, exist_ok=True)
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
    if a.cmd == "aged":
        res = DA.aged_read(DA.setup(a.stage, seeds))
        pr = (res.get("aged_pairs") or {}).get("aged:T7_minus_T6")
        res["primary"] = {"pair": "aged:T7_minus_T6", "cell": PRIMARY[2], "read": None if pr is None else pr["cells"][PRIMARY[2]]}
        json.dump(DA.conv(res), open(a.out, "w"), indent=1)
        return 0 if res["ALL_CONTROLS_PASS"] else 2
    if a.cmd == "decide":
        q3, hw = json.load(open(a.q3)), json.load(open(a.hw))
        age = "aged" if "P30" in json.dumps(list(q3.get("pairs", {}))[:1]) else "fresh"
        other = "fresh" if age == "aged" else "aged"
        res = decide_all({age: q3, other: {}}, {age: hw, other: {}})
        res["reader_controls"] = {nm: {"ALL_PASS": (d.get("controls") or {}).get("ALL_PASS"),
                                       "failing": sorted(k for k, v in (d.get("controls") or {}).items() if isinstance(v, dict) and v.get("PASS") is not True)}
                                  for nm, d in (("q3", q3), ("headway", hw))}
        json.dump(res, open(a.out, "w"), indent=1)
        return 0
    ap.error("a command or --selftest")


if __name__ == "__main__":
    sys.exit(main())
