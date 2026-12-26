"""db_read.py -- lever 3's l3_read.py (frozen-reader commands, decide, selftest) as a wrapper for the DEEPBANK pair T6 - D3K.  Pairs per age (A minus B):
T6-D3K (primary at 'aged'), D3K-RH (beside), T6-D9K (beside).  Everything else (cell verdicts, floor = spread of D3K over seeds, the unchanged frozen readers) is l3_read's.
  python db_read.py stage  --stage DIR [--identity] [--t6-t1 OUT/t1]
  python db_read.py aged   --stage DIR --out RESULT_AGED.json [--mutant swap-pair]
  python db_read.py frozen --t1-root DIR --out-dir DIR [--run]
  python db_read.py decide --q3 .. --hw .. --out ..
  python db_read.py --selftest"""
import argparse
import json
import subprocess
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # python -I does not put the script folder on the path

import db_common as D
import db_aged as DA
import l3_read as LR  # noqa: E402

RR = LR.RR
PRIMARY = ("aged", "T6_minus_D3K", "TACTICAL:ade_tac_m")


def pairs_list():
    """(name, A_run, B_run); A minus B"""
    P = []
    for age in ("aged", "fresh"):
        P.append((f"{age}:T6_minus_D3K", LR.run("T6", age), LR.run("D3K", age)))
        P.append((f"{age}:D3K_minus_RH", LR.run("D3K", age), LR.run("RH", age)))
        P.append((f"{age}:T6_minus_D9K", LR.run("T6", age), LR.run("D9K", age)))
    return P


LR.pairs_list = pairs_list                       # frozen_cmds() and decide_all() look it up at call time
decide, frozen_cmds, q1_only_on_aged_grid, selftest = LR.decide, LR.frozen_cmds, LR.q1_only_on_aged_grid, LR.selftest
NAMED, SEEDS, run, synth_json = LR.NAMED, LR.SEEDS, LR.run, LR.synth_json


def decide_all(q3_by_age, hw_by_age):
    res = {}
    for age in ("fresh", "aged"):
        for n, a, b in pairs_list():
            if n.startswith(age + ":"):
                res[n] = decide(q3_by_age[age], hw_by_age[age], a, b)
    prim = res["aged:T6_minus_D3K"]["cells"].get(PRIMARY[2])
    return {"primary": {"pair": "aged:T6_minus_D3K", "cell": PRIMARY[2], "read": prim}, "pairs": res,
            "note": "primary = aged T6 - D3K tactical track error; a separated interval from two seeds is necessary, not sufficient (H-ESTIM-SEED-1)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=("frozen", "decide", "aged", "stage"))
    ap.add_argument("--stage")
    ap.add_argument("--t6-t1", default=D.OUT + "/t1")
    ap.add_argument("--identity", action="store_true", help="T6 slot = renamed copy of lever 3's D9K dumps (the key control)")
    ap.add_argument("--mutant", choices=("swap-pair",))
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
        rec = DA.stage(a.stage, t6_root=a.t6_t1, identity=a.identity, seeds=seeds)
        json.dump({"identity": a.identity, "copied": {k: len(v) for k, v in rec.items()}}, open(a.stage + "/STAGE_RECORD.json", "w"), indent=1)
        return 0
    if a.cmd == "frozen":
        import os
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
        res = DA.aged_read(DA.setup(a.stage, seeds), swap_pair=a.mutant == "swap-pair")
        pr = (res.get("aged_pairs") or {}).get("aged:T6_minus_D3K")
        res["primary"] = {"pair": "aged:T6_minus_D3K", "cell": PRIMARY[2], "read": None if pr is None else pr["cells"][PRIMARY[2]]}
        res["mutant"] = a.mutant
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
