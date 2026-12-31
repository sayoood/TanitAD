#!/usr/bin/env python3
"""ep2_smoke_check -- gate before the long E-P2 rolls.  Reads the four 20-token smoke rolls (off / on / shuffle / empty).
 C1 identity : mode 'off' (learned head passed through the wrapper) == BANKED A1 rows, bit for bit (poses+knots)  -> the wrapper is inert
 C2 live     : mode 'on' differs from 'off' on >= 1 token (the oracle path reaches the plan)
 C3 wrong-tok: mode 'shuffle' differs from 'on' on >= 1 token (the plan reads WHICH boxes, not just that some exist)
 C4 empty    : mode 'empty' differs from 'off' on >= 1 token (agent tokens are read at all by A1)
 C5 gt       : the GT rows of the smoke tokens carry >= 1 valid agent in total
Prints ZZSMOKE_PASS / ZZSMOKE_FAIL and writes the JSON."""
import json, sys
def load(p):
    d = {}
    for ln in open(p, encoding="utf-8"):
        r = json.loads(ln)
        if r.get("source", "refcv8") == "refcv8":
            d[r["token"]] = r
    return d
def mx(a, b):
    fa = [x for row in a for x in row]; fb = [x for row in b for x in row]
    return float("inf") if len(fa) != len(fb) else max((abs(x - y) for x, y in zip(fa, fb)), default=0.0)
def main():
    E, banked, out = sys.argv[1], sys.argv[2], sys.argv[3]
    R = {m: load(f"{E}/roll_smoke_{m}/bridge/rows_R8_LEGAL.jsonl") for m in ("off", "on", "shuffle", "empty")}
    B = load(banked); toks = sorted(R["off"]); res = {"n_tokens": len(toks)}
    d = lambda a, b: {t: max(mx(a[t]["knots"], b[t]["knots"]), mx(a[t]["poses"], b[t]["poses"])) for t in toks}
    c1 = d(R["off"], B); res["C1_off_vs_banked_max_abs"] = max(c1.values())
    for k, (a, b) in {"C2_on_vs_off": ("on", "off"), "C3_shuffle_vs_on": ("shuffle", "on"), "C4_empty_vs_off": ("empty", "off")}.items():
        dd = d(R[a], R[b]); res[k] = {"n_tokens_changed_gt_1e-4": sum(v > 1e-4 for v in dd.values()), "max_abs_m": max(dd.values())}
    ng = 0
    for ln in open(f"{E}/roll_smoke_on/bridge/oracle_tokens_on.jsonl"):
        ng += json.loads(ln).get("n_gt_valid", 0)
    res["C5_gt_valid_agents_total"] = ng
    ok = (res["C1_off_vs_banked_max_abs"] == 0.0 and res["C2_on_vs_off"]["n_tokens_changed_gt_1e-4"] >= 1 and
          res["C3_shuffle_vs_on"]["n_tokens_changed_gt_1e-4"] >= 1 and res["C4_empty_vs_off"]["n_tokens_changed_gt_1e-4"] >= 1 and ng >= 1)
    res["verdict"] = "PASS" if ok else "FAIL"
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res)); print("ZZSMOKE_PASS" if ok else "ZZSMOKE_FAIL"); sys.exit(0 if ok else 3)
main()
