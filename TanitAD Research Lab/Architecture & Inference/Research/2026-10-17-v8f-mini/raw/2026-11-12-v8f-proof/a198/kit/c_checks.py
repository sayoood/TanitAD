#!/usr/bin/env python3
"""c_checks.py -- ADD197 controls that need torch (run on box 2 with its venv, PYTHONPATH not needed).
  c1 A_RUN B_RUN OUT   : B (CTRL_DAG_s0_OFF) against A (ADD194 DAG_s0): every state_dict tensor torch.equal, same key set; loss trace (train_log.jsonl, every key except 'sec') equal.
  c3 RUN OUT on|off    : on  = selfcheck.json carries o_speed_clamp_probe, ckpt o_speed_clamp_totals over > 0 and rows > 0, ckpt cfg o_speed_feat_clamp == 19.4
                         off = no probe key in selfcheck.json, no o_speed_feat_clamp in the ckpt cfg, no totals.
Writes OUT (json) and exits 0 on PASS, 1 on FAIL. Never the file sha256 for tensors (not portable)."""
import json, os, sys
import torch


def load(run):
    return torch.load(run + "/ckpt_last.pt", map_location="cpu", weights_only=False)


def trace(run):
    rows = [json.loads(l) for l in open(run + "/train_log.jsonl", encoding="utf-8") if l.strip()]
    return [{k: v for k, v in r.items() if k != "sec"} for r in rows]


def c1(a, b, out):
    A, B = load(a), load(b)
    sa, sb = A["model"], B["model"]
    res = {"a": a, "b": b, "keys_equal": sorted(sa) == sorted(sb), "n_tensors": len(sa), "tensors_unequal": [], "tensors_nonfinite_diff": 0}
    for k in sa:
        if k in sb and not torch.equal(sa[k], sb[k]):
            res["tensors_unequal"].append(k)
    ta, tb = trace(a), trace(b)
    res["trace_rows"] = [len(ta), len(tb)]
    res["trace_equal"] = ta == tb
    if not res["trace_equal"]:
        n = [i for i, (x, y) in enumerate(zip(ta, tb)) if x != y]
        res["trace_first_diff_row"] = n[0] if n else None
        if n:
            x, y = ta[n[0]], tb[n[0]]
            res["trace_first_diff_keys"] = {k: [x.get(k), y.get(k)] for k in x if x.get(k) != y.get(k)}
    res["step"] = [A.get("step"), B.get("step")]
    res["cfg_keys_only_in_b"] = sorted(set(B["cfg"]) - set(A["cfg"]))
    res["pass"] = bool(res["keys_equal"] and not res["tensors_unequal"] and res["trace_equal"] and ta and res["step"][0] == res["step"][1])
    res["n_tensors_unequal"] = len(res["tensors_unequal"]); res["tensors_unequal"] = res["tensors_unequal"][:10]
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("pass", "keys_equal", "n_tensors", "n_tensors_unequal", "trace_equal", "trace_rows")}))
    return 0 if res["pass"] else 1


def c3(run, out, mode):
    ck = load(run)
    sc = json.load(open(run + "/selfcheck.json", encoding="utf-8"))
    cfg = ck["cfg"]
    tot = ck.get("o_speed_clamp_totals")
    res = {"run": run, "mode": mode, "probe_in_selfcheck": "o_speed_clamp_probe" in sc, "cfg_value": cfg.get("o_speed_feat_clamp", "ABSENT"), "totals": tot}
    if mode == "on":
        p = sc.get("o_speed_clamp_probe") or {}
        res["probe"] = {k: p.get(k) for k in ("o_speed_feat_clamp", "rows", "rows_over_declared", "forced_rows_over", "forced_rows_moved", "control_max_abs_diff", "prior_max_abs_diff_forced", "pass")}
        sm = json.load(open(run + "/summary.json", encoding="utf-8"))
        res["summary"] = {k: sm.get(k) for k in ("o_speed_feat_clamp", "o_speed_clamp_rows", "o_speed_clamp_over", "o_speed_clamp_share")}
        res["pass"] = bool(res["probe_in_selfcheck"] and p.get("pass") is not False and tot and tot.get("rows", 0) > 0 and tot.get("over", 0) > 0
                           and res["cfg_value"] == 19.4 and sm.get("o_speed_clamp_over", 0) > 0 and sm.get("o_speed_feat_clamp") == 19.4)
    else:
        res["pass"] = bool(not res["probe_in_selfcheck"] and res["cfg_value"] == "ABSENT" and not tot)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({"pass": res["pass"], "probe": res["probe_in_selfcheck"], "cfg": res["cfg_value"], "totals": tot}))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    c = sys.argv[1]
    sys.exit(c1(*sys.argv[2:5]) if c == "c1" else c3(*sys.argv[2:5]))
