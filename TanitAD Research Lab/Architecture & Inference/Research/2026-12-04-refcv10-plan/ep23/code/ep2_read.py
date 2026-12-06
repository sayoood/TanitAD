#!/usr/bin/env python3
"""ep2_read -- E-P2 read: oracle-agent A1 vs A1's own banked navtest read, same tokens / scorer / inference seeds.
Paired log-cluster bootstrap (navsim_ci.paired_log_cluster_bootstrap via navsim_bars8.pair_record, B=2000, seed 0) for PDMS and NC/DAC/TTC/EP/C.
The pre-committed reading (README.md, written before any oracle score existed) is applied mechanically to the seed-mean delta."""
import json, os, sys
sys.path.insert(0, "/workspace/r8ns/code/pkg/code")
os.environ.setdefault("NAVSIM_CI_PATH", "/workspace/r8ns/code/tree/taniteval/taniteval/adapters/navsim_ci.py")
import numpy as np
import navsim_bars8 as B
A1D = "/workspace/r8ns/nt/x2x3/navtest/a1/scores_navtest"
OD = sys.argv[1]; OUT = sys.argv[2]
INP = "/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz"
cfg = {**B.DEFAULT_CFG, "sub_intervals": True}
ti = B.load_inputs(INP); toks = sorted(ti.index); cl = [str(x) for x in ti.loc[toks]["log"]]
res = {"tier": "T1-family: NAVSIM v1.1 navtest PDM scorer, non-reactive, the model's own plan; ORACLE-AGENT arm is a CEILING, never a capability",
       "n_tokens": len(toks), "n_logs": len(set(cl)), "estimator": "navsim_log_cluster_bootstrap paired (log_name clusters), B=2000 seed 0", "seeds": {}}
cols = ("PDMS", "NC", "DAC", "TTC", "EP", "C")
for s, sfx in (("s0", ""), ("s1", "_s1")):
    pa = f"{OD}/r8nt_ep2or_R8_LEGAL{sfx}/r8nt_ep2or_R8_LEGAL{sfx}.csv"
    pb = f"{A1D}/r8nt_a1_R8_LEGAL{sfx}/r8nt_a1_R8_LEGAL{sfx}.csv"
    if not os.path.exists(pa):
        res["seeds"][s] = {"status": "ABSENT", "path": pa}; continue
    ao, ab = B.read_scores_csv(pa), B.read_scores_csv(pb)
    assert set(ao.index) == set(toks) == set(ab.index), "token sets differ"
    r = {"oracle": {c: round(100 * float(ao.loc[toks, c].mean()), 4) for c in cols}, "own": {c: round(100 * float(ab.loc[toks, c].mean()), 4) for c in cols}}
    r["paired_oracle_minus_own"] = {c: B.pair_record(ao, ab, toks, cl, cfg, c) for c in cols}
    res["seeds"][s] = r
done = [s for s in res["seeds"] if "paired_oracle_minus_own" in res["seeds"][s]]
if done:
    dm = float(np.mean([res["seeds"][s]["paired_oracle_minus_own"]["PDMS"]["delta_x100"] for s in done]))
    res["PDMS_delta_seed_mean_x100"] = round(dm, 4); res["seeds_read"] = done
    res["reading"] = ("oracle agents buy < 1 PDMS: agent WIRING is the defect (supports P3)" if dm < 1.0 else
                      "oracle agents buy >= 1 PDMS: agent QUALITY limits A1")
    res["reading_rule"] = "README.md, pre-committed: delta (oracle - own) seed-mean PDMS x100 < 1.0 => wiring; >= 1.0 => quality"
json.dump(res, open(OUT, "w"), indent=1)
print("ZZEP2READ", json.dumps({k: res.get(k) for k in ("PDMS_delta_seed_mean_x100", "seeds_read", "reading")}))
