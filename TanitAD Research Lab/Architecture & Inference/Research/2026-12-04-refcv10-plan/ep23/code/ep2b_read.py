import json, os, sys
sys.path.insert(0, "/workspace/r8ns/code/pkg/code")
os.environ.setdefault("NAVSIM_CI_PATH", "/workspace/r8ns/code/tree/taniteval/taniteval/adapters/navsim_ci.py")
import navsim_bars8 as B
INP = "/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz"; cfg = {**B.DEFAULT_CFG, "sub_intervals": True}
ti = B.load_inputs(INP); toks = sorted(ti.index); cl = [str(x) for x in ti.loc[toks]["log"]]
sens = B.read_scores_csv("/workspace/ep23/x23/navtest/ep2sens/scores_navtest/r8nt_ep2sens_R8_LEGAL/r8nt_ep2sens_R8_LEGAL.csv")
own = B.read_scores_csv("/workspace/r8ns/nt/x2x3/navtest/a1/scores_navtest/r8nt_a1_R8_LEGAL/r8nt_a1_R8_LEGAL.csv")
res = {"what": "SENSITIVITY: oracle boxes at presence 0.3, seed 0 (s0), vs A1 own s0; tier T1-family NAVSIM navtest PDM, ceiling not capability", "paired_sens_minus_own_s0": {c: B.pair_record(sens, own, toks, cl, cfg, c) for c in ("PDMS", "NC", "DAC", "TTC", "EP", "C")}}
p = "/workspace/ep23/x23/navtest/ep2or/scores_navtest/r8nt_ep2or_R8_LEGAL/r8nt_ep2or_R8_LEGAL.csv"
if os.path.exists(p):
    res["paired_sens_minus_oracle_presence1_s0"] = {c: B.pair_record(sens, B.read_scores_csv(p), toks, cl, cfg, c) for c in ("PDMS", "NC", "DAC", "TTC", "EP", "C")}
json.dump(res, open(sys.argv[1], "w"), indent=1); print("ZZEP2BREAD", res["paired_sens_minus_own_s0"]["PDMS"]["delta_x100"])
