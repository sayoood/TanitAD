"""adam_sat_a186.py -- ADD186 beside diagnostic (CPU, decides nothing): the mechanism prediction of the card (section 3) on the box-2 runs.

Reads AdamW's second moment (exp_avg_sq) from each pulled run's train/ckpt_last.pt at step 3,000 and reports, per parameter group, the RMS of sqrt(exp_avg_sq).
Card section 3 mechanism prediction: the predictors.1 (group predictor_L2) RMS ratio to the OWN-SEED ADD185 control at step 3,000 reads sqrt(1 + (52,700 x 1.14988 x W_V)^2) = 2.82 at x9 and 1.82 at x3 sqrt(3), within +-25 %
(V2E_s0 and V2F_s0 against C0R0B_s0, V2Eb_s0 and V2Fb_s0 against C0R0Bb_s0, both ADD185 box-2 runs; a POD control is never used). ADD185's V2DB_s0 and V2TB_s0 are read beside as references.
  python -I adam_sat_a186.py [--out <json>]   (default C:/Users/Admin/v8proof_reads_a186/beside/ADAM_SAT_A186.json)
"""
import argparse, hashlib, json, os
import torch

RUNS = "C:/Users/Admin/v8proof_runs"
KIT = os.environ.get("A186_KIT", "F:/TanitAD-scratch/v8proof")          # ONE variable: the kit root
PROBES = KIT + "/a186/code/PROBES_A186.json"
W = {r: float(v) for r, v in json.load(open(PROBES))["w"].items()}          # 4.34961e-05 (E) and 2.51125e-05 (F): the chain refuses anything else
RHO_CARD = 1.14988                                           # the card's rho (ADD184's RHO_A184.json median); 52,700 x rho x W is the card's prediction constant
COEF = 52700.0
ARMS = [("A185B2_C0R0B_s0", 0.0), ("A185B2_C0R0Bb_s0", 0.0), ("A185B2_V2DB_s0", 1.44987e-05), ("A185B2_V2TB_s0", 4.8329e-06),
        ("A186_V2E_s0", W["V2E_s0"]), ("A186_V2Eb_s0", W["V2Eb_s0"]), ("A186_V2F_s0", W["V2F_s0"]), ("A186_V2Fb_s0", W["V2Fb_s0"])]          # the new runs and ADD185's controls / references
BASE_ARM = "A185B2_C0R0B_s0"                                  # the ratio table is against the box-2 seed-0 control
OUT_DEFAULT = "C:/Users/Admin/v8proof_reads_a186/beside/ADAM_SAT_A186.json"          # read by assemble_a186.py (mechanism prediction, beside)
GROUPS = {"predictor_L2": "predictors.1.", "macro_L2": "macro_encoders.0.", "act_embed": "act_embed.", "predictor_L1 (outside reach)": "predictors.0."}


def rms_sqrt_v(ck):
    sd, st = ck["model"], ck["opt"]["state"]
    names = [k for k in sd if sd[k].is_floating_point()]
    order = [k for k in names if sd[k].ndim >= 2] + [k for k in names if sd[k].ndim < 2]
    idx = sorted(st)
    # buffers in the state dict have no optimizer state: align by walking both lists on shape
    m, j = {}, 0
    for i in idx:
        sh = tuple(st[i]["exp_avg_sq"].shape)
        while j < len(order) and tuple(sd[order[j]].shape) != sh:
            j += 1
        if j == len(order):
            raise SystemExit(f"alignment failed at optimizer index {i} shape {sh}")
        m[order[j]] = st[i]["exp_avg_sq"]
        j += 1
    out = {}
    for g, pre in GROUPS.items():
        v = [m[k].flatten() for k in m if pre in k]
        if not v:
            out[g] = None
            continue
        v = torch.cat(v).double()
        out[g] = {"n": int(v.numel()), "rms_sqrt_v": float(v.sqrt().pow(2).mean().sqrt()), "median_sqrt_v": float(v.sqrt().median())}
    return out, len(idx), len(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    a = ap.parse_args()
    rec = {"tool_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(), "tier": "beside (optimizer state, no eval)", "arms": {}}
    for r, w in ARMS:
        p = f"{RUNS}/{r}/train/ckpt_last.pt"
        if not os.path.exists(p):
            print("ABSENT", p); continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        g, n_state, n_mapped = rms_sqrt_v(ck)
        rec["arms"][r] = {"w_act_cons": w, "step": ck.get("step"), "n_opt_state": n_state, "n_mapped": n_mapped, "groups": g}
        print(r, w, ck.get("step"), n_state, n_mapped, {k: ("%.4e" % v["rms_sqrt_v"] if v else None) for k, v in g.items()}, flush=True)
    base = (rec["arms"].get(BASE_ARM) or {}).get("groups") or {}
    for r in rec["arms"]:
        rec["arms"][r]["ratio_vs_C0R0B_s0"] = {k: (v["rms_sqrt_v"] / base[k]["rms_sqrt_v"] if v and base.get(k) else None) for k, v in rec["arms"][r]["groups"].items()}
        print("ratio", r, {k: (round(x, 3) if x else None) for k, x in rec["arms"][r]["ratio_vs_C0R0B_s0"].items()})
    mech = {}
    for r, ctl, w in (("A186_V2E_s0", "A185B2_C0R0B_s0", W["V2E_s0"]), ("A186_V2Eb_s0", "A185B2_C0R0Bb_s0", W["V2Eb_s0"]), ("A186_V2F_s0", "A185B2_C0R0B_s0", W["V2F_s0"]), ("A186_V2Fb_s0", "A185B2_C0R0Bb_s0", W["V2Fb_s0"])):
        if r not in rec["arms"] or ctl not in rec["arms"]:
            continue
        g = rec["arms"][r]["groups"]["predictor_L2"]["rms_sqrt_v"] / rec["arms"][ctl]["groups"]["predictor_L2"]["rms_sqrt_v"]
        pred = (1.0 + (COEF * RHO_CARD * w) ** 2) ** 0.5
        mech[r] = {"control_used": ctl, "control_is_own_seed": True, "ratio_predictors1": g, "predicted": pred, "within_25pct": bool(abs(g / pred - 1.0) <= 0.25)}
    rec["mechanism_prediction_beside"] = {"W": W, "rho_card": RHO_CARD, "prediction": "sqrt(1 + (52,700 x rho x W)^2)", "arms": mech, "note": "decides no name"}
    print("mechanism", json.dumps(rec["mechanism_prediction_beside"]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rec, open(a.out, "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
