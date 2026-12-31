"""adam_sat184.py -- ADD184 beside diagnostic (CPU, decides nothing): is the act-cons term's effect W-invariant because AdamW normalises it away?

Reads AdamW's second moment (exp_avg_sq) from each pulled run's train/ckpt_last.pt at step 3,000 and reports, per parameter group,
the RMS of sqrt(exp_avg_sq) (the per-parameter step denominator). If the act-cons gradient dominates a group, sqrt(v) there grows in proportion
to W (so the Adam step m/sqrt(v) stops depending on W); if the world-model loss dominates, sqrt(v) reads as the W = 0 control does.
Optimizer index order = v8f_mini_train.py groups: [params ndim >= 2 in named_parameters order] + [params ndim < 2]; checked by shape.
Card section 5 mechanism prediction: the predictors.1 (group predictor_L2) ratio to C0R0_s0 reads sqrt(1 + (52,700 W_V)^2) = 1.04 (within 25 percent) for V2T_s0 against C0R0_s0 and for V2Tb_s0 against C0R0b_s0 (C0R0_s0 when C0R0b_s0's optimizer state is absent, stated); second form: the implied coefficient sqrt(r^2 - 1) / W_V lies in [0.5, 2] x 52,700 rho (rho from RHO_A184.json); the assembler reads this file.
  python -I adam_sat184.py [--out <json>]   (default C:/Users/Admin/v8proof_reads_a184/beside/ADAM_SAT_A184.json)
"""
import argparse, hashlib, json, os
import torch

RUNS = "C:/Users/Admin/v8proof_runs"
PROBES = "F:/TanitAD-scratch/v8proof/a184/code/PROBES_ADD184.json"
RHO_JSON = "F:/TanitAD-scratch/v8proof/a184/calib/RHO_A184.json"
W_V = float(json.load(open(PROBES))["w"]["V2T_s0"])          # a placeholder W raises here: the census is read after the freeze
ARMS = [("A157_C0R0_s0", 0.0), ("A157_C0R0b_s0", 0.0), ("A184_V2T_s0", W_V), ("A184_V2Tb_s0", W_V), ("A182_U2D30_s0", 5.55723e-06), ("A182_U2D10_s0", 1.66717e-05),
        ("A181_U2D3_s0", 5.55723e-05), ("A181_U2M77_s0", 0.000128372), ("A180_U2_s0", 0.000166717)]
OUT_DEFAULT = "C:/Users/Admin/v8proof_reads_a184/beside/ADAM_SAT_A184.json"          # read by assemble_a184.py (mechanism prediction, beside)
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
    base = rec["arms"]["A157_C0R0_s0"]["groups"]
    for r in rec["arms"]:
        rec["arms"][r]["ratio_vs_C0R0_s0"] = {k: (v["rms_sqrt_v"] / base[k]["rms_sqrt_v"] if v and base.get(k) else None) for k, v in rec["arms"][r]["groups"].items()}
        print("ratio", r, {k: (round(x, 3) if x else None) for k, x in rec["arms"][r]["ratio_vs_C0R0_s0"].items()})
    rho = json.load(open(RHO_JSON))["median_rho"] if os.path.exists(RHO_JSON) else None
    mech = {}
    for r, ctl in (("A184_V2T_s0", "A157_C0R0_s0"), ("A184_V2Tb_s0", "A157_C0R0b_s0")):
        if r not in rec["arms"]:
            continue
        c = ctl if ctl in rec["arms"] else "A157_C0R0_s0"
        g = rec["arms"][r]["groups"]["predictor_L2"]["rms_sqrt_v"] / rec["arms"][c]["groups"]["predictor_L2"]["rms_sqrt_v"]
        pred = (1.0 + (52700.0 * W_V * (rho if rho else 1.0)) ** 2) ** 0.5
        coef = ((g * g - 1.0) ** 0.5 / W_V) if g > 1.0 else 0.0
        band = None if rho is None else [0.5 * 52700.0 * rho, 2.0 * 52700.0 * rho]
        mech[r] = {"control_used": c, "control_is_own_seed": c == ctl, "ratio_predictors1": g, "predicted": pred, "within_25pct": bool(abs(g / pred - 1.0) <= 0.25),
                   "implied_coefficient": coef, "coefficient_band": band, "coefficient_in_band": (None if band is None else bool(band[0] <= coef <= band[1]))}
    rec["mechanism_prediction_beside"] = {"W_V": W_V, "rho": rho, "arms": mech, "note": "decides no name"}
    print("mechanism", json.dumps(rec["mechanism_prediction_beside"]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rec, open(a.out, "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
