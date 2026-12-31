"""adam_sat_b2.py -- ADD185 AM2 beside diagnostic (CPU, decides nothing): the mechanism prediction of the card (section 2) on the BOX-2 runs.

Reads AdamW's second moment (exp_avg_sq) from each pulled run's train/ckpt_last.pt at step 3,000 and reports, per parameter group, the RMS of sqrt(exp_avg_sq).
Card section 2 mechanism prediction: the predictors.1 (group predictor_L2) ratio to the OWN-SEED BOX-2 control at step 3,000 reads sqrt(1 + (52,700 x 1.66717e-05)^2) = 1.33 within +-25 % on BOTH arms
(V2DB_s0 against C0R0B_s0, V2DBb_s0 against C0R0Bb_s0; C0R0B_s0 when C0R0Bb_s0's optimizer state is absent, stated -- a POD control is never used). The pod runs (ADD157 / ADD184 / ADD182 ...) are read beside as references only.
1.66717e-05 = 3 x 4.8329e-06 x rho (rho 1.1499 of ADD184's RHO_A184.json); the card's constant is used as written. Second form: the implied coefficient sqrt(r^2 - 1) / W lies in [0.5, 2] x 52,700 rho.
  python -I adam_sat_b2.py [--out <json>]   (default C:/Users/Admin/v8proof_reads_a185b2/beside/ADAM_SAT_A185B2.json)
"""
import argparse, hashlib, json, os
import torch

RUNS = "C:/Users/Admin/v8proof_runs"
PROBES = "F:/TanitAD-scratch/v8proof/a185/b2port/code/PROBES_B2PORT.json"
RHO_JSON = "F:/TanitAD-scratch/v8proof/a184/calib/RHO_A184.json"          # ADD184's calibration (the base's rho; this card moves only W)
W_V = float(json.load(open(PROBES))["w"]["V2DB_s0"])          # 1.44987e-05 (the chain refuses anything else)
W_PARENT = 4.8329e-06
CARD_WRHO = 1.66717e-05                                       # the card's prediction constant: 3 x 4.8329e-06 x rho
ARMS = [("A185B2_C0R0B_s0", 0.0), ("A185B2_C0R0Bb_s0", 0.0), ("A185B2_V2DB_s0", W_V), ("A185B2_V2DBb_s0", W_V), ("A185B2_V2TB_s0", W_PARENT),
        ("A157_C0R0_s0", 0.0), ("A157_C0R0b_s0", 0.0), ("A184_V2T_s0", W_PARENT), ("A184_V2Tb_s0", W_PARENT), ("A182_U2D10_s0", 1.66717e-05), ("A182_U2D30_s0", 5.55723e-06),
        ("A181_U2D3_s0", 5.55723e-05), ("A181_U2M77_s0", 0.000128372), ("A180_U2_s0", 0.000166717)]          # box-2 runs first; the pod runs are references only (beside)
BASE_ARM = "A185B2_C0R0B_s0"                                  # the ratio table is against the BOX-2 seed-0 control
OUT_DEFAULT = "C:/Users/Admin/v8proof_reads_a185b2/beside/ADAM_SAT_A185B2.json"          # read by assemble_b2.py (mechanism prediction, beside)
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
    rho = json.load(open(RHO_JSON))["median_rho"] if os.path.exists(RHO_JSON) else None
    mech = {}
    for r, ctl in (("A185B2_V2DB_s0", "A185B2_C0R0B_s0"), ("A185B2_V2DBb_s0", "A185B2_C0R0Bb_s0")):
        if r not in rec["arms"]:
            continue
        c = ctl if ctl in rec["arms"] else "A185B2_C0R0B_s0"          # fallback: the BOX-2 seed-0 control, flagged below; never a pod control
        if c not in rec["arms"]:
            continue
        g = rec["arms"][r]["groups"]["predictor_L2"]["rms_sqrt_v"] / rec["arms"][c]["groups"]["predictor_L2"]["rms_sqrt_v"]
        pred = (1.0 + (52700.0 * CARD_WRHO) ** 2) ** 0.5
        coef = ((g * g - 1.0) ** 0.5 / W_V) if g > 1.0 else 0.0
        band = None if rho is None else [0.5 * 52700.0 * rho, 2.0 * 52700.0 * rho]
        mech[r] = {"control_used": c, "control_is_own_seed": c == ctl, "ratio_predictors1": g, "predicted": pred, "within_25pct": bool(abs(g / pred - 1.0) <= 0.25),
                   "implied_coefficient": coef, "coefficient_band": band, "coefficient_in_band": (None if band is None else bool(band[0] <= coef <= band[1]))}
    rec["mechanism_prediction_beside"] = {"W_V": W_V, "rho": rho, "card_prediction_constant_W_rho": CARD_WRHO, "arms": mech, "note": "decides no name"}
    print("mechanism", json.dumps(rec["mechanism_prediction_beside"]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rec, open(a.out, "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
