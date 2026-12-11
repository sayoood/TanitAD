"""hand edits of adam_sat184.py (renamed vocabulary on the left). Imported by make_reads_a184.py."""
OLD_ARMS = ('ARMS = [("A157_C0R0_s0", 0.0), ("A157_C0R0b_s0", 0.0), ("A184_V2Tb_s0", 5.55723e-06), ("A184_V2T_s0", 1.66717e-05), ("A181_U2D3_s0", 5.55723e-05), '
            '("A181_U2M77_s0", 0.000128372), ("A180_U2_s0", 0.000166717)]')
NEW_ARMS = '''PROBES = "F:/TanitAD-scratch/v8proof/a184/code/PROBES_ADD184.json"
RHO_JSON = "F:/TanitAD-scratch/v8proof/a184/calib/RHO_A184.json"
W_V = float(json.load(open(PROBES))["w"]["V2T_s0"])          # a placeholder W raises here: the census is read after the freeze
ARMS = [("A157_C0R0_s0", 0.0), ("A157_C0R0b_s0", 0.0), ("A184_V2T_s0", W_V), ("A184_V2Tb_s0", W_V), ("A182_U2D30_s0", 5.55723e-06), ("A182_U2D10_s0", 1.66717e-05),
        ("A181_U2D3_s0", 5.55723e-05), ("A181_U2M77_s0", 0.000128372), ("A180_U2_s0", 0.000166717)]'''
OLD_DOC = "reads 1.33 (V2T_s0) and 1.04 (V2Tb_s0), each met within 25 percent; assemble_a184.py reads this file."
NEW_DOC = ("reads sqrt(1 + (52,700 W_V)^2) = 1.04 (within 25 percent) for V2T_s0 against C0R0_s0 and for V2Tb_s0 against C0R0b_s0 (C0R0_s0 when C0R0b_s0's optimizer state is absent, stated); "
           "second form: the implied coefficient sqrt(r^2 - 1) / W_V lies in [0.5, 2] x 52,700 rho (rho from RHO_A184.json); the assembler reads this file.")
OLD_TAIL = "    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)"
NEW_TAIL = '''    rho = json.load(open(RHO_JSON))["median_rho"] if os.path.exists(RHO_JSON) else None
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
''' + OLD_TAIL
EDITS = [(OLD_ARMS, NEW_ARMS, 1), (OLD_DOC, NEW_DOC, 1), (OLD_TAIL, NEW_TAIL, 1)]
