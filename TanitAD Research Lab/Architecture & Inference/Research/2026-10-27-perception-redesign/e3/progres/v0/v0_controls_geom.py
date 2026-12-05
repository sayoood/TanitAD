"""Geometry identity controls IC1/IC2/IC5/IC6 (+ kappa0 provenance IC7). Writes raw/ic_geom.json. REFUSES (rc 2) on a failure of IC1/IC2/IC5."""
import sys; sys.path.insert(0, "C:/Users/Admin/pres_work/v0")
import json, sys
import v0_lib as L
L.seal_check()
import numpy as np
res = {}; fail = []
for surf, dumps in (("S2", L.S2_DUMP), ("S6", L.S6_DUMP)):
    for s in (0, 1):
        S = L.load_surface(dumps[s], surf)
        kn = list(S["knots"])
        r = {"n_windows": int(len(S["v0"])), "knots": kn}
        # IC1 retime(plan, arc(plan)) == plan at the 8 knots (<= 1e-5 m)
        plan = S["plan"]
        s_arc = L.arc(plan)
        back = L.retime(plan, s_arc)
        r["IC1_retime_identity_max_abs_m"] = float(np.abs(back - plan).max()); r["IC1_tol"] = 1e-5
        # IC2 dump os == plan sub-sampled
        r["IC2_os_vs_plan_sub_max_abs_m"] = float(np.abs(S["os"] - plan[:, kn]).max()); r["IC2_tol"] = 1e-6
        # IC5 GT8 in ego frame reproduces dump g
        G8 = L.gt8(S)
        r["IC5_gt_vs_dump_g_max_abs_m"] = float(np.abs(G8[:, kn] - S["g"]).max()); r["IC5_tol"] = 1e-4
        # IC6 rebuilt prior vs dump ha0_ext (steer echo)
        P = L.prior8(S)
        d = np.linalg.norm(P[:, kn] - S["ha0_ext"], axis=-1)
        r["IC6_prior_vs_dump_ha0ext_mean_m"] = float(d.mean()); r["IC6_max_m"] = float(d.max()); r["IC6_note"] = "steer echo vs pose-curvature prior: expected small, not zero (kinematic_prior docstring)"
        # IC7 kappa0 column = _pose_kappa0(omega0, v0)
        torch, KP, _ = L._tools()
        e = torch.from_numpy(S["ego_t0"].astype(np.float64))
        k = KP._pose_kappa0(e[:, 2], e[:, 0]).numpy()
        r["IC7_kappa0_col_vs_pose_kappa0_max"] = float(np.abs(k - S["ego_t0"][:, 3]).max())
        # IC8 v0 col == dump v0
        r["IC8_v0_col_vs_dump_v0_max"] = float(np.abs(S["ego_t0"][:, 0] - S["v0"]).max())
        # GT validity at used knots
        r["gt_valid_at_surface_knots_all"] = bool(S["gtv"][:, (np.asarray(L.HORIZON_TICKS) - 1)[kn]].min() >= 1.0)
        if r["IC1_retime_identity_max_abs_m"] > 1e-5: fail.append((surf, s, "IC1"))
        if r["IC2_os_vs_plan_sub_max_abs_m"] > 1e-6: fail.append((surf, s, "IC2"))
        if r["IC5_gt_vs_dump_g_max_abs_m"] > 1e-4: fail.append((surf, s, "IC5"))
        res[f"{surf}_s{s}"] = r
        print(surf, s, json.dumps(r))
res["failures"] = fail
json.dump(res, open("raw/ic_geom.json", "w"), indent=1)
if fail:
    open("REFUSED.md", "w").write("# V0 REFUSED\n\nFailing identity controls: %s\n\nSee raw/ic_geom.json\n" % fail)
    sys.exit(2)
