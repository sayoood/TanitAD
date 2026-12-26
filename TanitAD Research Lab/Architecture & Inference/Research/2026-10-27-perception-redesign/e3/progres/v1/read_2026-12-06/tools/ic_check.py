"""IC for V1 (runbook sec 4): identity-shift apply must reproduce E3's dump `os` (S2 and S6, seeds 0,1); then score E3-raw vs itself (FD/MD delta must be 0, ade_m delta 0, never separated)."""
import sys, json
from pathlib import Path
import numpy as np
K = sys.argv[1]; O = Path(sys.argv[2]); P = sys.argv[3]; S6 = sys.argv[4]; SPLIT = sys.argv[5]
sys.path.insert(0, K)
import r9_pr_v1 as V
rows = V.load_rows_v1(O / "v1_rows.npz")
res = {}
ok = True
for s in (0, 1):
    ds = V.arc8(rows[f"ev_plan8_s{s}"]) - V.arc8(rows["ev_P8"])
    np.savez(O / f"ic_fit_s{s}.npz", pred_X=ds)
    s2 = f"{P}/E3_R9_pf/dump_s{s}"; s6 = f"{S6}/s6_s{s}"
    rc = V.main(["apply", "--rows", str(O / "v1_rows.npz"), "--fit", str(O / f"ic_fit_s{s}.npz"), "--out-root", str(O / f"ic_cells_s{s}"), "--arms", "X", f"--s2-dump-s{s}", s2, f"--s6-dump-s{s}", s6])
    for surf, src in (("S2", s2), ("S6", s6)):
        mx = 0.0; n = 0
        for f in sorted(Path(src).glob("ep*.npz")):
            a = np.load(f)["os"].astype(np.float64); b = np.load(O / f"ic_cells_s{s}" / "X" / f"{surf}_s{s}" / f.name)["os"].astype(np.float64)
            assert a.shape == b.shape, (f, a.shape, b.shape)
            mx = max(mx, float(np.abs(a - b).max())); n += a.shape[0]
        res[f"{surf}_s{s}_maxabs_os_diff"] = mx; res[f"{surf}_s{s}_windows"] = n
        ok &= mx < 1e-4
    cell_s6 = str(O / f"ic_cells_s{s}" / "X" / f"S6_s{s}"); cell_s2 = O / f"ic_cells_s{s}" / "X" / f"S2_s{s}"
    cnpz = f"C:/Users/Admin/w12b_tip/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/out/arms/h2cn/H2CN_DEPLOY8/DEPLOY8_POS_step48852ema_pf_s{s}.npz"
    res[f"w1_cell_vs_e3_s{s}"] = V.w1_fd_vs(cell_s6, s6, s, cnpz)
    res[f"w1_e3_vs_e3_s{s}"] = V.w1_fd_vs(s6, s6, s, cnpz)
    # population identity vs E3's SEALED read (banked w12_s<S>.json: same mask file, same windows): mask sha, n_compliant, E3's own FD / MD rate on those windows
    bw = json.load(open(f"C:/Users/Admin/e3read_work/pull/read/w12_s{s}.json", encoding="utf-8"))
    d = res[f"w1_e3_vs_e3_s{s}"]["_doc"]
    res[f"pop_identity_s{s}"] = {"mask_sha_equal": d["compliant_mask_sha256"] == bw["compliant_mask_sha256"], "n_compliant": [d["n_compliant"], bw["n_compliant"]],
                                  "window_set_sha_equal": d["window_set_sha256"] == bw["window_set_sha256"],
                                  "FD_rate_a_vs_banked": [res[f"w1_e3_vs_e3_s{s}"]["FD"]["rate_a"], bw["lon_indicators"]["FD"]["rate_a"]],
                                  "MD_rate_a_vs_banked": [res[f"w1_e3_vs_e3_s{s}"]["MD"]["rate_a"], bw["lon_indicators"]["MD"]["rate_a"]],
                                  "FD_n": [res[f"w1_e3_vs_e3_s{s}"]["FD"]["n"], bw["lon_indicators"]["FD"]["n_windows"]]}
    res[f"w5_e3_vs_e3_s{s}"] = V.w5_rows_vs(s2, s2, s, SPLIT)
    res[f"w5_cell_vs_e3_s{s}"] = V.w5_rows_vs(cell_s2, s2, s, SPLIT)
    for k in ("FD", "MD"):
        ok &= res[f"w1_e3_vs_e3_s{s}"][k]["delta"] == 0 and not res[f"w1_e3_vs_e3_s{s}"][k]["separated"]
    ok &= res[f"w5_e3_vs_e3_s{s}"]["ade_m"]["delta"] == 0 and not res[f"w5_e3_vs_e3_s{s}"]["ade_m"]["separated"]
res["IC_PASS"] = bool(ok)
res["pop_identity_all_equal"] = all(res[f"pop_identity_s{s}"]["mask_sha_equal"] and res[f"pop_identity_s{s}"]["window_set_sha_equal"] and res[f"pop_identity_s{s}"]["FD_rate_a_vs_banked"][0] == res[f"pop_identity_s{s}"]["FD_rate_a_vs_banked"][1] for s in (0, 1))
(O / "IC_RESULT.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
print("IC_PASS", ok)
sys.exit(0 if ok else 3)
