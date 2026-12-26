"""MM 2026-12-07: R10-BEV Amendment 2 (sha256 ead37051...) re-calibration. LAST 12 in-run controller readings after the first
2 firings; unchanged map_dose_ctl.recover / share_at / solve; mean triple; outer [0.1, 1000]; 3 significant digits.
Control: each reading's recovered triple must reproduce its logged dcb_share_read at dcb_w_before to 1e-6.
Gate (A3): predicted share at w_cal on the mean triple AND the mean of per-reading shares at w_cal in [0.05, 0.15].
argv: rows file (grep -n dcb_w_before metrics.jsonl), out json."""
import json, statistics, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import map_dose_ctl as M  # noqa: E402

R = []
for ln in open(sys.argv[1], encoding="utf-8"):
    ln = ln.strip()
    if not ln:
        continue
    d = json.loads(ln.split(":", 1)[1])
    w = d["dcb_w_before"]
    rec = M.recover(d["dcbp_trunk_norm_r10_bev_sem"], d["dcbp_trunk_norm_total"], d["dcbp_trunk_proj_r10_bev_sem"], w)
    k, cl = M.solve(0.10, rec["a1sq"], rec["a1b"], rec["B2"], 0.1, 1000.0)
    R.append({"firing": len(R) + 1, "step": d.get("step"), "w_read": w, "w_eff_after": d["dcb_w_eff"], "share_read": d["dcb_share_read"],
              "share_recomputed": M.share_at(w, rec["a1sq"], rec["a1b"], rec["B2"]), "a1sq": rec["a1sq"], "a1b": rec["a1b"], "B2": rec["B2"],
              "w_solo_for_0.10": k, "solo_clamped": cl})
bad = [r["firing"] for r in R if abs(r["share_recomputed"] - r["share_read"]) > 1e-6]


def derive(sel, name):
    a = statistics.fmean(r["a1sq"] for r in sel); b = statistics.fmean(r["a1b"] for r in sel); c = statistics.fmean(r["B2"] for r in sel)
    k, cl = M.solve(0.10, a, b, c, 0.1, 1000.0)
    w3 = float(f"{k:.3g}")
    pr = [M.share_at(w3, r["a1sq"], r["a1b"], r["B2"]) for r in sel]
    p_mean = M.share_at(w3, a, b, c)
    return {"name": name, "n": len(sel), "firings": [r["firing"] for r in sel], "steps": [r["step"] for r in sel],
            "mean_triple": {"a1sq": a, "a1b": b, "B2": c}, "w_cal": k, "w_cal_3sig": w3, "clamped": cl,
            "bounds_3sig": [float(f"{0.833 * w3:.3g}"), float(f"{1.167 * w3:.3g}")],
            "pred_share_mean_triple": p_mean, "per_reading_share_at_w_cal": pr, "mean_of_per_reading_share": statistics.fmean(pr),
            "sd_of_per_reading_share": statistics.stdev(pr), "n_in_band": sum(0.05 <= s <= 0.15 for s in pr),
            "gate_A3_pass": bool(0.05 <= p_mean <= 0.15 and 0.05 <= statistics.fmean(pr) <= 0.15)}


after2 = R[2:]
out = {"schema": "r10bev_amendment2_rederive/1", "amendment_sha256": "ead3705103b5725ac889e83d0f897b5e7ba7c39a2f0814387044b82eef60aca3",
       "source": "Thor /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/metrics.jsonl md5 c0730cc83adc3fd7a90c0bca7c9b5c3b",
       "n_firings": len(R), "n_after_first2": len(after2),
       "control_share_reproduced": {"pass": not bad, "n": len(R), "bad_firings": bad},
       "sealed": derive(after2[-12:], "AMENDMENT2 last 12 after the first 2 (SEALED)"),
       "beside_all_after_first2": derive(after2, "all after the first 2 (beside, not the calibration)"),
       "dose_mean_of_stopped_run": {"mean": statistics.fmean(r["share_read"] for r in after2), "sd": statistics.stdev(r["share_read"] for r in after2),
                                    "n": len(after2), "n_in_band": sum(0.05 <= r["share_read"] <= 0.15 for r in after2)},
       "readings": R, "tier_note": "controller telemetry (training-time trunk gradient shares), not an eval result"}
pathlib.Path(sys.argv[2]).write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("n_firings", "n_after_first2", "control_share_reproduced", "dose_mean_of_stopped_run")}))
for key in ("sealed", "beside_all_after_first2"):
    d = out[key]
    print(json.dumps({k: d[k] for k in ("name", "n", "steps", "w_cal", "w_cal_3sig", "clamped", "bounds_3sig", "pred_share_mean_triple",
                                        "mean_of_per_reading_share", "sd_of_per_reading_share", "n_in_band", "gate_A3_pass")}))
for r in R:
    print(r["firing"], r["step"], r["w_read"], round(r["share_read"], 4), round(r["w_solo_for_0.10"], 2))
