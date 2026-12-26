"""MM 4a3d05 2026-12-11: R10-WPS in-run dose re-derivation (Rule Zero next lever after a projected INVALID-DOSE), the R10-BEV
Amendment-2 method (`rederive_a2.py`) applied unchanged to R10-WPS's controller rows: map_dose_ctl.recover / share_at / solve;
mean triple; outer [0.1, 1000]; 3 significant digits. Control: each reading's recovered triple must reproduce its logged
dose_r10_wps_share at dose_r10_wps_w_before to 1e-6. Also: the sealed DOSE-MEAN (after the first 2 firings) to date, and the
mean the remaining firings (to 24,500, every 500) would need for the run's DOSE-MEAN to reach the band's top 0.15.
argv: rows file (first line = metrics.jsonl md5, then the raw jsonl rows that carry dose_r10_wps_share), map_dose_ctl dir, out json."""
import json, statistics, sys, pathlib
sys.path.insert(0, sys.argv[2])
import map_dose_ctl as M  # noqa: E402

lines = [ln.strip() for ln in open(sys.argv[1], encoding="utf-8") if ln.strip()]
md5, rows = lines[0], [json.loads(ln) for ln in lines[1:]]
R = []
for d in rows:
    w = d["dose_r10_wps_w_before"]
    rec = M.recover(d["dosep_trunk_norm_r10_wps"], d["dosep_trunk_norm_total"], d["dosep_trunk_proj_r10_wps"], w)
    k, cl = M.solve(0.10, rec["a1sq"], rec["a1b"], rec["B2"], 0.1, 1000.0)
    R.append({"firing": len(R) + 1, "step": d.get("step"), "w_read": w, "w_after": d["dose_r10_wps_w"], "share_read": d["dose_r10_wps_share"],
              "share_recomputed": M.share_at(w, rec["a1sq"], rec["a1b"], rec["B2"]), "a1sq": rec["a1sq"], "a1b": rec["a1b"], "B2": rec["B2"],
              "w_solo_for_0.10": k, "solo_clamped": cl, "held": d.get("dose_r10_wps_held"), "clamped": d.get("dose_r10_wps_clamped")})
bad = [r["firing"] for r in R if abs(r["share_recomputed"] - r["share_read"]) > 1e-6]


def derive(sel, name):
    a = statistics.fmean(r["a1sq"] for r in sel); b = statistics.fmean(r["a1b"] for r in sel); c = statistics.fmean(r["B2"] for r in sel)
    k, cl = M.solve(0.10, a, b, c, 0.1, 1000.0)
    w3 = float(f"{k:.3g}")
    pr = [M.share_at(w3, r["a1sq"], r["a1b"], r["B2"]) for r in sel]
    p_mean = M.share_at(w3, a, b, c)
    return {"name": name, "n": len(sel), "steps": [r["step"] for r in sel], "mean_triple": {"a1sq": a, "a1b": b, "B2": c},
            "w_cal": k, "w_cal_3sig": w3, "clamped": cl, "bounds_3sig": [float(f"{0.833 * w3:.3g}"), float(f"{1.167 * w3:.3g}")],
            "pred_share_mean_triple": p_mean, "per_reading_share_at_w_cal": pr, "mean_of_per_reading_share": statistics.fmean(pr),
            "sd_of_per_reading_share": statistics.stdev(pr), "n_in_band": sum(0.05 <= s <= 0.15 for s in pr),
            "gate_A3_pass": bool(0.05 <= p_mean <= 0.15 and 0.05 <= statistics.fmean(pr) <= 0.15)}


after2 = R[2:]
last_step = max(r["step"] for r in R)
remaining = len(range(last_step + 500, 24956, 500))
n_total = len(after2) + remaining
s_now = sum(r["share_read"] for r in after2)
need_mean = (0.15 * n_total - s_now) / remaining if remaining else None
out = {"schema": "r10wps_inrun_rederive/1", "source": f"Thor /home/nvidia/r8ns/nt/runs/nt-r10wps-s0/metrics.jsonl md5 {md5} (run in progress)",
       "method": "R10-BEV Amendment 2 rederive_a2.py, unchanged: map_dose_ctl.recover/share_at/solve, mean triple, outer [0.1, 1000]",
       "n_firings": len(R), "control_share_reproduced": {"pass": not bad, "n": len(R), "bad_firings": bad},
       "dose_mean_to_date": {"window": "sealed: after the first 2 firings", "mean": statistics.fmean(r["share_read"] for r in after2),
                             "sd": statistics.stdev(r["share_read"] for r in after2), "n": len(after2),
                             "n_in_band": sum(0.05 <= r["share_read"] <= 0.15 for r in after2),
                             "remaining_firings_to_run_end": remaining, "mean_needed_from_remaining_to_reach_0.15": need_mean},
       "rederive_all_after_first2": derive(after2, "all after the first 2 (in-run, trained head)"),
       "rederive_last12": derive(after2[-12:], "last 12 after the first 2 (the R10-BEV Amendment-2 choice)"),
       "readings": R, "tier_note": "controller telemetry (training-time trunk gradient shares), not an eval result"}
pathlib.Path(sys.argv[3]).write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("n_firings", "control_share_reproduced", "dose_mean_to_date")}))
for key in ("rederive_all_after_first2", "rederive_last12"):
    d = out[key]
    print(json.dumps({k: d[k] for k in ("name", "n", "w_cal_3sig", "clamped", "bounds_3sig", "pred_share_mean_triple",
                                        "mean_of_per_reading_share", "sd_of_per_reading_share", "n_in_band", "gate_A3_pass")}))
for r in R:
    print(r["firing"], r["step"], round(r["w_read"], 2), round(r["share_read"], 4), round(r["w_solo_for_0.10"], 2), r["held"])
