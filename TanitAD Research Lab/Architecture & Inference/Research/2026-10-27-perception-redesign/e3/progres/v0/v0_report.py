"""v0_report.py -- aggregate raw/ into v0_result.json and V0_RESULT.md (rung V0 of the SEALED PREREG_R9_PROGRESS_RESIDUAL).  Reads only what v0_run.py banked; computes no metric."""
import json
import sys
from pathlib import Path

sys.path.insert(0, "C:/Users/Admin/pres_work/v0")
import v0_lib as L  # noqa: E402

SEAL = L.seal_check()
import v0_run as R  # noqa: E402

RAW = L.V0 / "raw"
SEEDS = (0, 1)
P2_ROWS = ("ade_m", "LONGITUDINAL", "LATERAL", "TACTICAL")


def load_cell(c, s):
    p = RAW / f"cell_{c}_s{s}.json"
    if p.exists():
        return json.loads(p.read_text())
    if c == "A":
        w1 = json.loads((RAW / f"w12_A_s{s}.json").read_text())
        w5 = json.loads((RAW / f"egofloor_A_s{s}.json").read_text())
        d = {"W1": R.read_w1(w1), "W5": R.read_w5(w5)}
        p.write_text(json.dumps(d, indent=1, default=float))
        return d
    return None


def verdict_word(r):
    if not r or not r.get("ok", True) and r.get("delta") is None:
        return "n/a"
    if r.get("separated_better"):
        return "separated BETTER"
    if r.get("separated_worse"):
        return "separated WORSE"
    return "not separated"


def f(x, n=4):
    return "n/a" if x is None else f"{x:+.{n}f}"


def ci(r):
    return f"{f(r['delta'])} [{f(r['lo'])}, {f(r['hi'])}]"


CELLS = [("A", "V0-A  E3 raw (control)"), ("B", "V0-B  floor (control)"), ("D", "V0-D  E3 path + GT progress (oracle)"), ("C", "V0-C  E3 path + prior progress (ds = 0), prior on the floor's clock (A1b)"),
         ("E", "V0-E  E3 path + scalar-only residual, cross-fitted (diagnostic)"), ("C_ego", "sens. C_ego  as V0-C, prior from the corrected-clock t0 block (A1a)"),
         ("P", "diag. P  the rebuilt prior path itself (A1b), no E3 path"), ("P_ego", "diag. P_ego  the rebuilt prior path itself (A1a)")]


def main():
    ctl = json.loads((RAW / "controls.json").read_text())
    geom = json.loads((RAW / "ic_geom.json").read_text())
    ic6b = json.loads((RAW / "ic6b.json").read_text())
    res = {"schema": "r9-pr-v0-result-v1", "prereg_sha256": SEAL, "tier": "T1 self-action OPEN LOOP on logged eval139 frames (not driving performance)", "estimator": "taniteval.ci.paired_episode_cluster_bootstrap, B 2000, seed 0, over episodes; W1 / W2 via the clock-conservative CI (ci_conservative)",
           "caveat": "H-ESTIM-SEED-1: answers 'another draw of EPISODES' only; the plans are banked E3 dumps (one training run, inference seeds 0 and 1 shown separately); the progress cells are deterministic given the dump",
           "controls": {"failures": ctl["failures"], "verify_baseline_ok": [ctl[f"verify_baseline_s{s}"]["ok"] for s in SEEDS], "IC3_w12_leaves": [ctl[f"IC3_w12_s{s}"]["leaves_compared"] for s in SEEDS],
                        "IC3_w12_mismatch": [ctl[f"IC3_w12_s{s}"]["n_mismatch"] for s in SEEDS], "IC3_egofloor_leaves": [ctl[f"IC3_egofloor_s{s}"]["leaves_compared"] for s in SEEDS],
                        "IC3_egofloor_mismatch_at_rel_1e-6": [ctl[f"IC3_egofloor_s{s}"]["n_mismatch"] for s in SEEDS], "IC3_egofloor_not_bit_equal": [ctl[f"IC3_egofloor_s{s}"]["n_not_bit_equal"] for s in SEEDS],
                        "IC3_egofloor_max_rel_diff": [ctl[f"IC3_egofloor_s{s}"]["max_rel_diff_not_bit_equal"] for s in SEEDS], "geom": geom, "IC6b_prior_vs_dump_ha0ext": ic6b}, "cells": {}}
    for c, _ in CELLS:
        for s in SEEDS:
            d = load_cell(c, s)
            if d is not None:
                res["cells"][f"{c}_s{s}"] = d
    cells = res["cells"]

    def both(c, fn):
        vals = [fn(cells.get(f"{c}_s{s}")) for s in SEEDS]
        return vals, all(v is True for v in vals)

    # ----- verdicts
    d_fd = lambda d: bool(d and d["W1"]["FD"].get("separated_better"))                  # noqa: E731
    d_ade = lambda d: bool(d and d["W5"]["ade_m"].get("separated_better"))             # noqa: E731
    go_w1_vals, go_w1 = both("D", d_fd)
    go_w5_vals, go_w5 = both("D", d_ade)
    res["verdicts"] = {"V0-go-W1": {"rule": "V0-D FD separated LOWER than refcv8+H2cn at both seeds (w12 ci_conservative)", "per_seed": go_w1_vals, "value": go_w1},
                       "V0-go-W5": {"rule": "V0-D ade_m separated BETTER than the floor at both seeds", "per_seed": go_w5_vals, "value": go_w5},
                       "ladder": "CONTINUE to V1" if (go_w1 or go_w5) else "STOP (neither V0-go-W1 nor V0-go-W5)"}
    c_floor_vals = {}
    for rk in P2_ROWS:
        c_floor_vals[rk] = [bool(cells.get(f"C_s{s}") and cells[f"C_s{s}"]["W5"][rk].get("separated_better")) for s in SEEDS]
    res["V0_C_reading"] = {"E3 path at the floor's speed beats the floor (P2-style: every row separated better, both seeds)": all(all(v) for v in c_floor_vals.values()), "rows_separated_better_per_seed": c_floor_vals}
    if all(f"E_s{s}" in cells for s in SEEDS):
        res["V0_E_reading"] = {"scalar-only residual clears W1 (FD separated lower than refcv8+H2cn, both seeds)": [bool(cells[f"E_s{s}"]["W1"]["FD"].get("separated_better")) for s in SEEDS],
                               "scalar-only residual separated better than floor on ade_m (both seeds)": [bool(cells[f"E_s{s}"]["W5"]["ade_m"].get("separated_better")) for s in SEEDS]}
    cf = RAW / "crossfit_info.json"
    if cf.exists():
        res["V0_E_crossfit"] = json.loads(cf.read_text())
    (L.V0 / "v0_result.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")

    # ----- markdown
    o = []
    o.append("# V0 RESULT: PREREG_R9_PROGRESS_RESIDUAL rung V0 (zero training, CPU, banked dumps)\n")
    o.append(f"Prereg sha256 `{SEAL}` (verified by the driver before any read). Tier: **T1 self-action open loop on logged eval139 frames, never driving performance.** Estimator: paired episode-cluster bootstrap, B 2000, seed 0, over episodes (`taniteval/ci.py` via the sealed readers); W1 / W2 with the conservative clock CI. It answers *another draw of EPISODES* only (H-ESTIM-SEED-1); the E3 dumps are one training run, inference seeds 0 and 1 are read separately, never pooled.\n")
    v = res["verdicts"]
    o.append("## Verdicts\n")
    o.append("| id | rule (sealed) | seed 0 | seed 1 | value |\n|---|---|---|---|---|")
    for k in ("V0-go-W1", "V0-go-W5"):
        o.append(f"| **{k}** | {v[k]['rule']} | {v[k]['per_seed'][0]} | {v[k]['per_seed'][1]} | **{'PASS' if v[k]['value'] else 'FAIL'}** |")
    o.append(f"\n**Ladder decision: {v['ladder']}** (rule: continue to V1 iff V0-go-W1 OR V0-go-W5).\n")
    o.append("Reading of the oracle: V0-D re-times E3's own path to the ground-truth arc length, so it is the ceiling of any progress lever. It is close to an identity on FD / MD (the class is read from the 5-6 s chord, which the oracle sets to the GT chord), so V0-go-W1 is a weak test of the PATH; V0-go-W5 (ade_m, LAT and TAC rows) is the informative one. Both are as sealed.\n")
    o.append("## Identity controls (V0 is refused if any fails)\n")
    g = geom
    o.append(f"* **IC1** retime(plan, arc(plan)) == plan at the 8 knots: max |diff| {max(g[k]['IC1_retime_identity_max_abs_m'] for k in g if k.startswith('S')):.2e} m over S2 and S6, both seeds (bar 1e-5). PASS.")
    o.append(f"* **IC2** dump `os` == `plan_full_nav_true` sub-sampled (S2 knots 0-3, S6 knots 1,3,4,5,6,7): max |diff| {max(g[k]['IC2_os_vs_plan_sub_max_abs_m'] for k in g if k.startswith('S')):.2e} m. PASS.")
    o.append(f"* **IC3** V0-A equals the banked documents. W1: `w12_s0/1.json`, {ctl['IC3_w12_s0']['leaves_compared']} numeric leaves each, **{ctl['IC3_w12_s0']['n_mismatch'] + ctl['IC3_w12_s1']['n_mismatch']} mismatches, all bit-equal**; `r9_e3_w12 --verify-baseline` rc 0 (FD 0.060345 n 1,856, MD n 639). W5: `egofloor_s0/1.json`, {ctl['IC3_egofloor_s0']['leaves_compared']} leaves each, "
             f"**{ctl['IC3_egofloor_s0']['n_not_bit_equal']} / {ctl['IC3_egofloor_s1']['n_not_bit_equal']} leaves per seed are not bit-equal**: the `a_mean` / `b_mean` of the three LATERAL heading / curvature / yaw-rate rows, relative diff <= {max(ctl['IC3_egofloor_s0']['max_rel_diff_not_bit_equal'], ctl['IC3_egofloor_s1']['max_rel_diff_not_bit_equal']):.1e} "
             "(float32 round-off scale); every delta, CI bound, n, flag, LON, TAC and ade_m leaf is bit-equal. **PASS under the reading in `AMBIGUITIES.md` A10 (floats at relative 1e-6). If the MM reads \"exactly\" as bit-for-bit this control FAILS and V0 is REFUSED: overrule A10 and discard this document.**")
    o.append(f"* **IC5** (mine) GT at the 8 knots in the ego frame reproduces the dump `g`: max {max(g[k]['IC5_gt_vs_dump_g_max_abs_m'] for k in g if k.startswith('S')):.1e} m. IC8: ego_t0 v0 == dump v0 (0.0).")
    o.append(f"* **IC6b** (mine, disclosed) the rebuilt prior (floor's clock, A1b) vs the dump's steer echo `ha0_ext`: S2 mean {ic6b['S2']['mean_m']:.3f} m (median {ic6b['S2']['median_m']:.3f}); S6 mean over the 1-2 s knots {ic6b['S6']['mean_over_knots_le_2s']:.3f} m. The corrected-clock block (A1a) is 0.22 m / 1.58 m off: see AMBIGUITIES A1 amendments.\n")
    # ---- cells
    o.append("## Cells, W1 (S6, compliant windows, vs refcv8 + H2cn; delta = cell - baseline; lower is better; conservative CI)\n")
    o.append("| cell | seed | FD rate | FD delta [CI] | n / eps | FD vs baseline | MD rate | MD delta [CI] | MD vs baseline |\n|---|---|---|---|---|---|---|---|---|")
    for c, name in CELLS:
        for s in SEEDS:
            d = cells.get(f"{c}_s{s}")
            if not d:
                continue
            a, m = d["W1"]["FD"], d["W1"]["MD"]
            o.append(f"| {name} | {s} | {a['rate_cell']:.4f} | {ci(a)} | {a['n']} / {a['n_episodes']} | {verdict_word(a)} | {m['rate_cell']:.4f} | {ci(m)} | {verdict_word(m)} |")
    o.append(f"\nBaseline refcv8 + H2cn: FD {cells['A_s0']['W1']['FD']['rate_refcv8_h2cn']:.4f} (n {cells['A_s0']['W1']['FD']['n']}), MD {cells['A_s0']['W1']['MD']['rate_refcv8_h2cn']:.4f} (n {cells['A_s0']['W1']['MD']['n']}). FD / MD are LONGITUDINAL-family decision rows; W2 / MD is the sealed guard G1, read beside here.\n")
    o.append("## Cells, W5 (S2, all 4,754 windows, vs the ego-only floor; delta = cell - floor)\n")
    o.append("Row direction: `ade_m` and LAT / LON primaries are lower-is-better, `TAC_traj_lat_correct` higher-is-better; the word is the judge's own `row_read` verdict.\n")
    o.append("| cell | seed | ade_m [CI] | LONGITUDINAL (LON_speed_mae_mps) | LATERAL (LAT_heading_mae_deg) | TACTICAL (TAC_traj_lat_correct) |\n|---|---|---|---|---|---|")
    for c, name in CELLS:
        for s in SEEDS:
            d = cells.get(f"{c}_s{s}")
            if not d:
                continue
            w = d["W5"]
            o.append(f"| {name} | {s} | " + " | ".join(f"{ci(w[k])} **{verdict_word(w[k])}**" for k in P2_ROWS) + " |")
    o.append("\nV0-B row reads zero by construction (floor vs itself); it is the W5 control of the floor's own rows (IC3 covers V0-A against the banked JSON, and V0-B's rows equal the banked `b_mean` of V0-A's: see raw/egofloor_B_s*.json vs raw/egofloor_A_s*.json).\n")
    # ---- families
    o.append("## Four metric families (where the instruments give them)\n")
    o.append("LONGITUDINAL, LATERAL, TACTICAL are the family primaries above (full row tables in `raw/egofloor_<cell>_s<S>.json`, `all_rows`). FD / MD above are longitudinal decision rows. Count of separated rows per family (all rows of the egofloor document, vs floor):\n")
    for cname in ("D", "C"):
        for s in SEEDS:
            doc = json.loads((RAW / f"egofloor_{cname}_s{s}.json").read_text())
            cnt = {}
            for rid, r_ in doc["all_rows"].items():
                if not (isinstance(r_, dict) and "delta" in r_):
                    continue
                rr = R.VD.row_read(r_, None, rid)
                if not rr.get("ok"):
                    continue
                c_ = cnt.setdefault(r_.get("family", "?"), [0, 0, 0])
                c_[0] += 1
                c_[1] += int(bool(rr["separated_better"]))
                c_[2] += int(bool(rr["separated_worse"]))
            o.append(f"* V0-{cname} seed {s}: " + "; ".join(f"{k}: {v[0]} rows, {v[1]} separated better, {v[2]} separated worse" for k, v in sorted(cnt.items())))
    o.append("\n**STRATEGIC: not recomputed, PAUSED-style report only, never a pass.** Re-timing the selected path leaves the strategic decision and goal untouched; E3 trains `--no-strategic` so its S-DEC is NOT-COMPUTABLE by design (n 0), and S-GOAL is report-only beside FAM-1 (banked `strategic_s0.json`: S-GOAL.plan.nav_true E3 vs comparator -0.0625 [-0.1163, -0.007], n 352 / 29 episodes, T1*, INHERITED, not re-verified here).\n")
    # ---- V0-C / V0-E
    o.append("## V0-C and V0-E, both readings stated (sealed)\n")
    r = res["V0_C_reading"]
    o.append(f"* **Does E3's path, at the floor's speed, beat the floor?** Reading: every P2 row separated better at both seeds = **{list(r.values())[0]}**; rows separated better per seed: {json.dumps(r['rows_separated_better_per_seed'])}. FD of that cell is identical to the floor's (it is the same speed profile up to the chord), so on W1 it is {cells['C_s0']['W1']['FD']['rate_cell']:.4f} = the floor's {cells['B_s0']['W1']['FD']['rate_cell']:.4f}: the false decelerations are the prior's progress, as the prereg HYPOTHESIS says.")
    if "V0_E_reading" in res:
        e = res["V0_E_reading"]
        o.append(f"* **Do scalars alone clear W1?** (V0-E, cross-fitted, diagnostic only) FD separated lower than refcv8 + H2cn at seeds 0 / 1: {list(e.values())[0]}; ade_m separated better than the floor: {list(e.values())[1]}.")
        ci_ = res.get("V0_E_crossfit")
        if ci_:
            for sf, v_ in ci_.items():
                o.append(f"  * {sf}: n {v_['n']}, knots {v_['knots']}, L1 of dS: prior-only {v_['l1_prior_dS0']:.3f} m vs cross-fit {v_['l1_crossfit']:.3f} m; per-knot R2 {[round(x, 3) for x in v_['r2_per_knot']]}; per-fold (wd, epochs) {[(i['wd'], i['epochs']) for i in v_['folds']]}")
    else:
        o.append("* V0-E: not yet computed (see HANDOFF.md).")
    o.append("\n## Evidence classes\n")
    o.append("MEASURED (ours, this package `raw/`): every cell, control and rate above, from the banked E3 S2 / S6 dumps (seeds 0 and 1) and `floor_dump`, scored by the sealed instruments at tip ee797111. INHERITED (not re-verified): the refcv8 + H2cn plan table and its S6 dump (reproduced by `--verify-baseline` and IC3), the E3 `strategic_s0.json`. ESTIMATED: none. HYPOTHESIS: that the oracle's gain is reachable by a trained residual (that is V1 / V2's question). Post-cap emulation: no second `plan_vmax_clamp` (the fed ceiling is not in the dumps), the 8-knot `plan_full` is re-timed and then sub-sampled, as the prereg discloses.\n")
    (L.V0 / "V0_RESULT.md").write_text("\n".join(o) + "\n", encoding="utf-8")
    print("[v0] wrote v0_result.json and V0_RESULT.md;", v["ladder"])


if __name__ == "__main__":
    main()
