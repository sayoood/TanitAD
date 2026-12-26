"""STAND-IN data generator for the r10_read tests and the dry run. NOT NAVSIM DATA: every token id, log name, score and label here is synthetic.

One call builds a complete read input folder (600 stand-in tokens, 30 logs, 15 drives) in which the control (A1X-C stand-in) and the arm differ by
named, controllable amounts, so a test mutates ONE input and the verdict must flip. Slice membership is deterministic in the token index.
"""
from __future__ import annotations

import gzip
import json
import os

import numpy as np
import pandas as pd

N = 600
FINAL = 24956        # the run-finished step (summary.json final_step); NOT the read step
READ = 21837         # A1X-C's read step = the chosen_step of the (stand-in) SELECTION_A1XC.json (MM rulings D1+D2)
COLS = {"NC": "no_at_fault_collisions", "DAC": "drivable_area_compliance", "EP": "ego_progress", "TTC": "time_to_collision_within_bound",
        "C": "comfort", "DDC": "driving_direction_compliance", "PDMS": "score"}
SEED_LABEL = {"s0": "R8_LEGAL", "s1": "R8_LEGAL_s1"}
SITS = ["a_steady", "b_braking", "c_stopped_queue", "d_cut_in", "e_leaving"]


def tok(i):
    return f"standin_tok_{i:05d}"


def logname(i):
    lg = i // 20
    return f"2021.05.{1 + lg // 2:02d}.10.00.00_veh-{35 + lg // 2}_{lg % 2:05d}_{lg % 2 + 1:05d}"


def slice_masks():
    i = np.arange(N)
    left = i % 15 == 1
    return {"cap1": i % 2 == 0, "cap2_left": left, "cap2_right": np.isin(i % 12, (2, 3)) & ~left, "cap3_left": i % 6 == 4, "cap3_right": i % 6 == 5,
            "cap3_straight": i % 6 == 0, "cap6_red": i % 10 == 7, "cap6_not_red": i % 10 == 8, "cap9": i % 11 == 5}


def base_scores(seed_label: str):
    rng = np.random.default_rng(7 if seed_label == "s0" else 8)
    r0 = np.random.default_rng(1)
    nc = (r0.random(N) > 0.03).astype(float)
    dac = (r0.random(N) > 0.07).astype(float)
    ttc = (r0.random(N) > 0.09).astype(float)
    ep = 0.35 + 0.4 * r0.random(N)
    c = np.ones(N)
    if seed_label == "s1":   # inference-seed noise on the CONTROL: a few tokens differ
        flip = rng.random(N) < 0.02
        ep = np.clip(ep + flip * rng.normal(0, 0.15, N), 0, 1)
    return {"NC": nc, "DAC": dac, "TTC": ttc, "EP": ep, "C": c, "DDC": np.ones(N)}


def pdms(d):
    return d["NC"] * d["DAC"] * (5 * d["TTC"] + 5 * d["EP"] + 2 * d["C"]) / 12.0


def write_scores(dirp, label, d):
    os.makedirs(os.path.join(dirp, label), exist_ok=True)
    df = pd.DataFrame({"token": [tok(i) for i in range(N)], "valid": True})
    for k, c in COLS.items():
        df[c] = pdms(d) if k == "PDMS" else d[k]
    p = os.path.join(dirp, label, label + ".csv")
    df.to_csv(p, index=False)
    json.dump({"status": "PASS", "log_failed": 0, "C3_missing": 0, "C3_unexpected": 0, "rows_jsonl_tokens": N}, open(p[:-4] + ".counts.json", "w"))
    return p


def build(root, *, shift=(0.04, 0.04), dac_drop=(0.0, 0.0), slice_hurt=None, hurt_seeds=("s0", "s1"), shares=None, n_lab_short=False, zero_head=False,
          drop_term_at=None, nonfinite_term=False, final_step=FINAL, hurt=0.12, dac_fix=(0, 0), families=True, fam_status="OK", k0_in_band=True, done=True, arm="r10bev", dose_rows=True, no_parts_at=None, drop_labelled_at=None,
          glive_short=False, glive_status="PASS", glive_no_parts=False, glive_drop_labelled=False, glive_cite_ts="20261207T010556", glive_ts="20261207T010556",
          glive_over=False, glive_zero_wp=False, glive_drop_term=False, dose_style=None, w_hi_edge=False):
    """Returns a dict of every path the reader needs. ``shift`` = EP added to the arm at (s0, s1); ``dac_drop`` = fraction of tokens whose arm DAC is set to 0;
    ``slice_hurt`` = name of a slice whose arm EP is cut by ``hurt`` (a capability regression) at ``hurt_seeds``."""
    os.makedirs(root, exist_ok=True)
    arm_id = arm                       # `arm` is rebound to a score dict below
    out = {"root": root}
    # inputs
    toks = {}
    for i in range(N):
        toks[tok(i)] = {"log_name": logname(i), "map_name": "us-nv-las-vegas-strip", "stage": 1,
                        "ego_statuses": [{"ego_velocity": [5.0, 0.0], "driving_command": [0, 1, 0, 0]}],
                        "human_future_poses": [[float(k), 0.0, 0.0] for k in range(1, 9)], "cv_poses": [[float(k), 0.0, 0.0] for k in range(1, 9)]}
    p = os.path.join(root, "navtest_inputs.json.gz")
    with gzip.open(p, "wt", encoding="utf-8") as f:
        json.dump({"tokens": toks}, f)
    out["inputs"] = p
    # scores
    masks = slice_masks()
    sd = os.path.join(root, "scores")
    out["ctrl"], out["arm"] = {}, {}
    for si, s in enumerate(("s0", "s1")):
        ctrl = base_scores(s)
        out["ctrl"][s] = write_scores(sd, f"r8nt_xc_{SEED_LABEL[s]}", ctrl)
        arm = {k: v.copy() for k, v in ctrl.items()}
        arm["EP"] = np.clip(arm["EP"] + shift[si], 0, 1)
        if dac_drop[si]:
            arm["DAC"][np.arange(N) % int(round(1 / dac_drop[si])) == 3] = 0.0
        if dac_fix[si]:
            arm["DAC"] = np.where((ctrl["DAC"] == 0) & (np.arange(N) % dac_fix[si] == 0), 1.0, arm["DAC"])
        if slice_hurt and s in hurt_seeds:
            arm["EP"] = np.where(masks[slice_hurt], np.clip(arm["EP"] - hurt, 0, 1), arm["EP"])
        out["arm"][s] = write_scores(sd, f"r8nt_rb_{SEED_LABEL[s]}", arm)
    # CAP labels (arm independent)
    i = np.arange(N)
    c2 = np.where(masks["cap2_left"], 1, np.where(masks["cap2_right"], -1, 0))
    c3 = np.where(masks["cap3_left"], 1, np.where(masks["cap3_right"], -1, np.where(masks["cap3_straight"], 2, 0)))
    st = np.where(masks["cap6_red"], "red", np.where(masks["cap6_not_red"], "not_red", "none"))
    ld = os.path.join(root, "cap")
    os.makedirs(ld, exist_ok=True)
    with gzip.open(os.path.join(ld, "cap_labels_navtest.shard0of1.jsonl.gz"), "wt", encoding="utf-8") as f:
        for k in range(N):
            f.write(json.dumps({"token": tok(k), "log": logname(k), "lab": {"cap1": bool(masks["cap1"][k]), "cap2_dir": int(c2[k]), "cap3": int(c3[k]), "cap3_class": "x",
                                                                        "cap9": bool(masks["cap9"][k]), "cap6_state": str(st[k])},
                                "cap5": {"situation": {"cap5_situation": SITS[k % 5]}}}) + "\n")
    out["cap_dir"] = ld
    # the run folder
    rd = os.path.join(root, "run")
    os.makedirs(rd, exist_ok=True)
    rows = [{"step": 12478, "conflict_controls": {"ok": True}}]
    sh = list(shares) if shares is not None else [0.10] * 25
    w = [19.8, 23.1, 16.5] + [19.8] * 22      # Amendment 2 (w_cal 19.8, clamp [16.5, 23.1])
    scr = arm_id == "r10scr"
    wps = arm_id == "r10wps"
    if wps:                  # R10-WPS: P4 controller weights around w_cal 93.4, bounds [0.01, 109.0] (Amendment 2)
        w = [93.4, 109.0, 60.0] + ([109.0] * 22 if w_hi_edge else [93.4] * 22)
    dstyle = dose_style or ("wps" if wps else "bev")
    for k, step in enumerate(range(12500, 24957, 500)):
        if scr:   # R10-SCR trainer keys: refcv10_scorer.py:215-217 (r10_n_labelled / r10_n_failed / r10_n_no_parts, r10_scorer) + :116 pick quality
            r = {"step": step, "loss": 100.0 + k, "r10_scorer": 0.5, "r10_n_labelled": 16.0, "r10_n_failed": 0.0, "r10_n_no_parts": 0.0,
                 "r10_pick_pdms": 0.8, "r10_oracle_pdms": 0.9, "r10_mean_pdms": 0.6}
        elif wps:   # R10-WPS trainer keys: refcv10_wps.py:360-365 (`r10_wps`, `r10_wps_n_windows`, `r10_wps_n_labelled`, `r10_wps_n_wp`)
            r = {"step": step, "loss": 100.0 + k, "r10_wps": 0.7, "r10_wps_n_windows": 16.0, "r10_wps_n_labelled": 16.0, "r10_wps_n_wp": 96.0, "r10_wps_drv_auroc": 0.8, "r10_wps_inside_frac": 0.6}
        else:
            r = {"step": step, "loss": 100.0 + k, "r10_bev_sem": 1.0, "r10_bev_n_windows": 16.0, "r10_bev_n_labelled": 16.0, "r10_bev_sem_miou": 0.2}
        if k < len(sh) and (dose_rows or not scr):   # the SCR arm has no dose controller; dose_rows=True writes BEV-style dcb rows anyway to prove they are ignored
            if dstyle == "wps":   # the P4 controller's rows, refcv10_dose.py:172-178 (prefix `dose_`)
                r.update({"dose_r10_wps_w_before": 93.4, "dose_r10_wps_w": w[k % len(w)], "dose_r10_wps_share": sh[k], "dose_r10_wps_target": 0.1,
                          "dose_r10_wps_clamped": 0.0, "dose_r10_wps_held": 0.0})
            else:
                r.update({"dcb_w_before": 59.3, "dcb_w_eff": w[k % len(w)], "dcb_share_read": sh[k], "dcb_share_pred": 0.1, "dcb_clamped": 0.0, "dcb_target": 0.1})
        rows.append(r)
    if n_lab_short:
        if scr:
            rows[5]["r10_n_labelled"] = 15.0
            rows[5]["r10_n_failed"] = 1.0
        elif wps:
            rows[5]["r10_wps_n_labelled"] = 15.0
        else:
            rows[5]["r10_bev_n_labelled"] = 15.0
    tk = "r10_wps" if wps else "r10_bev_sem"
    if drop_term_at is not None:
        del rows[drop_term_at][tk]
    if nonfinite_term:
        rows[7][tk] = float("nan")
    if scr and no_parts_at is not None:
        rows[no_parts_at]["r10_n_labelled"] = 14.0
        rows[no_parts_at]["r10_n_no_parts"] = 2.0
    if scr and drop_labelled_at is not None:
        del rows[drop_labelled_at]["r10_n_labelled"]
    with open(os.path.join(rd, "metrics.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump({"done": done, "arm": f"nt-{arm_id}-s0", "final_step": final_step, "zerograd_gate": {"status": "PASS", "n_untrained": 0, "untrained": []}},
              open(os.path.join(rd, "summary.json"), "w"))
    off = [{"id": 1, "case": "b_zero_state", "names": ["core.decoder.r10_scr.mlp.0.weight" if scr else ("_perception.r10_wps.0.inp.weight" if wps else "_perception.r10_bev_sem.0.weight")]}] if zero_head else []
    json.dump({"gate": "zerograd_gate", "verdict": "FAIL" if zero_head else "PASS", "offenders": off, "allowed": []}, open(os.path.join(rd, "zerograd_gate.json"), "w"))
    out["run_dir"] = rd
    # the minting gate's G-LIVE reading (STAND-IN of <OUT_ROOT>/gate_<commit12>_<run>/{evidence/G-LIVE.json, smoke/<ts>/metrics.jsonl}); keys as in the real R10-BEV file
    commit = "1eaeb36aa73c" + "0" * 28
    gate = f"gate_{commit[:12]}_nt-{arm_id}-s0"
    gd = os.path.join(root, "glive", gate)
    os.makedirs(os.path.join(gd, "evidence"), exist_ok=True)
    os.makedirs(os.path.join(gd, "smoke", glive_ts), exist_ok=True)
    srows = [{"step": 0, "conflict_controls": {"ok": True}}]
    for st in (50, 100):
        if scr:
            r = {"step": st, "loss": 90.0, "r10_scorer": 0.5, "r10_n_labelled": 16.0, "r10_n_failed": 0.0, "r10_n_no_parts": 0.0}
        elif wps:
            r = {"step": st, "loss": 90.0, "r10_wps": 0.7, "r10_wps_n_windows": 16.0, "r10_wps_n_labelled": 16.0, "r10_wps_n_wp": 96.0}
        else:
            r = {"step": st, "loss": 90.0, "r10_bev_sem": 1.0, "r10_bev_n_windows": 16.0, "r10_bev_n_labelled": 16.0}
        srows.append(r)
    lk = "r10_n_labelled" if scr else ("r10_wps_n_labelled" if wps else "r10_bev_n_labelled")
    if glive_short:
        srows[2][lk] = 15.0
        if scr:
            srows[2]["r10_n_failed"] = 1.0
    if wps and glive_over:      # labelled ABOVE the batch: the card says "!=", so this is a FAIL-BUILD too
        srows[1]["r10_wps_n_labelled"] = 17.0
    if wps and glive_zero_wp:
        for r in srows:
            if "r10_wps_n_wp" in r:
                r["r10_wps_n_wp"] = 0.0
    if wps and glive_drop_term:
        del srows[2]["r10_wps"]
    if glive_no_parts and scr:
        srows[1][lk], srows[1]["r10_n_no_parts"] = 14.0, 2.0
    if glive_drop_labelled:
        for r in srows:
            r.pop(lk, None)
    with open(os.path.join(gd, "smoke", glive_ts, "metrics.jsonl"), "w", encoding="utf-8") as f:
        for r in srows:
            f.write(json.dumps(r) + chr(10))
    json.dump({"schema": "tanitad.launch_gate/1", "kind": "evidence", "check": "G-LIVE", "status": glive_status, "binding": {"commit": commit},
               "details": {"run_dir": f"/home/nvidia/r8ns/nt/{gate}/smoke/{glive_cite_ts}"}, "note": "STAND-IN, not a result"}, open(os.path.join(gd, "evidence", "G-LIVE.json"), "w"))
    out["glive_json"] = os.path.join(gd, "evidence", "G-LIVE.json")
    out["glive_metrics"] = os.path.join(gd, "smoke", glive_ts, "metrics.jsonl")
    # families (stand-in outputs of paired_families_navsim.py)
    fd = os.path.join(root, "families")
    os.makedirs(fd, exist_ok=True)
    if families:
        for s in ("s0", "s1"):
            fam = {"ade": {"ade_m": {"delta": -0.01, "lo": -0.03, "hi": 0.01}}, "longitudinal": {"LON_speed_mae_mps": {"delta": 0.0, "lo": -0.01, "hi": 0.01}},
                   "lateral": {"LAT_cross_track_mae_m": {"delta": 0.0, "lo": -0.01, "hi": 0.01}}, "tactical": {"TAC_lat_agreement": {"delta": 0.0, "lo": -0.01, "hi": 0.01}}}
            json.dump({"status": fam_status, "n_tokens": N, "n_log_clusters": 30, "direction": "arm - a1xc", "controls": {"all_pass": True}, "paired": {"families": fam},
                       "unavailable": {"strategic": {"status": "UNAVAILABLE", "n": N, "reason": "NavSim scores no strategic decision (stand-in text)"},
                                       "longitudinal.distance_keeping": {"status": "UNAVAILABLE", "n": N, "reason": "no lead track (stand-in text)"}}},
                      open(os.path.join(fd, f"families_{arm_id.upper()}_minus_A1XC_{SEED_LABEL[s]}.json"), "w"))
    out["families_dir"] = fd
    # K0-POD stand-in
    json.dump({"band": 1.36, "seeds": {"s0": {"within_band": k0_in_band}, "s1": {"within_band": True}}}, open(os.path.join(root, "K0_POD.json"), "w"))
    out["k0pod"] = os.path.join(root, "K0_POD.json")
    return out


def make_selection(root, chosen_step=READ, status="OK", name="SELECTION_A1XC.json"):
    """STAND-IN of A1X-C's sealed SELECTION_A1XC.json: only the two keys the reader uses. Not the real file."""
    p = os.path.join(root, name)
    json.dump({"chosen_step": chosen_step, "status": status, "note": "STAND-IN, not a result"}, open(p, "w"))
    return p


def make_f_inf(R, paths, step=READ, expect_n=N, a1=None, selection_step=READ):
    """The record is built with the selection's chosen_step; a ``step`` that differs is written into the record AFTER the build (R.make_f_inf refuses a mismatch)."""
    paths["selection"] = make_selection(paths["root"], selection_step)
    rec = R.make_f_inf(paths["inputs"], paths["ctrl"]["s0"], paths["ctrl"]["s1"], selection_step, *(a1 or ("", "", "")), selection_path=paths["selection"])
    rec["ctrl_step"] = int(step)
    p = os.path.join(paths["root"], "F_INF_A1XC.json")
    json.dump(rec, open(p, "w"))
    paths["f_inf"] = p
    return rec
