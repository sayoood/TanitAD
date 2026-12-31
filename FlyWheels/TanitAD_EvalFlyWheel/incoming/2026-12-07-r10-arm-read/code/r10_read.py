#!/usr/bin/env python3
"""r10_read -- the dev-box reader of a refcv10 S2 lever-arm navtest read, PARAMETERISED BY ARM (R10-BEV, R10-SCR and R10-WPS encoded, each from its own
sealed card). CPU only. It RE-IMPLEMENTS NO ESTIMATOR: A1's pinned ``x2_read`` / ``navsim_bars8`` /
``navsim_ci`` (md5 pins below; any other bytes are refused) do the paired log-cluster bootstrap (single-stage, B 2000, seed 0, cluster log_name,
sensitivity nuplan_drive, >= 8 clusters). The sealed bars and the outcome table are ``r10_rules`` (pure functions).

    python r10_read.py f_inf --inputs navtest_inputs.json.gz --ctrl-s0 A1XC_s0.csv --ctrl-s1 A1XC_s1.csv --ctrl-step N --a1xc-selection SELECTION_A1XC.json --out F_INF_A1XC.json
    python r10_read.py read  --arm r10bev --inputs .. --arm-s0 .. --arm-s1 .. --ctrl-s0 .. --ctrl-s1 .. --arm-step N --ctrl-step N
                             --f-inf-file F_INF_A1XC.json --a1xc-selection SELECTION_A1XC.json --run-dir <pulled run folder> --cap-labels-dir <cap_labels_navtest.shard*> --out-dir OUT
                             --glive-json <gate>/evidence/G-LIVE.json --glive-metrics <gate>/smoke/<ts>/metrics.jsonl
                             [--families-dir D] [--k0pod-json K0_POD.json] [--ko-go-file F [--ko-result J]] [--dry-standin]

ESTIMATOR / QUESTION: paired log-cluster bootstrap (B 2000, seed 0); it answers *another draw of LOGS* only. It is blind to TRAINING variance
(H-ESTIM-SEED-1: a PASS is one training seed; the claim waits for the S3 replicate) and to inference variance (the two seeds are separate rows;
their mean enters LEVER-PASS only as the sealed mean delta). STEP (MM rulings D1+D2, MM_RULINGS_R10READ.md): every arm is read at A1X-C's READ step, the
`chosen_step` of the sealed SELECTION_A1XC.json (status must be OK); F_inf comes from that same read. FINAL_STEP (24,956) is only the run-finished check. TIER: NAVSIM v1.1 PDMS, T1-family, non-reactive open loop, backend B_POD.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import r10_rules as RR  # noqa: E402

A1_READ_REL = os.path.join("..", "..", "2026-12-02-nt-a1-navtest-read", "code")
PINS = {"x2_read.py": "f1ee014dfba9c1b9aec1318c3e39fed8", "nt_decide_rules.py": "b1ee739c85bfebb197bafabc3fdbe7f4"}
TIER = "T1-family, NAVSIM v1.1 PDMS, non-reactive open loop, backend B_POD (RTX A5000 CUDA roll, pod CPU scorer; never closed loop)"
ESTIMATOR = ("paired log-cluster bootstrap, single-stage token mean, B 2000, seed 0, cluster log_name, sensitivity nuplan_drive (SPEC 5 conjunction), "
             "percentile 95 %; answers 'another draw of LOGS' only (not another TRAINING run, not another INFERENCE run)")
KNOWN_TOL = 5e-4
FINAL_STEP = 24956
START_STEP = 12478
# MM ruling D10 (MM_RULINGS_R10READ.md): OPT-IN admission of a PI-STOPPED S2 run for a DIAGNOSTIC read. Off unless this env var is "1" (or --admit-stopped is given).
ADMIT_ENV = "R10_ADMIT_STOPPED"
STOPPED_FILE, STOPPED_ZG_FILE = "STOPPED.json", "zerograd_gate_stopped.json"
SITS = ("a_steady", "b_braking", "c_stopped_queue", "d_cut_in", "e_leaving")

# ---- per-arm encoding of the SEALED arm-specific text. Add an entry only from the arm's sealed card. ---------------------------------------
ARMS = {
    "r10bev": {
        "run": "nt-r10bev-s0", "tag": "rb", "sealed": "PREREG_R10BEV.md (blob f40878bd) + AMENDMENT1 + CLARIFICATION_1 + AMENDMENT2 (sha256 ead37051: w_cal 19.8, clamp 16.5-23.1); sec. 8 S1-S5 override sec. 1-7",
        "expected_moves": ["CAP-4 (DAC up; prediction 1)", "CAP-9 (free space; n 91 in CAP-0, decides nothing below its power)"],
        "claim": "H-R10-BEV-1", "named_next": None, "head_re": None, "batch_parts": None, "telemetry": ["r10_bev_sem_miou"],
        "term_key": "r10_bev_sem", "labelled_key": "r10_bev_n_labelled", "batch_key": "r10_bev_n_windows",
        "dose": {"target": 0.10, "band": [0.05, 0.15], "bounds": [16.5, 23.1], "every": 500, "row_key": "dcb_share_read", "w_key": "dcb_w_eff"},
        "prediction_1": "DAC rises: R10-BEV DAC minus A1X-C DAC has paired CI-lo > 0 at both inference seeds (sec. 2, HYPOTHESIS)",
        "prediction_2": "the bev_wp knockout cost rises (X3 instrument); needs its own PI go (S4); NOT TESTED without it",
    },
    # R10-SCR, encoded from the SEALED card only: PREREG_R10SCR.md (sha256 feb3359a...d9be, MEASURED against PREREG_R10SCR.sha256.txt 2026-12-07; sec. 8 S1-S5 override
    # sec. 1-7, S5: "Nothing in sec. 2 or sec. 3 is changed"). Card line numbers are for that file. NO dose controller: no DOSE-MEAN, no INVALID-DOSE (dose = None).
    "r10scr": {
        "run": "nt-r10scr-s0", "tag": "rs", "sealed": "PREREG_R10SCR.md (sha256 feb3359a, sec. 8 S1-S5 override sec. 1-7)",
        "sealed_sha256": "feb3359a304dad8414bbd92eb493afae25322efd411395b4a4b160c97d18d9be", "claim": "H-R10-SCR-1",
        # card :25 "CAP-7 (fan content) and CAP-8 (selected-trajectory quality ...) are the capabilities this lever is expected to move"
        "expected_moves": ["CAP-7 (fan content; UNAVAILABLE on navtest, card :25 / CAP-0)", "CAP-8 (selected-trajectory quality: all_tokens slice PDMS and sub-scores)"],
        # card :35 FAIL-BUILD: `r10_n_labelled` < the batch on any logged row | any head group at exactly 0.0 gradient | the labeller failure guard trips.
        # Trainer source (read 2026-12-07 from the export of 4e09d62d): `r10_n_labelled` is logged at stack/tanitad/refs/refcv10_scorer.py:215 together with
        # `r10_n_failed` and `r10_n_no_parts`; NO batch-size key is logged (`n_sets` is never exported). Each set of a micro-batch is exactly one of failed / no_parts /
        # labelled (stack/tanitad/refs/refcv10_labeller.py:222, 231, 239), so batch = labelled + failed + no_parts. -> MM question Q1 in HANDOFF.md.
        "labelled_key": "r10_n_labelled", "batch_key": None, "batch_parts": ["r10_n_failed", "r10_n_no_parts"],
        # card :35 names no loss-term check; the trainer's launch-gate check on `r10_scorer` (launch_gate.py:5728) is not a card FAIL-BUILD reason -> not applied here.
        "term_key": None,
        # the heads live at `core.decoder.r10_scr.*` (stack/tanitad/refs/refcv10_scorer.py:153 `dec.r10_scr = PdmTermHeads`); card :35 "any head group at exactly 0.0 gradient"
        "head_re": "r10_scr",
        "dose": None,
        "named_next": "R10SCR",
        # card :46-:52: no numeric registered prediction exists for R10-SCR (BEV's DAC / knockout predictions are NOT copied). Card :54 states selection-by-heads changes the
        # pick, not the fan; card :60 names the first-read pick-quality row `r10_pick_pdms` vs `r10_oracle_pdms` (refcv10_scorer.py:116) as an in-run check (telemetry only).
        "prediction_1": None, "prediction_2": None,
        "telemetry": ["r10_pick_pdms", "r10_oracle_pdms", "r10_mean_pdms"],
    },
    # R10-WPS, encoded from the SEALED card + amendments only (2026-12-06-r10wps-prereg): PREREG_R10WPS.md (sha256 e990feaf...821c = git blob 457f2070, the blob pinned in
    # launch_gate._R10W_PREREG_BLOB; sec. 8 S1-S5 override sec. 1-7), AMENDMENT1 (sha256 d85583cd..., dose bound -> w_cal 93.4, A3 next arm) and AMENDMENT2 (sha256 c303f9a9...,
    # SEALED 2026-12-08: launch with the P4 controller ON). Card line numbers are for PREREG_R10WPS.md; "A2" = Amendment 2. The MM D1-D6 rulings apply (r10_read docstring).
    "r10wps": {
        "run": "nt-r10wps-s0", "tag": "rw", "sealed": "PREREG_R10WPS.md (sha256 e990feaf, git blob 457f2070, sec. 8 S1-S5 override sec. 1-7) + AMENDMENT1 (d85583cd) + AMENDMENT2 (c303f9a9)",
        "sealed_sha256": "e990feaf557b13442d6bb64c5c102e3048dd48047fc0110e6baab43f2687821c", "sealed_git_blob": "457f20701327c699ec3dbebd6a5942ef328c156f",
        "sealed_amendments_sha256": {"PREREG_R10WPS_AMENDMENT1.md": "d85583cdae9d88e9a1db9edfa8acfe2425b5bdf52b9970e6325b9f0737fe33e4",
                                     "PREREG_R10WPS_AMENDMENT2.md": "c303f9a94dd93d8ab564b65378a52d16ac47d0ddd9bfe874c68d9bdb4279279e"},
        "claim": "H-R10-WPS-1",     # card :43 outcome PASS row "The claim (H-R10-WPS-1) waits for a seed-1 replicate"
        # card sec. 2 "The capabilities this lever is expected to move, named in advance" items 1-3 and the CAP-1 / CAP-3 line
        "expected_moves": ["CAP-4 stay in road (DAC) first: expected sign DAC up (card sec. 2 item 1)", "NC and TTC second, through the occupied label: expected sign up, weaker (item 2)",
                           "CAP-9 free space (n 91 in CAP-0; decides nothing below its power; item 3)", "CAP-1 keeping lane and CAP-3 turn DAC: reported and guarded (sec. 2)"],
        # card sec. 3 FAIL-BUILD: `r10_wps_n_labelled` != `r10_wps_n_windows` on any logged row (read on the G-LIVE smoke rows, MM D6) | `r10_wps_n_wp` = 0 over the smoke |
        # a head tensor, `value_proj` or the BEV branch at exactly 0.0 gradient | `r10_wps` absent / non-finite.
        "labelled_key": "r10_wps_n_labelled", "batch_key": "r10_wps_n_windows", "batch_parts": None, "labelled_ne": True,
        "nonzero_key": "r10_wps_n_wp", "term_key": "r10_wps", "term_on_glive": True,
        # zero-gradient names (the run's zerograd record): the heads live at `_perception.r10_wps.<layer>.*` (refcv10_wps.py KEY_PREFIX), the projection at
        # `core.decoder.layers.<i>.bev_wp.value_proj.*` (test_r10_wps.py:335) and the BEV branch at `_perception.bev_pool.*` (test_r10_wps.py:336).
        "head_re": r"(_perception\.r10_wps\.|bev_wp\.value_proj|_perception\.bev_pool\.)",
        # A2 :A2 / refcv10_dose.py:172-178 (prefix `dose_`): share, weight after the firing, weight before, clamp flag. NOT R10-BEV's `dcb_*` rows.
        # target 0.10 (band centre), band [0.05, 0.15] (A2 "What does not move"), `every 500`, window = after the first 2 firings, bounds [W_LO 0.01, 109.0] (A2 A1: --r10-dose-w-hi 109.0).
        "dose": {"target": 0.10, "band": [0.05, 0.15], "bounds": [0.01, 109.0], "every": 500, "row_key": "dose_r10_wps_share", "w_key": "dose_r10_wps_w",
                 "w_before_key": "dose_r10_wps_w_before", "clamp_key": "dose_r10_wps_clamped"},
        "named_next": "R10WPS",
        # card sec. 2 "Two predictions registered before any data (HYPOTHESIS)" (kept by S1) + S4 mechanism read
        "prediction_1": "DAC rises: R10-WPS navtest DAC minus A1X-C's has paired CI-lo > 0 at BOTH inference seeds (sec. 2 prediction 1, HYPOTHESIS; part of the read, not a gate beyond LEVER-PASS's guard)",
        "prediction_2": None,
        "prediction_2_val_auroc": "the val `r10_wps_drv_auroc` >= 0.90 on the FINAL fan (last decoder layer's candidates after the sampler), a perception read, NOT part of LEVER-PASS (sec. 2 prediction 2)",
        "mechanism_read": "S4: re-run the landed E-P3 probe (2026-12-04-refcv10-plan/ep23/code/, same tokens, probe, seed) on R10-WPS's and A1X-C's final trunks; prediction: drivable AUROC delta has paired CI-lo > 0; never part of LEVER-PASS; ~0.5 GPU-h",
        # card sec. 2: "In-run, the head's `r10_wps_*` rows are LOG telemetry, never a bar"; the two rows the card names
        "telemetry": ["r10_wps_drv_auroc", "r10_wps_inside_frac"],
    },
}

# ---- S3 (R10S3-READKIT, opt-in): the two S3 arm entries live in r10_s3.ARMS, NOT in ARMS above (ARMS stays the S2 table) -------------------------------------------
import r10_s3 as S3  # noqa: E402


class R10Refusal(RuntimeError):
    pass


def _md5_lf(path: str) -> str:
    return hashlib.md5(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_selection(path: str) -> dict:
    """MM ruling D1+D2: A1X-C's sealed navtrain-sample EMA selection. Keys used: `chosen_step` (int) and `status` (must be "OK"). Anything else is refused."""
    if not path or not os.path.exists(path):
        raise R10Refusal(f"--a1xc-selection {path!r}: the sealed SELECTION_A1XC.json is required (MM ruling D1/D2): refused")
    try:
        j = json.load(open(path, encoding="utf-8"))
    except ValueError as e:
        raise R10Refusal(f"{path}: not valid JSON ({e})")
    if not isinstance(j, dict) or j.get("status") != "OK":
        raise R10Refusal(f"{path}: selection status {j.get('status') if isinstance(j, dict) else None!r} != 'OK': A1X-C's read step is not established; refused")
    cs = j.get("chosen_step")
    if isinstance(cs, bool) or not isinstance(cs, int):
        raise R10Refusal(f"{path}: `chosen_step` missing or not an int ({cs!r}); refused")
    return {"file": path, "sha256": _sha256(path), "chosen_step": cs, "status": "OK"}


def load_a1_read(code_dir: str = "", bars8_path: str = "", ci_path: str = ""):
    """Import A1's pinned reader. Refuses on any other bytes (the estimator is exactly A1's)."""
    d = os.path.abspath(code_dir or os.environ.get("A1READ_CODE", "") or os.path.join(HERE, A1_READ_REL))
    for f, want in PINS.items():
        p = os.path.join(d, f)
        if not os.path.exists(p):
            raise R10Refusal(f"A1's instrument not found: {p} (pass --a1read-code or set A1READ_CODE)")
        got = _md5_lf(p)
        if got != want:
            raise R10Refusal(f"{p}: md5 {got} != pinned {want}: this is not the estimator A1 was read with; refused")
    if d not in sys.path:
        sys.path.insert(0, d)
    import x2_read as X  # noqa: E402
    B = X.load_bars8(bars8_path or os.environ.get("NAVSIM_BARS8_PATH", ""), ci_path or os.environ.get("NAVSIM_CI_PATH", ""))
    return X, B


# ---------------------------------------------------------------------------------------------------------------- paired records
def _pair(B, a_df, b_df, toks, clusters, cfg, col="PDMS") -> dict:
    """a - b on the IDENTICAL tokens (paired, same resampled logs). Never raises on a cannot-rule slice: returns status."""
    try:
        rec = B.pair_record(a_df, b_df, toks, clusters, cfg, col)
    except (ValueError, KeyError) as e:   # noqa: BLE001
        return {"status": "CANNOT-RULE", "reason": str(e)[:200], "n": len(toks)}
    iv = rec["interval"]
    if iv.get("status") != "OK":
        return {"status": "CANNOT-RULE", "reason": iv.get("reason"), "n": rec["n"], "n_clusters": iv.get("n_clusters")}
    dr = iv["drive_level"]
    return {"status": "OK", "delta_x100": rec["delta_x100"], "wins": rec["wins"], "ties": rec["ties"], "losses": rec["losses"], "n": rec["n"],
            "log": {"lo": iv["lo"], "hi": iv["hi"], "n_clusters": iv["n_clusters"]},
            "drive": ({"status": "OK", "lo": dr["lo"], "hi": dr["hi"], "n_clusters": dr["n_clusters"]} if dr.get("status") == "OK"
                      else {"status": dr.get("status", "CANNOT-RULE"), "reason": dr.get("reason")})}


def _width(p):
    return (p["log"]["hi"] - p["log"]["lo"]) if p.get("status") == "OK" else float("nan")


# ---------------------------------------------------------------------------------------------------------------- CAP slices
def load_cap_labels(d: str) -> dict:
    paths = sorted(glob.glob(os.path.join(d, "cap_labels_navtest.shard*.jsonl*")))
    if not paths:
        raise R10Refusal(f"no cap_labels_navtest.shard*.jsonl[.gz] in {d} (the CAP GUARD needs the slice labels; they are arm-independent: CAP-0's labels)")
    recs = {}
    for p in paths:
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                if "error" not in r:
                    recs[r["token"]] = r
    return recs


def cap_slices(recs: dict, toks: list) -> dict:
    """{slice: (capability, bool mask over toks)} -- the SAME definitions as CAP-0 (`cap_scorecard._slices` + the left/right splits)."""
    miss = [t for t in toks if t not in recs]
    if miss:
        raise R10Refusal(f"{len(miss)} navtest tokens without a CAP label record (e.g. {miss[:2]})")
    R = [recs[t] for t in toks]
    c2 = np.array([r["lab"]["cap2_dir"] for r in R], int)
    c3 = np.array([r["lab"]["cap3"] for r in R], int)
    st = np.array([r["lab"]["cap6_state"] for r in R], object)
    sit = np.array([r["cap5"]["situation"]["cap5_situation"] for r in R], object)
    s = {"all_tokens": ("CAP-4 / CAP-8 (selected plan, all tokens)", np.ones(len(toks), bool)),
         "cap1": ("CAP-1 keeping lane", np.array([r["lab"]["cap1"] for r in R], bool)),
         "cap2_any": ("CAP-2 lane change", c2 != 0), "cap2_left": ("CAP-2 lane change", c2 == 1), "cap2_right": ("CAP-2 lane change", c2 == -1),
         "cap3_turn": ("CAP-3 turning", np.abs(c3) == 1), "cap3_turn_left": ("CAP-3 turning", c3 == 1), "cap3_turn_right": ("CAP-3 turning", c3 == -1),
         "cap3_straight_through": ("CAP-3 turning (control slice)", c3 == 2),
         "cap6_red": ("CAP-6 traffic lights", st == "red"), "cap6_not_red": ("CAP-6 traffic lights", st == "not_red"),
         "cap9": ("CAP-9 free space", np.array([r["lab"]["cap9"] for r in R], bool))}
    for x in SITS:
        s["cap5_" + x] = ("CAP-5 reacting on the lead vehicle", sit == x)
    return s


def cap_block(B, arm, ctrl, toks, cl, cfg, slices, sub_scores=True) -> dict:
    rows = {}
    clarr = np.asarray(cl)
    for name, (cap, m) in slices.items():
        idx = np.flatnonzero(m)
        tk = [toks[i] for i in idx]
        cs = [cl[i] for i in idx]
        r = {"capability": cap, "n": int(len(idx)), "n_logs": int(len(set(clarr[idx].tolist()))), "pdms": {}, "sub_scores_beside": {}}
        if len(idx):
            for s in RR.SEEDS:
                r["pdms"][s] = _pair(B, arm[s], ctrl[s], tk, cs, cfg, "PDMS")
                if sub_scores and len(idx) >= RR.MIN_N_SLICE:
                    r["sub_scores_beside"][s] = {c: _pair(B, arm[s], ctrl[s], tk, cs, cfg, c) for c in RR.GUARD_METRICS}
        else:
            r["pdms"] = {s: {"status": "CANNOT-RULE", "reason": "empty slice", "n": 0} for s in RR.SEEDS}
        rows[name] = r
    return rows


# ---------------------------------------------------------------------------------------------------------------- run records
def read_metrics(path: str) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    rows.append(json.loads(ln))
                except ValueError:
                    raise R10Refusal(f"{path}: an unparsable metrics row (a truncated copy reads like a complete one; refused)")
    return rows


def load_glive(glive_json: str, glive_metrics: str, cfg_arm: dict) -> dict:
    """MM ruling D6: the run's OWN G-LIVE reading = the launch gate that minted this run's PASS token. Keys of the real G-LIVE.json (MEASURED on the R10-BEV gate
    gate_1eaeb36aa73c_nt-r10bev-s0): top-level `check` == "G-LIVE", `status` == "PASS", `binding.commit` (40 hex), and `details.run_dir` = the smoke run dir the check
    cites (`<OUT_ROOT>/gate_<commit12>_<run>/smoke/<ts>`). Refused (exit 2) unless: the file records a PASS; its gate dir name is `gate_<commit12>_<this arm's run>`;
    the metrics file is `<gate_dir>/smoke/<ts>/metrics.jsonl` with the SAME gate dir and ts as `details.run_dir` (the last three path components; the pulled copy keeps
    that layout) and G-LIVE.json sits in `<gate_dir>/evidence/`; the smoke file has >= 1 row carrying the labelled key."""
    for p in (glive_json, glive_metrics):
        if not p or not os.path.isfile(p):
            raise R10Refusal(f"--glive-json / --glive-metrics: {p!r} is not a file; the run's own G-LIVE reading is required (MM ruling D6): refused")
    try:
        g = json.load(open(glive_json, encoding="utf-8"))
    except ValueError as e:
        raise R10Refusal(f"{glive_json}: not valid JSON ({e})")
    if not isinstance(g, dict) or g.get("check") != "G-LIVE" or g.get("status") != "PASS":
        raise R10Refusal(f"{glive_json}: check={g.get('check') if isinstance(g, dict) else None!r} status={g.get('status') if isinstance(g, dict) else None!r}: not a recorded G-LIVE PASS; refused")
    commit = str((g.get("binding") or {}).get("commit") or "")
    cited = str((g.get("details") or {}).get("run_dir") or "").replace("\\", "/").rstrip("/")
    cp = cited.split("/")
    if len(commit) < 12 or len(cp) < 3 or cp[-2] != "smoke":
        raise R10Refusal(f"{glive_json}: no usable `binding.commit` / `details.run_dir` (smoke dir) ({commit[:12]!r}, {cited!r}); refused")
    gate_dir, ts = cp[-3], cp[-1]
    if gate_dir != f"gate_{commit[:12]}_{cfg_arm['run']}":
        raise R10Refusal(f"{glive_json}: cited gate dir {gate_dir!r} != gate_{commit[:12]}_{cfg_arm['run']}: not this arm's minting gate; refused")
    mp = os.path.abspath(glive_metrics).replace("\\", "/").split("/")
    if os.path.basename(glive_metrics) != "metrics.jsonl" or mp[-4:-1] != [gate_dir, "smoke", ts]:
        raise R10Refusal(f"{glive_metrics}: not <...>/{gate_dir}/smoke/{ts}/metrics.jsonl, the smoke dir {glive_json} cites; refused")
    gp = os.path.abspath(glive_json).replace("\\", "/").split("/")
    if gp[-3:-1] != [gate_dir, "evidence"]:
        raise R10Refusal(f"{glive_json}: not <...>/{gate_dir}/evidence/G-LIVE.json; refused")
    rows = [r for r in read_metrics(glive_metrics) if cfg_arm["labelled_key"] in r]
    if not rows:
        raise R10Refusal(f"{glive_metrics}: no smoke row carries {cfg_arm['labelled_key']!r}; there is no G-LIVE reading of the labelled count; refused")
    return {"rows": rows, "record": {"glive_json": {"file": glive_json, "sha256": _sha256(glive_json)}, "glive_smoke_metrics": {"file": glive_metrics, "sha256": _sha256(glive_metrics)},
                                       "gate_dir": gate_dir, "smoke_ts": ts, "binding_commit": commit, "n_smoke_rows_with_labelled_key": len(rows),
                                       "source_note": "FAIL-BUILD clause 1 is read on these smoke rows (MM ruling D6; sealed card text: 'the run's own G-LIVE reading')"}}


def training_reported(train: list, cfg_arm: dict) -> dict:
    """D6: over the TRAINING rows, REPORTED BESIDE and never deciding: total labelled, total batch, fraction, rows with a shortfall, failed / no_parts totals."""
    lk, parts = cfg_arm["labelled_key"], cfg_arm.get("batch_parts") or []
    fin = RR.finite
    lab = tot = 0.0
    n_short = n_used = 0
    ptot = {k: 0.0 for k in parts}
    for r in train:
        if not fin(r.get(lk)):
            continue
        if parts:
            if not all(fin(r.get(k)) for k in parts):
                continue
            b = float(r[lk]) + sum(float(r[k]) for k in parts)
            for k in parts:
                ptot[k] += float(r[k])
        else:
            if not fin(r.get(cfg_arm["batch_key"])):
                continue
            b = float(r[cfg_arm["batch_key"]])
        n_used += 1
        lab += float(r[lk])
        tot += b
        n_short += 1 if float(r[lk]) < b else 0
    return {"rows_used": n_used, "rows_training": len(train), "total_labelled": lab, "total_batch": tot, "labelled_fraction": (lab / tot) if tot else None,
            "rows_with_shortfall": n_short, **({"totals_" + k: v for k, v in ptot.items()} if parts else {}),
            "note": "reported beside, never decides (MM ruling D6); the training-time protection is the labeller failure guard (card clause 3), which stops the run"}


def admit_stopped_requested(spec: dict) -> bool:
    """D10: the ONE opt-in. ``--admit-stopped`` (spec key ``admit_stopped``) or the env var ``R10_ADMIT_STOPPED=1``. Anything else = today's behaviour."""
    return bool(spec.get("admit_stopped")) or os.environ.get(ADMIT_ENV) == "1"


def _ema_pin(md5_list: str, step: int) -> tuple:
    """The md5 the kit pins for ``ckpt_ema_<step>.pt``: the line of the kit's own md5 list (``r10_md5_<arm>.txt``, written by dev/mk_r10_md5.sh from the md5-paired
    Thor/pod transfer, the same list pod/pod_r10_nt.sh checks the checkpoint against). Never a constant typed here."""
    if not md5_list or not os.path.isfile(md5_list):
        raise R10Refusal(f"{ADMIT_ENV}: no md5 list ({md5_list!r}): the EMA md5 pin is read from the kit's r10_md5_<arm>.txt (--md5-list); refused")
    want = f"ckpt_ema_{step}.pt"
    hits = []
    for ln in open(md5_list, encoding="utf-8").read().splitlines():
        parts = ln.split()
        if len(parts) >= 2 and parts[-1].replace("\\", "/").rsplit("/", 1)[-1] == want:
            hits.append(parts[0].lower())
    if len(hits) != 1 or not re.fullmatch(r"[0-9a-f]{32}", hits[0]):
        raise R10Refusal(f"{ADMIT_ENV}: {md5_list} carries {len(hits)} line(s) for {want} (need exactly one 32-hex md5); refused")
    return hits[0], _sha256(md5_list)


def stopped_admission(run_dir: str, cfg_arm: dict, adm: dict):
    """MM ruling D10. Returns None when the run is NOT a stopped-run case (the normal path then applies unchanged), the admission record when EVERY condition holds,
    and raises a named R10Refusal otherwise. Called only under the opt-in."""
    sp, st, zsp = (os.path.join(run_dir, n) for n in ("summary.json", STOPPED_FILE, STOPPED_ZG_FILE))
    done = False
    if os.path.exists(sp):
        try:
            done = bool(json.load(open(sp, encoding="utf-8")).get("done"))
        except ValueError as e:
            raise R10Refusal(f"{ADMIT_ENV}: {sp} is not valid JSON ({e}); refused")
    has_stop = os.path.exists(st)
    if done and has_stop:
        raise R10Refusal(f"{ADMIT_ENV}: AMBIGUOUS run: {sp} says done AND {st} exists; a run is finished or stopped, not both; refused")
    if done:
        return None
    if not has_stop:
        raise R10Refusal(f"{ADMIT_ENV}: summary.json is absent or not done and there is no {STOPPED_FILE} in {run_dir}: nothing to admit; refused")
    try:
        stp = json.load(open(st, encoding="utf-8"))
    except ValueError as e:
        raise R10Refusal(f"{ADMIT_ENV}: {st} is not valid JSON ({e}); refused")
    step = int(adm["read_step"])
    if int(adm["selection_step"]) != step:
        raise R10Refusal(f"{ADMIT_ENV}: read step {step} != the A1X-C selection's chosen_step {adm['selection_step']}: a stopped run is read at the A1X-C read step only; refused")
    if not isinstance(stp, dict) or stp.get("stopped") is not True:
        raise R10Refusal(f"{ADMIT_ENV}: {st} does not say stopped: true; refused")
    if stp.get("arm") not in (cfg_arm["run"], adm["arm"]):
        raise R10Refusal(f"{ADMIT_ENV}: {st} arm {stp.get('arm')!r} is not the arm read ({cfg_arm['run']!r}); refused")
    lls = stp.get("last_logged_step")
    if isinstance(lls, bool) or not isinstance(lls, int) or lls < step:
        raise R10Refusal(f"{ADMIT_ENV}: {st} last_logged_step {lls!r} < the read step {step}: the run never reached the step to read; refused")
    reason = stp.get("reason")
    if not isinstance(reason, str) or not reason.startswith("PI ruling"):
        raise R10Refusal(f"{ADMIT_ENV}: {st} reason does not start 'PI ruling' ({str(reason)[:60]!r}): only a PI-stopped run is admitted; refused")
    pin, pin_sha = _ema_pin(adm.get("md5_list", ""), step)
    got_md5 = str((stp.get("md5") or {}).get(f"ckpt_ema_{step}.pt", "")).lower()
    if got_md5 != pin: raise R10Refusal(f"{ADMIT_ENV}: {st} md5 of ckpt_ema_{step}.pt {got_md5!r} != the kit's pinned {pin}; refused")  # noqa: E701
    if not os.path.exists(zsp):
        raise R10Refusal(f"{ADMIT_ENV}: {zsp} missing: the stopped run's zero-grad record; refused")
    zg = json.load(open(zsp, encoding="utf-8"))
    if zg.get("verdict") != "PASS": raise R10Refusal(f"{ADMIT_ENV}: {zsp} verdict {zg.get('verdict')!r} != 'PASS'; refused")  # noqa: E701
    return {"reason": reason, "stopped_utc": stp.get("stopped_utc"), "last_logged_step": lls, "ema_file": f"ckpt_ema_{step}.pt", "ema_md5": got_md5,
            "md5_pin_source": {"file": adm["md5_list"], "sha256": pin_sha}, "stopped_json": st, "zerograd_json": zsp, "zg": zg}


def run_record(run_dir: str, cfg_arm: dict, glive: dict, admit: dict = None) -> dict:
    mp, sp, zp = (os.path.join(run_dir, n) for n in ("metrics.jsonl", "summary.json", "zerograd_gate.json"))
    adm = stopped_admission(run_dir, cfg_arm, admit) if admit else None      # D10: only under the opt-in; None = the normal (finished-run) path
    if adm is None:
        for p in (mp, sp, zp):
            if not os.path.exists(p):
                raise R10Refusal(f"run record missing: {p}")
        summ = json.load(open(sp, encoding="utf-8"))
        if not summ.get("done") or int(summ.get("final_step", -1)) != FINAL_STEP:
            raise R10Refusal(f"{sp}: done={summ.get('done')} final_step={summ.get('final_step')}: the run is not finished at {FINAL_STEP}; no read verdict")
        zg = json.load(open(zp, encoding="utf-8"))
    else:      # a PI-stopped run: STOPPED.json + zerograd_gate_stopped.json stand in for the done summary and the supervisor's zerograd_gate.json; nothing else is bypassed
        if not os.path.exists(mp):
            raise R10Refusal(f"run record missing: {mp}")
        summ, zg, sp, zp = {}, adm["zg"], adm["stopped_json"], adm["zerograd_json"]
    names = []
    for o in zg.get("offenders", []) or []:
        names += [str(n) for n in (o.get("names") or [])] if isinstance(o, dict) else [str(o)]
    zs = summ.get("zerograd_gate") or {}
    names += [str(n) for n in (zs.get("untrained") or [])]
    rows = read_metrics(mp)
    train = [r for r in rows if isinstance(r.get("step"), (int, float)) and r["step"] > START_STEP and "loss" in r]
    head_re = re.compile(cfg_arm["head_re"]) if cfg_arm.get("head_re") else RR._HEAD_RE
    fb = RR.fail_build(glive["rows"], names, cfg_arm["batch_key"], cfg_arm["labelled_key"], cfg_arm["term_key"], head_re, cfg_arm.get("batch_parts"), train_rows=train,
                       labelled_ne=bool(cfg_arm.get("labelled_ne")), nonzero_key=cfg_arm.get("nonzero_key"), term_on_rows=bool(cfg_arm.get("term_on_glive")))
    fb["glive"] = glive["record"]
    d = cfg_arm["dose"]
    if d is None:      # R10-SCR: no dose controller, so no DOSE-MEAN reading and no INVALID-DOSE outcome can exist
        dose = {"status": "NOT APPLICABLE", "invalid_dose": False, "reason": "this arm has no dose controller (sealed card): INVALID-DOSE is not an outcome of this arm"}
    else:
        ck = d.get("clamp_key", "dcb_clamped")      # per-arm clamp-flag key; the default is R10-BEV's old hard-coded key, so R10-BEV behaves exactly as before
        fire = [{"step": r["step"], "dcb_share_read": r[d["row_key"]], "dcb_w_eff": r.get(d["w_key"]), "dcb_clamped": r.get(ck)}
                for r in rows if d["row_key"] in r and isinstance(r.get("step"), (int, float))]
        dose = RR.dose_check(fire, bounds=tuple(d["bounds"]))
        if "clamp_key" in d:      # only an arm that names its clamp key gets the block (keeps R10-BEV's verdict bytes unchanged)
            dose["clamp_flag"] = {"key": ck, "n_firings_with_key": sum(1 for r in fire if RR.finite(r.get("dcb_clamped"))),
                                  "n_firings_flagged_clamped": sum(1 for r in fire if RR.finite(r.get("dcb_clamped")) and r["dcb_clamped"] > 0),
                                  "note": "the controller's own clamp flag, reported beside; the clamp-edge count above (bounds) is what the end-state rule reads"}
    tele = {}
    for k in cfg_arm["telemetry"]:
        v = [r.get(k) for r in train if RR.finite(r.get(k))]
        tele[f"{k}_last"], tele[f"{k}_n"] = (v[-1] if v else None), len(v)
    rec = {"summary_done": adm is None, "final_step": summ["final_step"] if adm is None else None, "zerograd_status": zs.get("status", zg.get("verdict")), "zerograd_n_untrained": zs.get("n_untrained"),
           "zerograd_names_checked": len(names), "fail_build": fb, "dose": dose, "metrics_rows": len(rows), "training_rows_after_resume": len(train),
           "telemetry_beside_never_a_bar": tele, "training_rows_labelled_reported_never_decides": training_reported(train, cfg_arm), "glive_files_sha256": glive["record"],
           "files": {os.path.basename(p): _sha256(p) for p in (mp, sp, zp)}}
    if adm is not None:
        rec["run_state"] = "STOPPED_BY_PI"
        rec["stopped"] = {k: v for k, v in adm.items() if k not in ("zg", "stopped_json", "zerograd_json")}
        rec["stopped"]["last_metrics_step"] = max([r["step"] for r in rows if isinstance(r.get("step"), (int, float))] or [None])
    return rec


def stamp_stopped(res: dict, run: dict) -> None:
    """MM ruling D10: a PI-stopped run's read is a DIAGNOSTIC, never a lever verdict (no-op for a finished run: its verdict bytes are unchanged)."""
    if run.get("run_state") != "STOPPED_BY_PI":
        return
    res["run_state"], res["diagnostic_only"], res["stopped_reason"] = "STOPPED_BY_PI", True, run["stopped"]["reason"]
    res["presentable"] = False
    res["diagnostic_note"] = ("MM ruling D10: the run was stopped by the PI at logged step " + str(run["stopped"]["last_logged_step"]) + "; the outcome above is a DIAGNOSTIC read of the EMA at the read step "
                              "(is a fixed-dose rerun worth a Thor slot?). It is NOT a lever verdict and is not presentable as one.")


# ---------------------------------------------------------------------------------------------------------------- families
FAMS = ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC")
SEED_ARM = {"s0": "R8_LEGAL", "s1": "R8_LEGAL_s1"}


def families_block(fdir: str, arm_name: str) -> dict:
    """Summarise paired_families_navsim.py outputs (arm minus A1X-C, per inference seed). A family that cannot be computed carries its reason and n."""
    out = {"complete": False, "estimator": "paired log-cluster bootstrap via refav1_arm._paired_families (B 2000, seed 0); NavSim tier T1", "per_seed": {}}
    if not fdir or not os.path.isdir(fdir):
        out["reason"] = "families dir not supplied: run `dev/r10_pull_read.sh <arm> families` (paired_families_navsim.py) and re-read"
        out["families"] = {f: {"status": "NOT COMPUTED", "reason": out["reason"], "n": None} for f in FAMS}
        return out
    ok = True
    for s in RR.SEEDS:
        p = os.path.join(fdir, f"families_{arm_name.upper()}_minus_A1XC_{SEED_ARM[s]}.json")
        if not os.path.exists(p):
            out["per_seed"][s] = {"status": "NOT COMPUTED", "reason": f"missing {os.path.basename(p)}"}
            ok = False
            continue
        j = json.load(open(p, encoding="utf-8"))
        st = j.get("status")
        ok = ok and st == "OK"
        fam = (j.get("paired") or {}).get("families") or {}
        out["per_seed"][s] = {"status": st, "n_tokens": j.get("n_tokens"), "n_log_clusters": j.get("n_log_clusters"), "controls": j.get("controls"),
                              "paired": {k.upper(): v for k, v in fam.items()}, "unavailable": j.get("unavailable") or {}, "direction": j.get("direction")}
    out["complete"] = bool(ok)
    out["families"] = {}
    for f in FAMS:
        have = {s: v for s, v in out["per_seed"].items() if v.get("status") == "OK"}
        if f == "STRATEGIC":
            u = next((v["unavailable"].get("strategic") for v in have.values() if v.get("unavailable")), None)
            out["families"][f] = u or {"status": "NOT COMPUTED", "reason": "no families file", "n": None}
        else:
            out["families"][f] = {s: v["paired"].get(f, "NOT COMPUTED") for s, v in have.items()} or {"status": "NOT COMPUTED", "reason": "no families file"}
            if f == "LONGITUDINAL":
                out["families"][f]["distance_keeping"] = next((v["unavailable"].get("longitudinal.distance_keeping") for v in have.values() if v.get("unavailable")),
                                                              {"status": "NOT COMPUTED"})
    return out


# ---------------------------------------------------------------------------------------------------------------- f_inf
def make_f_inf(inputs, c0, c1, ctrl_step, a1read="", bars8="", ci="", require_counts=True, selection_path="") -> dict:
    sel = load_selection(selection_path)
    if int(ctrl_step) != sel["chosen_step"]:
        raise R10Refusal(f"--ctrl-step {ctrl_step} != the selection's chosen_step {sel['chosen_step']}: F_inf is measured on A1X-C's READ step only (MM D1/D2); refused")
    X, B = load_a1_read(a1read, bars8, ci)
    ti = B.load_inputs(inputs)
    toks = sorted(ti.index)
    guards = {}
    d0 = X.read_arm(B, c0, "ctrl_s0", set(toks), require_counts=require_counts, guards=guards)
    d1 = X.read_arm(B, c1, "ctrl_s1", set(toks), require_counts=require_counts, guards=guards)
    p0, p1 = (round(100.0 * float(d.loc[toks]["PDMS"].mean()), 4) for d in (d0, d1))
    return {"id": "F_INF_A1XC", "F_inf": round(RR.f_inf(p0, p1), 4), "p_s0": p0, "p_s1": p1, "ctrl_step": int(ctrl_step), "a1xc_selection": {"sha256": sel["sha256"], "chosen_step": sel["chosen_step"]}, "n_tokens": len(toks),
            "definition": "|mean PDMS(seed 0) - mean PDMS(seed 1)| of A1X-C over the 12,146 navtest tokens, PDMS points x100 (PREREG_R10SCR sec. 8 S1)",
            "evidence": "MEASURED from A1X-C's own read; never recomputed from R10 data", "csv_sha256": {"s0": _sha256(c0), "s1": _sha256(c1)}, "count_guards": guards}


# ---------------------------------------------------------------------------------------------------------------- the read
def read(spec: dict) -> dict:
    arm_name = spec["arm"]
    carm = ARMS.get(arm_name) or S3.ARMS.get(arm_name)
    if carm is None:
        raise R10Refusal(f"arm {arm_name!r}: its sealed fail-build / dose rules are not encoded in r10_read.ARMS (R10-BEV, R10-SCR and R10-WPS only); add them from the arm's sealed card first")
    admit = admit_stopped_requested(spec)
    if admit and carm.get("s3"):
        raise R10Refusal(f"{ADMIT_ENV} / --admit-stopped is an S2-arm option (MM ruling D10); arm {arm_name!r} is an S3 arm: refused")
    if carm.get("s3"):      # S3 arms only: the run name carries the training seed (r10_s3.resolve_arm); S2 arms never take one
        carm = S3.resolve_arm(carm, spec.get("train_seed"))
    elif spec.get("train_seed") is not None:
        raise R10Refusal(f"--train-seed is an S3 option; arm {arm_name!r} is an S2 arm (its run is nt-{arm_name}-s0)")
    sel = load_selection(spec.get("a1xc_selection", ""))
    if int(spec["arm_step"]) != int(spec["ctrl_step"]):
        raise R10Refusal(f"arm step {spec['arm_step']} != control step {spec['ctrl_step']}: the control is A1X-C's matched snapshot (same state, same steps); refused (MM decision D1/D2)")
    X, B = load_a1_read(spec.get("a1read_code", ""), spec.get("bars8_path", ""), spec.get("ci_path", ""))
    cfg = {**B.DEFAULT_CFG}
    if cfg["n_boot"] != 2000 or cfg["seed"] != 0:
        raise R10Refusal(f"bootstrap config {cfg['n_boot']}/{cfg['seed']} is not the sealed B 2000, seed 0")
    ti = B.load_inputs(spec["inputs"])
    toks = sorted(ti.index)
    exp_n = spec.get("expect_n", 12146)
    if exp_n and len(toks) != exp_n:
        raise R10Refusal(f"inputs carry {len(toks)} tokens, expected {exp_n}")
    cl = [str(c) for c in ti.loc[toks]["log"]]
    if len(set(cl)) < 8:
        raise R10Refusal("fewer than 8 log clusters: the log-cluster bootstrap cannot rule")
    expect, guards, req = set(toks), {}, spec.get("require_counts", True)
    ARM = {s: X.read_arm(B, spec["arm_csv"][s], f"{arm_name}_{s}", expect, require_counts=req, guards=guards) for s in RR.SEEDS}
    CTRL = {s: X.read_arm(B, spec["ctrl_csv"][s], f"a1xc_{s}", expect, require_counts=req, guards=guards) for s in RR.SEEDS}
    P = lambda df: round(100.0 * float(df.loc[toks]["PDMS"].mean()), 4)   # noqa: E731
    P_arm, P_ctrl = {s: P(ARM[s]) for s in RR.SEEDS}, {s: P(CTRL[s]) for s in RR.SEEDS}

    # F_inf: an INPUT, measured from A1X-C's own read
    fi = json.load(open(spec["f_inf_file"], encoding="utf-8"))
    if fi.get("id") != "F_INF_A1XC":
        raise R10Refusal(f"{spec['f_inf_file']} is not an F_INF_A1XC record")
    controls = {}
    controls["F_inf_record_matches_the_control_reads"] = {
        "pass": bool(all(abs(fi[f"p_{s}"] - P_ctrl[s]) <= KNOWN_TOL for s in RR.SEEDS) and abs(fi["F_inf"] - RR.f_inf(P_ctrl["s0"], P_ctrl["s1"])) <= 1e-3),
        "record": {k: fi[k] for k in ("F_inf", "p_s0", "p_s1", "ctrl_step")}, "read_now": P_ctrl}
    controls["F_inf_basis_is_A1XC_read_step"] = {"pass": int(fi["ctrl_step"]) == sel["chosen_step"], "ctrl_step": fi["ctrl_step"], "selection_chosen_step": sel["chosen_step"],
                                                 "selection_sha256": sel["sha256"],
                                                 "note": "MM rulings D1+D2: 'A1X-C's final checkpoint' (sealed S1) = the step A1X-C's sealed selection chose; F_inf is measured on that read"}
    controls["F_inf_basis_step_equals_the_read_step"] = {"pass": int(fi["ctrl_step"]) == int(spec["ctrl_step"])}
    controls["read_step_is_A1XC_read_step"] = {"pass": bool(int(spec["arm_step"]) == int(spec["ctrl_step"]) == sel["chosen_step"]), "arm_step": int(spec["arm_step"]),
                                                "ctrl_step": int(spec["ctrl_step"]), "selection_chosen_step": sel["chosen_step"],
                                                "note": "MM ruling D1+D2: arm step == control step == the selection's chosen step"}
    # K6-style: a control paired with itself reads exactly 0.0 [0, 0]; a shuffled (wrong-token) pairing widens the interval
    selfp = _pair(B, CTRL["s0"], CTRL["s0"], toks, cl, cfg)
    controls["K6_self_pair_zero"] = {"pass": bool(selfp.get("status") == "OK" and selfp["delta_x100"] == 0.0 and selfp["log"]["lo"] == 0.0 and selfp["log"]["hi"] == 0.0),
                                     "read": selfp}
    shuf = CTRL["s0"].copy()
    shuf.index = list(reversed(list(shuf.index)))
    true_p, shuf_p = _pair(B, ARM["s0"], CTRL["s0"], toks, cl, cfg), _pair(B, ARM["s0"], shuf, toks, cl, cfg)
    controls["K6_shuffled_pairing_widens"] = {"pass": bool(_width(shuf_p) > _width(true_p)), "width_true": _width(true_p), "width_shuffled": _width(shuf_p)}
    controls["identical_tokens_all_arms"] = {"pass": True, "n": len(toks), "note": "read_arm refused any token-set difference"}
    bad = {k: v["status"] for k, v in guards.items() if v["status"] != "PASS"}
    controls["scorer_count_guards"] = {"pass": not bad, "n_guards": len(guards), "bad": bad}
    if spec.get("k0pod_json"):
        k0 = json.load(open(spec["k0pod_json"], encoding="utf-8"))
        controls["K0_POD_identity_record"] = {"pass": bool(all(v.get("within_band") for v in k0["seeds"].values())), "band": k0.get("band"),
                                              "note": "backend identity, MEASURED 2026-12-03; reused, not re-run"}
    else:
        controls["K0_POD_identity_record"] = {"pass": None, "note": "NOT CHECKED: --k0pod-json not supplied (the record is results/k0pod/K0_POD.json of A1's read)"}

    # bars
    pairs = {s: _pair(B, ARM[s], CTRL[s], toks, cl, cfg, "PDMS") for s in RR.SEEDS}
    if any(p.get("status") != "OK" for p in pairs.values()):
        raise R10Refusal(f"the all-token paired PDMS interval is unavailable: {pairs}")
    deltas = {s: pairs[s]["delta_x100"] for s in RR.SEEDS}
    lp = RR.lever_pass(deltas, pairs, fi["F_inf"])
    by_metric = {m: {s: _pair(B, ARM[s], CTRL[s], toks, cl, cfg, m) for s in RR.SEEDS} for m in RR.GUARD_METRICS}
    if any(r.get("status") != "OK" for m in by_metric.values() for r in m.values()):
        raise R10Refusal("a guard-metric paired interval is unavailable on all tokens")
    mg = RR.metric_guard(by_metric)
    recs = load_cap_labels(spec["cap_labels_dir"])
    slices = cap_slices(recs, toks)
    capr = cap_block(B, ARM, CTRL, toks, cl, cfg, slices, spec.get("sub_scores", True))
    cg = RR.cap_guard(capr)
    cg["capabilities_unavailable_on_navtest"] = {"CAP-7": "trajectory-fan content: UNAVAILABLE on navtest (CAP-0 reports it on the navtrain sample only); work item, not a pass"}
    cg["expected_to_move_named_in_advance"] = carm["expected_moves"]
    cg["metric_scope"] = ("deciding row = slice PDMS paired delta (CI-hi < 0 at log AND drive level at BOTH seeds); the slice's NC/DAC/TTC/EP deltas are reported "
                          "beside and go to the PI list, they do not decide (HANDOFF D4). CAP-specific labeller metrics (lane offset, turn direction, ...) need the pod "
                          "labeller on this arm's plans and are NOT in this read (work item).")

    if carm.get("s3"):      # the S3 tail: beside rows + the --stop-at-step run-finished check; no S2 LEVER-PASS / dose / fail-build outcome (r10_s3.finish_read)
        return S3.finish_read(spec, carm, sel, {"controls": controls, "by_metric": by_metric, "capr": capr, "mg": mg, "cg": cg, "pairs": pairs, "P_arm": P_arm,
                                                "P_ctrl": P_ctrl, "deltas": deltas, "fi": fi})
    glive = load_glive(spec.get("glive_json", ""), spec.get("glive_metrics", ""), carm)
    run = run_record(spec["run_dir"], carm, glive, {"arm": arm_name, "read_step": int(spec["arm_step"]), "selection_step": sel["chosen_step"], "md5_list": spec.get("md5_list", "")} if admit else None)
    fbd, dose = run["fail_build"], run["dose"]
    if carm["dose"] is not None and dose["status"] != "OK":
        raise R10Refusal(f"dose check undecidable: {dose.get('reason')} (the arm's logged firing rows are missing or too few)")

    guard_fails = not (mg["holds"] and cg["holds"])
    oc = RR.outcome(fail_build_=fbd["fail_build"], invalid_dose_=dose["invalid_dose"], guard_fails=guard_fails, lever_pass_=lp["pass"])
    pi_list = []
    for m in RR.GUARD_METRICS:
        for s in RR.SEEDS:
            r = by_metric[m][s]
            if r["log"]["hi"] < 0:
                pi_list.append({"row": f"all tokens {m} {s}", "delta_x100": r["delta_x100"], "ci_log": [r["log"]["lo"], r["log"]["hi"]], "ci_drive": r["drive"], "n": r["n"],
                                "deciding": RR.sep_below(r)})
    for name, r in capr.items():
        for s in RR.SEEDS:
            p = r["pdms"][s]
            if p.get("status") == "OK" and p["log"]["hi"] < 0:
                pi_list.append({"row": f"{name} PDMS {s}", "n": r["n"], "delta_x100": p["delta_x100"], "ci_log": [p["log"]["lo"], p["log"]["hi"]], "ci_drive": p["drive"],
                                "deciding": bool(r["n"] >= RR.MIN_N_SLICE and all(RR.sep_below(r["pdms"][q]) for q in RR.SEEDS))})
            for c, q in (r.get("sub_scores_beside", {}).get(s, {}) or {}).items():
                if q.get("status") == "OK" and q["log"]["hi"] < 0:
                    pi_list.append({"row": f"{name} {c} {s}", "n": r["n"], "delta_x100": q["delta_x100"], "ci_log": [q["log"]["lo"], q["log"]["hi"]], "ci_drive": q["drive"],
                                    "deciding": False, "note": "slice sub-score beside; not a sealed deciding row (HANDOFF D4)"})
    dac = by_metric["DAC"]
    go = spec.get("ko_go_file")
    pred2_auroc = mech = None
    if carm.get("prediction_2_val_auroc"):    # R10-WPS: prediction 2 is a val perception read and S4 adds a mechanism read; neither is computed by this reader (never invented)
        pred2_auroc = {"statement": carm["prediction_2_val_auroc"], "status": "NOT TESTED",
                       "reason": "sec. 2: if the val read of the final fan is not run it is reported NOT TESTED; the training-batch `r10_wps_drv_auroc` is a LOG row and never stands in for it"}
        mech = {"statement": carm["mechanism_read"], "status": "NOT TESTED", "reason": "needs its own pod GPU time; not part of this reader and never part of LEVER-PASS"}
    if carm["prediction_1"] is None:
        pred1 = {"status": "NONE REGISTERED", "reason": "the sealed card registers no numeric prediction for this arm (HANDOFF.md MM question Q2); other arms' predictions are not copied"}
        pred2 = {"status": "NONE REGISTERED", "reason": pred1["reason"]}
    else:
        pred1 = {"statement": carm["prediction_1"], "per_seed": {s: {"delta_x100": dac[s]["delta_x100"], "ci_lo_log": dac[s]["log"]["lo"]} for s in RR.SEEDS},
                 "holds": bool(all(dac[s]["log"]["lo"] > 0 for s in RR.SEEDS)), "role": "registered prediction, not part of LEVER-PASS"}
    if carm["prediction_2"] is None:
        if pred2_auroc:
            pred2 = {"status": "NOT APPLICABLE", "reason": "this arm's sealed prediction 2 is a val AUROC read (see prediction_2_val_drv_auroc), not a knockout; D5's knockout go does not apply"}
    elif not (go and os.path.exists(go)):
        pred2 = {"statement": carm["prediction_2"], "status": "NOT TESTED", "reason": "no knockout go file (S4: the X3-style read of both arms needs its own PI go)"}
    elif not spec.get("ko_result"):
        pred2 = {"statement": carm["prediction_2"], "status": "GO FILE PRESENT, KNOCKOUT READ NOT SUPPLIED", "go_file_sha256": _sha256(go)}
    else:
        kr = json.load(open(spec["ko_result"], encoding="utf-8"))
        pred2 = {"statement": carm["prediction_2"], "status": "READ", "go_file_sha256": _sha256(go), "per_seed": kr, "holds": bool(all(kr[s]["lo"] > 0 for s in RR.SEEDS))}
    nxt = {"R10SCR": RR.NAMED_NEXT_ARM_R10SCR, "R10WPS": RR.NAMED_NEXT_ARM_R10WPS}.get(carm.get("named_next"), RR.NAMED_NEXT_ARM)
    fam = families_block(spec.get("families_dir", ""), arm_name)
    res = {"id": "R10_ARM_VERDICT", "arm": arm_name, "run": carm["run"], "sealed": carm["sealed"], "tier": TIER, "estimator": ESTIMATOR,
           "evidence_class": "MEASURED (artifact paths in `inputs`) for every number; HYPOTHESIS for the two registered predictions",
           "a1xc_selection": {"file": sel["file"], "sha256": sel["sha256"], "chosen_step": sel["chosen_step"], "status": sel["status"]},
           "sealed_sha256": carm.get("sealed_sha256"),
           "inputs": {"arm_csv": spec["arm_csv"], "ctrl_csv": spec["ctrl_csv"], "f_inf_file": spec["f_inf_file"], "run_files_sha256": run["files"],
                      "cap_labels_dir": spec["cap_labels_dir"], "inputs": spec["inputs"]},
           "checkpoint": {"arm_step": int(spec["arm_step"]), "ctrl_step": int(spec["ctrl_step"]), "matched": True},
           "reads_x100": {"arm": P_arm, "a1xc": P_ctrl, "delta": deltas}, "paired_all_tokens": {"PDMS": pairs, **{m: by_metric[m] for m in RR.GUARD_METRICS}},
           "lever_pass": lp, "metric_guard": mg, "cap_guard": cg, "cap_slices": capr, "prediction_1_dac": pred1, "prediction_2_knockout": pred2,
           "run_record": run, "dose": dose, "fail_build": fbd, "outcome": oc, "named_next_arm": nxt[oc],
           "outcome_inputs": {"fail_build": fbd["fail_build"], "invalid_dose": dose["invalid_dose"], "guard_fails": guard_fails, "lever_pass": lp["pass"]},
           "pi_list_every_separated_worse_row": pi_list, "families": fam, "controls": controls,
           "claim_status": f"A PASS is one training seed: the lever CLAIM ({carm['claim']}) waits for the S3 training-seed replicate (H-ESTIM-SEED-1)"}
    if carm.get("sealed_amendments_sha256"):      # only arms with sealed amendments; R10-BEV / R10-SCR verdict bytes are unchanged
        res["sealed_amendments_sha256"] = carm["sealed_amendments_sha256"]
    if pred2_auroc:
        res["prediction_2_val_drv_auroc"], res["mechanism_read_S4"] = pred2_auroc, mech
    if carm.get("named_next") == "R10WPS":      # MM D7: the INVALID-DOSE next arm under the controller launch, from the run's own dose record (None unless INVALID-DOSE)
        res["invalid_dose_next_arm"] = RR.invalid_dose_next_arm_r10wps(dose, target=float(carm["dose"]["target"]))
    failed = [k for k, c in controls.items() if c.get("pass") is False]
    res["failed_controls"] = failed
    res["presentable"] = bool(not failed and fam["complete"] and not spec.get("dry_standin"))
    stamp_stopped(res, run)
    res["status"] = "OK" if not failed else "STOPPED_CONTROL_FAILED"
    if failed:
        res["verdict_withheld_reason"] = "a control did not read its known value: no verdict may be quoted (each control must pass)"
    if not fam["complete"]:
        res["incomplete_reason"] = ("the four-family report is incomplete (CLAUDE.md: an eval reporting PDMS alone is INCOMPLETE); the outcome above is decided by the "
                                    "sealed bars but is not presentable")
    if spec.get("dry_standin"):
        res["WARNING"] = "DRY RUN on STAND-IN data. NOT A RESULT. Never quote."
    return res


def _jd(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def main(argv=None) -> int:
    _av = sys.argv[1:] if argv is None else list(argv)
    if _av[:1] == ["pair_hf"]:      # S3: the H - F pairing of one training-seed pair (r10_s3.pair_hf)
        return S3.main_pair_hf(_av[1:])
    _s3arm = "--arm" in _av and _av[_av.index("--arm") + 1:][:1] != [] and _av[_av.index("--arm") + 1] in S3.ARMS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("f_inf")
    f.add_argument("--inputs", required=True)
    f.add_argument("--ctrl-s0", required=True)
    f.add_argument("--ctrl-s1", required=True)
    f.add_argument("--ctrl-step", required=True, type=int)
    f.add_argument("--a1xc-selection", required=True, help="A1X-C's sealed SELECTION_A1XC.json (chosen_step, status OK); MM ruling D1/D2")
    f.add_argument("--out", required=True)
    r = sp.add_parser("read")
    r.add_argument("--arm", required=True, choices=sorted(ARMS) + sorted(S3.ARMS))
    r.add_argument("--inputs", required=True)
    for k in ("arm-s0", "arm-s1", "ctrl-s0", "ctrl-s1", "f-inf-file", "a1xc-selection", "run-dir", "cap-labels-dir", "out-dir"):
        r.add_argument(f"--{k}", required=True)
    r.add_argument("--arm-step", required=True, type=int)
    r.add_argument("--ctrl-step", required=True, type=int)
    for k in ("glive-json", "glive-metrics"):
        r.add_argument(f"--{k}", required=not _s3arm, help="D6: the minting gate's evidence/G-LIVE.json and smoke/<ts>/metrics.jsonl (FAIL-BUILD clause 1 is read on them; OPTIONAL for an S3 arm)")
    for k in ("families-dir", "k0pod-json", "ko-go-file", "ko-result"):
        r.add_argument(f"--{k}", default="")
    r.add_argument("--dry-standin", action="store_true")
    r.add_argument("--admit-stopped", action="store_true", help=f"MM ruling D10 opt-in (same as env {ADMIT_ENV}=1): admit a PI-STOPPED S2 run (STOPPED.json + zerograd_gate_stopped.json) for a DIAGNOSTIC read")
    r.add_argument("--md5-list", default="", help="D10: the kit's r10_md5_<arm>.txt (dev/mk_r10_md5.sh); the EMA md5 pin STOPPED.json is checked against")
    r.add_argument("--no-sub-scores", action="store_true")
    r.add_argument("--train-seed", type=int, default=None, help="S3 arms only (r10s3h / r10s3f): the training seed N of the run dir nt-r10s3<h|f>-s<N>")
    r.add_argument("--expect-n", type=int, default=12146, help="registered navtest size; other values only for stand-in dry runs")
    for p in (f, r):
        p.add_argument("--a1read-code", default="")
        p.add_argument("--bars8-path", default="")
        p.add_argument("--ci-path", default="")
        p.add_argument("--no-require-counts", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "f_inf":
            res = make_f_inf(a.inputs, a.ctrl_s0, a.ctrl_s1, a.ctrl_step, a.a1read_code, a.bars8_path, a.ci_path, not a.no_require_counts, a.a1xc_selection)
            json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, default=_jd)
            print(json.dumps({k: res[k] for k in ("F_inf", "p_s0", "p_s1", "ctrl_step")}))
            return 0
        spec = {"arm": a.arm, "inputs": a.inputs, "arm_csv": {"s0": a.arm_s0, "s1": a.arm_s1}, "ctrl_csv": {"s0": a.ctrl_s0, "s1": a.ctrl_s1}, "arm_step": a.arm_step,
                "ctrl_step": a.ctrl_step, "f_inf_file": a.f_inf_file, "a1xc_selection": a.a1xc_selection, "run_dir": a.run_dir, "glive_json": a.glive_json, "glive_metrics": a.glive_metrics, "cap_labels_dir": a.cap_labels_dir, "families_dir": a.families_dir,
                "k0pod_json": a.k0pod_json, "ko_go_file": a.ko_go_file, "ko_result": a.ko_result, "dry_standin": a.dry_standin, "sub_scores": not a.no_sub_scores,
                "require_counts": not a.no_require_counts, "expect_n": a.expect_n, "a1read_code": a.a1read_code, "bars8_path": a.bars8_path, "ci_path": a.ci_path,
                "train_seed": a.train_seed, "admit_stopped": a.admit_stopped, "md5_list": a.md5_list}
        res = read(spec)
    except (R10Refusal, ValueError) as e:
        print(f"[r10_read] REFUSED: {e}", file=sys.stderr)
        return 2
    except Exception as e:   # noqa: BLE001  (x2_read.ReadRefusal lives in the pinned module)
        if type(e).__name__ == "ReadRefusal":
            print(f"[r10_read] REFUSED: {e}", file=sys.stderr)
            return 2
        raise
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"R10_{a.arm.upper()}_VERDICT.json" if not _s3arm else f"R10_{a.arm.upper()}_S{a.train_seed}_VERDICT.json")
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1, default=_jd)
    print(json.dumps({"outcome": res["outcome"], "status": res["status"], "presentable": res["presentable"], "out": path}))
    return 0 if res["status"] == "OK" else 3


if __name__ == "__main__":
    sys.exit(main())
