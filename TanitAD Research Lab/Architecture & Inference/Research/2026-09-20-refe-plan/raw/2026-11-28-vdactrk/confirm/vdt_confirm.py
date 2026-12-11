#!/usr/bin/env python3
"""vdt_confirm.py -- the `confirm` stage of the FROZEN VDAC-TRK read (card PREREG_VDAC_TRK.md sha256 099a429f...).  CPU only.

It wraps (edits nothing in) three existing instruments:
  vdt_read.py        (build B45)  : the read driver; `confirm` there consumes the three files this stage writes
  vagt_confirm.py    (vagt/confirm): the solved twin -- run_fam_chain_ds.sh, CTRL-T row comparison, families_report, selection-quality helpers
  run_fam_chain_ds.sh / fam_ci / p5c_* / strategic_family.py (tip export): the pinned harness chain, never modified

Stages (sub-commands)
  seams    vdt_picks.npz (written by `vdt_read.py read`) + C1's planned-proposal dump -> <out>/seams/seam_{C1pick,VT,VTr}.npz + picks.npz + seams_info.json
           (card 4 CTRL-T: "seam rows are built from C1's planned-proposal dump").  Chain labels: VT, VTr (VT-r; if HT-s1 had no margin the second
           arm is VT0 = VT-0 so the 2-arm chain still runs, and VT-r is reported ABSENT).
           then the harness chain:  SMOKE=50 bash run_fam_chain_ds.sh <out> <tip> VT VTr   (see `cmd`)
  selq     TACTICAL selection quality (REQUIRED, blocking: VT is a selector change): tables from C1's banked 64 harness columns + p5c_tactical --selq.
  confirm  CTRL-T (the harness' tracked scores vs the banked table at the picks: every token, every metric, 1e-6) + the four families
           (LONGITUDINAL / LATERAL / TACTICAL / STRATEGIC, each its own paired CI on the same windows, none pooled, STRATEGIC in full, never PAUSED).
           Writes CONFIRM.json, harness_vt.csv / harness_vtr.csv (the harness CSVs `vdt_read.py confirm --csv-vt/--csv-vtr` reads) and
           families_for_vdt.json (the format at vdt_read.py:25), all under <out>.
  cmd      print the exact post-chain command sequence for the MM, with real paths.

Strict readings (flagged in CONFIRM_REPORT.md)
  * A SMOKE / SUBSET run is never PASS and never feeds vdt_read: its outputs get the suffix `.PARTIAL` (e.g. harness_vt.PARTIAL.csv), because
    `vdt_read.py confirm` reads a CSV that misses tokens as a FAILED CTRL-T (INVALID), not as pending.  (AMENDMENT_1 item 3: absent = PENDING.)
  * families_for_vdt.json carries the final name only for the FULL population with all four families present for VT (VT-r ABSENT is allowed: R fails then).
  * fam_ci's own strategic block still says PAUSED (stale, 2026-09-19).  It is IGNORED and recorded; STRATEGIC comes from strategic_family.py (PI unpaused 2026-11-16).
  * Components whose adverse verdict is not a paired-interval sign test (bias / ratio metrics, decided by the instrument's unpaired rule) are encoded as a 0/1
    indicator with lo = hi = indicator, worse_if "positive", so `check_families` blocks exactly when the instrument says adverse.  Undecidable (signed) components
    go to `_not_binding`, never into the guard.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ART = "E:/Projects/TanitAD-artifacts/"
HERE = Path(__file__).resolve().parent
for _p in (ART + "vagt/confirm", ART + "vagt/read", ART + "vdactrk/build/b45/raw/2026-11-28-vdactrk"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import vagt_confirm as VC  # noqa: E402  (solved twin; imports vagt_check_run for NT_PROPOSALS / NT_TABLES / Boot)
import vdt_read as VR  # noqa: E402

V = VC.V
CARD = ART + "vdactrk/PREREG_VDAC_TRK.md"
CARD_SHA = "099a429f2a65aa9bb233ccdf9991fcebf38a1b3c1efddc3a5f14d6d3f6a80f7a"
TOL = VR.T_TOL                      # 1e-6, card 4 CTRL-T
N_FULL = VR.N_TOKENS                # 12,146
METS = VC.METS
FAMS = VR.FAMILIES
CSV_COLS = {v: k for k, v in VR._CSV_COLS.items()}      # metric -> harness csv column name
PK_REL = "TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
RUN = "F:/vdactrk_run"


def _sha(p):
    return VR.sha256_file(p)


def need_card_frozen():
    if _sha(CARD) != CARD_SHA:
        raise SystemExit("REFUSED: PREREG_VDAC_TRK.md does not match its frozen sha256")


# ================================================================================================================== arms
def arm_map(second_key="VT_r"):
    """chain label -> picks.npz key.  Second arm is VT-r (label VTr) or, when VT-r is absent, VT-0 (label VT0)."""
    return {"C1pick": "C1", "VT": "VT", ("VTr" if second_key == "VT_r" else "VT0"): second_key}


def arms_of(info):
    return arm_map(info.get("second_key", "VT_r"))


# ================================================================================================================== seams
def build_seams(picks_npz, out_dir, *, proposals=V.NT_PROPOSALS, seam_path=VC.SEAM, allow_subset=False):
    """C1's planned proposals indexed by the VT picks -> seam files in the form the families chain reads (safehead_read.py:272-278)."""
    need_card_frozen()
    z = np.load(proposals, allow_pickle=False)
    s = np.load(seam_path, allow_pickle=False)
    tok = z["token"].astype(str)
    if not np.array_equal(tok, s["token"].astype(str)):
        raise SystemExit("REFUSED: C1 seam tokens != C1 proposals tokens")
    BP = z["pick"].astype(int)
    if not np.array_equal(z["proposals"][np.arange(len(tok)), BP], s["poses"]):
        raise SystemExit("REFUSED: C1's seam poses != proposals at its own pick")
    p = np.load(picks_npz, allow_pickle=False)
    if "VT" not in p.files:
        raise SystemExit(f"REFUSED: picks file lacks VT (has {p.files}); run `vdt_read.py read` first")
    second = "VT_r" if "VT_r" in p.files else ("VT_0" if "VT_0" in p.files else None)
    if second is None:
        raise SystemExit(f"REFUSED: picks file has neither VT_r nor VT_0 (has {p.files}); the 2-arm chain needs a second arm")
    ptok = p["token"].astype(str)
    pos = {t: i for i, t in enumerate(tok)}
    bad = [t for t in ptok if t not in pos]
    if bad:
        raise SystemExit(f"REFUSED: {len(bad)} pick tokens are not C1 navtest tokens (first {bad[0]})")
    if len(set(ptok)) != len(ptok):
        raise SystemExit("REFUSED: duplicate pick tokens")
    full = len(ptok) == N_FULL
    if not full and not allow_subset:
        raise SystemExit(f"REFUSED: picks cover {len(ptok)} of {N_FULL} tokens (--allow-subset marks the result a FIXTURE; CTRL-T then cannot be PASS)")
    ix = np.array([pos[t] for t in ptok])
    order = np.argsort(ix)                                  # seam order
    ix, ptok = ix[order], ptok[order]
    if "k_ship" in p.files and not np.array_equal(p["k_ship"].astype(int)[order], BP[ix]):
        raise SystemExit("REFUSED: the read's k_ship != C1's pick in the proposals dump (the VT rule's fallback would not be C1's pick)")
    pk = {"C1": BP[ix], "VT": p["VT"].astype(int)[order], second: p[second].astype(int)[order]}
    for n, v in pk.items():
        if v.min() < 0 or v.max() >= 64:
            raise SystemExit(f"REFUSED: arm {n} picks outside [0, 64)")
    am = arm_map(second)
    sd = Path(out_dir) / "seams"
    sd.mkdir(parents=True, exist_ok=True)
    ar = np.arange(len(ix))
    for lab, k in am.items():
        np.savez(sd / f"seam_{lab}.npz", token=ptok, fingerprint=s["fingerprint"][ix], poses=z["proposals"][ix][ar, pk[k]], sampling=s["sampling"], arm=np.array(lab))
    np.savez(sd / "picks.npz", token=ptok, **pk)
    info = {"n_tokens": int(len(ix)), "full_navtest": bool(full), "picks_sha256": _sha(picks_npz), "seam_C1_equals_proposals_at_pick": True, "second_key": second,
            "arm_labels": am, "vtr_absent": second != "VT_r", "card_sha256": CARD_SHA,
            "n_VT_differs_from_C1": int((pk["VT"] != pk["C1"]).sum()), f"n_{second}_differs_from_C1": int((pk[second] != pk["C1"]).sum())}
    (sd / "seams_info.json").write_text(json.dumps(info, indent=1))
    return info


# ================================================================================================================== CTRL-T
def ctrl_t(rows, picks, table, arms, tol=TOL, n_full=N_FULL):
    """rows {token: {"arms": {label: {"tracked": {metric: v}}}}}; picks {"token", key...}; table {token: {"tr": {metric: [64]}}}; arms {label: picks key}.
    Per arm: max |harness - table[token][pick]| over every metric.  PASS needs every pick token present, no missing metric cell, max <= tol, and ALL n_full tokens."""
    out = {}
    toks = picks["token"].astype(str)
    for lab, k in arms.items():
        mx, miss, nmm, worst = 0.0, 0, 0, None
        for t, kk in zip(toks, picks[k]):
            got = (rows.get(t) or {}).get("arms", {}).get(lab, {}).get("tracked")
            if got is None:
                miss += 1
                continue
            for m in METS:
                if m not in got:
                    nmm += 1
                    continue
                d = abs(float(got[m]) - float(table[t]["tr"][m][int(kk)]))
                if d > mx:
                    mx, worst = d, (str(t), m)
        out[lab] = {"max_abs": mx, "worst": worst, "tokens_missing_in_harness": miss, "metric_cells_missing": nmm, "n_compared": int(len(toks) - miss),
                    "pass_on_compared": bool(mx <= tol and nmm == 0 and len(toks) - miss > 0)}
    n_pop = int(len(toks))
    scored = min(v["n_compared"] for v in out.values())
    all_ok = all(v["pass_on_compared"] for v in out.values())
    full = n_pop == n_full and all(v["tokens_missing_in_harness"] == 0 for v in out.values())
    status = "PASS" if (all_ok and full) else ("FAIL" if any(v["max_abs"] > tol or v["metric_cells_missing"] for v in out.values()) else "PARTIAL")
    return {"status": status, "tol": tol, "metrics": list(METS), "n_picks_population": n_pop, "n_scored_every_arm": int(scored), "arms": out,
            "rule": f"PASS only over all {n_full:,} tokens x 7 metrics x every arm; PARTIAL (a subset passing) is never PASS; absent = PENDING"}


def ctrl_t_red(rows, picks, table, arms, tol=TOL):
    """discrimination check: against the table at a WRONG pick (next proposal) the comparison must read FAIL (deliberate-regression arm)."""
    wrong = {"token": picks["token"], **{k: (picks[k] + 1) % 64 for k in arms.values()}}
    r = ctrl_t(rows, wrong, table, arms, tol)
    return {"regression_arm_reads": r["status"], "max_abs": {a: v["max_abs"] for a, v in r["arms"].items()}, "fails_as_required": r["status"] == "FAIL"}


# ================================================================================================================== harness csv (vdt_read.py confirm --csv-vt / --csv-vtr)
def write_harness_csv(path, rows, tokens, label):
    """one row per token: the harness' TRACKED scores of arm `label` under NAVSIM's column names (token, score, no_at_fault_collisions, ...).
    A token the harness did not score is simply absent (vdt_read then counts it missing = CTRL-T not passed).  Returns n rows written."""
    cols = list(CSV_COLS)                                    # metric order
    n = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["token"] + [CSV_COLS[m] for m in cols])
        for t in tokens:
            got = (rows.get(str(t)) or {}).get("arms", {}).get(label, {}).get("tracked")
            if got is None or any(m not in got for m in cols):
                continue
            w.writerow([str(t)] + [repr(float(got[m])) for m in cols])        # repr: exact float round-trip
            n += 1
    return n


# ================================================================================================================== families -> vdt_read format
def _dir(name, P, signed_lateral=False):
    k = P.fam_direction(name)
    if signed_lateral and "lateral_offset" in name and "abs" not in name:
        k = "magnitude"
    return k


def _entry(point, lo, hi, worse_if, **kw):
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "worse_if": worse_if, **kw}


def _indicator(adverse, src):
    return _entry(float(bool(adverse)), float(bool(adverse)), float(bool(adverse)), "positive", encoding="instrument-adverse 0/1 indicator", source=src)


def to_vdt_families(rep, P):
    """rep = VC.families_report(...) for ONE arm -> {FAMILY: {component: {point, lo, hi, worse_if}}} + the not-binding list.
    A family with no computed component, or flagged not present by the instrument, comes out EMPTY so check_families lists it MISSING."""
    out, nb = {}, []
    for fam, blk in rep["families"].items():
        comps = {}
        if blk.get("present"):
            if fam in ("LONGITUDINAL", "LATERAL", "TACTICAL"):
                for k, c in blk["components"].items():
                    d = c["diff"]
                    dr = P.fam_direction(k)
                    if dr == "higher":
                        comps[f"fam_ci.{k}"] = _entry(d["point"], d["lo"], d["hi"], "negative")
                    elif dr == "lower":
                        comps[f"fam_ci.{k}"] = _entry(d["point"], d["lo"], d["hi"], "positive")
                    elif c["adverse"] is None:
                        nb.append({"family": fam, "component": f"fam_ci.{k}", "why": "undecidable (no unpaired intervals)"})
                    else:
                        comps[f"fam_ci.{k}"] = _indicator(c["adverse"], "fam_ci unpaired rule (bias / ratio metric)")
            if fam == "TACTICAL":
                ca = blk["command_adherence"]
                for nm, e in ca.get("paired_deltas", {}).items():
                    dr = _dir(nm, P, True)
                    lo, hi = e["ci95"]
                    if dr == "higher":
                        comps[f"command_adherence.{nm}"] = _entry(e["point"], lo, hi, "negative")
                    elif dr == "lower":
                        comps[f"command_adherence.{nm}"] = _entry(e["point"], lo, hi, "positive")
                    else:
                        nb.append({"family": fam, "component": f"command_adherence.{nm}", "why": f"direction {dr}: not a paired sign test"})
                for nm, e in (blk["selection_quality"].get("paired_vs_C1pick") or {}).items():
                    lo, hi = e["ci95"]
                    comps[f"selection_quality.{nm}"] = _entry(e["point"], lo, hi, "negative" if e["direction"] == "higher" else "positive")
            if fam == "STRATEGIC":
                for nm, e in blk["paired_deltas"].items():
                    dr = _dir(nm, P, True)
                    lo, hi = e["ci95"]
                    if dr == "higher":
                        comps[nm] = _entry(e["point"], lo, hi, "negative")
                    elif dr == "lower":
                        comps[nm] = _entry(e["point"], lo, hi, "positive")
                    else:
                        nb.append({"family": fam, "component": nm, "why": f"direction {dr}: not a paired sign test"})
        out[fam] = comps
    return out, nb


# ================================================================================================================== selection quality (TACTICAL, blocking)
def build_selq_tables(wdir, arms):
    """eval/selection_quality.py `table` form from C1's BANKED 64 harness columns (NT_TABLES).  Valid for every arm because VT / VT-r pick among C1's own 64
    proposals (seam poses == proposals[pick], checked in build_seams): ONE per-proposal matrix, one pick vector per arm."""
    wdir = Path(wdir)
    pk = dict(np.load(wdir / "seams" / "picks.npz", allow_pickle=False))
    table = VC.load_table_rows()
    toks = pk["token"].astype(str)
    pdms = np.array([table[t]["tr"]["pdms"] for t in toks], np.float64)
    if pdms.shape != (len(toks), 64) or not np.isfinite(pdms).all():
        raise SystemExit("REFUSED: banked per-proposal pdms not [N,64] finite")
    logs = np.array([table[t]["log"] for t in toks])
    sub = np.stack([np.array([table[t]["tr"][m] for t in toks], np.float64) for m in ("nc", "dac", "ddc", "ep", "ttc", "c")], -1)
    sd = wdir / "selq"
    sd.mkdir(parents=True, exist_ok=True)
    shas = {}
    for lab, k in arms.items():
        np.savez(sd / f"selq_{lab}.npz", token=toks, log=logs, pdms=pdms, sub=sub, valid=np.ones(pdms.shape, bool), pick=pk[k].astype(np.int64))
        shas[lab] = _sha(sd / f"selq_{lab}.npz")
    info = {"n_tokens": int(len(toks)), "source": [str(f) for f in V.NT_TABLES], "table_sha256": shas}
    (sd / "selq_info.json").write_text(json.dumps(info, indent=1))
    return info


def run_tactical_selq(wdir, fam_name, tip, arm, other, *, python=None, subset_ok=False):
    """p5c_tactical.py with run_fam_chain_ds.sh's role mapping (C1 = arm, C0 = C1pick, base = the other arm) PLUS --selq on all three roles."""
    import subprocess
    wdir = Path(wdir)
    ev = Path(tip) / PK_REL / "eval"
    sd, qd = wdir / "seams", wdir / "selq"
    out = wdir / fam_name / "tactical_selq"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [python or sys.executable, str(ev / "p5c" / "p5c_tactical.py"), "--seam", f"C1={sd / f'seam_{arm}.npz'}", f"C0={sd / 'seam_C1pick.npz'}", f"base={sd / f'seam_{other}.npz'}",
           "--selq", f"C1={qd / f'selq_{arm}.npz'}", f"C0={qd / 'selq_C1pick.npz'}", f"base={qd / f'selq_{other}.npz'}"] + (["--subset-ok"] if subset_ok else []) + ["--out", str(out / f"tactical_{arm}_vs_C1pick.json")]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (out / f"log_{arm}.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit(f"p5c_tactical --selq failed for {arm} rc={r.returncode}; see {out}/log_{arm}.txt")
    return r.returncode


# ================================================================================================================== confirm
def confirm(wdir, fam_name, tip, out_dir=None, *, tol=TOL, arms=None, vt_label="VT"):
    """Everything vdt_read.py confirm needs.  `arms` defaults to the seams' own arm map (tests pass another label set, e.g. the VAGT smoke's VA / VAr)."""
    wdir = Path(wdir)
    P = VC._load_p5c(tip)
    pk = dict(np.load(wdir / "seams" / "picks.npz", allow_pickle=False))
    info = json.loads((wdir / "seams" / "seams_info.json").read_text())
    arms = arms or arms_of(info)
    second = [a for a in arms if a not in ("C1pick", vt_label)][0]
    table = VC.load_table_rows()
    rows, errs = VC.read_pass_rows(str(wdir / fam_name / "pass" / "rows_s*.jsonl"))
    ct = ctrl_t(rows, pk, table, arms, tol)
    ct["harness_row_errors"] = errs
    ct["regression_control"] = ctrl_t_red(rows, pk, table, arms, tol)
    fams = {a: VC.families_report(wdir / fam_name, a, P) for a in (vt_label, second)}
    vt = fams[vt_label]
    n_win = vt["window"]["n_tokens"]
    full_pop = bool(n_win == N_FULL and info["full_navtest"] and len(pk["token"]) == N_FULL and not vt["families"]["TACTICAL"]["command_adherence"].get("rehearsal"))
    vtr_absent = bool(info.get("vtr_absent"))
    ok_vt = bool(vt["all_four_present"] and vt["none_worse_on_binding_components"])
    out = Path(out_dir or wdir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- the three files vdt_read.py confirm reads
    tokens = [str(t) for t in pk["token"]]
    sfx = "" if (full_pop and ct["status"] in ("PASS", "FAIL")) else ".PARTIAL"      # a subset / incomplete harness run never takes the final name
    n_vt = write_harness_csv(out / f"harness_vt{sfx}.csv", rows, tokens, vt_label)
    n_vtr = None if vtr_absent else write_harness_csv(out / f"harness_vtr{sfx}.csv", rows, tokens, second)
    csv_complete = bool(n_vt == N_FULL and (vtr_absent or n_vtr == N_FULL))
    if sfx == "" and not csv_complete:                        # a FAIL with missing tokens would read as a failed CTRL-T inside vdt_read: that is the right reading, but say so
        pass
    fv = {a: to_vdt_families(r, P) for a, r in fams.items()}
    vdt_fam = {"VT": fv[vt_label][0], "VT-r": ({} if vtr_absent else fv[second][0]), "_not_binding": {"VT": fv[vt_label][1], "VT-r": [] if vtr_absent else fv[second][1]}}
    fam_final = bool(full_pop and ok_vt is not None and vt["all_four_present"] and (vtr_absent or fams[second]["all_four_present"]))
    fname = "families_for_vdt.json" if fam_final else "families_for_vdt.PARTIAL.json"
    chk = VR.check_families({k: v for k, v in vdt_fam.items() if not k.startswith("_")})
    (out / fname).write_text(json.dumps(vdt_fam, indent=1))

    res = {"tool": "vdt_confirm/1", "card_sha256": CARD_SHA, "CTRL-T": ct, "csv": {"vt_rows": n_vt, "vtr_rows": n_vtr, "complete": csv_complete, "suffix": sfx or "(final names)"},
           "families": {"guard_arm": "VT (VT-r is reported; its replicate role is R)", "full_population": full_pop, "window_n_tokens_famci": n_win, "all_four_present_VT": vt["all_four_present"],
                        "none_worse_VT": vt["none_worse_on_binding_components"], "vtr_absent": vtr_absent, "VT": vt, "VTr_or_second_reported": fams[second], "second_label": second,
                        "pooled": False, "tier": "T1 open loop NAVSIM, executed_tracked frame", "vdt_check_families_on_output": chk, "families_file": fname,
                        "strategic_note": "fam_ci's strategic block says PAUSED (stale 2026-09-19): ignored; STRATEGIC from strategic_family.py (PI unpaused 2026-11-16)"},
           "seams_info": info, "evidence": "MEASURED on this run" + ("" if full_pop else "; SMOKE / SUBSET: nothing here may be quoted as a result")}
    (out / "CONFIRM.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    return res


# ================================================================================================================== cmd
def cmd_text(out=RUN + "/confirm", tip="E:/Projects/TanitAD-artifacts/vdactrk/confirm/tip", smoke=50):
    me = ART + "vdactrk/confirm/vdt_confirm.py"
    ch = f'"$TIP/{PK_REL}/raw/2026-11-28-datascale/run_fam_chain_ds.sh"'
    rd = ART + "vdactrk/build/b45/raw/2026-11-28-vdactrk/vdt_read.py"
    return "\n".join([
        f'PYT=C:/Users/Admin/venvs/tanitad/Scripts/python.exe; RUN={RUN}; OUT={out}; TIP={tip}; VR={rd}; export CUDA_VISIBLE_DEVICES=-1',
        f'PK="{PK_REL}"; NT=E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore',
        "# 0. pre-flight (the chain is finished: markers CHAIN.DONE; memory gate: free commit >= 5,500 MB, one harness process at a time)",
        '[ -f $RUN/markers/CHAIN.DONE ] && [ -f $RUN/nt.npz ] && [ -f $RUN/hc40_cal.json ] || { echo "chain not finished: need $RUN/{markers/CHAIN.DONE,nt.npz,hc40_cal.json}"; exit 2; }',
        "powershell -NoProfile -Command \"(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1024\"   # MB; below 5500 do not start the harness",
        "# 0b. tip export (read-only on the mirror; ~1.6 GB on E:; delete after the run). Skip if $TIP already exists:",
        'mkdir -p $TIP; git -C C:/Users/Admin/tanitad-push -c core.autocrlf=false archive origin/agent/arch-inf-20260803 stack/tanitad taniteval "$PK/eval" "$PK/refe" "$PK/raw/2026-11-12-instruments/fam_ci" "$PK/raw/2026-11-28-datascale/run_fam_chain_ds.sh" | tar -x -C $TIP --exclude=taniteval/results',
        "# 1. vdt_read read (provisional outcome + vdt_picks.npz).  --g0-json / --dump2 are NOT produced by this stage: supply them from the B2/B3 gate outputs or the card's G0 / CTRL-DET controls read PENDING.",
        f'$PYT $VR read --pk "$TIP/$PK" --dump $RUN/nt.npz --table "$NT/full_C1_s*of2.jsonl" --cal $RUN/hc40_cal.json --trk-npz E:/Projects/TanitAD-artifacts/trkscore/work/trk_c1/trk_c1.npz --out-dir $RUN/read   # + --g0-json <..> --dump2 <..>',
        "# 2. seams (VT's picks -> seam rows from C1's planned-proposal dump)",
        f"$PYT {me} seams --picks $RUN/read/vdt_picks.npz --out $OUT",
        f"# 3. harness chain: SMOKE=50 first, then the full run (CPU, <= 2 scoring processes; 12,146 tokens x 3 arms: hours, UNVERIFIED cost)",
        f"SMOKE={smoke} bash {ch} $OUT $TIP VT VTr          # if seams_info.json says vtr_absent, the second label is VT0:  ... VT VT0",
        f"bash {ch} $OUT $TIP VT VTr",
        "# 4. selection quality (TACTICAL, blocking): seconds on CPU",
        f"$PYT {me} selq --dir $OUT --fam fam --tip $TIP        # smoke: add  --smoke --fam fam_smoke{smoke}",
        "# 5. confirm: CTRL-T + four families -> CONFIRM.json, harness_vt.csv, harness_vtr.csv, families_for_vdt.json",
        f"$PYT {me} confirm --dir $OUT --fam fam --tip $TIP --out $OUT",
        "# 6. the final verdict",
        f'$PYT $VR confirm --read $RUN/read/READ_VDT.json --table "$NT/full_C1_s*of2.jsonl" --csv-vt $OUT/harness_vt.csv --csv-vtr $OUT/harness_vtr.csv --families $OUT/families_for_vdt.json --out-dir $RUN/verdict',
        "#    (if a file above carries the .PARTIAL suffix the run was a subset or incomplete: do NOT pass it; vdt_read would read missing tokens as a FAILED CTRL-T)",
        f"# 7. delete own temp by literal path when verified: $TIP (re-creatable git export), $OUT/fam/plans (re-creatable)",
    ])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("seams")
    a.add_argument("--picks", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--allow-subset", action="store_true")
    c = sp.add_parser("confirm")
    c.add_argument("--dir", required=True)
    c.add_argument("--fam", default="fam", help="fam | fam_smoke50 (the chain's output dir name)")
    c.add_argument("--tip", required=True)
    c.add_argument("--out")
    h = sp.add_parser("cmd")
    h.add_argument("--out", default=RUN + "/confirm")
    h.add_argument("--tip", default="E:/Projects/TanitAD-artifacts/vdactrk/confirm/tip")
    q = sp.add_parser("selq")
    q.add_argument("--dir", required=True)
    q.add_argument("--fam", default="fam")
    q.add_argument("--tip", required=True)
    q.add_argument("--python", default=None)
    q.add_argument("--smoke", action="store_true")
    x = ap.parse_args(argv)
    if x.cmd == "seams":
        print(json.dumps(build_seams(x.picks, x.out, allow_subset=x.allow_subset)))
    elif x.cmd == "confirm":
        r = confirm(x.dir, x.fam, x.tip, x.out)
        print(json.dumps({"CTRL-T": r["CTRL-T"]["status"], "all_four_present_VT": r["families"]["all_four_present_VT"], "none_worse_VT": r["families"]["none_worse_VT"],
                          "full_population": r["families"]["full_population"], "families_file": r["families"]["families_file"], "csv_suffix": r["csv"]["suffix"]}))
    elif x.cmd == "cmd":
        print(cmd_text(x.out, x.tip))
    elif x.cmd == "selq":
        info = json.loads((Path(x.dir) / "seams" / "seams_info.json").read_text())
        am = arms_of(info)
        print(json.dumps(build_selq_tables(x.dir, am)))
        second = [k for k in am if k not in ("C1pick", "VT")][0]
        for arm, other in (("VT", second), (second, "VT")):
            run_tactical_selq(x.dir, x.fam, x.tip, arm, other, python=x.python, subset_ok=x.smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())
