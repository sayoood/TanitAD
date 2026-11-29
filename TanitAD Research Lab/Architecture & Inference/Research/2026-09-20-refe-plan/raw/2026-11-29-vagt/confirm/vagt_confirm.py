#!/usr/bin/env python3
"""vagt_confirm.py -- the `confirm` stage of the FROZEN VAGT-TRK read (card PREREG_VAGT_TRK.md sha256 3379186499a17de2...1145).  CPU only.
Imports the read driver (vagt/read/vagt_check_run.py) for the card pin, the table loader and the Boot estimator; it edits nothing there.

Stages (sub-commands)
  seams      picks_navtest.npz (the read driver's export) + C1's banked seam/proposals -> <out>/seams/seam_{C1pick,VA,VAr}.npz + picks.npz     (card 5 CTRL-T: "VA's picks become seam rows")
             then the harness chain:  SMOKE=50 bash run_fam_chain_ds.sh <out> <tip> VA VAr   (see `cmd`)  -> <out>/fam[_smokeN]/{pass,families,tactical,strategic}
  confirm    CTRL-T: the harness' tracked scores (pass/rows_s*.jsonl) vs the banked table at the picks, every token, every metric, 1e-6.  Families (card 10):
             LONGITUDINAL / LATERAL / TACTICAL / STRATEGIC each present, each with its own paired CI on the same windows, none pooled, none PAUSED.
             The 45 time-shifted tokens (card 9) as a reported subset.  Writes CONFIRM.json + external_ctrl_t.json + families_for_read.json
             -> `vagt_check_run.py read --external external_ctrl_t.json --families families_for_read.json` (keys: CTRL-T, all_present_none_worse).
  shifted    regenerate the 45-token list (shifted_list.py; ctrl_obs_v2.py saved only 10 examples).
  cmd        print the exact full-run command sequence for the MM.

Stricter readings taken (flagged in CONFIRM_REPORT.md): CTRL-T is PASS only over ALL 12,146 tokens x 7 metrics x 3 arms; a smoke subset reads PARTIAL and is never written as PASS.
The external file carries CTRL-T only when PASS (or FAIL); PARTIAL / PENDING is OMITTED, because the read driver treats any non-PASS value in --external as a failed control (-> 1 INVALID).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ART = "E:/Projects/TanitAD-artifacts/"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, ART + "vagt/read")
import vagt_check_run as V  # noqa: E402

SEAM = V.NT_PROPOSALS.replace(".proposals.npz", ".npz")
TOL = 1e-6                                                   # card 5 CTRL-T
METS = ("nc", "dac", "ttc", "ep", "c", "ddc", "pdms")        # every harness column (ddc included)
ARMS = {"C1pick": "C1", "VA": "VA", "VAr": "VA_r"}           # chain label -> picks.npz key (the read driver writes VA_r)
N_FULL = 12146
SHIFT_JSON = HERE / "TIME_SHIFTED_NAVTEST.json"


def _sha(p):
    return V.sha256_file(str(p))


# ================================================================================================================== seams
def build_seams(picks_npz, out_dir, *, proposals=V.NT_PROPOSALS, seam_path=SEAM, allow_subset=False):
    """C1's planned proposals indexed by the picks -> seam files in the form the families chain reads (safehead_read.py:272-278)."""
    V.need_card_frozen()
    z = np.load(proposals, allow_pickle=False)
    s = np.load(seam_path, allow_pickle=False)
    tok = z["token"].astype(str)
    if not np.array_equal(tok, s["token"].astype(str)):
        raise SystemExit("REFUSED: C1 seam tokens != C1 proposals tokens")
    BP = z["pick"].astype(int)
    if not np.array_equal(z["proposals"][np.arange(len(tok)), BP], s["poses"]):
        raise SystemExit("REFUSED: C1's seam poses != proposals at its own pick")
    p = np.load(picks_npz, allow_pickle=False)
    key = {k.replace("-", "_"): k for k in p.files}
    miss = [k for k in ("VA", "VA_r") if k not in key]
    if miss:
        raise SystemExit(f"REFUSED: picks file lacks {miss} (has {p.files})")
    ptok = p["tokens"].astype(str)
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
    order = np.argsort(ix)                                   # seam order
    ix, ptok = ix[order], ptok[order]
    pk = {"C1": BP[ix], "VA": p[key["VA"]].astype(int)[order], "VA_r": p[key["VA_r"]].astype(int)[order]}
    for n, v in pk.items():
        if v.min() < 0 or v.max() >= 64:
            raise SystemExit(f"REFUSED: arm {n} picks outside [0, 64)")
    sd = Path(out_dir) / "seams"
    sd.mkdir(parents=True, exist_ok=True)
    ar = np.arange(len(ix))
    for lab, k in ARMS.items():
        np.savez(sd / f"seam_{lab}.npz", token=ptok, fingerprint=s["fingerprint"][ix], poses=z["proposals"][ix][ar, pk[k]], sampling=s["sampling"], arm=np.array(lab))
    np.savez(sd / "picks.npz", token=ptok, **pk)
    info = {"n_tokens": int(len(ix)), "full_navtest": bool(full), "picks_sha256": _sha(picks_npz), "seam_C1_equals_proposals_at_pick": True,
            "n_VA_differs_from_C1": int((pk["VA"] != pk["C1"]).sum()), "n_VAr_differs_from_C1": int((pk["VA_r"] != pk["C1"]).sum())}
    (sd / "seams_info.json").write_text(json.dumps(info, indent=1))
    return info


# ================================================================================================================== CTRL-T
def read_pass_rows(pattern):
    rows, errs = {}, 0
    for f in sorted(glob.glob(pattern)):
        for ln in open(f, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                if "error" in r:
                    errs += 1
                else:
                    rows[r["token"]] = r
    return rows, errs


def load_table_rows():
    R = {}
    for f in V.NT_TABLES:
        for ln in open(f, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                R[r["token"]] = r
    return R


def ctrl_t(rows, picks, table, tol=TOL, n_full=N_FULL):
    """rows: {token: {"arms": {arm: {"tracked": {metric: v}}}}}; picks: {"token", "C1", "VA", "VA_r"}; table: {token: {"tr": {metric: [64]}}}.
    Per arm: max |harness - table[token][pick]| over every metric; PASS needs every pick token present and max <= tol.  PASS overall needs ALL n_full tokens."""
    out = {}
    toks = picks["token"].astype(str)
    for lab, k in ARMS.items():
        mx, miss, nmiss_metric, worst = 0.0, 0, 0, None
        for t, kk in zip(toks, picks[k]):
            got = (rows.get(t) or {}).get("arms", {}).get(lab, {}).get("tracked")
            if got is None:
                miss += 1
                continue
            for m in METS:
                if m not in got:
                    nmiss_metric += 1
                    continue
                d = abs(float(got[m]) - float(table[t]["tr"][m][int(kk)]))
                if d > mx:
                    mx, worst = d, (str(t), m)
        out[lab] = {"max_abs": mx, "worst": worst, "tokens_missing_in_harness": miss, "metric_cells_missing": nmiss_metric,
                    "n_compared": int(len(toks) - miss), "pass_on_compared": bool(mx <= tol and nmiss_metric == 0 and len(toks) - miss > 0)}
    n_pop = int(len(toks))
    scored = min(v["n_compared"] for v in out.values())
    all_ok = all(v["pass_on_compared"] for v in out.values())
    full = n_pop == n_full and all(v["tokens_missing_in_harness"] == 0 for v in out.values())
    status = "PASS" if (all_ok and full) else ("FAIL" if any(v["max_abs"] > tol or v["metric_cells_missing"] for v in out.values()) else "PARTIAL")
    return {"status": status, "tol": tol, "metrics": list(METS), "n_picks_population": n_pop, "n_scored_every_arm": int(scored), "arms": out,
            "rule": "PASS only over all 12,146 tokens x 7 metrics x {C1pick, VA, VAr}; PARTIAL (a subset passing) is never PASS; absent = PENDING"}


def ctrl_t_red(rows, picks, table, tol=TOL):
    """the comparison must discriminate: against the table at a WRONG pick (next proposal) it must read FAIL on some token (regression arm)."""
    wrong = {"token": picks["token"], "C1": (picks["C1"] + 1) % 64, "VA": (picks["VA"] + 1) % 64, "VA_r": (picks["VA_r"] + 1) % 64}
    r = ctrl_t(rows, wrong, table, tol)
    return {"regression_arm_reads": r["status"], "max_abs": {a: v["max_abs"] for a, v in r["arms"].items()}, "fails_as_required": r["status"] == "FAIL"}


# ================================================================================================================== time-shifted subset
def shifted_subset(picks, table, tokens_json=SHIFT_JSON, n_boot=V.N_BOOT):
    """card 9: the 45 time-shifted tokens as a REPORTED subset (no exclusion): C1 / VA / VA-r PDMS mean x100 and the paired delta on them (descriptive: 45 tokens, 4 logs)."""
    d = json.loads(Path(tokens_json).read_text())
    sh = {t for _, t in d["tokens"]}
    toks = picks["token"].astype(str)
    sel = np.array([t in sh for t in toks])
    if not sel.any():
        return {"status": "ABSENT", "n_in_population": 0, "n_list": len(sh)}
    ar = np.where(sel)[0]
    pd = {n: np.array([table[toks[i]]["tr"]["pdms"][int(picks[n][i])] for i in ar]) * 100 for n in ("C1", "VA", "VA_r")}
    out = {"status": "OK", "n_in_population": int(sel.sum()), "n_list": len(sh), "n_logs": len({lg for lg, t in d["tokens"] if t in set(toks[ar])}),
           "pdms_mean_x100": {n: float(v.mean()) for n, v in pd.items()}, "delta_VA_minus_C1_x100": float((pd["VA"] - pd["C1"]).mean()),
           "delta_VAr_minus_C1_x100": float((pd["VA_r"] - pd["C1"]).mean()), "n_VA_switched": int((picks["VA"][ar] != picks["C1"][ar]).sum()),
           "estimator": "descriptive point only (45 tokens in 4 logs: a log-cluster bootstrap over 4 clusters is not a decision-grade interval, so none is quoted)",
           "list_sha256": hashlib.sha256(json.dumps(d["tokens"]).encode()).hexdigest()[:16]}
    return out


# ================================================================================================================== families
def _load_p5c(tip):
    d = Path(tip) / "TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/eval/p5c"
    if not (d / "p5c_read.py").is_file():
        raise SystemExit(f"REFUSED: {d}/p5c_read.py missing (tip export incomplete); the polarity rule is vendored there")
    sys.path.insert(0, str(d))
    import p5c_read  # noqa: E402
    return p5c_read


def _delta_adverse(name, e, P):
    """e = {point, ci95:[lo, hi]} (paired delta B - A).  True / False / None (undecidable: bias, ratio, signed offsets)."""
    k = P.fam_direction(name)
    if "lateral_offset" in name and "abs" not in name:
        k = "magnitude"
    lo, hi = e["ci95"]
    if k == "higher":
        return bool(hi < 0)
    if k == "lower":
        return bool(lo > 0)
    return None


def _walk_deltas(o, path=""):
    """yield (path, entry) for every paired-delta leaf {point, ci95} in a tactical / strategic block."""
    if isinstance(o, dict):
        if "point" in o and "ci95" in o and isinstance(o["ci95"], list):
            yield path, o
            return
        for k, v in o.items():
            yield from _walk_deltas(v, path + "/" + k)


def _is_zero(e):
    return e["point"] == 0 and e["ci95"][0] == 0 and e["ci95"][1] == 0


def families_report(fam_dir, arm, P, base="C1pick"):
    """one arm vs C1pick: the four families, each with its own CI, never pooled.  Guard components decide none_worse."""
    fam_dir = Path(fam_dir)
    out = {"arm": arm, "families": {}}
    ci = json.loads((fam_dir / "families" / f"famci_{arm}_vs_{base}.json").read_text())
    tr = ci["frames"]["executed_tracked"]["families"]
    out["window"] = {"n_tokens": ci["n_tokens"], "n_logs": ci["n_logs_all"], "estimator": ci["estimator"], "answers": ci["answers"], "frame": "executed_tracked (the guard frame)"}
    zero, ndelta = 0, 0
    for fam in ("longitudinal", "lateral", "tactical"):
        comps, adverse, undecided, absent = {}, [], [], {}
        for k, e in (tr.get(fam) or {}).items():
            if e.get("status") != "OK":
                absent[k] = e.get("status")
                continue
            adv = P.entry_adverse(k, e)
            d = e["diff_B_minus_A"]
            comps[k] = {"diff": d, "n_tokens": e["n_tokens"], "n_logs": e["n_logs"], "adverse": adv}
            ndelta += 1
            zero += int(d["point"] == 0 and d["lo"] == 0 and d["hi"] == 0)
            if adv:
                adverse.append(k)
            if adv is None:
                undecided.append(k)
        out["families"][fam.upper()] = {"source": "fam_ci tracked frame", "present": bool(comps), "n_components": len(comps), "separated_worse": adverse,
                                         "undecidable": undecided, "not_computed": absent, "components": comps}
    # TACTICAL, second source: command adherence (p5c_tactical role mapping C1 = the arm, C0 = C1pick) + the instrument's own NOT COMPUTED blocks
    t = json.loads((fam_dir / "tactical" / f"tactical_{arm}_vs_{base}.json").read_text())
    ca = t["command_adherence"]
    tac = out["families"]["TACTICAL"]
    tac["command_adherence"] = {"status": ca["status"], "n_tokens": ca.get("n_tokens"), "n_logs": ca.get("n_logs"), "rehearsal": t.get("rehearsal")}
    adv_ca, deltas = [], {}
    if ca["status"] == "COMPUTED":
        for pth, e in _walk_deltas(ca["paired_C1_minus_x"]["C1-C0"]):
            nm = pth.strip("/").replace("/", ".")
            deltas[nm] = e
            ndelta += 1
            zero += int(_is_zero(e))
            if _delta_adverse(nm, e, P):
                adv_ca.append(nm)
    # selection quality: REQUIRED and BLOCKING (MM ruling 2026-11-29: VA is a selector change).  Absent / not COMPUTED / INVALID => TACTICAL not present.
    sqf = fam_dir / "tactical_selq" / f"tactical_{arm}_vs_{base}.json"
    sq = {"status": "NOT COMPUTED", "reason": "run `vagt_confirm.py selq` (tables from C1's banked 64 harness columns); blocking"}
    if sqf.is_file() and (fam_dir.parent / "selq" / f"selq_{arm}.npz").is_file():
        ts = json.loads(sqf.read_text())["selection_quality"]
        okc = all(ts.get(r, {}).get("status") == "COMPUTED" for r in ("C1", "C0", "base"))
        sd_ = selq_deltas(fam_dir.parent, arm)
        sq = {"status": "COMPUTED" if okc else "INVALID", "levels_x100_arm": ts["C1"].get("levels_x100"), "levels_x100_C1pick": ts["C0"].get("levels_x100"),
              "n_tokens": ts["C1"].get("n_tokens"), "n_logs": ts["C1"].get("n_logs"), "paired_vs_C1pick": sd_, "separated_worse": [k for k, v in sd_.items() if v["adverse"]],
              "instrument_status_per_role": {r: ts.get(r, {}).get("status") for r in ("C1", "C0", "base")}}
        ndelta += len(sd_)
        zero += sum(int(v["point"] == 0 and v["ci95"][0] == 0 and v["ci95"][1] == 0) for v in sd_.values())
        if okc:
            tac["separated_worse"] = tac["separated_worse"] + ["selection_quality." + k for k in sq["separated_worse"]]
    tac["selection_quality"] = sq
    tac["selection_quality_blocking"] = True
    tac["command_adherence"]["paired_deltas"] = deltas
    tac["command_adherence"]["separated_worse"] = adv_ca
    tac["separated_worse"] = tac["separated_worse"] + adv_ca
    tac["present"] = tac["present"] and ca["status"] == "COMPUTED"
    tac["present"] = bool(tac["present"] and sq["status"] == "COMPUTED")
    tac["instrument_blocks_not_computed"] = {"goal_setting": dict(t.get("goal_setting") or {}, blocking=False, note="NOT COMPUTABLE (no tactical goal head, no NAVSIM manoeuvre label); reported with reason and n, non-blocking (MM ruling 2026-11-29); fam_ci still computes goal_setting geometry components")}
    # STRATEGIC: strategic_family.py (card: in full, never PAUSED).  fam_ci's own strategic block still says PAUSED (2026-09-19): stale, ignored, recorded.
    st = json.loads((fam_dir / "strategic" / f"strategic_{arm}.json").read_text())
    pv = st["paired_vs_base"][f"{arm}_minus_{base}"]
    sdel, sadv = {}, []
    for pth, e in _walk_deltas(pv):
        nm = pth.strip("/").replace("/", ".")
        sdel[nm] = e
        ndelta += 1
        zero += int(_is_zero(e))
        if _delta_adverse(nm, e, P):
            sadv.append(nm)
    out["families"]["STRATEGIC"] = {"source": "strategic_family.py (unpaused 2026-11-16)", "present": bool(sdel) and st.get("gates", {}).get("G_COUNTS", {}).get("ok") is True,
                                    "n_tokens": st["tokens"]["n"], "n_logs": st["tokens"]["n_logs"], "estimator": st["estimator"], "n_components": len(sdel),
                                    "separated_worse": sadv, "paired_deltas": sdel,
                                    "fam_ci_strategic_block": str((tr.get("strategic") or {}).get("status", "absent")) + " (STALE 2026-09-19 pause text inside fam_ci; ignored, never reported as the strategic result)"}
    out["n_deltas"], out["n_deltas_exactly_zero_with_CI_0_0"] = ndelta, zero
    out["none_worse_on_binding_components"] = not any(v["separated_worse"] for v in out["families"].values())
    out["all_four_present"] = all(v["present"] for v in out["families"].values())
    return out


def confirm(wdir, fam_name, tip, out_dir=None, *, tol=TOL):
    wdir = Path(wdir)
    P = _load_p5c(tip)
    pk = dict(np.load(wdir / "seams" / "picks.npz", allow_pickle=False))
    info = json.loads((wdir / "seams" / "seams_info.json").read_text())
    table = load_table_rows()
    rows, errs = read_pass_rows(str(wdir / fam_name / "pass" / "rows_s*.jsonl"))
    ct = ctrl_t(rows, pk, table, tol)
    ct["harness_row_errors"] = errs
    ct["regression_control"] = ctrl_t_red(rows, pk, table, tol)
    fams = {a: families_report(wdir / fam_name, a, P) for a in ("VA", "VAr")}
    va = fams["VA"]
    n_win = va["window"]["n_tokens"]
    full_pop = bool(n_win == N_FULL and info["full_navtest"] and not va["families"]["TACTICAL"]["command_adherence"].get("rehearsal"))
    ok = bool(full_pop and va["all_four_present"] and va["none_worse_on_binding_components"])
    fr = {"guard_arm": "VA (the family guard binds on VA; VA-r is reported)", "all_present_none_worse": ok, "full_population": full_pop, "window_n_tokens_famci": n_win,
          "all_four_present_VA": va["all_four_present"], "none_worse_VA": va["none_worse_on_binding_components"], "VA": va, "VAr_reported": fams["VAr"],
          "pooled": False, "tier": "T1 open loop NAVSIM, executed_tracked frame"}
    res = {"tool": "vagt_confirm/1", "card_sha256": V.CARD_SHA, "CTRL-T": ct, "families": fr, "time_shifted_45": shifted_subset(pk, table), "seams_info": info,
           "evidence": "MEASURED on this run" + ("" if full_pop else "; SMOKE / SUBSET: nothing here may be quoted as a result")}
    out = Path(out_dir or wdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "CONFIRM.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    ext = {}
    if ct["status"] in ("PASS", "FAIL"):
        ext["CTRL-T"] = ct["status"]          # PARTIAL / PENDING are OMITTED: the read driver reads any non-PASS value in --external as a failed control
    (out / "external_ctrl_t.json").write_text(json.dumps(ext, indent=1))
    (out / "families_for_read.json").write_text(json.dumps({"all_present_none_worse": ok, "full_population": full_pop, "window_n_tokens": n_win, "guard_arm": "VA"}, indent=1))
    return res




# ================================================================================================================== selection quality (TACTICAL, REQUIRED: MM ruling 2026-11-29)
SELQ_TABLE_NAMES = {"C1pick": "C1", "VA": "VA", "VAr": "VA_r"}


def build_selq_tables(wdir):
    """eval/selection_quality.py `table` form, built from C1's BANKED 64 harness columns (NT_TABLES: tr[metric][64] per token, the pinned harness' tracked scores of
    every one of C1's 64 proposals) instead of re-scoring 64 single-proposal seams (4-6 h).  Valid for every arm because VA and VA-r select among C1's own 64
    proposals: the per-proposal PDMS matrix is the same for all arms and only `pick` differs (checked: seam poses == proposals[pick] in build_seams).
    ONE matrix, three pick vectors -> selq_{C1pick,VA,VAr}.npz (token, log, pdms [N,64] 0..1, pick, sub, valid)."""
    wdir = Path(wdir)
    pk = dict(np.load(wdir / "seams" / "picks.npz", allow_pickle=False))
    table = load_table_rows()
    toks = pk["token"].astype(str)
    pdms = np.array([table[t]["tr"]["pdms"] for t in toks], np.float64)
    if pdms.shape != (len(toks), 64) or not np.isfinite(pdms).all():
        raise SystemExit("REFUSED: banked per-proposal pdms not [N,64] finite")
    logs = np.array([table[t]["log"] for t in toks])
    sub = np.stack([np.array([table[t]["tr"][m] for t in toks], np.float64) for m in ("nc", "dac", "ddc", "ep", "ttc", "c")], -1)
    sd = wdir / "selq"
    sd.mkdir(parents=True, exist_ok=True)
    shas = {}
    for lab, k in SELQ_TABLE_NAMES.items():
        np.savez(sd / f"selq_{lab}.npz", token=toks, log=logs, pdms=pdms, sub=sub, valid=np.ones(pdms.shape, bool), pick=pk[k].astype(np.int64))
        shas[lab] = _sha(sd / f"selq_{lab}.npz")
    info = {"n_tokens": int(len(toks)), "source": [str(f) for f in V.NT_TABLES], "source_sha256": [_sha(f) for f in V.NT_TABLES], "table_sha256": shas,
            "why_one_matrix_is_valid_for_all_arms": "VA / VA-r pick among C1's own 64 proposals (seam poses == proposals[pick], checked); the proposals and their harness scores do not depend on the arm"}
    (sd / "selq_info.json").write_text(json.dumps(info, indent=1))
    return info


def run_tactical_selq(wdir, fam_name, tip, arm, *, python=None, subset_ok=False):
    """p5c_tactical.py with the role mapping of run_fam_chain_ds.sh (C1 = arm, C0 = C1pick, base = the other arm) PLUS --selq for all three roles -> <fam>/tactical_selq/."""
    import subprocess
    wdir = Path(wdir)
    other = "VAr" if arm == "VA" else "VA"
    ev = Path(tip) / "TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/eval"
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


def selq_deltas(wdir, arm, n_boot=V.N_BOOT):
    """paired log-cluster bootstrap (the read driver's Boot, same windows) of arm - C1pick on the selection-quality quantities, x100.
    actual PDMS (higher better), regret = best_of_64 - actual (lower better), top1 = pick is a best proposal (higher), zeroed = pick scores 0 (lower)."""
    wdir = Path(wdir)
    a, c = (np.load(wdir / "selq" / f"selq_{x}.npz", allow_pickle=False) for x in (arm, "C1pick"))
    pd, logs = a["pdms"], [str(x) for x in a["log"]]
    ar = np.arange(len(pd))
    pa, pc = pd[ar, a["pick"]] * 100, pd[ar, c["pick"]] * 100
    best = pd.max(1) * 100
    B = V.Boot(logs)
    top = lambda p: (np.isclose(pd[ar, p], pd.max(1))).astype(float) * 100  # noqa: E731
    items = {"actual_pdms_x100": (pa - pc, "higher"), "regret_x100": ((best - pa) - (best - pc), "lower"), "top1_rate_x100": (top(a["pick"]) - top(c["pick"]), "higher"),
             "zeroed_rate_x100": ((pa == 0).astype(float) * 100 - (pc == 0).astype(float) * 100, "lower")}
    out = {}
    for k, (v, d) in items.items():
        ci = B.ci(v)
        lo, hi = ci["lo"], ci["hi"]
        out[k] = {"point": ci["point"], "ci95": [lo, hi], "direction": d, "adverse": bool(hi < 0) if d == "higher" else bool(lo > 0)}
    return out


def cmd_text(out, tip, smoke=50):
    return "\n".join([
        f"PYT=C:/Users/Admin/venvs/tanitad/Scripts/python.exe; OUT={out}; TIP={tip}; export CUDA_VISIBLE_DEVICES=-1",
        "# 0. tip export (read-only on the mirror; ~330 MB real data; delete after the run):",
        'PK="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"; mkdir -p $TIP',
        'git -C C:/Users/Admin/tanitad-push -c core.autocrlf=false archive origin/agent/arch-inf-20260803 stack/tanitad taniteval "$PK/eval" "$PK/refe" "$PK/raw/2026-11-12-instruments/fam_ci" "$PK/raw/2026-11-28-datascale/run_fam_chain_ds.sh" | tar -x -C $TIP --exclude=taniteval/results',
        "# 1. seams (needs the read driver's picks_navtest.npz)",
        f"$PYT E:/Projects/TanitAD-artifacts/vagt/confirm/vagt_confirm.py seams --picks $OUT/picks_navtest.npz --out $OUT/confirm",
        "# 2. SMOKE first, then full (CPU only, <= 2 scoring processes; the full run scores 12,146 tokens x 3 arms: hours, UNVERIFIED cost)",
        f'SMOKE={smoke} bash "$TIP/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/raw/2026-11-28-datascale/run_fam_chain_ds.sh" $OUT/confirm $TIP VA VAr',
        f'bash "$TIP/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/raw/2026-11-28-datascale/run_fam_chain_ds.sh" $OUT/confirm $TIP VA VAr',
        "# 2b. selection quality (REQUIRED, blocking): tables from C1's banked 64 harness columns + p5c_tactical --selq (seconds, CPU)",
        "$PYT E:/Projects/TanitAD-artifacts/vagt/confirm/vagt_confirm.py selq --dir $OUT/confirm --fam fam --tip $TIP   # add --smoke --fam fam_smoke50 for the smoke",
        "# 3. confirm (full)",
        "$PYT E:/Projects/TanitAD-artifacts/vagt/confirm/vagt_confirm.py confirm --dir $OUT/confirm --fam fam --tip $TIP --out $OUT/confirm",
        "# 4. re-run the read with the two files",
        "... vagt_check_run.py read <as before> --external $OUT/confirm/external_ctrl_t.json --families $OUT/confirm/families_for_read.json   (merge other external gate results into the same --external file)",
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
    h.add_argument("--out", default="<read out dir>")
    h.add_argument("--tip", default="<tip>")
    q = sp.add_parser("selq")
    q.add_argument("--dir", required=True)
    q.add_argument("--fam", default="fam")
    q.add_argument("--tip", required=True)
    q.add_argument("--python", default=None, help="python with numpy (default: this one)")
    q.add_argument("--smoke", action="store_true", help="pass --subset-ok to p5c_tactical (rehearsal flag), as run_fam_chain_ds.sh does under SMOKE")
    sp.add_parser("shifted")
    x = ap.parse_args(argv)
    if x.cmd == "seams":
        print(json.dumps(build_seams(x.picks, x.out, allow_subset=x.allow_subset)))
    elif x.cmd == "confirm":
        r = confirm(x.dir, x.fam, x.tip, x.out)
        print(json.dumps({"CTRL-T": r["CTRL-T"]["status"], "all_present_none_worse": r["families"]["all_present_none_worse"], "full_population": r["families"]["full_population"]}))
    elif x.cmd == "cmd":
        print(cmd_text(x.out, x.tip))
    elif x.cmd == "selq":
        print(json.dumps(build_selq_tables(x.dir)))
        for arm in ("VA", "VAr"):
            run_tactical_selq(x.dir, x.fam, x.tip, arm, python=x.python, subset_ok=x.smoke)
    elif x.cmd == "shifted":
        import subprocess
        subprocess.check_call([sys.executable, str(HERE / "shifted_list.py"), str(SHIFT_JSON)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
