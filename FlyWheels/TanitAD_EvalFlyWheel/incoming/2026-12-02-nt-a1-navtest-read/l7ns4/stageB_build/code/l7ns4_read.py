#!/usr/bin/env python3
"""l7ns4_read -- L7-NS-4 Stage A reader (PREREG_L7NS4_TRAINHEAD.md sec. 8, 9.1, 10, 11).  NOT to be run before the card is sealed.

Pure functions (tested) + ``main`` that assembles ``L7NS4A_VERDICT.json``.  It REFUSES to draw an outcome while any sec. 10 control is missing or FAILED (outcome INVALID).
Tier stamp: "T1-family NAVSIM v1.1 PDMS, non-reactive open loop"; in-pool = navtrain TRAIN tokens (a diagnostic, never a driving number); held-out = the navtrain selection sample.
Estimator: paired log-cluster bootstrap (B 2000, seed 0) -- "would another draw of LOGS say this"; training variance = |G(seed0) - G(seed1)| (F_train), inference variance =
|G(s0) - G(s1)| (F_inf, sample only; the bank holds s0 fans only so in-pool reads carry NO inference floor).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import l7ns4_data as D  # noqa: E402
import l7ns4_head as H  # noqa: E402
import l7ns4_stats as ST  # noqa: E402

TIER = "T1-family NAVSIM v1.1 PDMS, non-reactive open loop"
HGB_BLOB = "fb9baeb26bd293cf3a40f93319b750bd43961d2f"        # git blob of l7ns3/code/l7ns3_bankcv.py at the landing commit 3f8559a1 (MM decision 2)
CONTROLS = ("C-ID", "C-MASK", "C-FAN", "C-FORM", "C-RED", "C-UNTR", "C-REACH", "C-FOLD", "C-LEAKIN")
CV_MIN_G, HO_MIN_G = 2.0, 1.0


def git_blob_sha1(path: str) -> str:
    data = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def pin_hgb(path: str) -> dict:
    """MM decision 2: the A-CV (c) comparator is the code blob of l7ns3_bankcv.py at the landing commit.  A different file is REFUSED."""
    got = git_blob_sha1(path)
    return {"path": path, "git_blob_sha1": got, "pinned": HGB_BLOB, "ok": got == HGB_BLOB}


# --------------------------------------------------------------------------------------------------------------------- controls (pure)
def c_id(pdms16: np.ndarray, own_pos: np.ndarray, valid16: np.ndarray) -> dict:
    """m = +inf must pick own on EVERY token: G == 0.0 exactly."""
    pos = H.pick_positions(np.random.default_rng(0).random(pdms16.shape), valid16, float("inf"), own_pos)
    ar = np.arange(len(pos))
    g = 100.0 * (pdms16[ar, pos] - pdms16[ar, own_pos])
    return {"pass": bool(float(g.mean()) == 0.0 and float(np.abs(g).max()) == 0.0), "G": float(g.mean())}


def c_form(Y: np.ndarray, valid: np.ndarray, own_pos: np.ndarray, k_pick: int, h_top: float, logs, ci) -> dict:
    """Aggregator on the TRUE sub-scores reproduces PDMS within 1e-6 on every valid row; the ORACLE-TERMS arm (true sub-scores as predictions, m = 0) reaches >= 0.8 x H_top16."""
    S = H.expected_pdms(Y[..., :5].astype(np.float64))
    err = float(np.abs(S - Y[..., 6])[valid].max())
    pos = H.pick_positions(S[:, :k_pick], valid[:, :k_pick], 0.0, own_pos)
    d = ST.term_deltas(Y[:, :k_pick], pos, own_pos)
    g = ST.boot_mean(d["pdms"], logs, ci)
    return {"pass": bool(err <= 1e-6 and g["mean"] >= 0.8 * h_top), "max_abs_err": err, "oracle_terms_G": g["mean"], "H_top16": float(h_top), "bar": 0.8 * float(h_top)}


def c_red(cv_select_red: dict) -> dict:
    """The sec. 7 rule on the permuted arm chooses identity (no eligible cell); the m = 0 last-epoch G_cv has CI-hi < 0."""
    tab = cv_select_red["full_table"]
    last = max(c["epoch"] for c in tab)
    c0 = [c for c in tab if c["epoch"] == last and c["m"] == 0.0][0]
    return {"pass": bool(cv_select_red["full_bank_cell"] is None and c0["hi"] is not None and c0["hi"] < 0), "cell": cv_select_red["full_bank_cell"], "last_epoch_m0": c0}


def c_untr(S0: np.ndarray, valid16: np.ndarray, Y16: np.ndarray, own_pos: np.ndarray, logs, ci) -> dict:
    """Head at initialisation, m = 0: G_cv CI-hi < 0 (a random head inside the top-16 is worse than A1's own pick)."""
    pos = H.pick_positions(S0[:, :Y16.shape[1]], valid16, 0.0, own_pos)
    g = ST.eval_cell(Y16, pos, own_pos, logs, ci, terms=False)
    return {"pass": bool(g["hi"] is not None and g["hi"] < 0), **g}


# --------------------------------------------------------------------------------------------------------------------- bars (pure)
def a_cv_bars(G: dict, lo: dict, F_train: float, paired_hgb: dict, guard_ok: dict) -> dict:
    """G, lo, guard_ok, paired_hgb[seed] = {'lo': CI-lo of G(A-SUB) - G(HGB)}; seeds (0, 1)."""
    a = all(lo[s] is not None and lo[s] > 0 for s in (0, 1))
    b = min(G[0], G[1]) >= max(CV_MIN_G, 2.0 * F_train)
    c = all(paired_hgb[s]["lo"] is not None and paired_hgb[s]["lo"] > 0 for s in (0, 1))
    d = all(guard_ok[s] for s in (0, 1))
    return {"a": bool(a), "b": bool(b), "c": bool(c), "d": bool(d), "all": bool(a and b and c and d), "F_train": F_train}


def a_ho_bars(cells: dict, F_train: dict, F_inf: dict, guard_ok_train0: dict) -> dict:
    """cells[(train_seed, inf_seed)] = {'G','lo'}; F_train[inf_seed], F_inf[train_seed]; guard on the training-seed-0 cells (both inference seeds)."""
    ok = True
    rows = {}
    for (ts, ins), c in cells.items():
        floor = 2.0 * max(F_train[ins], F_inf[ts])
        r = {"G": c["G"], "lo": c["lo"], "ge_1": c["G"] >= HO_MIN_G, "lo_pos": c["lo"] is not None and c["lo"] > 0, "gt_2floor": c["G"] > floor, "floor2": floor}
        r["ok"] = bool(r["ge_1"] and r["lo_pos"] and r["gt_2floor"])
        ok &= r["ok"]
        rows[f"train{ts}_inf{ins}"] = r
    guard = all(guard_ok_train0[i] for i in (0, 1))
    return {"cells": rows, "guard_ok": bool(guard), "all": bool(ok and guard)}


def draw_outcome(controls: dict, cv: dict, ho: dict) -> dict:
    """Sec. 9.1 precedence: INVALID (a control missing or FAILED) > A-PASS > A-CV-ONLY > A-TARGET-NULL > A-ADVERSE > A-FAIL."""
    bad = [c for c in CONTROLS if c not in controls or not controls[c].get("pass")]
    if bad:
        return {"outcome": "INVALID", "failing_or_missing_controls": bad, "next": "fix under a dated amendment, re-read; no bar moves"}
    if cv["all"] and ho["all"]:
        o, nxt = "A-PASS", "the A head is the fallback navtest candidate (sec. 12); Stage B runs"
    elif cv["all"]:
        o, nxt = "A-CV-ONLY", "Stage B runs; the transfer gap is carried as B's B-CV-ONLY branch"
    elif cv["a"] and cv["b"] and cv["d"] and not cv["c"]:
        o, nxt = "A-TARGET-NULL", "the target is not the lever on frozen q; Stage B runs"
    elif not cv["d"]:
        o, nxt = "A-ADVERSE", "Hydra W re-weighting (sec. 9.3) on A's OOF table, CPU only, then Stage B"
    else:
        o, nxt = "A-FAIL", "Stage B runs"
    return {"outcome": o, "next": nxt, "forbidden_reading": "a G that clears its bar while the guard fails is NOT a pass; a sample pass with a CV failure is NOT a pass"}


FAMILIES = {"LONGITUDINAL": "see the paired families tool output (distance keeping UNAVAILABLE, n 0: no lead-agent track on the NAVSIM bridge)",
            "LATERAL": "see the paired families tool output", "TACTICAL": "selection quality: G / H_top16, picks changed, rescued gated tokens, per-term within-token AUC on the top-16",
            "STRATEGIC": "UNAVAILABLE (NAVSIM scores no strategic decision, A1 runs --no-strategic; n 0)"}


def per_term_auc_top16(P: np.ndarray, Y16: np.ndarray, valid16: np.ndarray) -> dict:
    """Within-token AUC of each pick term's predicted probability vs its binary label (label >= 0.999 = 1) on the top-16; tokens with one class skipped."""
    out = {}
    for j, t in enumerate(H.PICK_TERMS):
        aucs = []
        for p, y, v in zip(P[..., j], Y16[..., j], valid16):
            p, y = p[v], (y[v] >= 0.999)
            if y.all() or (~y).all():
                continue
            r = np.argsort(np.argsort(p)) + 1.0
            n1, n0 = int(y.sum()), int((~y).sum())
            aucs.append((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
        out[t] = {"mean_auc": (float(np.mean(aucs)) if aucs else None), "n_tokens": len(aucs)}
    return out


# --------------------------------------------------------------------------------------------------------------------- held-out (pure given arrays)
def ho_cell(cfg, states_by_epoch: dict, cell, X, valid, Y16, own_pos, logs, ci) -> dict:
    """One (train seed x inference seed) held-out cell: the full-bank model at the CV-selected epoch, pick with margin m; ``cell`` None = identity (the arm IS A1)."""
    if cell is None:
        pos = own_pos.copy()
        P = None
    else:
        e, m = cell
        P = H.predict_probs(H.build_model(cfg, states_by_epoch[e]), X)
        pos = H.pick_positions(H.scores_from_probs(cfg, P)[:, :cfg.k_pick], valid[:, :cfg.k_pick], m, own_pos)
    g = ST.eval_cell(Y16, pos, own_pos, logs, ci)
    g["pos"] = pos
    g["auc_top16"] = per_term_auc_top16(P[:, :cfg.k_pick], Y16, valid[:, :cfg.k_pick]) if P is not None and cfg.arm != "a-pdms" else None
    return g


def run_families(picks_dir: str, out_dir: str, py: str) -> dict:
    """Beside item, never deciding: the package's paired families tool on the DEV-BOX sample fans (devfam.py, picks_train0_s{0,1}.npz).  UNVERIFIED wiring for L7-NS-4."""
    devfam = os.environ.get("L7NS_DEVFAM", "E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns2_build/devfam/devfam.py")
    cmd = [py, devfam, "--py", py, "--picks-dir", picks_dir, "--out-dir", out_dir, "--seeds", "s0,s1"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return {"rc": r.returncode, "tail": (r.stdout or r.stderr)[-600:], "families": FAMILIES}


def _side(fan_path, q_path, scores_dir, token_doc, cfg, label):
    """One evaluation side -> top-K structure with TRUE labels (labels are used for scoring only)."""
    R2, FH = D.kit()
    token_log = {str(k): v for k, v in token_doc["token_log"].items()}
    side = R2._load_side(fan_path, q_path, scores_dir, token_log, False, label)
    fan = side["fan"]
    keep = D.e9_survivors(fan)
    idx, valid = D.topk_indices(np.asarray(fan[cfg.rank_key], np.float64), keep, cfg.k_train)
    sel = np.asarray(fan["sel_idx"], np.int64)
    hit = idx == sel[:, None]
    if not hit[:, :cfg.k_pick].any(1).all():
        raise SystemExit(f"REFUSED: {label}: own pick outside the top-{cfg.k_pick}")
    L = D.labels_array(side["sub"])
    return dict(side=side, fan=fan, idx=idx, valid=valid, sel=sel, own_pos=hit.argmax(1), L=L, Y=D.gather(L, idx), logs=list(side["logs"]), tokens=side["tokens"],
                X=D.build_features_topk({k: np.asarray(v) for k, v in fan.items() if k not in ("arm", "n_candidates")}, side["q"], idx))


def main(argv=None) -> int:
    import torch
    import l7ns4_train_a as TA
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a_ in ("--run-dir", "--redump-dir", "--bank-scores", "--bank-tokens", "--navsim-ci", "--sample-tokens", "--sample-scores-s0", "--sample-scores-s1", "--hgb-picks",
               "--hgb-code", "--control-json", "--out", "--py"):
        ap.add_argument(a_, required=True)
    ap.add_argument("--seal-sha256", required=True, help="sha256 of the SEALED card; refused if empty")
    a = ap.parse_args(argv)
    if len(a.seal_sha256) != 64:
        raise SystemExit("REFUSED: no sealed-card sha256")
    os.makedirs(a.out, exist_ok=True)
    R2, FH = D.kit()
    R2.R0._ensure_taniteval_importable(a.navsim_ci)
    ci = FH.load_navsim_ci(a.navsim_ci)
    rd = a.run_dir
    cfgs = {}
    for arm, sd in (("a-sub", 0), ("a-sub", 1), ("a-pdms", 0), ("a-pdms", 1), ("a-red", 0)):
        rec = json.load(open(f"{rd}/run_record_{arm}_s{sd}.json"))
        if not rec.get("token"):
            raise SystemExit(f"REFUSED: run_record_{arm}_s{sd} carries no gate token (a bypassed smoke run is never read)")
        cfgs[(arm, sd)] = H.HeadCfg.from_dict({k: (list(v) if isinstance(v, tuple) else v) for k, v in rec["cfg"].items()})
    cfg0 = cfgs[("a-sub", 0)]
    tdoc = json.load(open(a.bank_tokens, encoding="utf-8"))
    bank = _side(f"{a.redump_dir}/bank/fan_R8_LEGAL.npz", f"{a.redump_dir}/bank/q_R8_LEGAL.npz", a.bank_scores, tdoc, cfg0, "bank")
    logs, T = bank["logs"], len(bank["tokens"])
    fold = D.fold_of_logs([str(x) for x in tdoc["log_names"]], logs)
    sdoc = json.load(open(a.sample_tokens, encoding="utf-8"))
    D.assert_fold_disjoint(fold, logs)
    sample_logs = set(sdoc["token_log"].values())
    D.assert_logs_disjoint_from(logs, sample_logs, "the selection sample")
    kp = cfg0.k_pick
    Y16, own, valid16 = bank["Y"][:, :kp], bank["own_pos"], bank["valid"][:, :kp]
    pin = pin_hgb(a.hgb_code)
    hz = np.load(a.hgb_picks)
    ar = np.arange(T)
    pd = bank["L"][..., 6]
    out = {"tier": TIER, "seal_sha256": a.seal_sha256, "hgb_pin": pin, "estimator": "paired log-cluster bootstrap, B 2000, seed 0 (would another draw of LOGS say this)"}
    G, lo, gok, paired, cvres = {}, {}, {}, {}, {}
    for sd in (0, 1):
        o = np.load(f"{rd}/oof_nested_a-sub_s{sd}.npz")
        pos = o["pos_nested"]
        cvres[sd] = ST.eval_cell(Y16, pos, own, logs, ci)
        G[sd], lo[sd], gok[sd] = cvres[sd]["gain"], cvres[sd]["lo"], cvres[sd]["guard_ok"]
        gap_sub = 100.0 * (pd[ar, o["pick"]] - pd[ar, bank["sel"]])
        gap_hgb = 100.0 * (pd[ar, hz[f"pick_train{sd}"]] - pd[ar, bank["sel"]])
        paired[sd] = ST.boot_mean(gap_sub - gap_hgb, logs, ci)
    F_train_cv = abs(G[0] - G[1])
    cv = a_cv_bars(G, lo, F_train_cv, paired, gok)
    out["A_CV"] = {"G_cv": cvres, "paired_vs_hgb": paired, "bars": cv}
    # attribution arm (reported, not a bar) and held-out
    out["A_PDMS_G_cv"] = {sd: ST.eval_cell(Y16, np.load(f"{rd}/oof_nested_a-pdms_s{sd}.npz")["pos_nested"], own, logs, ci) for sd in (0, 1)}
    ctl = json.load(open(a.control_json))
    sel_json = {sd: json.load(open(f"{rd}/cv_select_a-sub_s{sd}.json")) for sd in (0, 1)}
    hot = {}
    sample_side = {}
    for ins, (arm_file, sc) in enumerate((("sample_s0/fan_R8_LEGAL.npz", a.sample_scores_s0), ("sample_s1/fan_R8_LEGAL_s1.npz", a.sample_scores_s1))):
        sample_side[ins] = _side(f"{a.redump_dir}/{arm_file}", f"{a.redump_dir}/{arm_file.replace('fan_', 'q_')}", sc, sdoc, cfg0, f"sample_s{ins}")
    for ts in (0, 1):
        cfg = cfgs[("a-sub", ts)]
        states = {e: torch.load(f"{rd}/models/full_a-sub_s{ts}_e{e}.pt") for e in cfg.saved_epochs}
        cell = sel_json[ts]["full_bank_cell"]
        cell = tuple(cell) if cell is not None else None
        for ins in (0, 1):
            S = sample_side[ins]
            hot[(ts, ins)] = ho_cell(cfg, states, cell, S["X"], S["valid"], S["Y"][:, :kp], S["own_pos"], S["logs"], ci)
    Ft = {ins: abs(hot[(0, ins)]["gain"] - hot[(1, ins)]["gain"]) for ins in (0, 1)}
    Fi = {ts: abs(hot[(ts, 0)]["gain"] - hot[(ts, 1)]["gain"]) for ts in (0, 1)}
    ho = a_ho_bars({k: {"G": v["gain"], "lo": v["lo"]} for k, v in hot.items()}, Ft, Fi, {i: hot[(0, i)].get("guard_ok", True) for i in (0, 1)})
    out["A_HO"] = {"bars": ho, "F_train": Ft, "F_inf": Fi, "cells": {f"train{k[0]}_inf{k[1]}": {kk: vv for kk, vv in v.items() if kk != "pos"} for k, v in hot.items()}}
    for (ts, ins), v in hot.items():
        S = sample_side[ins]
        np.savez(f"{a.out}/picks_train{ts}_s{ins}.npz", token=np.asarray(S["tokens"]), pick_idx=S["idx"][np.arange(len(S["idx"])), v["pos"]], sel_idx=S["sel"])
    # controls: computed here + read from the re-dump / gate records
    h_top = float(100.0 * (Y16[..., 6].max(1) - Y16[ar, own, 6]).mean())
    controls = dict(ctl)
    controls["C-ID"] = c_id(Y16[..., 6], own, valid16)
    controls["C-FORM"] = c_form(bank["Y"], bank["valid"], own, kp, h_top, logs, ci)
    controls["C-RED"] = c_red(json.load(open(f"{rd}/cv_select_a-red_s0.json")))
    o0 = np.load(f"{rd}/oof_nested_a-sub_s0.npz")
    controls["C-UNTR"] = c_untr(o0["S_outer_e0"], valid16, Y16, own, logs, ci)
    for k in ("C-MASK", "C-FAN"):
        recs = [json.load(open(f"{a.redump_dir}/{d}/{'C_MASK' if k == 'C-MASK' else 'C_FAN'}.json")) for d in ("bank", "sample_s0", "sample_s1")]
        controls[k] = {"pass": bool(all(r["pass"] if k == "C-MASK" else r["pass_bit_exact"] for r in recs)), "datasets": recs}
    controls["C-FOLD"] = {"pass": True, "logs_per_fold": [len({l for l, f in zip(logs, fold) if f == k}) for k in range(5)]}
    out["controls"] = controls
    out["H_top16_bank"] = h_top
    out["outcome"] = draw_outcome(controls, cv, ho)
    out["families"] = run_families(a.out, a.out + "/families", a.py) if out["outcome"]["outcome"] != "INVALID" else {"status": "NOT RUN (INVALID)"}
    json.dump(out, open(f"{a.out}/L7NS4A_VERDICT.json", "w"), indent=1, default=str)
    print("ZZL7NS4A_VERDICT", out["outcome"]["outcome"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
