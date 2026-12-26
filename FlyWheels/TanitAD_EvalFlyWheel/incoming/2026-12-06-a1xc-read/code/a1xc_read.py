#!/usr/bin/env python3
"""a1xc_read -- the dev-box reader of the A1X-C read (PREREG_NT_DECIDE_AMENDMENT2 + AMENDMENT3). Thin layer over A1's own reader.

It RE-IMPLEMENTS NO ESTIMATOR AND NO VERDICT TABLE. It imports A1's pinned instruments from the sibling folder
``../2026-12-02-nt-a1-navtest-read/code`` (``x2_read.py`` md5 f1ee014d..., ``nt_decide_rules.py`` md5 b1ee739c..., both LF-normalised md5; it
REFUSES on any other bytes), so the estimator is exactly A1's: ``navsim_bars8.pair_record`` -> ``paired_log_cluster_bootstrap``,
single-stage, B 2000, seed 0, cluster log_name, sensitivity nuplan_drive, >= 8 clusters.

    python a1xc_read.py select --sample-scores <X4C>/sample --incumbent-scores <A1 selection_pod dir> --out SELECTION_A1XC.json
    python a1xc_read.py read   --inputs navtest_inputs.json.gz --a1x-s0 .. --a1x-s1 .. --a1-s0 .. --a1-s1 .. --a0-s0 .. --a0-s1 ..
                               --selection SELECTION_A1XC.json --r2 apply|raw --out-dir OUT

`select` = Amendment 2 "Selection and plateau" (4 new EMA + the A1 incumbent; RAW beside, never chosen; F_inf,X; the extension plateau).
`read`   = Amendment 2 "Navtest read and outcome": P_X, 4.1 re-applied with the extension plateau, paired A1X - A0 (the DATA clause), the paired
           A1X - A1 delta beside, the 4.2 split, controls with known values. REFUSES if `select` chose the incumbent (no navtest read exists then).
The four metric families are NOT produced here: RUNBOOK step 8 (paired_families_navsim.py, as A1's step 11). STRATEGIC reads UNAVAILABLE, n = 0.
Tier of every number: T1-family, NAVSIM v1.1 PDMS, non-reactive open loop, backend B_POD (RTX A5000 roll, pod CPU scorer).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import a1xc_rules as AR  # noqa: E402

A1_READ_REL = os.path.join("..", "..", "2026-12-02-nt-a1-navtest-read", "code")
PINS = {"x2_read.py": "f1ee014dfba9c1b9aec1318c3e39fed8", "nt_decide_rules.py": "b1ee739c85bfebb197bafabc3fdbe7f4"}
TIER = "T1-family, NAVSIM v1.1 PDMS, non-reactive open loop, backend B_POD (RTX A5000 CUDA roll, pod CPU scorer; never closed loop)"
SCHEMA = "a1xc_selection/1"
# Known navtest values of A1 and A0 on B_POD: raw `results/x2_pod/` of the A1 read (X2_VERDICT.json, README table). MEASURED, x100.
A1_NAVTEST = {"s0": 83.3449, "s1": 83.2153}
A0_NAVTEST = {"s0": 70.0815, "s1": 70.2211}
KNOWN_TOL = 5e-4


class A1XCRefusal(RuntimeError):
    pass


def _md5_lf(path: str) -> str:
    return hashlib.md5(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()


def load_a1_read(code_dir: str = ""):
    d = os.path.abspath(code_dir or os.environ.get("A1READ_CODE", "") or os.path.join(HERE, A1_READ_REL))
    for f, want in PINS.items():
        p = os.path.join(d, f)
        if not os.path.exists(p):
            raise A1XCRefusal(f"A1's instrument not found: {p} (pass --a1read-code or set A1READ_CODE)")
        got = _md5_lf(p)
        if got != want:
            raise A1XCRefusal(f"{p}: md5 {got} != pinned {want}: this is not the estimator A1 was read with; refused")
    if d not in sys.path:
        sys.path.insert(0, d)
    import x2_read as X  # noqa: E402
    return X


def _sample_csv(sample_dir: str, label: str) -> str:
    for p in (os.path.join(sample_dir, "scores", label, label + ".csv"), os.path.join(sample_dir, label, label + ".csv")):
        if os.path.exists(p):
            return p
    return ""


def _read_pair(X, B, sample_dir, kind, step, ref, guards, require_counts):
    vals, toks = [], ref
    for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
        lbl = f"r8sel_{kind}{step}_{arm}"
        path = _sample_csv(sample_dir, lbl)
        if not path:
            return None, toks
        df = X.read_arm(B, path, lbl, toks, require_counts=require_counts, guards=guards)
        toks = set(df.index) if toks is None else toks
        if len(df) != 2089:
            raise A1XCRefusal(f"{lbl}: {len(df)} rows, expected the registered 2,089")
        vals.append(round(100.0 * float(df["PDMS"].mean()), 4))
    return vals, toks


def select(sample_dir: str, incumbent_dir: str, a1read_code: str = "", require_counts: bool = True, bars8_path: str = "", ci_path: str = "",
           dry_standin: bool = False) -> dict:
    X = load_a1_read(a1read_code)
    B = X.load_bars8(bars8_path, ci_path)
    guards: dict = {}
    snaps, raw, ref = {}, {}, None
    for kind, store in (("ema", snaps), ("raw", raw)):
        for step in AR.STEPS_X:
            vals, ref = _read_pair(X, B, sample_dir, kind, step, ref, guards, require_counts)
            if vals is None:
                if kind == "ema":
                    raise A1XCRefusal(f"missing sample score r8sel_ema{step}_R8_LEGAL(_s1).csv under {sample_dir}")
                continue
            store[str(step)] = vals
    inc, ref = _read_pair(X, B, incumbent_dir, "ema", AR.INCUMBENT_STEP, ref, guards, require_counts) if incumbent_dir else (None, ref)
    ctrl = {}
    if inc is None:
        raise A1XCRefusal("the incumbent's banked sample CSVs (A1 EMA-12,478, both seeds) were not found: pass --incumbent-scores "
                          "(repo: 2026-12-02-nt-a1-navtest-read/results/selection_pod/scores)")
    inc_mean = (inc[0] + inc[1]) / 2.0
    ctrl["INCUMBENT_reads_89.5667"] = {"pass": bool(abs(inc_mean - AR.INCUMBENT_MEAN_QUOTED) <= AR.INCUMBENT_TOL
                                                    and all(abs(a - b) <= 1e-3 for a, b in zip(inc, AR.INCUMBENT_PDMS))),
                                       "read": inc, "mean": inc_mean, "known": {"pdms": list(AR.INCUMBENT_PDMS), "mean_quoted": AR.INCUMBENT_MEAN_QUOTED,
                                       "source": "Amendment 2 line 34; results/selection_pod/SELECTION.json"}}
    ctrl["identical_tokens_all_snapshots"] = {"pass": True, "n": 2089, "note": "read_arm refused any token-set difference"}
    bad = {k: v["status"] for k, v in guards.items() if v["status"] != "PASS"}
    ctrl["scorer_count_guards"] = {"pass": not bad, "n_guards": len(guards), "bad": bad}
    out = AR.select_a1xc(snaps, incumbent=inc)
    out.update({"schema": SCHEMA, "tier": TIER, "dry_standin": bool(dry_standin),
                "snaps": {"ema": snaps, "raw_reported_beside_never_chosen": raw}, "controls": ctrl, "count_guards": guards,
                "s1a_reading": AR.s1a_reading(out["plateau_holds"]),
                "status": "OK" if all(c["pass"] for c in ctrl.values()) else "STOPPED_CONTROL_FAILED"})
    if dry_standin:
        out["WARNING"] = "DRY RUN on STAND-IN data (A1's own snapshots relabelled). NOT A RESULT. Never quote."
    return out


def read(spec: dict, a1read_code: str = "") -> dict:
    X = load_a1_read(a1read_code)
    sel = json.load(open(spec["selection"], encoding="utf-8"))
    if sel.get("schema") != SCHEMA:
        raise A1XCRefusal(f"{spec['selection']} is not an a1xc selection (schema {sel.get('schema')!r})")
    if sel.get("status") != "OK":
        raise A1XCRefusal("the selection's controls did not pass: no navtest read (Amendment 2: the read runs after every control)")
    if not sel.get("navtest_read", False):
        raise A1XCRefusal(f"the selection chose the incumbent (EMA {sel.get('chosen_step')}): outcome NO-SAMPLE-GAIN, there is NO navtest read")
    if sel.get("dry_standin") and not spec.get("dry_standin"):
        raise A1XCRefusal("the selection is a DRY stand-in; pass --dry-standin to read it, and the result will be marked not-a-result")
    x2spec = {"inputs": spec["inputs"], "a1": spec["a1x"], "a0": spec["a0"], "prior": spec.get("prior"), "refe_p2": spec.get("refe_p2"),
              "stop": spec.get("stop"), "selection": {"F_inf": sel["F_inf"], "plateau_holds": sel["plateau_holds"], "plateau_gap": sel["plateau_gap"],
                                                       "plateau_threshold": sel["plateau_threshold"], "chosen_step": sel["chosen_step"],
                                                       "means": sel["means"]},
              "sample": spec.get("sample") or {}, "expect_n": spec.get("expect_n", 12146), "require_counts": spec.get("require_counts", True),
              "bars8_path": spec.get("bars8_path", ""), "ci_path": spec.get("ci_path", "")}
    res = X.read_x2(x2spec)
    B = X.load_bars8(spec.get("bars8_path", ""), spec.get("ci_path", ""))
    cfg = {**B.DEFAULT_CFG}
    ti = B.load_inputs(spec["inputs"])
    toks = sorted(ti.index)
    cl = [str(c) for c in ti.loc[toks]["log"]]
    expect = set(toks)
    guards: dict = {}
    req = spec.get("require_counts", True)
    A1 = {s: X.read_arm(B, spec["a1"][s], f"a1_{s}", expect, require_counts=req, guards=guards) for s in X.SEEDS}
    A1X = {s: X.read_arm(B, spec["a1x"][s], f"a1x_{s}", expect, require_counts=req, guards=guards) for s in X.SEEDS}
    A0 = {s: X.read_arm(B, spec["a0"][s], f"a0_{s}", expect, require_counts=req, guards=guards) for s in X.SEEDS}
    P = lambda df: round(100.0 * float(df.loc[toks]["PDMS"].mean()), 4)   # noqa: E731
    known = {}
    if not spec.get("dry_standin"):
        for nm, arms, want in (("A1", A1, A1_NAVTEST), ("A0", A0, A0_NAVTEST)):
            got = {s: P(arms[s]) for s in X.SEEDS}
            known[f"{nm}_navtest_reads_banked_value"] = {"pass": all(abs(got[s] - want[s]) <= KNOWN_TOL for s in X.SEEDS), "read": got, "known": want,
                                                         "source": "results/x2_pod/ of the A1 read (X2_VERDICT.json)"}
    res.setdefault("controls", {}).setdefault("checked", {}).update(known)
    if known and not all(c["pass"] for c in known.values()):
        res["status"] = "STOPPED_CONTROL_FAILED"
        res["failed_controls"] = list(res.get("failed_controls", [])) + [k for k, c in known.items() if not c["pass"]]
        res["verdict"] = None
        res["note"] = "a known-value control failed: no verdict is written (Amendment 2: each control must read its known value)"
    res["id"] = "A1XC_VERDICT"
    res["prereg"] = "PREREG_NT_DECIDE.md + AMENDMENT2 (A1X-C) + AMENDMENT3; verdict table = nt_decide_rules.verdict (unchanged)"
    res["tier"] = TIER
    res["selection_a1xc"] = {k: sel[k] for k in ("chosen_step", "chosen_mean", "F_inf", "plateau_gap", "plateau_threshold", "plateau_holds", "means")}
    if spec.get("dry_standin"):
        res["WARNING"] = "DRY RUN on STAND-IN data (A1 relabelled as A1X-C). NOT A RESULT. Never quote."
    if res["status"] != "OK":
        return res
    P_x = res["P"]
    oc = AR.outcome(res["rules_raw"], P_x, spec["r2"])
    pairs = {s: X._sep(B.pair_record(A1X[s], A1[s], toks, cl, cfg)) for s in X.SEEDS}
    mean_df = lambda fr: sum(f.loc[toks] for f in fr) / len(fr)   # noqa: E731
    pair_mean = X._sep(B.pair_record(mean_df([A1X[s] for s in X.SEEDS]), mean_df([A1[s] for s in X.SEEDS]), toks, cl, cfg))
    res["reader_labels_from_x2_read_ignore"] = {"verdict": res.get("verdict"), "needs_A1r_replicate": res.get("needs_A1r_replicate"),
                                                "note": "x2_read names its band 'A1r pending'; for A1X-C the registered outcome is a1xc_outcome"}
    res["a1xc_outcome"] = oc
    res["verdict"] = oc["outcome"]
    res["P_X"] = P_x
    res["P_X_definition"] = "A1X-C navtest PDMS x100, arm R8_LEGAL, mean over inference seeds 0 and 1 (Amendment 2 line 44)"
    res["A1_navtest_for_context"] = {s: P(A1[s]) for s in X.SEEDS} | {"mean": round((P(A1["s0"]) + P(A1["s1"])) / 2.0, 4)}
    res["paired_A1X_minus_A1_beside_never_deciding"] = {"per_inference_seed": pairs, "seed_mean_pairing": pair_mean,
                                                         "note": "interval answers another draw of LOGS only; training variance needs an A1X-C replicate"}
    res["s1a_reading"] = AR.s1a_reading(bool(sel["plateau_holds"]))
    res["r2_ruling_used"] = spec["r2"]
    res["count_guards_a1x_a1_a0"] = guards
    res["families"] = ("NOT PRODUCED HERE: RUNBOOK step 8 (paired_families_navsim.py). STRATEGIC = UNAVAILABLE, n = 0: the bridge runs with strategic_off "
                       "and A1X-C's strategic modules are on the zero-grad allow list (summary.json), so there is no trained strategic output to score")
    return res


def _jd(o):
    import numpy as np
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("select")
    s.add_argument("--sample-scores", required=True)
    s.add_argument("--incumbent-scores", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--dry-standin", action="store_true")
    r = sp.add_parser("read")
    r.add_argument("--inputs", required=True)
    for k in ("a1x-s0", "a1x-s1", "a1-s0", "a1-s1", "a0-s0", "a0-s1", "selection"):
        r.add_argument(f"--{k}", required=True)
    for k in ("prior-s0", "prior-s1", "stop", "refe-p2-s0", "refe-p2-s1", "sample-inputs", "sample-blind", "sample-chosen-s0", "sample-wrongtoken"):
        r.add_argument(f"--{k}", default="")
    r.add_argument("--r2", required=True, choices=("apply", "raw"), help="MM ruling on AMENDMENT_ACK_X2X3 R2 for A1X-C (no default)")
    r.add_argument("--dry-standin", action="store_true")
    r.add_argument("--out-dir", required=True)
    for p in (s, r):
        p.add_argument("--a1read-code", default="")
        p.add_argument("--bars8-path", default="")
        p.add_argument("--ci-path", default="")
        p.add_argument("--no-require-counts", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "select":
            res = select(a.sample_scores, a.incumbent_scores, a.a1read_code, not a.no_require_counts, a.bars8_path, a.ci_path, a.dry_standin)
            json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, default=_jd)
            print(json.dumps({k: res[k] for k in ("status", "chosen_step", "chosen_is_incumbent", "navtest_read", "F_inf", "plateau_holds")}))
            return 0 if res["status"] == "OK" else 3
        pair = lambda p: {"s0": getattr(a, p + "_s0"), "s1": getattr(a, p + "_s1")} if getattr(a, p + "_s0") else None   # noqa: E731
        spec = {"inputs": a.inputs, "a1x": pair("a1x"), "a1": pair("a1"), "a0": pair("a0"), "prior": pair("prior"), "refe_p2": pair("refe_p2"),
                "stop": a.stop or None, "selection": a.selection, "r2": a.r2, "dry_standin": a.dry_standin, "require_counts": not a.no_require_counts,
                "sample": {"inputs": a.sample_inputs, "blind": a.sample_blind, "chosen_s0": a.sample_chosen_s0, "wrongtoken": a.sample_wrongtoken},
                "bars8_path": a.bars8_path, "ci_path": a.ci_path}
        res = read(spec, a.a1read_code)
    except (A1XCRefusal, ValueError) as e:
        print(f"[a1xc_read] REFUSED: {e}", file=sys.stderr)
        return 2
    except Exception as e:   # noqa: BLE001  (x2_read.ReadRefusal lives in the pinned module; treat as a refusal)
        if type(e).__name__ == "ReadRefusal":
            print(f"[a1xc_read] REFUSED: {e}", file=sys.stderr)
            return 2
        raise
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, "A1XC_VERDICT.json")
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1, default=_jd)
    print(json.dumps({"verdict": res.get("verdict"), "status": res["status"], "P_X": res.get("P_X"), "out": path}))
    return 0 if res["status"] == "OK" else 3


if __name__ == "__main__":
    sys.exit(main())
