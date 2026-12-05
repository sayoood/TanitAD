#!/usr/bin/env python3
"""r9_pr_v1_rule.py -- the V1 rule evaluator of the SEALED PREREG_R9_PROGRESS_RESIDUAL (section 5, V1 table): V1-G / V1-M / V1-N.  Pure JSON in, JSON + md out.  NEW (V1 kit, 2026-12-05).

    python -I -X utf8 r9_pr_v1_rule.py --evidence V1_EVIDENCE.json --out-dir <dir>      rc 0 = V1-G | V1-M | V1-N decided; rc 1 = UNDEFINED / INCOMPLETE / INVALID; rc 2 = REFUSED

THE BAR LIVES HERE (:data:`O2_BAR`) AND NOWHERE ELSE.  Evidence is a CLOSED key set; an input carrying ``bars`` / ``thresholds`` / ``O2_bar`` is REFUSED.  Flags are RE-DERIVED from
the sealed readers' own delta / separated fields; a pre-computed verdict flag in the evidence is never trusted.

THE SEALED TABLE (section 5 V1), clauses read at BOTH inference seeds (planner bars: both must hold):
  V1-G  TS-D: FD separated LOWER than E3 raw at both seeds  AND  ade_m(TS-D vs TS-S) not separated worse  AND  no O2 signature
  V1-M  (O2 signature OR TS-D separated worse than TS-S on ade_m)  AND  TS-S: FD separated lower than E3 raw at both seeds
  V1-N  neither TS-D nor TS-S lowers FD vs E3 raw
THE TABLE IS NOT A PARTITION.  Two combinations match no row; they are reported as V1-UNDEFINED with the case named, never forced into a row (AMBIGUITIES AM-V1-4):
  case A  TS-D lowers FD, but O2 signature / ade_m worse than TS-S, and TS-S does NOT lower FD
  case B  TS-D does not lower FD, TS-S lowers FD, and there is no O2 signature and TS-D is not worse than TS-S on ade_m
K-DER (TS-D with z_tac deranged) is a probe-validity control: if it is separated BETTER than TS-S on ade_m, or separated lower on FD vs TS-S, at either seed, the probe is invalid
and the outcome is V1-INVALID (no V2-form decision).  [AM-V1-3: the sealed text says only 'must not beat TS-S'; this is the reading.]
GO / NO-GO to Thor (section 5): V2 runs iff (V1-G or V1-M) AND (V0-go-W1 or V0-go-W5); V0's flags come in as evidence (both PASS at both seeds per AMENDMENT 1).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

O2_BAR = 0.20                                            # sealed: mean over the 4 S2 knots of (R2 train-CV - R2 eval) >= 0.20
SEEDS = ("0", "1")
ARMS_FD = ("TS-D", "TS-S", "K-DER")
KEYS_TOP = {"schema", "seeds", "o2", "v0", "r2", "fit_info_sha256"}
KEYS_SEED = {"fd_vs_e3", "ade_vs_tss", "fd_vs_tss"}
OUTCOMES = ("V1-G", "V1-M", "V1-N", "V1-UNDEFINED", "V1-INCOMPLETE", "V1-INVALID")


class Refused(Exception):
    pass


def _row(r, where):
    if not isinstance(r, dict):
        raise Refused(f"{where}: missing row")
    return r


def sep_dir(row, where) -> str | None:
    """'lower' | 'higher' | 'none' from the reader's delta / separated (delta = A - B); None when the row was not computed (ok false / missing numbers)."""
    r = _row(row, where)
    if r.get("ok") is False or r.get("delta") is None or r.get("separated") is None:
        return None
    sep, d = bool(r["separated"]), float(r["delta"])
    if "lo" in r and "hi" in r and r["lo"] is not None and r["hi"] is not None:
        excl = r["lo"] > 0 or r["hi"] < 0                # the interval's own reading must agree with the flag
        if excl != sep:
            raise Refused(f"{where}: separated={sep} contradicts the interval [{r['lo']}, {r['hi']}]")
    if not sep:
        return "none"
    return "lower" if d < 0 else ("higher" if d > 0 else "none")


def _all(vals, want):
    """True if want at every seed; False if any seed says otherwise; None if any seed is not computable (and none says otherwise)."""
    if any(v is not None and v != want for v in vals):
        return False
    return None if any(v is None for v in vals) else True


def evaluate(ev: dict) -> dict:
    if not isinstance(ev, dict) or set(ev) - KEYS_TOP:
        raise Refused(f"evidence keys outside the closed set: {sorted(set(ev) - KEYS_TOP) if isinstance(ev, dict) else type(ev)}")
    o2d = (ev.get("o2") or {}).get("TS-D") or {}
    for k in ("bars", "thresholds", "O2_bar"):
        if k in ev or k in o2d:
            raise Refused(f"evidence carries {k!r}: no input can set or move a bar")
    if set(ev.get("seeds", {})) != set(SEEDS):
        raise Refused("evidence must hold exactly inference seeds 0 and 1 (never pooled)")
    for s in SEEDS:
        sd = ev["seeds"][s]
        if set(sd) != KEYS_SEED:
            raise Refused(f"seed {s}: keys {sorted(sd)} != {sorted(KEYS_SEED)}")
    fd = {a: [sep_dir(ev["seeds"][s]["fd_vs_e3"].get(a), f"seed{s}.fd_vs_e3.{a}") for s in SEEDS] for a in ARMS_FD}
    ade_d = [sep_dir(ev["seeds"][s]["ade_vs_tss"].get("TS-D"), f"seed{s}.ade_vs_tss.TS-D") for s in SEEDS]
    ade_k = [sep_dir(ev["seeds"][s]["ade_vs_tss"].get("K-DER"), f"seed{s}.ade_vs_tss.K-DER") for s in SEEDS]
    fd_k = [sep_dir(ev["seeds"][s]["fd_vs_tss"].get("K-DER"), f"seed{s}.fd_vs_tss.K-DER") for s in SEEDS]
    o2 = (ev.get("o2") or {}).get("TS-D")
    mean_drop = None if not isinstance(o2, dict) or o2.get("mean_drop") is None else float(o2["mean_drop"])
    signature = None if mean_drop is None else bool(mean_drop >= O2_BAR)
    v0 = ev.get("v0") or {}
    v0_ok = bool(v0.get("go_w1")) or bool(v0.get("go_w5"))

    clauses = {
        "TS-D_FD_lower_than_E3_both_seeds": _all(fd["TS-D"], "lower"),
        "TS-S_FD_lower_than_E3_both_seeds": _all(fd["TS-S"], "lower"),
        "TS-D_ade_not_separated_worse_than_TS-S": None if any(v is None for v in ade_d) else all(v != "higher" for v in ade_d),
        "TS-D_ade_separated_worse_than_TS-S_any_seed": None if any(v is None for v in ade_d) else any(v == "higher" for v in ade_d),
        "O2_signature": signature,
        "O2_mean_drop": mean_drop, "O2_bar": O2_BAR,
        "K-DER_valid": None if any(v is None for v in ade_k + fd_k) else not (any(v == "lower" for v in ade_k) or any(v == "lower" for v in fd_k)),
    }
    c = clauses
    if c["K-DER_valid"] is False:
        out, case = "V1-INVALID", "K-DER beat TS-S: the z_tac probe is not valid"
    else:
        fdd, fds, noworse, worse, sig = (c["TS-D_FD_lower_than_E3_both_seeds"], c["TS-S_FD_lower_than_E3_both_seeds"], c["TS-D_ade_not_separated_worse_than_TS-S"],
                                         c["TS-D_ade_separated_worse_than_TS-S_any_seed"], c["O2_signature"])
        # three-valued: a clause that is None (not computable) can still be settled by the other conjuncts
        def AND(*xs):
            return False if any(x is False for x in xs) else (None if any(x is None for x in xs) else True)

        def OR(*xs):
            return True if any(x is True for x in xs) else (None if any(x is None for x in xs) else False)

        def NOT(x):
            return None if x is None else (not x)
        g = AND(fdd, noworse, NOT(sig))
        m = AND(OR(sig, worse), fds)
        n = AND(NOT(fdd), NOT(fds))
        if g is True:
            out, case = "V1-G", "TS-D lowers FD, ade_m not worse than TS-S, no O2 signature"
        elif m is True:
            out, case = "V1-M", "O2 signature or TS-D worse than TS-S on ade_m, and TS-S lowers FD"
        elif n is True:
            out, case = "V1-N", "neither TS-D nor TS-S lowers FD vs E3 raw"
        elif None in (g, m, n) and not (g is False and m is False and n is False):
            out, case = "V1-INCOMPLETE", "a clause is not computable (NOT a pass)"
        else:
            a_case = fdd is True and NOT(AND(noworse, NOT(sig))) is True and fds is False
            b_case = fdd is False and fds is True and AND(noworse, NOT(sig)) is True
            out = "V1-UNDEFINED"
            case = "case A: TS-D lowers FD but is memorising / worse, TS-S does not lower FD" if a_case else (
                "case B: TS-S lowers FD, TS-D does not, and TS-D shows no O2 signature / worse-ade" if b_case else "no row matches")
    # AMENDMENT 2 (MM 2026-12-05, written BEFORE any V1 cell exists; no bar changed): the two gaps are mapped beside the sealed reading, never in place of it.
    #   case A -> V1-N  (the only FD gain comes with memorisation or an ade_m cost, and the vision-blind form gives none: no clean V2 form; a PI decision)
    #   case B -> V1-M  (only the scalar form lowers FD: PR-S, which is a PI question anyway)
    amended = None
    if out == "V1-UNDEFINED" and case.startswith("case A"):
        amended = "V1-N"
    elif out == "V1-UNDEFINED" and case.startswith("case B"):
        amended = "V1-M"
    v2 = None
    if out in ("V1-G", "V1-M"):
        v2 = bool(v0_ok)
    v2_form = {"V1-G": "PR with lambda_z = 0", "V1-M": "PR-S scalar-only (a PI question, section 7)", "V1-N": "no V2 on this form; lambda_z = 1 is a PI Thor decision"}.get(out)
    return {"outcome": out, "reading": case, "amendment2_outcome": amended, "clauses": clauses, "v2_form": v2_form, "v0_flags": {"go_w1": bool(v0.get("go_w1")), "go_w5": bool(v0.get("go_w5"))},
            "go_to_thor_if_queue_reaches": v2, "estimator": "paired episode-cluster bootstrap (B 2000, seed 0) via the sealed readers; answers another draw of EPISODES only",
            "tier": "T1 self-action open loop on logged eval139 frames (not driving performance)", "inference_seeds": list(SEEDS),
            "notes": ["V1 is an offline proxy of PR at lambda_z = 0; a V1-G does not claim the trained lever works"]}


def to_md(v: dict) -> str:
    L = [f"# V1 verdict: {v['outcome']}", "", f"Reading: {v['reading']}.", "", f"V2 form: {v['v2_form']}.  Go to Thor (V0 flags {v['v0_flags']}): {v['go_to_thor_if_queue_reaches']}.", "", "| clause | value |", "|---|---|"]
    L += [f"| {k} | {val} |" for k, val in v["clauses"].items()]
    L += ["", f"Estimator: {v['estimator']}.  Tier: {v['tier']}.  Seeds {v['inference_seeds']} (never pooled)."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    try:
        v = evaluate(json.loads(Path(a.evidence).read_text(encoding="utf-8")))
    except Refused as e:
        print(f"[r9-pr-v1-rule] REFUSED: {e}", file=sys.stderr)
        return 2
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "V1_VERDICT.json").write_text(json.dumps(v, indent=1, default=float) + "\n", encoding="utf-8")
    (out / "V1_VERDICT.md").write_text(to_md(v), encoding="utf-8")
    print(f"[r9-pr-v1-rule] {v['outcome']}: {v['reading']}")
    return 0 if v["outcome"] in ("V1-G", "V1-M", "V1-N") else 1


if __name__ == "__main__":
    sys.exit(main())
