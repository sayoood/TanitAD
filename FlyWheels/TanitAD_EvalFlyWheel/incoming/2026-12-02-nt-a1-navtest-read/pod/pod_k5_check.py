#!/usr/bin/env python3
"""pod_k5_check -- control K5 on backend B_POD (AMENDMENT_ACK_X2X3_ADDENDUM2_POD P4: BLIND is compared with STOP RE-SCORED ON THE POD
on the same sample tokens, not with Thor's 67.57).  stdlib only.

    python pod_k5_check.py --stop-csv S --blind-csv B --legal-csv L --wt-csv W --inputs <navtrain_sample_inputs.json.gz> --chosen N --out K5.json
    python pod_k5_check.py --self-test        # the deliberate-regression arm: must exit 3 (control RED on a swapped pair); exit 1 = the control is blind

Clause 1 (PREREG 6, K5): PDMS(R8_BLIND, chosen snapshot) < PDMS(STOP), both scored on B_POD, same tokens.
Clause 2: the wrong-token mutation roll's turn-cell PDMS < the unmutated chosen R8_LEGAL's turn-cell PDMS, same tokens.
PDMS = 100 x mean(score) over the rows with valid == True (``navsim_bars8.read_scores_csv`` semantics; the 'average' row is dropped).
Turn cell = tokens whose t0 driving_command one-hot is left (index 0) or right (index 2): ``ego_statuses[-1]['driving_command']``, the same
row ``refcv8_bridge.nav_input8`` reads (``driving_command[3]``).  Seed 0 (R8_LEGAL) only, as RUNBOOK step 6.  Exit 0 PASS, 3 FAIL.
"""
import argparse
import csv
import gzip
import json
import sys


def read_scores(path):
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["token"] == "average":
                continue
            if str(r["valid"]) not in ("True", "true", "1"):
                continue
            out[r["token"]] = float(r["score"])
    return out


def turn_tokens(inputs_path):
    op = gzip.open if inputs_path.endswith(".gz") else open
    doc = json.load(op(inputs_path, "rt", encoding="utf-8"))
    turn, straight = set(), set()
    for t, rec in doc["tokens"].items():
        c = rec["ego_statuses"][-1]["driving_command"]
        (turn if (c[0] == 1.0 or c[2] == 1.0) else straight).add(t)
    return turn, straight


def mean100(d, toks):
    toks = sorted(toks)
    return 100.0 * sum(d[t] for t in toks) / len(toks) if toks else float("nan")


def evaluate(stop, blind, legal, wt, turn, straight):
    c1_t = sorted(set(stop) & set(blind))
    c2_t = sorted(set(legal) & set(wt))
    tt = [t for t in c2_t if t in turn]
    st = [t for t in c2_t if t in straight]
    rec = {
        "clause1": {"n": len(c1_t), "stop_pdms_x100": mean100(stop, c1_t), "blind_pdms_x100": mean100(blind, c1_t),
                    "rule": "BLIND < STOP (both rescored on B_POD, same tokens)"},
        "clause2": {"n": len(c2_t), "n_turn": len(tt), "n_straight": len(st),
                    "legal_turn_pdms_x100": mean100(legal, tt), "wrong_token_turn_pdms_x100": mean100(wt, tt),
                    "legal_straight_pdms_x100": mean100(legal, st), "wrong_token_straight_pdms_x100": mean100(wt, st),
                    "rule": "wrong_token turn-cell PDMS < unmutated turn-cell PDMS"},
    }
    rec["clause1"]["PASS"] = bool(len(c1_t) > 0 and rec["clause1"]["blind_pdms_x100"] < rec["clause1"]["stop_pdms_x100"])
    rec["clause2"]["PASS"] = bool(len(tt) > 0 and rec["clause2"]["wrong_token_turn_pdms_x100"] < rec["clause2"]["legal_turn_pdms_x100"])
    rec["PASS"] = bool(rec["clause1"]["PASS"] and rec["clause2"]["PASS"])
    return rec


def self_test():
    toks = [f"t{i:03d}" for i in range(40)]
    turn = set(toks[:10])
    straight = set(toks[10:])
    stop = {t: 0.6 for t in toks}
    legal = {t: 0.8 for t in toks}
    good = evaluate(stop, {t: 0.3 for t in toks}, legal, {t: (0.5 if t in turn else 0.8) for t in toks}, turn, straight)
    # the deliberate regression: BLIND better than STOP and the mutated arm no worse than the unmutated one
    bad = evaluate(stop, {t: 0.9 for t in toks}, legal, legal, turn, straight)
    ok = good["PASS"] is True and bad["PASS"] is False and bad["clause1"]["PASS"] is False and bad["clause2"]["PASS"] is False
    print("ZZK5SELFTEST " + json.dumps({"good_reads_PASS": good["PASS"], "regression_reads_PASS": bad["PASS"], "control_ok": ok}))
    return 3 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    for k in ("stop-csv", "blind-csv", "legal-csv", "wt-csv", "inputs", "out"):
        ap.add_argument("--" + k)
    ap.add_argument("--chosen")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    for k in ("stop_csv", "blind_csv", "legal_csv", "wt_csv", "inputs", "out"):
        if not getattr(a, k):
            ap.error(f"--{k.replace('_', '-')} is required")
    turn, straight = turn_tokens(a.inputs)
    rec = evaluate(read_scores(a.stop_csv), read_scores(a.blind_csv), read_scores(a.legal_csv), read_scores(a.wt_csv), turn, straight)
    rec.update({"control": "K5-pod", "chosen_step": a.chosen, "backend": "B_POD",
                "inputs": {"stop": a.stop_csv, "blind": a.blind_csv, "legal": a.legal_csv, "wrong_token": a.wt_csv}})
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    print("ZZK5 " + json.dumps({"PASS": rec["PASS"], "c1": rec["clause1"], "c2": rec["clause2"]}))
    return 0 if rec["PASS"] else 3


if __name__ == "__main__":
    sys.exit(main())
