#!/usr/bin/env python3
"""pick_trainbank.py -- the L7-NS step-2 navtrain-TRAIN fan-bank token pick (numpy-free; any python).

Seeded, reproducible, LOG-STRATIFIED selection over A1's training pool:

    pool      = tokens of ``nt/TOKENS_A1.json`` whose ``*.v2ep.pt`` file exists per ``nt/MANIFEST_A1.jsonl``
    eligible  = logs with >= ``per_log`` (25) pool tokens
    logs      = ``random.Random(seed).sample(sorted(eligible), n_logs)``  (200; the ORDER of that draw is kept and is meaningful)
    tokens    = per log, ``per_log`` tokens EVENLY SPACED IN TIME (log position ``pos`` from ``nt/TOKEN_INDEX_A1.json.gz``)
    check     = every picked token of the FIRST ``check_logs`` (84) sampled logs  -> the in-sample check subset

The output token files carry EXACTLY the fields the r8ns loaders read (``fix_navtrain_sample.py`` schema; ``export_navtrain_inputs.load_sample``
and ``navtrain_cache_score.load_sample`` accept them unchanged): ``status FIXED, count, tokens (SORTED), sha256_sorted_tokens, log_names,
token_log, per_log, map_locations``.  ``sha256_sorted_tokens`` is ``navtrain_common.sha256_tokens`` (sorted, newline-joined).

HELD-OUT ASSERTION (INTERFACE.md K3, positive form): picked logs AND picked tokens must be disjoint from the 38 selection-scan logs
(``TOKENS_A1.json held_out.selection_logs`` AND, independently, ``NAVTRAIN_SAMPLE_TOKENS.json per_log``) and, when given, from the navtest logs.
A violation raises :class:`Refused` (exit 2, no file written).  ``--self-test`` is the deliberate-regression arm.

    python pick_trainbank.py --pool TOKENS_A1.json --manifest MANIFEST_A1.jsonl --token-index TOKEN_INDEX_A1.json.gz \
        --selection-sample NAVTRAIN_SAMPLE_TOKENS.json --out OUTDIR [--smoke-logs 4 --smoke-per-log 5]

Markers: ``ZZPICK_DONE tokens=<n> logs=<k> sha=<sha16>`` / ``ZZPICK_REFUSED_<why>``.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import sys

SEED = 0
N_LOGS = 200
PER_LOG = 25
CHECK_LOGS = 84
RULE = ("L7-NS-2 train bank: seed %d, %d logs drawn uniformly from the logs with >= %d v2ep tokens, %d tokens per log evenly spaced in time; "
        "in-sample check subset = all picked tokens of the first %d drawn logs")


class Refused(Exception):
    pass


def sha256_tokens(tokens) -> str:
    """Identical to ``navtrain_common.sha256_tokens`` (pinned by a test against the vendored module)."""
    return hashlib.sha256("\n".join(sorted(tokens)).encode()).hexdigest()


def evenly_spaced(n: int, k: int) -> list:
    """``k`` DISTINCT indices into ``range(n)``, evenly spaced, first = 0, last = n - 1 (needs ``n >= k``)."""
    if k < 1 or n < k:
        raise Refused(f"evenly_spaced n={n} k={k}")
    if k == 1:
        return [0]
    return [(i * (n - 1)) // (k - 1) for i in range(k)]


def assert_heldout_disjoint(token_log: dict, held_logs, held_tokens=(), label: str = "held-out") -> dict:
    """Positive K3 assertion: ``picked logs & held_logs == set()`` and ``picked tokens & held_tokens == set()``."""
    picked_logs = set(token_log.values())
    bad_logs = sorted(picked_logs & set(held_logs))
    bad_toks = sorted(set(token_log) & set(held_tokens))
    if bad_logs or bad_toks:
        raise Refused(f"heldout_overlap[{label}] logs={len(bad_logs)} tokens={len(bad_toks)} first_log={bad_logs[:1]}")
    return {"label": label, "n_picked_logs": len(picked_logs), "n_held_logs": len(set(held_logs)), "n_held_tokens": len(set(held_tokens)),
            "logs_and_held": [], "tokens_and_held": [], "empty_set": True}


def pick(pool_token_log: dict, manifest_tokens: set, pos_of: dict, *, seed: int = SEED, n_logs: int = N_LOGS, per_log: int = PER_LOG,
         check_logs: int = CHECK_LOGS) -> dict:
    """Pure function.  ``pool_token_log`` token -> log (TOKENS_A1); ``manifest_tokens`` tokens with a written v2ep; ``pos_of`` token -> log position."""
    by_log: dict = {}
    for t, ln in pool_token_log.items():
        if t in manifest_tokens:
            if t not in pos_of:
                raise Refused(f"token {t} has no log position")
            by_log.setdefault(ln, []).append(t)
    eligible = sorted(ln for ln, ts in by_log.items() if len(ts) >= per_log)
    if len(eligible) < n_logs:
        raise Refused(f"only {len(eligible)} eligible logs (< {n_logs})")
    drawn = random.Random(seed).sample(eligible, n_logs)
    token_log, per_log_rows, order = {}, [], {}
    for rank, ln in enumerate(drawn):
        ts = sorted(by_log[ln], key=lambda t: (pos_of[t], t))
        ch = [ts[i] for i in evenly_spaced(len(ts), per_log)]
        for t in ch:
            token_log[t] = ln
        order[ln] = ch
        per_log_rows.append({"log": ln, "rank": rank, "status": "READ", "n_pool_tokens": len(ts), "n_picked": len(ch),
                             "in_check_subset": rank < check_logs, "first_pos": pos_of[ch[0]], "last_pos": pos_of[ch[-1]]})
    return {"drawn_logs": drawn, "token_log": token_log, "order": order, "per_log": per_log_rows, "n_eligible_logs": len(eligible),
            "n_pool_tokens_with_v2ep": sum(len(v) for v in by_log.values()), "check_logs": drawn[:check_logs]}


def token_doc(token_log: dict, log_order: list, per_log_rows: list, *, name: str, rule: str, extra: dict) -> dict:
    """A FIXED-schema token file (the fields ``fix_navtrain_sample.fix_sample`` writes and the r8ns loaders read)."""
    toks = sorted(token_log)
    if len(set(toks)) != len(toks):
        raise Refused("duplicate tokens")
    doc = {"rule": rule, "status": "FIXED", "target_tokens": len(toks), "min_tokens": 1, "target_reached": True, "count": len(toks),
           "n_logs": len(log_order), "sha256_sorted_tokens": sha256_tokens(toks), "tokens": toks, "log_names": list(log_order),
           "token_log": {t: token_log[t] for t in toks}, "per_log": per_log_rows, "map_locations": {},
           "readability": "a v2ep.pt file exists for the token (MANIFEST_A1.jsonl); frames come from its t0 PNG (INTERFACE.md E1-K1a)",
           "name": name, "tool": "pick_trainbank.py"}
    doc.update(extra)
    return doc


def subset(full: dict, n_logs: int, per_log: int) -> dict:
    """The smoke subset: the first ``n_logs`` drawn logs, ``per_log`` of each log's picks evenly spaced.  Always a SUBSET of the full pick."""
    token_log, rows, logs = {}, [], full["drawn_logs"][:n_logs]
    for rank, ln in enumerate(logs):
        ch = full["order"][ln]
        sel = [ch[i] for i in evenly_spaced(len(ch), per_log)]
        for t in sel:
            token_log[t] = ln
        rows.append({"log": ln, "rank": rank, "status": "READ", "n_picked": len(sel)})
    return {"token_log": token_log, "logs": logs, "rows": rows}


def run(pool, manifest_rows, token_index, selection_sample, out_dir, *, seed=SEED, n_logs=N_LOGS, per_log=PER_LOG, check_logs=CHECK_LOGS,
        navtest_logs=None, smoke_logs=0, smoke_per_log=0) -> dict:
    manifest_tokens = {r["token"] for r in manifest_rows}
    pool_tl = pool["token_log"]
    mlog = {r["token"]: r["log_name"] for r in manifest_rows}
    if any(pool_tl.get(t) != ln for t, ln in mlog.items()):
        raise Refused("manifest log_name disagrees with the pool token_log")
    pos_of = {t: v["pos"] for t, v in token_index["index"].items()}
    full = pick(pool_tl, manifest_tokens, pos_of, seed=seed, n_logs=n_logs, per_log=per_log, check_logs=check_logs)
    tl = full["token_log"]
    # ---- K3, positive assertions, from TWO independent sources of the held-out logs ----
    sel_logs_a = set(pool["held_out"]["selection_logs"])
    sel_logs_b = {p["log"] for p in selection_sample["per_log"]}
    if sel_logs_a != sel_logs_b:
        raise Refused("the two sources of the selection logs disagree")
    asserts = [assert_heldout_disjoint(tl, sel_logs_a, selection_sample["tokens"], "selection_logs(TOKENS_A1.held_out + sample per_log)")]
    if navtest_logs:
        asserts.append(assert_heldout_disjoint(tl, navtest_logs, (), "navtest_logs"))
    if not set(tl) <= set(pool_tl):
        raise Refused("a picked token is not in the A1 pool")
    rule = RULE % (seed, n_logs, per_log, per_log, check_logs)
    extra = {"held_out": {"selection_logs": sorted(sel_logs_a), "K3_asserts": asserts,
                          "navtest_logs_checked": bool(navtest_logs)},
             "pick": {"seed": seed, "n_logs": n_logs, "per_log": per_log, "check_logs": check_logs,
                      "n_eligible_logs": full["n_eligible_logs"], "n_pool_tokens_with_v2ep": full["n_pool_tokens_with_v2ep"],
                      "pool_sha256_sorted_tokens": pool.get("sha256_sorted_tokens")}}
    outs = {}
    full_doc = token_doc(tl, full["drawn_logs"], full["per_log"], name="TRAINBANK", rule=rule, extra=extra)
    chk_tl = {t: ln for t, ln in tl.items() if ln in set(full["check_logs"])}
    chk_rows = [r for r in full["per_log"] if r["in_check_subset"]]
    chk_doc = token_doc(chk_tl, full["check_logs"], chk_rows, name="TRAINBANK_CHECK", rule=rule + " [check subset]",
                        extra=dict(extra, parent_sha256_sorted_tokens=full_doc["sha256_sorted_tokens"]))
    outs["TRAINBANK_TOKENS.json"] = full_doc
    outs["TRAINBANK_CHECK_TOKENS.json"] = chk_doc
    if smoke_logs:
        sm = subset(full, smoke_logs, smoke_per_log)
        sm_doc = token_doc(sm["token_log"], sm["logs"], sm["rows"], name="TRAINBANK_SMOKE", rule=rule + " [smoke subset]",
                           extra=dict(extra, parent_sha256_sorted_tokens=full_doc["sha256_sorted_tokens"]))
        outs["TRAINBANK_SMOKE_TOKENS.json"] = sm_doc
    os.makedirs(out_dir, exist_ok=True)
    for name, doc in outs.items():
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=0)
    rep = {"seed": seed, "files": {n: {"count": d["count"], "n_logs": d["n_logs"], "sha256_sorted_tokens": d["sha256_sorted_tokens"]}
                                   for n, d in outs.items()}, "K3_asserts": asserts, "n_eligible_logs": full["n_eligible_logs"],
           "check_is_subset_of_full": set(chk_doc["tokens"]) <= set(full_doc["tokens"])}
    with open(os.path.join(out_dir, "PICK_REPORT.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)
    return rep


def self_test(pool: dict, selection_sample: dict) -> dict:
    """Deliberate-regression arm: one selection log injected into the picked set must be REFUSED."""
    sel = sorted(pool["held_out"]["selection_logs"])
    bad_tl = {"deadbeefdeadbeef": sel[0]}
    try:
        assert_heldout_disjoint(bad_tl, sel, (), "self-test")
    except Refused as r:
        return {"add_one_selection_log": "REFUSED", "detail": str(r)}
    return {"add_one_selection_log": "NOT_REFUSED"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--token-index", required=True)
    ap.add_argument("--selection-sample", required=True)
    ap.add_argument("--navtest-filter-yaml", default="", help="optional: the official navtest.yaml (K3 against the navtest logs too)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-logs", type=int, default=N_LOGS)
    ap.add_argument("--per-log", type=int, default=PER_LOG)
    ap.add_argument("--check-logs", type=int, default=CHECK_LOGS)
    ap.add_argument("--smoke-logs", type=int, default=0)
    ap.add_argument("--smoke-per-log", type=int, default=0)
    a = ap.parse_args(argv)
    pool = json.load(open(a.pool, encoding="utf-8"))
    rows = [json.loads(line) for line in open(a.manifest, encoding="utf-8") if line.strip()]
    tix = json.load(gzip.open(a.token_index, "rt", encoding="utf-8"))
    ss = json.load(open(a.selection_sample, encoding="utf-8"))
    navtest = None
    if a.navtest_filter_yaml:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vendor_r8ns_navtrain"))
        import navtrain_common as N
        navtest = set(N.parse_scene_filter(a.navtest_filter_yaml)["log_names"])
    try:
        st = self_test(pool, ss)
        if st["add_one_selection_log"] != "REFUSED":
            raise Refused("self-test: the guard did not refuse an injected selection log")
        rep = run(pool, rows, tix, ss, a.out, seed=a.seed, n_logs=a.n_logs, per_log=a.per_log, check_logs=a.check_logs,
                  navtest_logs=navtest, smoke_logs=a.smoke_logs, smoke_per_log=a.smoke_per_log)
    except Refused as r:
        print(f"ZZPICK_REFUSED_{r}", flush=True)
        return 2
    rep["self_test"] = st
    f = rep["files"]["TRAINBANK_TOKENS.json"]
    print(f"ZZPICK_DONE tokens={f['count']} logs={f['n_logs']} sha={f['sha256_sorted_tokens'][:16]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
