#!/usr/bin/env python3
"""ENS-SCORE AMENDMENT 1 (2026-11-29): log-disjoint shards of the navtest seam, an order-exact merge, and success BY ARTIFACT (numpy + stdlib only).

    ens_shard.py split  --tokens <tokens.json> --export <w3 export .json.gz> --out-dir D (--logs-per-shard 17 | --n-shards N)
    ens_shard.py check  --root <shard dir> --shard-json <shard_NN.json>          # a shard's artifacts: rows == tokens asked, misses 0, dump n == rows
    ens_shard.py merge  --manifest D/SHARDS.json --shards-root R --export E --out-seam P --out-props P --out-dump P
    ens_shard.py assert-seam --seam P --props P --dump P --tokens <tokens.json> [--n 12146]   # the scorer's gate: refuse a missing / partial seam
    ens_shard.py ctrl-shard --manifest M --shards-root R --export E --work-dir W --ref-seam P --ref-props P --ref-dump P --out-json J [--regression]

The unsharded order is the seam's own (eval/refe_navtest_seam.py): `toks` = W3-export order filtered by the token file (:191-195), grouped by
log with `setdefault` (:196-198), then `sorted(by_log.items())` (:241), and inside a log the builder yields the tokens in the order given
(refe/navtrain_scenarios.py:245 `for tok in tokens`). Rows are appended in that order (:272-274); the ENS dump's order is the order of first
infer (ens_select.py:132-134), the same. A shard is a CONTIGUOUS run of the sorted logs, so the merge is the concatenation in shard order,
and it is then CHECKED against the unsharded order computed from the export. Exit: 0 ok, 1 a check failed (never a crash read as success).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

SEAM_ROWS = ("token", "fingerprint", "poses")
SEAM_CONST = ("sampling", "arm")
PROPS_ROWS = ("token", "fingerprint", "proposals", "logits", "pick", "pick20")
PROPS_CONST = ("select", "rule", "repair_last_heading", "ckpt", "sampling")
DUMP_ROWS = ("token", "k_ship", "k_ens", "k_id", "k_red", "k_a_only", "k_b_only", "k_b_own", "k_b_own_id", "id_maxdiff_a", "id_maxdiff_b", "t_ens",
             "s_a", "s_b", "s_b_fwd", "a_ens", "ship8", "ship8_b", "props8_b")     # == ens_select.KEYS_I + KEYS_F + KEYS_A (pinned by test)
DUMP_SKIP_BITWISE = ("t_ens", "meta")        # wall-clock seconds and the run's provenance json: never bit-reproducible
SHARD_FILES = {"seam": "seam.npz", "props": "seam.proposals.npz", "report": "seam.report.json", "dump": "ens.npz", "summary": "ens.summary.json",
               "log": "ens.seam.log"}


class ShardError(Exception):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_tokens(toks) -> str:
    return sha256_bytes("\n".join(toks).encode("utf-8"))


# ---------------------------------------------------------------- order and split
def load_tok_log(export_path: str):
    """[(token, log_name)] in the W3 export's own order (the seam's `toks = list(exp)`)."""
    with gzip.open(export_path, "rt", encoding="utf-8") as f:
        exp = json.load(f)["tokens"]
    return [(t, v["log_name"]) for t, v in exp.items()]


def read_tokens(path: str):
    d = json.load(open(path, encoding="utf-8"))
    return list(d["tokens"] if isinstance(d, dict) else d)


def unsharded_groups(tok_log, wanted):
    """[(log, [tokens])] exactly as the unsharded seam iterates them."""
    wanted = set(wanted)
    log_of = dict(tok_log)
    missing = [t for t in wanted if t not in log_of]
    if missing:
        raise ShardError(f"{len(missing)} wanted tokens are not in the export, e.g. {missing[:3]}")
    by_log: dict = {}
    for t, _ in tok_log:
        if t in wanted:
            by_log.setdefault(log_of[t], []).append(t)
    return sorted(by_log.items())


def unsharded_order(tok_log, wanted):
    return [t for _, lt in unsharded_groups(tok_log, wanted) for t in lt]


def split_tokens(tok_log, wanted, n_shards=None, logs_per_shard=None):
    """Deterministic, log-disjoint, CONTIGUOUS (in sorted-log order) shards of near-equal log count. Returns (manifest, [shard dict])."""
    if len(set(wanted)) != len(list(wanted)):
        raise ShardError("duplicate tokens in the token file")
    groups = unsharded_groups(tok_log, wanted)
    L = len(groups)
    if L == 0:
        raise ShardError("no tokens")
    n = int(n_shards) if n_shards else int(math.ceil(L / float(logs_per_shard)))
    n = max(1, min(n, L))
    base, rem = divmod(L, n)
    shards, at = [], 0
    for i in range(n):
        k = base + (1 if i < rem else 0)
        g = groups[at:at + k]
        at += k
        toks = [t for _, lt in g for t in lt]
        shards.append({"shard": i, "n_shards": n, "logs": [lg for lg, _ in g], "tokens": toks})
    allt = [t for s in shards for t in s["tokens"]]
    man = {"version": 1, "n_tokens": len(allt), "n_logs": L, "n_shards": n, "tokens_sha256": sha256_tokens(allt),
           "shards": [{"shard": s["shard"], "file": f"shard_{s['shard']:02d}.json", "n_tokens": len(s["tokens"]), "n_logs": len(s["logs"]),
                       "first_log": s["logs"][0], "last_log": s["logs"][-1], "tokens_sha256": sha256_tokens(s["tokens"])} for s in shards]}
    return man, shards


def _write_exact(path: str, text: str):
    if os.path.exists(path):
        if open(path, encoding="utf-8").read() != text:
            raise ShardError(f"{path} exists with DIFFERENT content (a re-split must be identical)")
        return
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def split_to_dir(tok_log, wanted, out_dir, n_shards=None, logs_per_shard=None):
    man, shards = split_tokens(tok_log, wanted, n_shards, logs_per_shard)
    os.makedirs(out_dir, exist_ok=True)
    for s in shards:
        _write_exact(os.path.join(out_dir, man["shards"][s["shard"]]["file"]), json.dumps({"tokens": s["tokens"], "shard": s["shard"], "n_shards": s["n_shards"], "logs": s["logs"]}, indent=0) + "\n")
    _write_exact(os.path.join(out_dir, "SHARDS.json"), json.dumps(man, indent=1) + "\n")
    return man, shards


# ---------------------------------------------------------------- artifacts
def load_npz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save_npz(path, d):
    if os.path.exists(path):
        raise ShardError(f"REFUSING: {path} exists (move it aside; a merge never overwrites)")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, path)


def _save_json(path, obj):
    if os.path.exists(path):
        raise ShardError(f"REFUSING: {path} exists (move it aside; a merge never overwrites)")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def shard_paths(root):
    return {k: os.path.join(root, v) for k, v in SHARD_FILES.items()}


def side_paths(seam, dump):
    """The files the unsharded run writes next to its seam and dump."""
    return {"report": os.path.splitext(seam)[0] + ".report.json", "summary": os.path.splitext(dump)[0] + ".summary.json",
            "log": os.path.splitext(dump)[0] + ".seam.log"}


def check_outputs(seam, props, dump, asked, report=None, summary=None, expect_n=None):
    """SUCCESS BY ARTIFACT (Amendment 1 item 4). Returns (ok, [problems], info). Never reads an exit code.
    ok only if: the seam, proposal dump, ensemble dump exist; seam rows == tokens asked (as a set, no duplicates); the report says rows == asked,
    misses == 0, tokens_asked == asked; the ensemble dump n == the same count (npz token array and summary json)."""
    asked = list(asked)
    n = len(asked)
    pr, info = [], {"asked": n}
    report = report or os.path.splitext(seam)[0] + ".report.json"
    summary = summary or os.path.splitext(dump)[0] + ".summary.json"
    if expect_n is not None and n != expect_n:
        pr.append(f"tokens asked {n} != expected {expect_n}")
    for what, p in (("seam", seam), ("proposals", props), ("ensemble dump", dump), ("report", report), ("dump summary", summary)):
        if not os.path.isfile(p):
            pr.append(f"{what} missing: {p}")
    if pr:
        return False, pr, info
    for what, p in (("seam", seam), ("proposals", props), ("ensemble dump", dump)):
        try:
            with np.load(p, allow_pickle=False) as z:
                toks = [str(t) for t in z["token"]]
        except Exception as e:  # noqa: BLE001
            pr.append(f"{what} unreadable: {type(e).__name__}: {e}")
            continue
        info[what + "_rows"] = len(toks)
        if len(toks) != n:
            pr.append(f"{what} rows {len(toks)} != tokens asked {n}")
        if len(set(toks)) != len(toks):
            pr.append(f"{what} has duplicate tokens")
        elif set(toks) != set(asked):
            pr.append(f"{what} token set differs from the tokens asked ({len(set(toks) ^ set(asked))} differ)")
    try:
        rep = json.load(open(report, encoding="utf-8"))
        info["report_rows"], info["report_misses"], info["report_tokens_asked"] = rep.get("rows"), rep.get("misses"), rep.get("tokens_asked")
        if rep.get("rows") != n:
            pr.append(f"report rows {rep.get('rows')} != tokens asked {n}")
        if rep.get("misses") != 0:
            pr.append(f"report misses {rep.get('misses')} != 0")
        if rep.get("tokens_asked") != n:
            pr.append(f"report tokens_asked {rep.get('tokens_asked')} != {n}")
    except Exception as e:  # noqa: BLE001
        pr.append(f"report unreadable: {type(e).__name__}: {e}")
    try:
        sm = json.load(open(summary, encoding="utf-8"))
        info["dump_summary_n"] = sm.get("n")
        if sm.get("n") != n:
            pr.append(f"ensemble dump summary n {sm.get('n')} != tokens asked {n}")
    except Exception as e:  # noqa: BLE001
        pr.append(f"dump summary unreadable: {type(e).__name__}: {e}")
    return (not pr), pr, info


def check_shard(root, asked):
    p = shard_paths(root)
    return check_outputs(p["seam"], p["props"], p["dump"], asked, report=p["report"], summary=p["summary"])


# ---------------------------------------------------------------- merge
def _cat(parts, row_keys, const_keys, what):
    for i, p in enumerate(parts):
        if set(p) != set(row_keys) | set(const_keys):
            raise ShardError(f"{what}: shard {i} keys {sorted(p)} != expected {sorted(set(row_keys) | set(const_keys))}")
        n = len(p["token"])
        for k in row_keys:
            if p[k].ndim < 1 or p[k].shape[0] != n:
                raise ShardError(f"{what}: shard {i} key {k} shape {p[k].shape} is not row-aligned with {n} tokens")
    out = {}
    for k in parts[0]:                       # the shard's own key order (np.savez order)
        if k in row_keys:
            out[k] = np.concatenate([p[k] for p in parts], axis=0)
        else:
            for i, p in enumerate(parts[1:], 1):
                if p[k].dtype != parts[0][k].dtype or p[k].shape != parts[0][k].shape or p[k].tobytes() != parts[0][k].tobytes():
                    raise ShardError(f"{what}: constant {k} differs between shard 0 and shard {i}")
            out[k] = parts[0][k]
    return out


def _wmean(vals, ns, nd):
    tot = sum(ns)
    return round(sum(v * n for v, n in zip(vals, ns)) / tot, nd) if tot else None


def _same(reps, key, sub=None):
    vals = [(r[key] if sub is None else r[key][sub]) for r in reps]
    if any(v != vals[0] for v in vals[1:]):
        raise ShardError(f"report key {key}{'.' + sub if sub else ''} differs between shards: {vals}")
    return vals[0]


def merge_reports(reps, seam, props, props_path):
    """Totals are recomputed (sums, maxima, the merged pick array); a statistic that cannot be recomputed from the merged arrays (a median, the
    oracle-index counters) is None at the top level and kept PER SHARD under an explicit `*_per_shard` key. Never one shard's value as the total."""
    ns = [r["rows"] for r in reps]
    rep = {"tokens_asked": int(sum(r["tokens_asked"] for r in reps)), "rows": int(len(seam["token"])), "misses": int(sum(r["misses"] for r in reps)),
           "miss_examples": [x for r in reps for x in r["miss_examples"]][:10]}
    if rep["rows"] != sum(ns):
        raise ShardError(f"merged rows {rep['rows']} != sum of the shards' report rows {sum(ns)}")
    for k in ("ckpt", "select", "rule", "repair_last_heading", "sanitize_goal", "goal_fix", "nav_mode"):
        rep[k] = _same(reps, k)
    rep["driving_command_set"] = int(sum(r["driving_command_set"] for r in reps))
    fc = [r["frame_control"] for r in reps]
    rep["frame_control"] = {"n": int(sum(f["n"] for f in fc)), "max_m": float(max(f["max_m"] for f in fc)), "median_m": None,
                            "median_m_per_shard": [f["median_m"] for f in fc], "n_per_shard": [f["n"] for f in fc],
                            "bar_m": _same(reps, "frame_control", "bar_m"), "what": _same(reps, "frame_control", "what"),
                            "note": "n = sum, max_m = max over the shards (exact); the median needs the per-token errors, which the seam does not save"}
    ir = [r["interpolation_residual"] for r in reps]
    mx = [x["max_m"] for x in ir if x["max_m"] is not None]
    rep["interpolation_residual"] = {"n": int(sum(x["n"] for x in ir)), "max_m": float(max(mx)) if mx else None, "median_m": None,
                                     "median_m_per_shard": [x["median_m"] for x in ir], "n_per_shard": [x["n"] for x in ir],
                                     "what": _same(reps, "interpolation_residual", "what")}
    rep["seconds"] = round(float(sum(r["seconds"] for r in reps)), 1)
    rep["seconds_per_shard"] = [r["seconds"] for r in reps]
    if all("proposals" in r for r in reps):
        pp = [r["proposals"] for r in reps]
        pn = [x["n"] for x in pp]
        rep["proposals"] = {"n": int(sum(pn)), "M": _same(reps, "proposals", "M"),
                            "ade_selected_m": _wmean([x["ade_selected_m"] for x in pp], pn, 4), "ade_random_m": _wmean([x["ade_random_m"] for x in pp], pn, 4),
                            "ade_oracle_m": _wmean([x["ade_oracle_m"] for x in pp], pn, 4),
                            "oracle_index_distinct": None, "oracle_index_distinct_per_shard": [x["oracle_index_distinct"] for x in pp],
                            "oracle_index_top5": None, "oracle_index_top5_per_shard": [x["oracle_index_top5"] for x in pp],
                            "selected_index_distinct": int(len(set(int(x) for x in props["pick"]))),
                            "endpoint_spread_m": _wmean([x["endpoint_spread_m"] for x in pp], pn, 3), "what": _same(reps, "proposals", "what"),
                            "note": "n, selected_index_distinct: recomputed from the merged arrays; ade_* and endpoint_spread_m: the n-weighted mean of the "
                                    "shards' rounded values (per-row ADE needs the human future); oracle_index_*: per shard only"}
        rep["proposal_dump"] = os.path.abspath(props_path)
    rep["sharded"] = {"n_shards": len(reps), "rows_per_shard": ns, "amendment": "PREREG_ENSSCORE AMENDMENT_1 (2026-11-29)"}
    return rep


def merge_summaries(sums, dump, out_argv):
    n = len(dump["token"])
    if n != sum(s["n"] for s in sums):
        raise ShardError(f"merged dump n {n} != sum of the shards' summary n {sum(s['n'] for s in sums)}")
    mem = [{k: s["member"].get(k) for k in ("ckpt", "cfg_equal", "per_sample_calib", "device", "yaw")} for s in sums]
    if any(m != mem[0] for m in mem[1:]):
        raise ShardError("the shards' member descriptions differ")
    if any(s["code"] != sums[0]["code"] for s in sums[1:]):
        raise ShardError("the shards' recorded code sha256 values differ")
    gp = [s["cuda_max_mem_mb"] for s in sums if s.get("cuda_max_mem_mb") is not None]
    return {"n": n, "id_match": int((dump["k_id"] == dump["k_ship"]).sum()), "id_maxdiff_a_max": float(dump["id_maxdiff_a"].max()),
            "id_b_match": int((dump["k_b_own_id"] == dump["k_b_own"]).sum()), "id_maxdiff_b_max": float(dump["id_maxdiff_b"].max()),
            "switch": int((dump["k_ens"] != dump["k_ship"]).sum()), "red_switch": int((dump["k_red"] != dump["k_ens"]).sum()),
            "b_only_switch": int((dump["k_b_only"] != dump["k_ship"]).sum()), "t_ens_mean_s": float(dump["t_ens"].mean()),
            "wrapped_rc": max(int(s["wrapped_rc"]) for s in sums),"wrapped_rc_per_shard": [s["wrapped_rc"] for s in sums],
            "member": sums[0]["member"], "member_per_shard": [s["member"] for s in sums],
            "cuda_max_mem_mb": max(gp) if gp else None, "code": sums[0]["code"], "argv": out_argv, "argv_per_shard": [s["argv"] for s in sums],
            "shards": len(sums), "n_per_shard": [s["n"] for s in sums], "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "merged_by": "ens_shard.py (PREREG_ENSSCORE AMENDMENT_1)"}


def merge_shards(roots, out_seam, out_props, out_dump, expected_tokens=None, check_order=True, argv=None):
    """Concatenate the shards (in the order given) into the unsharded run's files, byte-compatible layout: seam npz, proposals npz, report json,
    ensemble dump npz + summary json + a merged seam log. With check_order the merged token order MUST equal expected_tokens (the unsharded
    order) or ShardError: a swapped shard list cannot pass. Refuses to overwrite. Returns info."""
    if not roots:
        raise ShardError("no shards")
    P = [shard_paths(r) for r in roots]
    seams = [load_npz(p["seam"]) for p in P]
    props = [load_npz(p["props"]) for p in P]
    dumps = [load_npz(p["dump"]) for p in P]
    for i in range(len(P)):
        a, b, c = ([str(t) for t in x[i]["token"]] for x in (seams, props, dumps))
        if not (a == b == c):
            raise ShardError(f"shard {i}: the seam, proposal and ensemble-dump token orders differ")
    seam = _cat(seams, SEAM_ROWS, SEAM_CONST, "seam")
    prop = _cat(props, PROPS_ROWS, PROPS_CONST, "proposals")
    dmp = _cat([{k: v for k, v in d.items() if k != "meta"} for d in dumps], DUMP_ROWS, (), "ensemble dump")
    toks = [str(t) for t in seam["token"]]
    if not ([str(t) for t in prop["token"]] == toks == [str(t) for t in dmp["token"]]):
        raise ShardError("merged token orders differ between seam, proposals and dump")
    if len(set(toks)) != len(toks):
        raise ShardError("merged tokens contain duplicates (the shards are not log-disjoint)")
    if check_order and expected_tokens is not None:
        exp = list(expected_tokens)
        if toks != exp:
            bad = next((i for i, (x, y) in enumerate(zip(toks, exp)) if x != y), min(len(toks), len(exp)))
            raise ShardError(f"MERGE ORDER != the unsharded run's token order (n {len(toks)} vs {len(exp)}; first difference at row {bad})")
    reps = [json.load(open(p["report"], encoding="utf-8")) for p in P]
    sums = [json.load(open(p["summary"], encoding="utf-8")) for p in P]
    rep = merge_reports(reps, seam, prop, out_props)
    summ = merge_summaries(sums, dmp, argv or sys.argv)
    dmp["meta"] = np.array(json.dumps(summ))
    sp = side_paths(out_seam, out_dump)
    for p in (out_seam, out_props, out_dump, sp["report"], sp["summary"], sp["log"]):
        if os.path.exists(p):
            raise ShardError(f"REFUSING: {p} exists (move it aside; a merge never overwrites)")
    save_npz(out_seam, seam)
    save_npz(out_props, prop)
    _save_json(sp["report"], rep)
    save_npz(out_dump, dmp)
    _save_json(sp["summary"], summ)
    with open(sp["log"], "w", encoding="utf-8", errors="replace") as fo:
        fo.write(f"# merged by ens_shard.py from {len(P)} shard logs (AMENDMENT_1)\n")
        for i, p in enumerate(P):
            fo.write(f"\n===== shard {i}: {p['log']} =====\n")
            if os.path.isfile(p["log"]):
                fo.write(open(p["log"], encoding="utf-8", errors="replace").read())
    return {"rows": len(toks), "shards": len(P), "report": sp["report"], "summary": sp["summary"], "log": sp["log"]}


# ---------------------------------------------------------------- bit-for-bit comparison (CTRL-SHARD)
def compare_npz(a_path, b_path, skip=()):
    """Every array of two npz files, key set, dtype, shape and BYTES equal (NaN-safe), except the keys in skip. Returns (ok, detail)."""
    a, b = load_npz(a_path), load_npz(b_path)
    det = {"keys_a_only": sorted(set(a) - set(b)), "keys_b_only": sorted(set(b) - set(a)), "mismatch": [], "compared": 0, "skipped": sorted(skip)}
    for k in sorted(set(a) & set(b)):
        if k in skip:
            continue
        det["compared"] += 1
        if a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or a[k].tobytes() != b[k].tobytes():
            det["mismatch"].append(k)
    return (not det["keys_a_only"] and not det["keys_b_only"] and not det["mismatch"]), det


def compare_outputs(m_seam, m_props, m_dump, r_seam, r_props, r_dump):
    res = {}
    for what, m, r, skip in (("seam", m_seam, r_seam, ()), ("proposals", m_props, r_props, ()), ("ensemble_dump", m_dump, r_dump, DUMP_SKIP_BITWISE)):
        ok, det = compare_npz(m, r, skip)
        res[what] = {"pass": ok, **det}
    return all(v["pass"] for v in res.values()), res


# ---------------------------------------------------------------- CLI
def _manifest_roots(man_path, root, order=None):
    man = json.load(open(man_path, encoding="utf-8"))
    idx = list(range(man["n_shards"])) if order is None else order
    return man, [os.path.join(root, str(i)) for i in idx]


def cmd_split(a):
    tl = load_tok_log(a.export)
    man, _ = split_to_dir(tl, read_tokens(a.tokens), a.out_dir, a.n_shards, a.logs_per_shard)
    print(f"ZZENS_SPLIT OK n_tokens={man['n_tokens']} n_logs={man['n_logs']} n_shards={man['n_shards']} "
          f"tokens_per_shard={[s['n_tokens'] for s in man['shards']]} sha256={man['tokens_sha256'][:16]}", flush=True)
    return 0


def cmd_check(a):
    asked = read_tokens(a.shard_json)
    ok, pr, info = check_shard(a.root, asked)
    print(f"ZZENS_SHARD_CHECK {'OK' if ok else 'FAIL'} {json.dumps(info)} {'; '.join(pr)}", flush=True)
    return 0 if ok else 1


def cmd_merge(a):
    man, roots = _manifest_roots(a.manifest, a.shards_root)
    exp = unsharded_order(load_tok_log(a.export), [t for s in man["shards"] for t in read_tokens(os.path.join(os.path.dirname(a.manifest), s["file"]))])
    if sha256_tokens(exp) != man["tokens_sha256"]:
        raise ShardError("the manifest's token hash is not the unsharded order of its own shards")
    for i, r in enumerate(roots):
        ok, pr, _ = check_shard(r, read_tokens(os.path.join(os.path.dirname(a.manifest), man["shards"][i]["file"])))
        if not ok:
            raise ShardError(f"shard {i} fails the artifact check: {'; '.join(pr)}")
    info = merge_shards(roots, a.out_seam, a.out_props, a.out_dump, expected_tokens=exp)
    asked = exp
    ok, pr, inf = check_outputs(a.out_seam, a.out_props, a.out_dump, asked)
    print(f"ZZENS_MERGE {'OK' if ok else 'FAIL'} rows={info['rows']} shards={info['shards']} {json.dumps(inf)} {'; '.join(pr)}", flush=True)
    return 0 if ok else 1


def cmd_assert_seam(a):
    asked = read_tokens(a.tokens)
    ok, pr, info = check_outputs(a.seam, a.props, a.dump, asked, expect_n=a.n)
    print(f"ZZENS_SEAM_ASSERT {'OK' if ok else 'FAIL'} {json.dumps(info)} {'; '.join(pr)}", flush=True)
    return 0 if ok else 1


def cmd_ctrl_shard(a):
    man, roots = _manifest_roots(a.manifest, a.shards_root)
    man_dir = os.path.dirname(a.manifest)
    alltoks = [t for s in man["shards"] for t in read_tokens(os.path.join(man_dir, s["file"]))]
    exp = unsharded_order(load_tok_log(a.export), alltoks)
    out = {"manifest": os.path.abspath(a.manifest), "n_tokens": len(exp), "n_shards": man["n_shards"], "regression": bool(a.regression)}
    os.makedirs(a.work_dir, exist_ok=True)
    nm = lambda d: {"seam": os.path.join(d, "stage2_ens_smoke.npz"), "props": os.path.join(d, "stage2_ens_smoke.proposals.npz"), "dump": os.path.join(d, "ens_smoke.npz")}  # noqa: E731
    if not a.regression:
        m = nm(os.path.join(a.work_dir, "merged"))
        merge_shards(roots, m["seam"], m["props"], m["dump"], expected_tokens=exp)
        ok, res = compare_outputs(m["seam"], m["props"], m["dump"], a.ref_seam, a.ref_props, a.ref_dump)
        out.update({"pass": ok, "files": res})
        verdict = f"CTRL-SHARD {'PASS' if ok else 'FAIL'}"
        rc = 0 if ok else 1
    else:
        sw = list(reversed(range(man["n_shards"])))
        swapped = [os.path.join(a.shards_root, str(i)) for i in sw]
        try:                                              # (a) the order check must refuse a swapped shard list
            merge_shards(swapped, *(nm(os.path.join(a.work_dir, "swapped_strict"))[k] for k in ("seam", "props", "dump")), expected_tokens=exp)
            a_detected, a_msg = False, "NOT refused"
        except ShardError as e:
            a_detected, a_msg = True, str(e)
        m = nm(os.path.join(a.work_dir, "swapped_unchecked"))       # (b) with the order check OFF the bit-for-bit comparison must FAIL
        merge_shards(swapped, m["seam"], m["props"], m["dump"], expected_tokens=None, check_order=False)
        ok, res = compare_outputs(m["seam"], m["props"], m["dump"], a.ref_seam, a.ref_props, a.ref_dump)
        b_detected = not ok
        out.update({"swapped_order": sw, "order_check_refused": a_detected, "order_check_message": a_msg, "unchecked_compare_failed": b_detected, "files": res,
                    "pass": bool(a_detected and b_detected)})
        verdict = f"CTRL-SHARD-REGRESSION {'DETECTED (FAIL as required)' if out['pass'] else 'NOT DETECTED (the control is blind)'}"
        rc = 0 if out["pass"] else 1
    json.dump(out, open(a.out_json, "w", encoding="utf-8"), indent=1)
    print(f"ZZENS_CTRL_SHARD {verdict} {json.dumps({k: (v['pass'] if isinstance(v, dict) else v) for k, v in out.get('files', {}).items()})}", flush=True)
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("split")
    s.add_argument("--tokens", required=True)
    s.add_argument("--export", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--n-shards", type=int, default=None)
    s.add_argument("--logs-per-shard", type=int, default=None)
    s = sp.add_parser("check")
    s.add_argument("--root", required=True)
    s.add_argument("--shard-json", required=True)
    s = sp.add_parser("merge")
    for k in ("--manifest", "--shards-root", "--export", "--out-seam", "--out-props", "--out-dump"):
        s.add_argument(k, required=True)
    s = sp.add_parser("assert-seam")
    for k in ("--seam", "--props", "--dump", "--tokens"):
        s.add_argument(k, required=True)
    s.add_argument("--n", type=int, default=None)
    s = sp.add_parser("ctrl-shard")
    for k in ("--manifest", "--shards-root", "--export", "--work-dir", "--ref-seam", "--ref-props", "--ref-dump", "--out-json"):
        s.add_argument(k, required=True)
    s.add_argument("--regression", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "split" and not (a.n_shards or a.logs_per_shard):
        ap.error("split needs --n-shards or --logs-per-shard")
    try:
        return {"split": cmd_split, "check": cmd_check, "merge": cmd_merge, "assert-seam": cmd_assert_seam, "ctrl-shard": cmd_ctrl_shard}[a.cmd](a)
    except ShardError as e:
        print(f"ZZENS_SHARD_ERROR {a.cmd}: {e}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
