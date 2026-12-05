#!/usr/bin/env python3
"""Run the Level 3 navtest seam pass: C1 identity + L3_s0 (+ L3_s1) full-pool models, each through ITS OWN LoRA trunk, on C1's regenerated 64 proposals (PREREG_LEVEL3.md 4.2).
Adapted from level2/navtest/l2_nav_seam.py (copied; level2/ untouched), wrapped in l3_select.py, and RESUMABLE IN CHUNKS OF TOKENS.

    l3_nav_seam.py --ckpt <C1 model_final.pt> --expect-sha256 <64 hex> --pkg <PK> --model s0=<step file>::s0 [--model s1=<step file>::s1] --scorer-precision fp32 --tf32 on
                   --tokens <W3 token json> --yaw-table <navtest yaw table> --work <dir> --seam-out <seam.npz> --props-out <seam.proposals.npz> --dump <l3_dump.npz>
                   [--chunk 500] [--order-from <banked seam.npz>] [--path-check-every 50] [--dry]

Chunks: the token list is cut into contiguous chunks of --chunk tokens; chunk i runs l3_select.py + the harness seam on its own token json into <work>/chunks/cNNNN/.  A chunk that finished leaves
chunk.DONE (sha256 of its four outputs); a re-run SKIPS verified chunks and redoes only the others, so a kill costs at most one chunk.  Every token is independent (batch 1, no sampling, the CTRL-PATH
sample is a function of the token), so the merge of chunks equals a one-shot pass bit for bit (tests/test_l3_navtest.py).  MERGE: rows are put in the order of --order-from (the banked seam's token order,
the harness groups by log so a chunk's own order differs), the three files (seam / proposals / dump) are written atomically, a merged seam.report.json (sums, per-chunk rc) beside the seam.
Before the lock: CTRL-SHA on C1, yaw-table sha256 prefix, refusal if any final output exists.  The lock: stage2_sft.take_lock / release (the dev-box GPU lock), held across ALL chunks, job name refe-l3nav.
--dry prints the first chunk's command and exits 0 (no import of stage2_sft, no lock, nothing run).  Exit: 0 all chunks done and merged; 2 refusal; 3 sha mismatch; 4 a chunk failed (no artifacts); 5 merge refusal.
A chunk's harness rc 1 (the known Deviation-1 frame-control failure on the full navtest, recorded by the L2 chain) is accepted when its three artifacts exist; the rc is recorded per chunk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l3_nav_common as NC  # noqa: E402
import numpy as np  # noqa: E402

SEAM_ROWS, PROPS_ROWS = ("token", "fingerprint", "poses"), ("token", "fingerprint", "proposals", "logits", "pick", "pick20")
DUMP_ROW_PREFIX = ("logits_", "k_")
DUMP_ROWS = ("token", "k_ship", "score_planner", "props20")
PC_KEYS = ("pc_token", "pc_max_abs_dctx", "pc_max_abs_dlogit", "pc_pick_equal")


def build_cmd(a, py_d: str, export: str, frames: str, tokens: str, seam_out: str, props_out: str, dump: str) -> list:
    sel = [py_d, os.path.join(HERE, "l3_select.py"), "--pkg", a.pkg, "--dump", dump, "--scorer-precision", a.scorer_precision, "--tf32", a.tf32, "--path-check-every", str(a.path_check_every)]
    for s in a.model:
        sel += ["--model", s]
    return sel + ["--", os.path.join(a.pkg, "refe", "ego_yaw.py"), "--table", a.yaw_table, "--",
                  "refe_navtest_seam.py", "--ckpt", a.ckpt, "--frames", frames, "--db-dir", "E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits/test", "--export", export,
                  "--tokens", tokens, "--out", seam_out, "--arm", "REFe_l3_c1pass", "--rule", "navsim_v1", "--dump-proposals", props_out]


def split(tokens: list, n: int) -> list:
    return [tokens[i:i + n] for i in range(0, len(tokens), n)]


def chunk_paths(work, i: int) -> dict:
    d = Path(work) / "chunks" / f"c{i:04d}"
    return {"dir": d, "tokens": d / "tokens.json", "seam": d / "seam.npz", "props": d / "seam.proposals.npz", "report": d / "seam.report.json", "dump": d / "l3_dump.npz", "done": d / "chunk.DONE",
            "log": d / "chunk.log"}


def _outputs(P): return [P["seam"], P["props"], P["report"], P["dump"]]


def chunk_verified(P, n_tokens: int) -> bool:
    """chunk.DONE present, every output present with the recorded sha256, and the dump / seam hold exactly the chunk's tokens."""
    if not P["done"].is_file():
        return False
    try:
        rec = json.loads(P["done"].read_text(encoding="utf-8"))
        return bool(all(p.is_file() and NC.sha256_file(p) == rec["sha256"][p.name] for p in _outputs(P)) and rec["n_tokens"] == n_tokens)
    except Exception:  # noqa: BLE001
        return False


def clear_chunk(P):
    """A partial chunk: its own outputs, by literal path, are removed so the redo starts clean (l3_select refuses an existing dump)."""
    for p in _outputs(P) + [P["done"]]:
        if p.is_file():
            p.unlink()


def run_chunks(a, tokens_json: dict, run_chunk, log=print) -> list:
    """Pure driver.  run_chunk(i, P, toks) -> rc runs ONE chunk.  Skips verified chunks.  -> per-chunk records [{i, n, rc, skipped, seconds}] ; raises SystemExit(4) on a failed chunk."""
    toks = list(tokens_json["tokens"])
    recs = []
    for i, ch in enumerate(split(toks, a.chunk)):
        P = chunk_paths(a.work, i)
        P["dir"].mkdir(parents=True, exist_ok=True)
        if chunk_verified(P, len(ch)):
            log(f"chunk {i}: verified, skipped")
            recs.append({"i": i, "n": len(ch), "skipped": True, **json.loads(P["done"].read_text(encoding="utf-8")).get("meta", {})})
            continue
        clear_chunk(P)
        P["tokens"].write_text(json.dumps({**{k: v for k, v in tokens_json.items() if k != "tokens"}, "tokens": ch}), encoding="utf-8")
        t0 = time.time()
        rc = run_chunk(i, P, ch)
        if not all(p.is_file() for p in _outputs(P)):
            log(f"chunk {i}: rc {rc} and artifacts missing")
            raise SystemExit(4)
        sec = round(time.time() - t0, 1)
        P["done"].write_text(json.dumps({"n_tokens": len(ch), "sha256": {p.name: NC.sha256_file(p) for p in _outputs(P)}, "meta": {"rc": rc, "seconds": sec},
                                         "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}), encoding="utf-8")
        recs.append({"i": i, "n": len(ch), "skipped": False, "rc": rc, "seconds": sec})
        log(f"chunk {i}: {len(ch)} tokens rc {rc} {sec} s")
    return recs


def _z(p):
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def _cat(parts: list, rows: tuple, scalars_from_first=True, row_pred=None) -> dict:
    out = {}
    for k in parts[0]:
        if k in rows or (row_pred and row_pred(k)):
            out[k] = np.concatenate([p[k] for p in parts], axis=0)
        else:
            for p in parts[1:]:
                if not np.array_equal(p[k], parts[0][k]):
                    raise SystemExit(f"REFUSED (merge): scalar key {k!r} differs between chunks")
            out[k] = parts[0][k]
    return out


def _perm(tokens: np.ndarray, order: list) -> np.ndarray:
    pos = {str(t): i for i, t in enumerate(tokens)}
    if len(pos) != len(tokens) or set(pos) != set(order) or len(order) != len(pos):
        raise SystemExit(f"REFUSED (merge): chunk tokens ({len(tokens)}, {len(pos)} distinct) are not the asked tokens ({len(order)})")
    return np.array([pos[t] for t in order], np.int64)


def merge(a, tokens: list, order: list, recs: list):
    """Chunks -> the three final files in `order`.  Refuses on any inconsistency.  -> merge info."""
    n_chunks = len(split(tokens, a.chunk))
    S, Pr, Du, reps = [], [], [], []
    for i in range(n_chunks):
        P = chunk_paths(a.work, i)
        S.append(_z(P["seam"])); Pr.append(_z(P["props"])); Du.append(_z(P["dump"])); reps.append(json.loads(P["report"].read_text(encoding="utf-8")))
    seam = _cat(S, SEAM_ROWS)
    props = _cat(Pr, PROPS_ROWS)
    dump_row = lambda k: k in DUMP_ROWS or k.startswith(DUMP_ROW_PREFIX)           # noqa: E731
    metas = [json.loads(str(d["meta"])) for d in Du]
    dump = _cat([{k: v for k, v in d.items() if k != "meta" and k not in PC_KEYS} for d in Du], (), row_pred=dump_row)
    p = _perm(seam["token"], order)
    if not np.array_equal(seam["token"], props["token"]):
        raise SystemExit("REFUSED (merge): seam and proposals tokens differ")
    for k in list(seam):
        if k in SEAM_ROWS:
            seam[k] = seam[k][p]
    pp = _perm(props["token"], order)
    for k in list(props):
        if k in PROPS_ROWS:
            props[k] = props[k][pp]
    pd = _perm(dump["token"], order)
    for k in list(dump):
        if dump_row(k):
            dump[k] = dump[k][pd]
    # CTRL-PATH rows: concatenated, ordered by the asked order
    pcs = {k: np.concatenate([d[k] for d in Du]) for k in PC_KEYS}
    pos = {t: i for i, t in enumerate(order)}
    pco = np.argsort([pos[str(t)] for t in pcs["pc_token"]], kind="stable") if len(pcs["pc_token"]) else np.array([], np.int64)
    dump.update({k: v[pco] for k, v in pcs.items()})
    n = len(order)
    keys0 = {k: metas[0].get(k) for k in ("models", "scorer_precision", "trunk_precision", "tf32_declared", "path_check_every", "regress")}
    for m in metas[1:]:
        if {k: m.get(k) for k in keys0} != keys0:
            raise SystemExit("REFUSED (merge): chunk dumps were written under different models / precision / flags")
    pcm = {"n": int(len(dump["pc_token"])), "all_pick_equal": bool(np.all(dump["pc_pick_equal"])) if len(dump["pc_token"]) else None,
           "max_abs_dctx": float(dump["pc_max_abs_dctx"].max()) if len(dump["pc_token"]) else 0.0, "max_abs_dlogit": float(dump["pc_max_abs_dlogit"].max()) if len(dump["pc_token"]) else 0.0}
    meta = {**{k: v for k, v in metas[0].items() if k not in ("n", "id_pick_match", "seconds", "written", "cuda_max_mem_mb", "path_check", "wrapped_rc", "trunk_state_sha256_after", "trunk_state_sha256_before")},
            "n": n, "id_pick_match": int((dump["k_id"] == dump["k_ship"]).sum()), "seconds": round(sum(m.get("seconds", 0) for m in metas), 1), "path_check": pcm, "n_chunks": n_chunks, "chunk": a.chunk,
            "trunk_state_sha256_before": sorted({m.get("trunk_state_sha256_before") for m in metas}), "trunk_state_sha256_after": sorted({m.get("trunk_state_sha256_after") for m in metas}),
            "trunk_unchanged_every_chunk": all(m.get("trunk_state_sha256_before") == m.get("trunk_state_sha256_after") for m in metas),
            "cuda_max_mem_mb": max([m.get("cuda_max_mem_mb") or 0 for m in metas]), "chunk_rc": [r.get("rc") for r in recs], "merged": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "merge_order": "the asked order (banked seam token order); chunk outputs are in harness (per-log) order"}
    dump["meta"] = np.array(json.dumps(meta, default=str))
    rep = dict(reps[0])
    for k in ("tokens_asked", "rows", "misses"):
        rep[k] = int(sum(r.get(k, 0) for r in reps))
    rep["seconds"] = round(sum(r.get("seconds", 0) for r in reps), 1)
    if all("frame_control" in r for r in reps):
        rep["frame_control"] = {**reps[0]["frame_control"], "n": int(sum(r["frame_control"]["n"] for r in reps)), "max_m": float(max(r["frame_control"]["max_m"] for r in reps))}
    rep.update(merged_from_chunks=n_chunks, chunk_rc=[r.get("rc") for r in recs], proposal_dump=a.props_out, arm="REFe_l3_c1pass")
    rep.pop("miss_examples", None)
    rep.pop("proposals", None)
    for path, data in ((a.seam_out, seam), (a.props_out, props), (a.dump, dump)):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez(tmp, **data)
        os.replace(tmp, path)
    Path(os.path.splitext(a.seam_out)[0] + ".report.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for k in ("--ckpt", "--expect-sha256", "--pkg", "--tokens", "--yaw-table", "--work", "--seam-out", "--props-out", "--dump", "--scorer-precision", "--tf32"):
        ap.add_argument(k, required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--order-from", default=None, help="a seam npz whose token order the merged files take (the banked C1 seam); default: the --tokens order")
    ap.add_argument("--path-check-every", type=int, default=50)
    ap.add_argument("--log", default=None)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    for p in (a.seam_out, a.props_out, a.dump):
        if os.path.exists(p):
            print(f"REFUSING: {p} exists (move it aside)")
            return 2
    got = NC.sha256_file(a.ckpt)
    if got != a.expect_sha256:
        print(f"CTRL-SHA FAIL: {a.ckpt} sha256 {got} != {a.expect_sha256}")
        return 3
    tj = json.load(open(a.tokens, encoding="utf-8"))
    if a.chunk < 1:
        print("REFUSING: --chunk must be >= 1")
        return 2
    if a.dry:
        P = chunk_paths(a.work, 0)
        print("DRY WOULD RUN (per chunk): " + subprocess.list2cmdline(build_cmd(a, "<PY_D>", "<EXPORT>", "<FRAMES>", str(P["tokens"]), str(P["seam"]), str(P["props"]), str(P["dump"]))))
        print(f"DRY {len(split(tj['tokens'], a.chunk))} chunks of <= {a.chunk} tokens; models {a.model}")
        return 0
    os.environ.setdefault("TANITAD_NAVSIM_ROOT", "F:/Archive/devbox-C/navsim")
    sys.path.insert(0, os.path.join(a.pkg, "eval"))
    import stage2_sft as S2                              # its env builder, lock, constants: the seam runs as every stage-2 seam runs
    yaw = NC.sha256_file(a.yaw_table)
    if not yaw.startswith(S2.NAVTEST_YAW_SHA_PREFIX):
        print(f"REFUSING: yaw table sha256 {yaw[:12]} is not {S2.NAVTEST_YAW_SHA_PREFIX}")
        return 2
    print(f"CTRL-SHA PASS C1 {a.expect_sha256}; yaw table {yaw[:12]}; export {S2.EXPORT}", flush=True)
    env = {k: (v.replace("D:/", "E:/") if isinstance(v, str) else v) for k, v in S2.EC.env_driverl().items()}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["L3_BUILD"] = str(NC.BUILD)
    order = [str(t) for t in (np.load(a.order_from, allow_pickle=False)["token"] if a.order_from else tj["tokens"])]
    me = json.dumps({"job": "refe-l3nav", "pid": os.getpid(), "host": socket.gethostname(), "acquired": time.strftime("%Y-%m-%dT%H:%M:%S%z")})

    def run_chunk(i, P, ch):
        cmd = build_cmd(a, S2.PY_D, S2.EXPORT, str(S2.D / "frames"), str(P["tokens"]), str(P["seam"]), str(P["props"]), str(P["dump"]))
        with open(P["log"], "a", encoding="utf-8") as fo:
            fo.write("CMD " + subprocess.list2cmdline(cmd) + "\n")
            fo.flush()
            return subprocess.call(cmd, cwd=os.path.join(a.pkg, "eval"), env=env, stdout=fo, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    S2.take_lock(me)
    print(f"GPU lock taken {time.strftime('%T')}", flush=True)
    t0 = time.time()
    try:
        recs = run_chunks(a, tj, run_chunk, log=lambda s: print(s, flush=True))
    finally:
        S2.release(me)
    try:
        meta = merge(a, tj["tokens"], order, recs)
    except SystemExit as e:
        print(f"ZZL3NAV_SEAM merge refused: {e}")
        return 5
    print(f"ZZL3NAV_SEAM rc=0 seconds={time.time() - t0:.0f} n={meta['n']} id_pick_match={meta['id_pick_match']} path_check={meta['path_check']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
