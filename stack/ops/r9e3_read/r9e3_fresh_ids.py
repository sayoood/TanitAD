#!/usr/bin/env python3
"""r9e3_fresh_ids.py -- re-derive the RAW clip ids of H2cn9's fresh-clip kit from the banked sha12 lists.  CPU only, NO download.  NEW file (hold_r9_h2cn9_gather, 2026-11-30).

Why: refcv9_l1c banked only ``select/final_ids_fresh_sha12.json`` (300 ids = sha256(clip_id)[:12], ascending) + ``candidates_sha12.json`` + ``fetch_manifest_sha12.json``; the raw ids lived on F:/l1c (deleted).
The programme's corpus index is ``<tanitad-data>/physicalai/clip_index.parquet`` (306,152 clips, columns clip_is_valid / chunk / split, index clip_id): sha256 over its ids inverts the list.

    python -X utf8 r9e3_fresh_ids.py --clip-index C:/Users/Admin/tanitad-data/physicalai/clip_index.parquet --select-dir <refcv9_l1c/select> --out F:/refcv9_e3/h2cn9/fresh_ids/final_ids_fresh.json

REFUSES (rc 4, nothing written): a listed sha12 that no index id hashes to (MISS), a sha12 that two index ids hash to (COLLISION), a duplicate in the list, a count other than the list's own ``n``, an id the
index marks invalid, an id whose index chunk differs from candidates_sha12.json's chunk for that sha12, a sha12 that is absent from candidates_sha12.json or from fetch_manifest_sha12.json (no size row).
Raw ids are written ONLY to ``--out`` (a local file, never to the repo, never printed); stdout carries counts and the size estimate.
The size estimate is the sum of the SAME clips' mp4 + egomotion bytes MEASURED by the 2026-10 l1c fetch (fetch_manifest_sha12.json) -- an ESTIMATE for a re-fetch, plus ~37 KB of intrinsics per chunk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

INTRINSICS_BYTES_PER_CHUNK = 37_000                         # l1c_select.py: "the intrinsics chunk parquets are tiny (~37 KB)"


def _fail(msg: str):
    print(f"[fresh-ids] REFUSING: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(4)


def sha12_of(clip_id: str) -> str:
    return hashlib.sha256(str(clip_id).encode("utf-8")).hexdigest()[:12]


def invert(index_ids, wanted, digest=sha12_of) -> dict:
    """{sha12: [index ids]} for the wanted digests only (one pass over the index)."""
    w = set(wanted)
    out: dict = {}
    for cid in index_ids:
        d = digest(cid)
        if d in w:
            out.setdefault(d, []).append(str(cid))
    return out


def resolve(index, final: dict, candidates: dict, manifest: dict, digest=sha12_of) -> dict:
    """``index``: a DataFrame indexed by clip_id with ``clip_is_valid`` and ``chunk``.  Returns {"rows": [...], "n_resolved", "payload_bytes", "n_chunks", "estimated_download_bytes", ...} or REFUSES."""
    want = list(final["sha12"])
    if len(set(want)) != len(want):
        _fail(f"the final list holds duplicates ({len(want)} entries, {len(set(want))} distinct)")
    if "n" in final and int(final["n"]) != len(want):
        _fail(f"the final list says n={final['n']} but holds {len(want)}")
    cand = {r["sha12"]: r for r in candidates["candidates_sha12"]}
    man = {r["sha12"]: r for r in manifest["rows"]}
    inv = invert(index.index, want, digest)
    miss = [d for d in want if d not in inv]
    if miss:
        _fail(f"{len(miss)} of {len(want)} sha12 digests match no clip in the index (MISS), e.g. {miss[:3]}")
    coll = [d for d in want if len(inv[d]) != 1]
    if coll:
        _fail(f"{len(coll)} sha12 digests match more than one index clip (COLLISION), e.g. {coll[:3]}")
    rows = []
    for rank, d in enumerate(want):
        cid = inv[d][0]
        if d not in cand:
            _fail(f"sha12 {d} is not in candidates_sha12.json")
        if d not in man:
            _fail(f"sha12 {d} has no row in fetch_manifest_sha12.json (no size estimate)")
        r = index.loc[cid]
        if not bool(r["clip_is_valid"]):
            _fail(f"sha12 {d}: the index marks the clip invalid")
        if int(r["chunk"]) != int(cand[d]["chunk"]) or int(man[d]["chunk"]) != int(cand[d]["chunk"]):
            _fail(f"sha12 {d}: index chunk {int(r['chunk'])} != candidates chunk {cand[d]['chunk']} / manifest chunk {man[d]['chunk']}")
        rows.append({"clip_id": cid, "sha12": d, "chunk": int(r["chunk"]), "rank": rank, "rig": cand[d].get("rig"), "mp4_bytes": int(man[d]["mp4_bytes"]), "ego_bytes": int(man[d]["ego_bytes"])})
    payload = sum(r["mp4_bytes"] + r["ego_bytes"] for r in rows)
    n_chunks = len({r["chunk"] for r in rows})
    return {"rows": rows, "n_listed": len(want), "n_resolved": len(rows), "n_chunks": n_chunks, "payload_bytes": payload, "intrinsics_bytes_est": n_chunks * INTRINSICS_BYTES_PER_CHUNK,
            "estimated_download_bytes": payload + n_chunks * INTRINSICS_BYTES_PER_CHUNK, "n_collisions": 0, "n_misses": 0, "index_rows": int(len(index))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip-index", required=True)
    ap.add_argument("--select-dir", required=True, help="dir holding final_ids_fresh_sha12.json, candidates_sha12.json, fetch_manifest_sha12.json")
    ap.add_argument("--out", required=True, help="local file for the RAW ids (list of {clip_id, sha12, chunk, rank}); never the repo")
    a = ap.parse_args(argv)
    import pandas as pd
    sd = Path(a.select_dir)
    ld = lambda n: json.loads((sd / n).read_text(encoding="utf-8"))          # noqa: E731
    res = resolve(pd.read_parquet(a.clip_index), ld("final_ids_fresh_sha12.json"), ld("candidates_sha12.json"), ld("fetch_manifest_sha12.json"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([{k: r[k] for k in ("clip_id", "sha12", "chunk", "rank")} for r in res["rows"]], indent=1) + "\n", encoding="utf-8")
    print(f"[fresh-ids] resolved {res['n_resolved']}/{res['n_listed']} (misses 0, collisions 0) over {res['index_rows']} index clips; {res['n_chunks']} chunks; "
          f"mp4+ego payload {res['payload_bytes'] / 1e9:.3f} GB (MEASURED by the 2026-10 fetch), ESTIMATED re-download {res['estimated_download_bytes'] / 1e9:.3f} GB -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
