#!/usr/bin/env python3
"""r10_s3_faminput -- builds the ``families`` input of r10_s3_outcome from the REAL family instruments (open item R10S3-FAMINPUT, WP14). CPU only, PURE: reads JSON dumps.
NEW FILE, OPT-IN: no existing kit file imports it; r10_s3_outcome is unchanged.

SOURCES (per training seed t in s0, s1 and inference seed i in s0, s1; ``sources[t][i] = {"families": <path>, "s3fam": <path>}``):
  families  the four-family pair dump of the navtest read (paired_families_navsim.py; e.g. a1xc-read ``families_A1XC_minus_A1_R8_LEGAL[_s1].json``), direction "<H> - <F>":
              paired/families/tactical/TAC_traj_lat_correct   -> TAC_traj_lat_correct      paired/families/tactical/TAC_traj_lon_correct -> TAC_traj_lon_correct
  s3fam     the s3fam dump (2026-12-11-s3fam/code/s3fam.py ``paired_read``), direction "<H> - <F>":
              families/tactical_goal_setting/tgp_err_m -> tgp_err_m   (else unavailable/tactical_goal_setting {status, n, reason} -> UNAVAILABLE with reason and n)
              families/strategic/<cell> -> s_dec_adherent, s_goal_endpoint_error_m, s_goal_heading_err_rad (DECIDING), s_goal_lateral_offset_m, s_goal_route_progress_token_ratio (beside)
              (else unavailable/strategic -> every strategic cell UNAVAILABLE with that reason and n)
OUTPUT ``{t: {i: {"tactical": {cell: c}, "strategic": {cell: c}}}}``, c = {"status", "delta", "lo", "hi", "n_windows", "n_episodes", "source"} (OK) or {"status", "reason", "n", "source"}.
The delta is the SOURCE's own (H - F, direction checked against the source's ``direction`` string, the arm tags of both dumps must agree and carry the inference seed tag). NOTHING is invented: a
cell the source lacks, a renamed key, a missing family block, or a non-finite number REFUSES with the key path (FamInputRefusal). A cell NO instrument emits is listed in MISSING_INSTRUMENT.
``validate(fams)`` calls r10_s3_outcome.family_guard (the outcome's own validation).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import r10_s3_outcome as O   # noqa: E402

SCHEMA = "r10_s3_faminput-1"
SEEDS = O.SEEDS

#: normalised cell -> (family block of the outcome input, source, key path in that source)
CELL_MAP = {
    "TAC_traj_lat_correct": ("tactical", "families", ("paired", "families", "tactical", "TAC_traj_lat_correct")),
    "TAC_traj_lon_correct": ("tactical", "families", ("paired", "families", "tactical", "TAC_traj_lon_correct")),
    "tgp_err_m": ("tactical", "s3fam", ("families", "tactical_goal_setting", "tgp_err_m")),
    "s_dec_adherent": ("strategic", "s3fam", ("families", "strategic", "s_dec_adherent")),
    "s_goal_endpoint_error_m": ("strategic", "s3fam", ("families", "strategic", "s_goal_endpoint_error_m")),
    "s_goal_heading_err_rad": ("strategic", "s3fam", ("families", "strategic", "s_goal_heading_err_rad")),
    "s_goal_route_progress_token_ratio": ("strategic", "s3fam", ("families", "strategic", "s_goal_route_progress_token_ratio")),
    "s_goal_lateral_offset_m": ("strategic", "s3fam", ("families", "strategic", "s_goal_lateral_offset_m")),
}
#: where an instrument says a whole block cannot be computed: (source, key path of the unavailable record)
UNAVAIL_MAP = {"tgp_err_m": ("s3fam", ("unavailable", "tactical_goal_setting")),
               "strategic": ("s3fam", ("unavailable", "strategic"))}
#: cells the outcome needs that NO instrument emits (HANDOFF_WP14.md). Empty: every DECIDING and beside cell has an emitter; tgp_err_m reads UNAVAILABLE on the real A1X-C seams (no TGP field).
MISSING_INSTRUMENT: tuple = ()


class FamInputRefusal(O.OutcomeRefusal):
    """A source key / cell / family block is missing, renamed, malformed, or the pair direction does not match: NO family input is produced."""


def _load(v, what):
    if isinstance(v, dict):
        return v
    if not isinstance(v, str) or not os.path.isfile(v):
        raise FamInputRefusal(f"{what}: source file {v!r} does not exist")
    return json.load(open(v, encoding="utf-8"))


def _get(doc, path, what):
    cur, walked = doc, []
    for k in path:
        walked.append(k)
        if not isinstance(cur, dict) or k not in cur:
            raise FamInputRefusal(f"{what}: key path {'/'.join(walked)} is absent (looked for {'/'.join(path)})")
        cur = cur[k]
    return cur


def _has(doc, path):
    cur = doc
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return False
        cur = cur[k]
    return True


def _norm_tag(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def check_direction(fam_doc: dict, s3_doc: dict, h: str, f: str, i: str, where: str) -> None:
    """both dumps must read H - F, agree with each other, and carry the inference-seed tag (``_s1`` for i1, none for i0)."""
    d1 = _get(fam_doc, ("direction",), f"{where}[families]")
    d2 = _get(s3_doc, ("direction",), f"{where}[s3fam]")
    for d, w in ((d1, "families"), (d2, "s3fam")):
        parts = [p.strip() for p in str(d).split(" - ")]
        if len(parts) != 2:
            raise FamInputRefusal(f"{where}[{w}]: direction {d!r} is not '<H> - <F>'")
        a, b = (_norm_tag(re.sub(r"_?s1$", "", p)) for p in parts)
        if not (a.startswith(_norm_tag(h)) and b.startswith(_norm_tag(f))):
            raise FamInputRefusal(f"{where}[{w}]: direction {d!r} is not {h} - {f} (a sign swap would flip every delta)")
        seed_tag = bool(re.search(r"_s1$", parts[0])) if w == "families" else bool(re.search(r"_s1\b", str(s3_doc.get("_label", ""))))
        if seed_tag != (i == "s1"):
            raise FamInputRefusal(f"{where}[{w}]: the dump carries seed tag {'s1' if seed_tag else 's0'} but was mapped to inference seed {i} (direction {d!r}, label {s3_doc.get('_label')!r})")


def _ok_cell(raw: dict, where: str, src: str, path) -> dict:
    status = raw.get("status", "OK")
    if status != "OK":
        n = raw.get("n", raw.get("n_windows"))
        return {"status": status, "reason": raw.get("reason") or f"source status {status} at {'/'.join(path)}", "n": n, "source": f"{src}:{'/'.join(path)}"}
    out = {"status": "OK", "source": f"{src}:{'/'.join(path)}"}
    for k in ("delta", "lo", "hi"):
        v = _get(raw, (k,), where)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise FamInputRefusal(f"{where}: {'/'.join(path)}/{k} = {v!r} is not a finite number")
        out[k] = float(v)
    for k in ("n_windows", "n_episodes"):
        if k in raw:
            out[k] = raw[k]
    return out


def _unavail(rec: dict, where: str, src: str, path) -> dict:
    return {"status": rec.get("status", "UNAVAILABLE"), "reason": rec.get("reason") or "no reason recorded by the instrument", "n": rec.get("n"), "source": f"{src}:{'/'.join(path)}"}


def build_pair(fam_doc: dict, s3_doc: dict, where: str) -> dict:
    docs = {"families": fam_doc, "s3fam": s3_doc}
    res = {"tactical": {}, "strategic": {}}
    for cell in MISSING_INSTRUMENT:
        raise FamInputRefusal(f"{where}: no instrument emits {cell}")
    for cell, (blk, src, path) in CELL_MAP.items():
        d = docs[src]
        if _has(d, path):
            res[blk][cell] = _ok_cell(_get(d, path, f"{where}[{src}]"), f"{where}[{src}][{cell}]", src, path)
            continue
        ukey = "tgp_err_m" if cell == "tgp_err_m" else ("strategic" if blk == "strategic" else None)
        if ukey and _has(d, UNAVAIL_MAP[ukey][1]):
            rec = _get(d, UNAVAIL_MAP[ukey][1], f"{where}[{src}]")
            res[blk][cell] = _unavail(rec, f"{where}[{src}][{cell}]", src, UNAVAIL_MAP[ukey][1])
            continue
        # neither the cell nor the instrument's own unavailable record: name the key path, refuse
        _get(d, path, f"{where}[{src}] cell {cell}")
    return res


def build(sources: dict, h: str = "A1XC", f: str = "A1") -> dict:
    """sources[t][i] = {"families": path|dict, "s3fam": path|dict}, t, i in s0, s1 -> the outcome's ``families`` input."""
    out = {}
    for t in SEEDS:
        if not isinstance(sources, dict) or t not in sources:
            raise FamInputRefusal(f"missing source: sources[{t!r}]")
        out[t] = {}
        for i in SEEDS:
            if not isinstance(sources[t], dict) or i not in sources[t]:
                raise FamInputRefusal(f"missing source: sources[{t!r}][{i!r}]")
            sp = sources[t][i]
            where = f"sources[{t}][{i}]"
            for k in ("families", "s3fam"):
                if not isinstance(sp, dict) or k not in sp:
                    raise FamInputRefusal(f"missing source: {where}[{k!r}]")
            fam, s3 = _load(sp["families"], f"{where}[families]"), _load(sp["s3fam"], f"{where}[s3fam]")
            check_direction(fam, s3, h, f, i, where)
            out[t][i] = build_pair(fam, s3, where)
    return out


def validate(fams: dict) -> dict:
    """the outcome's OWN family validation (r10_s3_outcome.family_guard); raises OutcomeRefusal on an absent / malformed cell, returns the guard record."""
    return O.family_guard(fams)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="r10_s3_faminput.py", description="map the real family dumps (four-family pair + s3fam) into r10_s3_outcome's families input")
    ap.add_argument("--sources", required=True, help='JSON {"s0": {"s0": {"families": p, "s3fam": p}, "s1": {...}}, "s1": {...}} (training seed -> inference seed)')
    ap.add_argument("--out", required=True)
    ap.add_argument("--h", default="A1XC", help="arm tag of H in the direction string")
    ap.add_argument("--f", default="A1", help="arm tag of F in the direction string")
    a = ap.parse_args(argv)
    try:
        fams = build(json.load(open(a.sources, encoding="utf-8")), a.h, a.f)
        g = validate(fams)
    except (FamInputRefusal, O.OutcomeRefusal) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    json.dump({"schema": SCHEMA, "families": fams, "guard_preview": {"holds": g["holds"], "incomplete": g["incomplete"], "missing_cells": g["missing_cells"]}}, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
