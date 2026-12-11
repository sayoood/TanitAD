#!/usr/bin/env python3
"""r9d1_inputs.py -- writes INPUTS.json for ``stack/scripts/r9_d1_verdict.py`` (the refcv9 D1 early-read judge) from the files a D1 read of ``r9e2_roll.sh`` (R9E2_D1_MODE=1) wrote.

    python r9d1_inputs.py --rd <read dir> --out <read dir>/INPUTS.json [--s6c-dir <dir>] [--role-map <D1_ROLE_MAP.json>]

ROLE MAPPING (the D1 read drives the E2 roll, whose two arm slots are hard-named K2 and K0 in every file name and trace dir).  In a D1 read:
    roll slot "K2"  ==  the D1 arm   (run r9e3-<V>_d1,     EMA step 36,000)      files: EVAL_K2.json, S6C_K2_s<S>.json, E2_K2_mapsel/..., families a-side
    roll slot "K0"  ==  the K2 arm   (run r9e2-<V>,        EMA step 6,000)       files: EVAL_K0.json, S6C_K0_s<S>.json, E2_K0_mapsel/..., families b-side
so ``families_s<S>.json`` holds delta = D1 - K2.  The roll writes ``D1_ROLE_MAP.json`` into its OUT dir stating exactly this; this builder REQUIRES it (default
``<rd>/D1_ROLE_MAP.json``, then ``<rd>/../D1_ROLE_MAP.json``) and REFUSES (rc 2, nothing written) unless it says slot K2 = D1 and slot K0 = K2.  The mapping is copied into INPUTS
(``roles``) so the verdict names it.  No camera-blind file is read (a D1 read has none).  The S6c files are per arm per seed (``s6c_dev.py --flat-out``); one that exists must record
``infer_seed`` == its slot and its own ``E2_<slot>_mapsel`` trace; a missing file leaves ``null`` (the judge reads clause (c) NOT-COMPUTABLE).  Provenance: sha256 of every file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SCHEMA = "r9d1-inputs-v1"
JUDGE_SEEDS = ("0", "1")
SEED_KEYS = ("eval_d1", "eval_k2", "s6c_d1", "s6c_k2", "families")
SLOT_OF = {"d1": "K2", "k2": "K0"}                 # the roll's file-name slot for each D1-judge role


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def s6c_name(slot, seed) -> str:
    return f"S6C_{slot}_s{seed}.json"


def _role_map(rd: Path, explicit):
    cands = [Path(explicit)] if explicit else [rd / "D1_ROLE_MAP.json", rd.parent / "D1_ROLE_MAP.json"]
    for p in cands:
        if p.is_file():
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except ValueError as e:
                raise SystemExit(f"[r9d1_inputs] REFUSED: {p} is not JSON ({e})") from None
            try:
                ok = m["slot_K2"]["is"] == "D1" and m["slot_K0"]["is"] == "K2"
            except (KeyError, TypeError):
                ok = False
            if not ok:
                raise SystemExit(f"[r9d1_inputs] REFUSED: {p} does not say slot K2 = D1 and slot K0 = K2 (a role swap would read as evidence): {m!r}")
            return m, p
    raise SystemExit("[r9d1_inputs] REFUSED: no D1_ROLE_MAP.json (pass --role-map): without it nothing proves which roll slot holds D1")


def _s6c_file(s6c_dir, slot, seed):
    if s6c_dir is None:
        return None
    p = Path(s6c_dir) / s6c_name(slot, seed)
    if not p.is_file():
        return None
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        raise SystemExit(f"[r9d1_inputs] REFUSED: {p} is not JSON ({e})") from None
    if not isinstance(rec, dict) or str(rec.get("infer_seed")) != str(seed):
        raise SystemExit(f"[r9d1_inputs] REFUSED: {p} records infer_seed={rec.get('infer_seed') if isinstance(rec, dict) else None!r}, it fills the seed {seed} slot (seeds are separate runs)")
    if f"E2_{slot}_mapsel" not in str(rec.get("trace", "")).replace("\\", "/"):
        raise SystemExit(f"[r9d1_inputs] REFUSED: {p} was scored from trace {rec.get('trace')!r}, not from E2_{slot}_mapsel (a role swap would read as evidence)")
    return p


def build_inputs(rd, seeds=JUDGE_SEEDS, s6c_dir=None, role_map=None) -> dict:
    rd = Path(rd)
    if set(map(str, seeds)) != set(JUDGE_SEEDS):
        raise SystemExit(f"[r9d1_inputs] REFUSED: the judge needs inference seeds 0 AND 1, got {list(seeds)}")
    if s6c_dir is not None and not Path(s6c_dir).is_dir():
        raise SystemExit(f"[r9d1_inputs] REFUSED: --s6c-dir {s6c_dir} is not a directory (an S6c input is a real per-seed file or absent -- never a placeholder)")
    roles, role_path = _role_map(rd, role_map)
    ev = {"eval_d1": rd / f"EVAL_{SLOT_OF['d1']}.json", "eval_k2": rd / f"EVAL_{SLOT_OF['k2']}.json"}
    fam = {s: rd / f"families_s{s}.json" for s in JUDGE_SEEDS}
    missing = [str(p) for p in list(ev.values()) + list(fam.values()) if not p.is_file()]
    if missing:
        raise SystemExit("[r9d1_inputs] REFUSED: required judge input(s) missing: " + ", ".join(missing))
    seeds_out, shas, not_built = {}, {}, []
    for s in JUDGE_SEEDS:
        row = {"eval_d1": str(ev["eval_d1"]), "eval_k2": str(ev["eval_k2"]), "s6c_d1": _str(_s6c_file(s6c_dir, SLOT_OF["d1"], s)),
               "s6c_k2": _str(_s6c_file(s6c_dir, SLOT_OF["k2"], s)), "families": str(fam[s])}
        assert tuple(row) == SEED_KEYS
        seeds_out[s] = row
        not_built += [f"seed{s}.{k}" for k in ("s6c_d1", "s6c_k2") if row[k] is None]
        for v in row.values():
            if v:
                shas[v] = _sha256(Path(v))
    shas[str(role_path)] = _sha256(role_path)
    return {"schema": SCHEMA, "d1_label": "D1", "k2_label": "K2", "roles": roles, "seeds": seeds_out, "not_built": not_built,
            "provenance": {"sha256": shas, "note": "s6c_* null = that arm/seed has no S6c-DEV file; the judge reads clause (c) NOT-COMPUTABLE"}}


def _str(p):
    return None if p is None else str(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s6c-dir", default="", help="holds S6C_<slot>_s<seed>.json (slot K2 = D1, slot K0 = K2), one per arm per seed")
    ap.add_argument("--role-map", default="")
    ap.add_argument("--seeds", default="0,1")
    a = ap.parse_args(argv)
    inputs = build_inputs(a.rd, [s for s in a.seeds.split(",") if s != ""], a.s6c_dir or None, a.role_map or None)
    Path(a.out).write_text(json.dumps(inputs, indent=1) + "\n", encoding="utf-8")
    print(f"[r9d1_inputs] wrote {a.out}; no S6c file (judge reads NOT-COMPUTABLE): {inputs['not_built']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
