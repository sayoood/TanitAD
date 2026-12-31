#!/usr/bin/env python3
"""r9e3_inputs.py -- writes INPUTS.json for ``stack/scripts/r9_e3_verdict.py`` (the sealed refcv9 E3 final-read judge) from the files the E3 roll wrote.  NEW file (E3-READ, 2026-11-29).

    python r9e3_inputs.py --rd <read dir> --run-summary <E3 run dir>/summary.json --out <read dir>/INPUTS.json [--allow-open-kbase]

The judge's INPUTS.json is a CLOSED key set (``r9_e3_verdict.INPUT_KEYS`` / ``PERC_KEYS`` / ``SEED_KEYS``); this writer emits exactly those keys and nothing else.  File names inside ``--rd``::

    kbase.json                                     r9e3_kbase.py
    EVAL_R9.json  EVAL_R8.json                     r9_e1_eval.py --split hold            (T0; perception is deterministic: read once)
    MAP_PAIRED.json                                r9e3_map_paired.py                    (T0, hold)
    per inference seed S in {0, 1}:
      s6c/S6C_R9_s<S>.json                         s6c_hold3.py --judge-out  (refcv9 S6c-HOLD, T1)
      compliance_s<S>.json                         r9e3_compliance.py          (T1, hold)
      families_s<S>.json  distkeep_s<S>.json       r9e3_readers.py families / distkeep  (T1, all)
      w12_s<S>.json                                r9_e3_w12.py                (T1, all)
      camblind_s<S>.json  egofloor_s<S>.json       r9e3_readers.py camblind / egofloor  (T1, all)

REFUSES (rc 2, nothing written) on: a missing or empty file (the judge would read it NOT-COMPUTABLE; after a roll that is a harness fault to see, not a verdict); an unreadable JSON; a
``--run-summary`` that is not ``done: true`` at ``final_step`` 73280; a DEV / unstamped / wrong-tier / wrong-seed document or one file in both seed slots (the judge's OWN ``load_all`` is
run on the assembled dict: this writer does not re-implement the stamp rules); an open K-BASE (``forward_refit_reproduces`` null) unless ``--allow-open-kbase`` (the judge then reads INCOMPLETE).
Provenance: the sha256 of every referenced file goes to ``<out>.provenance.json`` BESIDE INPUTS.json, never inside it (the judge REFUSES an unknown INPUTS.json key).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = "r9e3-inputs-v1"
SEEDS = ("0", "1")
SCORED_EMA_STEP = 73280
PERC_FILES = {"eval_r9": "EVAL_R9.json", "eval_r8": "EVAL_R8.json", "map_paired": "MAP_PAIRED.json"}
SEED_FILES = {"s6c_r9": "s6c/S6C_R9_s{s}.json", "compliance": "compliance_s{s}.json", "families": "families_s{s}.json", "distkeep": "distkeep_s{s}.json", "w12": "w12_s{s}.json",
              "camblind": "camblind_s{s}.json", "egofloor": "egofloor_s{s}.json"}


class InputsRefused(Exception):
    pass


def load_judge(path=None):
    cands = [Path(path)] if path else [HERE.parents[1] / "scripts" / "r9_e3_verdict.py"]
    for p in cands:
        if p.is_file():
            spec = importlib.util.spec_from_file_location("r9_e3_verdict", p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m
    raise InputsRefused(f"the judge r9_e3_verdict.py not found at {cands}")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_run_summary(path) -> dict:
    try:
        s = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise InputsRefused(f"--run-summary {path}: unreadable ({e})") from None
    if s.get("done") is not True or int(s.get("final_step", -1)) != SCORED_EMA_STEP:
        raise InputsRefused(f"--run-summary {path}: done={s.get('done')!r} final_step={s.get('final_step')!r}; the E3 candidate is the EMA at {SCORED_EMA_STEP} of a finished run")
    return {"path": str(path), "sha256": _sha(Path(path)), "final_step": int(s["final_step"]), "arm": s.get("arm")}


def build_inputs(rd, run_summary, *, allow_open_kbase=False, judge=None):
    """-> (INPUTS dict, provenance dict).  Raises InputsRefused."""
    rd = Path(rd)
    V = judge or load_judge()
    summ = check_run_summary(run_summary)
    paths = {"kbase": rd / "kbase.json", **{k: rd / v for k, v in PERC_FILES.items()}}
    for s in SEEDS:
        for k, v in SEED_FILES.items():
            paths[f"{k}@{s}"] = rd / v.format(s=s)
    missing = [str(p) for p in paths.values() if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise InputsRefused("required judge input(s) missing or empty: " + ", ".join(missing))
    try:
        kb = json.loads(paths["kbase"].read_text(encoding="utf-8"))
    except ValueError as e:
        raise InputsRefused(f"kbase.json is not JSON ({e})") from None
    if not isinstance(kb, dict) or not isinstance(kb.get("sha256_match"), bool) or "forward_refit_reproduces" not in kb:
        raise InputsRefused("kbase.json must carry boolean sha256_match and forward_refit_reproduces (bool|null)")
    if kb["forward_refit_reproduces"] is None and not allow_open_kbase:
        raise InputsRefused("K-BASE is OPEN (forward_refit_reproduces null): run the forward re-fit, or pass --allow-open-kbase to let the judge read INCOMPLETE")
    inputs = {"refcv9_label": "refcv9", "reference_label": "refcv8", "scored_ema_step": SCORED_EMA_STEP, "kbase": str(paths["kbase"]),
              "perception": {k: str(paths[k]) for k in PERC_FILES},
              "seeds": {s: {k: str(paths[f"{k}@{s}"]) for k in SEED_FILES} for s in SEEDS}}
    assert set(inputs) == V.INPUT_KEYS and set(inputs["perception"]) == V.PERC_KEYS and all(set(inputs["seeds"][s]) == V.SEED_KEYS for s in SEEDS)
    try:
        V.load_all(inputs)                                   # the judge's own stamp / split / tier / seed / same-bytes refusals
    except V.Refused as e:
        raise InputsRefused(f"the judge would REFUSE this input set: {e}") from None
    prov = {"schema": SCHEMA, "run_summary": summ, "sha256": {k: _sha(p) for k, p in paths.items()}, "judge_sha256": _sha(Path(V.__file__)),
            "kbase_open": kb["forward_refit_reproduces"] is None}
    return inputs, prov


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rd", required=True)
    ap.add_argument("--run-summary", required=True, help="the E3 run dir's summary.json (done true, final_step 73280)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-open-kbase", action="store_true")
    ap.add_argument("--judge", default=None, help="path of r9_e3_verdict.py (default: stack/scripts beside this tree)")
    a = ap.parse_args(argv)
    for stale in (Path(a.out), Path(a.out + ".provenance.json")):          # a refused run must never leave an earlier INPUTS.json that looks current (this tool's own output)
        stale.unlink(missing_ok=True)
    try:
        inputs, prov = build_inputs(a.rd, a.run_summary, allow_open_kbase=a.allow_open_kbase, judge=load_judge(a.judge))
    except InputsRefused as e:
        print(f"[r9e3_inputs] REFUSED: {e}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.write_text(json.dumps(inputs, indent=1) + "\n", encoding="utf-8")
    Path(str(out) + ".provenance.json").write_text(json.dumps(prov, indent=1) + "\n", encoding="utf-8")
    print(f"[r9e3_inputs] wrote {out} (+ .provenance.json); kbase_open={prov['kbase_open']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
