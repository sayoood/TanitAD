#!/usr/bin/env python3
"""s6c_hold3.py -- ``s6c_hold.py`` (UNCHANGED, imported) + the two things the E3 judge needs from it.  NEW file (E3-READ, 2026-11-29).

  (1) EDGE-CONTACT and LANE-CROSS per-window vectors.  ``s6c_hold`` captures only the first ``paired_cell`` call (the BASE ``off_drivable`` vector).  ``mapsel_score`` makes the three
      calls in ``MAP_METRICS`` order (off_drivable, edge_contact, lane_cross) for the first non-BASE arm of the S6c set, each with the BASE vector as the second argument; this wrapper
      keeps all three and CHECKS each against the scorer's own BASE rate and n (a wrong order or a changed scorer REFUSES).  Saved to ``<out>/compliance_vecs_<subset>.npz``
      (``off_drivable`` / ``edge_contact`` / ``lane_cross`` / ``eid`` / ``clip``) for ``r9e3_compliance.py`` (the paired r9 - r8 rows).
  (2) The judge's ``s6c_r9`` SHAPE.  ``s6c_hold.py`` writes a FLAT read (``subset``, ``rate``, ``bootstrap``); the judge reads ``HOLD.rate`` / ``HOLD.bootstrap`` / ``HOLD.subset``.  The
      ``--judge-out`` file is ``{"HOLD": <the read>, "infer_seed", "tier", "split", "schema"}``.  Only ``--subset hold`` may feed it (a dev / all control read is refused here).

    python s6c_hold3.py --mapsel-code D [--l2-code D2] --split DEV_HOLD_SPLIT.json --subset hold --seed S --trace T.npz --rast R --out <score dir> --read-out flat.json --judge-out S6C_R9_sS.json
Run it on the dev box (needs the banked refcv8 eval artifacts, see r9e2_s6c_resume.sh); CPU only.  Runs the same scorer on the refcv9 AND the refcv8 trace.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s6c_hold as H  # noqa: E402  (UNCHANGED sibling; it puts r9e2_read on sys.path)

METRICS = ("off_drivable", "edge_contact", "lane_cross")
SCHEMA = "r9e3-s6c-hold-judge-v1"
CAP3: dict = {"calls": []}


def make_capture3(PR, census):
    """Replacement for ``s6c_hold.make_paired_capture``: the first three calls' BASE vectors -> CAP3; the first also fills census base_vec / base_eid (what summarize reads)."""
    orig = PR.paired_cell

    def paired_cell(x, base, eid, *a, **kw):
        n = len(CAP3["calls"])
        if n < len(METRICS):
            CAP3["calls"].append({"metric": METRICS[n], "base": np.asarray(base, float).copy(), "eid": np.asarray(list(eid)).copy()})
            if n == 0:
                census["base_vec"], census["base_eid"] = CAP3["calls"][0]["base"], CAP3["calls"][0]["eid"]
        return orig(x, base, eid, *a, **kw)
    return orig, paired_cell


def check_vectors(calls, base_rows: dict) -> dict:
    """Each captured BASE vector must reproduce the scorer's own ``arms.BASE.<metric>`` rate and n.  REFUSES otherwise.  -> {metric: {rate, n}}."""
    if len(calls) != len(METRICS):
        raise SystemExit(f"[s6c-hold3] refusing: captured {len(calls)} paired_cell call(s), expected {len(METRICS)} (off_drivable, edge_contact, lane_cross)")
    out = {}
    for c in calls:
        v, ref = c["base"], base_rows[c["metric"]]
        fin = np.isfinite(v)
        if int(fin.sum()) != int(ref["n"]) or not fin.any() or not math.isclose(float(v[fin].mean()), float(ref["rate"]), rel_tol=0, abs_tol=1e-12):
            raise SystemExit(f"[s6c-hold3] refusing: the captured {c['metric']} vector (n={int(fin.sum())}) does not reproduce the scorer's BASE row {ref} -- call order changed?")
        out[c["metric"]] = {"rate": float(ref["rate"]), "n": int(ref["n"])}
    return out


def judge_doc(read: dict, seed, split) -> dict:
    if read.get("subset") != "hold":
        raise SystemExit(f"[s6c-hold3] refusing: the judge file is the HOLD read; got subset {read.get('subset')!r}")
    return {"schema": SCHEMA, "HOLD": read, "infer_seed": int(seed), "tier": read["tier"], "split": str(split), "estimator": read["estimator"], "better": "lower"}


def _val(flag, argv):
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    judge_out = _val("--judge-out", argv)
    if judge_out:
        i = argv.index("--judge-out")
        del argv[i:i + 2]
    sub, outdir, read_out = _val("--subset", argv), _val("--out", argv), _val("--read-out", argv)
    if judge_out and sub != "hold":
        raise SystemExit("[s6c-hold3] refusing: --judge-out takes --subset hold only")
    H.make_paired_capture = make_capture3
    CAP3["calls"].clear()
    rc = H.main(argv)
    if rc not in (0, None):
        return int(rc)
    res = json.loads((Path(outdir) / "MAPSEL_RESULT.json").read_text(encoding="utf-8"))
    base_rows = {m: res["map_compliance"]["S6c"]["arms"]["BASE"][m] for m in METRICS}
    chk = check_vectors(CAP3["calls"], base_rows)
    c = CAP3["calls"]
    if not all(np.array_equal(x["eid"], c[0]["eid"]) for x in c):
        raise SystemExit("[s6c-hold3] refusing: the three captured calls carry different episode vectors")
    clip = np.load(Path(outdir) / f"base_vec_{sub}.npz")["clip"]
    np.savez_compressed(Path(outdir) / f"compliance_vecs_{sub}.npz", eid=c[0]["eid"], clip=clip, **{x["metric"]: x["base"] for x in c})
    flat = json.loads(Path(read_out).read_text(encoding="utf-8"))
    flat["compliance_base_rows"] = chk
    Path(read_out).write_text(json.dumps(flat, indent=1), encoding="utf-8")
    if judge_out:
        Path(judge_out).write_text(json.dumps(judge_doc(flat, flat["infer_seed"], flat["split"]), indent=1), encoding="utf-8")
        print(f"[s6c-hold3] judge file -> {judge_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
