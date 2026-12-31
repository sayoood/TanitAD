#!/usr/bin/env python3
"""fan_dump_mask -- L7-NS-4 W2: the L7-NS-1 q-tap fan roll (``fan_dump_q.py``, imported UNCHANGED) PLUS A1's two emission masks.

    python fan_dump_mask.py <pkg_code_dir> --fan-dump on [--expect-n 149] [--part-every 100] [--q-expect-passes 2] [--q-expect-parts 117,32]
                            [--i5-abort-first N] -- <run_bridge8 argv>

What it adds to the banked dump (BUILD_PLAN sec. 1, PREREG sec. 10 C-MASK): the model output keys ``ceil_keep`` [149] bool (refc.py:4016, the set-speed ceiling
mask) and ``r8_emit_keep`` [149] bool (refc.py:3979), written beside ``reach_keep`` in ``fan_<arm>.npz``.  A1's argmax ranks over
``survivors = reach_keep & ceil_keep & r8_emit_keep`` (empty set => the whole fan, refc.py:3855-3860 comment).

* A MISSING key is REFUSED (``DumpRefused``), never read as an all-true mask: both keys are put into ``fan_dump.REQUIRED_KEYS``.
* In-roll invariant **I5**: argmax(sel_score over survivors) == sel_idx.  The result is stored per token as ``i5_agree`` (bool).  A disagreement within the first
  ``--i5-abort-first`` tokens (default 20) aborts the roll at once (a wrong mask definition shows in seconds); later disagreements are recorded and counted in
  ``fan_dump_mask_record.json`` (C-MASK reads the 100 % rate; a roll of 1.3 h must not die on token 3,000 and lose the rest).
* Everything else (I1-I4, pairing proof, the q tap, parts, merge, rows cross-check) is the imported code path, so the original fan / q keys are the E-NS-HEAD / L7-NS-1
  bytes (C-FAN compares them against the bank on the same device).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.environ.get("L7NS1_CODE", ""), os.environ.get("FANHEAD_CODE", ""),
           "E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns1_build/code", "E:/Projects/TanitAD-artifacts/mm/x2pod/fanhead_build/code"):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)
import fan_dump as FD  # noqa: E402
import fan_dump_q as QD  # noqa: E402

MASK_KEYS = ("ceil_keep", "r8_emit_keep", "sel_score_v3")
MASK_RECORD = "fan_dump_mask_record.json"
I5_ABORT_FIRST = 20


def e9_rank_np(blended, reach, ceil, emit) -> np.ndarray:
    """numpy mirror of ``refc_v3.e9_rank`` (refc_v3.py:1025-1052), op for op: reach mask, then ceiling mask unless that empties the row, then the emission mask
    (an emission-dead row falls back to ``blended`` masked by emit alone).  Returns the ranking vector whose argmax IS A1's emitted ``sel_idx``."""
    ninf = np.float32(-np.inf)
    blended = np.asarray(blended, np.float32)
    rank = np.where(np.asarray(reach, bool), blended, ninf)
    both = np.where(np.asarray(ceil, bool), rank, ninf)
    rank = rank if not np.isfinite(both).any() else both
    emit = np.asarray(emit, bool)
    r2 = np.where(emit, rank, ninf)
    return r2 if np.isfinite(r2).any() else np.where(emit, blended, ninf)


def survivors_from_row(row: dict) -> np.ndarray:
    """A1's argmax support = the finite entries of the e9 ranking.  Missing key => refusal (the keys are REQUIRED upstream)."""
    for k in ("sel_score_v3", "reach_keep") + MASK_KEYS:
        if k not in row:
            raise FD.DumpRefused(f"row carries no {k!r}: a missing key is REFUSED, never read as an all-true mask")
    return np.isfinite(e9_rank_np(row["sel_score_v3"], row["reach_keep"], row["ceil_keep"], row["r8_emit_keep"]))


def masked_argmax(score: np.ndarray, keep: np.ndarray) -> int:
    s = np.where(keep, np.asarray(score, np.float32), np.float32(-np.inf))
    return int(np.argmax(s))


class MaskQFanDumper(QD.QFanDumper):
    def __init__(self, *a, i5_abort_first: int = I5_ABORT_FIRST, **k):
        super().__init__(*a, **k)
        self.i5_abort_first = int(i5_abort_first)
        self.i5 = {"n": 0, "n_agree": 0, "first_disagreements": [], "n_empty_survivor_rows": 0, "n_survivors_min": 10 ** 9, "n_survivors_sum": 0}

    def after_model(self, tok, seed, arm, res):
        row = self.cur
        if row is not None:
            for k in MASK_KEYS:
                if k not in row:
                    raise FD.DumpRefused(f"{tok}: the forward output carries no {k!r} (A1's emission mask); REFUSED, not an all-true default")
                if row[k].shape != (self.n_expected,) or (k != "sel_score_v3" and row[k].dtype != np.bool_):
                    raise FD.DumpRefused(f"{tok}: {k} is {row[k].dtype} {row[k].shape}, expected bool ({self.n_expected},)")
            if "sel_score" not in row or "reach_keep" not in row:
                raise FD.DumpRefused(f"{tok}: sel_score / reach_keep missing from the output; I5 cannot run")
            keep = survivors_from_row(row)
            raw = np.isfinite(e9_rank_np(row["sel_score_v3"], row["reach_keep"], row["ceil_keep"], row["r8_emit_keep"]))
            rk = e9_rank_np(row["sel_score_v3"], row["reach_keep"], row["ceil_keep"], row["r8_emit_keep"])
            legacy = masked_argmax(row["sel_score"], keep) == int(row["sel_idx"])
            row["i5_legacy_sel_score_agree"] = np.bool_(legacy)
            st = self.i5
            st["n_empty_survivor_rows"] += int(not (np.asarray(row["reach_keep"], bool) & np.asarray(row["ceil_keep"], bool) & np.asarray(row["r8_emit_keep"], bool)).any())
            ns = int(keep.sum())
            st["n_survivors_min"] = min(st["n_survivors_min"], ns)
            st["n_survivors_sum"] += ns
            agree = int(np.argmax(rk)) == int(row["sel_idx"])
            st["n_legacy_agree"] = st.get("n_legacy_agree", 0) + int(legacy)
            row["i5_agree"] = np.bool_(agree)
            st["n"] += 1
            st["n_agree"] += int(agree)
            if not agree:
                if len(st["first_disagreements"]) < 10:
                    st["first_disagreements"].append({"token": tok, "sel_idx": int(row["sel_idx"]), "masked_argmax": int(np.argmax(rk)),
                                                      "n_survivors": ns})
                if st["n"] <= self.i5_abort_first:
                    raise FD.DumpRefused(f"I5 {tok}: argmax(e9 rank over sel_score_v3) != sel_idx within the first {self.i5_abort_first} tokens "
                                         f"(e9 argmax {int(np.argmax(rk))} vs sel_idx {int(row['sel_idx'])}, {ns} survivors): the mask definition is wrong")
        return super().after_model(tok, seed, arm, res)


def _flag(argv, flag, default):
    return argv[argv.index(flag) + 1] if flag in argv else default


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: fan_dump_mask.py <pkg_code_dir> --fan-dump on [...] [--i5-abort-first N] -- <run_bridge8 argv>", file=sys.stderr)
        return 2
    cut = argv.index("--")
    head, tail = argv[:cut], argv[cut + 1:]
    abort_first = int(_flag(head, "--i5-abort-first", I5_ABORT_FIRST))
    if "--i5-abort-first" in head:                         # strip our own flag before the imported main parses ``head``
        i = head.index("--i5-abort-first")
        head = head[:i] + head[i + 2:]
    argv = head + ["--"] + tail
    holder = {}

    class _Factory(MaskQFanDumper):
        def __init__(self, *a, **k):
            super().__init__(*a, i5_abort_first=abort_first, **k)
            holder["d"] = self

    QD.QFanDumper = _Factory                               # QD.main builds ``QFanDumper(out, n, part_every, passes, parts)`` from its module globals
    old_req = FD.REQUIRED_KEYS
    FD.REQUIRED_KEYS = tuple(old_req) + MASK_KEYS          # row_from_output refuses a model output without them
    out = _flag(tail, "--out", None)
    t0 = time.time()
    try:
        rc = QD.main(argv)
    finally:
        FD.REQUIRED_KEYS = old_req
        QD.QFanDumper = MaskQFanDumper.__mro__[1]
    d = holder.get("d")
    if out and d is not None:
        os.makedirs(out, exist_ok=True)
        st = dict(d.i5)
        st["i5_agree_rate"] = (st["n_agree"] / st["n"]) if st["n"] else None
        st["n_survivors_mean"] = (st["n_survivors_sum"] / st["n"]) if st["n"] else None
        with open(os.path.join(out, MASK_RECORD), "w", encoding="utf-8") as fh:
            json.dump({"tool": "fan_dump_mask.py", "rc": rc, "wall_s": round(time.time() - t0, 2), "mask_keys": list(MASK_KEYS), "i5": st,
                       "i5_abort_first": abort_first}, fh, indent=1)
        print("ZZMASKDUMP " + json.dumps({"rc": rc, "i5_n": st["n"], "i5_agree": st["n_agree"]}), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
