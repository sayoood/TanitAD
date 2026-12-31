#!/usr/bin/env python3
"""SSPOOL read-side tools: shared pieces (PREREG_SSPOOL.md + AMENDMENT_1_SSPOOL + NOTE_1).  CPU, numpy.  Nothing here touches CUDA, a pod or a download.

IMPORTS (never copies, never edits) the SSPOOL build (`SS_BUILD`, default simscale/build/work/refe: l2_common, safehead_data, ssp_common, ...) and the parent's p5c_read (Boot) from
`P5C_DIR` (default simscale/build/work/eval/p5c).  When the package is landed beside the build, point both env vars at the landed tree.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True                       # the build dir is read-only for this stage

HERE = Path(__file__).resolve().parent
SS_BUILD = Path(os.environ.get("SS_BUILD", "E:/Projects/TanitAD-artifacts/simscale/build/work/refe")).resolve()
P5C_DIR = Path(os.environ.get("P5C_DIR", str(SS_BUILD.parent / "eval" / "p5c"))).resolve()
for _p in (P5C_DIR, SS_BUILD, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import l2_common as C  # noqa: E402  (puts safehead_data on the path)
import ssp_common as S  # noqa: E402
import p5c_read as R  # noqa: E402

D = C.D
N_BOOT, SEED = R.NBOOT, R.SEED                       # 10,000 draws, seed 20260927 (card 4.1 / 4.3)
SUBS = ("nc", "dac", "ttc", "ep", "c", "ddc")
JUDGED = ("nc", "dac", "ttc", "ep", "c")             # the guard / G set (card 4.1, 5)


def sha256_file(p, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def ctrl(passed, **kw) -> dict:
    """passed: True / False / None (PENDING).  PENDING is never a pass."""
    return {"pass": passed, "status": "PENDING" if passed is None else ("PASS" if passed else "FAIL"), **kw}


def sep(c) -> bool:
    return bool(c["lo"] > 0 or c["hi"] < 0)


def fmt(c) -> str:
    return f"{c['point']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"


def fmtl(c) -> str:
    return f"{c['point']:.4f} [{c['lo']:.4f}, {c['hi']:.4f}]"


def jload(p):
    return json.load(open(p, encoding="utf-8")) if p and os.path.exists(p) else None


def jdump(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8", newline="\n")


def pool_token_sha(pool) -> str:
    """The OOF's `tokens_sha256` form (l2_train.oof_arrays): sha256 of the newline-joined tokens in canonical (log, token) order."""
    return sha256_bytes("\n".join(pool.token.tolist()).encode())


def pick_of(arr: np.ndarray) -> np.ndarray:
    """THE pick: float32 argmax of agg32 (safehead_data.select), the function l2_cv.py uses."""
    return D.select(np.asarray(arr, np.float32)).astype(np.int64)
