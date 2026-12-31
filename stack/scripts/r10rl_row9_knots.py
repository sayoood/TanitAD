#!/usr/bin/env python3
"""R10-RL row-9 knots builder (LITERALS_DECIDED_MM rows 9 / 15; WPB_TRAINER_PLAN sec. 6 item 2): A1X-C's DEPLOYED PICK, as 8 knots, on the 410 row-9 clips.

    python r10rl_row9_knots.py run --probe-code D --ckpt INIT --config CFG [--row9-list L] --out-knots F --out-record R --commit SHA40 --work-dir W [--label-* ...]

WHAT IT WRITES.  ``--out-knots``: the JSON object ``{token: [[x, y] x 8]}`` over EXACTLY the 410 row-9 tokens -- the file ``--r10-rl-row9-knots`` reads (``read_row9`` /
``_read_plans`` in ``tanitad/refs/refcv10_rl_train.py``; its sha256 is the ``--r10-rl-row9-knots-sha256`` the fill tool COMPUTES).  ``--out-record``: n clips, the sha256 of the
list and of the knots, the md5 of the source checkpoint, the code commit, the sha256 of the bridge sidecar and of the dump -- a small provenance record.

WHERE THE KNOTS COME FROM (reuse, no second inference path).  It calls ``r10rl_inrun_probe.make_base_dump`` on the row-9 list: the SAME subprocess (``r10rl_probe.py --mode sample
--chains off --full-fan``), the SAME bridge sidecar argv, the SAME scene seed and the SAME checkpoint as stage 0's deployed pick and as the 1,000-token base dump.  The probe stores
the pick's plan as the column ``feat_plan`` (= ``anchor_traj[pick]`` as float32, which the probe has already asserted equals the model's emitted ``traj``: I3 / I4).  float32 ->
float64 -> JSON repr -> float64 is exact, so the file holds the deployed pick bit for bit.  Cost: the dump also scores the 149-plan fan of every clip (labels this step does not
use); the label call is the dominant cost and it is the one the base dump already pays per token.

REFUSES (exit 2, line ``ZZR10RL_ROW9_KNOTS_REFUSED <why>``): a list whose sha256 is not the pinned one (default: the repo literal ``ROW9_LIST_SHA256``); a list that is not the
distinct tokens of the expected count (default 410); a dump with a missing clip or an extra one; a missing column; a ``pick`` out of range; a NaN / inf in the pick's plan or in the
fan end points; a dump whose ``feat_plan`` end point is not the fan end point of its own ``pick`` (the knots would not be the deployed pick); a knots / record file that exists
with other bytes (a recorded file is never rewritten).  Success prints ``ZZR10RL_ROW9_KNOTS_OK path=.. sha256=.. n=..``.

GPU: yes (the bridge forward) -- the kit stage holds the Thor GPU lock.  Needs the PI's go like every Thor step; this script writes no go file and mints nothing.
Evidence class: MEASURED by ``stack/tests/test_r10rl_row9_knots.py`` on the tiny rig and synthetic dumps; NOT run on Thor, NAVSIM or the real bridge.  Tier: T0 machinery.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_STACK = os.path.dirname(_HERE)
for _p in (_HERE, _STACK):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r10rl_inrun_probe as IP  # noqa: E402
from tanitad.refs import refcv10_rl_train as TR  # noqa: E402

SCHEMA = "r10rl-row9-knots/1"
REQUIRED_COLS = ("token", "pick", "feat_plan", "fan_end_xy")
N_KNOTS = 8
_HEX40 = re.compile(r"^[0-9a-f]{40}$")


class Row9KnotsRefused(RuntimeError):
    """The knots cannot be built or are not what the bar slot needs: a refusal, never a partial file."""


def md5_file(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_list(path, sha256, n_expected) -> list:
    """The row-9 token list, read by its sha256 (a file is never read unpinned), distinct strings, exactly ``n_expected``."""
    IP._check_sha(path, sha256, "row-9 list", Row9KnotsRefused)
    with open(path, "rt", encoding="utf-8") as fh:
        doc = json.load(fh)
    toks = doc["tokens"] if isinstance(doc, dict) else doc
    if not isinstance(toks, list) or not all(isinstance(t, str) and t for t in toks) or len(set(toks)) != len(toks):
        raise Row9KnotsRefused("row-9 list: not a list of distinct token strings")
    if len(toks) != int(n_expected):
        raise Row9KnotsRefused(f"row-9 list holds {len(toks)} tokens, row 9 names {n_expected}: refused")
    return list(toks)


def knots_from_dump(cols: dict, tokens: list, *, n_expected: int = TR.ROW9_N) -> dict:
    """A probe dump (dict of columns; ``make_base_dump``'s npz) -> ``{token: [[x, y] x 8]}`` for exactly ``tokens``: the deployed pick of each clip."""
    miss = [c for c in REQUIRED_COLS if c not in cols]
    if miss:
        raise Row9KnotsRefused(f"the dump lacks columns {miss}")
    dtok = [str(t) for t in cols["token"]]
    if len(set(dtok)) != len(dtok):
        raise Row9KnotsRefused("the dump holds a token twice")
    lost = sorted(set(tokens) - set(dtok))
    extra = sorted(set(dtok) - set(tokens))
    if lost:
        raise Row9KnotsRefused(f"{len(lost)} row-9 clips are missing from the dump (first {lost[:3]})")
    if extra:
        raise Row9KnotsRefused(f"the dump holds {len(extra)} clips that are not in the row-9 list (first {extra[:3]})")
    n = len(dtok)
    plan = np.asarray(cols["feat_plan"])
    end = np.asarray(cols["fan_end_xy"])
    pick = np.asarray(cols["pick"])
    if plan.shape != (n, 2 * N_KNOTS):
        raise Row9KnotsRefused(f"feat_plan is {plan.shape}, need [{n}, {2 * N_KNOTS}]")
    if end.ndim != 3 or end.shape[0] != n or end.shape[2] != 2 or pick.shape != (n,):
        raise Row9KnotsRefused(f"fan_end_xy {end.shape} / pick {pick.shape} do not fit {n} clips")
    if not np.isfinite(plan.astype(np.float64)).all() or not np.isfinite(end.astype(np.float64)).all():
        raise Row9KnotsRefused("a NaN or inf in the pick's plan or in the fan end points: refused, not skipped")
    pick = pick.astype(np.int64)
    if pick.min() < 0 or pick.max() >= end.shape[1]:
        raise Row9KnotsRefused("pick out of range of the fan")
    k = plan.astype(np.float32).reshape(n, N_KNOTS, 2)
    if not np.array_equal(k[:, -1], end.astype(np.float32)[np.arange(n), pick]):
        raise Row9KnotsRefused("feat_plan does not end where the fan's own pick ends: the knots are not the deployed pick")
    k64 = k.astype(np.float64)
    out = {dtok[i]: k64[i].tolist() for i in range(n)}
    if len(out) != int(n_expected):
        raise Row9KnotsRefused(f"{len(out)} clips, row 9 names {n_expected}: refused")
    return {t: out[t] for t in tokens}


def _write_once(path, data: bytes, what: str) -> None:
    path = os.fspath(path)
    if os.path.exists(path):
        if open(path, "rb").read() != data:
            raise Row9KnotsRefused(f"{path} exists and differs from the fresh {what}: a recorded file is never rewritten (use a new work dir)")
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def knots_bytes(knots: dict) -> bytes:
    return (json.dumps(knots, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def build(*, probe_code, ckpt, config, out_knots, out_record, commit, work_dir, row9_list=None, row9_list_sha256=TR.ROW9_LIST_SHA256, n_expected=TR.ROW9_N,
          label_argv=(), runner=None, python=None, timeout_s=IP.DEFAULT_TIMEOUT_S, expect_k=IP.RR.EXPECT_K, env=None) -> dict:
    """The whole step: list (sha-checked) -> A1X-C's deployed pick on those clips (``make_base_dump``) -> knots file + record.  Returns the record."""
    if not _HEX40.match(str(commit)):
        raise Row9KnotsRefused("--commit must be 40 lowercase hex (the code commit the knots were made with)")
    if not row9_list:
        raise Row9KnotsRefused("--row9-list is required (the 410-clip list, read by sha256)")
    tokens = read_list(row9_list, row9_list_sha256, n_expected)
    if not os.path.isfile(ckpt):
        raise Row9KnotsRefused(f"--ckpt {ckpt!r} is not a file")
    work = os.path.abspath(work_dir)
    npz = os.path.join(work, "row9_dump.npz")
    try:
        dump = IP.make_base_dump(code_dir=probe_code, ckpt=ckpt, config=config, tokens_path=row9_list, tokens_sha256=row9_list_sha256, out_npz=npz, label_argv=list(label_argv),
                                 work_dir=os.path.join(work, "dump_work"), runner=runner, python=python, env=env, timeout_s=timeout_s, expect_k=expect_k)
    except IP.ProbeUnevaluable as ex:
        raise Row9KnotsRefused(f"the dump of A1X-C's pick failed: {ex}") from ex
    with np.load(npz, allow_pickle=False) as z:
        cols = {k: z[k] for k in z.files}
    knots = knots_from_dump(cols, tokens, n_expected=n_expected)
    data = knots_bytes(knots)
    side = IP.read_sidecar(probe_code)
    rec = {"schema": SCHEMA, "n_clips": len(knots), "row9_list": os.fspath(row9_list), "row9_list_sha256": IP.sha256_file(row9_list), "knots_path": os.fspath(out_knots),
           "knots_sha256": hashlib.sha256(data).hexdigest(), "ckpt": os.fspath(ckpt), "ckpt_md5": md5_file(ckpt), "ckpt_bytes": os.path.getsize(ckpt), "code_commit": commit,
           "bridge_sidecar_sha256": side["sha256"], "dump_npz_sha256": dump["sha256"], "dump_k": dump["k"],
           "source": "r10rl_inrun_probe.make_base_dump -> r10rl_probe.py --mode sample --chains off --full-fan; the pick = column feat_plan = anchor_traj[pick]",
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    _write_once(out_knots, data, "knots")
    if os.path.exists(out_record):
        raise Row9KnotsRefused(f"{out_record} exists: the knots are made once into a new work dir")
    _write_once(out_record, (json.dumps(rec, indent=1, sort_keys=True) + "\n").encode("utf-8"), "record")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--probe-code", required=True)
    r.add_argument("--ckpt", required=True)
    r.add_argument("--config", required=True)
    r.add_argument("--row9-list", required=True)
    r.add_argument("--row9-list-sha256", default=TR.ROW9_LIST_SHA256, help="default: the repo literal; the kit never passes it")
    r.add_argument("--out-knots", required=True)
    r.add_argument("--out-record", required=True)
    r.add_argument("--commit", required=True)
    r.add_argument("--work-dir", required=True)
    r.add_argument("--timeout", type=float, default=IP.DEFAULT_TIMEOUT_S)
    r.add_argument("--expect-k", type=int, default=IP.RR.EXPECT_K)
    for fl in ("label-backend", "label-workers", "label-timeout", "label-python", "pdm-code-dir", "metric-cache"):
        r.add_argument("--" + fl, default=None)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    lab = []
    for fl in ("label-backend", "label-workers", "label-timeout", "label-python", "pdm-code-dir", "metric-cache"):
        v = getattr(a, fl.replace("-", "_"))
        if v not in (None, ""):
            lab += ["--" + fl, str(v)]
    try:
        rec = build(probe_code=a.probe_code, ckpt=a.ckpt, config=a.config, out_knots=a.out_knots, out_record=a.out_record, commit=a.commit, work_dir=a.work_dir,
                    row9_list=a.row9_list, row9_list_sha256=a.row9_list_sha256, label_argv=lab, timeout_s=a.timeout, expect_k=a.expect_k)
    except Row9KnotsRefused as ex:
        print(f"ZZR10RL_ROW9_KNOTS_REFUSED {ex}")
        return 2
    print(f"ZZR10RL_ROW9_KNOTS_OK path={a.out_knots} sha256={rec['knots_sha256']} n={rec['n_clips']} ckpt_md5={rec['ckpt_md5']} record={a.out_record}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
