#!/usr/bin/env python3
"""ctrlctx_job.py -- builds the CTRL-CTX input job F:/vagt_run/inputs/CTRLCTX_JOB.json (MM decision 2026-11-30; see vagt_dump.py's CTRL-CTX paragraph).

  ctrlctx_job.py [--inputs-dir F:/vagt_run/inputs] [--reuse-build]

1. tokens = vagt_dump.ctrlctx_tokens_hc40() (the 8 smallest sha256('<log>/<token>') of the card's HC40 list, list sha256 checked).
2. runs vdactrk/hc40hook/hc40_job.py into <inputs-dir>/ctrlctx_build/ (3,482 tokens / 40 logs, validated there); --reuse-build skips this when job_hc40.json is already there.
3. FILTERS that job to exactly the 8 tokens (logs holding them, `tokens` restricted, commands / paths filtered copies written next to the job) and validates (`filter_job`).
4. writes CTRLCTX_JOB.json, ctrlctx_commands.json, ctrlctx_frames.json, CTRLCTX_JOB.sha256 (sha256 of the job file), CTRLCTX_TOKENS_EXPECTED.txt ('<log> <token>' lines).
Writes nothing else under F:/vagt_run.  CPU only, reads only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ART = "E:/Projects/TanitAD-artifacts"
HC40_JOB_PY = ART + "/vdactrk/hc40hook/hc40_job.py"
FRAME_INDEX = "F:/vdactrk_meta/frame_index_564.json"
FRAME_INDEX_SHA = "eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674"
N = 8


class JobRefused(Exception):
    pass


def filter_job(job, cmds, paths, keys, frame_index_logs, frames_root, check_exist=True):
    """-> (job8, cmds8, paths8).  `keys` = [(log, token)] (exactly N); every token must be in the job, its 4 frame paths must exist and equal the frame index's, commands copied unchanged."""
    keys = [tuple(k) for k in keys]
    if len(keys) != N or len(set(keys)) != N:
        raise JobRefused(f"need exactly {N} distinct tokens, got {len(keys)}")
    held = {(e["log"], t) for e in job["logs"] for t in e["tokens"]}
    miss = [k for k in keys if k not in held]
    if miss:
        raise JobRefused(f"tokens not in the full job: {miss}")
    want_logs = sorted({lg for lg, _ in keys})
    logs8, cmds8, paths8 = [], {}, {}
    for e in job["logs"]:
        if e["log"] not in want_logs:
            continue
        toks = sorted(t for lg, t in keys if lg == e["log"])
        logs8.append({**e, "tokens": toks})
    for lg, t in keys:
        k = f"{lg}/{t}"
        ps = paths[k]
        if len(ps) != 4:
            raise JobRefused(f"{k}: {len(ps)} frame paths, need 4")
        rel = frame_index_logs.get(lg, {}).get(t)
        if rel is None:
            raise JobRefused(f"{k} not in the frame index")
        if ps != [f"{frames_root}/{r}" for r in rel]:
            raise JobRefused(f"{k}: frame paths differ from the frame index")
        if check_exist:
            for p in ps:
                if not os.path.exists(p):
                    raise JobRefused(f"missing frame {p}")
        if k not in cmds or len(cmds[k]) != 4:
            raise JobRefused(f"{k}: bad command")
        cmds8[k], paths8[k] = cmds[k], ps
    job8 = {**{k: v for k, v in job.items() if k != "logs"}, "logs": logs8}
    if sum(len(e["tokens"]) for e in job8["logs"]) != N:
        raise JobRefused("filtered job does not hold exactly 8 tokens")
    return job8, cmds8, paths8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-dir", default="F:/vagt_run/inputs")
    ap.add_argument("--reuse-build", action="store_true")
    a = ap.parse_args()
    import vagt_dump as D
    keys = D.ctrlctx_tokens_hc40()
    bd = f"{a.inputs_dir}/ctrlctx_build"
    if not (a.reuse_build and os.path.isfile(f"{bd}/job_hc40.json")):
        os.makedirs(bd, exist_ok=True)
        r = subprocess.run([sys.executable, HC40_JOB_PY, "--out-dir", bd], capture_output=True, text=True, encoding="utf-8", errors="replace")
        sys.stdout.write(r.stdout[-600:])
        if r.returncode != 0:
            sys.stderr.write(r.stderr[-1500:])
            raise SystemExit(f"hc40_job.py rc {r.returncode}")
    full = json.load(open(f"{bd}/job_hc40.json", encoding="utf-8"))
    fc = json.load(open(full["commands"], encoding="utf-8"))
    fp = json.load(open(full["paths"], encoding="utf-8"))
    if hashlib.sha256(open(FRAME_INDEX, "rb").read()).hexdigest() != FRAME_INDEX_SHA:
        raise SystemExit("frame index sha256 differs from the pinned one")
    fidx = json.load(open(FRAME_INDEX, encoding="utf-8"))["logs"]
    job8, c8, p8 = filter_job(full, fc, fp, keys, fidx, full["frames"])
    d = a.inputs_dir
    job8["commands"], job8["paths"] = f"{d}/ctrlctx_commands.json", f"{d}/ctrlctx_frames.json"
    json.dump(c8, open(job8["commands"], "w"))
    json.dump(p8, open(job8["paths"], "w"))
    jp = f"{d}/CTRLCTX_JOB.json"
    json.dump(job8, open(jp, "w"))
    open(f"{d}/CTRLCTX_TOKENS_EXPECTED.txt", "w", encoding="utf-8", newline="\n").write("\n".join(f"{lg} {t}" for lg, t in keys) + "\n")
    sh = hashlib.sha256(open(jp, "rb").read()).hexdigest()
    open(f"{d}/CTRLCTX_JOB.sha256", "w", encoding="utf-8", newline="\n").write(f"{sh}  CTRLCTX_JOB.json\n")
    # the source reads the job the way the dump does (no setup(): that loads C1)
    src = D.Hc40Source(jp, "x")
    got = {(lg, t) for lg, tk, _ in src.logs() for t in tk}
    if got != set(keys) or {k for k in src.cmds} < {f"{lg}/{t}" for lg, t in keys}:
        raise SystemExit("Hc40Source does not see exactly the 8 tokens")
    print(f"ctrlctx_job ok: 8 tokens, {len(job8['logs'])} logs, sha256 {sh}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
