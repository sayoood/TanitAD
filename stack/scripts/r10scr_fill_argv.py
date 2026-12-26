"""r10scr_fill_argv.py -- write the FILLED COPY of the R10-SCR launch argv (step 0 of the pre-launch kit, stack/scripts/r10scr_prelaunch.sh).

    python stack/scripts/r10scr_fill_argv.py --git-argv stack/ops/runs.d/nt-r10scr-s0.argv.json --out <filled.argv.json>
        [--env-metric-cache $R10SCR_METRIC_CACHE] [--env-pdm-code-dir $R10SCR_PDM_CODE_DIR]   (defaults: the environment variables of those names)

The git argv keeps `@@FILL:r10_metric_cache@@` / `@@FILL:r10_pdm_code_dir@@` (open item R10-LABEL-ENV: the labeller environment is a host fact, not a repo fact).
The argv that is bound, gated, minted and fired is THIS COPY: its sha256 binds into the token, the binding records and the supervisor's manifest. Same design as
r10bev_fill_argv.py (the R10-BEV precedent: R10BEV_LABELS / R10BEV_LABELS_MD5), minus the md5 (the metric cache is a directory tree: the kit counts its rows instead).

REFUSES (exit 3, line `REFUSED: ...`): a git argv that is not an R10-SCR argv (no `--online-pdm-scorer`); a marker flag that is missing; a marker still in the argv whose env value
is empty / not an absolute path / contains whitespace or `@@FILL`; an env value that DISAGREES with a literal already in the git argv; ANY `PENDING*` token; any other `@@FILL`;
a filled copy that differs from the git argv in anything but the marker VALUES; an existing `--out` whose bytes differ from the fresh fill (a bound argv is never rewritten).
Success prints `FILL-OK`, the shas (gate definition = compact JSON of the argv list) and the substituted values, then `ZZR10SCRFILL-OKZZ`. Never writes the git file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

FLAG_ON = "--online-pdm-scorer"
MARKERS = {"--r10-metric-cache": ("@@FILL:r10_metric_cache@@", "R10SCR_METRIC_CACHE"),
           "--r10-pdm-code-dir": ("@@FILL:r10_pdm_code_dir@@", "R10SCR_PDM_CODE_DIR")}
_ABS = re.compile(r"^(/|[A-Za-z]:[/\\])")


def argv_sha(argv: list) -> str:
    """The gate's `argv_sha256` and the harnesses' `sha256(json.dumps(argv, separators=(",", ":")))`: one formula."""
    return hashlib.sha256(json.dumps(argv, separators=(",", ":")).encode("utf-8")).hexdigest()


def refuse(msg: str) -> "None":
    print(f"REFUSED: {msg}")
    raise SystemExit(3)


def flag_value(argv: list, flag: str):
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def fill(doc: dict, env: dict) -> tuple:
    """-> (filled doc, {flag: (was, now)}). Pure: the input doc is not mutated. `env` maps flag -> the value to substitute ('' = none)."""
    argv = doc.get("argv")
    if not (isinstance(argv, list) and argv and all(isinstance(t, str) for t in argv)):
        refuse("the git argv has no `argv` list of strings")
    if FLAG_ON not in argv:
        refuse(f"the argv carries no {FLAG_ON}: not an R10-SCR argv")
    out, subs = list(argv), {}
    for flag, (marker, envname) in MARKERS.items():
        cur = flag_value(out, flag)
        if cur is None:
            refuse(f"the argv carries no {flag}")
        val = env.get(flag, "")
        if cur.startswith("@@FILL"):
            if cur != marker:
                refuse(f"{flag} carries the unexpected marker {cur!r} (expected {marker!r})")
            if not val:
                refuse(f"{flag} is still {cur!r}: set the environment variable {envname} (the {'NAVSIM v1.1 metric-cache root' if 'cache' in flag else 'staged labeller code dir'} on Thor)")
            if not _ABS.match(val) or re.search(r"\s", val) or "@@FILL" in val:
                refuse(f"{envname} must be an absolute path without whitespace: {val!r}")
            out[out.index(flag) + 1] = val
            subs[flag] = (cur, val)
        elif val and val != cur:
            refuse(f"{envname}={val!r} disagrees with the literal {cur!r} already in the git argv for {flag}")
    pend = [(out[i - 1] if i else "?", t) for i, t in enumerate(out) if t.startswith("PENDING")]
    if pend:
        refuse(f"the argv still carries a PENDING placeholder ({'; '.join(f'{a} = {b}' for a, b in pend)}): the arm's calibration has not been written in")
    holes = [t for t in out if "@@FILL" in t]
    if holes:
        refuse(f"unresolved @@FILL token(s): {holes[:4]}")
    if len(out) != len(argv):
        refuse("internal: the fill changed the argv length")
    diff = [i for i, (a, b) in enumerate(zip(argv, out)) if a != b]
    if any(not argv[i].startswith("@@FILL") for i in diff) or len(diff) != len(subs):
        refuse(f"internal: the fill changed tokens other than the markers (positions {diff})")
    d = dict(doc)
    d["argv"] = out
    return d, subs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--git-argv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env-metric-cache", default=os.environ.get("R10SCR_METRIC_CACHE", ""))
    ap.add_argument("--env-pdm-code-dir", default=os.environ.get("R10SCR_PDM_CODE_DIR", ""))
    a = ap.parse_args(argv)
    gp, op = Path(a.git_argv), Path(a.out)
    if not gp.is_file():
        refuse(f"no git argv at {gp}")
    raw = gp.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    new, subs = fill(doc, {"--r10-metric-cache": a.env_metric_cache, "--r10-pdm-code-dir": a.env_pdm_code_dir})
    text = json.dumps(new, indent=1, ensure_ascii=False) + "\n"
    if op.resolve() == gp.resolve():
        refuse("--out is the git argv: the git file is never rewritten")
    if op.exists():
        if op.read_bytes() != text.encode("utf-8"):
            refuse(f"{op} exists and differs from the fresh fill: a bound argv is never rewritten (new commit / new env => a new --out dir)")
    else:
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_bytes(text.encode("utf-8"))
    if json.loads(op.read_text(encoding="utf-8"))["argv"] != new["argv"]:
        refuse(f"{op} does not read back as the fill")
    print(f"FILL-OK git_argv_file_sha256={hashlib.sha256(raw).hexdigest()} git_argv_sha256={argv_sha(doc['argv'])}")
    print(f"FILL-OK filled_argv_sha256={argv_sha(new['argv'])} filled_file_sha256={hashlib.sha256(op.read_bytes()).hexdigest()} out={op}")
    for flag, (was, now) in subs.items():
        print(f"FILL-SUB {flag}: {was} -> {now}")
    print("ZZR10SCRFILL-OKZZ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
