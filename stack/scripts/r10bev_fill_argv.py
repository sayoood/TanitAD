"""r10bev_fill_argv.py -- write the FILLED COPY of the R10-BEV launch argv (the pre-launch kit's step 0; stack/scripts/r10bev_prelaunch.sh).

    python stack/scripts/r10bev_fill_argv.py --git-argv stack/ops/runs.d/nt-r10bev-s0.argv.json --out <filled.argv.json>
        [--env-labels $R10BEV_LABELS] [--env-md5 $R10BEV_LABELS_MD5]   (defaults: the environment variables of those names)

The git argv keeps `@@FILL:r10_bev_labels@@` / `@@FILL:r10_bev_labels_md5@@` (filling them in git turned test_r10_bev_gate.py RED), and the calibrated
`--w-r10-bev-sem` / `--r10-bev-w-bounds` are written into it by the Master Mind. The argv that is bound, gated, minted and fired is THIS COPY: its sha256
binds into the token, the binding records and the supervisor's manifest. The fill itself is `r10bev_provider.trainer_argv`'s own (`set_flag` / `flag_value`),
not a second implementation.

REFUSES (exit 3, line `REFUSED: ...`): a git argv that is not an R10-BEV argv; a missing / empty env value for a marker still in the argv; a md5 that is not 32
lowercase hex; ANY `PENDING-*` token left (`--w-r10-bev-sem` / `--r10-bev-w-bounds` PENDING-CALIBRATION: the calibration has not been written in); any other `@@FILL`;
a filled copy that differs from the git argv in anything but the two marker VALUES; an existing `--out` whose bytes differ from the fresh fill (a bound argv is never
rewritten). Success prints `FILL-OK`, the two shas (gate definition = compact JSON of the argv list) and the substituted values. Never writes the git file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from r10bev_provider import FLAG_LABELS, FLAG_MD5, FLAG_ON, flag_value, set_flag  # noqa: E402  (the calibration's own fill helpers)

ENV_OF = {FLAG_LABELS: "R10BEV_LABELS", FLAG_MD5: "R10BEV_LABELS_MD5"}
PENDING_PREFIX = "PENDING"


def argv_sha(argv: list) -> str:
    """The gate's `argv_sha256` and the harnesses' `sha256(json.dumps(argv, separators=(",", ":")))`: one formula."""
    return hashlib.sha256(json.dumps(argv, separators=(",", ":")).encode("utf-8")).hexdigest()


def refuse(msg: str) -> "None":
    print(f"REFUSED: {msg}")
    raise SystemExit(3)


def fill(doc: dict, labels: str, md5: str) -> tuple:
    """-> (filled doc, {flag: (marker, value)}). Pure: the input doc is not mutated."""
    argv = doc.get("argv")
    if not (isinstance(argv, list) and argv and all(isinstance(t, str) for t in argv)):
        refuse("the git argv has no `argv` list of strings")
    if FLAG_ON not in argv:
        refuse(f"the argv carries no {FLAG_ON}: not an R10-BEV argv")
    subs, out = {}, list(argv)
    for flag, val in ((FLAG_LABELS, labels), (FLAG_MD5, md5)):
        cur = flag_value(out, flag)
        if cur is None:
            refuse(f"the argv carries no {flag}")
        if cur.startswith("@@FILL"):
            if not val:
                refuse(f"{flag} is still {cur!r}: set the environment variable {ENV_OF[flag]} (R10BEV_LABELS = the label store path on Thor, R10BEV_LABELS_MD5 = its md5)")
            out = set_flag(out, flag, val)
            subs[flag] = (cur, val)
    if FLAG_MD5 in subs and not re.fullmatch(r"[0-9a-f]{32}", subs[FLAG_MD5][1]):
        refuse(f"R10BEV_LABELS_MD5 is not 32 lowercase hex digits: {subs[FLAG_MD5][1]!r}")
    pend = [t for t in out if t.startswith(PENDING_PREFIX)]
    if pend:
        names = []
        for i, t in enumerate(out):
            if t.startswith(PENDING_PREFIX):
                names.append(f"{out[i - 1] if i else '?'} = {t}")
        refuse(f"the argv still carries a PENDING placeholder ({'; '.join(names)}): the S2.2 calibration has not been written into the argv "
               f"(and launch_gate._R10B_DOSE_CAL). Profile r10bev refuses it; so does this kit, in every mode. The MM writes the measured w_cal and bounds, lands, then re-run")
    holes = [t for t in out if "@@FILL" in t]
    if holes:
        refuse(f"unresolved @@FILL token(s) other than the two label markers: {holes[:4]}")
    # the filled copy differs from the git argv ONLY in the two marker values (same length, same order)
    if len(out) != len(argv):
        refuse("internal: the fill changed the argv length")
    diff = [i for i, (a, b) in enumerate(zip(argv, out)) if a != b]
    if [argv[i] for i in diff] != [s[0] for s in subs.values()] or any(not argv[i].startswith("@@FILL") for i in diff):
        refuse(f"internal: the fill changed tokens other than the markers (positions {diff})")
    d = dict(doc)
    d["argv"] = out
    return d, subs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--git-argv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env-labels", default=os.environ.get(ENV_OF[FLAG_LABELS], ""))
    ap.add_argument("--env-md5", default=os.environ.get(ENV_OF[FLAG_MD5], ""))
    a = ap.parse_args(argv)
    gp, op = Path(a.git_argv), Path(a.out)
    if not gp.is_file():
        refuse(f"no git argv at {gp}")
    raw = gp.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    new, subs = fill(doc, a.env_labels, a.env_md5)
    text = json.dumps(new, indent=1, ensure_ascii=False) + "\n"
    if op.resolve() == gp.resolve():
        refuse("--out is the git argv: the git file is never rewritten")
    if op.exists():
        if op.read_bytes() != text.encode("utf-8"):
            refuse(f"{op} exists and differs from the fresh fill: a bound argv is never rewritten (new commit / new calibration => a new --out dir)")
    else:
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_bytes(text.encode("utf-8"))
    chk = json.loads(op.read_text(encoding="utf-8"))["argv"]
    if chk != new["argv"]:
        refuse(f"{op} does not read back as the fill")
    print(f"FILL-OK git_argv_file_sha256={hashlib.sha256(raw).hexdigest()} git_argv_sha256={argv_sha(doc['argv'])}")
    print(f"FILL-OK filled_argv_sha256={argv_sha(new['argv'])} filled_file_sha256={hashlib.sha256(op.read_bytes()).hexdigest()} out={op}")
    for flag, (was, now) in subs.items():
        print(f"FILL-SUB {flag}: {was} -> {now}")
    for flag in ("--w-r10-bev-sem", "--r10-bev-w-bounds"):
        print(f"FILL-CAL {flag} = {flag_value(new['argv'], flag)}")
    print("ZZR10BEVFILL-OKZZ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
