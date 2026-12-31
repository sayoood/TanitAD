"""build_r10s3_argv.py -- compose the two refcv10 S3 launch argv manifests (R10-H `nt-r10s3h-sN`, R10-F `nt-r10s3f-sN`).

    python stack/scripts/build_r10s3_argv.py --admitted none|r10wps,r10scr,... [--dose r10wps=93.4] [--pair-seed N] --out-dir <dir> [--check]

The GATE is the spec: every constant (the L8 values / flags, the const-table flags, the admitted-lever validation, the instrument terms and rows, the dosed levers) is IMPORTED from
`launch_gate.py`, never copied. Composition (SPEC_REFCV10_S3.md sec. 1.2-1.4): A1X-C's argv (`nt-a1x-cont-s0.argv.json`) with `--out`, `--grad-share-terms` / `--grad-share-at` replaced,
then each admitted S2 lever's block VERBATIM (the S2 argv's pairs that A1X-C's argv does not have), then the L8 block, `--r10-hier-feed live`. R10-F = R10-H with exactly `R10S3_PAIR_FLAGS`
changed. Label paths and md5s stay `@@FILL:<name>@@` in the written JSON (filled at launch, as R10-BEV's argv).

A DOSED admitted lever (r10wps, r10bev) needs `--dose <lever>=<w>`: PREREG_R10S3 sec. 9 item 3 = a FIXED dose, identical in H and F, controller OFF, w = that S2 arm's time-mean weight in effect from
step 12,478 to 21,837 (mean_dose.py; read from its metrics.jsonl by the MM; never a default here). The controller flags are DROPPED; the gate (WP19: `_r10s3_profile` forbids them and requires `--w-r10-*` == `_R10S3_FIXED_DOSE[lever]`)
accepts exactly this shape. REFUSES (exit 3, `REFUSED: ...`): an unknown / repeated / two-dosed admitted set; a dosed lever without `--dose` (or a `--dose` for a lever that is not an admitted dosed lever);
a bad dose; a `--dose` that differs from the gate's pin `_R10S3_FIXED_DOSE[lever]` once that pin is written; an S2 argv that is not A1X-C's + its block. `--check` regenerates into a temp dir and compares the bytes
with the files in --out-dir (silent on a match, exit 1 on a difference).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_gate as LG  # noqa: E402

RUNS_D = _HERE.parent / "ops" / "runs.d"
BASE_RUN = "nt-a1x-cont-s0"
S2_RUN = {"r10scr": "nt-r10scr-s0", "r10bev": "nt-r10bev-s0", "r10wps": "nt-r10wps-s0", "p3wpi": "nt-p3wpi-s0"}
#: dosed lever -> (its weight flag, the controller flags that a FIXED dose drops): the GATE's own table (never a copy).
DOSE_SPEC = dict(LG._R10S3_FIXED_DOSE_FLAGS)
INSTRUMENT_FLAGS = ("--grad-share-terms", "--grad-share-at")
#: the @@FILL markers (flag -> marker); the env var names are r10s3_prelaunch.sh's
FILL = {"--r10-str-labels": "@@FILL:r10_str_labels@@", "--r10-str-labels-md5": "@@FILL:r10_str_labels_md5@@",
        "--r10-hier-const": "@@FILL:r10_hier_const@@", "--r10-hier-const-md5": "@@FILL:r10_hier_const_md5@@"}
#: the L8 block's token order (SPEC sec. 1.3); the values of R10S3_L8_VALUES come from the gate, the markers from FILL
L8_ORDER = ("--r10-tgp", "--w-r10-tgp", "--r10-tgp-t", "--r10-tgp-tf", "--r10-tgp-drop", "--r10-man-tf", "--r10-strategic-tac", "--w-r10-str", "--r10-str-labels", "--r10-str-labels-md5",
            "--r10-hier-feed", "--uplink-grad", "--stop-at-step")


class Refused(Exception):
    pass


def _load(run: str, runs_d: Path) -> dict:
    return json.loads((runs_d / f"{run}.argv.json").read_text(encoding="utf-8"))


def _pairs(argv: list[str]) -> list[tuple[str, tuple[str, ...]]]:
    return [(f, tuple(v)) for f, v in LG.flag_pairs(argv)]


def lever_block(lever: str, base_argv: list[str], runs_d: Path) -> list[tuple[str, tuple[str, ...]]]:
    """The S2 argv's flag pairs that A1X-C's argv does not carry (minus --out and the instrument rows): the lever's block, verbatim, in the S2 argv's own order."""
    s2 = _pairs(_load(S2_RUN[lever], runs_d)["argv"])
    bp = _pairs(base_argv)
    skip = ("--out",) + INSTRUMENT_FLAGS
    s2_core = [p for p in s2 if p[0] not in skip]
    missing = [p for p in bp if p[0] not in skip and p not in s2_core]
    if missing:
        raise Refused(f"{S2_RUN[lever]} is not A1X-C's argv + a block: A1X-C pairs absent or changed in it: {missing[:3]}")
    rest = list(bp)
    block = []
    for p in s2_core:
        if p in rest:
            rest.remove(p)
        else:
            block.append(p)
    if not block:
        raise Refused(f"{S2_RUN[lever]} adds nothing to A1X-C's argv")
    return block


def parse_doses(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for it in items or []:
        m = re.fullmatch(r"([a-z0-9]+)=([0-9]+(?:\.[0-9]+)?)", it)
        if not m or float(m.group(2)) <= 0:
            raise Refused(f"--dose {it!r}: expected <lever>=<positive number>")
        if m.group(1) in out:
            raise Refused(f"--dose names {m.group(1)} twice")
        out[m.group(1)] = m.group(2)
    return out


def build(admitted, doses: dict[str, str] | None = None, pair_seed: int = 0, runs_d: Path = RUNS_D) -> dict[str, dict]:
    """-> {'h': doc, 'f': doc} (docs = {run, note, argv}). Pure."""
    doses = dict(doses or {})
    try:
        adm = LG.r10s3_validate_admitted(admitted)
    except ValueError as e:
        raise Refused(str(e))
    dosed = [x for x in adm if x in LG._R10S3_S2_DOSED]
    for x in dosed:
        if x not in doses:
            raise Refused(f"admitted dosed lever {x}: --dose {x}=<w> is required (PREREG_R10S3 sec. 9 item 3: the fixed dose is its S2 arm's time-mean weight in effect from step 12,478 to 21,837 (mean_dose.py), read from metrics.jsonl)")
    for x in dosed:                                                            # the gate's pin, once written, is THE dose: an argv with another weight is one the gate refuses
        pin = LG._R10S3_FIXED_DOSE.get(x)
        if pin is not None and float(pin) != float(doses[x]):
            raise Refused(f"--dose {x}={doses[x]} differs from the gate's pin launch_gate._R10S3_FIXED_DOSE[{x!r}] = {pin} (the S2 arm's time-mean weight in effect from step 12,478 to 21,837 (mean_dose.py)); the gate would refuse this argv")
    stray = [x for x in doses if x not in dosed]
    if stray:
        raise Refused(f"--dose for {stray}: not an admitted dosed lever (admitted: {list(adm) or 'none'})")
    if not isinstance(pair_seed, int) or pair_seed < 0:
        raise Refused(f"--pair-seed {pair_seed!r}: a non-negative integer")
    base = _load(BASE_RUN, runs_d)["argv"]
    terms, at = LG.r10s3_instrument(adm)
    a = LG.set_flag(base, "--out", [f"/home/nvidia/r8ns/nt/runs/nt-r10s3h-s{pair_seed}"])
    a = LG.set_flag(a, "--grad-share-terms", [terms])
    a = LG.set_flag(a, "--grad-share-at", [at])
    for x in adm:                                                              # canonical composition order (r10s3_validate_admitted)
        block = lever_block(x, base, runs_d)
        if x in doses:
            wflag, ctl = DOSE_SPEC[x]
            names = [f for f, _ in block]
            lacking = [f for f in (wflag,) + ctl if f not in names]
            if lacking:
                raise Refused(f"{S2_RUN[x]}'s block lacks {lacking}: cannot turn its controller off")
            block = [(f, (doses[x],) if f == wflag else v) for f, v in block if f not in ctl]
        for f, v in block:
            a += [f, *v]
    vals = dict(LG.R10S3_L8_VALUES, **{"--r10-hier-feed": LG.R10S3_ARMS["h"]})
    absent = [f for f in tuple(LG.R10S3_L8_FLAGS) + tuple(LG.R10S3_L8_VALUES) if f not in L8_ORDER]
    if absent:
        raise Refused(f"the gate's L8 block now names {absent}, which L8_ORDER lacks: update this builder (never guess the order)")
    for f in L8_ORDER:
        if f in FILL:
            a += [f, FILL[f]]
        elif f in vals:
            a += [f, vals[f]]
        elif f in LG.R10S3_L8_FLAGS:
            a += [f]
        else:
            raise Refused(f"L8_ORDER names {f}, which the gate no longer carries")
    if pair_seed >= 1:
        a += ["--r10-reseed", str(pair_seed)]
    argv_h = a
    argv_f = LG.set_flag(argv_h, "--out", [f"/home/nvidia/r8ns/nt/runs/nt-r10s3f-s{pair_seed}"])
    argv_f = LG.set_flag(argv_f, "--r10-hier-feed", [LG.R10S3_ARMS["f"]])
    for f in LG.R10S3_CONST_FLAGS:
        argv_f += [f, FILL[f]]
    desc = ("admitted S2 levers: " + (", ".join(adm) or "none") + ("; FIXED dose, controller OFF: " + ", ".join(f"{k}={v}" for k, v in sorted(doses.items())) if doses else ""))
    out = {}
    for arm, argv in (("h", argv_h), ("f", argv_f)):
        run = f"nt-r10s3{arm}-s{pair_seed}"
        out[arm] = {"run": run, "note": f"refcv10 S3 {'R10-H (hierarchy live)' if arm == 'h' else 'R10-F (const feeds)'}: A1X-C argv + {desc} + the L8 block; generated by "
                                        f"stack/scripts/build_r10s3_argv.py (never hand-edited); @@FILL markers are filled at launch by r10s3_prelaunch.sh; profile r10s3-{arm}", "argv": argv}
    return out


def render(doc: dict) -> bytes:
    return (json.dumps(doc, indent=1) + "\n").encode("utf-8")


def write(docs: dict[str, dict], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for arm in ("h", "f"):
        p = out_dir / f"{docs[arm]['run']}.argv.json"
        p.write_bytes(render(docs[arm]))
        paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--admitted", required=True, help="comma list of S2 levers, or `none`")
    ap.add_argument("--dose", action="append", help="<lever>=<w>: the FIXED dose of an admitted dosed lever (repeatable)")
    ap.add_argument("--pair-seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--runs-d", default=str(RUNS_D))
    ap.add_argument("--check", action="store_true")
    ns = ap.parse_args(argv)
    adm = () if ns.admitted.strip().lower() == "none" else tuple(x for x in ns.admitted.split(",") if x)
    try:
        docs = build(adm, parse_doses(ns.dose), ns.pair_seed, Path(ns.runs_d))
    except Refused as e:
        print(f"REFUSED: {e}")
        return 3
    out_dir = Path(ns.out_dir)
    if ns.check:
        with tempfile.TemporaryDirectory() as td:
            fresh = write(docs, Path(td))
            bad = []
            for p in fresh:
                cur = out_dir / p.name
                if not cur.is_file() or cur.read_bytes() != p.read_bytes():
                    bad.append(p.name)
        if bad:
            print(f"CHECK-FAILED: {bad} differ from (or are absent in) {out_dir}")
            return 1
        return 0
    for p in write(docs, out_dir):
        print(f"WROTE {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
