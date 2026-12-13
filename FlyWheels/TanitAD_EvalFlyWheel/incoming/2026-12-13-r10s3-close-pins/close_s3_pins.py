"""close_s3_pins.py -- close the refcv10 S3 pins in ONE reviewed, tested step (the MM runs it after the R10-BEV read decides `r10bev`).

    python close_s3_pins.py --tree <repo tree> --admitted none|r10bev[,..] [--dose r10bev=<w>] --prereg <sealed card.md> \
        --str-labels-md5 <32 hex> --hier-const-md5 <32 hex> [--cost-cap <s/step>] [--dry-run]

Edits, in `--tree` ONLY, each by an exactly-once match on BYTES (CRLF / LF of the edited files is never touched):
    stack/scripts/launch_gate.py   R10S3_ADMITTED_S2, _R10S3_PREREG_BLOB, _R10S3_STR_LABELS_MD5, _R10S3_HIER_CONST_MD5, [_R10S3_COST_CAP], _R10S3_FIXED_DOSE[<lever>]
    FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-s3fam/code/s3_premises.py   CONST_TABLE_MD5   (same md5 as _R10S3_HIER_CONST_MD5, PREREG_R10S3 sec. 8 R10S3-HIER-CONST)
then writes both argv manifests with `stack/scripts/build_r10s3_argv.py` into `stack/ops/runs.d/` and runs its `--check`.

NOTHING is written unless every check passes (all new file bytes are computed in memory first; the argv builder is dry-run into a temp dir before the edit).
REFUSES (exit 2, `REFUSED[<code>]: ...`):
    BAD-MD5          an md5 that is not 32 lowercase hex digits
    BAD-ADMITTED     an unknown / repeated lever, or two dosed levers (the gate's own rule)
    DOSE-MISSING     an admitted dosed lever without `--dose`
    DOSE-SUPERFLUOUS a `--dose` for a lever that is not an admitted dosed lever
    DOSE-BOUNDS      a dose outside the lever's sealed clamp (r10bev: `_R10B_DOSE_CAL["bounds"]` read from the tree = 16.5,23.1); a dosed lever with no bounds known here
    BAD-COST-CAP     a non-positive / non-decimal cost cap
    UNSEALED         the card is not sealed: its first line must say SEALED (and not NOT SEALED / DRAFT) AND a sidecar `<card>.sha256` / `<card>.sha256.txt` beside it must carry the
                     sha256 of the card's bytes (the convention of PREREG_R10BEV/WPS/SCR: `<sha256>  <name>`)
    PIN-CONFLICT     a pin already filled with ANOTHER value (an identical value is a no-op: the tool is idempotent)
    NO-MATCH / MULTI-MATCH   the pin's line is not found exactly once (the tree is not the tip this tool was written for)
    BUILDER          build_r10s3_argv.py refused (its message follows)
    CHECK            `build_r10s3_argv.py --check` differs after the write
Exit 0 prints one `PIN <name> <OPEN->NEW|SAME>` line per pin, the manifests, and the still-open items of both profiles (the PI's cost cap, the dosed lever's other items).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

GATE = "stack/scripts/launch_gate.py"
PREM = "FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-s3fam/code/s3_premises.py"
BUILDER = "stack/scripts/build_r10s3_argv.py"
RUNS_D = "stack/ops/runs.d"
MD5_RE = re.compile(r"^[0-9a-f]{32}$")
EOL = rb"[^\r\n]*"          # the rest of a line, never its terminator


class Refused(Exception):
    def __init__(self, code: str, msg: str):
        super().__init__(f"REFUSED[{code}]: {msg}")
        self.code = code


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


# ------------------------------------------------------------------------------------------ source reads
def _one(src: bytes, pat: bytes, what: str) -> "re.Match[bytes]":
    ms = list(re.finditer(pat, src, re.M))
    if len(ms) != 1:
        raise Refused("NO-MATCH" if not ms else "MULTI-MATCH", f"{what}: {len(ms)} matches of its line, exactly one required")
    return ms[0]


def read_tuple_const(src: bytes, name: str) -> tuple[str, ...]:
    m = _one(src, rb"^" + name.encode() + rb"(?:: [^=\r\n]+)? = \(([^)\r\n]*)\)", name)
    return tuple(re.findall(r'"([^"]+)"', m.group(1).decode()))


def read_bounds(src: bytes) -> tuple[float, float]:
    m = _one(src, rb'^_R10B_DOSE_CAL(?:: [^=\r\n]+)? = \{[^}\r\n]*"bounds": "([0-9.]+),([0-9.]+)"', "_R10B_DOSE_CAL")
    return float(m.group(1)), float(m.group(2))


# ------------------------------------------------------------------------------------------ the seal
def check_seal(card: Path) -> str:
    data = card.read_bytes()
    first = data.split(b"\n", 1)[0].decode("utf-8", "replace")
    if "SEALED" not in first or "NOT SEALED" in first or "DRAFT" in first:
        raise Refused("UNSEALED", f"{card.name}: its first line does not announce a seal (needs SEALED, forbids NOT SEALED / DRAFT): {first[:140]!r}")
    stem = card.with_suffix("")
    side = [p for p in (stem.with_suffix(".sha256"), Path(str(stem) + ".sha256.txt")) if p.is_file()]
    if not side:
        raise Refused("UNSEALED", f"{card.name}: no sidecar {stem.name}.sha256 / {stem.name}.sha256.txt beside it (the MM writes the card's sha256 there)")
    want = hashlib.sha256(data).hexdigest()
    got = side[0].read_text(encoding="utf-8", errors="replace").split()
    if not got or got[0].lower() != want:
        raise Refused("UNSEALED", f"{side[0].name} carries {got[0] if got else '(empty)'}, the card's sha256 is {want}: the card was edited after it was sealed")
    return git_blob(data)


# ------------------------------------------------------------------------------------------ edits (pure, on bytes)
def set_pin(src: bytes, name: str, new: str, log: list) -> bytes:
    """`NAME[: ann] = <value>  [# comment]` -> the value replaced. `new` is the python literal text. OPEN = None; the same literal = SAME; anything else = conflict."""
    m = _one(src, rb"^(" + re.escape(name.encode()) + rb"(?:: [^=\r\n]+?)? = )(None|[^#\r\n]*?)([ \t]*(?:#" + EOL + rb")?)(?=\r?$)", name)
    cur = m.group(2).decode().strip()
    if cur == new:
        log.append(f"PIN {name} SAME {new}")
        return src
    if cur != "None":
        raise Refused("PIN-CONFLICT", f"{name} is already {cur}, this call writes {new} (a filled pin is never rewritten; the MM decides by hand)")
    log.append(f"PIN {name} OPEN->{new}")
    return src[:m.start(2)] + new.encode() + src[m.end(2):]


def set_dose_pin(src: bytes, lever: str, new: str, log: list) -> bytes:
    m = _one(src, rb"^(_R10S3_FIXED_DOSE(?:: [^=\r\n]+?)? = \{[^}\r\n]*?\"" + lever.encode() + rb"\": )(None|\"[^\"\r\n]*\")", f"_R10S3_FIXED_DOSE[{lever!r}]")
    cur = m.group(2).decode()
    lit = f'"{new}"'
    if cur == lit:
        log.append(f"PIN _R10S3_FIXED_DOSE[{lever}] SAME {lit}")
        return src
    if cur != "None":
        raise Refused("PIN-CONFLICT", f"_R10S3_FIXED_DOSE[{lever!r}] is already {cur}, this call writes {lit}")
    log.append(f"PIN _R10S3_FIXED_DOSE[{lever}] OPEN->{lit}")
    return src[:m.start(2)] + lit.encode() + src[m.end(2):]


def set_admitted(src: bytes, adm: tuple[str, ...], log: list) -> bytes:
    lit = "(" + "".join(f'"{x}", ' for x in adm).rstrip(", ") + ("," if len(adm) == 1 else "") + ")"
    m = _one(src, rb"^(R10S3_ADMITTED_S2(?:: [^=\r\n]+?)? = )(None|\([^)\r\n]*\))", "R10S3_ADMITTED_S2")
    cur = m.group(2).decode()
    norm = lambda s: tuple(re.findall(r'"([^"]+)"', s))                    # noqa: E731
    if cur != "None" and norm(cur) == adm:
        log.append(f"PIN R10S3_ADMITTED_S2 SAME {cur}")
        return src
    if cur != "None":
        raise Refused("PIN-CONFLICT", f"R10S3_ADMITTED_S2 is already {cur}, this call writes {lit}")
    log.append(f"PIN R10S3_ADMITTED_S2 OPEN->{lit}")
    return src[:m.start(2)] + lit.encode() + src[m.end(2):]


# ------------------------------------------------------------------------------------------ the plan
def plan(tree: Path, ns) -> tuple[dict[str, bytes], list[str], tuple, dict]:
    for f in (GATE, PREM, BUILDER):
        if not (tree / f).is_file():
            raise Refused("NO-MATCH", f"{tree / f} is not a file: --tree is not a repo tree")
    for what, v in (("--str-labels-md5", ns.str_labels_md5), ("--hier-const-md5", ns.hier_const_md5)):
        if not MD5_RE.match(v or ""):
            raise Refused("BAD-MD5", f"{what} {v!r}: 32 lowercase hex digits")
    gate = (tree / GATE).read_bytes()
    levers, dosed = read_tuple_const(gate, "R10S3_S2_LEVERS"), read_tuple_const(gate, "_R10S3_S2_DOSED")
    adm = () if ns.admitted.strip().lower() == "none" else tuple(x for x in ns.admitted.split(",") if x)
    if len(set(adm)) != len(adm) or any(x not in levers for x in adm) or len([x for x in adm if x in dosed]) > 1:
        raise Refused("BAD-ADMITTED", f"--admitted {ns.admitted!r}: names out of {levers}, none repeated, at most ONE dosed lever {dosed}")
    adm = tuple(x for x in levers if x in adm)
    doses: dict[str, str] = {}
    for it in ns.dose or []:
        m = re.fullmatch(r"([a-z0-9]+)=([0-9]+(?:\.[0-9]+)?)", it)
        if not m or float(m.group(2)) <= 0 or m.group(1) in doses:
            raise Refused("DOSE-SUPERFLUOUS", f"--dose {it!r}: expected one <lever>=<positive decimal> per lever")
        doses[m.group(1)] = m.group(2)
    for x in adm:
        if x in dosed and x not in doses:
            raise Refused("DOSE-MISSING", f"admitted dosed lever {x}: --dose {x}=<w> is required (PREREG_R10S3 sec. 9 item 3)")
    for x in doses:
        if x not in adm or x not in dosed:
            raise Refused("DOSE-SUPERFLUOUS", f"--dose {x}: not an admitted dosed lever (admitted: {list(adm) or 'none'}, dosed: {list(dosed)})")
    for x, w in doses.items():
        if x != "r10bev":
            raise Refused("DOSE-BOUNDS", f"{x}: no sealed clamp is known to this tool (only r10bev's `_R10B_DOSE_CAL` bounds); the MM closes {x}'s dose by hand")
        lo, hi = read_bounds(gate)
        if not lo <= float(w) <= hi:
            raise Refused("DOSE-BOUNDS", f"--dose {x}={w} is outside the sealed clamp [{lo}, {hi}] (_R10B_DOSE_CAL bounds in {GATE})")
    if ns.cost_cap is not None and not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", ns.cost_cap):
        raise Refused("BAD-COST-CAP", f"--cost-cap {ns.cost_cap!r}: a positive decimal s/step")
    if ns.cost_cap is not None and float(ns.cost_cap) <= 0:
        raise Refused("BAD-COST-CAP", f"--cost-cap {ns.cost_cap!r}: must be > 0")
    blob = check_seal(Path(ns.prereg))
    log: list[str] = []
    g = set_admitted(gate, adm, log)
    g = set_pin(g, "_R10S3_PREREG_BLOB", f'"{blob}"', log)
    g = set_pin(g, "_R10S3_STR_LABELS_MD5", f'"{ns.str_labels_md5}"', log)
    g = set_pin(g, "_R10S3_HIER_CONST_MD5", f'"{ns.hier_const_md5}"', log)
    if ns.cost_cap is not None:
        g = set_pin(g, "_R10S3_COST_CAP", f'"{ns.cost_cap}"', log)
    for x, w in doses.items():
        g = set_dose_pin(g, x, w, log)
    prem = set_pin((tree / PREM).read_bytes(), "CONST_TABLE_MD5", f'"{ns.hier_const_md5}"', log)
    return {GATE: g, PREM: prem}, log, adm, doses


# ------------------------------------------------------------------------------------------ builder / probe
def _run(tree: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, str(tree / BUILDER), *args], capture_output=True, text=True, encoding="utf-8", env=env, cwd=str(tree))


def builder_args(adm: tuple, doses: dict) -> list[str]:
    a = ["--admitted", ",".join(adm) or "none"]
    for x, w in doses.items():
        a += ["--dose", f"{x}={w}"]
    return a


def probe(tree: Path) -> dict:
    sys.path.insert(0, str(tree / "stack" / "scripts"))
    sys.path.insert(1, str(tree / "stack"))
    import launch_gate as LG  # noqa: E402
    return {"admitted": LG.R10S3_ADMITTED_S2, "open": {k: [i["id"] for i in LG.PROFILES[k]["open_items"]] for k in ("r10s3-h", "r10s3-f")}}


def main(argv: list[str] | None = None) -> int:
    for st in (sys.stdout, sys.stderr):                                         # a card title can hold characters cp1252 cannot print
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tree")
    ap.add_argument("--admitted")
    ap.add_argument("--dose", action="append")
    ap.add_argument("--prereg")
    ap.add_argument("--str-labels-md5")
    ap.add_argument("--hier-const-md5")
    ap.add_argument("--cost-cap")
    ap.add_argument("--dry-run", action="store_true", help="plan and validate (incl. the argv builder into a temp dir); write nothing")
    ap.add_argument("--probe", action="store_true", help="(internal) print the tree's pins and open items as JSON")
    ns = ap.parse_args(argv)
    if not ns.tree:
        ap.error("--tree is required")
    tree = Path(ns.tree).resolve()
    if ns.probe:
        print(json.dumps(probe(tree)))
        return 0
    if not (ns.admitted and ns.prereg and ns.str_labels_md5 and ns.hier_const_md5):
        ap.error("--admitted, --prereg, --str-labels-md5 and --hier-const-md5 are required")
    try:
        edits, log, adm, doses = plan(tree, ns)
        with tempfile.TemporaryDirectory() as td:                               # the builder against the PRE-edit gate: validates admitted / doses before anything is written
            r = _run(tree, *builder_args(adm, doses), "--out-dir", td)
            if r.returncode != 0:
                raise Refused("BUILDER", (r.stdout + r.stderr).strip()[-600:])
        for line in log:
            print(line)
        if ns.dry_run:
            print("DRY-RUN: nothing written")
            return 0
        for rel, data in edits.items():
            p = tree / rel
            if p.read_bytes() != data:
                tmp = p.with_name(p.name + ".s3tmp")
                tmp.write_bytes(data)
                os.replace(tmp, p)
        out_dir = tree / RUNS_D
        r = _run(tree, *builder_args(adm, doses), "--out-dir", str(out_dir))
        if r.returncode != 0:
            raise Refused("BUILDER", (r.stdout + r.stderr).strip()[-600:])
        print(r.stdout.strip())
        r = _run(tree, *builder_args(adm, doses), "--out-dir", str(out_dir), "--check")
        if r.returncode != 0 or r.stdout.strip() or r.stderr.strip():
            raise Refused("CHECK", (r.stdout + r.stderr).strip()[-600:] or f"rc {r.returncode}")
        print("CHECK silent (rc 0)")
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--tree", str(tree), "--probe"], capture_output=True, text=True, encoding="utf-8",
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8"))
        print("STILL-OPEN " + (p.stdout.strip() if p.returncode == 0 else f"(probe failed: {p.stderr.strip()[-300:]})"))
        return 0
    except Refused as e:
        print(str(e))
        return 2


if __name__ == "__main__":
    sys.exit(main())
