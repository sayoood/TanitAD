#!/usr/bin/env python3
"""r10rl_fill.py -- resolve the 20 `@@FILL:<name>@@` markers of the R10-RL launch argv (B5 step 1; WPB_TRAINER_PLAN sec. 5, LITERALS_DECIDED_MM).

    python r10rl_fill.py --stage pre|smoke|final --git-argv stack/ops/runs.d/nt-r10rl-s0.argv.json --record <fills.json>
        [--out <filled.argv.json>] [--inputs-json <map.json>] [--input NAME=PATH ...] [--k12-record <smoke_record.json>] [--smoke-out DIR]

NAMES (the marker names, one input each): r10_rl_init  r10_rl_pool  r10_rl_hold  r10_rl_human  r10_rl_row9  r10_rl_row9_knots  r10_rl_probe_tokens
r10_rl_probe_base  (files: the PATH is named, the hash is COMPUTED: md5 for the init, sha256 for the rest, never typed)   r10_rl_probe_code  r10_metric_cache
r10_pdm_code_dir  (directories).  `halt_k1` / `halt_k2` come from the K12 record of the zero-lr smoke (stage final) -- never typed.

STAGES
  pre    verify every input that exists by NAME on this host and write the fills record (with the COUNTS of the pool / hold / row-9 lists, read as the trainer reads them; --expect-pool N
         --expect-hold N --expect-row9 N make a different count a refusal -- no default is invented: the numbers are the PI's / the card's); no argv.  Open: probe_base (not yet dumped), row9_knots (made by r10rl_row9_knots.py, after the base dump), halt_k1, halt_k2.
  smoke  the argv of the 40-update zero-lr smoke and of KT-RL (own copy, never gated, never minted): every marker filled except that halt_k1 / halt_k2 are the
         DISARM literal (the smoke measures the statistic; a halt must not stop it), `--lr 0.0`, `--steps 40`, `--out <--smoke-out>`.  Needs probe_base.
  final  the argv that is bound, gated and minted: every marker filled, halt_k1 / halt_k2 from a K12 record whose status is OK.  Nothing else differs from the git argv.

REFUSES (exit 3, line `REFUSED: ...`): a git argv that is not an R10-RL argv; a marker that is not one of the 20 known ones, or is not right after its own flag; a missing /
empty / non-absolute input; a directory input that is not a directory (the probe-code dir must hold r10rl_probe.py and probe_bridge.json);
a hash that disagrees with a literal already in the git argv (the row-9 list); a final fill without an OK K12 record; any marker left open that the stage does not allow open; a filled
copy that differs from the git argv in anything but the marker values (and, in the smoke stage, --lr / --steps / --out); an existing `--out` / `--record` whose bytes differ from the
fresh result (a bound argv is never rewritten).  Never writes the git file.  Success prints `FILL-OK ...` lines and `ZZR10RLFILL-OKZZ`.

stdlib only (Thor's venv has no scipy / pytest; the dev box runs it unchanged).  Evidence class: MEASURED by stack/tests/test_r10rl_thor_kit.py on a synthetic folder; NOT run on Thor.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

SCHEMA = "r10rl-fills/1"
K12_SCHEMA = "r10rl-k12/1"
SMOKE_DISARM = "1000000000.0"                 # the smoke's halt literal: a halt never stops the measurement of the statistic it will later bound
SMOKE_UPDATES = "40"
SMOKE_LR = "0.0"

#: marker name -> (flag, kind, hash marker name | None, algo | None)
FILES = {
    "r10_rl_init": ("--r10-rl-init", "file", "r10_rl_init_hash", "md5"),
    "r10_rl_pool": ("--r10-rl-pool", "file", "r10_rl_pool_hash", "sha256"),
    "r10_rl_hold": ("--r10-rl-hold", "file", "r10_rl_hold_hash", "sha256"),
    "r10_rl_human": ("--r10-rl-human", "file", "r10_rl_human_hash", "sha256"),
    "r10_rl_row9": ("--r10-rl-row9", "file", None, "sha256"),                  # its hash flag carries a repo literal (R10RL_ROW9_SHA256): the computed hash must EQUAL it
    "r10_rl_row9_knots": ("--r10-rl-row9-knots", "file", "r10_rl_row9_knots_hash", "sha256"),
    "r10_rl_probe_tokens": ("--r10-rl-probe-tokens", "file", "r10_rl_probe_tokens_hash", "sha256"),
    "r10_rl_probe_base": ("--r10-rl-probe-base", "file", "r10_rl_probe_base_hash", "sha256"),
    "r10_rl_probe_code": ("--r10-rl-probe-code", "dir", None, None),
    "r10_metric_cache": ("--r10-metric-cache", "dir", None, None),
    "r10_pdm_code_dir": ("--r10-pdm-code-dir", "dir", None, None),
}
HASH_FLAGS = {"r10_rl_init_hash": "--r10-rl-init-md5", "r10_rl_pool_hash": "--r10-rl-pool-sha256", "r10_rl_hold_hash": "--r10-rl-hold-sha256",
              "r10_rl_human_hash": "--r10-rl-human-sha256", "r10_rl_row9_knots_hash": "--r10-rl-row9-knots-sha256",
              "r10_rl_probe_tokens_hash": "--r10-rl-probe-tokens-sha256", "r10_rl_probe_base_hash": "--r10-rl-probe-base-sha256"}
ROW9_HASH_FLAG = "--r10-rl-row9-sha256"
HALT = {"halt_k1": "--halt-k1", "halt_k2": "--halt-k2"}
MARKER_FLAG = {**{n: v[0] for n, v in FILES.items()}, **HASH_FLAGS, **HALT}
assert len(MARKER_FLAG) == 20
HEX_LEN = {"md5": 32, "sha256": 64}
#: names that may stay open, per stage (the marker itself, and for a file input its hash marker)
OPEN = {"pre": {"r10_rl_probe_base", "r10_rl_probe_base_hash", "r10_rl_row9_knots", "r10_rl_row9_knots_hash", "halt_k1", "halt_k2"},   # the base dump and the row-9 knots are made AFTER the pre stage
        "smoke": set(), "final": set()}
SMOKE_CHANGES = {"--lr": SMOKE_LR, "--steps": SMOKE_UPDATES}
_ABS = re.compile(r"^(/|[A-Za-z]:[/\\])")
_MARK = re.compile(r"^@@FILL:([A-Za-z0-9_]+)@@$")


def refuse(msg: str):
    print(f"REFUSED: {msg}")
    raise SystemExit(3)


def argv_sha(argv: list) -> str:
    """The gate's `argv_sha256`: sha256 of the compact JSON of the argv list."""
    return hashlib.sha256(json.dumps(argv, separators=(",", ":")).encode("utf-8")).hexdigest()


def file_hash(path: str, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def literal_k12(x) -> str:
    """The text written into the argv for a halt literal: a positive finite float's `str()` (the gate compares the argv as text)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        refuse(f"halt literal {x!r} is not a number")
    if not (math.isfinite(v) and v > 0.0):
        refuse(f"halt literal {x!r} is not a positive finite number (row 5d: a literal at 0 is a launch blocker)")
    if str(v) != str(x):
        refuse(f"halt literal {x!r} is not the str() of its float ({str(v)!r}): the pin and the argv are compared as text")
    return str(v)


def read_k12(path: str) -> dict:
    p = Path(path)
    if not p.is_file():
        refuse(f"no K12 record at {path}")
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception as ex:                                              # noqa: BLE001
        refuse(f"{path} is not JSON: {ex}")
    if not isinstance(d, dict) or d.get("schema") != K12_SCHEMA:
        refuse(f"{path} is not a {K12_SCHEMA} record")
    if d.get("status") != "OK":
        refuse(f"the K12 record status is {d.get('status')!r}, not OK: {d.get('why', '')}")
    return {"halt_k1": literal_k12(d.get("halt_k1_literal")), "halt_k2": literal_k12(d.get("halt_k2_literal")), "sha256": file_hash(path, "sha256")}


def _pin_literal(text: str, name: str):
    import ast
    m = re.search(rf"^{name}\b[^=\n]*=\s*(.+?)\s*(?:#.*)?$", text, re.M)
    if not m:
        refuse(f"launch_gate.py carries no {name} line")
    try:
        return ast.literal_eval(m.group(1))
    except Exception:                                                   # noqa: BLE001
        refuse(f"launch_gate.py's {name} is not a literal: {m.group(1)!r}")


def check_pins(launch_gate: str, k12: dict, ktrl_record: str) -> dict:
    """The final argv is gated against the PINS of the shipped tree: R10RL-K12 (`_R10RL_HALT` == the smoke's literals as text) and R10RL-KTRL (`_R10RL_KTRL_SHA256` == the sha256 of a PASS
    KT-RL record).  Refuses if either is still open or differs: gating an argv against a pin that is not yet the measurement would only fail later and louder."""
    text = Path(launch_gate).read_text(encoding="utf-8")
    halt = _pin_literal(text, "_R10RL_HALT")
    if not (isinstance(halt, tuple) and len(halt) == 2) or halt[0] is None or halt[1] is None:
        refuse(f"launch_gate._R10RL_HALT is {halt!r}: open item R10RL-K12 is not closed in this tree (write {k12['halt_k1']!r}, {k12['halt_k2']!r}, land, re-ship)")
    if (str(halt[0]), str(halt[1])) != (k12["halt_k1"], k12["halt_k2"]):
        refuse(f"launch_gate._R10RL_HALT {halt!r} != the smoke's literals ({k12['halt_k1']!r}, {k12['halt_k2']!r})")
    pin = _pin_literal(text, "_R10RL_KTRL_SHA256")
    rp = Path(ktrl_record)
    if not rp.is_file():
        refuse(f"no KT-RL record at {ktrl_record}")
    got = file_hash(ktrl_record, "sha256")
    if pin is None:
        refuse(f"launch_gate._R10RL_KTRL_SHA256 is None: open item R10RL-KTRL is not closed in this tree (write {got})")
    if str(pin).lower() != got:
        refuse(f"launch_gate._R10RL_KTRL_SHA256 {str(pin)[:16]}.. != the KT-RL record's sha256 {got[:16]}..")
    kd = json.loads(rp.read_text(encoding="utf-8"))
    if kd.get("schema") != "r10rl-ktrl/1" or kd.get("verdict") != "PASS":
        refuse(f"the KT-RL record is not a PASS record of schema r10rl-ktrl/1 (verdict {kd.get('verdict')!r})")
    return {"halt_pin": [str(halt[0]), str(halt[1])], "ktrl_sha256": got}


def resolve_input(name: str, path: str) -> dict:
    flag, kind, _hm, algo = FILES[name]
    if not path or not _ABS.match(path) or re.search(r"\s", path) or "@@FILL" in path:
        refuse(f"input {name}: {path!r} is not an absolute path without whitespace")
    p = Path(path)
    if kind == "dir":
        if not p.is_dir():
            refuse(f"input {name}: {path} is not a directory")
        if name == "r10_rl_probe_code":
            for need in ("r10rl_probe.py", "probe_bridge.json"):
                if not (p / need).is_file():
                    refuse(f"input {name}: {path} lacks {need} (the in-run probe's code dir: the probe script and its pinned bridge argv)")
        return {"path": path, "kind": "dir"}
    if not p.is_file():
        refuse(f"input {name}: {path} is not a file")
    n = p.stat().st_size
    if n == 0:
        refuse(f"input {name}: {path} is empty")
    return {"path": path, "kind": "file", "algo": algo, "hash": file_hash(path, algo), "bytes": n}


def count_list(name: str, path: str) -> int:
    """The number of entries of a pool / hold / row-9 list, read EXACTLY as the trainer reads it (`refcv10_rl_train.read_pool` / `read_hold` / `read_row9`): a JSON list or a
    `{"tokens": [...]}` doc for the pool and the row-9 list; a JSON list or one non-blank name per line for the hold list.  Raises ValueError on a file that is not that shape."""
    txt = Path(path).read_text(encoding="utf-8")
    if name == "r10_rl_hold":
        items = json.loads(txt) if txt.lstrip().startswith("[") else txt.splitlines()
        items = [str(x).strip() for x in items if str(x).strip()]
    else:
        doc = json.loads(txt)
        items = doc["tokens"] if isinstance(doc, dict) else doc
        if not isinstance(items, list):
            raise ValueError("not a list of tokens")
    return len(items)


COUNTED = {"r10_rl_pool": "pool", "r10_rl_hold": "hold", "r10_rl_row9": "row9"}


def pair_at(argv: list, name: str) -> int:
    """Index of the VALUE token of marker `name`, which must sit right after its own flag (twice would be a refusal)."""
    idx = [i for i, t in enumerate(argv) if t == f"@@FILL:{name}@@"]
    if len(idx) != 1:
        refuse(f"marker @@FILL:{name}@@ occurs {len(idx)} times in the argv (needs exactly 1)")
    i = idx[0]
    if i == 0 or argv[i - 1] != MARKER_FLAG[name]:
        refuse(f"marker @@FILL:{name}@@ is not right after {MARKER_FLAG[name]} (found after {argv[i - 1] if i else None!r})")
    return i


def fill(doc: dict, stage: str, inputs: dict, k12: dict | None, smoke_out: str | None, expect: dict | None = None) -> tuple:
    """Pure.  -> (new doc | None for stage pre, record dict).  `inputs` maps name -> path.  `expect` ({"pool": n, "hold": n, "row9": n}, any subset, no defaults) is checked in stage pre."""
    argv = doc.get("argv")
    if not (isinstance(argv, list) and argv and all(isinstance(t, str) for t in argv)):
        refuse("the git argv has no `argv` list of strings")
    if "--r10-rl" not in argv or "--r10-rl-split" not in argv:
        refuse("the argv carries no --r10-rl / --r10-rl-split: not an R10-RL argv")
    found = {}
    for t in argv:
        m = _MARK.match(t)
        if m:
            found[m.group(1)] = True
        elif "@@FILL" in t:
            refuse(f"a malformed fill marker {t!r}")
    unknown = sorted(set(found) - set(MARKER_FLAG))
    if unknown:
        refuse(f"unknown marker(s) {unknown}: this tool knows exactly the 20 of the R10-RL argv")
    missing = sorted(set(MARKER_FLAG) - set(found))
    if missing:
        refuse(f"the git argv lacks marker(s) {missing}")
    for n in MARKER_FLAG:
        pair_at(argv, n)
    allowed_open = OPEN[stage]
    unused = sorted(set(inputs) - set(FILES))
    if unused:
        refuse(f"unknown input name(s) {unused}")
    resolved, rec_inputs = {}, {}
    for name in FILES:
        if name in inputs and inputs[name]:
            if name in allowed_open and stage == "pre" and not Path(inputs[name]).exists():
                continue
            r = resolve_input(name, inputs[name])
            resolved[name] = r
            rec_inputs[name] = {k: v for k, v in r.items()}
    # the literal row-9 hash is a repo constant: the computed one must equal it
    if "r10_rl_row9" in resolved:
        lit = argv[argv.index(ROW9_HASH_FLAG) + 1] if ROW9_HASH_FLAG in argv else None
        if lit is None or lit.startswith("@@"):
            refuse(f"the git argv has no literal {ROW9_HASH_FLAG}")
        if resolved["r10_rl_row9"]["hash"] != lit.lower():
            refuse(f"the row-9 list {resolved['r10_rl_row9']['path']} hashes to {resolved['r10_rl_row9']['hash'][:16]}.., the argv pins {lit[:16]}..: wrong file")
    # which markers does the stage fill?
    subs = {}
    for name, r in resolved.items():
        subs[name] = r["path"]
        hm = FILES[name][2]
        if hm:
            subs[hm] = r["hash"]
    if stage == "final":
        if k12 is None:
            refuse("stage final needs --k12-record (the OK record of the zero-lr smoke): the halt literals are measured, never typed")
        subs["halt_k1"], subs["halt_k2"] = k12["halt_k1"], k12["halt_k2"]
    elif stage == "smoke":
        subs["halt_k1"] = subs["halt_k2"] = SMOKE_DISARM
        if not smoke_out:
            refuse("stage smoke needs --smoke-out (the smoke's own run directory)")
    elif k12 is not None:
        refuse("--k12-record belongs to stage final only")
    open_now = sorted(set(MARKER_FLAG) - set(subs))
    bad_open = [n for n in open_now if n not in allowed_open]
    if bad_open:
        need = sorted({n for n in bad_open if n in FILES} | {n for n in FILES if FILES[n][2] in bad_open})
        refuse(f"stage {stage}: marker(s) {bad_open} are still open; name the input(s) {need or bad_open} (a path of a file that exists on this host)")
    rec = {"schema": SCHEMA, "stage": stage, "git_argv_sha256": argv_sha(argv), "inputs": {n: rec_inputs[n] for n in sorted(rec_inputs)},
           "values": {n: subs[n] for n in sorted(subs)}, "open": open_now}
    if k12 is not None:
        rec["k12_record_sha256"] = k12["sha256"]
    expect = dict(expect or {})
    if expect and stage != "pre":
        refuse("--expect-pool / --expect-hold / --expect-row9 belong to stage pre only")
    bad = sorted(set(expect) - set(COUNTED.values()))
    if bad:
        refuse(f"unknown expected count(s) {bad}")
    if stage == "pre":
        counts = {}
        for name, key in COUNTED.items():
            if name not in resolved:
                if key in expect:
                    refuse(f"--expect-{key} {expect[key]}: the {name} input is not present on this host, so its count cannot be checked")
                continue
            try:
                counts[key] = count_list(name, resolved[name]["path"])
            except (ValueError, KeyError, TypeError) as ex:
                if key in expect:
                    refuse(f"--expect-{key} {expect[key]}: {resolved[name]['path']} cannot be counted ({type(ex).__name__}: {str(ex)[:120]})")
                counts[key] = None                                    # recorded as unknown, never as zero
            if key in expect and counts[key] != int(expect[key]):
                refuse(f"{key} list holds {counts[key]} entries, the PI's number is {expect[key]}: wrong or half-written file ({resolved[name]['path']})")
        rec["counts"] = counts
        rec["expected"] = {k: int(v) for k, v in sorted(expect.items())}
        return None, rec
    new = copy.deepcopy(doc)
    out = list(argv)
    for n, v in subs.items():
        out[pair_at(argv, n)] = v
    allowed_changes = set()
    if stage == "smoke":
        for fl, v in SMOKE_CHANGES.items():
            if fl not in out:
                refuse(f"the argv carries no {fl} (the smoke changes it)")
            out[out.index(fl) + 1] = v
            allowed_changes.add(out.index(fl) + 1)
        if "--out" not in out:
            refuse("the argv carries no --out")
        out[out.index("--out") + 1] = smoke_out
        allowed_changes.add(out.index("--out") + 1)
    holes = [t for t in out if "@@FILL" in t]
    if holes:
        refuse(f"unresolved @@FILL token(s): {holes[:4]}")
    if any(t.startswith("PENDING") for t in out):
        refuse("the argv still carries a PENDING placeholder")
    if len(out) != len(argv):
        refuse("internal: the fill changed the argv length")
    diff = [i for i, (a, b) in enumerate(zip(argv, out)) if a != b]
    stray = [i for i in diff if not argv[i].startswith("@@FILL") and i not in allowed_changes]
    if stray:
        refuse(f"internal: the fill changed tokens other than the markers (positions {stray})")
    new["argv"] = out
    for e in new.get("edits") or []:                                     # the argv file's own change list repeats the markers in `now`: keep it a true description
        flag = e.get("flag")
        now = e.get("now")
        if isinstance(now, list) and any(isinstance(t, str) and "@@FILL" in t for t in now):
            e["now"] = [out[out.index(flag) + 1] if (isinstance(t, str) and "@@FILL" in t and flag in out) else t for t in now]
    left = [t for e in (new.get("edits") or []) for t in (e.get("now") or []) if isinstance(t, str) and "@@FILL" in t]
    if left:
        refuse(f"the `edits` list of the argv file still carries a marker: {left[:3]}")
    rec["filled_argv_sha256"] = argv_sha(out)
    if stage == "smoke":
        rec["smoke_changes"] = {"--lr": SMOKE_LR, "--steps": SMOKE_UPDATES, "--out": smoke_out, "halt_literals": SMOKE_DISARM}
    return new, rec


def write_exact(path: Path, text: str, what: str) -> None:
    if path.exists():
        if path.read_bytes() != text.encode("utf-8"):
            refuse(f"{path} exists and differs from the fresh {what}: a recorded / bound file is never rewritten (a new input => a new work dir)")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True, choices=("pre", "smoke", "final"))
    ap.add_argument("--git-argv", required=True)
    ap.add_argument("--record", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--inputs-json", default=None, help='{"r10_rl_init": "/abs/path", ...}')
    ap.add_argument("--input", action="append", default=[], help="NAME=PATH (repeatable; overrides --inputs-json)")
    ap.add_argument("--k12-record", default=None)
    ap.add_argument("--smoke-out", default=None)
    ap.add_argument("--expect-pool", type=int, default=None, help="stage pre: the pool list must hold exactly this many tokens (no default)")
    ap.add_argument("--expect-hold", type=int, default=None, help="stage pre: the hold list must hold exactly this many log names (no default)")
    ap.add_argument("--expect-row9", type=int, default=None, help="stage pre: the row-9 list must hold exactly this many tokens (no default)")
    ap.add_argument("--ktrl-record", default=None, help="stage final: with --launch-gate, the pins of that file must equal the two records")
    ap.add_argument("--launch-gate", default=None)
    a = ap.parse_args(argv)
    gp = Path(a.git_argv)
    if not gp.is_file():
        refuse(f"no git argv at {gp}")
    raw = gp.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    inputs = {}
    if a.inputs_json:
        inputs.update(json.loads(Path(a.inputs_json).read_text(encoding="utf-8")))
    for kv in a.input:
        if "=" not in kv:
            refuse(f"--input {kv!r} is not NAME=PATH")
        k, v = kv.split("=", 1)
        inputs[k] = v
    k12 = read_k12(a.k12_record) if a.k12_record else None
    if a.stage != "pre" and not a.out:
        refuse(f"stage {a.stage} needs --out")
    if a.stage == "pre" and a.out:
        refuse("stage pre writes the record only (no argv)")
    if a.stage == "final":
        if not (a.ktrl_record and a.launch_gate):
            refuse("stage final needs --ktrl-record and --launch-gate (the pins of the shipped tree must be the two records before an argv is bound)")
        pins = check_pins(a.launch_gate, k12, a.ktrl_record)
    elif a.ktrl_record or a.launch_gate:
        refuse("--ktrl-record / --launch-gate belong to stage final only")
    else:
        pins = None
    expect = {k: v for k, v in (("pool", a.expect_pool), ("hold", a.expect_hold), ("row9", a.expect_row9)) if v is not None}
    new, rec = fill(doc, a.stage, inputs, k12, a.smoke_out, expect)
    if pins:
        rec["pins"] = pins
    rec["git_argv_file_sha256"] = hashlib.sha256(raw).hexdigest()
    if a.out and Path(a.out).resolve() == gp.resolve():
        refuse("--out is the git argv: the git file is never rewritten")
    write_exact(Path(a.record), json.dumps(rec, indent=1, sort_keys=True) + "\n", "record")
    if new is not None:
        text = json.dumps(new, indent=1, ensure_ascii=False) + "\n"
        write_exact(Path(a.out), text, "fill")
        if json.loads(Path(a.out).read_text(encoding="utf-8"))["argv"] != new["argv"]:
            refuse(f"{a.out} does not read back as the fill")
        print(f"FILL-OK filled_argv_sha256={rec['filled_argv_sha256']} filled_file_sha256={hashlib.sha256(Path(a.out).read_bytes()).hexdigest()} out={a.out}")
    print(f"FILL-OK stage={a.stage} git_argv_sha256={rec['git_argv_sha256']} record={a.record} record_sha256={hashlib.sha256(Path(a.record).read_bytes()).hexdigest()}")
    for n, r in rec["inputs"].items():
        print(f"FILL-INPUT {n}: {r['path']}" + (f" {r['algo']}={r['hash']} bytes={r['bytes']}" if r["kind"] == "file" else ""))
    for k, v in (rec.get("counts") or {}).items():
        print(f"FILL-COUNT {k}={v}")
    for n in rec["open"]:
        print(f"FILL-OPEN {n}")
    print("ZZR10RLFILL-OKZZ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
