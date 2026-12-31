"""s3_premises: the premises of an S3 checkpoint, recorded BESIDE the UNEDITED R8_LEGAL bridge (WP9, SPEC_REFCV10_S3.md sec. 2.4 / 2.5 / 3.2 / 8.1, MM 4a3d05, 2026-12-11).

WHY. The banked refcv8 bridge (`2026-10-19-refcv8-navsim/code/refcv8_bridge.py`) rolls S3 checkpoints UNCHANGED: its premise `strategic_off` (`--no-strategic`, bridge `load_refcv8`) stays true because L8-C re-opens only the
strategic -> tactical edge, and the TGP's ego motion comes through the `set_ego_window` call the bridge already makes (`run_model8`). That is a claim about CODE THAT IS NOT EDITED, so it holds only while (1) the bridge
files are byte-for-byte the ones this was written against, and (2) the checkpoint being read really is the S3 build the read kit thinks it is. A read kit calls this module and REFUSES otherwise.

WHAT IT RECORDS (every literal is independent of the code it checks; tests/test_s3_premises.py cross-checks each against `launch_gate.R10S3_*` and the trainer's stamps):
  * `BRIDGE_PINS`          git blob + sha256 of the three bridge files at the tip the S3 build was written against; `check_bridge(dir)` refuses a changed file (a bridge edit voids the premises below);
  * `L8_ARGV`              which L8 levers a read of an S3 checkpoint needs in the checkpoint's own run record (`config.json` `argv`): `--r10-tgp` + `--r10-tgp-t 4.0`, `--r10-man-tf`, `--r10-strategic-tac`,
                           `--r10-hier-feed live|const`, `--uplink-grad on`, plus the two flags the UNEDITED bridge already asserts (`--refcv8` -> `r8_enabled`, `--no-strategic` -> `strategic_off`);
  * `TGP_SEAM`             the seam field `tgp_xy` ([N, 2], metres, t0 ego frame, t_g = 4.0 s; `tgp_valid` [N] bool; alias `r10_tgp_mu`), the model output key it is read from, and the plan slot (5);
  * `CONST_TABLE`          the R10-F table: schema `tanitad.r10_hier_const/1`, the eval-kit name `r10_hier_const.json` (MM Q-W8-2), and its md5 (`CONST_TABLE_MD5`, None = the open item R10S3-HIER-CONST until WP10
                           builds it on Thor and the MM writes it here AND into `launch_gate._R10S3_HIER_CONST_MD5`);
  * `READ_STEP`            21,837 (MM Q3: every S3 run stops at the read step; the read is the EMA at that step).

USE. `check_run_record(config, arm="h"|"f"|None)` -> (reasons, record); `check_seam(npz_keys_or_arrays, n)`; `check_bridge(bridge_dir)`; CLI `python s3_premises.py --config config.json --arm h --bridge-dir <dir>` prints the
record as JSON and exits 1 when any premise is not met, 2 when it could not judge. stdlib only (no torch): a read kit imports it on any host.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

SCHEMA = "tanitad.r10_s3_premises/1"

#: the UNEDITED bridge files, pinned at the tip f89b1b75 (blob = `git hash-object --no-filters`, sha256 of the same bytes). A read kit refuses a checkpoint premise check when any differs.
BRIDGE_REL = "FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-19-refcv8-navsim/code"
BRIDGE_PINS = {
    "refcv8_bridge.py": {"git_blob": "99d96325904b7b85982736b904c8ed0ca023401e", "sha256": "c4386de32fa3ea15ad6fcf8ff0597e3773da1b01f280748cbe4e49f7f3af9be3"},
    "run_bridge8.py": {"git_blob": "c90b6541c8f1e9da36240cca0e3d6045863d289d", "sha256": "c15edbb9ca5e27e6a5bbddc32bfeb4e76226d6939fb55e33540be0b4d6e51440"},
    "boot8.py": {"git_blob": "faed052251cdaff20afbfb44bd559ef1530ff4e9", "sha256": "78b70689ed60d66e943ac2f5d0e63cb821fc43d928a3312f028e8dc0f803cd2c"},
}
#: the bridge's own premise keys (`load_refcv8` `checks`) that an S3 checkpoint must keep TRUE, and the argv fact each reads. S3 adds NO premise to the bridge: these two are the ones L8 could have moved.
BRIDGE_PREMISES_KEPT = {"strategic_off": "--no-strategic", "r8_enabled": "--refcv8"}

#: the L8 levers a read needs, as (flag, required value or None for a switch / a free value). Values are the SEALED S3 values (SPEC sec. 1.3, MM Q3 / Q7 / Q10).
L8_ARGV = {
    "--refcv8": None,
    "--no-strategic": None,
    "--r10-tgp": None,
    "--r10-tgp-t": "4.0",
    "--r10-man-tf": "*",
    "--r10-strategic-tac": None,
    "--r10-hier-feed": ("live", "const"),
    "--uplink-grad": "on",
}
TGP_SEAM = {"field": "tgp_xy", "valid_field": "tgp_valid", "alias": "r10_tgp_mu", "model_output_key": "r10_tgp_mu", "shape": "[N, 2] (x, y) metres", "frame": "t0 ego frame", "t_g_s": 4.0, "plan_slot": 5,
            "human_reference": "human_future_poses[7, :2] (0.5 s spacing: pose 7 = 4.0 s)"}
READ_STEP = 21837
CONST_TABLE = {"schema": "tanitad.r10_hier_const/1", "kit_name": "r10_hier_const.json", "stamp_path": ("r10_l8", "hier", "table_md5")}
CONST_TABLE_MD5: str | None = "a48c80105681d64c57d3a75f5f327b8f"          # OPEN ITEM R10S3-HIER-CONST: WP10 builds the table on Thor; the MM writes its md5 here and into launch_gate._R10S3_HIER_CONST_MD5
_MD5 = re.compile(r"^[0-9a-f]{32}$")


def git_blob_id(data: bytes) -> str:
    """git's blob id of `data` (`git hash-object --no-filters`)."""
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def flag_pairs(argv: list) -> list[tuple[str, list[str]]]:
    out: list[tuple[str, list[str]]] = []
    for tok in argv:
        tok = str(tok)
        if tok.startswith("--"):
            if "=" in tok:
                f, v = tok.split("=", 1)
                out.append((f, [v]))
            else:
                out.append((tok, []))
        elif out:
            out[-1][1].append(tok)
    return out


def _values(argv: list, flag: str) -> list[str] | None:
    got = None
    for f, v in flag_pairs(argv):
        if f == flag:
            got = list(v)
    return got


def check_bridge(bridge_dir) -> tuple[list[str], dict]:
    """The three bridge files under `bridge_dir` are the pinned bytes. A missing or changed file is a refusal (the premises below were written against THESE bytes)."""
    reasons: list[str] = []
    rec: dict = {}
    for name, pin in BRIDGE_PINS.items():
        p = Path(bridge_dir) / name
        if not p.is_file():
            reasons.append(f"bridge file {name} is not under {bridge_dir}: the S3 premises cannot be tied to an unedited bridge")
            rec[name] = {"present": False}
            continue
        data = p.read_bytes()
        got = {"git_blob": git_blob_id(data), "sha256": hashlib.sha256(data).hexdigest()}
        rec[name] = {"present": True, **got, "pinned": pin, "match": got == pin}
        if got["git_blob"] != pin["git_blob"] or got["sha256"] != pin["sha256"]:
            reasons.append(f"bridge file {name} is NOT the pinned one (blob {got['git_blob']} vs {pin['git_blob']}): the bridge was edited, so `strategic_off` / the ego-window premises are unproven for S3")
    return reasons, rec


def check_run_record(config: dict, arm: str | None = None, *, const_md5: str | None = CONST_TABLE_MD5, read_step: int | None = None) -> tuple[list[str], dict]:
    """The checkpoint's own run record (`config.json`) meets every S3 premise. `arm` 'h' (live) / 'f' (const) / None (either, named in the record). `const_md5` = the sealed table md5 (None = the pin is open: the
    record's md5 must still equal the argv's). `read_step`, when given, must be 21,837 (MM Q3)."""
    reasons: list[str] = []
    rec: dict = {"schema": SCHEMA, "arm_asked": arm}
    argv = [str(x) for x in (config.get("argv") or [])]
    if not argv:
        return ["the run record carries no `argv`: the L8 premises cannot be read"], rec
    for flag, want in L8_ARGV.items():
        got = _values(argv, flag)
        if got is None:
            reasons.append(f"premise: {flag} is not in the checkpoint's argv ({'a read of an S3 checkpoint needs it' if flag not in ('--refcv8', '--no-strategic') else 'the UNEDITED bridge asserts it'})")
        elif want is None:
            if got:
                reasons.append(f"premise: {flag} is a switch but carries {got}")
        elif isinstance(want, tuple):
            if got not in ([w] for w in want):
                reasons.append(f"premise: {flag} {got} is not one of {list(want)}")
        elif want != "*" and got != [want]:
            reasons.append(f"premise: {flag} {got} is not {want!r}")
        elif want == "*" and len(got) != 1:
            reasons.append(f"premise: {flag} must carry one START,END value, got {got}")
    feed = (_values(argv, "--r10-hier-feed") or [None])[0]
    rec["feed"] = feed
    if arm is not None and feed != {"h": "live", "f": "const"}.get(arm):
        reasons.append(f"premise: the read kit asked for R10-{arm.upper()} but the checkpoint's `--r10-hier-feed` is {feed!r}")
    has_const = _values(argv, "--r10-hier-const") is not None or _values(argv, "--r10-hier-const-md5") is not None
    if feed == "live" and has_const:
        reasons.append("premise: R10-H (live) carries the const table flags")
    l8 = config.get("r10_l8") or {}
    if not l8:
        reasons.append("premise: the run record has no `r10_l8` block (the trainer stamps what was BUILT; an argv alone is a declaration)")
    tgp = l8.get("tgp") or {}
    if tgp:
        if not (tgp.get("built") is True and math.isclose(float(tgp.get("t_g", -1)), TGP_SEAM["t_g_s"]) and int(tgp.get("slot", -1)) == TGP_SEAM["plan_slot"]):
            reasons.append(f"premise: the BUILT TGP is not the 4.0 s slot-5 head (built {tgp.get('built')!r}, t_g {tgp.get('t_g')!r}, slot {tgp.get('slot')!r})")
    elif l8:
        reasons.append("premise: `r10_l8.tgp` is absent: the TGP was not built")
    hier = l8.get("hier") or {}
    if hier and hier.get("feed") != feed:
        reasons.append(f"premise: the BUILT feed {hier.get('feed')!r} != the argv's {feed!r}")
    st = l8.get("str") or {}
    if st and not (st.get("bypass_ctx") is True and st.get("bypass_tac") is False):
        reasons.append(f"premise: L8-C must re-open ONLY the strategic -> tactical edge (bypass_ctx True, bypass_tac False); built {st.get('bypass_ctx')!r} / {st.get('bypass_tac')!r}")
    elif l8 and not st:
        reasons.append("premise: `r10_l8.str` is absent: the strategic -> tactical edge was not built")
    up = config.get("uplink_grad")
    if not (isinstance(up, dict) and up.get("declared") == "on" and up.get("built") is True):
        reasons.append(f"premise (MM Q10): `uplink_grad` must be declared 'on' and built True in both arms, got {up!r}")
    tab_md5 = hier.get("table_md5")
    argv_md5 = (_values(argv, "--r10-hier-const-md5") or [None])[0]
    rec["const_table"] = {"argv_md5": argv_md5, "built_md5": tab_md5, "sealed_md5": const_md5, "kit_name": CONST_TABLE["kit_name"]}
    if feed == "const":
        if not (argv_md5 and _MD5.match(argv_md5)):
            reasons.append(f"premise: R10-F's `--r10-hier-const-md5` {argv_md5!r} is not a 32-digit md5")
        if tab_md5 != argv_md5:
            reasons.append(f"premise: R10-F's built table md5 {tab_md5!r} != the argv's {argv_md5!r}")
        if const_md5 is not None and argv_md5 != const_md5:
            reasons.append(f"premise: R10-F's table md5 {argv_md5!r} is not the sealed {const_md5!r}")
        tbl = (_values(argv, "--r10-hier-const") or [""])[0]
        if tbl and Path(str(tbl).replace("\\", "/")).name != CONST_TABLE["kit_name"]:
            rec["table_basename_note"] = f"the argv names {Path(str(tbl).replace(chr(92), '/')).name!r}; the eval kit ships it as {CONST_TABLE['kit_name']!r} (loader PATH_REMAP_SPEC)"
    if read_step is not None:
        rec["read_step"] = int(read_step)
        if int(read_step) != READ_STEP:
            reasons.append(f"premise (MM Q3): the read is the EMA at step {READ_STEP}, not {read_step}")
    run = config.get("r10_s3_run")
    rec["stop_at_step"] = (run or {}).get("stop_at_step") if isinstance(run, dict) else None
    sv = _values(argv, "--stop-at-step")
    if sv is None or sv != [str(READ_STEP)]:
        reasons.append(f"premise (MM Q3): `--stop-at-step` {sv} is not {READ_STEP}")
    rec["bridge_premises_kept"] = {k: (_values(argv, v) is not None) for k, v in BRIDGE_PREMISES_KEPT.items()}
    return reasons, rec


def check_seam(seam, n: int | None = None) -> tuple[list[str], dict]:
    """A seam export of an S3 checkpoint carries the TGP field the WP6 TACTICAL goal-setting cell reads: `tgp_xy` (or its alias) [N, >= 2], finite, N tokens; `tgp_valid` [N] bool when present.
    `seam` is a mapping (an opened npz) or an iterable of key names (shape then unchecked)."""
    reasons: list[str] = []
    keys = set(seam.keys() if hasattr(seam, "keys") else seam)
    field = next((k for k in (TGP_SEAM["field"], TGP_SEAM["alias"]) if k in keys), None)
    rec = {"field": field, "looked_for": [TGP_SEAM["field"], TGP_SEAM["alias"]]}
    if field is None:
        return [f"seam: no TGP field (looked for {rec['looked_for']}): the checkpoint is not an S3 export, or the exporter does not write `{TGP_SEAM['field']}`"], rec
    if hasattr(seam, "keys"):
        import numpy as np
        a = np.asarray(seam[field])
        rec["shape"] = list(a.shape)
        if a.ndim != 2 or a.shape[1] < 2:
            reasons.append(f"seam: `{field}` has shape {list(a.shape)}, not [N, >=2]")
        elif not np.isfinite(a[:, :2]).all() and TGP_SEAM["valid_field"] not in keys:
            reasons.append(f"seam: `{field}` has non-finite rows and the seam carries no `{TGP_SEAM['valid_field']}` to mask them")
        if n is not None and a.shape[0] != int(n):
            reasons.append(f"seam: `{field}` has {a.shape[0]} rows for {n} tokens")
        if TGP_SEAM["valid_field"] in keys:
            v = np.asarray(seam[TGP_SEAM["valid_field"]])
            rec["valid_shape"] = list(v.shape)
            if v.ndim != 1 or v.shape[0] != a.shape[0]:
                reasons.append(f"seam: `{TGP_SEAM['valid_field']}` has shape {list(v.shape)} for {a.shape[0]} rows")
    return reasons, rec


def premises_record() -> dict:
    """The recorded premises as one JSON-able document (what a read kit stamps beside its result)."""
    return {"schema": SCHEMA, "bridge_rel": BRIDGE_REL, "bridge_pins": BRIDGE_PINS, "bridge_premises_kept": BRIDGE_PREMISES_KEPT,
            "l8_argv": {k: (list(v) if isinstance(v, tuple) else v) for k, v in L8_ARGV.items()}, "tgp_seam": TGP_SEAM, "const_table": {**CONST_TABLE, "md5": CONST_TABLE_MD5, "open_item": "R10S3-HIER-CONST" if CONST_TABLE_MD5 is None else None},
            "read_step": READ_STEP}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="the checkpoint's run record (config.json)")
    ap.add_argument("--arm", choices=("h", "f"), default=None)
    ap.add_argument("--bridge-dir", default=None, help="the directory holding the UNEDITED refcv8_bridge.py / run_bridge8.py / boot8.py")
    ap.add_argument("--const-md5", default=CONST_TABLE_MD5)
    ap.add_argument("--read-step", type=int, default=None)
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    try:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(json.dumps({"verdict": "ERROR", "why": f"{type(e).__name__}: {e}"}))
        return 2
    reasons, rec = check_run_record(cfg, a.arm, const_md5=a.const_md5, read_step=a.read_step)
    if a.bridge_dir:
        br, brec = check_bridge(a.bridge_dir)
        reasons += br
        rec["bridge"] = brec
    print(json.dumps({"verdict": "FAIL" if reasons else "PASS", "reasons": reasons, "record": rec}, indent=1, default=str))
    return 1 if reasons else 0


if __name__ == "__main__":
    sys.exit(main())
