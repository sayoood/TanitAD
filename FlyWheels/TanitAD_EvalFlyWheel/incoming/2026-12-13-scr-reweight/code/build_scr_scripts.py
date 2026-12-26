#!/usr/bin/env python3
"""build_scr_scripts -- derives the SCR-REWEIGHT dump pieces from the VALIDATED sources by NAMED edits (each `old` must occur exactly once or the build refuses).

    python -I build_scr_scripts.py [--write] [--fanhead DIR] [--attr DIR]

  code/fan_dump_scr.py   <- fanhead/code/fan_dump.py          (E-NS-HEAD's fan tap: + sel_score_v3, r10_term_logits, the e9 masks, invariant I5)
  pod/roll_scr.sh        <- fanhead/pod/roll_fan.sh           (navtrain-sample roll through the tap, under the R10-SCR attribution env: rank key = `blended`)
  pod/roll_scr_nt.sh     <- r10scr-attr/pod/r10_navtest_read_attr.sh (the navtest read, bridge replaced by the tap, its OWN go file)

Without --write it only CHECKS that the committed outputs equal the re-derivation (the test uses this).  Source blob ids are recorded in SOURCES.json;
a source that changed since the derivation makes the check fail loudly (a stale derivation is a stale instrument that still passes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.dirname(HERE)
INC = os.path.dirname(KIT)
DEF_FANHEAD = os.path.join(INC, "2026-12-02-nt-a1-navtest-read", "fanhead")
DEF_ATTR = os.path.join(INC, "2026-12-10-r10scr-attr")

HDR = "# DERIVED FOR SCR-REWEIGHT by code/build_scr_scripts.py from {src} (named edits only; see EDITS there). Do not hand-edit.\n"


def blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


# ------------------------------------------------------------------------------------------------------------------------------------------------------
# fan_dump.py -> fan_dump_scr.py
# ------------------------------------------------------------------------------------------------------------------------------------------------------
FAN_EDITS = [
    ("E1 required keys: the per-candidate blended key and the heads' logits MUST be in the tapped output (absent = the tap is not on the R10 model: refuse on token 1)",
     'REQUIRED_KEYS = ("anchor_traj", "sel_idx", "traj")',
     'REQUIRED_KEYS = ("anchor_traj", "sel_idx", "traj", "sel_score_v3", "r10_term_logits")'),
    ("E2 optional keys: the e9 survivor masks and the heads' own aggregate",
     'OPTIONAL_KEYS = ("sel_score", "refined_logits", "anchor_logits", "reach_keep")',
     'OPTIONAL_KEYS = ("sel_score", "refined_logits", "anchor_logits", "reach_keep", "ceil_keep", "r8_emit_keep", "r10_sel_score")'),
    ("E3 invariant I5 call: argmax of the dumped blended key under the e9 masks == the emitted sel_idx (so the dump can carry the key the pick was made with)",
     '        self.buf.setdefault(arm, []).append((tok, int(seed), row))\n',
     '        _check_i5(row, sel, tok)                                            # I5 (SCR-REWEIGHT)\n'
     '        self.buf.setdefault(arm, []).append((tok, int(seed), row))\n'),
    ("E4 the I5 helper (numpy replica of refc_v3.e9_rank lives in scr_core.py, shipped beside this file)",
     'class DumpRefused(RuntimeError):',
     'def _check_i5(row, sel: int, tok: str) -> None:\n'
     '    """I5: the dumped `sel_score_v3` (R10 eval rank mode = blended) ranked through the e9 masks reproduces the emitted pick."""\n'
     '    if os.environ.get("TANITAD_R10_EVAL_RANK") != "blended":\n'
     '        raise DumpRefused(f"I5 {tok}: TANITAD_R10_EVAL_RANK={os.environ.get(\'TANITAD_R10_EVAL_RANK\')!r} (the dump is only defined under `blended`)")\n'
     '    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n'
     '    import scr_core as S  # noqa: E402\n'
     '    key = row["sel_score_v3"][None, :].astype(np.float64)\n'
     '    rank = S.e9_rank_np(key, None if "reach_keep" not in row else row["reach_keep"][None], None if "ceil_keep" not in row else row["ceil_keep"][None],\n'
     '                        None if "r8_emit_keep" not in row else row["r8_emit_keep"][None])\n'
     '    if int(np.argmax(rank, axis=1)[0]) != sel:\n'
     '        raise DumpRefused(f"I5 {tok}: argmax of the e9-masked dumped sel_score_v3 = {int(np.argmax(rank, axis=1)[0])} != emitted sel_idx {sel}")\n'
     '\n\n'
     'class DumpRefused(RuntimeError):'),
    ("E5 docstring: I5 and the lineage",
     'OUTPUT (beside the seam, in ``--out``):',
     'I5 (SCR-REWEIGHT) argmax of the e9-masked dumped ``sel_score_v3`` == ``sel_idx`` (needs TANITAD_R10_EVAL_RANK=blended in the environment).\n\n'
     'OUTPUT (beside the seam, in ``--out``):'),
]

# ------------------------------------------------------------------------------------------------------------------------------------------------------
# roll_fan.sh -> roll_scr.sh
# ------------------------------------------------------------------------------------------------------------------------------------------------------
ROLL_EDITS = [
    ("R1 kit dir", 'FHK=${FHK:-/workspace/r8ns/x2x3kit/fanhead} ', 'FHK=${FHK:-/workspace/r8ns/x2x3kit/scrrw} '),
    ("R2 env: the R10-SCR ATTRIBUTION env (arm tree + patched scorer, arm config, battery, TANITAD_R10_EVAL_RANK=blended); outputs under its own dir",
     '. /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh\n',
     '. /workspace/r8ns/x2x3kit/r10/r10_env_attr.sh\nSCRD=$NTD/r10read/scr_reweight; X23=$SCRD; mkdir -p $SCRD\n'),
    ("R3 the dump is only defined under the blended rank key",
     'x2x3_gpu_protocol "$0" "$@"\n',
     'x2x3_gpu_protocol "$0" "$@"\n[ "${TANITAD_R10_EVAL_RANK:-}" = blended ] || { echo ZZREFUSE_eval_rank_not_blended; exit 9; }\n'),
    ("R4 the tap file", '[ -s "$FHK/fan_dump.py" ] || { echo ZZREFUSE_no_fan_dump_py; exit 13; }',
     '[ -s "$FHK/fan_dump_scr.py" ] && [ -s "$FHK/scr_core.py" ] || { echo ZZREFUSE_no_fan_dump_scr_py; exit 13; }'),
    ("R5 out dir", 'FHD=$X23/fanhead; D=$FHD/roll_$TAG;', 'FHD=$X23/dump; D=$FHD/roll_$TAG;'),
    ("R6 gpu lock owner", "gpu_lock.acquire('fanhead-$TAG',0", "gpu_lock.acquire('scrrw-$TAG',0"),
    ("R7 the tap", '$PY $FHK/fan_dump.py $P/code', '$PY $FHK/fan_dump_scr.py $P/code'),
    ("R8 label", 'E-NS-HEAD fan roll, $TAG, dump $DUMP (navtrain sample; never a navtest number)', 'SCR-REWEIGHT fan roll, $TAG, dump $DUMP (navtrain sample; never a navtest number)'),
    ("R9 marker", 'echo "ZZFROLLED_${TAG}_$A"', 'echo "ZZSROLLED_${TAG}_$A"'),
    ("R10 header marker doc", '#   Markers: ZZFROLLED_<TAG>_<ARM>', '#   Markers: ZZSROLLED_<TAG>_<ARM>'),
]

# ------------------------------------------------------------------------------------------------------------------------------------------------------
# r10_navtest_read_attr.sh -> roll_scr_nt.sh
# ------------------------------------------------------------------------------------------------------------------------------------------------------
NT_EDITS = [
    ("N1 env: absolute path (this file lives in the scrrw kit dir, not the r10 dir)", '. "$(dirname "$0")/r10_env_attr.sh"',
     '. /workspace/r8ns/x2x3kit/r10/r10_env_attr.sh\nFHK=${FHK:-/workspace/r8ns/x2x3kit/scrrw}; SCRD=$NTD/r10read/scr_reweight; X23=$SCRD; mkdir -p $SCRD\n'
     'SCR_GO=$NTD/GO_SCRRW_CONFIRM.txt   # the MM writes it with the PI go; no script of this kit does'),
    ("N2 its OWN go file (never the attribution read's)", '[ -s $R10ACK ] || [ $MODE = SMOKE20 ] || { echo ZZREFUSE_no_go_ack; exit 10; }',
     '[ -s $SCR_GO ] || { echo ZZREFUSE_no_go_ack; exit 10; }\n'   # also for SMOKE20: it reads navtest tokens

     '[ "${TANITAD_R10_EVAL_RANK:-}" = blended ] || { echo ZZREFUSE_eval_rank_not_blended; exit 9; }\n'
     '[ -s "$FHK/fan_dump_scr.py" ] && [ -s "$FHK/scr_core.py" ] || { echo ZZREFUSE_no_fan_dump_scr_py; exit 13; }'),
    ("N3 the bridge, through the tap", 'if [ "$KNOCK" = none ]; then $PY $T/r8ns_bridge_wrap.py $P/code -- "${BARGS[@]}" > $OUT/bridge_navtest.log 2>&1',
     'if [ "$KNOCK" = none ]; then $PY $FHK/fan_dump_scr.py $P/code --fan-dump on --expect-n 149 -- "${BARGS[@]}" > $OUT/bridge_navtest.log 2>&1'),
    ("N4 dump record gate before the done marker",
     'date -Is > $OUT/navtest_done.txt; echo ZZNAVTESTDONE_$TAG',
     '$PY -c "\nimport json, sys\nr = json.load(open(sys.argv[1] + \'/fan_dump_record.json\')); n = int(sys.argv[2])\n'
     'assert r[\'verdict\'] == \'OK\', r\nfor arm in (\'R8_LEGAL\', \'R8_LEGAL_s1\'):\n    a = r[\'arms\'][arm]\n'
     '    assert a[\'n_tokens\'] == n and a[\'rows_crosscheck\'][\'status\'] == \'PASS\' and a[\'rows_crosscheck\'][\'n_model_rows_without_fan\'] == 0, a\n'
     '" $OUT/bridge_navtest $NEXP || { echo ZZREFUSE_fan_dump_record; exit 18; }\n'
     'date -Is > $OUT/navtest_done.txt; echo ZZNAVTESTDONE_$TAG'),
    ("N5 gpu lock owner", "gpu_lock.acquire('x2x3-$TAG',0", "gpu_lock.acquire('scrrw-nt-$TAG',0"),
    ("N6 label", 'RESULT (x2x3 navtest read $TAG knock=$KNOCK, B_POD CUDA)', 'SCR-REWEIGHT navtest fan dump $TAG (rank key blended; the dump is not a result), B_POD CUDA'),
]

OUTS = [
    ("fanhead", "code/fan_dump.py", FAN_EDITS, "code/fan_dump_scr.py"),
    ("fanhead", "pod/roll_fan.sh", ROLL_EDITS, "pod/roll_scr.sh"),
    ("attr", "pod/r10_navtest_read_attr.sh", NT_EDITS, "pod/roll_scr_nt.sh"),
]


def derive(srcs: dict) -> dict:
    out, rec = {}, {}
    for which, rel, edits, dst in OUTS:
        data = open(os.path.join(srcs[which], rel), "rb").read()
        text = data.decode("utf-8").replace("\r\n", "\n")
        for name, old, new in edits:
            n = text.count(old)
            if n != 1:
                raise SystemExit(f"[build_scr_scripts] edit {name!r} on {rel}: `old` occurs {n} times (must be exactly 1); the source changed")
            text = text.replace(old, new)
        lines = text.split("\n", 1)
        text = lines[0] + "\n" + HDR.format(src=f"{which}/{rel}") + lines[1]
        out[dst] = text
        rec[dst] = {"source": f"{which}/{rel}", "source_blob": blob(data), "edits": [e[0] for e in edits], "n_edits": len(edits)}
    return out, rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--fanhead", default=DEF_FANHEAD)
    ap.add_argument("--attr", default=DEF_ATTR)
    a = ap.parse_args(argv)
    out, rec = derive({"fanhead": a.fanhead, "attr": a.attr})
    bad = []
    for dst, text in out.items():
        p = os.path.join(KIT, dst)
        if a.write:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        elif not os.path.exists(p) or open(p, encoding="utf-8", newline="").read() != text:
            bad.append(dst)
    sp = os.path.join(KIT, "SOURCES.json")
    doc = json.dumps(rec, indent=1, sort_keys=True) + "\n"
    if a.write:
        with open(sp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(doc)
    elif not os.path.exists(sp) or open(sp, encoding="utf-8", newline="").read() != doc:
        bad.append("SOURCES.json")
    print("ZZBUILD " + ("WROTE" if a.write else ("DRIFT " + ",".join(bad) if bad else "OK")))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
