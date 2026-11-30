"""r9_fam1_make_argv.py -- compose the two FAM-1 lateral-lever branch argv docs (FL1, FL2) from E3's D1 argv doc (MM 4a3d05, 2026-11-30; hold_r9_fam1_build).

PREREG: ``TanitAD Research Lab/Architecture & Inference/Research/2026-10-27-perception-redesign/e3/famlever/PREREG_FAM1_LATERAL_LEVER_2026-11-30.md`` s3.
Both arms are the D1 branch (``stack/ops/runs.d/r9e3_K2DC02_d1.argv.json``, composed by ``r9_e3_make_argv.py``: E3's argv + the 4-flag delta) with ONE lever each, and both are
UNLAUNCHABLE until the MM fills the one placeholder each carries -- a generated argv carries ``@@FILL:<NAME>@@`` tokens that no gate or trainer admits.
THE RIG (PREREG s3a, replacing s3's "E3 final"): BOTH arms get ``--wsd-branch-from /home/nvidia/r8ns/r9e3/fl_src/e3_s60500/ckpt.pt --wsd-branch-decay 12780 --steps 73280`` (E3's step-60,500
stable-phase full-state checkpoint, decayed to E3's final step; the gate binds its sha256 through the capture's ``SHA256`` file and refuses while that is absent):

  FL1  ``r9e3_K2DC02_fl1`` (profile ``refcv9-full-fl1``)  = D1 with the share controller REPLACED by a FIXED map weight and the map->trunk stop-gradient ON:
         --out <fl1 run dir>                                     (the 1st of the D1 delta flags, re-pointed)
         --wsd-branch-from <the s3a source> --wsd-branch-decay 12780 --steps 73280
         --map-hires-share-target / -every / -group / --map-hires-w-bounds   DROPPED (the controller would read share 0 and drive the weight to its bound; the trainer refuses the pair)
         --w-map-hires @@FILL:W_MAP_HIRES_AT_60500@@             (the share controller's weight at step 60,500: ``r9_fam1_read_w_map.py`` reads it off E3's metrics.jsonl)
         --r9-map-hires-detach-trunk                             APPENDED
  FL2  ``r9e3_K2DC02_fl2`` (profile ``refcv9-full-fl2``)  = D1 + the trunk L2-SP anchor; the map dose controller is KEPT (the map gradient stays at E3's dose):
         --out <fl2 run dir>, --wsd-branch-from / --wsd-branch-decay / --steps as FL1
         --w-trunk-l2sp @@FILL:L2SP_LAMBDA@@                     (from ``r9_l2sp_calibrate.py``, never from a FAM-1 number)
         --r9-trunk-l2sp-ref <the --init-from path>              (refcv8 EMA-48,852: E3's own warm start; the gate pins its md5 through ``--init-from`` already)

Every other token is D1's, in order (the source D1 doc is checked to be on D1's own 36000 / 6000 schedule before the three rig flags are overwritten). Docs carry ``placeholders`` (the names still to fill) and ``base_sha256`` = sha256 of the D1 doc FILE's bytes.
usage: python r9_fam1_make_argv.py --d1 <r9e3_..._d1.argv.json> --write-fl1 <path> --write-fl2 <path> [--check]   (run from a shell with PYTHONPATH containing stack/scripts)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r9_e3_make_argv as E3  # noqa: E402

SCHEMA = "r9fam1-argv-v1"
FL1_PROFILE, FL2_PROFILE = "refcv9-full-fl1", "refcv9-full-fl2"
PH = "@@FILL:%s@@"
#: THE RIG (PREREG_FAM1 s3a): both arms branch from E3's rolling full-state ckpt.pt at step 60,500 (captured on Thor, sha256 bound by the gate's `SHA256` file), decay 12,780, end at E3's step 73,280.
SRC_CKPT = "/home/nvidia/r8ns/r9e3/fl_src/e3_s60500/ckpt.pt"
SRC_STEP, BRANCH_DECAY, BRANCH_STEPS = 60500, 12780, 73280
PH_W_MAP, PH_LAMBDA = "W_MAP_HIRES_AT_60500", "L2SP_LAMBDA"
SHARE_FLAGS = ("--map-hires-share-target", "--map-hires-share-every", "--map-hires-share-group", "--map-hires-w-bounds")
DETACH, L2SP, REF = "--r9-map-hires-detach-trunk", "--w-trunk-l2sp", "--r9-trunk-l2sp-ref"
_TAG = "[r9-fam1-argv]"


def _die(msg: str):
    raise SystemExit("%s %s" % (_TAG, msg))


def _check_d1(d1_doc: dict) -> tuple:
    if d1_doc.get("schema") != E3.SCHEMA or d1_doc.get("profile") != E3.D1_PROFILE:
        _die("the source is not an r9e3 D1 doc (schema %r, profile %r)" % (d1_doc.get("schema"), d1_doc.get("profile")))
    ps = E3.pairs(d1_doc["argv"])
    for f in (DETACH, L2SP, REF):
        if any(g == f for g, _ in ps):
            _die("the D1 argv already carries %s" % f)
    for f in SHARE_FLAGS + ("--w-map-hires", "--out", "--wsd-branch-from", "--init-from", "--steps", "--wsd-branch-decay"):
        E3._one(ps, f)                                          # exactly once each
    if E3._one(ps, "--steps") != [str(E3.D1_STEPS)] or E3._one(ps, "--wsd-branch-decay") != [str(E3.D1_DECAY)]:
        _die("the D1 argv is not on D1's schedule")
    return ps, d1_doc["arm"]


def compose_fl1(d1_argv: list, out: str) -> list:
    ps = E3.pairs(d1_argv)
    sets = {"--out": [out], "--wsd-branch-from": [SRC_CKPT], "--steps": [str(BRANCH_STEPS)], "--wsd-branch-decay": [str(BRANCH_DECAY)], "--w-map-hires": [PH % PH_W_MAP]}
    res = [(f, sets.get(f, v)) for f, v in ps if f not in SHARE_FLAGS]
    res.append((DETACH, []))
    return E3.E2.flat(res)


def compose_fl2(d1_argv: list, out: str) -> list:
    ps = E3.pairs(d1_argv)
    init = E3._one(ps, "--init-from")[0]
    sets = {"--out": [out], "--wsd-branch-from": [SRC_CKPT], "--steps": [str(BRANCH_STEPS)], "--wsd-branch-decay": [str(BRANCH_DECAY)]}
    res = [(f, sets.get(f, v)) for f, v in ps]
    res += [(L2SP, [PH % PH_LAMBDA]), (REF, [init])]
    return E3.E2.flat(res)


def _doc(d1_rec: dict, d1_bytes: bytes, which: str, out: str) -> dict:
    fl1 = which == "fl1"
    argv = (compose_fl1 if fl1 else compose_fl2)(d1_rec["argv"], out)
    holes = [PH % PH_W_MAP] if fl1 else [PH % PH_LAMBDA]
    rec = {"schema": SCHEMA, "arm": d1_rec["arm"].replace("_d1", "_" + which), "seed": d1_rec.get("seed", 0), "steps": BRANCH_STEPS, "argv": argv,
           "base_sha256": hashlib.sha256(d1_bytes).hexdigest(), "derived_from": d1_rec["arm"], "profile": FL1_PROFILE if fl1 else FL2_PROFILE,
           "placeholders": holes}
    for k in ("e2_source", "lever") + E3.W_COST_KEYS:
        if k in d1_rec:
            rec[k] = copy.deepcopy(d1_rec[k])
    if fl1:
        rec["set_lines"] = [
            "--out %s  <- the FL1 run directory" % out,
            "--wsd-branch-from %s --wsd-branch-decay %d --steps %d  <- the rig (PREREG s3a): E3's step-%d stable-phase ckpt.pt, decayed to E3's final step" % (SRC_CKPT, BRANCH_DECAY, BRANCH_STEPS, SRC_STEP),
            "--map-hires-share-target/-every/-group and --map-hires-w-bounds  <- DROPPED: the stop-gradient holds the trunk share at exactly 0, so the controller would drive the weight to its bound",
            "--w-map-hires %s  <- a FIXED weight: the share controller's weight at step %d (read by r9_fam1_read_w_map.py off E3's metrics.jsonl; never from a FAM-1 number)" % (PH % PH_W_MAP, SRC_STEP),
            "--r9-map-hires-detach-trunk  <- FL1: the map loss gives the trunk EXACTLY zero gradient (the map head keeps training)"]
        rec["what"] = ("FL1 (FAM-1 lateral lever, PREREG_FAM1_LATERAL_LEVER s3) = %s with the share controller replaced by a fixed --w-map-hires and --r9-map-hires-detach-trunk. "
                       "UNLAUNCHABLE until the placeholders are filled: %s." % (d1_rec["arm"], ", ".join(holes)))
    else:
        rec["set_lines"] = [
            "--out %s  <- the FL2 run directory" % out,
            "--wsd-branch-from %s --wsd-branch-decay %d --steps %d  <- the rig (PREREG s3a): E3's step-%d stable-phase ckpt.pt, decayed to E3's final step" % (SRC_CKPT, BRANCH_DECAY, BRANCH_STEPS, SRC_STEP),
            "--w-trunk-l2sp %s  <- FL2: lambda from stack/scripts/r9_l2sp_calibrate.py (the anchor's 0.02 share of the core.encoder gradient at the branch start), NEVER from a FAM-1 number" % (PH % PH_LAMBDA),
            "--r9-trunk-l2sp-ref %s  <- FL2: theta_0 = the refcv8 EMA-48,852 weights (E3's own warm start, = --init-from)" % E3.flag_value(argv, REF)]
        rec["what"] = ("FL2 (FAM-1 lateral lever, PREREG_FAM1_LATERAL_LEVER s3) = %s + a trunk L2-SP anchor to the refcv8 EMA-48,852 trunk; the map dose controller is kept. "
                       "UNLAUNCHABLE until the placeholders are filled: %s." % (d1_rec["arm"], ", ".join(holes)))
    return rec


def build(d1_rec: dict, d1_bytes: bytes, fl1_out: str | None = None, fl2_out: str | None = None) -> tuple:
    """(FL1 doc, FL2 doc). Pure."""
    _, _arm = _check_d1(d1_rec)
    d1_out = E3.flag_value(d1_rec["argv"], "--out")
    base = d1_out[:-3] if d1_out.endswith("-d1") else _die("the D1 --out %s does not end in -d1" % d1_out)
    o1 = E3._run_dir(fl1_out or base + "-fl1", "--fl1-out")
    o2 = E3._run_dir(fl2_out or base + "-fl2", "--fl2-out")
    if len({o1, o2, d1_out}) != 3:
        _die("the FL1 / FL2 / D1 run directories must differ")
    return _doc(d1_rec, d1_bytes, "fl1", o1), _doc(d1_rec, d1_bytes, "fl2", o2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compose the FAM-1 FL1 / FL2 branch argv docs from the D1 argv doc.")
    ap.add_argument("--d1", required=True)
    ap.add_argument("--write-fl1")
    ap.add_argument("--write-fl2")
    ap.add_argument("--fl1-out")
    ap.add_argument("--fl2-out")
    ap.add_argument("--check", action="store_true", help="regenerate and require the written files BYTE-EQUAL; write nothing")
    a = ap.parse_args(argv)
    if not (a.write_fl1 or a.write_fl2):
        ap.error("--write-fl1 and/or --write-fl2 is required")
    d1_bytes = Path(a.d1).read_bytes()
    fl1, fl2 = build(json.loads(d1_bytes.decode("utf-8")), d1_bytes, a.fl1_out, a.fl2_out)
    for tag, p, rec in (("FL1", a.write_fl1, fl1), ("FL2", a.write_fl2, fl2)):
        if not p:
            continue
        if Path(p).resolve() == Path(a.d1).resolve():
            _die("%s is the D1 source: refusing to write over it" % p)
        got = E3.dump(rec).encode("utf-8")
        if a.check:
            have = Path(p).read_bytes() if Path(p).is_file() else None
            if have != got:
                _die("%s doc %s does NOT regenerate byte-equal" % (tag, p))
            print("%s regenerates BYTE-EQUAL (%d bytes, sha256 %s)" % (tag, len(got), hashlib.sha256(got).hexdigest()))
        else:
            E3.write(p, rec)
            print("wrote %s (%s, %d bytes, sha256 %s)" % (p, tag, len(got), hashlib.sha256(got).hexdigest()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
