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
import math
import re
import struct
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


#: ---- FILL MODE (hold_r9_fam1_fill) ----------------------------------------------------------------------------------------------------------------------------------------------
#: The templates above are NEVER edited: a fill REGENERATES the template, requires it byte-equal to the committed file (the ``--check`` rule), replaces each ``@@FILL:<name>@@`` token by the
#: MEASURED literal and writes a SEPARATE ``*_filled.argv.json`` (``placeholders: []`` + ``filled: {name: {value, record_path, record_sha256, rule}}``). Every refusal is a SystemExit.
FILLED_SUFFIX = "_filled.argv.json"
_NUM_RE = re.compile(r"^[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?$")
_F32_REL = 2.0 ** -23                                      # one float32 ulp, relative: the model holds a float32 tensor, the reader's log a python float


class _Lit(float):
    """A float that remembers the text it was written as (``json.loads(parse_float=_Lit)``): the literal is the one in the record, never a re-print of it."""
    text = ""

    def __new__(cls, s):
        o = float.__new__(cls, s)
        o.text = s
        return o


def _load_record(path: str, what: str) -> tuple:
    """(object, sha256 of the FILE bytes, text). A record file may carry the tool's human line after the JSON line (the reader prints both): the first line that is a JSON object wins."""
    p = Path(path)
    if not p.is_file():
        _die("%s %s is not a file" % (what, path))
    raw = p.read_bytes()
    txt = raw.decode("utf-8", errors="replace")
    for cand in [txt] + [ln for ln in txt.splitlines() if ln.lstrip().startswith("{")]:
        try:
            obj = json.loads(cand, parse_float=_Lit)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj, hashlib.sha256(raw).hexdigest(), txt
    _die("%s %s is not a JSON object" % (what, path))


def _literal(x, what: str) -> tuple:
    """(text, value): the number as written, finite and strictly positive, in plain decimal / exponent form (it becomes one argv token)."""
    if isinstance(x, bool):
        _die("%s is a bool, not a number" % what)
    if isinstance(x, _Lit):
        text = x.text
    elif isinstance(x, float):
        text = repr(x)                                     # a record that did not come through _load_record (tests): the shortest round-trip text
    elif isinstance(x, int):
        text = str(x)
    elif isinstance(x, str):
        text = x.strip()
    else:
        _die("%s is %r, not a number (a missing or null field)" % (what, x))
    if not _NUM_RE.match(text):
        _die("%s %r is not a plain decimal literal" % (what, text))
    v = float(text)
    if not math.isfinite(v) or v <= 0.0:
        _die("%s %r is non-finite or not strictly positive" % (what, text))
    return text, v


def _f32(x: float) -> float:
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except (OverflowError, struct.error):
        return float("inf")


def _same_f32(a: float, b: float) -> bool:
    """Equal up to float32 rounding: identical after a float32 round trip, or within one float32 ulp relative."""
    if _f32(a) == _f32(b):
        return True
    return abs(a - b) <= _F32_REL * max(abs(a), abs(b))


def read_w_map_record(rec: dict) -> tuple:
    """The ``r9_fam1_read_w_map.py --at 60500 --json`` record -> (literal text, value). Refuses an unreached log, another step, no firing row or a bad value."""
    if rec.get("at") != SRC_STEP or isinstance(rec.get("at"), bool):
        _die("W-MAP-RECORD: at = %r, not %d" % (rec.get("at"), SRC_STEP))                      # FILL-REFUSE-1
    if rec.get("reached") is not True:
        _die("W-MAP-RECORD: reached = %r: the log has not reached step %d, so this is NOT the source reading" % (rec.get("reached"), SRC_STEP))     # FILL-REFUSE-2
    ls, fs = rec.get("last_step"), rec.get("fire_step")
    if not (isinstance(ls, int) and not isinstance(ls, bool) and ls >= SRC_STEP):
        _die("W-MAP-RECORD: last_step %r < %d (inconsistent with reached = true)" % (ls, SRC_STEP))
    if not (isinstance(fs, int) and not isinstance(fs, bool) and 0 <= fs <= SRC_STEP):
        _die("W-MAP-RECORD: fire_step %r is not a firing step <= %d" % (fs, SRC_STEP))
    return _literal(rec.get("w_eff"), "W-MAP-RECORD w_eff")                                      # FILL-REFUSE-3 (non-finite / non-positive / null)


def check_fl2_records(cal: dict, prov: dict, wmap: dict, ckpt_sha_arg: str | None = None, template_sha256: str | None = None, *, _mutation_skip_wmap_check: bool = False) -> tuple:
    """The FL2 records -> (lambda text, lambda value, ckpt sha256). Refuses every inconsistency between the calibration, the provider sidecar and the reader record.
    ``_mutation_skip_wmap_check`` is the mutation arm of the test (the cross-instrument check off): it is never reachable from the CLI."""
    if cal.get("schema") != "r9-l2sp-calibration-v1":
        _die("L2SP-RECORD: schema %r is not r9-l2sp-calibration-v1" % (cal.get("schema"),))
    text, val = _literal(cal.get("literal_text"), "L2SP-RECORD literal_text")                   # FILL-REFUSE-4
    lit = cal.get("literal")
    if isinstance(lit, bool) or not isinstance(lit, (int, float)) or not math.isclose(float(lit), val, rel_tol=1e-6):
        _die("L2SP-RECORD: literal %r and literal_text %r disagree" % (lit, text))
    # 1. the calibration's model ckpt is the provider's ckpt, by sha256
    rec_sha = cal.get("model_ckpt_sha256")
    if rec_sha is not None and ckpt_sha_arg is not None and rec_sha != ckpt_sha_arg:
        _die("L2SP-RECORD: model_ckpt_sha256 %s != --model-ckpt-sha256 %s" % (rec_sha, ckpt_sha_arg))
    cal_sha = rec_sha if rec_sha is not None else ckpt_sha_arg
    if cal_sha is None:
        mc = cal.get("model_ckpt")
        if not isinstance(mc, str) or not Path(mc).is_file():
            _die("L2SP-RECORD: the calibration's model_ckpt %r cannot be read here and no model_ckpt_sha256 / --model-ckpt-sha256 was given: its identity is unproven" % (mc,))
        h = hashlib.sha256()
        with open(mc, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 22), b""):
                h.update(blk)
        cal_sha = h.hexdigest()
    p_sha = prov.get("ckpt_sha256")
    if not isinstance(p_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", p_sha) or not isinstance(cal_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", cal_sha):
        _die("PROVIDER-RECORD: ckpt_sha256 %r / the calibration's sha256 %r is not a sha256" % (p_sha, cal_sha))
    if cal_sha != p_sha:
        _die("CKPT-SHA: the calibration's model ckpt sha256 %s != the provider's ckpt_sha256 %s (two different checkpoints)" % (cal_sha, p_sha))        # FILL-REFUSE-5
    # 2. the provider ran with the anchor ABSENT, at the branch source step
    if prov.get("anchor_absent") is not True:
        _die("PROVIDER-RECORD: anchor_absent = %r: the gradient may carry the L2-SP term itself" % (prov.get("anchor_absent"),))                       # FILL-REFUSE-6
    if prov.get("model_equals_source") is False:
        _die("PROVIDER-RECORD: model_equals_source is false")
    inf = prov.get("in_force")
    if not isinstance(inf, dict) or inf.get("step") != SRC_STEP or isinstance(inf.get("step"), bool):
        _die("PROVIDER-RECORD: in_force.step = %r, not %d" % (None if not isinstance(inf, dict) else inf.get("step"), SRC_STEP))                         # FILL-REFUSE-7
    if template_sha256 is not None:
        if prov.get("argv_sha256") != template_sha256:
            _die("PROVIDER-RECORD: argv_sha256 %r != the FL2 template's sha256 %s (the provider ran a different doc)" % (prov.get("argv_sha256"), template_sha256))
    # 3. the cross-instrument check (L2SP_PROVIDER_NOTE step 3): the restored in-force map weight against E3's log
    _wtext, wval = read_w_map_record(wmap)
    pw = inf.get("w_map_hires")
    if isinstance(pw, bool) or not isinstance(pw, (int, float)) or not math.isfinite(float(pw)) or float(pw) <= 0.0:
        _die("PROVIDER-RECORD: in_force.w_map_hires = %r is not a finite positive weight" % (pw,))
    if not _mutation_skip_wmap_check and not _same_f32(float(pw), wval):
        _die("W-MAP-CROSS-CHECK: the provider's restored in_force.w_map_hires %r != the reader's w_eff %r beyond float32 rounding: two independent reads of the controller's weight at step %d disagree"
             % (float(pw), wval, SRC_STEP))                                                                                                              # FILL-REFUSE-8
    return text, val, cal_sha


def _subst(obj, token: str, text: str):
    if isinstance(obj, str):
        return obj.replace(token, text)
    if isinstance(obj, list):
        return [_subst(x, token, text) for x in obj]
    if isinstance(obj, dict):
        return {k: _subst(v, token, text) for k, v in obj.items()}
    return obj


def fill_doc(tpl: dict, name: str, text: str, entry: dict) -> dict:
    """The regenerated template with ``@@FILL:<name>@@`` replaced by ``text`` everywhere, ``placeholders: []`` and ``filled``. Refuses if any placeholder is left."""
    token = PH % name
    if tpl.get("placeholders") != [token]:
        _die("the template's placeholders %r are not exactly [%r]" % (tpl.get("placeholders"), token))
    doc = _subst(tpl, token, text)
    doc["placeholders"] = []
    doc["filled"] = {name: entry}
    if "@@FILL" in json.dumps(doc):
        _die("the filled doc still carries a placeholder")
    return doc


def _template_checked(d1_rec: dict, d1_bytes: bytes, which: str, tpath: Path, fl1_out, fl2_out) -> dict:
    """The regenerated template, required BYTE-EQUAL to the committed file (the ``--check`` rule)."""
    fl1, fl2 = build(d1_rec, d1_bytes, fl1_out, fl2_out)
    rec = fl1 if which == "fl1" else fl2
    got = E3.dump(rec).encode("utf-8")
    have = tpath.read_bytes() if tpath.is_file() else None
    if have != got:
        _die("%s template %s does NOT regenerate byte-equal (--check fails): refusing to fill it" % (which.upper(), tpath))                                # FILL-REFUSE-9
    return rec


def _write_filled(doc: dict, out: Path, forbidden: list) -> None:
    if out.resolve() in {Path(x).resolve() for x in forbidden}:
        _die("%s is a template / source / record: refusing to write over it" % out)
    if not out.name.endswith(FILLED_SUFFIX):
        _die("the filled doc's name must end in %s (got %s): the templates keep their own names" % (FILLED_SUFFIX, out.name))
    E3.write(str(out), doc)
    b = out.read_bytes()
    print("wrote %s (%d bytes, sha256 %s)" % (out, len(b), hashlib.sha256(b).hexdigest()))


def _main_fill(a) -> int:
    runs = Path(__file__).resolve().parents[1] / "ops" / "runs.d"
    d1_bytes = Path(a.d1).read_bytes()
    d1_rec = json.loads(d1_bytes.decode("utf-8"))
    if a.fill_fl1 and not a.w_map_record or a.fill_fl2 and not (a.l2sp_record and a.provider_record and a.w_map_record):
        _die("--fill-fl1 needs --w-map-record; --fill-fl2 needs --l2sp-record, --provider-record and --w-map-record (the cross-instrument check)")
    wmap, wsha, _ = _load_record(a.w_map_record, "--w-map-record")
    if a.fill_fl1:
        tp = Path(a.fl1_template) if a.fl1_template else runs / "r9e3_K2DC02_fl1.argv.json"
        tpl = _template_checked(d1_rec, d1_bytes, "fl1", tp, a.fl1_out, a.fl2_out)
        text, _val = read_w_map_record(wmap)
        entry = {"value": text, "record_path": str(a.w_map_record), "record_sha256": wsha,
                 "rule": "r9_fam1_read_w_map.py --at %d --json: the controller's dc_w_eff in force at step %d, as written in the record (PREREG_FAM1 s3a)" % (SRC_STEP, SRC_STEP)}
        doc = fill_doc(tpl, PH_W_MAP, text, entry)
        out = Path(a.write_fl1_filled) if a.write_fl1_filled else tp.with_name(tp.name[:-len(".argv.json")] + FILLED_SUFFIX)
        _write_filled(doc, out, [tp, a.d1, a.w_map_record])
    if a.fill_fl2:
        tp = Path(a.fl2_template) if a.fl2_template else runs / "r9e3_K2DC02_fl2.argv.json"
        tpl = _template_checked(d1_rec, d1_bytes, "fl2", tp, a.fl1_out, a.fl2_out)
        cal, csha, _ = _load_record(a.l2sp_record, "--l2sp-record")
        prov, psha, _ = _load_record(a.provider_record, "--provider-record")
        tsha = hashlib.sha256(tp.read_bytes()).hexdigest()
        text, _val, ck = check_fl2_records(cal, prov, wmap, a.model_ckpt_sha256, tsha)
        entry = {"value": text, "record_path": str(a.l2sp_record), "record_sha256": csha,
                 "rule": "r9_l2sp_calibrate.py literal_text (anchor share 0.02 of the core.encoder gradient at the branch start), gradient from r9_l2sp_grad_provider.py (anchor absent, step %d, ckpt sha256 %s), "
                         "restored w_map_hires cross-checked against r9_fam1_read_w_map.py to float32" % (SRC_STEP, ck),
                 "provider_record_path": str(a.provider_record), "provider_record_sha256": psha, "w_map_record_path": str(a.w_map_record), "w_map_record_sha256": wsha, "ckpt_sha256": ck}
        doc = fill_doc(tpl, PH_LAMBDA, text, entry)
        out = Path(a.write_fl2_filled) if a.write_fl2_filled else tp.with_name(tp.name[:-len(".argv.json")] + FILLED_SUFFIX)
        _write_filled(doc, out, [tp, a.d1, a.l2sp_record, a.provider_record, a.w_map_record])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compose the FAM-1 FL1 / FL2 branch argv docs from the D1 argv doc.")
    ap.add_argument("--d1", required=True)
    ap.add_argument("--write-fl1")
    ap.add_argument("--write-fl2")
    ap.add_argument("--fl1-out")
    ap.add_argument("--fl2-out")
    ap.add_argument("--check", action="store_true", help="regenerate and require the written files BYTE-EQUAL; write nothing")
    ap.add_argument("--fill-fl1", action="store_true", help="FILL mode: write <fl1 template>_filled from --w-map-record (the templates and --check are untouched)")
    ap.add_argument("--fill-fl2", action="store_true", help="FILL mode: write <fl2 template>_filled from --l2sp-record + --provider-record")
    ap.add_argument("--w-map-record", help="r9_fam1_read_w_map.py <metrics.jsonl> --at 60500 --json output (exit 0)")
    ap.add_argument("--l2sp-record", help="r9_l2sp_calibrate.py --out cal.json")
    ap.add_argument("--provider-record", help="r9_l2sp_grad_provider.py sidecar (grads.pt.json)")
    ap.add_argument("--model-ckpt-sha256", help="sha256 of the calibration's --model-ckpt when this host cannot read it (Thor's SHA256 file); the record's own model_ckpt_sha256 wins and must agree")
    ap.add_argument("--fl1-template", help="the FL1 template doc (default: stack/ops/runs.d/r9e3_K2DC02_fl1.argv.json beside this script)")
    ap.add_argument("--fl2-template", help="the FL2 template doc (default: ..._fl2.argv.json)")
    ap.add_argument("--write-fl1-filled", help="default: <fl1 template>'s name with _filled before .argv.json")
    ap.add_argument("--write-fl2-filled", help="default likewise")
    a = ap.parse_args(argv)
    if a.fill_fl1 or a.fill_fl2:
        return _main_fill(a)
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
