"""fl_argv_guard.py <filled-argv.json> <fl1|fl2> [capture|d1rig] -- the FAM-1 FL kit's ONE argv guard (stdlib only; run with `python -I`).

Used by prep_flrec.sh / fl_restart.sh (dev box: `git show <tip>:<path> | python -I fl_argv_guard.py - fl1`) and, shipped beside the queue, by r9_recqueue_fl.sh on Thor.
Exit 0 = the LANDED FILLED doc is the FL arm the kit launches; exit 1 = a reason per line on stdout. Never reads anything but its argument.

What "the FL arm" is (PREREG_FAM1 s3a; stack/scripts/r9_fam1_make_argv.py; launch_gate PROFILES refcv9-full-fl1 / -fl2):
  * `placeholders == []`, no `@@FILL` anywhere (the gate refuses them too: FILL-PLACEHOLDER), `filled` carries the one value the fill wrote;
  * the rig: --wsd-branch-from = the captured source, --steps 73280 (capture) or 36000 (d1rig fallback), --wsd-branch-decay 12780 / 6000, no --save-at, one --out = .../r9e3/runs/r9e3-K2DC02-<fl>;
  * the lever, and ONLY its lever: FL1 = --r9-map-hires-detach-trunk + a FIXED finite --w-map-hires > 0 and NONE of the four share-controller flags;
    FL2 = --w-trunk-l2sp (finite > 0) + --r9-trunk-l2sp-ref, the share controller KEPT (--map-hires-share-target present), no detach flag;
  * --r9-map-banded exactly once (the records kind), --seed 0.
`d1rig` is the PREREG s3a fallback mode (capture MISSED): the rig is D1's, 30,000 -> 36,000, from E3's ckpt_full_30000.pt. launch_gate's FL profiles hard-code the capture rig (src_step 60500), so that mode
also needs a gate-profile change and a re-derived filled doc: this guard only states what the doc must be, it does not make the gate admit it.
"""
import json
import math
import sys

SRC = {"capture": ("/home/nvidia/r8ns/r9e3/fl_src/e3_s60500/ckpt.pt", "73280", "12780"),
       "d1rig": ("/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02/ckpt_full_30000.pt", "36000", "6000")}
SHARE = ("--map-hires-share-target", "--map-hires-share-every", "--map-hires-share-group", "--map-hires-w-bounds")
DETACH, L2SP, REF = "--r9-map-hires-detach-trunk", "--w-trunk-l2sp", "--r9-trunk-l2sp-ref"
FILLNAME = {"fl1": "W_MAP_HIRES_AT_60500", "fl2": "L2SP_LAMBDA"}


def _one(a, k):
    return a.count(k) == 1


def _val(a, k):
    return a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else None


def _pos_finite(s):
    try:
        x = float(s)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and x > 0


def reasons(doc, fl, mode="capture"):
    r = []
    if fl not in ("fl1", "fl2") or mode not in SRC:
        return ["usage: fl1|fl2 [capture|d1rig]"]
    if not isinstance(doc, dict) or not isinstance(doc.get("argv"), list):
        return ["not an argv doc (no argv list)"]
    a = doc["argv"]
    ckpt, steps, decay = SRC[mode]
    if doc.get("placeholders") != []:
        r.append("placeholders is %r, not [] (the template, not the filled doc)" % (doc.get("placeholders"),))
    if "@@FILL" in json.dumps(doc):
        r.append("an @@FILL placeholder is still in the doc")
    if FILLNAME[fl] not in (doc.get("filled") or {}):
        r.append("filled has no %s entry" % FILLNAME[fl])
    if doc.get("profile") != "refcv9-full-" + fl:
        r.append("profile is %r, not refcv9-full-%s" % (doc.get("profile"), fl))
    for k, want in (("--wsd-branch-from", ckpt), ("--steps", steps), ("--wsd-branch-decay", decay), ("--seed", "0")):
        if not _one(a, k) or _val(a, k) != want:
            r.append("%s is %r (count %d), not %r" % (k, _val(a, k), a.count(k), want))
    if "--save-at" in a:
        r.append("--save-at is present (a branch arm saves on the trainer's cadence only)")
    if not _one(a, "--out") or not (_val(a, "--out") or "").endswith("/r9e3/runs/r9e3-K2DC02-" + fl):
        r.append("--out is %r, not .../r9e3/runs/r9e3-K2DC02-%s" % (_val(a, "--out"), fl))
    if not _one(a, "--r9-map-banded"):
        r.append("--r9-map-banded count is %d, not 1 (the records kind)" % a.count("--r9-map-banded"))
    if fl == "fl1":
        if not _one(a, DETACH):
            r.append("%s count is %d, not 1" % (DETACH, a.count(DETACH)))
        if not _one(a, "--w-map-hires") or not _pos_finite(_val(a, "--w-map-hires")):
            r.append("--w-map-hires is %r: FL1 needs one finite value > 0 (E3's controller weight at step 60,500)" % (_val(a, "--w-map-hires"),))
        for f in SHARE + (L2SP, REF):
            if f in a:
                r.append("%s is present in FL1 (the share controller is replaced by the fixed weight; no FL2 flag)" % f)
    else:
        if not _one(a, L2SP) or not _pos_finite(_val(a, L2SP)):
            r.append("%s is %r: FL2 needs one finite lambda > 0" % (L2SP, _val(a, L2SP)))
        if not _one(a, REF):
            r.append("%s count is %d, not 1" % (REF, a.count(REF)))
        if "--map-hires-share-target" not in a:
            r.append("--map-hires-share-target is absent (FL2 keeps E3's dose controller)")
        if DETACH in a:
            r.append("%s is present in FL2 (FL1's lever)" % DETACH)
    return r


def main(argv):
    if len(argv) < 3:
        print("usage: fl_argv_guard.py <argv.json|-> <fl1|fl2> [capture|d1rig]")
        return 2
    src = sys.stdin.read() if argv[1] == "-" else open(argv[1], encoding="utf-8").read()
    try:
        doc = json.loads(src)
    except ValueError as e:
        print("not JSON: %s" % e)
        return 1
    rs = reasons(doc, argv[2], argv[3] if len(argv) > 3 else "capture")
    for x in rs:
        print(x)
    return 1 if rs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
