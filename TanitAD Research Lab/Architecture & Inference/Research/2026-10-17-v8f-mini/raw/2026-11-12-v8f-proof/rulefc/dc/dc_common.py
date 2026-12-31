"""dc_common.py -- card ADD159 (DEBIASCLOSE10K): the reader-pairing control of section 5, shared by the grid141 and the age read.
Every new run's recorded argv must name reader TK16_s{1,0,1} and map QMAP_LR16_s{1,0,1}_q50.json for model seeds 0, 1, 2; every partner run's {0,1,0}."""
import json
import os

NEW_PAIRING = {0: 1, 1: 0, 2: 1}
OLD_PAIRING = {0: 0, 1: 1, 2: 0}


def reader_of(argv):
    """(reader seed, map seed) named by an argv, or (None, None)."""
    r = q = None
    for i, x in enumerate(argv or []):
        if x == "--reader" and i + 1 < len(argv):
            r = argv[i + 1]
        if x == "--qmap" and i + 1 < len(argv):
            q = argv[i + 1]
    rs = qs = None
    if r and r.endswith("/ckpt_last.pt") and "/lr16/TK16_s" in r:
        rs = int(r.split("/lr16/TK16_s")[1].split("/")[0])
    if q and os.path.basename(q).startswith("QMAP_LR16_s") and q.endswith("_q50.json"):
        qs = int(os.path.basename(q)[len("QMAP_LR16_s"):-len("_q50.json")])
    return rs, qs


def check_argvs(argvs, new_arms, part_arms):
    """argvs: {(arm, m): argv}. PASS when every new arm names NEW_PAIRING[m] for reader and map and every partner arm OLD_PAIRING[m]."""
    per, ok = {}, bool(argvs)
    for (arm, m), argv in sorted(argvs.items()):
        want = NEW_PAIRING[m] if arm in new_arms else (OLD_PAIRING[m] if arm in part_arms else None)
        rs, qs = reader_of(argv)
        good = want is not None and rs == want and qs == want
        per["%s_s%d" % (arm, m)] = {"reader_seed": rs, "map_seed": qs, "want": want, "PASS": good}
        ok &= good
    return {"per_run": per, "PASS": bool(ok)}


def c_reader(pull, seeds, new_arms, part_arms, key_of):
    argvs = {}
    for m in seeds:
        for arm in tuple(new_arms) + tuple(part_arms):
            p = os.path.join(pull, key_of(arm, m), "argv.json")
            rec = json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}
            argvs[(arm, m)] = rec.get("argv")
    return check_argvs(argvs, new_arms, part_arms)
