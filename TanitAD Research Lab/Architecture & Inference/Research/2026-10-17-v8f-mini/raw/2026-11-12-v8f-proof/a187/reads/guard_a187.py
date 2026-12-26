#!/usr/bin/env python3
"""guard_a187.py RESULT_A186.json -- the activation rule of PREREG_V8F_PROOF_ADD187 section 0: the card LAUNCHES only if ADD186's assembler names the card ACTCONS-V2EF-THIRD-SEED with candidate dose F (x3 sqrt(3)).
Any other name (or a missing / unreadable file, or a name still PENDING) parks the card. Pure function activation(result) -> (ok, why); exit 0 when active, exit 5 when parked."""
import json, sys
NAME = "ACTCONS-V2EF-THIRD-SEED"


def activation(res):
    if not isinstance(res, dict):
        return False, "RESULT_A186.json is not a JSON object"
    name = res.get("card_name")
    if name != NAME:
        return False, "card name is %r, not %s" % (name, NAME)
    det = res.get("card_name_detail")
    cand = det.get("candidate_dose") if isinstance(det, dict) else None
    if cand != "F":
        return False, "candidate dose is %r, not 'F'" % (cand,)
    return True, "ADD186 names %s with candidate dose F" % NAME


def main(argv):
    if len(argv) != 2:
        print("usage: guard_a187.py RESULT_A186.json")
        return 2
    try:
        res = json.load(open(argv[1], encoding="utf-8"))
    except (OSError, ValueError) as e:
        print("PARKED: cannot read %s: %s" % (argv[1], e))
        return 5
    ok, why = activation(res)
    print(("ACTIVE: " if ok else "PARKED: ") + why)
    return 0 if ok else 5


if __name__ == "__main__":
    sys.exit(main(sys.argv))
