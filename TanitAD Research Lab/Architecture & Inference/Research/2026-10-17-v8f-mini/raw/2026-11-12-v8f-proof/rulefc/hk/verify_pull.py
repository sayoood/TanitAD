"""verify_pull.py -- card ADD154 amendment 1 section 3: a pulled run folder against box 2's sha256 list.
  python -I -B verify_pull.py LIST LOCAL_RUN_DIR   (LIST lines: <sha256> <path relative to the run folder>)  -> prints VERIFY-OK <n> or VERIFY-FAIL ..., rc 0 / 2"""
import hashlib
import os
import sys


def main(lst, root):
    want = {}
    for ln in open(lst, encoding="utf-8", errors="replace"):
        p = ln.strip().split(" ", 1)
        if len(p) == 2 and len(p[0]) == 64:
            want[p[1].replace("\\", "/")] = p[0].lower()
    have = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            full = os.path.join(dp, f)
            have[os.path.relpath(full, root).replace("\\", "/")] = hashlib.sha256(open(full, "rb").read()).hexdigest()
    bad = [k for k in want if have.get(k) != want[k]]
    extra = [k for k in have if k not in want]
    if want and not bad and not extra:
        print("VERIFY-OK", len(want))
        return 0
    print("VERIFY-FAIL listed %d local %d differing %d extra %d first %s" % (len(want), len(have), len(bad), len(extra), (bad + extra)[:3]))
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
