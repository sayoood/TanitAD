#!/usr/bin/env python3
"""Start-gate check (c): the VAGT build files in the export are content-identical to the landed source (vagt/build).
usage: python check_c.py <build_dir> <export_vagt_dir>
REQUIRED files must exist in the export and match byte for byte (CRLF-only differences are a WARNING, reported, not a pass of a changed file: the line-ending-normalised hashes
must still be equal).  Any OTHER top-level build/*.py or tests/*.py that the export carries must match too; ones the export lacks are listed as NOT LANDED (info).
rc 0 + ZZVAGT_C_OK, rc 1 + ZZVAGT_C_FAIL <reasons>."""
import hashlib
import os
import sys

REQUIRED = ("vagt_gate.py", "vagt_train.py", "agent_head.py", "vagt_labels.py", "vagt_paths.py", "tests/test_agent_head.py")
SKIP = ("diag_t0set.py", "make_smoke_fixture.py")


def sha(p, norm=False):
    b = open(p, "rb").read()
    if norm:
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def main():
    build, exp = sys.argv[1], sys.argv[2]
    cands = [f for f in sorted(os.listdir(build)) if f.endswith(".py") and f not in SKIP]
    tdir = os.path.join(build, "tests")
    if os.path.isdir(tdir):
        cands += ["tests/" + f for f in sorted(os.listdir(tdir)) if f.endswith(".py")]
    bad, warn, ok, notlanded = [], [], 0, []
    for f in sorted(set(cands) | set(REQUIRED)):
        a, b = os.path.join(build, f), os.path.join(exp, f)
        if not os.path.isfile(a):
            bad.append("%s: required but absent from the landed source %s" % (f, build))
        elif not os.path.isfile(b):
            (bad if f in REQUIRED else notlanded).append(f if f not in REQUIRED else "%s: REQUIRED file absent from the export %s" % (f, exp))
        elif sha(a) == sha(b):
            ok += 1
        elif sha(a, True) == sha(b, True):
            ok += 1
            warn.append("%s: differs only in line endings" % f)
        else:
            bad.append("%s: content differs (build %s.. export %s..)" % (f, sha(a)[:12], sha(b)[:12]))
    for w in warn:
        print("WARN", w)
    if notlanded:
        print("INFO not landed (not required): " + ", ".join(notlanded))
    if bad:
        print("ZZVAGT_C_FAIL " + " | ".join(bad))
        return 1
    print("ZZVAGT_C_OK %d files identical (%d line-ending warnings)" % (ok, len(warn)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
