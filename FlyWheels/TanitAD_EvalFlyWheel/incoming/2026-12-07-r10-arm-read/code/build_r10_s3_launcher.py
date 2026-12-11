#!/usr/bin/env python3
"""build_r10_s3_launcher -- derives ``pod/r10_s3_navtest_read.sh`` (the S3 navtest launcher that exports the TGP, WP15 R10S3-TGPSEAM) from the S2 launcher ``pod/r10_navtest_read.sh`` by NAMED, COUNTED text
substitutions.  ``r10_navtest_read.sh`` itself is NOT edited (the R10-SCR attribution kit derives from it by counted edits, and the S2 reads run its bytes).

    python build_r10_s3_launcher.py --kit <the r10-arm-read kit> [--check]

--check compares the file on disk with a rebuild (prints DIFFERS and exits 1).  Every edit states how many occurrences it expects; a different count aborts.
"""
import argparse
import os
import sys

SRC, OUT = "pod/r10_navtest_read.sh", "pod/r10_s3_navtest_read.sh"
CHECK_BLOCK = '''# WP15 R10S3-TGPSEAM artifact assertion: both seams carry tgp_xy / tgp_valid (n = the expected token count). Assert on the artifact, never on the wrapper's rc.
$PY $(dirname "$0")/r10_s3_tgpseam.py --check $OUT/bridge_navtest $NEXP > $OUT/tgp_export_check.log 2>&1 || { echo ZZREFUSE_tgp_export; exit 18; }
date -Is > $OUT/navtest_done.txt; echo ZZNAVTESTDONE_$TAG'''
EDITS = [
    ('case "$KNOCK" in none|on|off) ;; *) echo ZZREFUSE_knock_arg; exit 9;; esac', 'case "$KNOCK" in none) ;; *) echo ZZREFUSE_knock_arg; exit 9;; esac', 1,
     "S1 an S3 read has no knockout arm (X3 is A1's); the TGP wrapper replaces r8ns_bridge_wrap.py's call, not gate_knockout.py's"),
    ('$PY $T/r8ns_bridge_wrap.py $P/code --', '$PY $(dirname "$0")/r10_s3_tgpseam.py $T/r8ns_bridge_wrap.py $P/code --', 1,
     "S2 the roll runs through the TGP wrapper (which runs r8ns_bridge_wrap.py unchanged, in the same process, on the patched run_bridge8)"),
    ("date -Is > $OUT/navtest_done.txt; echo ZZNAVTESTDONE_$TAG", CHECK_BLOCK, 1, "S3 the artifact assertion before the done marker"),
]


def build(kit):
    t = open(os.path.join(kit, SRC), "rb").read().decode("utf-8").replace("\r\n", "\n")
    for old, new, n, why in EDITS:
        got = t.count(old)
        if got != n:
            raise SystemExit(f"{SRC}: expected {n} x {old!r}, found {got} ({why})")
        t = t.replace(old, new)
    head = "# DERIVED FOR THE R10 S3 ARM READS by code/build_r10_s3_launcher.py from this kit's pod/r10_navtest_read.sh (named edits only; see EDITS there). Do not hand-edit. S3 only: exports tgp_xy / tgp_valid.\n"
    assert t.startswith("#!/bin/bash\n")
    return t.replace("#!/bin/bash\n", "#!/bin/bash\n" + head, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    t = build(a.kit).encode("utf-8")
    p = os.path.join(a.kit, OUT)
    if a.check:
        if not os.path.exists(p) or open(p, "rb").read() != t:
            print("DIFFERS", OUT)
            return 1
        return 0
    open(p, "wb").write(t)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
