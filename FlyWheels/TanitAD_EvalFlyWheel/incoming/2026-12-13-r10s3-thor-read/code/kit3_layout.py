#!/usr/bin/env python3
"""kit3_layout -- assembles the Thor kit directory (/home/nvidia/r8ns/nt/thor_kit3/) from the repo-shaped export: byte copies of landed files (UNCHANGED, blob ids recorded) + this kit's own files.

    python -I kit3_layout.py --inc <.../incoming> --out <dir> [--trees <dir with r10s3<h|f>_<c12>.tar.gz(.sha256) and r10s3<h|f>_<c12>_tree_blobs.tsv>]

Prints one line per file: <git blob id> <dest> <source>; `ZZKIT3 files=<n>`.  Copies are binary (no CR/LF conversion). Tests call assemble() into a temp dir.
NOT shipped by this script (the MM places them): s3/PREREG_R10S3.md + .sha256.txt (the SEALED card), xtac/PREREG_XTAC_AMENDMENT4.md + .sha256.txt (the sealed S3 mode with its Thor text),
and the filled s3_pins.env. An empty pin or a missing sealed text is a refusal, so the kit cannot run on a draft.
"""
import argparse
import hashlib
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OWN = os.path.abspath(os.path.join(HERE, ".."))
T1 = "2026-12-13-thor-navtest-read/thor"
XT = "2026-12-11-xtac"
FH = "2026-12-02-nt-a1-navtest-read"
R10 = "2026-12-07-r10-arm-read"
# (dest in kit3, source relative to incoming, "unchanged" | "own")
LAYOUT = [
    ("thor_common.sh", T1 + "/thor_common.sh", "unchanged"),
    ("thor_queue.sh", T1 + "/thor_queue.sh", "unchanged"),
    ("thor_navtest_read.sh", T1 + "/thor_navtest_read.sh", "unchanged"),          # EQ-A1XC rolls A1X-C (no L8 head): the plain launcher
    ("x2x3/x2x3_env.sh", T1 + "/x2x3/x2x3_env.sh", "unchanged"),
    ("r10_reach.py", T1 + "/r10_reach.py", "unchanged"),
    ("eq_a1xc.py", T1 + "/eq_a1xc.py", "unchanged"),
    ("r10_s3_tgpseam.py", R10 + "/code/r10_s3_tgpseam.py", "unchanged"),
    ("x2x3/x3_identity_check.py", FH + "/code/x3_identity_check.py", "unchanged"),
    ("xtac/PREREG_XTAC.md", XT + "/PREREG_XTAC.md", "unchanged"),
    ("xtac/PREREG_XTAC.sha256.txt", XT + "/PREREG_XTAC.sha256.txt", "unchanged"),
    ("xtac/code/tac_probe.py", XT + "/code/tac_probe.py", "unchanged"),
    ("xtac/code/build_xtac_gt.py", XT + "/code/build_xtac_gt.py", "unchanged"),
    ("xtac/code/xtac_read.py", XT + "/code/xtac_read.py", "unchanged"),
    # xtac_read.py:32-33 loads INC/2026-12-02-nt-a1-navtest-read/code/x2_read.py (INC = dirname(dirname(its own dir)) = the kit root), and x2_read.py imports its sibling nt_decide_rules.py (D-S3-KITX2READ-1)
    (FH + "/code/x2_read.py", FH + "/code/x2_read.py", "unchanged"),
    (FH + "/code/nt_decide_rules.py", FH + "/code/nt_decide_rules.py", "unchanged"),
    ("xtac/navsim_bars8.py", "2026-10-19-refcv8-navsim/code/navsim_bars8.py", "unchanged"),
    ("xtac/paired_families_navsim.py", "2026-10-21-refcv8-wiseft/families/code/paired_families_navsim.py", "unchanged"),
    ("thor_env.sh", "thor/thor_env.sh", "own"),
    ("s3_pins.env", "thor/s3_pins.env", "own"),
    ("thor_s3_lib.sh", "thor/thor_s3_lib.sh", "own"),
    ("thor_prep3.sh", "thor/thor_prep3.sh", "own"),
    ("thor_s3_navtest_read.sh", "thor/thor_s3_navtest_read.sh", "own"),
    ("thor_s3_nt.sh", "thor/thor_s3_nt.sh", "own"),
    ("thor_s3_eq.sh", "thor/thor_s3_eq.sh", "own"),
    ("thor_s3_eqhf.sh", "thor/thor_s3_eqhf.sh", "own"),
    ("thor_s3_sample.sh", "thor/thor_s3_sample.sh", "own"),
    ("thor_s3_roll_sample.sh", "thor/thor_s3_roll_sample.sh", "own"),
    ("thor_s3_score_sample.sh", "thor/thor_s3_score_sample.sh", "own"),
    ("thor_s3_d1.sh", "thor/thor_s3_d1.sh", "own"),
    ("thor_s3_mech.sh", "thor/thor_s3_mech.sh", "own"),
    ("thor_run_queue3.sh", "thor/thor_run_queue3.sh", "own"),
    ("thor_paths_check3.sh", "thor/thor_paths_check3.sh", "own"),
]


def blob_id(path):
    d = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()


def assemble(inc, out, trees=None, own=OWN):
    rows = []
    for dest, src, kind in LAYOUT:
        sp = os.path.join(own, src) if kind == "own" else os.path.join(inc, src)
        dp = os.path.join(out, dest)
        os.makedirs(os.path.dirname(dp), exist_ok=True)
        shutil.copyfile(sp, dp)
        rows.append((blob_id(dp), dest, src if kind == "unchanged" else "own:" + src, kind))
    if trees:
        for f in sorted(os.listdir(trees)):
            if f.startswith("r10s3") and (f.endswith(".tar.gz") or f.endswith(".tar.gz.sha256")):
                os.makedirs(os.path.join(out, "trees"), exist_ok=True)
                shutil.copyfile(os.path.join(trees, f), os.path.join(out, "trees", f))
                rows.append((blob_id(os.path.join(out, "trees", f)), "trees/" + f, "stage:" + f, "tree"))
            elif f.startswith("r10s3") and f.endswith("_tree_blobs.tsv"):
                os.makedirs(os.path.join(out, "blobs"), exist_ok=True)
                shutil.copyfile(os.path.join(trees, f), os.path.join(out, "blobs", f))
                rows.append((blob_id(os.path.join(out, "blobs", f)), "blobs/" + f, "stage:" + f, "blobs"))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trees", default="")
    a = ap.parse_args(argv)
    rows = assemble(a.inc, a.out, a.trees or None)
    for r in rows:
        print(*r)
    print("ZZKIT3 files=%d" % len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
