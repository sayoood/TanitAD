#!/usr/bin/env python3
"""kit2_layout -- assembles the Thor kit directory (/home/nvidia/r8ns/nt/thor_kit2/) from the repo-shaped export: byte copies of landed files (UNCHANGED, blob ids recorded) + this kit's own files.

    python -I kit2_layout.py --inc <.../incoming> --out <dir> [--trees <dir with scrrw_<c12>.tar.gz(.sha256)>]

Prints one line per file: <git blob id> <dest> <source>; `ZZKIT2 files=<n>`.  Copies are binary (no CR/LF conversion).  Tests call assemble() into a temp dir.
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
SC = "2026-12-13-scr-reweight"
FH = "2026-12-02-nt-a1-navtest-read"
AT = "2026-12-10-r10scr-attr"
# (dest in kit2, source relative to incoming, "unchanged" | "own")
LAYOUT = [
    ("thor_common.sh", T1 + "/thor_common.sh", "unchanged"),
    ("thor_queue.sh", T1 + "/thor_queue.sh", "unchanged"),
    ("thor_prep.sh", T1 + "/thor_prep.sh", "unchanged"),
    ("x2x3/x2x3_env.sh", T1 + "/x2x3/x2x3_env.sh", "unchanged"),
    ("r10_reach.py", T1 + "/r10_reach.py", "unchanged"),
    ("r10_reach_attr.py", AT + "/code/r10_reach_attr.py", "unchanged"),
    ("blobs/scrrw_attr_tree_sha256.tsv", AT + "/thor/r10scr_attr_tree_sha256.tsv", "unchanged"),
    ("x2x3/x3_identity_check.py", FH + "/code/x3_identity_check.py", "unchanged"),
    ("xtac/PREREG_XTAC.md", XT + "/PREREG_XTAC.md", "unchanged"),
    ("xtac/PREREG_XTAC.sha256.txt", XT + "/PREREG_XTAC.sha256.txt", "unchanged"),
    ("xtac/code/tac_probe.py", XT + "/code/tac_probe.py", "unchanged"),
    ("xtac/code/build_xtac_gt.py", XT + "/code/build_xtac_gt.py", "unchanged"),
    ("xtac/code/xtac_read.py", XT + "/code/xtac_read.py", "unchanged"),
    ("xtac/navsim_bars8.py", "2026-10-19-refcv8-navsim/code/navsim_bars8.py", "unchanged"),
    ("xtac/paired_families_navsim.py", "2026-10-21-refcv8-wiseft/families/code/paired_families_navsim.py", "unchanged"),
    ("scrrw/PREREG_SCR_REWEIGHT.md", SC + "/PREREG_SCR_REWEIGHT.md", "unchanged"),
    ("scrrw/PREREG_SCR_REWEIGHT.sha256.txt", SC + "/PREREG_SCR_REWEIGHT.sha256.txt", "unchanged"),
    ("scrrw/fan_dump_scr.py", SC + "/code/fan_dump_scr.py", "unchanged"),
    ("scrrw/scr_core.py", SC + "/code/scr_core.py", "unchanged"),
    ("scrrw/fan_headroom.py", FH + "/fanhead/code/fan_headroom.py", "unchanged"),
    ("thor_env.sh", "thor/thor_env.sh", "own"),
    ("thor_prep2.sh", "thor/thor_prep2.sh", "own"),
    ("thor_xtac.sh", "thor/thor_xtac.sh", "own"),
    ("thor_scrrw_dump.sh", "thor/thor_scrrw_dump.sh", "own"),
    ("scrrw/roll_scr.sh", "thor/roll_scr.sh", "own"),
    ("thor_run_queue2.sh", "thor/thor_run_queue2.sh", "own"),
    ("thor_paths_check2.sh", "thor/thor_paths_check2.sh", "own"),
    ("blobs/scrrw_tree_blobs.tsv", "thor/blobs/scrrw_tree_blobs.tsv", "own"),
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
            if f.startswith("scrrw_") and (f.endswith(".tar.gz") or f.endswith(".tar.gz.sha256")):
                os.makedirs(os.path.join(out, "trees"), exist_ok=True)
                shutil.copyfile(os.path.join(trees, f), os.path.join(out, "trees", f))
                rows.append((blob_id(os.path.join(out, "trees", f)), "trees/" + f, "stage:" + f, "tree"))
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
    print("ZZKIT2 files=%d" % len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
