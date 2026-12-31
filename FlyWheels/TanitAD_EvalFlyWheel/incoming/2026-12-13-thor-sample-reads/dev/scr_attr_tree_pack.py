#!/usr/bin/env python3
"""scr_attr_tree_pack -- (dev box, READ-ONLY git) packs R10-SCR's ATTRIBUTION tree for Thor: the arm tree at its launch commit 3ef9b2a9 PLUS exactly one patched file.

    python -I scr_attr_tree_pack.py --git-dir <mirror .git> --commit <40> --payload <patched refcv10_scorer.py> --sha256-list <r10scr_attr_tree_sha256.tsv> --out-tar <x.tar.gz> --out-blobs <blobs.tsv>

Subset rule = dev/thor_tree_pack.sh of the first kit (stack + taniteval minus stack/experiments and taniteval/results, plus the five FlyWheels code/input dirs). Verifies, BEFORE writing anything:
  * the payload's sha256 and git blob id equal the pins; * the subset's file set equals the landed sha256 list exactly; * every file's sha256 equals its listed value (the patched file: the pin).
Writes a deterministic tar.gz (sorted, mtime 0, uid 0) and `<git blob sha1> <path>` for every file (what thor_prep.sh tp_tree verifies each extracted file against).
"""
import argparse
import gzip
import hashlib
import io
import subprocess
import sys
import tarfile

PATCH_REL = "stack/tanitad/refs/refcv10_scorer.py"
PATCH_BLOB = "426dfd7e45e2fd8bb57e4266281d47256997920c"
PATCH_SHA256 = "404c34570fa21e0446b5aa0151bb463498da56cffa348262a25bcf7983f47a2d"
I = "FlyWheels/TanitAD_EvalFlyWheel/incoming"
FW = [I + "/2026-09-19-navsim-refcv4b-bridge/code", I + "/2026-09-23-refcv6-standard-tests/navsim/code", I + "/2026-09-23-refcv6-standard-tests/navsim/raw/inputs",
      I + "/2026-09-28-refcv7-standard-tests/navsim/code", I + "/2026-09-28-refcv7-standard-tests/battery/code"]


def blob(d):
    return hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()


def git(gd, *a):
    return subprocess.run(["git", "--git-dir", gd, "-c", "core.autocrlf=false", *a], capture_output=True, check=True).stdout


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("git-dir", "commit", "payload", "sha256-list", "out-tar", "out-blobs"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(argv)
    pay = open(a.payload, "rb").read()
    if hashlib.sha256(pay).hexdigest() != PATCH_SHA256 or blob(pay) != PATCH_BLOB:
        raise SystemExit("ZZREFUSE_payload_pin sha256/blob of the payload differ from the pins")
    want = {}
    for ln in open(a.sha256_list, encoding="utf-8").read().splitlines():
        sha, rel = ln.split(" ", 1)
        want[rel.strip()] = sha
    tar_bytes = git(a.git_dir, "archive", "--format=tar", a.commit, "--", "stack", "taniteval", ":(exclude)stack/experiments", ":(exclude)taniteval/results", *FW)
    files = {}
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tf:
        for m in tf.getmembers():
            if m.isfile():
                files[m.name] = (tf.extractfile(m).read(), m.mode)
    if set(files) != set(want):
        only_a, only_b = sorted(set(files) - set(want))[:5], sorted(set(want) - set(files))[:5]
        raise SystemExit(f"ZZREFUSE_file_set subset {len(files)} vs list {len(want)}; only in git subset {only_a}; only in list {only_b}")
    bad = []
    for rel, (d, _) in files.items():
        if rel == PATCH_REL:
            continue
        if hashlib.sha256(d).hexdigest() != want[rel]:
            bad.append(rel)
    if bad:
        raise SystemExit(f"ZZREFUSE_sha256 {len(bad)} files differ from the landed list, e.g. {bad[:5]}")
    files[PATCH_REL] = (pay, files[PATCH_REL][1])
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.GNU_FORMAT) as out:
        for rel in sorted(files):
            d, mode = files[rel]
            ti = tarfile.TarInfo(rel)
            ti.size, ti.mode, ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = len(d), mode & 0o755 | 0o644, 0, 0, 0, "", ""
            out.addfile(ti, io.BytesIO(d))
    with open(a.out_tar, "wb") as f:
        with gzip.GzipFile(fileobj=f, mode="wb", mtime=0, compresslevel=6) as g:
            g.write(raw.getvalue())
    with open(a.out_blobs, "w", encoding="utf-8", newline="\n") as f:
        for rel in sorted(files):
            f.write(f"{blob(files[rel][0])} {rel}\n")
    print("ZZSCRTREEPACK files=%d patched=%s tar=%s sha256=%s" % (len(files), PATCH_REL, a.out_tar, hashlib.sha256(open(a.out_tar, "rb").read()).hexdigest()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
