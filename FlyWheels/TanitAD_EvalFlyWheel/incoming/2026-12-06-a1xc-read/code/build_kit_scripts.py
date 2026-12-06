#!/usr/bin/env python3
"""build_kit_scripts -- derives the A1X-C pod scripts from A1's own scripts by NAMED, COUNTED text substitutions (nothing else changes).

    python build_kit_scripts.py --a1-dir <.../2026-12-02-nt-a1-navtest-read> --out <this kit>/pod [--check]

Each edit states how many occurrences it expects; a different count aborts (the source moved). --check compares the files on disk with a rebuild.
"""
import argparse
import os
import sys

POD_ENV = "/workspace/r8ns/x2x3kit/a1xc/a1xc_env.sh"
EDITS = {
    # (source relative to a1-dir, output name): [(old, new, expected_count, why)]
    ("code/x2x3_roll_sample.sh", "a1xc_roll_sample.sh"): [
        ("x2x3_env.sh", "a1xc_env.sh", 1, "E1 source the A1X-C env (A1XRUN, X23 -> x4c) instead of A1's")],
    ("code/x2x3_score_sample.sh", "a1xc_score_sample.sh"): [
        ("x2x3_env.sh", "a1xc_env.sh", 1, "E1")],
    ("code/x2x3_navtest_read.sh", "a1xc_navtest_read.sh"): [
        ("x2x3_env.sh", "a1xc_env.sh", 1, "E1"),
        ("AMENDMENT_ACK_X2X3.txt", "AMENDMENT_ACK_A1XC.txt", 2, "E2 the go gate is A1X-C's own ACK (the MM writes it), not A1's"),
        ("Thor CUDA", "B_POD CUDA", 1, "E3 the label of the roll names the real backend")],
    ("pod/pod_common.sh", "pod_common_a1xc.sh"): [
        (". $K/x2x3_env.sh", ". $K/a1xc_env.sh", 1, "E1"),
        ("K=$PK/x2x3", "K=$PK/a1xc", 1, "E4 the A1X-C kit dir on the pod"),
        ("x2x3_navtest_read.sh", "a1xc_navtest_read.sh", 2, "E5 the derived launcher"),
        ("AMENDMENT_ACK_X2X3.txt", "AMENDMENT_ACK_A1XC.txt", 2, "E2")],
    ("pod/pod_roll_wt.sh", "pod_roll_wt_a1xc.sh"): [
        (". /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh", ". " + POD_ENV, 1, "E1")],
}


def build(a1_dir):
    out = {}
    for (src, name), edits in EDITS.items():
        t = open(os.path.join(a1_dir, src), "rb").read().decode("utf-8").replace("\r\n", "\n")
        for old, new, n, why in edits:
            got = t.count(old)
            if got != n:
                raise SystemExit(f"{src}: expected {n} x {old!r}, found {got} ({why})")
            t = t.replace(old, new)
        t = t.replace("#!/bin/bash\n", "#!/bin/bash\n# DERIVED FOR A1X-C by code/build_kit_scripts.py from A1's " + src + " (named edits only; see the EDITS table there). Do not hand-edit.\n", 1) if t.startswith("#!/bin/bash\n") else "# DERIVED FOR A1X-C by code/build_kit_scripts.py from A1's " + src + " (named edits only). Do not hand-edit.\n" + t
        out[name] = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a1-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    built = build(a.a1_dir)
    bad = 0
    for name, t in built.items():
        p = os.path.join(a.out, name)
        if a.check:
            if not os.path.exists(p) or open(p, "rb").read() != t.encode("utf-8"):
                print("DIFFERS", name)
                bad += 1
        else:
            open(p, "wb").write(t.encode("utf-8"))
            print("wrote", name)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
