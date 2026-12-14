#!/usr/bin/env python3
"""build_hw2root_a186.py -- ADD186: build the dump root of the TWO-SEED headway read as renamed COPIES (the reader finds a dump as <root>/<ARM>_s<seed>/dump_<ARM>_s<seed>_m10_causal_heads, so one arm with two seeds needs two folders):
  AC_CTRB_s0 = ADD185's AC_C0R0B_s0    AC_CTRB_s1 = ADD185's AC_C0R0Bb_s0      (the controls, seeds 0 and 100)
  AC_V2EX_s0 = AC_V2E_s0               AC_V2EX_s1 = AC_V2Eb_s0                  (dose E, x9)
  AC_V2FX_s0 = AC_V2F_s0               AC_V2FX_s1 = AC_V2Fb_s0                  (dose F, x3 sqrt(3))
and the read is  headway_read_r2.py read --pairs AC_V2EX:AC_CTRB,AC_V2FX:AC_CTRB --seeds 0,1 --spread-arm AC_CTRB --spread-seeds 0,1  (arm seeds {0, 100} against control seeds {0, 100}; spread from the two controls).
Sources are read only (ADD185's pull folder and this card's pull folder); the copies are written under --dest (default C:/Users/Admin/v8proof_reads_a186/fam/hw2root). Every copied file is sha256-checked against its source; an existing destination folder must already equal its
source or the build refuses. The seed rule (_s0 = the fine-tune seed 0 run, _s1 = the seed 100 run) and the dose rule (EX = V2E*, FX = V2F*, CTRB = the ADD185 controls) are checked by map_problems() before anything is copied.
  python -I build_hw2root_a186.py [--a185-pull DIR] [--new-pull DIR] [--dest DIR]"""
import argparse, hashlib, json, os, shutil, sys

A185_PULL = "C:/Users/Admin/v8proof_reads_a185b2/fam/pull"
NEW_PULL = "C:/Users/Admin/v8proof_reads_a186/fam/pull"
DEST = "C:/Users/Admin/v8proof_reads_a186/fam/hw2root"
EXPECT_FILES = 141
MAP = [("AC_CTRB_s0", "AC_C0R0B_s0", "A185"), ("AC_CTRB_s1", "AC_C0R0Bb_s0", "A185"), ("AC_V2EX_s0", "AC_V2E_s0", "NEW"), ("AC_V2EX_s1", "AC_V2Eb_s0", "NEW"), ("AC_V2FX_s0", "AC_V2F_s0", "NEW"), ("AC_V2FX_s1", "AC_V2Fb_s0", "NEW")]
SEED0_SRC = {"AC_C0R0B_s0", "AC_V2E_s0", "AC_V2F_s0"}
SEED100_SRC = {"AC_C0R0Bb_s0", "AC_V2Eb_s0", "AC_V2Fb_s0"}
ARM_SRC = {"AC_CTRB": {"AC_C0R0B_s0", "AC_C0R0Bb_s0"}, "AC_V2EX": {"AC_V2E_s0", "AC_V2Eb_s0"}, "AC_V2FX": {"AC_V2F_s0", "AC_V2Fb_s0"}}
READ_ARGS = ["--pairs", "AC_V2EX:AC_CTRB,AC_V2FX:AC_CTRB", "--seeds", "0,1", "--spread-arm", "AC_CTRB", "--spread-seeds", "0,1"]


def map_problems(m=None):
    """pure: the seed rule, the dose rule and the root rule of the map; [] = fine"""
    m = MAP if m is None else m
    bad = []
    if len({n for n, _, _ in m}) != len(m) or len({s for _, s, _ in m}) != len(m):
        bad.append("a folder or a source appears twice")
    for new, srcl, root in m:
        arm, sd = new.rsplit("_s", 1)
        if arm not in ARM_SRC or sd not in ("0", "1"):
            bad.append(f"{new}: not a known arm / seed slot")
            continue
        if srcl not in ARM_SRC[arm]:
            bad.append(f"{new} <- {srcl}: the source is not an arm of {arm}")
        if (sd == "0" and srcl not in SEED0_SRC) or (sd == "1" and srcl not in SEED100_SRC):
            bad.append(f"{new} <- {srcl}: slot s{sd} must hold the {'seed 0' if sd == '0' else 'seed 100'} run")
        if (arm == "AC_CTRB") != (root == "A185"):
            bad.append(f"{new} <- {srcl}: the controls come from ADD185's pull folder and nothing else does")
    if {n for n, _, _ in m} != {n for n, _, _ in MAP}:
        bad.append("the map does not cover exactly the six folders of the read")
    return bad


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def tree_files(d):
    out = {}
    for r, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(r, f)
            out[os.path.relpath(p, d).replace(os.sep, "/")] = p
    return out


def renamed(rel, old, new):
    return rel.replace("dump_%s_m10_causal_heads" % old, "dump_%s_m10_causal_heads" % new, 1)


def build(a185_pull=A185_PULL, new_pull=NEW_PULL, dest=DEST, m=None, expect_files=EXPECT_FILES, min_free_gb=1.0):
    """copy the six folders; return {new: {"source": ..., "n_files": n, "tree_sha256": ...}}"""
    m = MAP if m is None else m
    bad = map_problems(m)
    if bad:
        raise SystemExit("REFUSED: " + "; ".join(bad))
    roots = {"A185": a185_pull, "NEW": new_pull}
    plan = []
    for new, srcl, root in m:
        sd = os.path.join(roots[root], srcl)
        dd = os.path.join(sd, "dump_%s_m10_causal_heads" % srcl)
        if not os.path.isdir(dd):
            raise SystemExit(f"REFUSED: {dd} absent")
        n = len([f for f in os.listdir(dd) if f.endswith(".npz")])
        if n != expect_files:
            raise SystemExit(f"REFUSED: {dd} holds {n} ep files, expected {expect_files}")
        plan.append((new, srcl, sd))
    os.makedirs(dest, exist_ok=True)
    need = sum(os.path.getsize(p) for _, _, sd in plan for p in tree_files(sd).values())
    if shutil.disk_usage(dest).free < need + min_free_gb * 2**30:
        raise SystemExit(f"REFUSED: destination drive has less than {min_free_gb} GB free after {need / 2**20:.0f} MB of copies")
    rep = {}
    for new, srcl, sd in plan:
        src_files = tree_files(sd)
        want = {renamed(rel, srcl, new): p for rel, p in src_files.items()}
        dd = os.path.join(dest, new)
        if os.path.isdir(dd):
            have = tree_files(dd)
            if set(have) != set(want) or any(sha(have[k]) != sha(want[k]) for k in want):
                raise SystemExit(f"REFUSED: {dd} exists and differs from its source {sd}")
        else:
            for rel, p in want.items():
                t = os.path.join(dd, rel)
                os.makedirs(os.path.dirname(t), exist_ok=True)
                shutil.copyfile(p, t)
            have = tree_files(dd)
            bad = [k for k in want if sha(have[k]) != sha(want[k])]
            if bad or set(have) != set(want):
                raise SystemExit(f"REFUSED: copy of {sd} to {dd} does not verify: {bad[:3]}")
        h = hashlib.sha256()
        for k in sorted(want):
            h.update((k + " " + sha(want[k]) + "\n").encode())
        rep[new] = {"source": srcl, "source_folder": sd.replace(os.sep, "/"), "n_files": len(want), "tree_sha256": h.hexdigest()}
    json.dump({"map": rep, "read_args": READ_ARGS}, open(os.path.join(dest, "HW2ROOT_MAP.json"), "w"), indent=1)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a185-pull", default=A185_PULL)
    ap.add_argument("--new-pull", default=NEW_PULL)
    ap.add_argument("--dest", default=DEST)
    a = ap.parse_args(argv)
    rep = build(a.a185_pull, a.new_pull, a.dest)
    print("HW2ROOT-OK", json.dumps({k: v["source"] for k, v in rep.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
