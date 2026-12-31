#!/usr/bin/env python3
"""build_hw3root_a187.py -- ADD187: build the dump root of the THREE-SEED reads as renamed COPIES (a reader finds a dump as <root>/<ARM>_s<seed>/dump_<ARM>_s<seed>_m10_causal_heads and its ticks as <root>/<ARM>_s<seed>/ticks/ticks_<ARM>_s<seed>_m10_causal_heads.npz,
so one arm with three seeds needs three folders):
  AC_CTRB_s0 = AC_C0R0B_s0    AC_CTRB_s1 = AC_C0R0Bb_s0    AC_CTRB_s2 = AC_C0R0Bc_s0     (the controls, fine-tune seeds 0, 100, 200)
  AC_V2FX_s0 = AC_V2F_s0      AC_V2FX_s1 = AC_V2Fb_s0      AC_V2FX_s2 = AC_V2Fc_s0       (dose F, x3 sqrt(3), seeds 0, 100, 200)
Two reads use the root: the headway read  headway_read_r2.py read --pairs AC_V2FX:AC_CTRB --seeds 0,1,2 --spread-arm AC_CTRB --spread-seeds 0,1,2  (arm seeds {0, 100, 200} against control seeds {0, 100, 200}; spread from the three controls)
and the pooled family read of read_acfam_a187.py (arm AC_V2FX against AC_CTRB, seeds 0, 1, 2).
All six sources are in ONE folder (--pull: run_assemble_a187.sh step 0 puts the verified copies of ADD186's and ADD185's dumps next to this card's two). Sources are read only; the copies are written under --dest (default C:/Users/Admin/v8proof_reads_a187/fam/hw3root).
Every file whose name carries the source key (the dump folder, the ticks file, the readout log) is renamed; every copied file is sha256-checked against its source; an existing destination folder must already equal its source or the build refuses.
The seed rule (_s0 = fine-tune seed 0, _s1 = seed 100, _s2 = seed 200) and the arm rule (CTRB = the controls, V2FX = the dose-F arms) are checked by map_problems() before anything is copied.
  python -I build_hw3root_a187.py [--pull DIR] [--dest DIR]"""
import argparse, hashlib, json, os, shutil, sys

PULL = "C:/Users/Admin/v8proof_reads_a187/fam/pull"
DEST = "C:/Users/Admin/v8proof_reads_a187/fam/hw3root"
EXPECT_FILES = 141
MAP = [("AC_CTRB_s0", "AC_C0R0B_s0"), ("AC_CTRB_s1", "AC_C0R0Bb_s0"), ("AC_CTRB_s2", "AC_C0R0Bc_s0"), ("AC_V2FX_s0", "AC_V2F_s0"), ("AC_V2FX_s1", "AC_V2Fb_s0"), ("AC_V2FX_s2", "AC_V2Fc_s0")]
SEED_SRC = {"0": {"AC_C0R0B_s0", "AC_V2F_s0"}, "1": {"AC_C0R0Bb_s0", "AC_V2Fb_s0"}, "2": {"AC_C0R0Bc_s0", "AC_V2Fc_s0"}}
ARM_SRC = {"AC_CTRB": {"AC_C0R0B_s0", "AC_C0R0Bb_s0", "AC_C0R0Bc_s0"}, "AC_V2FX": {"AC_V2F_s0", "AC_V2Fb_s0", "AC_V2Fc_s0"}}
READ_ARGS = ["--pairs", "AC_V2FX:AC_CTRB", "--seeds", "0,1,2", "--spread-arm", "AC_CTRB", "--spread-seeds", "0,1,2"]


def map_problems(m=None):
    """pure: the seed rule, the arm rule and the coverage rule of the map; [] = fine"""
    m = MAP if m is None else m
    bad = []
    if len({n for n, _ in m}) != len(m) or len({s for _, s in m}) != len(m):
        bad.append("a folder or a source appears twice")
    for new, srcl in m:
        arm, sd = new.rsplit("_s", 1)
        if arm not in ARM_SRC or sd not in SEED_SRC:
            bad.append(f"{new}: not a known arm / seed slot")
            continue
        if srcl not in ARM_SRC[arm]:
            bad.append(f"{new} <- {srcl}: the source is not an arm of {arm}")
        if srcl not in SEED_SRC[sd]:
            bad.append(f"{new} <- {srcl}: slot s{sd} must hold the fine-tune seed {('0', '100', '200')[int(sd)]} run")
    if {n for n, _ in m} != {n for n, _ in MAP}:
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
    """every path component carrying the source key (dump folder, ticks file, readout log) takes the new key"""
    return "/".join(c.replace(old, new) for c in rel.split("/"))


def build(pull=PULL, dest=DEST, m=None, expect_files=EXPECT_FILES, min_free_gb=1.0):
    """copy the six folders; return {new: {"source": ..., "n_files": n, "tree_sha256": ...}}"""
    m = MAP if m is None else m
    bad = map_problems(m)
    if bad:
        raise SystemExit("REFUSED: " + "; ".join(bad))
    plan = []
    for new, srcl in m:
        sd = os.path.join(pull, srcl)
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
    json.dump({"map": rep, "read_args": READ_ARGS}, open(os.path.join(dest, "HW3ROOT_MAP.json"), "w"), indent=1)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", default=PULL)
    ap.add_argument("--dest", default=DEST)
    a = ap.parse_args(argv)
    rep = build(a.pull, a.dest)
    print("HW3ROOT-OK", json.dumps({k: v["source"] for k, v in rep.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
