#!/usr/bin/env python3
"""build_attr_scripts -- derives the R10-SCR ATTRIBUTION read's pod launchers from the arm-read kit's own launchers by NAMED, COUNTED text substitutions. Nothing else changes.

    python build_attr_scripts.py --arm-kit <.../2026-12-07-r10-arm-read> --out <this kit> [--check]

Each edit states how many occurrences it expects; a different count aborts (the source moved). --check compares the files on disk with a rebuild and prints every difference.
Derived: pod/pod_common_r10attr.sh, pod/r10_navtest_read_attr.sh, pod/pod_r10_attr_nt.sh, pod/pod_r10_attr_eq.sh. Hand-written, NOT derived: pod/r10_env_attr.sh, pod/r10_attr_tree_install.sh.
"""
import argparse
import os
import sys

NT_HEAD_OLD = '''ARG_ARM=${1:-}; ARG_STEP=${2:-}
case "$ARG_ARM" in r10bev|r10scr|r10wps) ;; *) echo "ZZREFUSE_bad_arm '$ARG_ARM' (usage: pod_r10_nt.sh <r10bev|r10scr|r10wps> <step> [--dry])"; exit 9;; esac
export R10_ARM=$ARG_ARM
RUNNER=pod_r10_nt_$ARG_ARM
. /workspace/r8ns/x2x3kit/r10/pod_common_r10.sh
shift; pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
'''
NT_HEAD_NEW = '''ARG_ARM=r10scr; ARG_STEP=${1:-}                          # the attribution read is ONLY ever the R10-SCR arm; usage: pod_r10_attr_nt.sh <step> [--dry]
export R10_ARM=$ARG_ARM
RUNNER=pod_r10_attr_nt
. /workspace/r8ns/x2x3kit/r10/pod_common_r10attr.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
'''
REACH_OLD = '$PY $K/r10_reach.py --arm $R10_ARM --pkg-code $P/code --ckpt $CK --config $CFG --expect-tree $R10TREE --out $R10X/r10_reach.json > $R10X/r10_reach.out 2>&1'
REACH_NEW = '$PY $K/r10_reach_attr.py --pkg-code $P/code --ckpt $CK --config $CFG --expect-tree $R10TREE --out $R10X/r10_reach.json --out-attr $R10X/r10_reach_attr.json > $R10X/r10_reach.out 2>&1'
EQ7_OLD = '# (7) D8(d) the EQ-A1XC control (pod_r10_eq.sh) must have PASSED under THIS tree'
EQ7_NEW = '''# (6b) ATTRIBUTION read: the BUILT model, in eval, must rank by A1X-C's key (`blended`): code/r10_reach_attr.py check `eval_rank_blended` (env_is_blended, model_eval, scorer_is_attr_tree, stamp_says_blended,
#      ranks_by_blended), run with TANITAD_R10_EVAL_RANK as exported by pod/r10_env_attr.sh. Refuses by name; with the variable unset the check is a FAIL (deliberate regression, tests/).
[ "${TANITAD_R10_EVAL_RANK:-}" = blended ] || refuse ZZREFUSE_eval_rank_not_blended "TANITAD_R10_EVAL_RANK='${TANITAD_R10_EVAL_RANK:-}' in the driver environment (pod/r10_env_attr.sh exports blended)" 10
if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\\"verdict\\": *\\"PASS\\"' $R10X/r10_reach_attr.json   [else ZZREFUSE_eval_rank_not_blended]"
else grep -qE '"verdict": *"PASS"' $R10X/r10_reach_attr.json 2>/dev/null || refuse ZZREFUSE_eval_rank_not_blended "$R10X/r10_reach_attr.json is not a PASS (see $R10X/r10_reach.out)" 10; fi
# (7) D8(d) the EQ-A1XC control (pod_r10_attr_eq.sh) must have PASSED under THIS (patched) tree'''
EQ_HEAD_OLD = '''ARG_ARM=${1:-}
case "$ARG_ARM" in r10bev|r10scr|r10wps) ;; *) echo "ZZREFUSE_bad_arm '$ARG_ARM' (usage: pod_r10_eq.sh <r10bev|r10scr|r10wps> [--dry])"; exit 9;; esac
export R10_ARM=$ARG_ARM R10_EQ_A1XC=1
RUNNER=pod_r10_eq_$ARG_ARM
. /workspace/r8ns/x2x3kit/r10/pod_common_r10.sh
shift; pc_args "$@"
'''
EQ_HEAD_NEW = '''ARG_ARM=r10scr                                           # the attribution read is ONLY ever the R10-SCR arm; usage: pod_r10_attr_eq.sh [--dry]
export R10_ARM=$ARG_ARM R10_EQ_A1XC=1
RUNNER=pod_r10_attr_eq
. /workspace/r8ns/x2x3kit/r10/pod_common_r10attr.sh
pc_args "$@"
'''

EDITS = {
    # (source relative to the arm kit, output relative to this kit): [(old, new, expected_count, why)]
    ("pod/pod_common_r10.sh", "pod/pod_common_r10attr.sh"): [
        (". $K/r10_env.sh", ". $K/r10_env_attr.sh", 1, "E1 the attribution env (tag ra, patched tree, TANITAD_R10_EVAL_RANK=blended)"),
        ("bash $K/r10_navtest_read.sh $tag", "bash $K/r10_navtest_read_attr.sh $tag", 1, "E2 the derived launcher sources the attribution env")],
    ("pod/r10_navtest_read.sh", "pod/r10_navtest_read_attr.sh"): [
        ('. "$(dirname "$0")/r10_env.sh"', '. "$(dirname "$0")/r10_env_attr.sh"', 1, "E1")],
    ("pod/pod_r10_nt.sh", "pod/pod_r10_attr_nt.sh"): [
        (NT_HEAD_OLD, NT_HEAD_NEW, 1, "E3 fixed arm r10scr, step is $1, attribution common"),
        (REACH_OLD, REACH_NEW, 1, "E4 the attribution reach tool (arm checks + eval_rank_blended)"),
        (EQ7_OLD, EQ7_NEW, 1, "E5 the new refusal ZZREFUSE_eval_rank_not_blended"),
        ('"\\"tree_commit\\": *\\"$R10_TREE_COMMIT\\""', '"\\"tree_commit\\": *\\"$R10_ATTR_TREE_ID\\""', 1, "E6 the EQ record must name the PATCHED tree"),
        ("(run pod/pod_r10_eq.sh $R10_ARM first; D8 d)", "(run pod/pod_r10_attr_eq.sh first; D8 d)", 1, "E7"),
        ("(install: pod/r10_tree_install.sh $R10_ARM <commit>)", "(install: pod/r10_attr_tree_install.sh after the arm tree)", 1, "E8"),
        ("or from another tree", "or from another tree (not the patched attr tree)", 1, "E9")],
    ("pod/pod_r10_eq.sh", "pod/pod_r10_attr_eq.sh"): [
        (EQ_HEAD_OLD, EQ_HEAD_NEW, 1, "E3"),
        ("EQTAG=eq_${R10_TREE_COMMIT:0:12};", "EQTAG=eq_${R10_TREE_COMMIT:0:12}_attr;", 1, "E10 the roll dir / tag names the attr tree"),
        ("--tree-commit $R10_TREE_COMMIT --out $EQJ", "--tree-commit $R10_ATTR_TREE_ID --out $EQJ", 1, "E6 the record names the PATCHED tree")],
}


def build(arm_kit):
    out = {}
    for (src, name), edits in EDITS.items():
        t = open(os.path.join(arm_kit, src), "rb").read().decode("utf-8").replace("\r\n", "\n")
        for old, new, n, why in edits:
            got = t.count(old)
            if got != n:
                raise SystemExit(f"{src}: expected {n} x {old[:70]!r}, found {got} ({why})")
            t = t.replace(old, new)
        head = ("# DERIVED FOR THE R10-SCR ATTRIBUTION READ by code/build_attr_scripts.py from the arm-read kit's " + src + " (named edits only; see EDITS there). Do not hand-edit.\n")
        t = t.replace("#!/bin/bash\n", "#!/bin/bash\n" + head, 1) if t.startswith("#!/bin/bash\n") else head + t
        out[name] = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-kit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    built = build(a.arm_kit)
    bad = 0
    for name, t in built.items():
        p = os.path.join(a.out, name)
        if a.check:
            if not os.path.exists(p) or open(p, "rb").read() != t.encode("utf-8"):
                print("DIFFERS:", name)
                bad += 1
        else:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as fh:
                fh.write(t.encode("utf-8"))
            print("wrote", name)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
