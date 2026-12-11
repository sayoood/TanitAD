#!/usr/bin/env python3
"""build_selfix_scripts -- derives the R10-SCR-SELFIX read's pod launchers from the ATTRIBUTION kit's own (already derived, already run) launchers by NAMED, COUNTED text substitutions.
Nothing else changes.

    python build_selfix_scripts.py --attr-kit <.../2026-12-10-r10scr-attr> --out <this kit> [--check]

Each edit states how many occurrences it expects; a different count aborts (the source moved). --check compares the files on disk with a rebuild and prints every difference.
Derived: pod/pod_common_r10selfix.sh, pod/r10_navtest_read_selfix.sh, pod/pod_r10_selfix_nt.sh, pod/pod_r10_selfix_eq.sh.
Hand-written, NOT derived: pod/r10_env_selfix.sh, pod/r10_selfix_tree_install.sh. Both arms use the SAME scripts: the first argument is the arm (sv = G veto, sp = P ep_geom).
"""
import argparse
import os
import sys

NT_HEAD_OLD = '''ARG_ARM=r10scr; ARG_STEP=${1:-}                          # the attribution read is ONLY ever the R10-SCR arm; usage: pod_r10_attr_nt.sh <step> [--dry]
export R10_ARM=$ARG_ARM
RUNNER=pod_r10_attr_nt
. /workspace/r8ns/x2x3kit/r10/pod_common_r10attr.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
'''
NT_HEAD_NEW = '''SX=${1:-}; case "$SX" in sv|sp) ;; *) echo "ZZREFUSE_bad_selfix_arm '$SX' (usage: pod_r10_selfix_nt.sh <sv|sp> <step> [--dry])"; exit 9;; esac
export SELFIX_ARM=$SX; shift                             # sv = G (TANITAD_R10_EVAL_RANK=veto), sp = P (ep_geom); the SELFIX read is ONLY ever the R10-SCR checkpoint
ARG_ARM=r10scr; export R10_ARM=$ARG_ARM
RUNNER=pod_r10_selfix_nt_$SX
. /workspace/r8ns/x2x3kit/r10/pod_common_r10selfix.sh
pc_args "$@"; set -- "${PC_ARGS[@]+"${PC_ARGS[@]}"}"
'''
REACH_OLD = '$PY $K/r10_reach_attr.py --pkg-code $P/code --ckpt $CK --config $CFG --expect-tree $R10TREE --out $R10X/r10_reach.json --out-attr $R10X/r10_reach_attr.json > $R10X/r10_reach.out 2>&1'
REACH_NEW = ('$PY $K/r10_reach_selfix.py --mode $SELFIX_MODE --pkg-code $P/code --ckpt $CK --config $CFG --expect-tree $R10TREE --out $R10X/r10_reach.json --out-selfix $R10X/r10_reach_selfix.json '
             '$QARG > $R10X/r10_reach.out 2>&1')
QUOTE_BLOCK = '''# (5c) SELFIX arm P only: the EP_geom floor is NAVSIM's `progress_distance_threshold`; it is quoted file:line from the pod's navsim source and must equal refcv10_scorer.EP_GEOM_FLOOR_M
#      ($R10_SELFIX_EP_FLOOR_M, pinned to the payload by a test). Refuses by name; the quote file is also an input of the reach check (`floor_matches_quote`).
QARG=""
if [ "$SELFIX_ARM" = sp ]; then
  QARG="--navsim-threshold-json $R10X/progress_threshold.json"
  pc_do "cd $R10X && $PY $K/quote_progress_threshold.py --roots '$R10_NAVSIM_SRC_ROOTS' --expect-m $R10_SELFIX_EP_FLOOR_M --out $R10X/progress_threshold.json > $R10X/progress_threshold.out 2>&1"
  if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\\"match\\": *true' $R10X/progress_threshold.json   [else ZZREFUSE_progress_threshold]"
  else grep -qE '"match": *true' $R10X/progress_threshold.json 2>/dev/null || refuse ZZREFUSE_progress_threshold "$R10X/progress_threshold.json does not quote $R10_SELFIX_EP_FLOOR_M from the pod's navsim source (see $R10X/progress_threshold.out; searched $R10_NAVSIM_SRC_ROOTS)" 10; fi
fi
'''
SIX_B_OLD_START = '# (6b) ATTRIBUTION read:'
SIX_B_OLD = '''# (6b) ATTRIBUTION read: the BUILT model, in eval, must rank by A1X-C's key (`blended`): code/r10_reach_attr.py check `eval_rank_blended` (env_is_blended, model_eval, scorer_is_attr_tree, stamp_says_blended,
#      ranks_by_blended), run with TANITAD_R10_EVAL_RANK as exported by pod/r10_env_attr.sh. Refuses by name; with the variable unset the check is a FAIL (deliberate regression, tests/).
[ "${TANITAD_R10_EVAL_RANK:-}" = blended ] || refuse ZZREFUSE_eval_rank_not_blended "TANITAD_R10_EVAL_RANK='${TANITAD_R10_EVAL_RANK:-}' in the driver environment (pod/r10_env_attr.sh exports blended)" 10
if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\\"verdict\\": *\\"PASS\\"' $R10X/r10_reach_attr.json   [else ZZREFUSE_eval_rank_not_blended]"
else grep -qE '"verdict": *"PASS"' $R10X/r10_reach_attr.json 2>/dev/null || refuse ZZREFUSE_eval_rank_not_blended "$R10X/r10_reach_attr.json is not a PASS (see $R10X/r10_reach.out)" 10; fi
'''
SIX_B_NEW = '''# (6b) SELFIX read: the BUILT model, in eval, must rank by the arm's key (veto | ep_geom): code/r10_reach_selfix.py (env_is_<mode>, model_eval, scorer_is_selfix_tree, stamp_says_<mode>,
#      ranks_by_<mode>, floor_matches_quote for P), run with TANITAD_R10_EVAL_RANK as exported by pod/r10_env_selfix.sh. Refuses by name; with the variable unset the check is a FAIL (deliberate regression, tests/).
[ "${TANITAD_R10_EVAL_RANK:-}" = "$SELFIX_MODE" ] || refuse ZZREFUSE_eval_rank_not_$SELFIX_MODE "TANITAD_R10_EVAL_RANK='${TANITAD_R10_EVAL_RANK:-}' in the driver environment (pod/r10_env_selfix.sh exports $SELFIX_MODE)" 10
if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\\"verdict\\": *\\"PASS\\"' $R10X/r10_reach_selfix.json   [else ZZREFUSE_eval_rank_not_$SELFIX_MODE]"
else grep -qE '"verdict": *"PASS"' $R10X/r10_reach_selfix.json 2>/dev/null || refuse ZZREFUSE_eval_rank_not_$SELFIX_MODE "$R10X/r10_reach_selfix.json is not a PASS (see $R10X/r10_reach.out)" 10; fi
'''
EQ_HEAD_OLD = '''ARG_ARM=r10scr                                           # the attribution read is ONLY ever the R10-SCR arm; usage: pod_r10_attr_eq.sh [--dry]
export R10_ARM=$ARG_ARM R10_EQ_A1XC=1
RUNNER=pod_r10_attr_eq
. /workspace/r8ns/x2x3kit/r10/pod_common_r10attr.sh
pc_args "$@"
'''
EQ_HEAD_NEW = '''SX=${1:-}; case "$SX" in sv|sp) ;; *) echo "ZZREFUSE_bad_selfix_arm '$SX' (usage: pod_r10_selfix_eq.sh <sv|sp> [--dry])"; exit 9;; esac
export SELFIX_ARM=$SX; shift                             # EQ-A1XC runs in THIS arm's mode (A1X-C has no heads: every mode is the identity on it, and the plans must not move)
ARG_ARM=r10scr; export R10_ARM=$ARG_ARM R10_EQ_A1XC=1
RUNNER=pod_r10_selfix_eq_$SX
. /workspace/r8ns/x2x3kit/r10/pod_common_r10selfix.sh
pc_args "$@"
'''

EDITS = {
    # (source relative to the attribution kit, output relative to this kit): [(old, new, expected_count, why)]
    ("pod/pod_common_r10attr.sh", "pod/pod_common_r10selfix.sh"): [
        (". $K/r10_env_attr.sh", ". $K/r10_env_selfix.sh", 1, "E1 the selfix env (arm tag, patched tree, TANITAD_R10_EVAL_RANK=<mode>)"),
        ("bash $K/r10_navtest_read_attr.sh $tag", "bash $K/r10_navtest_read_selfix.sh $tag", 1, "E2 the derived launcher sources the selfix env")],
    ("pod/r10_navtest_read_attr.sh", "pod/r10_navtest_read_selfix.sh"): [
        ('. "$(dirname "$0")/r10_env_attr.sh"', '. "$(dirname "$0")/r10_env_selfix.sh"', 1, "E1"),
        ("export R7_GPU_LOCK=$OUT/x2x3_gpu_token.lock;", "export R7_GPU_LOCK=$OUT/x2x3_gpu_token.lock; export TANITAD_R10_SELFIX_STATS=$OUT/selfix_stats.json;", 1,
         "E11 the scorer's veto / fallback / floor counters are written next to the roll at process exit (read beside the verdict, decides nothing)")],
    ("pod/pod_r10_attr_nt.sh", "pod/pod_r10_selfix_nt.sh"): [
        (NT_HEAD_OLD, NT_HEAD_NEW, 1, "E3 arm sv|sp is $1, step is $2, selfix common"),
        (REACH_OLD, REACH_NEW, 1, "E4 the selfix reach tool (arm checks + the per-mode checks)"),
        (SIX_B_OLD, SIX_B_NEW, 1, "E5 the per-mode refusal ZZREFUSE_eval_rank_not_<mode>"),
        ("# (6) D8(c) reachability:", QUOTE_BLOCK + "# (6) D8(c) reachability:", 1, "E14 the P-only progress-threshold quote runs BEFORE the reach check that consumes it"),
        ('"\\"tree_commit\\": *\\"$R10_ATTR_TREE_ID\\""', '"\\"tree_commit\\": *\\"$R10_SELFIX_TREE_ID\\""', 1, "E6 the EQ record must name the PATCHED tree"),
        ("(run pod/pod_r10_attr_eq.sh first; D8 d)", "(run pod/pod_r10_selfix_eq.sh <arm> first; D8 d)", 1, "E7"),
        ("(install: pod/r10_attr_tree_install.sh after the arm tree)", "(install: pod/r10_selfix_tree_install.sh after the arm tree)", 1, "E8"),
        ("(not the patched attr tree)", "(not the patched selfix tree)", 1, "E9"),
        ("under THIS (patched) tree", "under THIS (patched, selfix) tree and in THIS arm's mode", 1, "E12")],
    ("pod/pod_r10_attr_eq.sh", "pod/pod_r10_selfix_eq.sh"): [
        (EQ_HEAD_OLD, EQ_HEAD_NEW, 1, "E3"),
        ("EQTAG=eq_${R10_TREE_COMMIT:0:12}_attr;", "EQTAG=eq_${R10_TREE_COMMIT:0:12}_selfix;", 1, "E10 the roll dir / tag names the selfix tree"),
        ("--tree-commit $R10_ATTR_TREE_ID --out $EQJ", "--tree-commit $R10_SELFIX_TREE_ID --out $EQJ", 1, "E6 the record names the PATCHED tree")],
}


def build(attr_kit):
    out = {}
    for (src, name), edits in EDITS.items():
        t = open(os.path.join(attr_kit, src), "rb").read().decode("utf-8").replace("\r\n", "\n")
        for old, new, n, why in edits:
            got = t.count(old)
            if got != n:
                raise SystemExit(f"{src}: expected {n} x {old[:70]!r}, found {got} ({why})")
            t = t.replace(old, new)
        head = ("# DERIVED FOR THE R10-SCR-SELFIX READ by code/build_selfix_scripts.py from the attribution kit's " + src + " (named edits only; see EDITS there). Do not hand-edit.\n")
        t = t.replace("#!/bin/bash\n", "#!/bin/bash\n" + head, 1) if t.startswith("#!/bin/bash\n") else head + t
        out[name] = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attr-kit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    built = build(a.attr_kit)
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
