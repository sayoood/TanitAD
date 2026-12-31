#!/bin/bash
# r10_tree_lists.sh <arm> <commit40> [<git dir>] -- (dev box, READ-ONLY git) writes the two lists the arm's code-tree install is built from (MM ruling D8):
#   thor/<arm>_tree_files.txt  one repo-relative path per line: the git files of stack/ + taniteval/ at <commit> (stack/experiments and taniteval/results EXCLUDED, the same
#                              subset rule as the installed code/tree fb47a583); fed to rsync --files-from by thor/<arm>_tree_items.tsv, so ONLY git files travel.
#   thor/<arm>_tree_blobs.tsv  "<git blob sha1> <path>" for every file of the subset PLUS the FlyWheels pieces below; pod/r10_tree_install.sh verifies every installed file against it.
# FlyWheels pieces (the 5 paths code reads through boot8.py / x2x3_env.sh R7CODE / R6IN): refcv4b-bridge/code, refcv6 navsim/code + navsim/raw/inputs, refcv7 navsim/code + battery/code.
set -eu
ARM=${1:?arm}; COMMIT=${2:?commit40}; GD=${3:-C:/Users/Admin/tanitad-push/.git}
[ ${#COMMIT} = 40 ] || { echo "ZZREFUSE_commit_not_40 '$COMMIT'"; exit 9; }
KIT=$(cd "$(dirname "$0")/.." && pwd); I=FlyWheels/TanitAD_EvalFlyWheel/incoming
FW="$I/2026-09-19-navsim-refcv4b-bridge/code $I/2026-09-23-refcv6-standard-tests/navsim/code $I/2026-09-23-refcv6-standard-tests/navsim/raw/inputs $I/2026-09-28-refcv7-standard-tests/navsim/code $I/2026-09-28-refcv7-standard-tests/battery/code"
git --git-dir="$GD" cat-file -e "$COMMIT^{commit}" || { echo "ZZREFUSE_commit_not_in_git $COMMIT"; exit 9; }
T=$(git --git-dir="$GD" ls-tree -r "$COMMIT" stack taniteval | grep -v -E $'\t(stack/experiments/|taniteval/results/)')
F=$(git --git-dir="$GD" ls-tree -r "$COMMIT" $FW)
[ -n "$T" ] && [ -n "$F" ] || { echo ZZREFUSE_empty_subset; exit 9; }
echo "$T" | awk -F'\t' '{print $2}' > "$KIT/thor/${ARM}_tree_files.txt"
{ echo "$T"; echo "$F"; } | awk -F'\t' '{split($1,a," "); print a[3] " " $2}' > "$KIT/thor/${ARM}_tree_blobs.tsv"
echo "ZZR10TREELISTS files=$(wc -l < "$KIT/thor/${ARM}_tree_files.txt") blobs=$(wc -l < "$KIT/thor/${ARM}_tree_blobs.tsv") commit=$COMMIT"
