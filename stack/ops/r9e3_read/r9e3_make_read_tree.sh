#!/usr/bin/env bash
# r9e3_make_read_tree.sh <launch_tree> <kit_root> <overlay_tar> <manifest> <commit> [<out_tree>]
# Builds the FROZEN READ TREE of the refcv9 E3 final read at a NAMED COMMIT.  NEW (E3-READ, 2026-11-29); generalises the D1 builder (e3/d1read/code/build_d1_read_tree.sh).  Thor, no GPU, no python needed
# except the blob check (python3 -I tree_check.py, as D1).
#   <launch_tree>  E3's launch tree (Thor: /home/nvidia/r8ns/r9e3/launch_tree; <launch_tree>.commit = 9b71d987...).  It lacks the landed E3 read tools (stack/ops/r9e3_read/* beyond what it holds,
#                  taniteval/tools/strategic_paired.py ...), so the read tree is launch tree + OVERLAY.
#   <kit_root>     the FlyWheels packages exported from git, autocrlf off (Thor: /home/nvidia/r8ns/r9e2/inputs/kit_pkgs), as r9e2_make_read_tree.sh
#   <overlay_tar>  `git -c core.autocrlf=false archive <commit> <paths changed since the launch commit>` (dev box), tar of stack/ + taniteval/ files; extracted over the copy
#   <manifest>     `git ls-tree -r <commit> -- stack taniteval` (dev box); the finished tree must equal it blob for blob (0 mismatch / 0 missing / 0 extra) or the build STOPS
#   <commit>       the 40-hex commit the overlay and manifest were cut at; written to <out_tree>.commit (r9e3_roll.sh refuses a tree whose .commit does not start with R9E3_COMMIT)
#   <out_tree>     default: <dirname launch_tree>/read_tree_<first 12 of commit>_e3   (REFUSED when it exists: a frozen tree is never rewritten)
# The step-1 copy is this script's OWN temp: deleted at the end by literal path, its size printed (CLAUDE.md rule 4).  __pycache__ is excluded from the copy.
# The tree needs: tree_check.py beside this script (the D1 one, blob-for-blob), r9e2_make_read_tree.sh from the launch tree (adds the FlyWheels packages).
set -u
LT="${1:?usage: r9e3_make_read_tree.sh <launch_tree> <kit_root> <overlay_tar> <manifest> <commit> [<out_tree>]}"; KR="${2:?kit_root}"; OV="${3:?overlay_tar}"; MAN="${4:?manifest}"; C="${5:?commit}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
die() { echo "ZZE3TREE-REFUSED $*" >&2; exit 3; }
case "$C" in *[!0-9a-f]*|"") die "commit must be lower-case hex";; esac
[ "${#C}" = 40 ] || die "commit must be the full 40-hex sha"
OUT="${6:-$(dirname "$LT")/read_tree_${C:0:12}_e3}"
STEP1="$OUT.step1"
[ -d "$LT/stack" ] && [ -d "$LT/taniteval" ] || die "$LT has no stack/ + taniteval/"
for f in "$OV" "$MAN" "$HERE/tree_check.py"; do [ -s "$f" ] || die "missing $f"; done
[ ! -e "$OUT" ] || die "$OUT exists (a frozen tree is never rewritten)"
[ ! -e "$STEP1" ] || die "$STEP1 exists (an earlier build was interrupted: inspect it, it is not deleted here)"
# the overlay may only ADD or REPLACE stack/ and taniteval/ files: refuse any other top-level member
tar -tf "$OV" | awk '!/^(stack|taniteval)\// {bad=1} END{exit bad}' || die "the overlay holds a member outside stack/ and taniteval/"
mkdir -p "$STEP1" || die "mkdir $STEP1"
tar -C "$LT" --exclude=__pycache__ -cf - . | tar -C "$STEP1" -xf - || die "copy of the launch tree failed"
tar -C "$STEP1" -xf "$OV" || die "overlay failed"
echo "$C" > "$STEP1.commit"
python3 -I "$HERE/tree_check.py" "$STEP1" "$MAN" > "$OUT.check1.txt" 2>&1; rc=$?
tail -1 "$OUT.check1.txt"
[ "$rc" = 0 ] || die "step-1 blob check rc $rc (see $OUT.check1.txt; the copy $STEP1 is kept for inspection)"
bash "$STEP1/stack/ops/r9e2_read/r9e2_make_read_tree.sh" "$STEP1" "$KR" "$OUT" || die "r9e2_make_read_tree.sh failed (the copy $STEP1 is kept)"
[ -d "$OUT/stack" ] && [ -f "$OUT/stack/ops/r9e3_read/r9e3_roll.sh" ] && [ -f "$OUT/stack/scripts/r9_e3_verdict.py" ] || die "the read tree lacks the E3 roll / judge"
python3 -I "$HERE/tree_check.py" "$OUT" "$MAN" > "$OUT.check2.txt" 2>&1; rc=$?
tail -1 "$OUT.check2.txt"
[ "$rc" = 0 ] || die "read-tree blob check rc $rc: the FlyWheels packages are not in stack/ or taniteval/, so this is a real mismatch (see $OUT.check2.txt)"
echo "$C" > "$OUT.commit"
printf 'read tree %s\ncommit %s\nbuilt %s from launch tree %s (__pycache__ excluded) + overlay %s + kit_pkgs %s\nblob check vs git ls-tree -r %s -- stack taniteval: %s\n' \
  "$OUT" "$C" "$(date -u +%FT%TZ)" "$LT" "$OV" "$KR" "$C" "$(tail -1 "$OUT.check2.txt")" > "$OUT.provenance"
SZ="$(du -sb "$STEP1" | cut -f1)"
rm -rf -- "$STEP1" "$STEP1.commit" && echo "DELETED $SZ B $STEP1 (step-1 copy; the read tree holds the same files)"
echo "ZZE3TREE-BUILT $OUT commit $C"
