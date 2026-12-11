#!/bin/bash
# ship_wp10.sh <commit40> [outdir] -- MM ACTION (dev box, Git bash). Builds the WP10 tools tree from `git archive` of stack/ (minus stack/experiments) at <commit40>,
# plus its git blob list, for the MM to scp to Thor. Run inside a git repo (or set REPO=<path>). Nothing is pushed, nothing is deleted.
#   outdir/wp10_tools_<c12>.tar        stack/** + TREE_COMMIT.txt (the 40-char commit first)
#   outdir/wp10_tools_blobs_<c12>.tsv  "<git blob sha1> <relpath>" per archived file (sorted); thor/r10s3_wp10_chain.sh verifies EVERY file against it
# The archive is built with core.autocrlf=false and then EXTRACTED to a scratch dir inside outdir and checked blob-by-blob against git (export-ignore / export-subst / filters
# would silently change a file), so a bad tar is refused here, not on Thor. Markers: ZZSHIP_OK <c12> files=<n> | ZZSHIP_REFUSE_<why>.
set -u
C=${1:-}; OUT=${2:-.}; REPO=${REPO:-.}
case "$C" in [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]*) [ ${#C} = 40 ] || { echo "ZZSHIP_REFUSE_commit_not_40 '$C'"; exit 9; };; *) echo "ZZSHIP_REFUSE_usage ship_wp10.sh <commit40> [outdir]"; exit 9;; esac
G="git -C $REPO -c core.autocrlf=false"
$G cat-file -e "$C^{commit}" 2>/dev/null || { echo "ZZSHIP_REFUSE_no_such_commit $C"; exit 10; }
C12=${C:0:12}; mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd) || exit 10
TAR=$OUT/wp10_tools_$C12.tar; TSV=$OUT/wp10_tools_blobs_$C12.tsv; SCR=$OUT/.wp10_ship_scratch_$$
for f in "$TAR" "$TSV"; do [ ! -e "$f" ] || { echo "ZZSHIP_REFUSE_target_exists $f"; exit 10; }; done
$G ls-tree -r "$C" stack > "$SCR.ls" || { echo "ZZSHIP_REFUSE_ls_tree"; exit 10; }
if awk '$1=="120000"||$2!="blob"{bad=1} END{exit !bad}' "$SCR.ls"; then echo "ZZSHIP_REFUSE_symlink_or_submodule_in_stack"; rm -f "${SCR:?}.ls"; exit 10; fi
awk -F'\t' '{split($1,a," "); print a[3] " " $2}' "$SCR.ls" | grep -v '^[0-9a-f]* stack/experiments/' | LC_ALL=C sort -k2 > "$TSV"
N=$(wc -l < "$TSV"); [ "$N" -gt 0 ] || { echo "ZZSHIP_REFUSE_empty_list"; exit 10; }
mkdir "$SCR" || exit 10
$G archive --format=tar "$C" stack ':(exclude)stack/experiments' | tar -x -C "$SCR" || { echo "ZZSHIP_REFUSE_archive"; exit 11; }
bad=0
while read -r sha rel; do
  [ -f "$SCR/$rel" ] || { echo "ZZSHIP_REFUSE_missing_in_archive $rel"; bad=1; break; }
  [ "$(git -C "$REPO" hash-object --no-filters "$SCR/$rel")" = "$sha" ] || { echo "ZZSHIP_REFUSE_blob_differs $rel"; bad=1; break; }
done < "$TSV"
[ $bad = 0 ] && [ "$(find "$SCR" -type f | wc -l)" = "$N" ] || { echo "ZZSHIP_REFUSE_archive_not_verified (scratch kept: $SCR)"; exit 11; }
printf '%s git archive copy; stack/ minus stack/experiments; shipped %s by ship_wp10.sh for r10s3_wp10_chain.sh\n' "$C" "$(date -u +%FT%TZ)" > "$SCR/TREE_COMMIT.txt"
tar -cf "$TAR" -C "$SCR" stack TREE_COMMIT.txt || { echo "ZZSHIP_REFUSE_tar"; exit 11; }
rm -rf "${SCR:?}" "${SCR:?}.ls"      # the script's own scratch (verified copy), literal path
echo "tar=$TAR $(stat -c %s "$TAR") bytes md5=$(md5sum "$TAR" | cut -c1-32)"; echo "blobs=$TSV md5=$(md5sum "$TSV" | cut -c1-32)"
echo "ZZSHIP_OK $C12 files=$N"
