#!/usr/bin/env bash
# restore_tree_thor.sh <commit40> <thor dest dir> -- MM 4a3d05, 2026-12-04. Recreates a deleted launch tree on Thor as the exact git export
# (stack + taniteval) of <commit>, blob-verified per file with `git hash-object --no-filters`. Refuses if <dest> exists. Writes <dest>/.restored.
set -u
export PATH="/usr/bin:/bin:$PATH"
C="${1:?commit40}"; DEST="${2:?thor dest}"; [ ${#C} = 40 ] || { echo "need a 40-hex commit"; exit 2; }
M=C:/Users/Admin/tanitad-push
TH="ssh -o ConnectTimeout=20 tanitad-thor-wifi"
W=C:/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/4a3d05c7-0ead-4eba-a77c-659814aeb9bf/scratchpad/restore_${C:0:12}
mkdir -p "$W"
git -C $M cat-file -e "$C^{commit}" || { echo "commit not in the mirror"; exit 2; }
$TH "test -e '$DEST'" < /dev/null && { echo "REFUSED: $DEST exists"; exit 3; }
git -C $M ls-tree -r $C -- stack taniteval | awk -F'\t' '$1 ~ /^100(644|755) blob /{split($1,a," "); print a[3] "\t" $2}' > "$W/want.tsv"
OTHER=$(git -C $M ls-tree -r $C -- stack taniteval | awk -F'\t' '$1 !~ /^100(644|755) blob /' | wc -l)
N=$(wc -l < "$W/want.tsv"); echo "files $N (other entries $OTHER)"
git -C $M -c core.autocrlf=false archive --format=tar $C stack taniteval | $TH "mkdir -p '$DEST' && tar -x -C '$DEST'" || { echo "ship failed"; exit 4; }
cut -f2 "$W/want.tsv" | $TH "cd '$DEST' && git hash-object --no-filters --stdin-paths" > "$W/got.txt"
cut -f1 "$W/want.tsv" > "$W/want_sha.txt"
NE=$($TH "find '$DEST' -type f | wc -l" < /dev/null)
if cmp -s "$W/want_sha.txt" "$W/got.txt" && [ "$NE" = "$N" ]; then
  printf '%s\n' "restored $(date -u +%FT%TZ) by the MM (session 4a3d05) as the git export (stack + taniteval) of $C, $N files blob-verified." \
    "Why: this launch tree had been deleted; refcv8-r101-s0's argv names --join-defect-masks inside it, and the E3 read's R8 roll aborted on the missing file." | $TH "cat > '$DEST/.restored'"
  echo "ZZRESTORE-OK $C $N files (Thor count $NE) -> $DEST"
else
  echo "ZZRESTORE-MISMATCH want $N got $(wc -l < "$W/got.txt") Thor files $NE"; exit 5
fi
