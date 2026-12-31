#!/usr/bin/env bash
# a1x_ship_thor.sh <commit40> -- MM 4a3d05, 2026-12-04. Ships the A1X-C launch tree (stack + taniteval of <commit>) to a Thor SIDE dir
# /home/nvidia/r8ns/nt/launch_tree_<c12> and the four a1x tools to /home/nvidia/r8ns/nt/a1x_tools_<c12>/, then blob-verifies every file on Thor
# with `git hash-object --no-filters`. Copies only: no lock, no GPU, nothing replaced (nt/launch_tree stays A1's tree until the chain start).
set -u
export PATH="/usr/bin:/bin:$PATH"
C="${1:?commit40}"; [ ${#C} = 40 ] || { echo "need a 40-hex commit"; exit 2; }
C12=${C:0:12}
M=C:/Users/Admin/tanitad-push
TH="ssh -o ConnectTimeout=20 tanitad-thor-wifi"
NT=/home/nvidia/r8ns/nt
SIDE=$NT/launch_tree_$C12
TOOLS=$NT/a1x_tools_$C12
TP=FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-03-a1x-build/tools
W=C:/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/4a3d05c7-0ead-4eba-a77c-659814aeb9bf/scratchpad/a1xship_$C12
mkdir -p "$W"
git -C $M cat-file -e "$C^{commit}" || { echo "commit not in the mirror"; exit 2; }
$TH "test -e $SIDE || test -e $TOOLS" < /dev/null && { echo "REFUSED: $SIDE or $TOOLS already exists"; exit 3; }
# want-lists: tree files (regular + executable blobs only) and the tools
git -C $M ls-tree -r $C -- stack taniteval | awk -F'\t' '$1 ~ /^100(644|755) blob /{split($1,a," "); print a[3] "\t" $2}' > "$W/tree_want.tsv"
git -C $M ls-tree -r $C -- stack taniteval | awk -F'\t' '$1 !~ /^100(644|755) blob /' > "$W/tree_other.tsv"
NT_FILES=$(wc -l < "$W/tree_want.tsv"); echo "tree files $NT_FILES (other entries $(wc -l < "$W/tree_other.tsv"))"
: > "$W/tools_want.tsv"
for t in a1x_chain.sh a1x_stage.sh a1x_r2_check.py a1x_r3_check.py; do
  printf '%s\t%s\n' "$(git -C $M rev-parse "$C:$TP/$t")" "$t" >> "$W/tools_want.tsv"
done
# ship (git archive; autocrlf off so Thor gets the blob bytes)
git -C $M -c core.autocrlf=false archive --format=tar $C stack taniteval | $TH "mkdir -p $SIDE && tar -x -C $SIDE" || { echo "tree ship failed"; exit 4; }
git -C $M -c core.autocrlf=false archive --format=tar --prefix=x/ $C "$TP" | $TH "mkdir -p $TOOLS && tar -x -C $TOOLS --strip-components=6 && chmod +x $TOOLS/a1x_chain.sh $TOOLS/a1x_stage.sh" || { echo "tools ship failed"; exit 4; }
# verify on Thor, blob by blob
cut -f2 "$W/tree_want.tsv" | $TH "cd $SIDE && git hash-object --no-filters --stdin-paths" > "$W/tree_got.txt"
cut -f1 "$W/tree_want.tsv" > "$W/tree_want_sha.txt"
cut -f2 "$W/tools_want.tsv" | $TH "cd $TOOLS && git hash-object --no-filters --stdin-paths" > "$W/tools_got.txt"
cut -f1 "$W/tools_want.tsv" > "$W/tools_want_sha.txt"
NE=$($TH "find $SIDE -type f | wc -l" < /dev/null)
if cmp -s "$W/tree_want_sha.txt" "$W/tree_got.txt" && cmp -s "$W/tools_want_sha.txt" "$W/tools_got.txt" && [ "$NE" = "$NT_FILES" ]; then
  echo "$C $NT_FILES files blob-verified $(date -u +%FT%TZ)" | $TH "cat > $SIDE/.verified"
  echo "ZZA1XSHIP-OK $C tree $NT_FILES files (Thor count $NE) + 4 tools blob-verified -> $SIDE , $TOOLS"
else
  echo "ZZA1XSHIP-MISMATCH tree want $(wc -l < "$W/tree_want_sha.txt") got $(wc -l < "$W/tree_got.txt") Thor files $NE; tools $(wc -l < "$W/tools_got.txt")"; exit 5
fi
