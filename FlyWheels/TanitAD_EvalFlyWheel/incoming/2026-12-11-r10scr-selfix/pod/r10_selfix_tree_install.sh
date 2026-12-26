#!/bin/bash
# r10_selfix_tree_install.sh [--dry] -- MM ACTION (pod, CPU, no GPU). Builds the SELFIX read's code tree: the R10-SCR arm tree (tree_r10_r10scr_3ef9b2a93ecb, installed by
# r10_tree_install.sh and verified against git blobs) PLUS exactly ONE patched file, stack/tanitad/refs/refcv10_scorer.py, as a SEPARATE tree tree_r10_r10scr_3ef9b2a93ecb_selfix
# (ONE tree for both arms: the mode is the TANITAD_R10_EVAL_RANK value of each arm's run). Same logic as r10_attr_tree_install.sh with the selfix payload.
#   Needs: the arm tree; the patched file at $K/selfix_payload/refcv10_scorer.py (payload/refcv10_scorer.py of this kit); the sha256 list of every arm-tree file $K/r10_selfix_tree_sha256.tsv
#          (thor/r10scr_selfix_tree_sha256.tsv of this kit: sha256 of every file at the launch commit, from the git mirror; identical to the attribution kit's list).
#   Verifies: the payload equals the recorded sha256 AND git blob; every arm-tree file the new tree holds equals its listed sha256 EXCEPT the patched file, which equals the payload's sha256;
#             the new tree holds exactly the listed files plus TREE_COMMIT.txt (no extra, none missing). Builds in a temp dir beside the target and renames it into place only after
#             the whole list verified; REFUSES if the target exists. The arm tree is never modified. Nothing is deleted (a failed build's temp dir is named in the refusal).
# Markers: ZZREFUSE_<why> | ZZR10SELFIXTREE_OK files=<n> | ZZR10SELFIXTREE_DRY_END
set -u
DRY=0; [ "${1:-}" = --dry ] && DRY=1
PK=/workspace/r8ns/x2x3kit; K=$PK/r10
export SELFIX_ARM=${SELFIX_ARM:-sv}                          # the tree is the same for both arms; the env file only needs a valid arm to be sourced
. $K/r10_env_selfix.sh
[ -n "$R10_TREE_COMMIT" ] || { echo "ZZREFUSE_no_arm_tree_commit r10scr has no pinned launch commit in pod/r10_env.sh"; exit 9; }
SRC=$R10_ARM_TREE; TARGET=$R10TREE; PAY=${PAY:-$K/selfix_payload/refcv10_scorer.py}; LIST=${LIST:-$K/r10_selfix_tree_sha256.tsv}; REL=$R10_SELFIX_PATCH_FILE
[ ! -e "$TARGET" ] || { echo "ZZREFUSE_target_exists $TARGET (never overwritten; the MM decides)"; exit 10; }
TC=$(awk 'NR==1{print $1}' $SRC/TREE_COMMIT.txt 2>/dev/null)
{ [ -n "$TC" ] && [ "$TC" = "$R10_TREE_COMMIT" ]; } || { echo "ZZREFUSE_arm_tree $SRC/TREE_COMMIT.txt first field '$TC' != pinned $R10_TREE_COMMIT (install the arm tree first: r10_tree_install.sh r10scr <commit>)"; exit 10; }
[ -s "$PAY" ] || { echo "ZZREFUSE_no_payload $PAY"; exit 10; }
[ -s "$LIST" ] || { echo "ZZREFUSE_no_sha256_list $LIST"; exit 10; }
PSHA=$(sha256sum "$PAY" | cut -c1-64); PBLOB=$( { printf 'blob %s\0' "$(stat -c %s "$PAY")"; cat "$PAY"; } | sha1sum | cut -c1-40 )
[ "$PSHA" = "$R10_SELFIX_PATCH_SHA256" ] || { echo "ZZREFUSE_payload_sha256 $PAY is $PSHA, want $R10_SELFIX_PATCH_SHA256"; exit 10; }
[ "$PBLOB" = "$R10_SELFIX_PATCH_BLOB" ] || { echo "ZZREFUSE_payload_blob $PAY blob $PBLOB, want $R10_SELFIX_PATCH_BLOB"; exit 10; }
N=$(wc -l < "$LIST")
grep -q " $REL\$" "$LIST" || { echo "ZZREFUSE_patch_file_not_in_list $REL"; exit 10; }
echo "r10_selfix_tree_install src=$SRC target=$TARGET payload=$PAY files=$N patched=$REL dry=$DRY"
if [ $DRY = 1 ]; then echo "DRY_PLAN: copy $SRC to $TARGET.tmp.\$\$, overwrite $REL with the payload, verify $N sha256 (patched file = payload), exact file set, write TREE_COMMIT.txt, rename into place"; echo "ZZR10SELFIXTREE_DRY_END"; exit 0; fi
TMP=$TARGET.tmp.$$
cp -a "$SRC" "$TMP" || { echo "ZZREFUSE_copy $SRC -> $TMP (partial build left; remove it by that literal path when done)"; exit 11; }
cp "$PAY" "$TMP/$REL" || { echo "ZZREFUSE_patch_copy $TMP/$REL (partial build left at $TMP)"; exit 11; }
bad=0; n=0
while read -r sha rel; do
  f=$TMP/$rel
  if [ ! -f "$f" ]; then echo "ZZREFUSE_tree_missing $rel"; bad=$((bad+1)); [ $bad -ge 5 ] && break; continue; fi
  got=$(sha256sum "$f" | cut -c1-64)
  want=$sha; [ "$rel" = "$REL" ] && want=$R10_SELFIX_PATCH_SHA256
  if [ "$got" != "$want" ]; then echo "ZZREFUSE_tree_sha256 $rel want=$want got=$got"; bad=$((bad+1)); [ $bad -ge 5 ] && break; continue; fi
  n=$((n+1))
done < "$LIST"
[ $bad = 0 ] && [ $n = $N ] || { echo "ZZREFUSE_tree_not_verified bad=$bad verified=$n/$N; partial build left at $TMP (nothing installed; remove it by that literal path when done)"; exit 11; }
EXTRA=$(find "$TMP" -type f ! -name TREE_COMMIT.txt | wc -l)
[ "$EXTRA" = "$N" ] || { echo "ZZREFUSE_tree_extra_files found=$EXTRA expected=$N in $TMP"; exit 11; }
printf '%s selfix tree: the arm tree %s plus ONE patched file %s (git blob %s, sha256 %s); built %s by r10_selfix_tree_install.sh for the R10-SCR-SELFIX read (both arms)\n' "$R10_TREE_COMMIT" "$SRC" "$REL" "$R10_SELFIX_PATCH_BLOB" "$R10_SELFIX_PATCH_SHA256" "$(date -u +%FT%TZ)" > "$TMP/TREE_COMMIT.txt"
mv "$TMP" "$TARGET" || { echo "ZZREFUSE_rename $TMP -> $TARGET"; exit 11; }
echo "ZZR10SELFIXTREE_OK files=$N target=$TARGET"
