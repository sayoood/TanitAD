#!/bin/bash
# r10_tree_install.sh <arm> <commit40> [--dry] -- MM ACTION (pod, CPU, no GPU). Installs the arm's LAUNCH-COMMIT code tree (MM ruling D8) as $C/tree_r10_<arm>_<c12>,
# i.e. /home/nvidia/r8ns/code/tree_r10_<arm>_<c12>: the same subset as code/tree (stack/ minus experiments, taniteval/ minus results, 5 FlyWheels code/input dirs) + TREE_COMMIT.txt.
#   Sources: $STAGE/{stack,taniteval} (arrive by the podxfer L group thor/<arm>_tree_items.tsv); the FlyWheels pieces come from $STAGE/FlyWheels if shipped, else from the
#   installed old tree $C/tree/FlyWheels (historical, immutable dirs -- the blob check below decides whether that is legitimate; a mismatch REFUSES, it never installs).
#   Verifies EVERY installed file against the git blob list $K/r10_tree_blobs_<arm>.tsv (thor/<arm>_tree_blobs.tsv, copied there by the MM): sha1("blob <size>\0<bytes>").
#   Builds in a temp dir beside the target and renames it into place only after the whole list verified; REFUSES if the target exists (never overwrites a tree).
# Markers: ZZREFUSE_<why> | ZZR10TREE_OK <arm> <commit> files=<n> | DRY_* lines.   Nothing else is written; no tree is deleted (a failed build's temp dir is named in the refusal).
set -u
ARM=${1:-}; COMMIT=${2:-}; DRY=0; [ "${3:-}" = --dry ] && DRY=1
case "$ARM" in r10bev|r10scr|r10wps) ;; *) echo "ZZREFUSE_bad_arm '$ARM' (usage: r10_tree_install.sh <arm> <commit40> [--dry])"; exit 9;; esac
export R10_ARM=$ARM
PK=/workspace/r8ns/x2x3kit; K=$PK/r10
. $K/r10_env.sh
[ -n "$R10_TREE_COMMIT" ] || { echo "ZZREFUSE_no_arm_tree_commit $ARM has no pinned launch commit in pod/r10_env.sh (the MM pins it; D8)"; exit 9; }
[ "$COMMIT" = "$R10_TREE_COMMIT" ] || { echo "ZZREFUSE_commit_not_pinned '$COMMIT' != pinned $R10_TREE_COMMIT"; exit 9; }
TARGET=$R10TREE; C12=${COMMIT:0:12}; STAGE=${STAGE:-/workspace/r8ns/nt/r10tree_stage/${ARM}_$C12}; BLOBS=${BLOBS:-$K/r10_tree_blobs_$ARM.tsv}; OLD=$C/tree
[ ! -e "$TARGET" ] || { echo "ZZREFUSE_target_exists $TARGET (never overwritten; the MM decides)"; exit 10; }
[ -s "$BLOBS" ] || { echo "ZZREFUSE_no_blob_list $BLOBS (copy thor/${ARM}_tree_blobs.tsv there)"; exit 10; }
N=$(wc -l < "$BLOBS")
echo "r10_tree_install arm=$ARM commit=$COMMIT target=$TARGET stage=$STAGE blobs=$N dry=$DRY"
[ -d "$STAGE/stack" ] && [ -d "$STAGE/taniteval" ] || { echo "ZZREFUSE_stage_missing $STAGE/{stack,taniteval} (podxfer group R10${ARM#r10}T not done?)"; exit 10; }
if [ $DRY = 1 ]; then echo "DRY_PLAN: build $TARGET.tmp.\$\$ from $STAGE (+ FlyWheels from $STAGE or $OLD), verify $N blobs, write TREE_COMMIT.txt, rename into place"; echo "ZZR10TREE_DRY_END"; exit 0; fi
TMP=$TARGET.tmp.$$; mkdir -p "$TMP" || { echo "ZZREFUSE_mkdir $TMP"; exit 10; }
bad=0; n=0
while read -r sha rel; do
  case "$rel" in FlyWheels/*) src=$STAGE/$rel; [ -f "$src" ] || src=$OLD/$rel;; *) src=$STAGE/$rel;; esac
  if [ ! -f "$src" ]; then echo "ZZREFUSE_tree_missing $rel (looked in $src)"; bad=$((bad+1)); [ $bad -ge 5 ] && break; continue; fi
  got=$( { printf 'blob %s\0' "$(stat -c %s "$src")"; cat "$src"; } | sha1sum | cut -c1-40 )
  if [ "$got" != "$sha" ]; then echo "ZZREFUSE_tree_blob $rel want=$sha got=$got (src $src)"; bad=$((bad+1)); [ $bad -ge 5 ] && break; continue; fi
  mkdir -p "$TMP/$(dirname "$rel")" && cp "$src" "$TMP/$rel" || { echo "ZZREFUSE_copy $rel"; bad=$((bad+1)); break; }
  n=$((n+1))
done < "$BLOBS"
[ $bad = 0 ] && [ $n = $N ] || { echo "ZZREFUSE_tree_not_verified bad=$bad installed=$n/$N; partial build left at $TMP (nothing installed; remove it by that literal path when done)"; exit 11; }
EXTRA=$(find "$TMP" -type f | wc -l)
[ "$EXTRA" = "$N" ] || { echo "ZZREFUSE_tree_extra_files found=$EXTRA expected=$N in $TMP"; exit 11; }
printf '%s git archive copy; subset: stack taniteval[-results] + 5 NavSim code/input dirs; stack/experiments excluded; installed %s by r10_tree_install.sh from %s for %s (MM ruling D8)\n' "$COMMIT" "$(date -u +%FT%TZ)" "$STAGE" "$ARM" > "$TMP/TREE_COMMIT.txt"
mv "$TMP" "$TARGET" || { echo "ZZREFUSE_rename $TMP -> $TARGET"; exit 11; }
echo "ZZR10TREE_OK $ARM $COMMIT files=$N target=$TARGET"
