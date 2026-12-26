#!/bin/bash
# r10_batt_install.sh <arm> [--dry] -- MM ACTION (pod, CPU, no GPU). MM ruling D8(e): installs the arm's PER-ARM BATTERY CODE DIR $C/batt_r10_<arm>_<c12>,
# i.e. /home/nvidia/r8ns/code/batt_r10_<arm>_<c12>: a copy of $C/batt (the dir R8_BATTERY_CODE names in x2x3_env.sh) whose ONE changed file is
# refcv8_eval_remap_devbox.json = a BYTE COPY of the arm's recorded eval override ($R10TREE/$R10_OVERRIDE_REL; R10-SCR: stack/ops/refcv8nt_eval_remap_thor.json, the file its
# launch gate's G-EVAL.json records as overrides_file). Why: the bridge's r8_repoint.configure_env() FORCES REFCV7_REMAP_OVERRIDES to <R8_BATTERY_CODE>/refcv8_eval_remap_devbox.json
# and refuses a disagreeing REFCV6_*; a REFCV6_REMAP_OVERRIDES export therefore cannot work.
#   Refuses: ZZREFUSE_bad_arm | ZZREFUSE_no_arm_tree_commit | ZZREFUSE_arm_tree (tree or its TREE_COMMIT.txt missing / not the pinned commit) | ZZREFUSE_no_override_file (the tree's override file missing)
#            | ZZREFUSE_batt_base (the base dir lacks r8_repoint.py or the json) | ZZREFUSE_target_exists (never overwritten) | ZZREFUSE_batt_verify (cmp / sha256 / other-files check) | ZZREFUSE_rename
# Builds in a temp dir beside the target, verifies, writes BATT_ORIGIN.txt, renames into place. Nothing is deleted (a failed build's temp dir is named in the refusal). Marker: ZZR10BATT_OK.
set -u
ARM=${1:-}; DRY=0; [ "${2:-}" = --dry ] && DRY=1
case "$ARM" in r10bev|r10scr|r10wps) ;; *) echo "ZZREFUSE_bad_arm '$ARM' (usage: r10_batt_install.sh <r10bev|r10scr|r10wps> [--dry])"; exit 9;; esac
export R10_ARM=$ARM
PK=/workspace/r8ns/x2x3kit; K=$PK/r10
unset R10_EQ_A1XC
. $K/r10_env.sh
[ -n "$R10_TREE_COMMIT" ] || { echo "ZZREFUSE_no_arm_tree_commit $ARM has no pinned launch commit in pod/r10_env.sh (the MM pins it; D8)"; exit 9; }
SRC=$R10_BATT_BASE; TARGET=$R10_BATT; OVF=$R10TREE/$R10_OVERRIDE_REL; JSON=refcv8_eval_remap_devbox.json
TC=$(awk 'NR==1{print $1}' $R10TREE/TREE_COMMIT.txt 2>/dev/null)
{ [ -n "$TC" ] && [ "$TC" = "$R10_TREE_COMMIT" ]; } || { echo "ZZREFUSE_arm_tree $R10TREE/TREE_COMMIT.txt first field '$TC' != pinned $R10_TREE_COMMIT (install the tree first: pod/r10_tree_install.sh)"; exit 10; }
{ [ -n "$R10_OVERRIDE_REL" ] && [ -s "$OVF" ]; } || { echo "ZZREFUSE_no_override_file '$OVF' (the arm's recorded eval override is missing in the tree)"; exit 10; }
{ [ -s "$SRC/r8_repoint.py" ] && [ -s "$SRC/$JSON" ]; } || { echo "ZZREFUSE_batt_base $SRC lacks r8_repoint.py or $JSON"; exit 10; }
[ ! -e "$TARGET" ] || { echo "ZZREFUSE_target_exists $TARGET (never overwritten; the MM decides)"; exit 10; }
echo "r10_batt_install arm=$ARM commit=$R10_TREE_COMMIT base=$SRC target=$TARGET override=$OVF dry=$DRY"
if [ $DRY = 1 ]; then echo "DRY_PLAN: copy $SRC -> $TARGET.tmp.\$\$, overwrite $JSON with a byte copy of $OVF, verify (cmp json; sha256 r8_repoint.py; every other file equal), write BATT_ORIGIN.txt, rename into place"; echo "ZZR10BATT_DRY_END"; exit 0; fi
TMP=$TARGET.tmp.$$
mkdir -p "$TMP" && cp -r "$SRC/." "$TMP/" && cp "$OVF" "$TMP/$JSON" || { echo "ZZREFUSE_batt_verify copy failed; partial build left at $TMP (nothing installed; remove it by that literal path when done)"; exit 11; }
bad=0
cmp -s "$TMP/$JSON" "$OVF" || { echo "ZZREFUSE_batt_verify $TMP/$JSON is not byte-equal to $OVF"; bad=1; }
S1=$(sha256sum "$SRC/r8_repoint.py" | cut -c1-64); S2=$(sha256sum "$TMP/r8_repoint.py" | cut -c1-64)
[ -n "$S1" ] && [ "$S1" = "$S2" ] || { echo "ZZREFUSE_batt_verify r8_repoint.py sha256 differs ($S1 vs $S2)"; bad=1; }
nsrc=0
while IFS= read -r rel; do
  [ -n "$rel" ] || continue
  case "$rel" in */__pycache__/*|"./$JSON") continue;; esac
  nsrc=$((nsrc+1))
  cmp -s "$SRC/$rel" "$TMP/$rel" || { echo "ZZREFUSE_batt_verify $rel differs from $SRC"; bad=1; }
done < <(cd "$SRC" && find . -type f | sort)
nnew=$(cd "$TMP" && find . -type f ! -path '*/__pycache__/*' ! -name "$JSON" | wc -l)
[ "$nsrc" = "$nnew" ] || { echo "ZZREFUSE_batt_verify file count $nnew != $nsrc in the base"; bad=1; }
[ $bad = 0 ] || { echo "ZZREFUSE_batt_verify build failed; partial build left at $TMP (nothing installed; remove it by that literal path when done)"; exit 11; }
printf 'source_dir %s\nr8_repoint_sha256 %s\noverride_file %s\noverride_tree_commit %s\ninstalled %s by r10_batt_install.sh for %s (MM ruling D8e)\n' "$SRC" "$S1" "$OVF" "$R10_TREE_COMMIT" "$(date -u +%FT%TZ)" "$ARM" > "$TMP/BATT_ORIGIN.txt"
mv "$TMP" "$TARGET" || { echo "ZZREFUSE_rename $TMP -> $TARGET"; exit 11; }
echo "ZZR10BATT_OK $ARM $R10_TREE_COMMIT target=$TARGET"
