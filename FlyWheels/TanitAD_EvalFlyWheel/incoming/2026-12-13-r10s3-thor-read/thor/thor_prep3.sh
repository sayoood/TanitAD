# DERIVED FOR THE S3 READS ON THOR by code/build_thor_s3_scripts.py from 2026-12-13-thor-navtest-read/thor/thor_prep.sh (git blob fbcb4e9d72f2f32c8833bbc9fd72b0f915a6d231; named, counted edits; see EDITS there). Do not hand-edit.
# The source text below is kept as it was except those edits; remaining mentions of the pod / B_POD / R10-BEV / A1 in comments are history, not behaviour.
# thor_prep.sh -- SOURCE after thor_common.sh + thor_queue.sh. The pod kit needed four MM actions before an arm read (r10_tree_install.sh, r10_batt_install.sh, mk_r10_md5.sh --write, the podxfer
# copy of the run). On Thor the run dir is already on this disk, so the other three become IDEMPOTENT steps of the runner itself (bash + cp + sha1sum + md5sum; no python, no GPU):
#   tp_pin    the pinned launch commit equals `export COMMIT=` of the run's own manifest (runs.d/<run>.env)            refuses ZZREFUSE_arm_tree_pin
#   tp_tree   installs $THOR_TREE from the kit's tarball (trees/<arm>_<c12>.tar.gz), every extracted file verified against the git blob list (blobs/<arm>_tree_blobs.tsv)
#             refuses ZZREFUSE_no_tree_tar | ZZREFUSE_tree_tar_sha | ZZREFUSE_tree_blob | ZZREFUSE_tree_extra_files | ZZREFUSE_arm_tree (a tree is never overwritten)
#   tp_batt   installs $THOR_BATT = a copy of $C/batt whose ONE changed file is refcv8_eval_remap_devbox.json = a byte copy of the tree's override (MM D8e)  refuses ZZREFUSE_arm_batt
#   tp_md5    writes $THOR_MD5L (md5sum of THIS disk's ckpt_ema_21837.pt and config.json) and cross-checks the one banked md5 that exists: A1X-C = the sealed pod read's ckpt_md5 ($A1XC_CKPT_MD5),
#             R10-WPS = STOPPED.json's own md5 map; R10-BEV has none (the run is still training): its md5 is RECORDED, and the launcher stamps it (--ckpt-md5)   refuses ZZREFUSE_md5_pair
# DRY prints each plan as DRY_PREP and never writes; downstream checks that need the installed tree then print DRY_ASSUME instead of refusing (TP_PLANNED=1).
TP_PLANNED=0
tp_pin() {
  [ -n "$THOR_TREE_COMMIT" ] || { refuse ZZREFUSE_no_arm_tree_commit "$THOR_JOB has no pinned launch commit in thor/thor_env.sh (the MM pins it; D8)" 10; return 0; }
  local c; c=$(sed -n 's/^export COMMIT=\([0-9a-f]\{40\}\).*/\1/p' "$THOR_RUNENV" 2>/dev/null | head -1)
  { [ -n "$c" ] && [ "$c" = "$THOR_TREE_COMMIT" ]; } || refuse ZZREFUSE_arm_tree_pin "pinned $THOR_TREE_COMMIT != 'export COMMIT=' '$c' of $THOR_RUNENV (the run was launched from another commit: the MM re-pins)" 10
}
tp_tree() {
  local c12=${THOR_TREE_COMMIT:0:12} tar=$THOR_KIT/trees/${THOR_JOB}_${THOR_TREE_COMMIT:0:12}.tar.gz blobs=$THOR_KIT/blobs/${THOR_JOB}_${THOR_TREE_COMMIT:0:12}_tree_blobs.tsv tc
  tc=$(awk 'NR==1{print $1}' "$THOR_TREE/TREE_COMMIT.txt" 2>/dev/null)
  if [ "$tc" = "$THOR_TREE_COMMIT" ]; then echo "INFO tree: $THOR_TREE already installed at $tc (skip)"; return 0; fi
  [ ! -e "$THOR_TREE" ] || { refuse ZZREFUSE_arm_tree "$THOR_TREE exists but TREE_COMMIT.txt first field '$tc' != pinned $THOR_TREE_COMMIT (never overwritten; the MM decides)" 10; return 0; }
  [ -s "$tar" ] && [ -s "$tar.sha256" ] || { refuse ZZREFUSE_no_tree_tar "$tar (+ .sha256; dev/thor_tree_pack.sh builds it, the MM copies it into the kit's trees/)" 10; return 0; }
  [ -s "$blobs" ] || { refuse ZZREFUSE_no_tree_tar "$blobs" 10; return 0; }
  if [ $DRY = 1 ]; then TP_PLANNED=1; echo "DRY_PREP tree: sha256-check $tar, extract to $THOR_TREE.tmp.<pid>, verify $(wc -l < "$blobs") files by git blob sha1, write TREE_COMMIT.txt, rename to $THOR_TREE"; return 0; fi
  local want got tmp=$THOR_TREE.tmp.$$ n=0 bad=0 sha rel N f
  want=$(cut -c1-64 "$tar.sha256"); got=$(sha256sum "$tar" | cut -c1-64)
  [ "$want" = "$got" ] || { echo "ZZREFUSE_tree_tar_sha $tar want=$want got=$got"; exit 11; }
  mkdir -p "$tmp" && tar -xzf "$tar" -C "$tmp" || { echo "ZZREFUSE_tree_blob extract failed; partial build left at $tmp (remove it by that literal path)"; exit 11; }
  N=$(wc -l < "$blobs")
  while read -r sha rel; do
    f=$tmp/$rel
    [ -f "$f" ] || { echo "ZZREFUSE_tree_blob missing $rel"; bad=$((bad+1)); [ $bad -ge 5 ] && break; continue; }
    got=$( { printf 'blob %s\0' "$(stat -c %s "$f")"; cat "$f"; } | sha1sum | cut -c1-40 )
    [ "$got" = "$sha" ] || { echo "ZZREFUSE_tree_blob $rel want=$sha got=$got"; bad=$((bad+1)); [ $bad -ge 5 ] && break; continue; }
    n=$((n+1))
  done < "$blobs"
  { [ $bad = 0 ] && [ $n = "$N" ]; } || { echo "ZZREFUSE_tree_blob bad=$bad verified=$n/$N; partial build left at $tmp (nothing installed; remove it by that literal path)"; exit 11; }
  f=$(find "$tmp" -type f | wc -l); [ "$f" = "$N" ] || { echo "ZZREFUSE_tree_extra_files found=$f expected=$N in $tmp"; exit 11; }
  printf '%s git archive copy; subset: stack taniteval[-experiments,-results] + 5 NavSim code/input dirs; installed %s by thor_prep.sh from %s for %s (MM ruling D8, Thor port)\n' "$THOR_TREE_COMMIT" "$(date -u +%FT%TZ)" "$tar" "$THOR_JOB" > "$tmp/TREE_COMMIT.txt"
  mv "$tmp" "$THOR_TREE" || { echo "ZZREFUSE_arm_tree rename $tmp -> $THOR_TREE"; exit 11; }
  echo "ZZTHORTREE_OK $THOR_JOB $THOR_TREE_COMMIT files=$N"
}
tp_batt() {
  local ovf=$THOR_TREE/$THOR_OVERRIDE_REL json=refcv8_eval_remap_devbox.json src=$THOR_BATT_BASE tmp=$THOR_BATT.tmp.$$ bad=0 s1 s2 rel nsrc=0 nnew
  { [ -s "$src/r8_repoint.py" ] && [ -s "$src/$json" ]; } || { refuse ZZREFUSE_arm_batt "the base battery dir $src lacks r8_repoint.py or $json" 10; return 0; }
  if [ -s "$THOR_BATT/BATT_ORIGIN.txt" ] && cmp -s "$THOR_BATT/$json" "$ovf" && cmp -s "$THOR_BATT/r8_repoint.py" "$src/r8_repoint.py"; then echo "INFO batt: $THOR_BATT already installed (skip)"; return 0; fi
  [ ! -e "$THOR_BATT" ] || { refuse ZZREFUSE_arm_batt "$THOR_BATT exists and is not byte-equal to the tree's override $ovf (never overwritten; the MM decides)" 10; return 0; }
  if [ $DRY = 1 ]; then TP_PLANNED=1; echo "DRY_PREP batt: copy $src -> $tmp, overwrite $json with a byte copy of $ovf, verify (cmp json, sha256 r8_repoint.py, every other file equal), write BATT_ORIGIN.txt, rename to $THOR_BATT"; return 0; fi
  [ -s "$ovf" ] || { echo "ZZREFUSE_arm_batt the arm's recorded eval override '$ovf' is missing in the installed tree"; exit 10; }
  mkdir -p "$tmp" && cp -r "$src/." "$tmp/" && cp "$ovf" "$tmp/$json" || { echo "ZZREFUSE_arm_batt copy failed; partial build left at $tmp (remove it by that literal path)"; exit 11; }
  cmp -s "$tmp/$json" "$ovf" || { echo "ZZREFUSE_arm_batt json not byte-equal"; bad=1; }
  s1=$(sha256sum "$src/r8_repoint.py" | cut -c1-64); s2=$(sha256sum "$tmp/r8_repoint.py" | cut -c1-64); { [ -n "$s1" ] && [ "$s1" = "$s2" ]; } || { echo "ZZREFUSE_arm_batt r8_repoint.py sha256 differs"; bad=1; }
  while IFS= read -r rel; do
    case "$rel" in */__pycache__/*|"./$json") continue;; esac
    nsrc=$((nsrc+1)); cmp -s "$src/$rel" "$tmp/$rel" || { echo "ZZREFUSE_arm_batt $rel differs from $src"; bad=1; }
  done < <(cd "$src" && find . -type f | sort)
  nnew=$(cd "$tmp" && find . -type f ! -path '*/__pycache__/*' ! -name "$json" | wc -l); [ "$nsrc" = "$nnew" ] || { echo "ZZREFUSE_arm_batt file count $nnew != $nsrc"; bad=1; }
  [ $bad = 0 ] || { echo "ZZREFUSE_arm_batt build failed; partial build left at $tmp (nothing installed; remove it by that literal path)"; exit 11; }
  printf 'source_dir %s\nr8_repoint_sha256 %s\noverride_file %s\noverride_tree_commit %s\ninstalled %s by thor_prep.sh for %s (MM ruling D8e, Thor port)\n' "$src" "$s1" "$ovf" "$THOR_TREE_COMMIT" "$(date -u +%FT%TZ)" "$THOR_JOB" > "$tmp/BATT_ORIGIN.txt"
  mv "$tmp" "$THOR_BATT" || { echo "ZZREFUSE_arm_batt rename"; exit 11; }
  echo "ZZTHORBATT_OK $THOR_JOB target=$THOR_BATT"
}
# tp_md5 : <ckpt> -> sets THOR_CKPT_MD5 (and THOR_CFG_MD5 for an arm). Writes $THOR_MD5L (never a go file; the MM's go files are separate).
tp_md5() {
  local ck=$THOR_RUN/ckpt_ema_${THOR_MD5_STEP:-$THOR_STEP}.pt banked="" got cfgm=""
  if [ $DRY = 1 ]; then
    if [ -s "$ck" ]; then echo "DRY_PREP md5: md5sum $ck ($(stat -c %s "$ck") bytes) and $THOR_CFG, cross-check against the banked md5 (a1xc: $A1XC_CKPT_MD5; r10wps: STOPPED.json), write $THOR_MD5L"; else echo "DRY_PREP md5: (checkpoint absent, see its refusal above)"; fi
    THOR_CKPT_MD5=0000000000000000000000000000dry0; return 0
  fi
  [ -s "$ck" ] || { echo "ZZREFUSE_missing_ckpt $ck"; exit 10; }
  got=$(md5sum "$ck" | cut -c1-32)
  case "$THOR_JOB" in
    a1xc) banked=$A1XC_CKPT_MD5;;
    r10wps) banked=$(grep -o '"ckpt_ema_21837.pt": *"[0-9a-f]\{32\}"' "$THOR_RUN/STOPPED.json" 2>/dev/null | grep -o '[0-9a-f]\{32\}' | head -1);;
  esac
  if [ "$THOR_JOB" != r10bev ] && [ "${THOR_JOB#r10s3}" = "$THOR_JOB" ]; then { [ ${#banked} = 32 ] && [ "$banked" = "$got" ]; } || { echo "ZZREFUSE_md5_pair $ck md5 $got != banked '$banked' (a1xc: the sealed pod read's ckpt_md5; r10wps: STOPPED.json)"; exit 10; }; fi
  THOR_CKPT_MD5=$got; mkdir -p "$THOR_X"
  { printf '%s  %s\n' "$got" "$ck"; [ "$THOR_JOB" = a1xc ] || printf '%s  %s\n' "$(md5sum "$THOR_CFG" | cut -c1-32)" "$THOR_CFG"; } > "$THOR_MD5L.tmp" && mv "$THOR_MD5L.tmp" "$THOR_MD5L"
  echo "ZZTHORMD5_OK $THOR_JOB ckpt_md5=$got banked=${banked:-none-RECORDED-ONLY}"
}
