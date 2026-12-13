# thor_prep2.sh -- SOURCE after thor_common.sh + thor_queue.sh + thor_prep.sh (the first kit's files, UNCHANGED). The few prep steps the SAMPLE reads need that the first kit's prep does not have.
# Bash + sha256sum/md5sum only (no python start on a training box, except ts_reach_attr, which is CPU and runs only in a LIVE run after the queue rule has been passed).  DRY prints each plan as DRY_PREP and writes nothing.
#   ts_md5_list    writes $THOR_MD5L (md5sum of THIS disk's checkpoint and config) -- the pod's r10_md5_r10scr.txt was a pod-side file                                    refuses ZZREFUSE_md5_not_in_list (at the caller)
#   ts_tree_sha256 verifies the rebuilt attribution tree file by file against the LANDED sha256 list (blobs/scrrw_attr_tree_sha256.tsv, = 2026-12-10-r10scr-attr/thor/r10scr_attr_tree_sha256.tsv, byte copy);
#                  the ONE patched file must equal R10_ATTR_PATCH_SHA256; the file set must be exactly the list plus TREE_COMMIT.txt                                          refuses ZZREFUSE_attr_tree_sha256 | ZZREFUSE_attr_tree_extra_files
#   ts_refe_check  the REFe files on Thor (r10_code) are the repo's git blobs                                                                                            refuses ZZREFUSE_refe_blob_changed
#   ts_reach_attr  r10_reach_attr.py on the BUILT model, CPU (the pod record, rebuilt on Thor)                                                                              writes $THOR_ATTR_REC/{r10_reach.json,r10_reach_attr.json}
#   ts_attr_assert reads those two records                                                                                                                                 refuses ZZREFUSE_lever_unreachable | ZZREFUSE_attr_records_not_pass
ts_blob1() { { printf 'blob %s\0' "$(stat -c %s "$1")"; cat "$1"; } | sha1sum | cut -c1-40; }
ts_md5_list() {   # <ckpt> <step>
  local ck=$1 st=$2
  mkdir -p "$THOR_X" || return 0
  { printf '%s  %s\n' "$(md5sum "$ck" | cut -c1-32)" "$ck"; printf '%s  %s\n' "$(md5sum "$THOR_CFG" | cut -c1-32)" "$THOR_CFG"; } > "$THOR_MD5L.tmp" && mv "$THOR_MD5L.tmp" "$THOR_MD5L"
  echo "ZZTHORMD5_OK scrrw step=$st $(head -1 "$THOR_MD5L" | cut -c1-32)"
}
ts_tree_sha256() {
  local list=$THOR_KIT/blobs/scrrw_attr_tree_sha256.tsv N sha rel f got want n=0 bad=0 cnt
  [ -s "$list" ] || { refuse ZZREFUSE_attr_tree_sha256 "$list (the landed sha256 list of the attribution tree) is missing from the kit" 10; return 0; }
  N=$(wc -l < "$list")
  if [ ! -s "$THOR_TREE/TREE_COMMIT.txt" ]; then
    if [ $DRY = 1 ]; then echo "DRY_PREP attr tree sha256: after the install, sha256sum every one of $N files of $THOR_TREE against $list (the patched file $R10_ATTR_PATCH_FILE against $R10_ATTR_PATCH_SHA256), exact file set"; return 0; fi
    refuse ZZREFUSE_attr_tree_sha256 "$THOR_TREE/TREE_COMMIT.txt missing (tp_tree did not install it)" 10; return 0
  fi
  while read -r sha rel; do
    f=$THOR_TREE/$rel
    [ -f "$f" ] || { echo "ZZATTRTREE missing $rel"; bad=$((bad+1)); [ $bad -ge 5 ] && break; continue; }
    got=$(sha256sum "$f" | cut -c1-64); want=$sha; [ "$rel" = "$R10_ATTR_PATCH_FILE" ] && want=$R10_ATTR_PATCH_SHA256
    [ "$got" = "$want" ] || { echo "ZZATTRTREE sha256 differs $rel want=$want got=$got"; bad=$((bad+1)); [ $bad -ge 5 ] && break; continue; }
    n=$((n+1))
  done < "$list"
  if [ $bad != 0 ] || [ $n != "$N" ]; then refuse ZZREFUSE_attr_tree_sha256 "$THOR_TREE: verified $n/$N, bad=$bad against $list" 11; return 0; fi
  cnt=$(find "$THOR_TREE" -type f ! -name TREE_COMMIT.txt | wc -l)
  [ "$cnt" = "$N" ] || { refuse ZZREFUSE_attr_tree_extra_files "$THOR_TREE holds $cnt files, the list has $N" 11; return 0; }
  echo "ZZATTRTREE_OK files=$N patched=$R10_ATTR_PATCH_FILE"
}
ts_refe_check() {
  local d=$REFE_SRC_THOR b
  b=$(ts_blob1 "$d/navsim_pdm_targets.py" 2>/dev/null)
  [ "$b" = "$REFE_BLOB_PDM_TARGETS" ] || refuse ZZREFUSE_refe_blob_changed "$d/navsim_pdm_targets.py blob '$b' != $REFE_BLOB_PDM_TARGETS (the repo's refe/navsim_pdm_targets.py)" 11
  b=$(ts_blob1 "$d/navsim_dac.py" 2>/dev/null)
  [ "$b" = "${REFE_BLOB_DAC:-1884fee71508e8828d4642e81c665c9bb2a8c846}" ] || refuse ZZREFUSE_refe_blob_changed "$d/navsim_dac.py blob '$b' != the repo's refe/navsim_dac.py" 11
}
ts_reach_attr() {
  local CK=$THOR_RUN/ckpt_ema_$THOR_STEP.pt
  if [ $DRY = 1 ]; then echo "DRY_CMD: cd $THOR_X && $PY $K/r10_reach_attr.py --pkg-code $P/code --ckpt $CK --config $CFG --expect-tree $THOR_TREE --out $THOR_ATTR_REC/r10_reach.json --out-attr $THOR_ATTR_REC/r10_reach_attr.json   (CPU)"; return 0; fi
  mkdir -p "$THOR_ATTR_REC" && cd "$THOR_X" && $PY $K/r10_reach_attr.py --pkg-code $P/code --ckpt $CK --config $CFG --expect-tree $THOR_TREE --out $THOR_ATTR_REC/r10_reach.json --out-attr $THOR_ATTR_REC/r10_reach_attr.json > $THOR_ATTR_REC/r10_reach.out 2>&1
}
ts_attr_assert() {
  if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '\"verdict\": *\"PASS\"' $THOR_ATTR_REC/r10_reach.json [else ZZREFUSE_lever_unreachable] and $THOR_ATTR_REC/r10_reach_attr.json [else ZZREFUSE_attr_records_not_pass]"; return 0; fi
  grep -qE '"verdict": *"PASS"' $THOR_ATTR_REC/r10_reach.json 2>/dev/null || refuse ZZREFUSE_lever_unreachable "$THOR_ATTR_REC/r10_reach.json is not a PASS (see $THOR_ATTR_REC/r10_reach.out)" 10
  grep -qE '"verdict": *"PASS"' $THOR_ATTR_REC/r10_reach_attr.json 2>/dev/null || refuse ZZREFUSE_attr_records_not_pass "$THOR_ATTR_REC/r10_reach_attr.json must read PASS (see $THOR_ATTR_REC/r10_reach.out)" 10
}
