#!/bin/bash
# mk_r10_md5.sh <arm> <step> [--write]  (dev box, Git Bash) -- builds /workspace/r8ns/x2x3kit/r10/r10_md5_<arm>.txt, the one-line list pod_r10_nt.sh checks.
# Source of truth = the transfer stream's own md5 pairs on Thor (cat only). REFUSES unless Thor md5 == pod md5 for ckpt_ema_<step>.pt of that arm.
# MM ruling D8: the list ALSO carries the arm's OWN config.json (the read builds the model from it): Thor md5 (ssh md5sum) must equal the pod md5 (pod.sh md5sum) or REFUSE (ZZREFUSE_cfg_md5_pair).
# MM ruling D8(e): the list ALSO carries every file the arm's recorded eval override names (md5-paired Thor == pod).
# --write places the list on the pod through the read-write pod wrapper (an MM action; this script never runs unasked).
set -u
ARM=${1:?arm}; STEP=${2:?step 15598|18717|21837|24956}
case "$STEP" in 15598|18717|21837|24956) ;; *) echo "ZZREFUSE_bad_step $STEP"; exit 9;; esac
POD_SH=${POD_SH:-C:/Users/Admin/ep23_work/pod.sh}; THOR=${THOR_SSH:-tanitad-thor}; SSH_BIN=${SSH_BIN:-ssh}
T=$($SSH_BIN -n -o ConnectTimeout=20 $THOR 'cat /home/nvidia/r8ns/podxfer/run2/md5_thor.txt') || { echo ZZREFUSE_no_thor_md5; exit 9; }
Pm=$($SSH_BIN -n -o ConnectTimeout=20 $THOR 'cat /home/nvidia/r8ns/podxfer/run2/md5_pod.txt') || { echo ZZREFUSE_no_pod_md5; exit 9; }
# MM ruling D6: refuse while the Thor items list still carries a gate-dir / smoke-ts placeholder (the G-LIVE items must name the arm's real gate)
ITEMS=$($SSH_BIN -n -o ConnectTimeout=20 $THOR 'cat /home/nvidia/r8ns/podxfer/items.tsv') || { echo ZZREFUSE_no_thor_items; exit 9; }
if echo "$ITEMS" | grep -q '@@FILL'; then echo "ZZREFUSE_placeholder_in_items: fill @@FILL:gate_dir@@ / @@FILL:smoke_ts@@ in podxfer/items.tsv with the arm's gate dir and smoke ts first"; exit 9; fi
f=ckpt_ema_$STEP.pt
tl=$(echo "$T" | grep -E "/nt-$ARM-s0/$f THOR\$" | tail -1); pl=$(echo "$Pm" | grep -E "/nt-$ARM-s0/$f POD\$" | tail -1)
tm=${tl%% *}; pm=${pl%% *}; dst=$(echo "$pl" | awk '{print $2}')
if [ ${#tm} = 32 ] && [ "$tm" = "$pm" ] && [ -n "$dst" ]; then out="$tm  $dst"$'\n'; else echo "ZZREFUSE_md5_pair $f thor='$tm' pod='$pm'"; exit 10; fi
CFGP=/workspace/r8ns/nt/runs/nt-$ARM-s0/config.json
tc=$($SSH_BIN -n -o ConnectTimeout=20 $THOR "md5sum /home/nvidia/r8ns/nt/runs/nt-$ARM-s0/config.json" | grep -oE '^[0-9a-f]{32}' | head -1)
pc=$(bash "$POD_SH" "md5sum $CFGP" | grep -oE '^[0-9a-f]{32}' | head -1)
if [ ${#tc} = 32 ] && [ "$tc" = "$pc" ]; then out="$out$tc  $CFGP"$'\n'; else echo "ZZREFUSE_cfg_md5_pair config.json thor='$tc' pod='$pc'"; exit 10; fi
# MM ruling D8(e): ALSO every file the arm's recorded eval override names (the json at the PINNED launch commit, read from the mirror: git show only). Thor path = pod path string
# (/home/nvidia/r8ns/nt and /home/nvidia/data resolve on the pod). Thor md5 must equal pod md5 or REFUSE (ZZREFUSE_override_md5_pair); a missing file refuses (ZZREFUSE_override_file_missing).
HERE=$(cd "$(dirname "$0")" && pwd); MIRROR=${MIRROR:-C:/Users/Admin/tanitad-push}; PYX=${PYX:-python}
PIN=$(sed -n "s/^ *$ARM) R10_TREE_COMMIT=\([0-9a-f]\{40\}\);;.*/\1/p" "$HERE/../pod/r10_env.sh" | head -1)
[ ${#PIN} = 40 ] || { echo "ZZREFUSE_no_arm_tree_commit $ARM has no pinned launch commit in pod/r10_env.sh (the MM pins it; D8)"; exit 9; }
OVJSON=$(git -C "$MIRROR" show "$PIN:stack/ops/refcv8nt_eval_remap_thor.json") || { echo "ZZREFUSE_override_json_not_in_mirror $PIN:stack/ops/refcv8nt_eval_remap_thor.json"; exit 9; }
OVPATHS=$(printf '%s' "$OVJSON" | $PYX -c 'import json,sys
d=json.load(sys.stdin)
assert isinstance(d, dict) and d
for v in d.values():
    assert isinstance(v, str) and v.startswith("/") and chr(10) not in v
    print(v)') || { echo "ZZREFUSE_override_json_unparseable $PIN"; exit 9; }
while IFS= read -r op; do
  op=${op%$'\r'}; [ -n "$op" ] || continue
  otm=$($SSH_BIN -n -o ConnectTimeout=20 $THOR "md5sum '$op'" 2>/dev/null | grep -oE '^[0-9a-f]{32}' | head -1)
  opm=$(bash "$POD_SH" "md5sum '$op'" 2>/dev/null | grep -oE '^[0-9a-f]{32}' | head -1)
  [ ${#otm} = 32 ] && [ ${#opm} = 32 ] || { echo "ZZREFUSE_override_file_missing $op thor='$otm' pod='$opm'"; exit 10; }
  [ "$otm" = "$opm" ] || { echo "ZZREFUSE_override_md5_pair $op thor='$otm' pod='$opm'"; exit 10; }
  out="$out$otm  $op"$'\n'
done <<< "$OVPATHS"
printf '%s' "$out"
if [ "${3:-}" = --write ]; then bash "$POD_SH" "mkdir -p /workspace/r8ns/x2x3kit/r10 && cat > /workspace/r8ns/x2x3kit/r10/r10_md5_$ARM.txt <<'EOT'
$out
EOT
echo ZZR10MD5_WRITTEN"; else echo "ZZR10MD5_OK (not written; use --write)"; fi
