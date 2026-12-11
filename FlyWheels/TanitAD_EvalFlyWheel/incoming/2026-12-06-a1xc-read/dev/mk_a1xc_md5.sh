#!/bin/bash
# mk_a1xc_md5.sh [--write]  (dev box, Git Bash) -- builds /workspace/r8ns/x2x3kit/a1xc/a1xc_md5.txt, the list pod_a1xc_sel.sh / pod_a1xc_nt.sh check.
# Source of truth = the transfer stream's own md5 pairs on Thor (cat only). REFUSES unless Thor md5 == pod md5 for every one of the 8 .pt files.
# --write places the list on the pod through the read-write pod wrapper (an MM action; this script never runs unasked).
set -u
POD_SH=${POD_SH:-C:/Users/Admin/ep23_work/pod.sh}
T=$(ssh -n -o ConnectTimeout=20 tanitad-thor 'cat /home/nvidia/r8ns/podxfer/run2/md5_thor.txt') || { echo ZZREFUSE_no_thor_md5; exit 9; }
Pm=$(ssh -n -o ConnectTimeout=20 tanitad-thor 'cat /home/nvidia/r8ns/podxfer/run2/md5_pod.txt') || { echo ZZREFUSE_no_pod_md5; exit 9; }
out=""; bad=0
for s in 15598 18717 21837 24956; do for f in ckpt_ema_$s.pt $([ "${KINDS:-ema raw}" = "ema" ] || echo ckpt_$s.pt); do
  tl=$(echo "$T" | grep -E "/nt-a1x-cont-s0/$f THOR\$" | tail -1); pl=$(echo "$Pm" | grep -E "/nt-a1x-cont-s0/$f POD\$" | tail -1)
  tm=${tl%% *}; pm=${pl%% *}; dst=$(echo "$pl" | awk '{print $2}')
  if [ ${#tm} = 32 ] && [ "$tm" = "$pm" ] && [ -n "$dst" ]; then out="$out$tm  $dst"$'\n'; else echo "ZZREFUSE_md5_pair $f thor='$tm' pod='$pm'"; bad=1; fi
done; done
[ $bad = 0 ] || exit 10
printf '%s' "$out"
if [ "${1:-}" = --write ]; then bash "$POD_SH" "mkdir -p /workspace/r8ns/x2x3kit/a1xc && cat > /workspace/r8ns/x2x3kit/a1xc/a1xc_md5.txt <<'EOT'
$out
EOT
echo ZZA1XCMD5_WRITTEN"; else echo "ZZA1XCMD5_OK (not written; use --write)"; fi
