#!/bin/bash
# mk_a1_md5.sh  (DEV BOX, Git Bash)  -- writes /workspace/r8ns/x2x3kit/a1_md5.txt on the pod, the list pod_sel.sh / pod_nt.sh / pod_x3.sh need
# (`cd / && md5sum -c --quiet a1_md5.txt`, and a grep for the chosen ckpt_ema_<step>.pt line).  Source of truth = the transfer stream's own
# per-file md5 pairs on Thor (podxfer/run2/md5_thor.txt = md5 of the Thor file, md5_pod.txt = md5 of the POD copy computed over ssh after it landed).
# It REFUSES unless, for every A1 / refcv8 .pt, the Thor md5 and the pod md5 both exist and are equal.  Thor access: cat only.  Run it after S2B is DONE:
#   bash mk_a1_md5.sh            # prints the list and the verdict, writes nothing
#   bash mk_a1_md5.sh --write    # also writes the list to the pod (a new file; overwrites a previous a1_md5.txt of this build only)
set -u
T=$(ssh -n -o ConnectTimeout=20 tanitad-thor-wifi 'cat /home/nvidia/r8ns/podxfer/run2/md5_thor.txt') || { echo ZZREFUSE_no_thor_md5; exit 9; }
Pm=$(ssh -n -o ConnectTimeout=20 tanitad-thor-wifi 'cat /home/nvidia/r8ns/podxfer/run2/md5_pod.txt') || { echo ZZREFUSE_no_pod_md5; exit 9; }
want="ckpt_ema_0.pt ckpt_0.pt ckpt_ema_1560.pt ckpt_ema_3120.pt ckpt_ema_6239.pt ckpt_ema_9359.pt ckpt_ema_12478.pt ckpt_1560.pt ckpt_3120.pt ckpt_6239.pt ckpt_9359.pt ckpt_12478.pt ckpt_ema_48852.pt"
out=""; bad=0
for f in $want; do
  tl=$(echo "$T" | grep -E "/$f THOR\$" | tail -1); pl=$(echo "$Pm" | grep -E "/$f POD\$" | tail -1)
  tm=${tl%% *}; pm=${pl%% *}; dst=$(echo "$pl" | awk '{print $2}')
  if [ ${#tm} = 32 ] && [ "$tm" = "$pm" ] && [ -n "$dst" ]; then out="$out$tm  $dst"$'\n'; else echo "ZZREFUSE_md5_pair $f thor='$tm' pod='$pm'"; bad=1; fi
done
[ $bad = 0 ] || exit 10
# known anchors: the refcv8 EMA must be b4364029..., checked against the registered value
echo "$out" | grep -q "^b4364029b68f29a33eeb4aebbbbd002b  .*ckpt_ema_48852.pt" || { echo ZZREFUSE_r8ema_md5_not_registered; exit 11; }
printf '%s' "$out"
if [ "${1:-}" = --write ]; then printf '%s' "$out" | ssh -o ConnectTimeout=15 -i $HOME/.ssh/tanitad_pod -p 22056 root@69.30.85.198 'cat > /workspace/r8ns/x2x3kit/a1_md5.txt' && echo "ZZA1MD5_WRITTEN"; else echo "ZZA1MD5_OK (not written; use --write)"; fi
