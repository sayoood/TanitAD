#!/bin/bash
# feed_pics.sh: keeps the pictures of two parts of the new moments on the Thor while their own plans are made (new_plans.sh gpu): when the plans of part k-2 are there, its pictures go (checked copies lie on F:), and part k comes
D=/f/TanitAD-scratch/hact_open_keep; R=/home/nvidia/hact/open/keep; T=tanitad-thor; say() { echo "$(date -u +%FT%TZ) $*"; }; far() { timeout ${TL:-60} ssh -o ConnectTimeout=20 $T "$1" </dev/null; }
names() { until n=$(far "bash /home/nvidia/hact/open/new_plans.sh gpu names $1") && [ -n "$n" ]; do sleep 30; done; echo "$n" | tr ',' ' '; }
for k in 2 3 4 5 6 7; do j=$((k-2)); until far "[ -s /home/nvidia/hact/open/new/g$j/plans_0.npz ]"; do sleep 60; done
  for n in $(names $j); do case "$n" in cam_[0-9][0-9][0-9]) ;; *) say "ZZFEED_FAIL name $n"; exit 1;; esac
    s=$(stat -c %s "$D/$n.pics.bin") && [ -s "$D/$n.sha" ] || { say "ZZFEED_FAIL no copy of $n"; exit 1; }
    far "a=$R/$n.pics.bin; [ -e \$a ] || exit 0; [ \$(stat -c %s \$a) = $s ] && rm -- \$a && echo \"\$(date -u +%FT%TZ) \$a $s bytes, own data, checked copy on the dev box F: hact_open_keep\" >> /home/nvidia/hact/sim/DELETIONS.log" || say "ZZFEED_AGAIN $n"; done
  far "rm -f -- $R/PART_$j.ok"; say "ZZFEED_GONE part $j"
  until bash F:/TanitAD-scratch/mm_1229/home/back_pics.sh $k; do r=$?; [ $r = 1 ] && { say "ZZFEED_FAIL part $k"; exit 1; }; sleep 180; done; say "ZZFEED_THERE part $k"; done; say ZZFEED_END
