#!/bin/bash
# pput.sh <dest-dir-on-pod> <files...> : copy small files to the pod through ssh+tar (no address in this file)
D="$1"; shift
tar cf - "$@" | bash /f/TanitAD-scratch/v8proof/pod/pssh.sh "mkdir -p $D && tar xmof - -C $D"
