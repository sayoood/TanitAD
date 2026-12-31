#!/bin/bash
# drive_in.sh, the Thor half of the hand-over of archives from the Google Drive folder. "beat NAME...": what the dev box can hand over; answers with the archive the chain wants, if any. "tar NAME": takes the archive from stdin. "json NAME": takes its description, compares the checksum, and only then lets the chain see both. "no NAME": it cannot be had.
cd ${SIMDIR:-/home/nvidia/hact/sim} || exit 2; w=$1; shift; [[ "$*" =~ ^[a-z0-9_\ ]*$ ]] || exit 3
case $w in
beat) printf '%s\n' "$@" > drive.list.tmp && mv drive.list.tmp drive.list; touch drive.beat; x=$(cat drive.want 2>/dev/null); [ -z "$x" ] || { [ -s front/$x.json ] && [ -s front/$x.tar ]; } || [ -e front/$x.no ] || echo $x; exit 0;;
tar) rm -f front/$1.json.d; cat > front/$1.tar.d;;
json) cat > front/$1.json.d; r=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['sha256'])" front/$1.json.d); [ -n "$r" ] && [ "$(sha256sum front/$1.tar.d | cut -c1-64)" = "$r" ] && mv front/$1.tar.d front/$1.tar && mv front/$1.json.d front/$1.json && echo TAKEN || { rm -f front/$1.tar.d front/$1.json.d; echo BROKEN; exit 1; };;
no) rm -f front/$1.tar.d front/$1.json.d; touch front/$1.no;;
esac
