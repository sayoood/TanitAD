#!/bin/bash
# sim_get.sh HF_PATH OUT SHA256: one SimScale file in 4 pieces at the same time, joined and checked
P=$1; O=$2; S=$3; U=https://huggingface.co/datasets/OpenDriveLab/SimScale/resolve/main/$P
say() { echo "$(date -u +%FT%TZ) $*"; }
F=$(df --output=avail -BG / | tail -1 | tr -dc 0-9); [ "$F" -ge 20 ] || { say "ZZSIM_FAIL disk $F GB"; exit 1; }
N=$(curl -sIL "$U" | tr -d '\r' | awk 'tolower($1)=="content-length:"{n=$2} END{print n}'); [ -n "$N" ] || { say ZZSIM_FAIL_size; exit 1; }
q=$(( (N+3)/4 )); for i in 0 1 2 3; do a=$((i*q)); b=$((a+q-1)); [ $b -ge $N ] && b=$((N-1)); curl -sL --retry 5 -r $a-$b -o "$O.p$i" "$U" & done; wait
cat "$O.p0" "$O.p1" "$O.p2" "$O.p3" > "$O.part" && rm -f "$O.p0" "$O.p1" "$O.p2" "$O.p3"
[ "$(sha256sum "$O.part" | cut -c1-64)" = "$S" ] || { say "ZZSIM_FAIL sha $O"; exit 1; }
mv "$O.part" "$O"; say "ZZSIM_GOT $O $N"
