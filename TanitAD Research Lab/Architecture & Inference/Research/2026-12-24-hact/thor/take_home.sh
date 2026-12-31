#!/bin/bash
# take_home.sh ROUNDS [LIMIT]: parks the finished picture pieces of the new moments (my own data, open/keep on the Thor, re-downloadable) on F: so the Thor has room.
# One round: copy every finished archive that still has its two large files on the Thor; then check all copies by sha256 against the sums taken on the Thor; then remove only the two large files of the archives that passed, by literal path, logged.
# The marker and the small files stay on the Thor: open_chain2.sh looks only at NAME.done / NAME.empty.
D=/f/TanitAD-scratch/hact_open_keep; R=/home/nvidia/hact/open/keep; T=tanitad-thor; N=${1:-1}; LIM=${2:-999}
say() { echo "$(date -u +%FT%TZ) $*"; }; far() { timeout ${TL:-60} ssh -o ConnectTimeout=20 -o ServerAliveInterval=10 $T "$1" </dev/null; }
mkdir -p "$D/part" || exit 1
for ((r = 1; r <= N; r++)); do
  L=$(far "cd $R && for f in *.done; do n=\${f%.done}; [ -s \$n.pics.bin ] && [ -s \$n.pack.npz ] && echo \$n; done; true") || { say "ZZHOME_AGAIN no list"; sleep 120; continue; }
  L=$(echo "$L" | head -n $LIM); GOOD=""; k=0
  for n in $L; do case "$n" in cam_[0-9][0-9][0-9]) ;; *) say "ZZHOME_FAIL name $n"; exit 1;; esac
    [ "$(df --output=avail -BG /f | tail -n 1 | tr -dc 0-9)" -ge 25 ] || { say "ZZHOME_FAIL F: is below 25 GB"; exit 1; }
    [ -s "$D/$n.pics.bin" ] && [ -s "$D/$n.sha" ] && { k=$((k+1)); continue; }
    TL=120 far "cd $R && sha256sum $n.pics.bin $n.pack.npz $n.pics.npz $n.pack.json $n.sample.json" > "$D/part/$n.sha" || { say "ZZHOME_AGAIN $n sums"; continue; }
    timeout 300 ssh -o ConnectTimeout=20 -o ServerAliveInterval=10 $T "cd $R && tar cf - $n.pics.bin $n.pack.npz $n.pics.npz $n.pack.json $n.sample.json" </dev/null | tar xf - -C "$D/part" || { say "ZZHOME_AGAIN $n copy"; continue; }
    mv -f "$D/part/$n".pics.bin "$D/part/$n".pack.npz "$D/part/$n".pics.npz "$D/part/$n".pack.json "$D/part/$n".sample.json "$D/part/$n.sha" "$D/" && k=$((k+1)); done
  [ $k -gt 0 ] && say "ZZHOME_COPIED $k archives, F: $(df --output=avail -BG /f | tail -n 1 | tr -d ' ') free"
  c=0; b=0
  for n in $L; do [ -s "$D/$n.sha" ] || continue
    if [ "$(wc -l < "$D/$n.sha")" = 5 ] && (cd "$D" && sha256sum -c --quiet "$n.sha" > "part/$n.check" 2>&1); then
      if far "a=$R/$n.pics.bin; b=$R/$n.pack.npz; [ -e $R/$n.done ] && s=\$(stat -c %s \$a \$b | paste -sd+ | bc) && rm -- \$a \$b && echo \"\$(date -u +%FT%TZ) \$a \$b \$s bytes, own data, checked copy on the dev box F: hact_open_keep\" >> /home/nvidia/hact/sim/DELETIONS.log"; then c=$((c+1)); else say "ZZHOME_AGAIN $n removing"; fi
    else b=$((b+1)); say "ZZHOME_BAD $n: $(tail -n 1 "$D/part/$n.check")"; mv -f "$D/$n.sha" "$D/part/$n.sha.bad"; fi; done
  [ $c -gt 0 ] && say "ZZHOME_ROUND $r moved $c, bad $b, Thor $(far "df --output=avail -BG /home | tail -n 1" | tr -d ' ') free"
  [ $r -lt $N ] && sleep ${NAP:-900}; done
say "ZZHOME_END"
