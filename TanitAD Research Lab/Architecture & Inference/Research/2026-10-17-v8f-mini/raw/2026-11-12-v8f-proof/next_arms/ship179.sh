#!/usr/bin/env bash
# ship179.sh -- ship the ADD179 chain, probe files, dry render and the RH_s2 base to the pod, then compare sha256 of every file.
# The address is read from the address file and never printed (pod_upload.sh pattern). Ends with "ZZ SHIP179 OK" or "ZZ SHIP179 FAIL".
set -u
export PATH="/usr/bin:/bin:$PATH"
F=/c/Users/Admin/freept/pod_a5k_direct.txt
H=$(grep "^host=" "$F" | cut -d= -f2 | tr -d ""); P=$(grep "^port=" "$F" | cut -d= -f2 | tr -d ""); U=$(grep "^user=" "$F" | cut -d= -f2 | tr -d "")
O="-i $HOME/.ssh/tanitad_pod -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30 -o ConnectTimeout=30"
N=/f/TanitAD-scratch/v8proof/next_arms; PR=/f/TanitAD-scratch/v8proof/actcons179/probe; R=/workspace/v8proof
LIST=$(mktemp)
{
  printf '%s\t%s\n' "$N/a179_chain.py" "$R/a179/code/a179_chain.py"
  printf '%s\t%s\n' "$N/test_a179_chain.py" "$R/a179/code/test_a179_chain.py"
  printf '%s\t%s\n' "$N/a179code/PROBES_ADD179.json" "$R/a179/code/PROBES_ADD179.json"
  printf '%s\t%s\n' "/f/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD179.md" "$R/a179/code/PREREG_V8F_PROOF_ADD179.md"
  for k in s0 s0_N3 s1 s2; do printf '%s\t%s\n' "$PR/PROBE179_RH_$k.pt" "$R/a179/probe/PROBE179_RH_$k.pt"; done
  printf '%s\t%s\n' "$PR/CALIB179.json" "$R/a179/probe/CALIB179.json"
  for f in "$N"/dry_add179/*.json; do printf '%s\t%s\n' "$f" "$R/a179/dry/$(basename "$f")"; done
  printf '%s\t%s\n' "/f/TanitAD-scratch/v8proof/rhacc10k/inputs/RH_s2/ckpt_last.pt" "$R/rh/RH_s2/ckpt_last.pt"
} > "$LIST"
ssh $O -p "$P" "$U@$H" "mkdir -p $R/a179/code $R/a179/probe $R/a179/dry $R/rh/RH_s2" < /dev/null || { echo "ZZ SHIP179 FAIL mkdir"; exit 1; }
while IFS=$'\t' read -r l r; do
  ssh $O -p "$P" "$U@$H" "cat > '$r'" < "$l" || { echo "ZZ SHIP179 FAIL send $(basename "$l")"; exit 1; }
done < "$LIST"
cut -f1 "$LIST" | while IFS= read -r l; do sha256sum "$l" | cut -c1-64; done > "$LIST.l"
cut -f2 "$LIST" | ssh $O -p "$P" "$U@$H" 'while IFS= read -r f; do sha256sum "$f" | cut -c1-64; done' > "$LIST.r"
n=$(wc -l < "$LIST.l")
if cmp -s "$LIST.l" "$LIST.r"; then echo "ZZ SHIP179 OK $n files sha256 equal"; else echo "ZZ SHIP179 FAIL sha256 lists differ"; paste "$LIST.l" "$LIST.r" | awk '$1!=$2' | head; fi
rm -f "$LIST" "$LIST.l" "$LIST.r"
