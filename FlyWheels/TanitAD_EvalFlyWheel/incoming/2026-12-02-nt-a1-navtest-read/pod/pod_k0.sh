#!/bin/bash
# pod_k0.sh -- K0-POD (AMENDMENT_ACK_X2X3_ADDENDUM2_POD.txt P4, landed 11b0ba9c): roll + score A0 (theta_DEC) on the registered
# navtrain sample (2,089 tokens) on backend B_POD, inference seeds 0 and 1 (arms R8_LEGAL, R8_LEGAL_s1), with the UNCHANGED kit scripts.
# The bar (A0 sample PDMS within +-1.36 of Thor's 76.36 / 75.68 at EACH seed) is checked on the dev box with x2_read's reader, never here.
#   nohup setsid bash /workspace/r8ns/x2x3kit/pod_k0.sh > /workspace/r8ns/nt/x2x3/pod_k0.out 2>&1 < /dev/null &
# Markers: ZZREFUSE_<why> (nothing ran) / ZZWROLLED_* ZZSCORED_* (from the kit) / ZZK0POD_DONE (both seeds rolled and scored).
set -u
K=/workspace/r8ns/x2x3kit/x2x3
. $K/x2x3_env.sh
# the scorer driver runs plain `python3`: use the B_POD shim (Thor's apt python; the pod image's /usr/local pip dir dropped)
export PATH=/workspace/r8ns/syspy/bin:$PATH
[ "$(command -v python3)" = /workspace/r8ns/syspy/bin/python3 ] || { echo ZZREFUSE_syspy_shim_not_first; exit 9; }
python3 /workspace/r8ns/syspy/verify.py | grep -q "^VERS 1.26.4 2.1.4 " || { echo ZZREFUSE_syspy_versions; exit 9; }
mkdir -p $X23
cd $X23
echo "pod_k0 start $(date -u +%FT%TZ) host=$(hostname)"
ok=1
for f in "$THETA_DEC" "$CFG" "$SAMPLE" "$SAMPLE_INP" "$SAMPLE_BANK" "$SAMPLE_LOGS" "$N/nsexp/r8sel_navtrain" "$N/nsdata/openscene" \
         "$N/nsdata/maps" "$PY" /home/nvidia/venvs/navsim-cpu/bin/python "$T/r8ns_bridge_wrap.py" "$T/r8ns_cuda_controls.py" \
         "$C/navtrain/navtrain_cache_score.py" "$R7CODE/gpu_lock.py" "$ROAD" "$R/overlay_scipy"; do
  [ -e "$f" ] || { echo "ZZMISSING $f"; ok=0; }
done
[ $ok = 1 ] || { echo ZZREFUSE_inputs_missing; exit 10; }
got=$(md5sum "$THETA_DEC" | cut -c1-32)
[ "$got" = "$THETA_DEC_MD5" ] || { echo "ZZREFUSE_theta_dec_md5 $got"; exit 12; }
echo "theta_DEC md5 OK $got"
# Sharing (SHARING.md, agreed with TanitADRuled 2026-12-02): announce the GPU stage, wait up to 30 min for other streams to finish their
# current unit and EXIT (the kit refuses if any compute app is on the GPU), then roll; the file is removed when the GPU stage ends.
PRI=/workspace/locks/PRIORITY_refcv9
echo "refcv9 pod_k0 (K0-POD roll, ~20-40 min GPU) waiting since $(date -u +%FT%TZ)" > $PRI
trap 'rm -f /workspace/locks/PRIORITY_refcv9' EXIT
for i in $(seq 1 90); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && break; sleep 20; done
echo "GPU free check done after $i polls $(date -u +%FT%TZ)"
bash $K/x2x3_roll_sample.sh a0pod "$THETA_DEC" R8_LEGAL,R8_LEGAL_s1
rm -f $PRI
for A in R8_LEGAL R8_LEGAL_s1; do
  [ -e $X23/sample/a0pod/bridge/READY_$A ] || { echo "ZZREFUSE_no_ready_$A"; exit 16; }
done
for A in R8_LEGAL R8_LEGAL_s1; do bash $K/x2x3_score_sample.sh a0pod $A; done
for A in R8_LEGAL R8_LEGAL_s1; do
  grep -q '"status": *"PASS"' $X23/sample/scores/r8sel_a0pod_$A/r8sel_a0pod_$A.counts.json 2>/dev/null || { echo "ZZREFUSE_score_guard_$A"; exit 18; }
done
echo "ZZK0POD_DONE $(date -u +%FT%TZ)"
