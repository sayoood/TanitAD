#!/bin/bash
# thor_pull_s3.sh <h|f> <0|1> <what> -- dev box (Git Bash). Modelled on the first Thor kit's dev/thor_pull_read.sh: ssh tanitad-thor tar streams, READ-ONLY on Thor, nothing is deleted anywhere.
#   what = nt      the arm's navtest scores + seams + manifests + markers + reach / EQ records   -> $W/r10s3<l>_s<N>/
#          sample  the arm's sample reads (scores, counts, seams, manifests)                      -> same dir
#          mech    the mechanism check (verdict, scores, families, GT, manifests) -- only h 0     -> same dir
#          run     the run record: summary.json, config.json, metrics.jsonl, zerograd_gate*.json  -> $W/r10s3<l>_s<N>/run
#          all     nt, sample, run (and mech for h 0)
# Env: W work dir (default on C:), THOR_SSH (default tanitad-thor). Refuses by name on a bad argument. No pod address exists; none is printed.
set -u
L=${1:-}; N=${2:-}; WHAT=${3:-}
case "$L" in h|f) ;; *) echo "ZZREFUSE_bad_arm usage: thor_pull_s3.sh <h|f> <0|1> <nt|sample|mech|run|all>"; exit 2;; esac
case "$N" in 0|1) ;; *) echo "ZZREFUSE_bad_train_seed usage: thor_pull_s3.sh <h|f> <0|1> <nt|sample|mech|run|all>"; exit 2;; esac
case "$WHAT" in nt|sample|mech|run|all) ;; *) echo "ZZREFUSE_bad_what usage: thor_pull_s3.sh <h|f> <0|1> <nt|sample|mech|run|all>"; exit 2;; esac
{ [ "$WHAT" != mech ] || { [ "$L" = h ] && [ "$N" = 0 ]; }; } || { echo "ZZREFUSE_mech_is_h0_only the mechanism check runs on R10-H s0 only"; exit 2; }
W=${W:-C:/Users/Admin/thorport/work}; THOR=${THOR_SSH:-tanitad-thor}; SSH_BIN=${SSH_BIN:-ssh}
NT=/home/nvidia/r8ns/nt; TR=$NT/thor_read/r10s3${L}_s$N; RUN=$NT/runs/nt-r10s3${L}-s$N; D=$W/r10s3${L}_s$N
say() { echo "$(date -u +%FT%TZ) [r10s3$L s$N $WHAT] $*" | tee -a "$W/thor_pull_s3.log"; }
mkdir -p "$D" "$D/run"
pull() { # <remote dir> <local dir> <paths...>
  local rd=$1 ld=$2; shift 2
  $SSH_BIN -n -o ConnectTimeout=20 $THOR "cd $rd && tar cf - $*" | tar xf - -C "$ld" || { say "FAIL pull $rd ($*)"; return 1; }
}
do_nt()     { pull $TR "$D" navtest THOR_MARKERS.txt cuda_controls.json eq_a1xc r10_reach_nt.json r10_reach_nt.out thor_md5_nt_21837.txt; say "pulled the navtest read"; }
do_sample() { pull $TR "$D" sample THOR_MARKERS.txt thor_md5_sample_18717.txt thor_md5_sample_21837.txt d1; say "pulled the sample reads (+ C-D1)"; }
do_mech()   { pull $TR "$D" mech THOR_MARKERS.txt thor_md5_mech_21837.txt; say "pulled the mechanism check"; }
do_run()    { pull $RUN "$D/run" summary.json config.json metrics.jsonl zerograd_gate.json zerograd_summary.json; say "pulled the run record"; }
case $WHAT in
  nt) do_nt;; sample) do_sample;; mech) do_mech;; run) do_run;;
  all) do_nt; do_sample; do_run; { [ "$L" = h ] && [ "$N" = 0 ]; } && do_mech;;
esac
