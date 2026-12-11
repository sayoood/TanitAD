#!/bin/bash
# a1xc_pull_read.sh <phase> -- dev box (Git Bash). Phases: pull_sample | select | pull_nt | read | families.  Pod access = read-only pod.sh tar streams.
#   pull_sample : the 8 EMA (+8 RAW) sample score dirs (CSV + counts.json, < 10 MB) -> $W/sample/scores, md5-compared with the pod
#   select      : a1xc_read.py select -> $W/SELECTION_A1XC.json   (exit 0 even when the incumbent wins: read $W/SELECTION_A1XC.json "navtest_read")
#   pull_nt     : the chosen snapshot's navtest scores + seams + the control CSVs -> $W/navtest
#   read        : a1xc_read.py read (needs --r2 from the MM: R2=apply|raw in the environment) -> $W/A1XC/A1XC_VERDICT.json
#   families    : paired_families_navsim.py, A1's step-11 command form, for A1X-A0, A1X-A1, A1X-PRIOR, both seeds
# Never prints the pod address. Nothing here deletes anything.
set -u
PH=${1:?phase}
W=${W:-E:/Projects/TanitAD-artifacts/mm/a1xc}
POD_SH=${POD_SH:-C:/Users/Admin/ep23_work/pod.sh}
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
KITDIR=$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)
A1R=${A1R:-$KITDIR/../2026-12-02-nt-a1-navtest-read}          # A1's read folder (results/ banked there)
A1M=${A1M:-E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns}   # A1's pulled navtest tree (CSV + seams)
READKIT=${READKIT:?set READKIT=<export of stack/taniteval/navsim_bars8/families tool; see RUNBOOK step 0>}
B8=$READKIT/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-19-refcv8-navsim/code/navsim_bars8.py
CI=$READKIT/taniteval/adapters/navsim_ci.py
FAM=$READKIT/paired_families_navsim.readkit.py
X4C=/workspace/r8ns/nt/x4c
export PYTHONPATH="$(cygpath -w $READKIT/taniteval);$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=-1
say() { echo "$(date -u +%FT%TZ) [$PH] $*" | tee -a "$W/a1xc_pull_read.log"; }
mkdir -p "$W"
case $PH in
pull_sample)
  L=""; for s in 15598 18717 21837 24956; do for k in ema raw; do for a in R8_LEGAL R8_LEGAL_s1; do L="$L x4c/sample/scores/r8sel_$k${s}_$a"; done; done; done
  mkdir -p "$W/sample"
  bash $POD_SH "cd /workspace/r8ns/nt && tar cf - $L 2>/dev/null" | tar xf - -C "$W/sample" || { say "pull failed"; exit 6; }
  mkdir -p "$W/sample/scores"; cp -r "$W"/sample/x4c/sample/scores/* "$W/sample/scores/" && say "pulled $(ls $W/sample/scores | wc -l) score dirs";;
select)
  $PY $KITDIR/code/a1xc_read.py select --sample-scores "$W/sample" --incumbent-scores "$A1R/results/selection_pod/scores" --out "$W/SELECTION_A1XC.json" \
     --a1read-code "$A1R/code" --bars8-path "$B8" --ci-path "$CI"; say "select rc=$?";;
pull_nt)
  CH=$(grep -oE '"chosen_step": *[0-9]+' "$W/SELECTION_A1XC.json" | head -1 | grep -oE '[0-9]+$'); mkdir -p "$W/navtest"
  bash $POD_SH "cd /workspace/r8ns/nt && tar cf - x4c/navtest/xc/scores_navtest x4c/navtest/xc/bridge_navtest/seam_R8_LEGAL.npz x4c/navtest/xc/bridge_navtest/seam_R8_LEGAL_s1.npz x4c/navtest/xc/bridge_navtest/seam_R8_LEGAL.manifest.json x4c/navtest/xc/bridge_navtest/seam_R8_LEGAL_s1.manifest.json x4c/K5.json x4c/K6.json x4c/K7.json x4c/pod_a1xc_ctrl.out x4c/pod_a1xc_nt.out x4c/pod_a1xc_sel.out x4c/sample/scores/r8sel_xcblind_R8_BLIND x4c/sample/scores/r8sel_xcwrongtoken_R8_LEGAL" | tar xf - -C "$W/navtest" || { say "pull failed"; exit 6; }
  say "pulled chosen=$CH";;
read)
  N=$W/navtest/x4c; S=$N/navtest/xc/scores_navtest; c() { echo "$1/r8nt_$2_$3/r8nt_$2_$3.csv"; }; A1S=$A1M/nt/x2x3/navtest
  CH=$(grep -oE '"chosen_step": *[0-9]+' "$W/SELECTION_A1XC.json" | head -1 | grep -oE '[0-9]+$')
  $PY $KITDIR/code/a1xc_read.py read --inputs "$A1M/navtest/inputs/navtest_inputs.json.gz" \
    --a1x-s0 "$(c $S xc R8_LEGAL)" --a1x-s1 "$(c $S xc R8_LEGAL_s1)" \
    --a1-s0 "$(c $A1S/a1/scores_navtest a1 R8_LEGAL)" --a1-s1 "$(c $A1S/a1/scores_navtest a1 R8_LEGAL_s1)" \
    --a0-s0 "$(c $A1S/a0/scores_navtest a0 R8_LEGAL)" --a0-s1 "$(c $A1S/a0/scores_navtest a0 R8_LEGAL_s1)" \
    --prior-s0 "$(c $A1S/floors/scores_navtest pod PRIOR_ha0p)" --prior-s1 "$(c $A1S/floors/scores_navtest pod PRIOR_ha0p)" --stop "$(c $A1S/floors/scores_navtest pod STOP)" \
    --sample-inputs "$A1M/navtrain/inputs/navtrain_sample_inputs.json.gz" \
    --sample-blind "$N/sample/scores/r8sel_xcblind_R8_BLIND/r8sel_xcblind_R8_BLIND.csv" \
    --sample-chosen-s0 "$W/sample/scores/r8sel_ema${CH}_R8_LEGAL/r8sel_ema${CH}_R8_LEGAL.csv" \
    --sample-wrongtoken "$N/sample/scores/r8sel_xcwrongtoken_R8_LEGAL/r8sel_xcwrongtoken_R8_LEGAL.csv" \
    --selection "$W/SELECTION_A1XC.json" --r2 "${R2:?MM ruling R2=apply|raw}" --a1read-code "$A1R/code" --bars8-path "$B8" --ci-path "$CI" --out-dir "$W/A1XC" > "$W/A1XC.out" 2> "$W/A1XC.err"
  say "read rc=$? $(tail -c 300 $W/A1XC.out | tr '\n' ' ') $(tail -c 300 $W/A1XC.err | tr '\n' ' ')";;
families)
  N=$W/navtest/x4c/navtest/xc/bridge_navtest; A1S=$A1M/nt/x2x3/navtest; INP=$A1M/navtest/inputs/navtest_inputs.json.gz; mkdir -p "$W/A1XC/families"
  fam() {   # fam <baseline name> <baseline seam> <seed>   (seam-a = baseline, seam-b = A1X-C  =>  A1X-C minus baseline, as A1's step 11)
    $PY "$FAM" --inputs "$INP" --seam-a "$2" --seam-b "$N/seam_$3.npz" --name-a "$1_$3" --name-b "A1XC_$3" --label "A1X-C minus $1 navtest $3 (B_POD)"        --out "$W/A1XC/families/families_A1XC_minus_$1_$3.json" > "$W/A1XC/families/families_A1XC_minus_$1_$3.log" 2>&1; say "families $1 $3 rc=$?"
  }
  for s in R8_LEGAL R8_LEGAL_s1; do
    fam A0 "$A1S/a0/bridge_navtest/seam_$s.npz" $s
    fam A1 "$A1S/a1/bridge_navtest/seam_$s.npz" $s
    fam PRIOR_ha0p "$A1S/prior/bridge_navtest/seam_PRIOR_ha0p.npz" $s
  done;;
*) echo "phase pull_sample|select|pull_nt|read|families"; exit 2;;
esac
