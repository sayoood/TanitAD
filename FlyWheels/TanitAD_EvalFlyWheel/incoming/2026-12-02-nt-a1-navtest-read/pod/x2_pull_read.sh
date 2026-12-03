#!/bin/bash
# x2_pull_read.sh <phase> -- dev box, MM 2026-12-03: the X2 read after x2_chain2.sh exits 0 (RUNBOOK_X2X3 steps 11-12 on B_POD outputs).
#   kit   : export the read code from the branch tip (x2_read.py + nt_decide_rules.py, navsim_bars8.py, navsim_ci.py, stack + taniteval
#           for the families tool, REFe P2 / method CSVs) to $W/readkit/<tip8>/; paired_families_navsim.py gets a copy whose hard-coded
#           D:/Projects/TanitAD root points at that export (D: is not mounted on the dev box); both shas are recorded.
#   pull  : tar the pod's X2 outputs (navtest scores + counts, seams, controls, sample control CSVs, inputs) to $W/navtest/ and compare
#           md5 pod vs local for every file.
#   read  : x2_read.py read -> $W/X2/X2_VERDICT.json ; paired_families_navsim.py for A1 - A0 (s0, s1) and A1 - PRIOR_ha0p (s0, s1).
# exit 0 = phase done | 2 = refusal / missing input | 6 = pull or md5 failure
set -u -o pipefail
PH=${1:?phase kit|pull|read}
W=E:/Projects/TanitAD-artifacts/mm/x2pod
M=C:/Users/Admin/tanitad-push
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
KEY="$HOME/.ssh/tanitad_pod"
POD="ssh -n -o ConnectTimeout=20 -i $KEY -p 22056 root@69.30.85.198"
KIT=FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read
FAM=FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-21-refcv8-wiseft/families/code/paired_families_navsim.py
B8=FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-19-refcv8-navsim/code/navsim_bars8.py
REFE="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/raw"
LOG=$W/x2_pull_read.log
say() { echo "$(date -u +%FT%TZ) [$PH] $*" | tee -a "$LOG"; }
RK=$(ls -d $W/readkit/* 2>/dev/null | tail -1)
NV=$W/navtest

case $PH in
kit)
  TIP=$(git -C $M rev-parse refs/heads/agent/arch-inf-20260803); RK=$W/readkit/${TIP:0:8}; mkdir -p "$RK"
  git -C $M archive $TIP stack taniteval ':(exclude)stack/tests' ':(exclude)stack/experiments' ':(exclude)taniteval/results' ':(exclude)stack/ops' "$KIT/code" "$FAM" "$B8" "$REFE/p2_readout/p2_full/arm" "$REFE/p2_readout/p2s1_full/arm" \
      "$REFE/2026-10-04-navtest-final/routefix_full" | tar xf - -C "$RK" || { say "archive failed"; exit 2; }
  sed "s#^D = \"D:/Projects/TanitAD\"#D = \"$RK\"#" "$RK/$FAM" > "$RK/paired_families_navsim.readkit.py"
  grep -q "^D = \"$RK\"" "$RK/paired_families_navsim.readkit.py" || { say "families root rewrite failed"; exit 2; }
  xz -dkf "$RK/$REFE/2026-10-04-navtest-final/routefix_full/refe_navtest_final_routefix.csv.xz" || { say "xz failed"; exit 2; }
  { echo "tip $TIP"; git -C $M rev-parse "$TIP:$KIT/code/x2_read.py" "$TIP:$FAM" "$TIP:$B8"; sha256sum "$RK/$FAM" "$RK/paired_families_navsim.readkit.py"; } > "$RK/READKIT.txt"
  say "readkit at $RK ($(du -sh "$RK" | cut -f1))"; exit 0 ;;
pull)
  mkdir -p "$NV"
  L="workspace/r8ns/navtest/inputs/navtest_inputs.json.gz workspace/r8ns/navtrain/inputs/navtrain_sample_inputs.json.gz"
  for t in a1 a0; do for a in R8_LEGAL R8_LEGAL_s1; do
    L="$L workspace/r8ns/nt/x2x3/navtest/$t/scores_navtest/r8nt_${t}_$a workspace/r8ns/nt/x2x3/navtest/$t/bridge_navtest/seam_$a.npz workspace/r8ns/nt/x2x3/navtest/$t/bridge_navtest/seam_$a.manifest.json"
  done; done
  for a in STOP CV PRIOR_ha0p; do L="$L workspace/r8ns/nt/x2x3/navtest/floors/scores_navtest/r8nt_pod_$a"; done
  L="$L workspace/r8ns/nt/x2x3/navtest/prior/bridge_navtest/seam_PRIOR_ha0p.npz workspace/r8ns/nt/x2x3/navtest/prior/bridge_navtest/seam_PRIOR_ha0p.manifest.json"
  for s in r8sel_pod_STOP r8sel_a1blind_R8_BLIND r8sel_a1wrongtoken_R8_LEGAL; do L="$L workspace/r8ns/nt/x2x3/sample/scores/$s"; done
  for f in K0_weights.json K0_weights_MUTATE.json K7.json K7_MUTATE.json K6.json K5.json pod_ctrl.out pod_nt.out pod_pipe.out pod_sel.out pod_k0.out; do L="$L workspace/r8ns/nt/x2x3/$f"; done
  timeout 1200 $POD "cd / && tar cf - $L" | tar xf - -C "$NV" || { say "tar pull failed"; exit 6; }
  timeout 300 $POD "cd / && find $L -type f -exec md5sum {} +" | tr -d '\r' | sort -k2 > "$NV/md5_pod.txt"
  ( cd "$NV" && find workspace -type f -exec md5sum {} + | sed 's# \*# #' | sort -k2 ) > "$NV/md5_local.txt"
  if diff -q <(awk '{print $1, $2}' "$NV/md5_pod.txt") <(awk '{print $1, $2}' "$NV/md5_local.txt") > /dev/null; then say "pulled $(wc -l < "$NV/md5_local.txt") files, md5 equal"; else say "MD5 MISMATCH"; exit 6; fi
  exit 0 ;;
read)
  [ -n "$RK" ] || { say "no readkit"; exit 2; }
  X=$NV/workspace/r8ns/nt/x2x3; S=$X/navtest; SS=$X/sample/scores; O=$W/X2; mkdir -p "$O"
  c() { echo "$S/$1/scores_navtest/r8nt_$2_$3/r8nt_$2_$3.csv"; }
  "$PY" "$RK/$KIT/code/x2_read.py" read --inputs "$NV/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz" \
    --a1-s0 "$(c a1 a1 R8_LEGAL)" --a1-s1 "$(c a1 a1 R8_LEGAL_s1)" --a0-s0 "$(c a0 a0 R8_LEGAL)" --a0-s1 "$(c a0 a0 R8_LEGAL_s1)" \
    --prior-s0 "$(c floors pod PRIOR_ha0p)" --prior-s1 "$(c floors pod PRIOR_ha0p)" --stop "$(c floors pod STOP)" --selection "$W/SELECTION.json" \
    --refe-p2-s0 "$RK/$REFE/p2_readout/p2_full/arm/refe_stage2_p2_full.csv" --refe-p2-s1 "$RK/$REFE/p2_readout/p2s1_full/arm/refe_stage2_p2s1_full.csv" \
    --sample-inputs "$NV/workspace/r8ns/navtrain/inputs/navtrain_sample_inputs.json.gz" \
    --sample-a0-s0 "$W/pod_a0/r8sel_a0pod_R8_LEGAL.csv" --sample-a0-s1 "$W/pod_a0/r8sel_a0pod_R8_LEGAL_s1.csv" \
    --sample-blind "$SS/r8sel_a1blind_R8_BLIND/r8sel_a1blind_R8_BLIND.csv" \
    --sample-chosen-s0 "$W/sample/scores/r8sel_ema$(grep -oE '"chosen_step": *[0-9]+' $W/SELECTION.json | grep -oE '[0-9]+$')_R8_LEGAL/r8sel_ema$(grep -oE '"chosen_step": *[0-9]+' $W/SELECTION.json | grep -oE '[0-9]+$')_R8_LEGAL.csv" \
    --sample-wrongtoken "$SS/r8sel_a1wrongtoken_R8_LEGAL/r8sel_a1wrongtoken_R8_LEGAL.csv" \
    --bars8-path "$RK/$B8" --ci-path "$RK/taniteval/adapters/navsim_ci.py" --out-dir "$O" > "$O/x2_read.out" 2> "$O/x2_read.err"
  say "x2_read rc=$? $(tail -c 300 "$O/x2_read.out" | tr '\n' ' ') $(tail -c 300 "$O/x2_read.err" | tr '\n' ' ')"
  # REFe's method-matched arm (refe_navtest_final_routefix) was banked with a report.json and NO counts.json, so the guarded read above
  # would refuse it (x2_read.py:128). MM ruling 2026-12-03 (before any X2 number): it is read here ONCE more, same reader, same A1/A0
  # CSVs, --no-require-counts, into its own folder; ONLY its "REFe_method_reads_84.46" control is quoted from it, never its verdict.
  "$PY" "$RK/$KIT/code/x2_read.py" read --inputs "$NV/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz" \
    --a1-s0 "$(c a1 a1 R8_LEGAL)" --a1-s1 "$(c a1 a1 R8_LEGAL_s1)" --a0-s0 "$(c a0 a0 R8_LEGAL)" --a0-s1 "$(c a0 a0 R8_LEGAL_s1)" \
    --refe-method "$RK/$REFE/2026-10-04-navtest-final/routefix_full/refe_navtest_final_routefix.csv" --selection "$W/SELECTION.json" \
    --bars8-path "$RK/$B8" --ci-path "$RK/taniteval/adapters/navsim_ci.py" --no-require-counts --out-dir "$O/refe_method_check_only" \
    > "$O/refe_method_check_only.out" 2>&1
  say "refe_method control rc=$?"
  for s in R8_LEGAL R8_LEGAL_s1; do
    "$PY" "$RK/paired_families_navsim.readkit.py" --inputs "$NV/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz" \
      --seam-a "$S/a0/bridge_navtest/seam_$s.npz" --seam-b "$S/a1/bridge_navtest/seam_$s.npz" --name-a "A0_$s" --name-b "A1_$s" \
      --label "A1 minus A0 navtest $s (B_POD)" --out "$O/families_A1_minus_A0_$s.json" > "$O/families_A1_minus_A0_$s.log" 2>&1
    say "families A1-A0 $s rc=$?"
    "$PY" "$RK/paired_families_navsim.readkit.py" --inputs "$NV/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz" \
      --seam-a "$S/prior/bridge_navtest/seam_PRIOR_ha0p.npz" --seam-b "$S/a1/bridge_navtest/seam_$s.npz" --name-a "PRIOR_ha0p" --name-b "A1_$s" \
      --label "A1 minus PRIOR_ha0p navtest $s (B_POD)" --out "$O/families_A1_minus_PRIOR_$s.json" > "$O/families_A1_minus_PRIOR_$s.log" 2>&1
    say "families A1-PRIOR $s rc=$?"
  done
  exit 0 ;;
*) echo "phase kit|pull|read"; exit 2 ;;
esac
