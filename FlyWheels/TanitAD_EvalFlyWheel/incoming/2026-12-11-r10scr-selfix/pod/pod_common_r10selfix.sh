# DERIVED FOR THE R10-SCR-SELFIX READ by code/build_selfix_scripts.py from the attribution kit's pod/pod_common_r10attr.sh (named edits only; see EDITS there). Do not hand-edit.
# DERIVED FOR THE R10-SCR ATTRIBUTION READ by code/build_attr_scripts.py from the arm-read kit's pod/pod_common_r10.sh (named edits only; see EDITS there). Do not hand-edit.
# DERIVED FOR THE R10 ARM READS by code/build_r10_scripts.py from the A1X-C kit's pod/pod_common_a1xc.sh (named edits only; see EDITS there). Do not hand-edit.
# DERIVED FOR A1X-C by code/build_kit_scripts.py from A1's pod/pod_common.sh (named edits only). Do not hand-edit.
# pod_common.sh -- sourced by pod_ctrl.sh / pod_nt.sh / pod_x3.sh / pod_inputs_check.sh (backend B_POD; AMENDMENT_ACK_X2X3_ADDENDUM2_POD).
# SOURCE it; never executed alone.  It sources the UNCHANGED kit x2x3_env.sh, puts the B_POD python3 shim first on PATH, and defines:
#   --dry handling (pc_args), refuse / pc_do / pc_assert_grep, the navtest launcher's own refusals replicated (pc_nt_preflight),
#   stage resume markers, and the navtest scoring chain (pc_score_all: r8nt_score.py jobs -> thor_pool.py -> finalize -> counts asserts).
# Conventions (same as pod_k0.sh / pod_sel.sh): markers on stdout; nothing is asserted on an rc, always on an artifact.
PK=/workspace/r8ns/x2x3kit
K=$PK/r10
. $K/r10_env_selfix.sh
export PATH=/workspace/r8ns/syspy/bin:$PATH
# x2x3_env.sh names (R C P T NX N NT X NTD A1RUN X23 PY CFG SAMPLE ... R7CODE ROAD SPEED) are used as defined there.
NT_INP=$NT/inputs/navtest_inputs.json.gz; NT_BANK=$NT/frame_bank; NT_LOGS=$NT/nsdata/openscene/navsim_logs/test; PREP=$X/prep
SD=$X23/nt_stage                      # stage-done markers (resume): <runner>.<stage>.done
DRY=0; WOULD=0; PC_ARGS=()

pc_args() { local a; for a in "$@"; do if [ "$a" = --dry ]; then DRY=1; else PC_ARGS+=("$a"); fi; done; }

# refuse <marker> <detail> [rc] : live = print + exit; dry = print WOULD-REFUSE and carry on (so ONE dry run lists every refusal)
refuse() {
  if [ $DRY = 1 ]; then echo "DRY_WOULD_REFUSE $1 $2"; WOULD=$((WOULD + 1)); return 0; fi
  echo "$1 $2"; exit "${3:-9}"
}
# pc_do "<command string>" : live = eval it; dry = print it.  (string is expanded by the CALLER's double quotes, so paths print resolved)
pc_do() { if [ $DRY = 1 ]; then echo "DRY_CMD: $1"; return 0; fi; eval "$1"; }
pc_emit() { if [ $DRY = 1 ]; then echo "DRY_MARKER(not emitted): $*"; else echo "$*"; fi; }
# pc_assert_grep <ere> <file> <fail marker> : an artifact assertion (never an rc)
pc_assert_grep() {
  if [ $DRY = 1 ]; then echo "DRY_ASSERT: grep -qE '$1' $2   [else $3]"; return 0; fi
  grep -qE -- "$1" "$2" 2>/dev/null || { echo "$3 (pattern '$1' not in $2)"; tail -n 5 "$2" 2>/dev/null; exit 20; }
}
pc_end() { if [ $DRY = 1 ]; then echo "ZZDRY_END would_refuse=$WOULD"; exit 0; fi; }

pc_shim() {   # the B_POD shim must be the first python3, apt versions (exactly pod_k0.sh's guard)
  [ "$(command -v python3)" = /workspace/r8ns/syspy/bin/python3 ] || refuse ZZREFUSE_syspy_shim_not_first "$(command -v python3)" 9
  python3 /workspace/r8ns/syspy/verify.py 2>/dev/null | grep -q "^VERS 1.26.4 2.1.4 " || refuse ZZREFUSE_syspy_versions "" 9
}
pc_need() {   # pc_need <path> <marker>: non-empty file or existing dir
  { [ -s "$1" ] || [ -d "$1" ]; } || refuse "$2" "$1" 10
}
pc_gpu_info() {   # information only: the launchers take /workspace/locks/gpu.lock themselves and WAIT on it
  echo "INFO gpu compute apps now: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)  (a kit launcher blocks on the flock, then refuses if non-zero under the lock)"
}
stage_done() { [ -e "$SD/$RUNNER.$1.done" ]; }
stage_mark() { if [ $DRY = 1 ]; then echo "DRY_MARK: $SD/$RUNNER.$1.done"; else mkdir -p $SD && date -Is > "$SD/$RUNNER.$1.done"; fi; }

# ---- the navtest launcher's own refusals, replicated (r10_navtest_read.sh) so the dry run shows them -------------------------
pc_nt_preflight() {   # <ckpt> <md5> <knock none|on|off> <SMOKE20|FULL>
  local ck=$1 md5=$2 knock=$3 mode=$4 f
  [ -s $R10ACK ] || [ "$mode" = SMOKE20 ] || refuse ZZREFUSE_no_go_ack "$R10ACK missing/empty (the MM writes it; this runner never does)" 10
  [ -s "$ck" ] || refuse ZZREFUSE_missing_ckpt "$ck" 10
  if [ -s "$ck" ]; then [ "$(md5sum $ck | cut -c1-32)" = "$md5" ] || refuse ZZREFUSE_md5 "$ck != $md5" 10; fi
  for f in $NT_INP $SPEED $ROAD $CFG $NT_BANK/index.json; do [ -s "$f" ] || refuse "ZZREFUSE_missing_$(basename $f)" "$f" 11; done
  [ "$knock" = none ] || [ -s $C/x2x3/gate_knockout.py ] || refuse ZZREFUSE_no_knockout_kit "$C/x2x3/gate_knockout.py (launcher KIT=\$C/x2x3; the pod kit lives in $K -- pod_x3.sh links it)" 11
  { [ -s $PREP/G1_CHECK.json ] && grep -qE '"verdict": *"PASS"' $PREP/G1_CHECK.json && grep -qE '"n_tokens_inputs": *12146' $PREP/G1_CHECK.json; } || refuse ZZREFUSE_G1 "$PREP/G1_CHECK.json" 11
  [ "$mode" != SMOKE20 ] || [ -s $PREP/smoke20_tokens.json ] || refuse ZZREFUSE_missing_smoke20_tokens "$PREP/smoke20_tokens.json" 11
  [ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || refuse ZZREFUSE_disk_lt15G "" 12
}
# pc_roll_nt <tag> <ckpt> <md5> <knock> <mode> : one kit-launcher invocation + the artifact assertion on its own marker
pc_roll_nt() {
  local tag=$1 ck=$2 md5=$3 knock=$4 mode=$5 out
  out=$X23/nt_${tag}_${mode}.out
  pc_nt_preflight "$ck" "$md5" "$knock" "$mode"
  pc_do "bash $K/r10_navtest_read_selfix.sh $tag $ck $md5 $knock $mode > $out 2>&1"
  pc_assert_grep "ZZNAVTESTDONE_$tag" "$out" "ZZFAIL_roll_${tag}_$mode"
  pc_emit "ZZROLLED_${tag}_$mode"
}

# ---- navtest scoring on B_POD: r8nt_score.py jobs -> thor_pool.py -> r8nt_score.py finalize -> counts asserts -----------------
# pc_score_all <entry>... ; entry = "<dir>|<tag>|NAME=src|NAME=src..."  (src = seam .npz | STOP | CV); outputs in $X23/navtest/<dir>/scores_navtest
# r8nt_score.py writes "/usr/bin/python3" into every job: on B_POD that is the pip-polluted python, so it is rewritten to the shim.
pc_score_all() {
  local e dir tag rest arms flags a name O S todo=() allj=$X23/navtest/score_jobs_$RUNNER.jsonl
  [ $DRY = 1 ] || : > $allj
  for e in "$@"; do
    dir=${e%%|*}; rest=${e#*|}; tag=${rest%%|*}; arms=${rest#*|}
    if stage_done "score_$dir"; then echo "SKIP score_$dir (stage marker present)"; continue; fi
    O=$X23/navtest/$dir; S=$O/scores_navtest; flags=""
    for a in ${arms//|/ }; do flags="$flags --arm $a"; done
    todo+=("$e")
    pc_do "mkdir -p $S"
    pc_do "python3 $NX/r8nt_score.py jobs --prep $X/prep --scores $S --tag $tag$flags --out $O/score_jobs.jsonl > $O/score_jobs.out 2>&1"
    pc_do "sed -i 's#\"/usr/bin/python3\"#\"/workspace/r8ns/syspy/bin/python3\"#' $O/score_jobs.jsonl && cat $O/score_jobs.jsonl >> $allj"
  done
  [ ${#todo[@]} -gt 0 ] || { echo "ZZSCORE_NOTHING_TO_DO"; return 0; }
  # the pool: runbook step 9 form, but in the foreground of THIS (nohup'd) runner, a clean env as on Thor, <= POD_MAXJOBS scorers (default 3:
  # the pod has 7.65 cores and a 50 GB cgroup, thor_pool reads the HOST /proc/meminfo so its 35 GB gate cannot see the cgroup limit)
  pc_do "[ ! -e /home/nvidia/NAVSIM_YIELD ] || { echo ZZREFUSE_navsim_yield_marker; exit 9; }"
  pc_do "env -u PYTHONPATH -u TANITAD_REPO -u R8_LAUNCH_TREE -u R8_EVAL_KIT -u R8_BATTERY_CODE OMP_NUM_THREADS=6 python3 /home/nvidia/navsim-thor/code/thor/thor_pool.py --jobs $allj --state $X23/navtest/pool_state_$RUNNER.json --max-jobs \${POD_MAXJOBS:-3} > $X23/navtest/pool_$RUNNER.out 2>&1"
  pc_assert_grep 'ZZPOOLENDZZ' $X23/navtest/pool_$RUNNER.out ZZFAIL_pool_not_ended
  if [ $DRY = 0 ]; then
    ! grep -qE '^ZZ[0-9]+-[1-9][0-9]*-' $X23/navtest/pool_$RUNNER.out || { echo ZZFAIL_pool_job_failed; grep -E '^ZZ[0-9]+-[1-9]' $X23/navtest/pool_$RUNNER.out | tail -2; exit 20; }
  else echo "DRY_ASSERT: no 'ZZ<n>-<k>=1+-' (failed job) line in pool_$RUNNER.out"; fi
  for e in "${todo[@]}"; do
    dir=${e%%|*}; rest=${e#*|}; tag=${rest%%|*}; arms=${rest#*|}
    O=$X23/navtest/$dir; S=$O/scores_navtest; flags=""
    for a in ${arms//|/ }; do flags="$flags --arm $a"; done
    pc_do "python3 $NX/r8nt_score.py finalize --prep $X/prep --scores $S --tag $tag$flags --order-ref $X/controls/STOP_navtest.csv > $O/finalize.out 2>&1"
    for a in ${arms//|/ }; do
      name=${a%%=*}
      pc_assert_grep '"status": *"PASS"' $S/r8nt_${tag}_$name/r8nt_${tag}_$name.counts.json "ZZFAIL_counts_${dir}_$name"
      pc_assert_grep '"rows_jsonl_tokens": *12146' $S/r8nt_${tag}_$name/r8nt_${tag}_$name.counts.json "ZZFAIL_rows12146_${dir}_$name"
      pc_emit "ZZSCORED_r8nt_${tag}_$name"
    done
    stage_mark "score_$dir"
  done
}
