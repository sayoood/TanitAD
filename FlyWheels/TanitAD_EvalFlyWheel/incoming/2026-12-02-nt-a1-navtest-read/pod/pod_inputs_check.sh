#!/bin/bash
# pod_inputs_check.sh -- DRY, READ-ONLY (CPU, stat/find only) check of every input path the three B_POD runners read
# (pod_ctrl.sh = C, pod_nt.sh = N, pod_x3.sh = X, + the kit scripts they call).  Never writes, never takes the GPU, runs nothing else.
#   bash /workspace/r8ns/x2x3kit/pod_inputs_check.sh
# One line per path:  <STATUS> <used-by> <group> pod=<bytes> thor=<bytes|-> <path>   (<note>)
#   STATUS  PRESENT  exists and (file: size == Thor size | dir: summed file bytes >= Thor's)
#           PARTIAL  exists but smaller than Thor (rsync still running or died: that group's DONE marker is on Thor podxfer/run2/<G>.DONE)
#           MISSING  does not exist
#           CHILD-OK / CHILD-MISSING  a file inside a transferred directory (existence only: Thor sizes of single children were not taken)
#           LOCAL-OK / LOCAL-MISSING  pod-local input that is NOT in the transfer list (the MM places it; "thor=-")
# Thor sizes are those of C:/Users/Admin/qland/pod_b_pod/sizes.tsv (find -type f -printf %s, taken 2026-12-02 on Thor).
set -u
. /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh
PK=/workspace/r8ns/x2x3kit
NT_INP=$NT/inputs/navtest_inputs.json.gz; NT_BANK=$NT/frame_bank; NT_LOGS=$NT/nsdata/openscene/navsim_logs/test; PREP=$X/prep
np=0; nt=0; nm=0; nl=0
sumdir() { find "$1" -type f -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{print s+0}'; }
emit() { echo "$1 $2 $3 pod=$4 thor=$5 $6${7:+   ($7)}"; }
# F <used> <group> <path> <thor_bytes> [note] | D (dir, summed) | C (child, exists) | L (pod-local, exists)
F() { local p=$3 e=$4 b
  if [ -f "$p" ]; then b=$(stat -c %s "$p"); if [ "$b" = "$e" ]; then emit PRESENT $1 $2 $b $e "$p" "${5:-}"; np=$((np+1)); else emit PARTIAL $1 $2 $b $e "$p" "${5:-}"; nt=$((nt+1)); fi
  else b=$(find "$(dirname "$p")" -maxdepth 1 -name ".$(basename "$p").*" -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{print s+0}')
       if [ "$b" -gt 0 ]; then emit PARTIAL $1 $2 $b $e "$p" "rsync temp file only"; nt=$((nt+1)); else emit MISSING $1 $2 0 $e "$p" "${5:-}"; nm=$((nm+1)); fi; fi; }
D() { local p=$3 e=$4 b
  if [ -d "$p" ]; then b=$(sumdir "$p"); if [ "$b" -ge "$e" ]; then emit PRESENT $1 $2 $b $e "$p" "${5:-}"; np=$((np+1)); else emit PARTIAL $1 $2 $b $e "$p" "${5:-}"; nt=$((nt+1)); fi
  else emit MISSING $1 $2 0 $e "$p" "${5:-}"; nm=$((nm+1)); fi; }
C() { if [ -e "$3" ]; then emit CHILD-OK $1 $2 "$(stat -c %s "$3" 2>/dev/null)" - "$3" "${4:-}"; np=$((np+1)); else emit CHILD-MISSING $1 $2 0 - "$3" "${4:-}"; nm=$((nm+1)); fi; }
L() { if [ -e "$3" ]; then emit LOCAL-OK $1 $2 "$(stat -c %s "$3" 2>/dev/null)" - "$3" "${4:-}"; np=$((np+1)); else emit LOCAL-MISSING $1 $2 0 - "$3" "${4:-}"; nm=$((nm+1)); fi; }

echo "pod_inputs_check $(date -u +%FT%TZ) host=$(hostname)"
# ---- S1: code + scorer backend + navtest prep/controls ---------------------------------------------------------------------------
D CNX S1 /workspace/r8ns/code 80217566 "kit code: thor/ pkg/ tree/ navtest_read/ navtrain/ batt/ retime/"
D CNX S1 /workspace/navsim-thor 16761752 "scorer backend (thor_pool, finalize, navsim-v11, w3)"
D CNX S1 /workspace/r8ns/overlay_scipy 0 "empty on Thor too"
D N S1 /workspace/r8ns/navtest_read/prep 1002726 "G1_CHECK, shard_k*of4, smoke20_tokens"
D N S1 /workspace/r8ns/navtest_read/controls 60702625 "STOP_navtest.csv = finalize --order-ref only"
C CNX S1 $C/thor/r8ns_bridge_wrap.py "roll wrapper"
C CNX S1 $C/thor/r8ns_cuda_controls.py "K0/KD on CUDA"
C CNX S1 $P/code/run_bridge8.py "bridge"
C CNX S1 $P/code/refcv8_bridge.py "bridge"
C CNX S1 $P/code/navsim_bars8.py "K6 reader"
C CNX S1 $R7CODE/gpu_lock.py "GPU token"
C CNX S1 $ROAD "road plane"
C NX S1 $SPEED "speed limits (launcher refuses without it)"
C C S1 $C/tree/taniteval/adapters/navsim_ci.py "K6 estimator"
C CNX S1 $C/navtrain/navtrain_cache_score.py "sample scorer"
C NX S1 $NX/r8nt_score.py "navtest scoring jobs/finalize"
C NX S1 $NX/score_navtest8_thor.py "navtest shard scorer"
C NX S1 /home/nvidia/navsim-thor/code/thor/thor_pool.py "pool"
C NX S1 /home/nvidia/navsim-thor/code/thor/finalize_navtest_arm.py "finalize"
C CNX S1 /home/nvidia/navsim-thor/code/thor/navsim_v1_thor.py "scorer wrapper"
C CNX S1 /home/nvidia/navsim-thor/code/w3/run_v1.py "W3 scorer"
C NX S1 /home/nvidia/navsim-thor/src/navsim-v11/navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml "navtest scene filter"
C N S1 $PREP/G1_CHECK.json "launcher G1"
C NX S1 $PREP/smoke20_tokens.json "SMOKE20"
C N S1 $PREP/shard_k0of4.json "scoring shard"
C N S1 $PREP/shard_k3of4.json "scoring shard"
C N S1 $X/controls/STOP_navtest.csv "order-ref"
# ---- S2A / S2B / S2C: checkpoints and A1 run files ----------------------------------------------------------------------------------
F CNX S2A /workspace/r8ns/navtrain_sel/wiseft/ckpt_mod2/ckpt_wiseft_mod2_DEC.pt 403204417 "A0 = theta_DEC"
F CNX S2A /workspace/r8ns/ckpt/config.json 88390 "bridge config"
F C S2A $A1RUN/metrics.jsonl 5415720 "K7 P-GRAD rows"
F - S2A $A1RUN/config.json 5044724 "not read by the runners"
F - S2A $A1RUN/summary.json 2479 "not read by the runners"
F - S2A $A1RUN/zerograd_gate.json 8513 "not read by the runners"
for s in 1560 3120 6239 9359 12478; do F CNX S2B $A1RUN/ckpt_ema_$s.pt $([ $s = 12478 ] && echo 403212861 || echo 403211693) "A1 EMA snapshot"; done
F C S2B $A1RUN/ckpt_ema_0.pt 403208125 "K0W"
F C S2B $A1RUN/ckpt_0.pt 403242563 "K0W"
F NX S2B /workspace/r8ns/ckpt/ckpt_ema_48852.pt 403200712 "refcv8 EMA (X3 arms; PRIOR load)"
for s in 1560 3120 6239 9359; do F - S2B $A1RUN/ckpt_$s.pt 403251242 "RAW snapshot (pod_sel.sh, reported beside)"; done
F - S2B $A1RUN/ckpt_12478.pt 403252535 "RAW snapshot (pod_sel.sh)"
D C S2C /workspace/r8ns/nt/launch_tree 459788216 "nt_controls NT_TREE"
# ---- S3: navtrain registered sample (K controls + selection) ---------------------------------------------------------------------
F CN S3 $SAMPLE 192181 "2,089 tokens"
D CN S3 $N/inputs 1398943 "sample inputs"
D CN S3 $N/nsexp 944515349 "sample metric cache"
D CN S3 $N/nsdata 1863721205 "maps + openscene"
D CN S3 $N/navsim_logs 437142625 "30 sample logs (list-copied)"
D CN S3 $N/frame_bank 3784543329 "sample frame bank"
C CN S3 $SAMPLE_INP "roll input"
C CN S3 $SAMPLE_BANK/index.json "roll bank"
C CN S3 $SAMPLE_LOGS "roll logs root"
C CN S3 $N/nsexp/r8sel_navtrain "scorer exp"
C CN S3 $N/nsdata/openscene "scorer data"
C CN S3 $N/nsdata/maps "scorer maps"
# ---- S4: navtest (the FULL reads and scoring) -------------------------------------------------------------------------------------------
D NX S4 $NT/inputs 8188529 "navtest inputs"
D NX S4 $NT/navsim_logs 31098194 "navtest logs (31 MB copy; the launcher reads nsdata/openscene/navsim_logs/test instead)"
D NX S4 $NT/nsexp 3271497016 "navtest metric cache"
D NX S4 $NT/nsdata 2456005502 "maps + openscene (incl. the 1 GB navsim_logs/test the launcher reads)"
D NX S4 $NT/frame_bank 22849885376 "navtest frame bank"
C NX S4 $NT_INP "launcher INP"
C NX S4 $NT_BANK/index.json "launcher BANK"
C NX S4 $NT_LOGS "launcher LOGS"
C NX S4 $NT/nsexp/w3_navtest_v1 "scorer EXP (score_navtest8_thor.py)"
C NX S4 $NT/nsdata/maps "scorer maps"
C NX S4 $NT/nsdata/openscene "scorer DATA"
# ---- pod-local (NOT in the transfer list) ------------------------------------------------------------------------------------------
L CNX LOCAL $PY "tanitad-train venv python"
L NX LOCAL /home/nvidia/venvs/navsim-cpu/bin/python "scorer venv (py3.9 lives in /root/.local/share/uv/python: lost on a pod rebuild)"
L CNX LOCAL /workspace/r8ns/syspy/bin/python3 "B_POD shim"
L CNX LOCAL /workspace/locks/gpu.lock "GPU lock"
for f in x2x3_env.sh x2x3_roll_sample.sh x2x3_score_sample.sh x2x3_navtest_read.sh gate_knockout.py x3_identity_check.py nt_decide_rules.py nt_controls.py nt_common.py nt_k6.py; do L CNX LOCAL $PK/x2x3/$f "kit (unchanged)"; done
for f in pod_common.sh pod_ctrl.sh pod_nt.sh pod_x3.sh pod_roll_wt.sh wrong_token_wrap.py pod_k5_check.py; do L CNX LOCAL $PK/$f "this build"; done
L NX LOCAL $PK/a1_md5.txt "MM must write: md5 list of the A1 checkpoints (pod_sel.sh, pod_nt.sh, pod_x3.sh)"
L NX LOCAL $NTD/AMENDMENT_ACK_X2X3.txt "MM must write (FULL reads refuse without it)"
L X LOCAL $C/x2x3/gate_knockout.py "launcher KIT=\$C/x2x3: pod_x3.sh links /workspace/r8ns/code/x2x3 -> x2x3kit/x2x3"
L C LOCAL $X23/pod_k0.out "pod_k0 output (needs ZZK0POD_DONE)"
L C LOCAL $X23/pod_sel.out "pod_sel output (needs ZZSEL_ema_DONE)"
echo "ZZINPUTS_SUMMARY present_or_ok=$np partial=$nt missing=$nm"
