#!/bin/bash
# DERIVED FOR SCR-REWEIGHT by code/build_scr_scripts.py from attr/pod/r10_navtest_read_attr.sh (named edits only; see EDITS there). Do not hand-edit.
# DERIVED FOR THE R10-SCR ATTRIBUTION READ by code/build_attr_scripts.py from the arm-read kit's pod/r10_navtest_read.sh (named edits only; see EDITS there). Do not hand-edit.
# DERIVED FOR THE R10 ARM READS by code/build_r10_scripts.py from the A1X-C kit's pod/a1xc_navtest_read.sh (named edits only; see EDITS there). Do not hand-edit.
# DERIVED FOR A1X-C by code/build_kit_scripts.py from A1's code/x2x3_navtest_read.sh (named edits only; see the EDITS table there). Do not hand-edit.
# x2x3_navtest_read.sh <TAG> <CKPT> <MD5> <KNOCK none|on|off> [SMOKE20|FULL]  -- ONE navtest read of ONE checkpoint, arms R8_LEGAL + R8_LEGAL_s1.
# Derived from r8nt_wiseft_LAUNCH.sh (itself from r8nt_navtest_read_LAUNCH.sh): the A-R8-NS1 gates G0/G1/G2, K0/KD on CUDA, the GPU token,
# the same bridge flags and post-gate.  DIFFERENCES: no R8_RT / PRIOR / PRIV arms (PREREG sec. 3 primary = R8_LEGAL, mean of inference
# seeds 0 and 1); the go gate is $R10ACK (the MM writes the PI go + frozen prereg blob shas there); KNOCK=on|off routes
# the roll through gate_knockout.py (X3) instead of r8ns_bridge_wrap.py.  Output: $X23/navtest/<TAG>[_SMOKE20]/bridge_navtest.
#   nohup setsid bash x2x3_navtest_read.sh a1 $A1RUN/ckpt_ema_12478.pt <md5> none FULL > nt_a1.out 2>&1 < /dev/null &
# Markers: ZZREFUSE_<why> / ZZNAVTESTDONE_<TAG>.   NOT EXECUTED (written 2026-12-02; no GPU anywhere).  Scoring = r8nt_score.py (runbook).
set -u
. /workspace/r8ns/x2x3kit/r10/r10_env_attr.sh
FHK=${FHK:-/workspace/r8ns/x2x3kit/scrrw}; SCRD=$NTD/r10read/scr_reweight; X23=$SCRD; mkdir -p $SCRD
SCR_GO=$NTD/GO_SCRRW_CONFIRM.txt   # the MM writes it with the PI go; no script of this kit does
x2x3_gpu_protocol "$0" "$@"
TAG=${1:?tag}; CK=${2:?ckpt}; MD5=${3:?md5}; KNOCK=${4:?none|on|off}; MODE=${5:-FULL}
case "$KNOCK" in none|on|off) ;; *) echo ZZREFUSE_knock_arg; exit 9;; esac
case "$MODE" in SMOKE20|FULL) ;; *) echo ZZREFUSE_mode; exit 9;; esac
KIT=$C/x2x3; PREP=$X/prep; INP=$NT/inputs/navtest_inputs.json.gz; BANK=$NT/frame_bank; LOGS=$NT/nsdata/openscene/navsim_logs/test
if [ $MODE = SMOKE20 ]; then OUT=$X23/navtest/${TAG}_SMOKE20; TF="--tokens-file $PREP/smoke20_tokens.json"; NEXP=20; LAB="VALIDATION ONLY (x2x3 smoke20 $TAG knock=$KNOCK)"
else OUT=$X23/navtest/$TAG; TF=""; NEXP=12146; LAB="SCR-REWEIGHT navtest fan dump $TAG (rank key blended; the dump is not a result), B_POD CUDA"; fi
mkdir -p $OUT; cd $OUT; export R7_GPU_LOCK=$OUT/x2x3_gpu_token.lock; date -Is > $OUT/started.txt
[ -s $SCR_GO ] || { echo ZZREFUSE_no_go_ack; exit 10; }
[ "${TANITAD_R10_EVAL_RANK:-}" = blended ] || { echo ZZREFUSE_eval_rank_not_blended; exit 9; }
[ -s "$FHK/fan_dump_scr.py" ] && [ -s "$FHK/scr_core.py" ] || { echo ZZREFUSE_no_fan_dump_scr_py; exit 13; }
[ "$(md5sum $CK | cut -c1-32)" = "$MD5" ] || { echo ZZREFUSE_md5; exit 10; }
for f in $INP $SPEED $ROAD $CFG $BANK/index.json; do [ -s "$f" ] || { echo "ZZREFUSE_missing_$(basename $f)"; exit 11; }; done
[ "$KNOCK" = none ] || [ -s $KIT/gate_knockout.py ] || { echo ZZREFUSE_no_knockout_kit; exit 11; }
$PY -c "import json,sys; d=json.load(open('$PREP/G1_CHECK.json')); sys.exit(0 if d['verdict']=='PASS' and d['facts']['n_tokens_inputs']==12146 else 1)" || { echo ZZREFUSE_G1; exit 11; }
[ "$(ps -u nvidia -o comm= | awk '$1 ~ /^python/' | wc -l)" = 0 ] || { echo ZZREFUSE_python_busy; exit 12; }
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 15 ] || { echo ZZREFUSE_disk_lt15G; exit 12; }
R8_TEST_CKPT=$CK R8_TEST_CONFIG=$CFG R8_TEST_DEVICE=cuda $PY $T/r8ns_cuda_controls.py $P $OUT/cuda_controls.json > $OUT/cuda_controls.log 2>&1
[ "$($PY -c "import json;print(json.load(open('$OUT/cuda_controls.json')).get('K0_pass'))")" = True ] || { echo ZZREFUSE_K0; exit 13; }
DEDUP=""; [ "$($PY -c "import json;print(json.load(open('$OUT/cuda_controls.json')).get('KD_pass'))")" = True ] && DEDUP="--exact-dedup"
TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('scrrw-nt-$TAG',0,log=lambda m:None) or 'NONE')")
[ "$TOK" != NONE ] || { echo ZZREFUSE_token; exit 14; }
BARGS=(--split navtest --arms R8_LEGAL,R8_LEGAL_s1 --inputs $INP --speed $SPEED --bank1 $BANK --bank1-kind navtest --logs-root $LOGS --road-plane $ROAD
  --ckpt $CK --config $CFG --ckpt-md5 $MD5 --label "$LAB" --device cuda --precision auto --threads 6 --out $OUT/bridge_navtest $TF --gpu-lock-token $TOK $DEDUP)
if [ "$KNOCK" = none ]; then $PY $FHK/fan_dump_scr.py $P/code --fan-dump on --expect-n 149 -- "${BARGS[@]}" > $OUT/bridge_navtest.log 2>&1
else $PY $KIT/gate_knockout.py $P/code --x3-knockout $KNOCK --expect-layers 4 -- "${BARGS[@]}" > $OUT/bridge_navtest.log 2>&1; fi
$PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')"
if [ "$KNOCK" != none ]; then   # the record must exist and agree with the arm
  $PY - $OUT/bridge_navtest/x3_knockout_record.json $KNOCK <<'PYEOF' || { echo ZZREFUSE_x3_record; exit 16; }
import json, sys
r = json.load(open(sys.argv[1])); k = sys.argv[2]
ends = [x for v in r["gates_at_end"].values() for x in v]
ok = r["x3_knockout_flag"] == k and r["n_gates"] == 4 and r["rc"] == 0 and (r["mode"] == "knockout") == (k == "on")
ok = ok and (all(x == 0.0 for x in ends) if k == "on" else any(x != 0.0 for x in ends))
sys.exit(0 if ok else 1)
PYEOF
fi
$PY - $OUT/bridge_navtest $NEXP > $OUT/post_gate.log 2>&1 <<'PYEOF' || { echo ZZREFUSE_post_gate; exit 17; }
import json, os, sys
d, n = sys.argv[1], int(sys.argv[2]); bad = []
for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
    m = json.load(open(os.path.join(d, f"seam_{arm}.manifest.json")))
    if m.get("partial") is not False or m.get("n_missing") != 0 or m.get("n_cv_standin_rows") != 0 or m.get("n_rows") != n:
        bad.append(f"{arm}: {m.get('n_rows')} rows partial={m.get('partial')}")
    if (m.get("KPR") or {}).get("verdict") != "PASS":
        bad.append(f"{arm}: KPR {m.get('KPR')}")
    nz = vv = 0
    for ln in open(os.path.join(d, f"rows_{arm}.jsonl")):
        r = json.loads(ln)
        if r.get("source") == "refcv8":
            nz += any(abs(x) > 0 for x in r["r8_nav"]); vv += float((r.get("vmax") or {}).get("v_max_valid", 0.0)) > 0
    if nz or vv:
        bad.append(f"{arm}: LEGAL feed violated r8_nav_nonzero={nz} v_max_valid={vv}")
print("QQPOST", json.dumps(bad)); sys.exit(1 if bad else 0)
PYEOF
$PY -c "
import json, sys
r = json.load(open(sys.argv[1] + '/fan_dump_record.json')); n = int(sys.argv[2])
assert r['verdict'] == 'OK', r
for arm in ('R8_LEGAL', 'R8_LEGAL_s1'):
    a = r['arms'][arm]
    assert a['n_tokens'] == n and a['rows_crosscheck']['status'] == 'PASS' and a['rows_crosscheck']['n_model_rows_without_fan'] == 0, a
" $OUT/bridge_navtest $NEXP || { echo ZZREFUSE_fan_dump_record; exit 18; }
date -Is > $OUT/navtest_done.txt; echo ZZNAVTESTDONE_$TAG
