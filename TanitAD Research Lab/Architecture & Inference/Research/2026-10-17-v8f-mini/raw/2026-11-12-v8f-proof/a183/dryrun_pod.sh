#!/bin/bash
# dryrun_pod.sh -- ADD183 pod CPU dry run on REAL data (no GPU: CUDA_VISIBLE_DEVICES=-1, nice 19, 1 thread; everything under /workspace/v8proof/a183/dryrun).
#  A  selfcheck of INTW_s0_p1 (the trainer's own gate incl. the train-only reach probe r1 on a real batch)
#  B  a 2-step CPU phase-1 run from the same argv (proves the checkpoint: only the adapter moves vs RH_s0)
#  C  selfcheck of INTW_s0_p2 with --init-ckpt = B's checkpoint (r3, K-B2 lineage on the real bank)
# Judges A and C with a183_chain.judge_selfcheck (a 2-step B is judged by compare_state). Ends with ZZ DRYRUN DONE.
R=/workspace/v8proof; Q=$R/a183; D=$Q/dryrun
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$Q/tree_a183/stack:$Q/tree_a183/stack/scripts:$Q/tree_a183
PY="nice -n 19 $R/venv/bin/python -P"
T=$Q/tree_a183/stack/scripts/v8f_mini_train.py
mkdir -p $D
echo "start $(date -u +%FT%TZ)" > $D/progress.txt
mk() { # mk <unit> <out> [init] [steps]  -> argv json for the trainer: dry argv with --out/--device (+ init/steps)
  $R/venv/bin/python -P - "$1" "$2" "${3:-}" "${4:-}" <<'PYEOF'
import json, sys
u, out, init, steps = sys.argv[1:5]
a = json.load(open("/workspace/v8proof/a183/dry/%s.argv.json" % u))["argv"]
a[a.index("--out") + 1] = out
a[a.index("--device") + 1] = "cpu"
if init:
    a[a.index("--init-ckpt") + 1] = init
if steps:
    a[a.index("--steps") + 1] = steps
json.dump(a, open(out + ".args.json", "w"))
PYEOF
}
mkdir -p $D/A $D/B $D/C
mk INTW_s0_p1 $D/A
$PY $T $(python3 -c "import json;print(' '.join(json.load(open('$D/A.args.json'))))" 2>/dev/null) --selfcheck-only > $D/A.log 2>&1
echo "A rc $? $(date -u +%FT%TZ)" >> $D/progress.txt
echo "ZZ DRYRUN DONE" >> $D/progress.txt
