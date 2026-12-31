#!/bin/bash
# H-HACT2-12 (PREREG_HACT2L.md), detached. Runs under the name chain_dose.sh, so that chain_sim.sh waits for it and the scenes' planner step borrows the machine from it. 1: the training drives in two halves. 2: the teachers Of0, Of1. 3: bar 1; not met: end, no student. 4: every scene judged by the teacher that never saw its drive. 5: the student If0. 6: bars 2 and 3. DRY=1 with BAR1=0|1: says what it would do.
. /home/nvidia/hact/env.sh; W2=$H/work2; I=$W2/infer; T=$H/COMMIT.teach; export COMMIT_FILE=$T
say() { echo "$(date -u +%FT%TZ) $*"; }; die() { say "ZZTEACH_FAIL $*"; exit 1; }
do_() { if [ "${DRY:-0}" = 1 ]; then say "DRY $*"; else "$@"; fi; }
rel() { [ -n "${TOK:-}" ] && $PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; gpu_lock.release('$TOK')" >/dev/null 2>&1 9>&-; TOK=""; }
lock() { [ "${DRY:-0}" = 1 ] && return 0; exec 9>"$LOCKF"; flock -w 14400 9 || die lock; export R7_GPU_LOCK=$W/gpu_token.lock
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do TOK=$($PY -c "import sys; sys.path.insert(0,'$R7CODE'); import gpu_lock; print(gpu_lock.acquire('hact',0,log=lambda m:None) or 'NONE')" 9>&- 2>/dev/null | tail -n 1); [ -n "$TOK" ] && [ "$TOK" != NONE ] && break; sleep 10; done
  [ -n "$TOK" ] && [ "$TOK" != NONE ] || die token; export R10RL_GPU_LOCK_TOKEN=$TOK; trap rel EXIT; }
[ -s $T ] && [ -s $H/run_h2.teach.sh ] && [ -s $H/teach_read.py ] && [ -s $H/halves.py ] && [ -s $H/PREREG_HACT2L.md.sha256 ] || die "something is not there"
C12=$(cut -c1-12 $T); S=$H/tree_$C12/stack/scripts; [ -s $S/hact2_read.py ] || die "no tree $C12"; grep -q '"status": "PASS"' $H/gate/G-SUITE_$C12.json || die "suite record $C12"; say "ZZTEACH_START $C12"
[ -s $W2/pack2_x.h1.npz ] || do_ $PY $H/halves.py $W2 || die halves
lock; [ "${DRY:-0}" = 1 ] || rm -f "$YF"      # the long run was held back with it; from here on this chain has the machine
do_ bash $H/run_h2.teach.sh Of0 Of1 9>&- || die "teachers"
if [ "${DRY:-0}" = 1 ]; then r="ZZTEACHREAD bar1 $([ "${BAR1:-1}" = 1 ] && echo MET || echo NOT)"; else $PY $H/teach_read.py teachers $S > $W2/READ_TEACH1.txt 2>&1 || { tail -n 3 $W2/READ_TEACH1.txt; die "read 1"; }; r=$(tail -n 1 $W2/READ_TEACH1.txt); fi
say "$r"; case $r in "ZZTEACHREAD bar1 MET"*) ;; "ZZTEACHREAD bar1 NOT"*) say "ZZTEACH_DONE no student"; exit 0;; *) die "read 1 says nothing";; esac
[ -s $W2/soft_Of.npz ] || do_ env PYTHONPATH=$H/tree_$C12/stack $PY $S/hact2_read.py soft --runs $H/runs2/Of0,$H/runs2/Of1 --packs $W2/pack2_train.npz,$W2/pack2_x.npz --cells $W2/p1/cells.npy,$W2/px/cells.npy --out $W2/soft_Of.npz 9>&- || die "beliefs"
if [ "${DRY:-0}" = 1 ]; then say "DRY halves away"; else for f in train.h0 train.h1 x.h0 x.h1; do g=$W2/pack2_$f.npz; [ -e "$g" ] && { echo "$(date -u +%FT%TZ) deleted $g ($(du -sh "$g" | cut -f1), made again by halves.py)" >> $H/sim/DELETIONS.log; rm -f "$g"; }; done; fi      # nothing after the beliefs reads them
do_ bash $H/run_h2.teach.sh If0 9>&- || die "student"
if [ "${DRY:-0}" != 1 ]; then $PY $H/teach_read.py student $S > $W2/READ_TEACH2.txt 2>&1 || { tail -n 3 $W2/READ_TEACH2.txt; die "read 2"; }; say "$(tail -n 1 $W2/READ_TEACH2.txt)"; fi; say ZZTEACH_DONE
