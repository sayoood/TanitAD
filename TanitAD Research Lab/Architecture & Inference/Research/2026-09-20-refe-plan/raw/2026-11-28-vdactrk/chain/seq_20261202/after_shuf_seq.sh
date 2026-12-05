#!/bin/bash
# MM 2026-12-02 ~06:10Z. GPU dump sequencer, run after VAGT shuf leaves the GPU.
# Why sequential: a C1 dump process has peaked near 7.6 GB commit (commit log), and the dev box has about 14.5 GB free with nothing big running,
# so two dumps at once do not fit (the 11-30 s1 and 12-01 shuf crashes were commit exhaustion beside a live job).
# Order (FCFS from the queue): 1 VDAC-TRK chain resume (navtest dump -> assemble -> verify_nt) -> 2 VDAC verify-dir guard (REHEARSAL_DUMP item 2)
#   -> 3 VDAC HC40 hook (only if 1 gave CHAIN.DONE) -> 4 VAGT dump runner (HC40 then navtest; it checks VAGT CHAIN.DONE itself).
# A failure in 1-3 does not stop 4. Log: E:/Projects/TanitAD-artifacts/mm/seq/after_shuf_seq.log (UTC).
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
L=E:/Projects/TanitAD-artifacts/mm/seq/after_shuf_seq.log
say() { echo "[$(date -u +%FT%TZ)] $*" >> "$L"; }
VM=F:/vagt_run/markers
DM=F:/vdactrk_run/markers
say "seq start pid $$; waiting for VAGT CHAIN.DONE or CHAIN.FAILED (shuf training holds the GPU)"
until [ -f $VM/CHAIN.DONE ] || [ -f $VM/CHAIN.FAILED ]; do sleep 120; done
say "VAGT chain ended: $(ls $VM | tr '\n' ' ')"

# 1. VDAC-TRK chain resume: train/ZG markers are all DONE, so it goes straight to the dump.
say "1 VDAC chain start"
bash /e/Projects/TanitAD-artifacts/vdactrk/chain/run_vdt_chain.sh >> F:/vdactrk_run/logs/chain_stdout.log 2>&1 < /dev/null
say "1 VDAC chain rc $?; markers: $(ls $DM | tr '\n' ' ')"

if [ -f $DM/CHAIN.DONE ]; then
  # 2. CTRL-PLAN guard over every finished log (the dump saves a log before its rc 4, and a re-run skips it).
  ( source E:/Projects/TanitAD-artifacts/vdactrk/chain/vdt_env.sh
    CUDA_VISIBLE_DEVICES=-1 $PYD "$PKG/raw/2026-11-28-vdactrk/vdt_dump.py" --verify-dir F:/vdactrk_run/dump_nt > F:/vdactrk_run/logs/verify_dir.log 2>&1 < /dev/null
    echo "rc $?" >> F:/vdactrk_run/logs/verify_dir.log )
  say "2 verify-dir: $(tail -1 F:/vdactrk_run/logs/verify_dir.log)"
  # 3. VDAC HC40 hook (dump the three heads on the 40 HC40 logs, assemble, IoU, calibrate).
  say "3 HC40 hook start"
  bash /e/Projects/TanitAD-artifacts/vdactrk/hc40hook/run_hc40_hook.sh >> F:/vdactrk_run/logs/hc40_stdout.log 2>&1 < /dev/null
  say "3 HC40 hook rc $?; markers: $(ls $DM | grep HC40 | tr '\n' ' ')"
else
  say "1 gave no CHAIN.DONE: skipping 2 and 3"
fi

# 4. VAGT dump runner.
say "4 VAGT dump start"
bash /e/Projects/TanitAD-artifacts/vagt/dump/run_vagt_dump.sh >> F:/vagt_run/logs/dump_stdout.log 2>&1 < /dev/null
say "4 VAGT dump rc $?; markers: $(ls $VM | grep -i dump | tr '\n' ' ')"
date -u +%FT%TZ > E:/Projects/TanitAD-artifacts/mm/seq/after_shuf_seq.DONE
say "seq DONE"
