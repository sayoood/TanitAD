#!/bin/bash
# MM 2026-12-02 ~22:00Z. The VDAC HC40 dump died on its 40th (last) log at 21:53:19Z with a MemoryError
# (commit free 2,008 MB at 21:52:14Z in mm/commitlog/commit_20261202T1835.tsv; another session's simulation tools held ~9.5 GB then).
# hc40_heads_dump.py skips logs whose npz exists (39/40 kept, l.96), so a relaunch redoes only that log.
# This runs run_hc40_hook.sh behind cgate (9000 MB) up to 6 times. ONLY a HC40_*.FAILED marker whose text holds "MemoryError" is moved
# aside and retried; any other failure stops here (exit 2) for the MM to inspect. Once HC40_ALL.DONE exists it runs post_vdac.sh, whose earlier
# run exited 3 at 21:54:50Z on that marker while still in W1 (nothing after W1 had run; it is resumable by POST_<step>.DONE markers).
# Log: mm/seq/vdac_hc40_retry.log (UTC).
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
LOG=/e/Projects/TanitAD-artifacts/mm/seq/vdac_hc40_retry.log
M=/f/vdactrk_run/markers
PYG=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
CG=E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py
say() { echo "[$(date -u +%FT%TZ)] HC40RETRY $*" >> $LOG; }
say "start pid $$"
for i in 1 2 3 4 5 6; do
  [ -f $M/HC40_ALL.DONE ] && break
  for f in $M/HC40_*.FAILED; do
    [ -f "$f" ] || continue
    if grep -q MemoryError "$f"; then
      b=$(basename "$f")
      say "attempt $i: moving $b aside (MemoryError): $(head -c 200 "$f" | tr '\n' ' ')"
      mv "/f/vdactrk_run/markers/$b" "/f/vdactrk_run/markers/$b.aside_$(date -u +%Y%m%dT%H%M%S)_memoryerror"
    else
      say "attempt $i: $f is not a MemoryError, stop: $(head -c 300 "$f")"; exit 2
    fi
  done
  say "attempt $i: run_hc40_hook.sh behind cgate 9000"
  $PYG -I $CG 9000 7200 -- "C:/Program Files/Git/usr/bin/bash.exe" /e/Projects/TanitAD-artifacts/vdactrk/hc40hook/run_hc40_hook.sh >> /f/vdactrk_run/logs/hc40_stdout.log 2>&1
  rc=$?
  say "attempt $i: rc $rc; markers: $(ls $M | grep HC40 | tr '\n' ' ')"
done
[ -f $M/HC40_ALL.DONE ] || { say "HC40_ALL.DONE absent after the attempts; stop"; exit 1; }
say "HC40_ALL.DONE; running post_vdac.sh"
bash /e/Projects/TanitAD-artifacts/vdactrk/post/post_vdac.sh >> /f/vdactrk_run/logs/post_stdout.log 2>&1
say "post_vdac.sh rc $?"
