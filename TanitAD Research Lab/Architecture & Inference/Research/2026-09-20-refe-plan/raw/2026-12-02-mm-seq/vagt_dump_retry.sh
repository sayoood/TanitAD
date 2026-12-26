#!/bin/bash
# MM 2026-12-02 ~22:10Z. The VAGT dump runner (after_shuf_seq step 4) stopped at CTRL-CTX at 21:57:02Z: "mat1 and mat2 must have the same dtype,
# but got BFloat16 and Float". The defect: vagt_dump._cmd_ctrlctx left the heads on cpu while the ctx came from cuda autocast. FIXED (heads moved to
# a.device, mirroring the dump path; pinned by vagt/dump/tests/test_ctrlctx_device.py with a deliberate-regression arm). The VAGT read chain (cmd 67760)
# refused on that marker at 21:57:28Z (exit 3, while waiting in phase 1; it is resumable by markers).
# This driver: (0) moves aside ONLY that CTRLCTX marker (it must contain "BFloat16 and Float"); then up to 6 attempts of run_vagt_dump.sh behind cgate 9000.
# Between attempts ONLY DUMP_*.FAILED markers holding "MemoryError" are moved aside (the 21:53Z VDAC failure was a commit MemoryError caused by another
# session's ~9.5 GB); any other failure stops here (exit 2). Before each attempt, the read chain is relaunched if its log ends with a REFUSED on a DUMP_ marker.
# Log: mm/seq/vagt_dump_retry.log (UTC).
export PATH="/usr/bin:/bin:/mingw64/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
LOG=/e/Projects/TanitAD-artifacts/mm/seq/vagt_dump_retry.log
M=/f/vagt_run/markers
RL=/f/vagt_run/read/READ_CHAIN.log
PYG=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
CG=E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py
say() { echo "[$(date -u +%FT%TZ)] VAGTRETRY $*" >> $LOG; }
aside() { local b=$(basename "$1"); say "moving $b aside ($2): $(head -c 200 "$1" | tr '\n' ' ')"; mv "/f/vagt_run/markers/$b" "/f/vagt_run/markers/$b.aside_$(date -u +%Y%m%dT%H%M%S)_$2"; }
relaunch_read() {
  [ -f /f/vagt_run/read/markers/ALL.DONE ] && return 0
  tail -1 $RL | grep -q "REFUSED: F:/vagt_run/markers/DUMP_" || return 0
  local out; out=$(CMDFILE='E:\Projects\TanitAD-artifacts\vagt\readchain\run_vagt_read.cmd' powershell -NoProfile -Command - < /e/Projects/TanitAD-artifacts/ttcveto/hist/launch_chain.ps1.txt 2>&1 | tr -d '\r')
  say "read chain relaunched: $out"
  echo "$out" | grep -o 'ProcessId=[0-9]*' | cut -d= -f2 > /e/Projects/TanitAD-artifacts/mm/seq/vagt_read.pid
}
say "start pid $$"
if [ -f $M/DUMP_CTRLCTX.FAILED ]; then
  grep -q "BFloat16 and Float" $M/DUMP_CTRLCTX.FAILED && aside $M/DUMP_CTRLCTX.FAILED dtypefix || { say "DUMP_CTRLCTX.FAILED is not the fixed dtype defect; stop"; exit 2; }
fi
for i in 1 2 3 4 5 6; do
  [ -f $M/DUMP_ALL.DONE ] && break
  for f in $M/DUMP_*.FAILED; do
    [ -f "$f" ] || continue
    grep -q MemoryError "$f" && aside "$f" memoryerror || { say "attempt $i: $f is not a MemoryError, stop: $(head -c 300 "$f")"; exit 2; }
  done
  relaunch_read
  say "attempt $i: run_vagt_dump.sh behind cgate 9000"
  $PYG -I $CG 9000 7200 -- "C:/Program Files/Git/usr/bin/bash.exe" /e/Projects/TanitAD-artifacts/vagt/dump/run_vagt_dump.sh >> /f/vagt_run/logs/dump_stdout.log 2>&1 < /dev/null
  say "attempt $i: rc $?; markers: $(ls $M | grep -i dump | tr '\n' ' ')"
done
[ -f $M/DUMP_ALL.DONE ] && say "DUMP_ALL.DONE" || { say "DUMP_ALL.DONE absent after the attempts; stop"; exit 1; }
