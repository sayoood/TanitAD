#!/bin/bash
# MM starter (not landed): start4.sh lr|s1.  2026-12-15: replaces start3 after both chains had finished SHIP (lr also MINT).
# Holds the follow-up chain until (1) L2_BCE's chain is DONE, and (2) R10-H's dev-box half has released the box: RefCV9 writes
# C:/Users/Admin/r10s3_gate/R10H_DEVBOX_RELEASED.txt when it is over (or at 10:00 local on 12-16 if it never started).
# If that file never appears (its script died), the hold ends at 2026-12-16T10:30Z.  Then: s1 asks l2fu_trigger.py first and
# skips its mint when the trigger says NO (the triggers are exclusive: outcome 1 -> s1, outcome 3 or 2 with CI-hi < 0 -> lr);
# lr goes straight to its landed chain, which asks the same trigger.
export PATH="/usr/bin:/bin:/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0:$PATH"
A=$1; RUN=/c/Users/Admin/l2fu_$A; L=$RUN/logs/start.log; B=/c/Users/Admin/l2bce
REL=/c/Users/Admin/r10s3_gate/R10H_DEVBOX_RELEASED.txt; CAP=$(date -u -d 2026-12-16T10:30:00Z +%s)
PYD=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe
ts() { date -u +%FT%TZ; }
echo "$(ts) start4 $A pid $$" >> $L
until [ -f $B/markers/CHAIN.DONE ]; do sleep 60; done; echo "$(ts) L2_BCE chain done" >> $L
until [ -f $REL ] || [ "$(date -u +%s)" -ge "$CAP" ]; do sleep 60; done
if [ -f $REL ]; then echo "$(ts) R10-H released the dev box" >> $L; else echo "$(ts) no release file by the cap: going on" >> $L; fi
if [ $A = s1 ]; then
  V=$($PYD -I $RUN/kit/l2fu_trigger.py C:/Users/Admin/l2bce/l2bce_read.json s1) || { echo "$(ts) trigger rc $?" >> $L; exit 1; }
  case "$V" in
    GO) echo "$(ts) trigger GO: mint and train" >> $L;;
    NO*) echo "$V" > $RUN/markers/NOT_TRIGGERED; echo "[$(ts)] not triggered: $V (start4 asked first; mint skipped)" >> $RUN/CHAIN.log; echo "$(ts) not triggered: $V" >> $L; exit 0;;
    *) echo "$(ts) trigger said: $V" >> $L; exit 1;;
  esac
fi
# 2026-12-17 (MM): the lr train died at step 500 when C: hit 0 bytes; the relaunch resumes from <out>/state.  Hold on C: >= 9 GB
# AND on the release file being present (RefCV9 deletes it the moment R10-H's dev-box half starts), re-checked together each pass.
n=0; while f=$(df -Pk /c | awk 'NR==2{print int($4/1048576)}'); [ "${f:-0}" -lt 9 ] || [ ! -f $REL ]; do [ $((n % 30)) -eq 0 ] && echo "$(ts) C: ${f:-?} GB free (need 9), release file $([ -f $REL ] && echo present || echo ABSENT): waiting" >> $L; n=$((n+1)); sleep 120; done
export L2_MINT_COMMIT_MB=14000
echo "$(ts) chain $A (C: $f GB free)" >> $L; exec bash $RUN/kit/l2fu_chain.sh $A
