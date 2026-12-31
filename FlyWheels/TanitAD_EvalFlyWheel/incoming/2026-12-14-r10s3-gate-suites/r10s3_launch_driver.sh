#!/usr/bin/env bash
# r10s3_launch_driver.sh -- one S3 arm from "commit C is on GitHub" to "training runs". MM 4a3d05, 2026-12-14, after R10-BEV's rl2_driver.sh (fired 2026-12-13).
# usage: bash r10s3_launch_driver.sh <C 40-hex> <nt-r10s3h-s0 | nt-r10s3f-s0> [first step, default 1] [last step, default 9]
#  1 ship the tree   2 dry bind (fills the argv) + pull it   3 Thor suite (one per commit)   4 bind (GPU, ~2 h)   5 dev-box half (~55 min)
#    step 3 first waits until Thor's read / label / probe queues are gone (the suite's tests start files named like the trainer; a queue that sees one skips its step)
#  6 wait for 3 + 4 + 5   7 dry gate, gate (PI approval file needed)   8 dry fire, fire (needs the gate's PASS token)   9 first-minutes checks
# Grep-only polls; stops at the FIRST refusal (ZZR10S3-STOP in the .done file). Resume = the same command with the step that stopped. R10-F: start at 2 (tree and suite exist).
set -u
C="${1:?commit}"; ARM="${2:?arm}"; FROM="${3:-1}"; TO="${4:-9}"; C12="${C:0:12}"
case "$ARM" in nt-r10s3h-s0|nt-r10s3f-s0) ;; *) echo "arm $ARM"; exit 2;; esac
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; G="${R10S3_WORK:-/c/Users/Admin/r10s3_gate}"; mkdir -p "$G"; H=tanitad-thor-wifi; NT=/home/nvidia/r8ns/nt; T="$G/${C12}_$ARM"; LOG="$T.driver.log"; DONE="$T.done"; rm -f "$DONE"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }; die() { say "ZZR10S3-STOP $*"; echo "ZZR10S3-STOP $*" > "$DONE"; exit 1; }
rsh() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 "$H" "$@" | tr -d '\r'; }
MODES="$NT/r10s3_thor_modes_$C12.sh"; FILLED="$T.filled.argv.json"
dry() { rsh "bash $MODES $C $ARM $1 2>&1" > "$T.$1.log"; grep -q "$2" "$T.$1.log" || die "$1: $(grep -E 'REFUSED' "$T.$1.log" | head -n 1 | cut -c1-300)"; say "$1 OK"; }
bg() { rsh "test -e $NT/r10s3_$1_${C12}_$ARM.out && echo EXISTS || { nohup setsid bash $MODES $C $ARM $1 > $NT/r10s3_$1_${C12}_$ARM.out 2>&1 < /dev/null & echo pid \$!; }"; }
marker() { rsh "grep -hoE '$2|ZZNTPRELAUNCH-REFUSEDZZ|ZZNTGATE-FAIL[A-Z]*|ZZNTBIND-FAIL[A-Z]*' $NT/r10s3_$1_${C12}_$ARM.out 2>/dev/null | tail -n 1"; }
wait_for() { local s; for i in $(seq 1 "$3"); do s="$(marker "$1" "$2")"; case "$s" in "$2") return 0;; ZZ*) die "$1: $s (read $NT/r10s3_$1_${C12}_$ARM.out)";; esac; sleep 120; done; die "$1: no result after $(($3 * 2)) min"; }
on() { [ "$FROM" -le "$1" ] && [ "$TO" -ge "$1" ]; }
say "ZZR10S3-START C=$C arm=$ARM steps $FROM..$TO"
if on 1; then bash "$KIT/r10s3_ship_tree.sh" "$C" > "$T.ship.log" 2>&1; grep -q '^ZZR10S3SHIP-OK' "$T.ship.log" || die "ship: $(tail -n 1 "$T.ship.log")"; say "1 tree shipped"; fi
if on 2; then scp -q -o BatchMode=yes "$KIT/r10s3_thor_modes.sh" "$H:$MODES" || die "scp modes"; dry drybind ZZNTBIND-DRYOKZZ
  F="$NT/r10s3_filled/$C12/$ARM.argv.json"; scp -q -o BatchMode=yes "$H:$F" "$FILLED" || die "pull the filled argv"; [ "$(sha256sum < "$FILLED" | cut -c1-64)" = "$(rsh "sha256sum < $F" | cut -c1-64)" ] || die "filled argv differs after the pull"; say "2 filled argv sha256 $(sha256sum < "$FILLED" | cut -c1-16)"; fi
if on 3; then for i in $(seq 1 200); do q="$(rsh "bash $MODES $C $ARM queues" | tail -n 1)"; [ "$q" = ZZR10S3QUEUES-NONE ] && break; [ $((i % 6)) = 1 ] && say "3 waiting for Thor's queues: ${q:-no answer}"; sleep 240; done
  [ "$q" = ZZR10S3QUEUES-NONE ] || die "Thor's queues still alive after 13 h: ${q:-no answer} (the suite beside them can make them skip a read)"
  A1XS_COMMIT="$C" bash "$KIT/r10s3_thor_suite.sh" > "$T.suite.log" 2>&1; grep -q ZZA1XSUITE-STARTED-OKZZ "$T.suite.log" || die "suite launch: $(grep REFUSED "$T.suite.log" | head -n 1)"; say "3 Thor suite started"; fi
if on 4; then r="$(bg bind)"; case "$r" in pid*) say "4 bind started $r";; *) die "bind: an earlier output file exists: read it, then resume at 5 (it passed) or use a new commit";; esac; fi
if on 5; then L="$T.devbox.log"; rm -f "$L.end"; [ -s "$FILLED" ] || die "no $FILLED (run step 2)"
  cat > "$T.devbox.cmd" <<CMD
@echo off
set "PATH=C:\\Program Files\\Git\\usr\\bin;C:\\Program Files\\Git\\bin;%PATH%"
"C:\\Program Files\\Git\\bin\\bash.exe" -c "export PATH=/usr/bin:/bin:\$PATH; bash '$KIT/r10s3_devbox_pinned.sh' $C $ARM '$(cygpath -m "$FILLED")'; echo rc \$? > '$L.end'" > "$(cygpath -w "$L")" 2>&1 < NUL
CMD
  sed -i 's/$/\r/' "$T.devbox.cmd"
  powershell -NoProfile -Command "\$su = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200}; \$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='cmd /c \"$(cygpath -w "$T.devbox.cmd")\"'; ProcessStartupInformation=\$su}; 'rc {0} pid {1}' -f \$r.ReturnValue, \$r.ProcessId" > "$T.wmi.txt" 2>&1
  grep -q '^rc 0' "$T.wmi.txt" || die "dev half did not start: $(tr -d '\r\n' < "$T.wmi.txt" | cut -c1-200)"; say "5 dev-box half started ($(tr -d '\r\n' < "$T.wmi.txt"))"; fi
if on 6; then for i in $(seq 1 150); do S="$NT/suite_$C12/steps.log"; s="$(marker bind ZZNTBIND-OKZZ) $(rsh "grep -hoE 'ZZA1XSUITE-DONE-(PASS|FAIL)ZZ' $S 2>/dev/null | tail -n 1")"; d="$(grep -hoE '^ZZR10S3DEV-[A-Z]+(-[A-Z]+)?' "$T.devbox.log" 2>/dev/null | tail -n 1)"
    [ $((i % 6)) = 1 ] && say "6 waiting: $s $d"; case "$s" in *REFUSED*|*BIND-FAIL*|*DONE-FAIL*) die "pre-gate piece failed: $s";; esac
    if [ -e "$T.devbox.log.end" ] && [ "$d" != ZZR10S3DEV-SHIP-OK ]; then die "dev-box half: $(tail -n 1 "$T.devbox.log" | cut -c1-240)"; fi
    case "$s $d" in "ZZNTBIND-OKZZ ZZA1XSUITE-DONE-PASSZZ ZZR10S3DEV-SHIP-OK") break;; esac; sleep 240; done
  case "$s $d" in "ZZNTBIND-OKZZ ZZA1XSUITE-DONE-PASSZZ ZZR10S3DEV-SHIP-OK") say "6 bind + suite + dev half OK";; *) die "pre-gate pieces not done after 10 h: $s $d";; esac; fi
if on 7; then f=$(rsh "df -BG --output=avail $NT | tail -n 1 | tr -dc 0-9"); [ "${f:-0}" -ge 21 ] || die "Thor has ${f} GB free (< 21) before the gate"; dry drygate ZZNTGATE-DRYOKZZ
  r="$(bg gate)"; case "$r" in pid*) say "7 gate started $r";; *) die "gate: an earlier output file exists: read it first";; esac; wait_for gate ZZNTGATE-PASSZZ 240; say "7 gate PASS"; fi
if on 8; then dry dryfire ZZNTFIRE-DRYOKZZ; r="$(bg fire)"; case "$r" in pid*) say "8 fire started $r";; *) die "fire: an earlier output file exists: read it first";; esac; wait_for fire ZZNTFIRE-OKZZ 90; say "8 fire OK (supervisor up)"; fi
if on 9; then R="$NT/runs/$ARM"; for i in 1 2 3 4 5 6; do sleep 600; c="$(rsh "grep -c 'resumed hier at step 12478' $R/train.log; grep -c ZZGATEOK- $R/sup_$ARM.log; tail -n 1 $R/metrics.jsonl | cut -c1-16" | tr '\n' ' ')"; say "9 first checks (try $i): $c"
    case "$c" in "1 "[1-9]*step*) say "ZZR10S3-FIRED"; echo ZZR10S3-FIRED > "$DONE"; exit 0;; esac; done; die "first checks not as the runbook expects after 60 min: $c"; fi
say "ZZR10S3-STEPS-DONE $FROM..$TO"; echo "ZZR10S3-STEPS-DONE $FROM..$TO" > "$DONE"
