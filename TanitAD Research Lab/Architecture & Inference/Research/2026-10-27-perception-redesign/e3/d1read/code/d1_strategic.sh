#!/bin/bash
# d1_strategic.sh -- MM 4a3d05 2026-11-29: the STRATEGIC family BESIDE the refcv9 D1 verdict (PI 2026-11-16: the strategic pause ended; every eval reports it in full).
# REPORT-ONLY: the sealed D1 rule (REFCV9_DESIGN 4.4) has three clauses and this adds none. refcv9 arms train --no-strategic, so the computable strategic rows are
# taniteval.nav_compliance ROUTE FOLLOWING (plan / gstr / anchor vs the TRUE nav command, with shuffled / zero / flipped interventions), paired episode-cluster bootstrap,
# D1 - K2, via scratchpad k2dc/e2_strategic_navcomp.py (the tool used for the E2 K2DC02 read, 11-20; its control REF - REF must read exactly 0.0).
# Waits (300 s polls, <= 18 h) for Thor's D1 roll AWAIT-S6C AND the end of the dev-box S6c scoring (a ZZD1S6C- line after a REAL start), so two scorers never share the box.
# Then: pulls D1_READ/E2_{K2,K0}_pf/dump_s{0,1} + D1_ROLE_MAP.json to F:/refcv9_e3/d1_read_K2DC02/pf (sha256 per file), asserts slot K2 = D1 / slot K0 = K2,
# runs the tool with the code exported at 57abcfe2 (code_57abcfe2bb8d: nav_compliance carries scatter_selbank), labels sha256 2c6abfe3370fcad5 checked.
export PATH="/usr/bin:/bin:$PATH"
S=C:/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35/4a3d05c7-0ead-4eba-a77c-659814aeb9bf/scratchpad
LOG=$S/AUTO_D1STRAT.txt; SLOG=$S/AUTO_D1S6C_K2DC02.txt
OUT=/home/nvidia/r8ns/r9e3/runs/D1_READ; D=/f/refcv9_e3/d1_read_K2DC02; P=/f/refcv9_e3/d1_read_K2DC02/pf; C=/f/refcv9_e3/d1_read_K2DC02/code_57abcfe2bb8d
LABELS=E:/Projects/TanitAD-artifacts/_s2build-copy-20260919/release/v8/s2_labels_v8_eval.jsonl.gz
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
th() { timeout 120 ssh -n -o ConnectTimeout=20 tanitad-thor-wifi "$1" 2>/dev/null | tr -d '\r'; }
die() { say "ZZD1STRAT-$1ZZ $2"; exit 6; }
say "START (pid $$)"
for i in $(seq 1 216); do
  A=$(th "grep -cE 'AWAIT-S6C' $OUT/ROLL_STATUS.txt 2>/dev/null")
  E=$(awk '/START \(pid [0-9]+\) mode REAL/ {f=1; e=""} f && /ZZD1S6C-/ {e=$0} END {print e}' "$SLOG" 2>/dev/null)
  [ "${A:-0}" -ge 1 ] 2>/dev/null && [ -n "$E" ] && break
  [ -n "$(th "test -e $OUT/ROLL_ABORTED && echo y")" ] && die ROLLABORT "the D1 roll aborted: no strategic rows"
  sleep 300
done
[ "${A:-0}" -ge 1 ] 2>/dev/null && [ -n "$E" ] || die TIMEOUT "AWAIT-S6C=${A:-?} scoring-end='${E}' after 18 h"
say "roll AWAIT-S6C and scoring ended ($E)"
[ ! -e "$P" ] || die EXISTS "$P exists: MM"
[ "$(sha256sum "$LABELS" | cut -c1-16)" = 2c6abfe3370fcad5 ] || die LABELS "labels sha256 != 2c6abfe3370fcad5"
mkdir -p "$P" || die MKDIR "$P"
L="E2_K2_pf/dump_s0 E2_K2_pf/dump_s1 E2_K0_pf/dump_s0 E2_K0_pf/dump_s1 D1_ROLE_MAP.json"
th "cd $OUT && find $L -type f -print0 | sort -z | xargs -0 sha256sum" > "$D/pf.sha256"
[ -s "$D/pf.sha256" ] || die THORSHA "no sha256 list for $L"
timeout 1800 ssh -n -o ConnectTimeout=20 tanitad-thor-wifi "cd $OUT && tar -cf - $L" | tar --force-local -xf - -C "$P" || die PULL "tar stream failed"
(cd "$P" && sha256sum -c --quiet "$D/pf.sha256") > "$D/pf_check.txt" 2>&1 || die PULLSHA "sha256 mismatch: $(head -3 "$D/pf_check.txt" | tr '\n' ' ')"
say "pulled $(wc -l < "$D/pf.sha256") files sha256-equal"
tr -d '[:space:]' < "$P/D1_ROLE_MAP.json" | grep -q '"slot_K2":{"is":"D1"' || die ROLEMAP "D1_ROLE_MAP.json does not say slot K2 = D1"
tr -d '[:space:]' < "$P/D1_ROLE_MAP.json" | grep -q '"slot_K0":{"is":"K2"' || die ROLEMAP "D1_ROLE_MAP.json does not say slot K0 = K2"
W() { cygpath -w "$1"; }
k=0
while :; do
  PYTHONPATH="$(W $C/taniteval);$(W $C/stack)" CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 \
    bash $S/memgate.sh "$PY" -X utf8 "$S/k2dc/e2_strategic_navcomp.py" --labels "$LABELS" --out-dir "$(W $D/strategic)" --ref K2 \
    --arm "D1:0=$(W $P/E2_K2_pf/dump_s0)" --arm "D1:1=$(W $P/E2_K2_pf/dump_s1)" --arm "K2:0=$(W $P/E2_K0_pf/dump_s0)" --arm "K2:1=$(W $P/E2_K0_pf/dump_s1)" \
    --n-boot 2000 > "$D/strategic.log" 2>&1 < /dev/null
  rc=$?; [ $rc = 75 ] || break
  k=$((k + 1)); [ $k -ge 24 ] && break
  sleep 300
done
say "ZZD1STRAT-END rc $rc: $(tail -2 "$D/strategic.log" | tr '\n' ' ' | cut -c1-240)"
exit $rc
