#!/usr/bin/env bash
# DERIVED from stack/scripts/r10wps_prelaunch.sh (git blob d16dd1f0d0ee) by r10scr_kit/gen/mk_kit.py -- edits: S0-header, S1-arm, S2-arm-case, S3-say-tag, S4-usage, S5-code-not-bev-tree, S6-argv-copy-fill
#   (replaces the WPS dose check), S7-prereg-seal, S8-other-run-guard, S9-cost-approval-check, S10-profile, S11-labeller-env + metric-cache + bridge preflights (replace the WPS labels md5), S12-stage-record, S13-gate-needs-cost.
# R10-SCR (PREREG_R10SCR, sealed 2026-12-05) pre-launch kit: profile r10scr, arm nt-r10scr-s0, a WARM RESTART from A1's step-12,478 ckpt.pt staged into --out (R1/R2, kept from r10wps_prelaunch.sh).
# Modes: bind | gate | fire (+ --dry-run). ENV in EVERY mode: R10SCR_METRIC_CACHE (the NAVSIM v1.1 metric-cache ROOT covering every train token) and R10SCR_PDM_CODE_DIR (the staged labeller code dir; PREREG_R10SCR S2:
#   /home/nvidia/r8ns/nt/r10_code) fill the argv's two `@@FILL:` markers into a COPY (r10scr_fill_argv.py). REFUSES, every mode: an unsealed prereg (launch_gate._R10_PREREG_BLOB), an unresolved marker, a PENDING token,
#   a --code that resolves to R10-BEV's tree (nt/launch_tree), and (fire always; bind/gate when real) ANY other nt run that is live or has a runs/<arm> without summary.json done:true.
#   gate: --pi-cost-approval is REQUIRED in a real gate (SCR's pace, ~11.7-12.4 s/step ESTIMATED, is above the 9.8 cap). The kit only CHECKS such a file (arm, max_s_per_step, pi_verbatim); it never writes one.
#   Fire only AFTER R10-BEV's run has ended (gpu_take refuses a non-empty GPU).
# Everything below this line is r10bev_prelaunch.sh's header, kept for the record (it describes the R10-BEV kit and A1X-C; read the lines above for what is different).
# A1X-C (PREREG_NT_DECIDE_AMENDMENT2) pre-launch kit: profile refcv8-nt-x4c, arm nt-a1x-cont-s0. Modes: bind | gate | fire (+ --dry-run).
# H-NT-DECIDE-1 PRE-LAUNCH kit (profile refcv8-nt): bind -> gate -> fire. refcv8_prelaunch.sh's structure, with NT's
# arm, profile, argv (COMMITTED by nt_argv.py / closed by nt_close.py: no assembly, no gs-measure) and NT preflights.
#
#   THOR : nt_prelaunch.sh bind --code /home/nvidia/r8ns/nt/launch_tree --commit SHA40 [--arm nt-a1-s0]
#              G-MAP-OVERFIT then G-BOX-OVERFIT binding records (closure_run.py --binding, MAIN arm only per A19) for
#              THIS arm's argv sha -- refcv8's map template (refcv8_bind_map.args.tpl) + the NT box template
#              (refcv8nt_bind_box.args.tpl: OPTION B, the NT frame set), GPU, ~34 + ~82 min INHERITED
#          nt_prelaunch.sh gate --code ... --commit SHA40 [--arm A] [--devbox-evidence DIR] [--suite-verdict F]
#              preflights, then launch_gate.py run --profile refcv8-nt --stage thor ... -> PASS_<c12>.json (hours)
#          nt_prelaunch.sh fire --code ... --commit SHA40 [--arm A]       (the MASTER MIND's step: verify == MATCH,
#              manifest, sup_refcv7.sh) -- never run by an agent that was told not to launch
#   ANY  : nt_prelaunch.sh --dry-run <mode> ...   prints what it WOULD run; touches nothing, takes no lock.
#
# ⛔ THOR GPU PROTOCOL (MM 2026-10-21): every GPU step takes /home/nvidia/refcv7_post/thor_gpu.lock (blocking, <= 2 h)
# AND requires `nvidia-smi --query-compute-apps` to be EMPTY once it holds the lock; the GPU is never shared.
# Kept from refcv8_prelaunch.sh: verdicts are read from ARTIFACTS (token / closure / record JSON), never from $? and
# never through a pipe; every child closes the lock fds (9, 200); no pgrep -f / pkill -f; markers are ZZ...ZZ.
set -u
DRY=0; if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
MODE="${1:-}"; shift || true
_VENV_PY=/home/nvidia/venvs/tanitad-train/bin/python
PY="${PYTHON:-$( [ -x "$_VENV_PY" ] && echo "$_VENV_PY" || echo python3 )}"
export MSYS_NO_PATHCONV=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && { pwd -W 2>/dev/null || pwd; })"
ARM=nt-r10scr-s0; OUTROOT="${OUT_ROOT:-/home/nvidia/r8ns/nt}"; LOCKF=/home/nvidia/refcv7_post/thor_gpu.lock
NT=/home/nvidia/r8ns/nt; LAB=$NT/labels/a1; ACK=$NT/inputs/AMENDMENT_ACK_NT.txt
ACK_MD5=bd49cf77b455671ad03527d6c897b666                     # = git blob 38175992... (profile amendment_ack)
THETA_DEC=/home/nvidia/r8ns/navtrain_sel/wiseft/ckpt_mod2/ckpt_wiseft_mod2_DEC.pt; THETA_DEC_MD5=dad4cb5b5fb316922b4e9a7e85cee8f8
V9_EVAL_MD5=6b5c7f207cffc3b7eb3cd527fd433599
CODE=""; COMMIT=""; DEVEV=""; SUITE=""; PICOST=""
while [ $# -gt 0 ]; do case "$1" in
  --code) CODE="$2"; shift 2;; --commit) COMMIT="$2"; shift 2;; --arm) ARM="$2"; shift 2;;
  --devbox-evidence) DEVEV="$2"; shift 2;; --suite-verdict) SUITE="$2"; shift 2;; --pi-cost-approval) PICOST="$2"; shift 2;;
  --out-root) OUTROOT="$2"; shift 2;;
  *) echo "REFUSED: unknown argument $1"; exit 2;; esac; done
case "$ARM" in nt-r10scr-s0) ;; *) echo "REFUSED: --arm must be nt-r10scr-s0 (R10-SCR; R10-WPS is launched by r10wps_prelaunch.sh, R10-BEV by r10bev_prelaunch.sh, A1X-C by a1x_prelaunch.sh, A1 by nt_prelaunch.sh)"; exit 2;; esac

say() { echo "[r10scr-prelaunch:$MODE:$ARM] $*"; }
die() { say "REFUSED: $*"; echo "ZZNTPRELAUNCH-REFUSEDZZ"; exit 10; }
need() { for v in "$@"; do [ -n "${!v}" ] || die "--$(echo "$v" | tr 'A-Z_' 'a-z-') is required for '$MODE'"; done; }
pyval() { "$PY" -c "$1" "${@:2}" 9>&- 200>&- | tr -d '\r'; }   # a value, never a status
argv_get() { pyval 'import json,sys; d=json.load(open(sys.argv[1])); a=d["argv"] if isinstance(d,dict) else d; print(a[a.index(sys.argv[2])+1] if sys.argv[2] in a else "")' "$ARGV" "$1"; }
NT_PENDING=$NT/NT_LAUNCH_PENDING                 # MM 2026-10-22 00:45: the L7 capture chain yields to NT when this exists
gpu_take() {  # the protocol: the yield marker, then a blocking lock, then an EMPTY GPU
  # the marker FIRST so a queued chain exits before its next step (we then wait at most one step); it is LEFT in place
  # -- the MM clears it after the A1 launch
  touch "$NT_PENDING" 9>&- 200>&- || die "cannot write the yield marker $NT_PENDING"
  say "yield marker $NT_PENDING present (left in place for the MM)"
  exec 9>"$LOCKF"; say "waiting for the Thor GPU lock (blocking, <= 2 h)"; flock -w 7200 9 || die "the Thor GPU lock stayed held for 2 h"
  NAPPS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')"
  [ "$NAPPS" = 0 ] || die "the GPU is not empty under the lock ($NAPPS compute app(s)): never share the GPU"
}

[ -n "$MODE" ] || { echo "usage: r10scr_prelaunch.sh [--dry-run] bind|gate|fire --code DIR --commit SHA40 [--arm nt-r10scr-s0]  (env R10SCR_METRIC_CACHE, R10SCR_PDM_CODE_DIR)"; exit 2; }
need CODE COMMIT
[ "${#COMMIT}" = 40 ] || die "--commit must be 40 chars"
# R10-SCR (S5): R10-BEV trains from $NT/launch_tree (its supervisor re-reads code from it): an SCR tree there would replace the running arm's code. The SCR tree lives elsewhere
# (e.g. $NT/launch_tree_r10scr_<c12>). Compared after resolving symlinks / trailing slashes. (Same rule as r10wps_prelaunch.sh W9.)
CODE_R="$(readlink -f "$CODE" 2>/dev/null || echo "$CODE")"; CODE_R="${CODE_R%/}"; BEV_TREE_R="$(readlink -f "$NT/launch_tree" 2>/dev/null || echo "$NT/launch_tree")"; BEV_TREE_R="${BEV_TREE_R%/}"
{ [ "${CODE%/}" != "$NT/launch_tree" ] && [ "$CODE_R" != "$BEV_TREE_R" ]; } || die "--code resolves to R10-BEV's tree $NT/launch_tree: use a separate tree, e.g. $NT/launch_tree_r10scr_${COMMIT:0:12}"
C12="${COMMIT:0:12}"; ARGV_GIT="$CODE/stack/ops/runs.d/$ARM.argv.json"; ARGV="$OUTROOT/r10scr_filled/$C12/$ARM.argv.json"; BD="$OUTROOT/bind_${C12}_$ARM"
GATE_OUT="$OUTROOT/gate_${C12}_$ARM"; WORK="$GATE_OUT/prelaunch"; EVO="$CODE/stack/ops/refcv8nt_eval_remap_thor.json"
[ -f "$ARGV_GIT" ] || die "no committed argv at $ARGV_GIT"
# R10-SCR (S6-S9). In EVERY mode, before anything is copied, filled or bound:
#  S7 the prereg is SEALED: launch_gate._R10_PREREG_BLOB of THIS tree is a 40-hex git blob (None = R10-PREREG open: the token would be INCOMPLETE; refuse here so no GPU hour is spent).
#  S6 the argv is filled into a COPY (r10scr_fill_argv.py: the two `@@FILL:` markers from R10SCR_METRIC_CACHE / R10SCR_PDM_CODE_DIR; refuses PENDING / any other @@FILL / a changed non-marker token); the copy is
#     what bind, gate, the token and the supervisor all hash. The git file is never written; an existing copy that differs is refused (a bound argv is never rewritten).
#  S8 no OTHER nt run is live or unfinished (fire always; bind / gate when real).
#  S9 a --pi-cost-approval, when given, is a file whose arm is this arm and which carries max_s_per_step > 0 and the PI's verbatim answer. Verdicts are read from values / artifacts, never from $?.
mkdir -p "$WORK" 2>/dev/null
SEAL="$(pyval 'import sys; sys.path.insert(0, sys.argv[1] + "/stack/scripts"); import launch_gate as L; print(L._R10_PREREG_BLOB or "NONE")' "$CODE" 2>/dev/null)"
case "$SEAL" in [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]) ;;
  *) die "R10-PREREG is not sealed: launch_gate._R10_PREREG_BLOB in $CODE reads '$SEAL' (the MM seals PREREG_R10SCR.md and writes its git blob; profile r10scr keeps the item open and the token INCOMPLETE until then)";; esac
mkdir -p "$(dirname "$ARGV")" 2>/dev/null
"$PY" "$HERE/r10scr_fill_argv.py" --git-argv "$ARGV_GIT" --out "$ARGV" > "$WORK/fill_argv.txt" 2>&1 9>&- 200>&-
[ "$(grep -c '^ZZR10SCRFILL-OKZZ' "$WORK/fill_argv.txt")" = 1 ] || die "the R10-SCR argv fill refused: $(tr -d '\r' < "$WORK/fill_argv.txt" | grep -v '^$' | head -4 | tr '\n' ' ')"
say "prereg sealed (blob ${SEAL:0:12}); filled argv: $(tr -d '\r' < "$WORK/fill_argv.txt" | grep -E '^FILL-OK (filled|git_argv_file)' | tr '\n' ' ')"
[ -f "$ARGV" ] || die "no filled argv at $ARGV"

other_runs_guard() {   # S8: nothing else of ours may be training. The process list is read from $R10SCR_PS_FILE when set (tests), else `ps -eo args`; the brackets keep this grep from matching itself.
  local LIST PROC BAD d a D
  if [ -n "${R10SCR_PS_FILE:-}" ]; then LIST="$(cat "$R10SCR_PS_FILE")"; else LIST="$(ps -eo args 2>/dev/null)"; fi
  PROC="$(printf '%s\n' "$LIST" | grep -E 'sup_refcv[7]\.sh nt-|refc_v3_trai[n]\.py' | grep -v -F -e "sup_refcv7.sh $ARM " -e "runs/$ARM" | cut -c1-160)"
  [ -z "$PROC" ] || die "another run's supervisor/trainer is live: $(printf '%s' "$PROC" | head -2 | tr '\n' '|') (R10-SCR fires only after every other nt run has ended)"
  BAD=""
  for d in "$OUTROOT"/runs/*/; do [ -d "$d" ] || continue; a="$(basename "$d")"; [ "$a" = "$ARM" ] && continue
    D="$(pyval 'import json,os,sys; p=os.path.join(sys.argv[1], "summary.json"); print(json.load(open(p)).get("done") is True if os.path.isfile(p) else False)' "$d" 2>/dev/null)"
    [ "$D" = True ] || BAD="$BAD $a"; done
  [ -z "$BAD" ] || die "another nt run is unfinished (runs/<arm> without summary.json done:true):$BAD"
  say "no other nt run is live or unfinished"
}
if [ "$MODE" = fire ] || [ "$DRY" != 1 ]; then other_runs_guard; else say "DRY: other-run guard runs at fire (and in real bind/gate)"; fi

if [ -n "$PICOST" ]; then
  [ -s "$PICOST" ] || die "--pi-cost-approval $PICOST is not a readable file (the kit never creates one: the MM writes it from the PI's own answer)"
  CA="$(pyval 'import json,sys; d=json.load(open(sys.argv[1])); m=d.get("max_s_per_step"); ok=isinstance(m,(int,float)) and not isinstance(m,bool) and m>0 and d.get("arm")==sys.argv[2] and bool(str(d.get("pi_verbatim","")).strip()); print("OK" if ok else "BAD arm=%r max_s_per_step=%r pi_verbatim=%s" % (d.get("arm"), m, bool(d.get("pi_verbatim"))))' "$PICOST" "$ARM" 2>/dev/null)"
  [ "$CA" = OK ] || die "--pi-cost-approval $PICOST is not an approval for $ARM: ${CA:-unreadable} (needs arm == $ARM, max_s_per_step > 0 and the PI's pi_verbatim; A1's / R10-BEV's file is for another arm)"
  say "cost approval OK: $(basename "$PICOST") (arm $ARM)"
fi
case "$MODE" in
# ------------------------------------------------------------------------------------------------------ bind
bind)
  mkdir -p "$BD" 2>/dev/null
  # ⭐ OPTION B (2026-10-22): the NT frame set. refcv8's 16 PhysicalAI frames are not in the NT --v2-cache (bind 701922c:
  # "16 frame-set clips are not in the TRAIN cache"); the SAME frozen selector, run labels-only on the NT TRAIN
  # token-episodes, chose 16 NT frames. The prereg is refcv8's (its bars unchanged); the NT addendum registers the set.
  BAUD="$BD/run_box/audit/raw"; BSRC="$CODE/stack/ops/refcv8_box_audit/raw"; NSRC="$CODE/stack/ops/refcv8nt_box_audit/raw"
  if [ "$DRY" != 1 ]; then
    mkdir -p "$BAUD/visibility" 2>/dev/null
    cp -p "$BSRC/PREREG_G_BOX_OVERFIT.md" "$BAUD/" && cp -p "$NSRC/PREREG_G_BOX_OVERFIT_ADDENDUM_NT.md" "$BAUD/" \
      && cp -p "$NSRC/visibility/gbo_frameset_nt.json" "$BAUD/visibility/" \
      || die "could not prepare the box audit inputs from $BSRC + $NSRC"
    echo "594c71196cc5bbd527fee40b2cb0e3f1  $BAUD/PREREG_G_BOX_OVERFIT.md" | md5sum -c - > /dev/null 2>&1 || die "box audit prereg md5"
    echo "a9515574d356a359e08fc39dbac46d71  $BAUD/PREREG_G_BOX_OVERFIT_ADDENDUM_NT.md" | md5sum -c - > /dev/null 2>&1 || die "NT box addendum md5"
    echo "bb60278ce8d763cc5151cbcc1cb32735  $BAUD/visibility/gbo_frameset_nt.json" | md5sum -c - > /dev/null 2>&1 || die "NT box frame-set md5"
  fi
  # the harness records bind to sha256(json.dumps(argv, separators=(",",":"))) -- THIS arm's argv
  ASHA="$(pyval 'import json,hashlib,sys; d=json.load(open(sys.argv[1])); a=d["argv"] if isinstance(d,dict) else d; print(hashlib.sha256(json.dumps(a,separators=(",",":")).encode()).hexdigest())' "$ARGV")"
  [ "${#ASHA}" = 64 ] || die "could not hash the launch argv"
  [ "$(argv_get --r8-v9-md5)" != PENDING-NT-CORPUS ] || die "the argv still carries PENDING-NT-CORPUS: close NT-CORPUS (nt_close.py) and commit BEFORE binding (the records bind the argv sha)"
  for K2 in map box; do
    TPL="$HERE/refcv8_bind_$K2.args.tpl"; [ "$K2" = box ] && TPL="$HERE/refcv8nt_bind_box.args.tpl"   # OPTION B
    [ -f "$TPL" ] || die "no harness template $TPL"
    "$PY" "$HERE/refcv8_assemble_argv.py" --render-template "$TPL" --sub "CODE=$CODE" --sub "COMMIT=$COMMIT" --sub "ARGV=$ARGV" \
        --sub "ARGV_SHA=$ASHA" --sub "OUT=$BD/run_$K2" --sub "INPUTS=${BIND_INPUTS:-/home/nvidia/refcv7_bind/run_$K2/inputs}" \
        --args-out "$BD/$K2.args" --data-roots-out "$BD/$K2.roots" > "$BD/$K2.render.txt" 2>&1 9>&- 200>&-
    [ "$(grep -c '^RENDERED' "$BD/$K2.render.txt")" = 1 ] || die "template $TPL did not render ($BD/$K2.render.txt)"
  done
  # MM 2026-12-08 capture-DVB preflight: G-DVB's judgement on the model AS THE GATE CAPTURES IT (trainer_capture stops train() at the first data-source call), CPU only, ~20 s.
  # Run on the FINAL argv, AFTER gpu_take (lock held + GPU empty = nothing trains; Thor is unified memory, no Python/RAM job while an arm trains). A --dry-run bind runs NO Python and takes no lock: it only prints the command. A head/labeller attached after the capture point refused the R10-SCR gate after ~2 h of Thor GPU (b2f076ce).
  # The verdict is the marker, never $?. $CAPDVB_PREFLIGHT overrides the script (tests).
  CAPDVB="${CAPDVB_PREFLIGHT:-$HERE/capture_dvb_preflight.py}"
  [ -f "$CAPDVB" ] || die "the capture-point G-DVB preflight script is missing: $CAPDVB"
  if [ "$DRY" = 1 ]; then say "DRY: capture-point G-DVB preflight after the lock: $PY $CAPDVB --tree $CODE --argv-file $ARGV --profile r10scr --out $BD/capture_dvb.json"; say "DRY: (filled argv $ARGV) lock+empty-GPU; map ($(wc -l < "$BD/map.args") args) then box ($(wc -l < "$BD/box.args") args) via closure_run.py --binding for argv sha ${ASHA:0:16}"; echo "ZZNTBIND-DRYOKZZ"; exit 0; fi
  gpu_take  # the preflight runs only now: a FAIL below die()s, and exit closes fd 9 (the lock)
  "$PY" "$CAPDVB" --tree "$CODE" --argv-file "$ARGV" --profile r10scr --out "$BD/capture_dvb.json" > "$BD/capture_dvb.txt" 2>&1 9>&- 200>&-
  [ "$(grep -c '^ZZCAPDVB-PASSZZ' "$BD/capture_dvb.txt")" = 1 ] || die "the capture-point G-DVB preflight did NOT pass ($BD/capture_dvb.txt): $(tr -d '\r' < "$BD/capture_dvb.txt" | grep -v '^$' | head -8 | cut -c1-220 | tr '\n' '|')"
  say "capture-point G-DVB preflight PASS ($BD/capture_dvb.json)"
  for K2 in map box; do
    mapfile -t HARGS < "$BD/$K2.args"; mapfile -t ROOTS < "$BD/$K2.roots"; DR=(); for r in "${ROOTS[@]}"; do [ -n "$r" ] && DR+=(--data-root "$r"); done
    mkdir -p "$BD/run_$K2" 2>/dev/null
    if [ "$K2" = map ]; then REC="$BD/run_map/g_map_overfit.json"; else REC="$BD/run_box/gbo_binding.json"; fi
    ( cd "$CODE" && export PYTHONPATH="$CODE/stack" OMP_NUM_THREADS=8 PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 &&
      /home/nvidia/venvs/tanitad-train/bin/python "$CODE/stack/scripts/closure_run.py" --binding --commit "$COMMIT" --tree "$CODE" \
        --out "$BD/${K2}_closure.json" --result "$REC" "${DR[@]}" -- "${HARGS[@]}" > "$BD/$K2.out" 2>&1 9>&- 200>&- )
    "$PY" "$HERE/refcv8_assemble_argv.py" --assert-closure "$BD/${K2}_closure.json" > "$BD/$K2.closure.txt" 2>&1 9>&- 200>&-
    [ "$(grep -c '^ASSERT-OK' "$BD/$K2.closure.txt")" = 1 ] || die "$K2 closure refused: $(tr -d '\r' < "$BD/$K2.closure.txt" | head -3 | tr '\n' ' ')"
    "$PY" "$HERE/refcv8_assemble_argv.py" --assert-record "$REC" --kind "$K2" > "$BD/$K2.record.txt" 2>&1 9>&- 200>&-
    [ "$(grep -c '^ASSERT-OK' "$BD/$K2.record.txt")" = 1 ] || die "$K2 record refused: $(tr -d '\r' < "$BD/$K2.record.txt" | head -3 | tr '\n' ' ')"
    say "$K2 binding run asserted: closure $BD/${K2}_closure.json, record $REC"
  done
  echo "ZZNTBIND-OKZZ";;
# ------------------------------------------------------------------------------------------------------ gate
gate)
  GATE="$CODE/stack/scripts/launch_gate.py"; PF="$WORK/preflight.txt"
  mkdir -p "$WORK" 2>/dev/null; : > "$PF"
  pf() { echo "$1 $2" >> "$PF"; }
  [ -f "$GATE" ] && pf PF-OK gate-present || pf PF-FAIL gate-present
  # the profile is CLOSED (NT-CORPUS + NT-B1-GUARD): open items make the token INCOMPLETE forever
  NOIX="$(pyval 'import sys; sys.path.insert(0, sys.argv[1] + "/stack/scripts"); import launch_gate as L; print(len(L.PROFILES["r10scr"]["open_items"]), ",".join(i["id"] for i in L.PROFILES["r10scr"]["open_items"]))' "$CODE")"
  NOI="${NOIX%% *}"; [ "$NOI" = 0 ] && pf PF-OK profile-closed || pf PF-FAIL "profile-open-items:${NOIX:-unreadable} (R10-LABEL-ENV closes in launch_gate when the metric cache + labeller env are verified: the MM's edit, never the kit's)"
  V9="$(argv_get --r8-v9-md5)"; [ "${#V9}" = 32 ] && pf PF-OK argv-v9-md5-literal || pf PF-FAIL "argv-v9-md5:$V9"
  # every repo-relative input the profile names (G-CLOCK x4, FIX-4 tau) is IN the shipped tree
  NPI="$(pyval 'import sys; sys.path.insert(0, sys.argv[1] + "/stack/scripts"); import launch_gate as L; p = L.PROFILES["r10scr"]; print("\n".join([*p["clock_reference"], p["nav_tau_record_default"]]))' "$CODE")"
  n_pi=0; while IFS= read -r rel; do [ -n "$rel" ] || continue; n_pi=$((n_pi+1))
    [ -f "$CODE/$rel" ] && pf PF-OK "profile-input:$(basename "$rel")" || pf PF-FAIL "profile-input:$(basename "$rel")"; done <<< "$NPI"
  [ "$n_pi" -eq 5 ] && pf PF-OK profile-inputs-5 || pf PF-FAIL "profile-inputs-$n_pi-of-5"
  # the argv's code paths are THIS tree (the argv embeds the launch_tree path)
  # R10-WPS (W10): the argv's two code-config paths are literals under $NT/launch_tree (--nt-heldout is a REQUIRED VALUE of the gate), and --code is a DIFFERENT tree, so the path is
  # not under $CODE: it must be under $NT/launch_tree/stack/ AND its bytes must equal this tree's copy (Thor-only: the BEV tree's file must exist and hash equal).
  for f in --join-defect-masks --nt-heldout; do P="$(argv_get $f)"; case "$P" in "$NT/launch_tree"/stack/*) REL="${P#"$NT"/launch_tree/}"
      if [ "$DRY" = 1 ]; then [ -s "$CODE/$REL" ] && pf PF-OK "argv-code-path$f" || pf PF-FAIL "argv-code-path$f:not-in-this-tree"
      else [ -s "$P" ] && [ -s "$CODE/$REL" ] && [ "$(sha256sum "$P" | cut -c1-64)" = "$(sha256sum "$CODE/$REL" | cut -c1-64)" ] && pf PF-OK "argv-code-path$f" || pf PF-FAIL "argv-code-path$f:missing-or-differs-from-$CODE/$REL"; fi;;
    *) pf PF-FAIL "argv-code-path$f:$P-not-under-$NT/launch_tree/stack";; esac; done
  # G-EVAL: the eval loader's recorded override names exactly THIS argv's six files (refcv8's names 1 of 4; MM 2026-10-22:
  # + --agent-join / --join3d, which the loader refused by basename at the f5262ea gate)
  [ -f "$EVO" ] && pf PF-OK eval-remap-override || pf PF-FAIL eval-remap-override
  NEV="$(pyval 'import json,sys; o=json.load(open(sys.argv[1])); d=json.load(open(sys.argv[2])); a=d["argv"] if isinstance(d,dict) else d; print(sum(1 for f,p in o.items() if f in a and a[a.index(f)+1]==p), len(o))' "$EVO" "$ARGV" 2>/dev/null)"
  [ "$NEV" = "6 6" ] && pf PF-OK eval-remap-is-argv || pf PF-FAIL "eval-remap-is-argv:${NEV:-unreadable}"
  # S11: the lever's own inputs. Each check reads a VALUE (a marker line / a count), never a status.
  [ "$(pyval 'import json,sys; d=json.load(open(sys.argv[1])); a=d["argv"] if isinstance(d,dict) else d; print("--online-pdm-scorer" in a)' "$ARGV")" = True ] && pf PF-OK argv-lever-flag || pf PF-FAIL "argv-lever-flag:--online-pdm-scorer-absent"
  [ "$(argv_get --r10-label-backend)" = pdm ] && pf PF-OK argv-label-backend-pdm || pf PF-FAIL "argv-label-backend:$(argv_get --r10-label-backend)"
  LP="$(argv_get --r10-label-python)"; PD="$(argv_get --r10-pdm-code-dir)"; MC="$(argv_get --r10-metric-cache)"
  # the labeller workers run under another interpreter (the NAVSIM v1.1 venv). PREREG_R10SCR S2 names it; the committed argv at the build commit did NOT carry the flag (the trainer's own interpreter has no NAVSIM v1.1: UNVERIFIED).
  if [ -n "$LP" ]; then pf PF-OK argv-r10-label-python-present
  else pf PF-FAIL "argv-r10-label-python:absent (PREREG_R10SCR S2: --r10-label-python /home/nvidia/venvs/navsim-cpu/bin/python; the MM adds it to the committed argv and relands)"; fi
  if [ "$DRY" != 1 ] || { [ -n "$PD" ] && [ -d "$PD" ]; }; then
    MISS=""; for f in navsim_pdm_targets.py navsim_dac.py taniteval/bench/navsim/bridge.py; do [ -s "$PD/$f" ] || MISS="$MISS $f"; done
    for f in navsim rasterio; do [ -e "$PD/$f" ] || MISS="$MISS $f"; done
    [ -z "$MISS" ] && pf PF-OK labeller-code-dir || pf PF-FAIL "labeller-code-dir:missing$MISS"
    BR_L="$CODE/taniteval/taniteval/bench/navsim/bridge.py"; BR_S="$PD/taniteval/bench/navsim/bridge.py"
    [ -s "$BR_L" ] && [ -s "$BR_S" ] && [ "$(sha256sum "$BR_L" | cut -c1-64)" = "$(sha256sum "$BR_S" | cut -c1-64)" ] && pf PF-OK bridge-byte-identical || pf PF-FAIL "bridge-byte-identical:staged-differs-from-or-missing-in-$BR_L"
    PROBE='import sys; sys.path.insert(0, sys.argv[1]); import navsim_pdm_targets; from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex as WI; assert "COMFORTABLE" in WI.__members__, "not NAVSIM v1.1"; from taniteval.bench.navsim.bridge import knots_to_navsim; print("R10ENV-IMPORT-OK")'
    if [ -n "$LP" ] && [ -f "$LP" ]; then
      "$LP" -c "$PROBE" "$PD" > "$WORK/labeller_import_probe.txt" 2>&1 9>&- 200>&-
      [ "$(grep -c '^R10ENV-IMPORT-OK' "$WORK/labeller_import_probe.txt")" = 1 ] && pf PF-OK labeller-env-imports || pf PF-FAIL "labeller-env-imports:$(tr -d '\r' < "$WORK/labeller_import_probe.txt" | tail -1 | cut -c1-160)"
    else pf PF-FAIL "labeller-env-imports:--r10-label-python ${LP:-absent} is not a file"; fi
  else pf PF-SKIP "labeller-env:code-dir-not-on-this-box"; fi
  # the metric cache must cover EVERY train token (a token with no cache is a counted, masked sample: the arm would silently train on a subset; the labeller raises above a 2 % failure share)
  NTOK="${R10SCR_N_TOKENS:-99400}"
  if [ "$DRY" != 1 ] || { [ -n "$MC" ] && [ -d "$MC" ]; }; then
    case "$(basename "$MC")" in *sample*) pf PF-FAIL "metric-cache:$MC is a SAMPLE cache (31 logs), not the navtrain pool";; esac
    if [ -d "$MC" ]; then NC="$(find "$MC" -name metric_cache.pkl 2>/dev/null | wc -l | tr -dc 0-9)"   # layout <root>/<log>/<scenario_type>/<token>/metric_cache.pkl
      [ "${NC:-0}" -ge "$NTOK" ] && pf PF-OK "metric-cache-rows:$NC>=$NTOK" || pf PF-FAIL "metric-cache-rows:${NC:-0}-of-$NTOK"
    else pf PF-FAIL "metric-cache-rows:$MC-missing"; fi
  else pf PF-SKIP "metric-cache:store-not-on-this-box"; fi
  # S13 cost: SCR's ESTIMATED 11.7-12.4 s/step is above A1's 9.8 cap, so a real gate needs its OWN PI approval file for THIS arm (validated above when given)
  if [ -n "$PICOST" ]; then pf PF-OK cost-approval-file
  elif [ "$DRY" = 1 ]; then pf PF-SKIP "cost-approval:not-given-in-a-dry-run"
  else pf PF-FAIL "cost-approval:--pi-cost-approval-required (SCR ~11.7-12.4 s/step ESTIMATED > the 9.8 cap; the MM writes the file from the PI's answer, the kit never does)"; fi
  if [ "$DRY" != 1 ]; then
    M="$(md5sum "$ACK" 2>/dev/null | cut -c1-32)"; [ "${#M}" = 32 ] && [ "$M" = "$ACK_MD5" ] && pf PF-OK amendment-ack || pf PF-FAIL "amendment-ack:${M:-missing}"
    M="$(md5sum "$THETA_DEC" 2>/dev/null | cut -c1-32)"; [ "${#M}" = 32 ] && [ "$M" = "$THETA_DEC_MD5" ] && [ "$(argv_get --init-from)" = "$THETA_DEC" ] && pf PF-OK init-from-theta-dec || pf PF-FAIL "init-from:${M:-missing}"
    M="$(md5sum "$(argv_get --r8-v9-labels)" 2>/dev/null | cut -c1-32)"; [ "${#M}" = 32 ] && [ "$M" = "$V9" ] && pf PF-OK md5--r8-v9-labels || pf PF-FAIL "md5--r8-v9-labels:${M:-missing}"
    M="$(md5sum "$(argv_get --r8-v9-labels-eval)" 2>/dev/null | cut -c1-32)"; [ "${#M}" = 32 ] && [ "$M" = "$V9_EVAL_MD5" ] && pf PF-OK md5--r8-v9-labels-eval || pf PF-FAIL "md5--r8-v9-labels-eval:${M:-missing}"
    S="$(sha256sum "$(argv_get --nt-heldout)" 2>/dev/null | cut -c1-64)"; [ "${#S}" = 64 ] && [ "$S" = "$(argv_get --nt-heldout-sha256)" ] && pf PF-OK nt-heldout-sha || pf PF-FAIL "nt-heldout-sha:${S:-missing}"
    [ -s "$NT/DONE_A1.json" ] && pf PF-OK e1-done || pf PF-FAIL e1-done
    [ -s "${A1_DIR:-/home/nvidia/r8ns/nt/runs/nt-a1-s0}/ckpt.pt" ] && [ -s "${A1_DIR:-/home/nvidia/r8ns/nt/runs/nt-a1-s0}/model_ema.pt" ] && pf PF-OK a1-warm-restart-source || pf PF-FAIL a1-warm-restart-source
    [ -s "$NT/labels/a1_build/logs/FINAL_DONE" ] && pf PF-OK labels-final-done || pf PF-FAIL labels-final-done
    OKC="$(pyval 'import json,sys; print(json.load(open(sys.argv[1])).get("ALL_OK"))' "$NT/labels/a1_controls/CONTROLS_B_final.json" 2>/dev/null)"
    [ "$OKC" = True ] && pf PF-OK k1-k2-at-scale-final || pf PF-FAIL "k1-k2-at-scale-final:${OKC:-missing}"
    for f in $(pyval 'import json,sys; print("\n".join(json.load(open(sys.argv[1])).values()))' "$EVO"); do
      [ -s "$f" ] && pf PF-OK "eval-remap-file:$(basename "$f")" || pf PF-FAIL "eval-remap-file:$(basename "$f")"; done
    RO="$(argv_get --out)"; [ -n "$RO" ] && [ ! -e "$RO/ckpt.pt" ] && [ ! -e "$RO/summary.json" ] && pf PF-OK run-dir-fresh || pf PF-FAIL "run-dir-fresh:$RO"
    "$PY" -c "import torch, timm" > /dev/null 2>&1 9>&- 200>&- && pf PF-OK python-imports-torch-timm || pf PF-FAIL "python-imports-torch-timm:$PY"
    FREE="$(df -BG --output=avail "$OUTROOT" 2>/dev/null | tail -1 | tr -dc 0-9)"; [ "${FREE:-0}" -ge "${MIN_FREE_G:-20}" ] && pf PF-OK "disk-${MIN_FREE_G:-20}G" || pf PF-FAIL "disk-${MIN_FREE_G:-20}G:${FREE:-0}G-free"
  else say "DRY: skipping Thor-only preflights (ACK, theta_DEC, v9 md5s, A1 ckpt, held-out sha, DONE markers, K1/K2, run dir, imports, disk); the labeller-env / metric-cache / bridge checks run where their paths exist"; fi
  NF="$(grep -c '^PF-FAIL' "$PF")"; cat "$PF"
  [ "$NF" = 0 ] || die "$NF preflight failure(s) in $PF"
  MAPREC="$BD/run_map/g_map_overfit.json"; MAPCLO="$BD/map_closure.json"; BOXREC="$BD/run_box/gbo_binding.json"; BOXCLO="$BD/box_closure.json"
  A=(run --profile r10scr --stage thor --tree "$CODE" --commit "$COMMIT" --argv-file "$ARGV" --out-dir "$GATE_OUT" --eval-kit /home/nvidia
     --eval-remap-overrides "$EVO" --map-overfit-record "$MAPREC" --map-overfit-closure "$MAPCLO"
     --box-overfit-record "$BOXREC" --box-overfit-closure "$BOXCLO")
  # MM 2026-10-22 (MEASURED, f5262ea gate 23:31): launch_gate's _collect_evidence globs G-*.json DIRECTLY in each
  # --import-evidence dir, and the dev-box out-dir keeps them under evidence/ -- passing the root imported NOTHING
  # (G-SUITE-PINNED read MISSING with zero rejected candidates). Pass the dir that holds the file; refuse when absent.
  if [ -n "$DEVEV" ]; then [ -d "$DEVEV/evidence" ] && DEVEV="$DEVEV/evidence"
    [ -s "$DEVEV/G-SUITE-PINNED.json" ] || die "no G-SUITE-PINNED.json in $DEVEV (the gate's dev-box half)"
    A+=(--import-evidence "$DEVEV"); fi
  [ -n "$SUITE" ] && A+=(--suite-verdict "$SUITE")
  [ -n "$PICOST" ] && A+=(--pi-cost-approval "$PICOST")
  say "gate command: $PY $GATE ${A[*]}"
  [ "$DRY" = 1 ] && { echo "ZZNTGATE-DRYOKZZ"; exit 0; }
  for k2 in map box; do
    [ "$k2" = map ] && { R="$MAPREC"; C="$MAPCLO"; } || { R="$BOXREC"; C="$BOXCLO"; }
    [ -s "$R" ] && [ -s "$C" ] || die "no binding $k2 record/closure under $BD (run 'bind' on THIS commit and arm first)"
    "$PY" "$HERE/refcv8_assemble_argv.py" --assert-closure "$C" > "$WORK/$k2.closure.txt" 2>&1 9>&- 200>&-
    [ "$(grep -c '^ASSERT-OK' "$WORK/$k2.closure.txt")" = 1 ] || die "$k2 closure not binding-clean: $C"
    "$PY" "$HERE/refcv8_assemble_argv.py" --assert-record "$R" --kind "$k2" > "$WORK/$k2.record.txt" 2>&1 9>&- 200>&-
    [ "$(grep -c '^ASSERT-OK' "$WORK/$k2.record.txt")" = 1 ] || die "$k2 record not PASS: $R"
  done
  gpu_take                                   # the gate's G-LIVE / G-CKPT / G-EVAL run on the GPU: the lock is held to the end
  "$PY" "$GATE" "${A[@]}" > "$WORK/gate.log" 2>&1 9>&- 200>&-          # stdout to a FILE: no pipe, no $? to trust
  TOK="$GATE_OUT/PASS_$C12.json"
  V="$(pyval 'import json,glob,sys; fs=sorted(glob.glob(sys.argv[1]+"/*_"+sys.argv[2]+".json")); d=json.load(open(fs[-1])) if fs else {}; print(d.get("verdict","NO-TOKEN"))' "$GATE_OUT" "$C12")"
  if [ "$V" != PASS ] || [ ! -s "$TOK" ]; then
    pyval 'import json,glob,sys; [print(" -",r[:300]) for f in glob.glob(sys.argv[1]+"/*_"+sys.argv[2]+".json") for r in json.load(open(f)).get("reasons",[])[:12]]' "$GATE_OUT" "$C12"
    die "token verdict is '$V', not PASS (see $GATE_OUT)"; fi
  MJ="$(find "$GATE_OUT" -name metrics.jsonl -size +0 2>/dev/null | head -1)"
  NE=0; [ -n "$MJ" ] && NE="$(grep -c 'eval_' "$MJ")"
  [ -n "$MJ" ] || die "INCONCLUSIVE: no smoke metrics.jsonl under $GATE_OUT (cannot assert instrument reach)"
  [ "${NE:-0}" -ge 1 ] || die "the smoke wrote no in-run eval row"
  say "token $TOK is PASS"; echo "ZZNTGATE-PASSZZ";;
# ------------------------------------------------------------------------------------------------------ fire (MM)
fire)
  TOK="$GATE_OUT/PASS_$C12.json"; VJ="$WORK/verify.json"; ENVF="$OUTROOT/runs.d/$ARM.env"
  [ -s "$TOK" ] || die "no PASS token at $TOK"
  if [ "$DRY" = 1 ]; then say "DRY: verify $TOK; stage R1 + R2; manifest $ENVF + A1 ZEROGRAD_ALLOW; lock+empty-GPU; nohup bash $CODE/stack/ops/sup_refcv7.sh $ARM $OUTROOT/runs.d"; echo "ZZNTFIRE-DRYOKZZ"; exit 0; fi
  rm -f "$VJ"; "$PY" "$CODE/stack/scripts/launch_gate.py" verify --token "$TOK" --argv-file "$ARGV" --tree "$CODE" --commit "$COMMIT" --json "$VJ" > "$WORK/verify.log" 2>&1 9>&- 200>&-
  [ "$(pyval 'import json,sys; print(json.load(open(sys.argv[1])).get("verdict","NONE"))' "$VJ")" = MATCH ] || die "verify did not MATCH ($VJ)"
  # A1X-C: R1 (stage A1's ckpt.pt into the NEW --out, md5-verified, A1 untouched) then R2 (staged EMA == A1's model_ema.pt, bit-exact).
  # Staged HERE, after the gate (the gate's run-dir-fresh preflight needs an EMPTY --out) and before the supervisor starts.
  A1DIR="${A1_DIR:-/home/nvidia/r8ns/nt/runs/nt-a1-s0}"; TOOLS="${A1X_TOOLS:-$HERE/../../FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-03-a1x-build/tools}"
  [ -f "$TOOLS/a1x_stage.sh" ] || TOOLS="${A1X_TOOLS:-$CODE/a1x_tools}"
  [ -f "$TOOLS/a1x_stage.sh" ] || die "a1x tools not found (set A1X_TOOLS)"
  RO="$(argv_get --out)"; [ "$RO" = "$OUTROOT/runs/$ARM" ] || die "argv --out $RO is not $OUTROOT/runs/$ARM"
  A1_DIR="$A1DIR" TARGET="$RO" RECORD="$OUTROOT/r10scr_stage_record.json" bash "$TOOLS/a1x_stage.sh" > "$WORK/a1x_stage.log" 2>&1 9>&- 200>&-
  [ "$(pyval 'import json,sys; print(json.load(open(sys.argv[1])).get("verdict","NONE"))' "$OUTROOT/r10scr_stage_record.json")" = R1_PASS ] || die "R1 staging failed (see $WORK/a1x_stage.log)"
  "$PY" "$TOOLS/a1x_r2_check.py" --staged "$RO/ckpt.pt" --a1-ema "$A1DIR/model_ema.pt" --out "$WORK/a1x_r2.json" > "$WORK/a1x_r2.log" 2>&1 9>&- 200>&-
  [ "$(pyval 'import json,sys; print(json.load(open(sys.argv[1])).get("verdict","NONE"))' "$WORK/a1x_r2.json")" = R2_PASS ] || die "R2 failed (see $WORK/a1x_r2.json)"
  mkdir -p "$OUTROOT/runs.d"
  cat > "$ENVF" <<EOF
# $ARM -- launch manifest for stack/ops/sup_refcv7.sh (generated by r10scr_prelaunch.sh; sourced ONCE by the supervisor)
export CODE=$CODE
export COMMIT=$COMMIT
PYTHON=/home/nvidia/venvs/tanitad-train/bin/python
GATE_TOKEN=$TOK
GATE_ARGV_FILE=$ARGV
export OMP_NUM_THREADS=8 PYTHONIOENCODING=utf-8
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN_PATH=/nonexistent/hf_token
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
MAX_RELAUNCH=4
POLL_S=300
EOF
  # R4: the post-run zero-grad gate's allow list = A1's own (same profile groups; zg_allow_nt.json derivation, MM 2026-10-26)
  grep -E '^ZEROGRAD_ALLOW=' "$OUTROOT/runs.d/nt-a1-s0.env" >> "$ENVF" || die "no ZEROGRAD_ALLOW line in $OUTROOT/runs.d/nt-a1-s0.env to inherit (R4)"
  gpu_take
  # ⛔ the RUN takes the GPU lock too (MM protocol: "the run itself"). The supervisor INHERITS fd 9 on purpose: the lock
  # is released only when the LAST process of the run (supervisor, trainer, workers) has exited -- the fd-inheritance
  # that is a trap for a SUPERVISOR lock is the right semantics for an exclusive GPU. 200 is still closed.
  nohup bash "$CODE/stack/ops/sup_refcv7.sh" "$ARM" "$OUTROOT/runs.d" > "$OUTROOT/sup_$ARM.out" 2>&1 200>&- &
  for i in 1 2 3 4 5 6; do sleep 20 9>&- 200>&-; grep -q 'ZZGATEOK-' "$OUTROOT/runs/$ARM/sup_$ARM.log" 2>/dev/null && break; done
  NS="$(ps -eo args | grep -c "sup_refcv[7].sh $ARM")"
  [ "$NS" -ge 1 ] || die "no supervisor process after start (see $OUTROOT/sup_$ARM.out)"
  say "supervisor up"; echo "ZZNTFIRE-OKZZ";;
*) echo "usage: r10scr_prelaunch.sh [--dry-run] bind|gate|fire --code DIR --commit SHA40 [--arm nt-r10scr-s0]"; exit 2;;
esac
