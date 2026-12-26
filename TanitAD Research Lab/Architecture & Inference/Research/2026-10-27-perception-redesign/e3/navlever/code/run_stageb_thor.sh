#!/bin/bash
# run_stageb_thor.sh -- PREREG_NAVGATE stage B on Jetson Thor: D1's EMA with ONLY model.core.decoder.navc_gate overwritten, rolled through the SAME ROLL stage the D1 read used.
# MM 4a3d05 build agent, 2026-11-29.  STAGED, NEVER RUN: nothing here has executed on Thor.  Trace + file:line evidence: STAGEB_ROLL_TRACE.md (same dir's parent).
#
#   bash run_stageb_thor.sh --dry                    prints every command, checks every input with ls/test, starts NO python, creates NOTHING (safe beside E3; may be piped: ssh thor 'bash -s -- --dry' < this file)
#   nohup setsid bash run_stageb_thor.sh [--arms "GL G0 G1 G3 G10"] [--keep-ckpt] [--no-post] < /dev/null > /home/nvidia/r8ns/r9e3/runs/NAVGATE_B.log 2>&1 &
#
# WHAT IT DOES (arms GL=keep(0.183394) G0=0 G1=1 G3=3 G10=10, in this order; GL FIRST: every other arm is paired to it):
#   0. REFUSES (exit 4) while E3 is not finished ($E3/summary.json lacks "done": true) or ANY trainer / compute app is alive.  (--dry reports instead of refusing.)
#   1. builds the FROZEN READ TREE (57abcfe2bb8d = the code of the D1 read) if absent: launch_tree_af1ce5655397.tar + overlay_57abcfe2.tar (shipped by the MM, sha256-checked) -> tree_check
#      vs manifest_57abcfe2.txt (0/0/0 or STOP) -> r9e2_make_read_tree.sh -> tree_check again.  The tree the D1 read used was deleted after landing (thor_del_d1trees.sh).
#   2. per arm, on CPU: <arm>/run/{model_ema.pt = gate copy, config.json = D1's}, via make_gate_ckpt.py (REFUSES unless every other tensor is torch.equal; sidecar JSON with sha256s).
#   3. ONE GPU-lock hold (thor_gpu.lock, flock -w 43200, GPU must be empty): per arm ONLY the ROLL stage = the command of r9e2_roll.sh roll_arm (lines 190-201), tag E2_K2_pf, seeds 0,1.
#      DUMP / MAPSEL / camera-blind / EVAL are NOT run (stage B reads the roll's dump_s{0,1}; S6c = G-c is NOT-COMPUTED unless a later MAPSEL roll is added).
#   4. lock released; unless --no-post: CPU families + distance-keeping rows per arm vs GL (r9e2_roll.sh lines 264-273 with GL as the paired base), then the gate copy is deleted (own temp, logged).
# OUT: /home/nvidia/r8ns/r9e3/runs/NAVGATE_B/<arm>/{run/, E2_K2_pf/, logs/, gate_ckpt.json, read/}; status NAVGATE_B/ROLL_STATUS.txt (markers ZZSTAGEB-<EVENT>ZZ).
# EXIT: 0 done | 3 abort | 4 refused to start | 5 dry run found a missing input.
# TRAPS honoured: no pgrep -f / pkill -f; detach with nohup setsid ... < /dev/null; python needs -X utf8; deletions by literal path with ${VAR:?}; every deletion logged.
set -u
R=/home/nvidia/r8ns/r9e3
E3=$R/runs/r9e3-K2DC02                         # the E3 run: stage B waits for its summary.json "done": true
D1RUN=$R/runs/r9e3-K2DC02-d1                   # D1 (EMA step 36,000): model_ema.pt + config.json
NB=$R/runs/NAVGATE_B
SHIP=${SHIP:-$R/navgate_b}                     # the MM ships here: overlay_57abcfe2.tar(+.sha256), make_gate_ckpt.py   (sha256 below)
OVERLAY_SHA=fa57e63b7f22657b822d0236dca902c9fed2ae7047dde71e466cc1dfac5a404e     # overlay_57abcfe2.tar = `git archive 57abcfe2bb8d` of the 17 files `git diff --name-only af1ce565..57abcfe2 -- stack taniteval`
LTAR=$R/launch_tree_af1ce5655397.tar           # D1's launch tree (commit af1ce565)
MANIFEST=$R/d1read/manifest_57abcfe2.txt       # `git ls-tree -r 57abcfe2 -- stack taniteval`, already on Thor
TCHECK=$R/d1read/tree_check.py
KITPKGS=/home/nvidia/r8ns/r9e2/inputs/kit_pkgs
TREE=$R/read_tree_57abcfe2bb8d_nb              # a NEW name: never the deleted D1 one
LT=$R/navgate_b_lt_57abcfe2bb8d                # step-1 temp, deleted after the tree is built
PY=/home/nvidia/venvs/tanitad-train/bin/python
LOCKF=/home/nvidia/refcv7_post/thor_gpu.lock
LOCK_MAX_S=43200
KEY=model.core.decoder.navc_gate
GL_OLD=0.183394
ARMS="GL G0 G1 G3 G10"
DRY=0; KEEP=0; POST=1
while [ $# -gt 0 ]; do case "$1" in
  --dry) DRY=1;; --keep-ckpt) KEEP=1;; --no-post) POST=0;; --arms) shift; ARMS="$1";;
  *) echo "[stageb] unknown arg $1" >&2; exit 4;; esac; shift; done
gate_value() { case "$1" in GL) echo keep;; G0) echo 0.0;; G1) echo 1.0;; G3) echo 3.0;; G10) echo 10.0;; *) echo BAD;; esac; }
for a in $ARMS; do [ "$(gate_value "$a")" != BAD ] || { echo "[stageb] unknown arm $a (GL G0 G1 G3 G10)" >&2; exit 4; }; done
case " $ARMS " in *" GL "*) ;; *) echo "[stageb] refusing: GL is the paired base and must be among --arms" >&2; exit 4;; esac

# ---- the pins: copied from r9e2_read_env.thor.sh @57abcfe2 (+ r9d1 overrides); cross-checked against the sourced env once the tree exists ----
export R9E2_TREE="$TREE"
export R9E2_SPLIT=/home/nvidia/r8ns/r9dump/DEV_HOLD_SPLIT.json
export R9E2_S2=/home/nvidia/r8ns/perc8/inputs/s2_windows.json
export R9E2_LEAD_BLOCK=/home/nvidia/r8ns/r9e2/inputs/b1_eval_lead_block_k4_dt0p5_psync.npz
export R9E2_PF_CODE=/home/nvidia/r8ns/fanceil/code/pf/code
export PF_R8_CODE=/home/nvidia/r8ns/code/batt
export R9E2_REMAP="$TREE/stack/ops/refcv8_eval_remap_a2_thor.json"
export PF_NF_HOLD="$TREE/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-20-refcv8-nav-feed-fix"
export R8_EVAL_KIT=/home/nvidia
export R9E2_BASE_CWD=/home/nvidia/r8ns/r9e2/inputs/basecwd
export R9E2_OPS="$TREE/stack/ops/r9e2_read"
SPLIT_SHA=ca5af0203320aba4f89e09be81a6bf079d9d4d77708ccb8a3ca2a0ea57e8db0a
LABELS=/home/nvidia/data/v8labels/labels/s2_labels_v8_eval.jsonl.gz; LABELS_SHA16=2c6abfe3370fcad5
export R8_LAUNCH_TREE="$TREE"
PYPATH="$TREE/stack:$TREE/stack/scripts:$TREE/taniteval"
SHIM="$TREE/stack/ops/r9e1_read/shim_scipy"

q() { printf '%q ' "$@"; }
ev() { echo "ZZSTAGEB-$1ZZ $(date -u +%H:%M:%SZ) ${*:2}"; [ "$DRY" = 1 ] || echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$NB/ROLL_STATUS.txt"; }
X() { if [ "$DRY" = 1 ]; then echo "[dry] $(q "$@")"; return 0; fi; "$@"; }
renv() { local pp="$1"; shift      # = r9e2_roll.sh renv (line 89): the ROLL's env; r8_repoint.configure_env() sets REFCV7_* itself and REFUSES a conflicting REFCV6_*
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_HUB_TOKEN -u REFCV7_KIT -u REFCV7_REMAP_OVERRIDES -u REFCV7_REPO -u REFCV6_KIT -u REFCV6_REMAP_OVERRIDES -u REFCV6_REPO -u R8_NO_POSE_SYNC \
  PYTHONPATH="$pp" PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN_PATH=/nonexistent/hf_token "$@"; }
penv() { local pp="$1"; shift      # = r9e2_roll.sh penv (line 84): CPU post steps
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_HUB_TOKEN -u REFCV7_KIT -u REFCV7_REMAP_OVERRIDES -u REFCV7_REPO \
  PYTHONPATH="$pp" PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN_PATH=/nonexistent/hf_token \
  REFCV6_KIT=/home/nvidia REFCV6_REMAP_OVERRIDES="$TREE/stack/ops/refcv8_eval_remap_a2_thor.json" "$@"; }
MISS=0; WILLSHIP=0
chk() {  # $1 path, $2 what [, "ship"]: dry = report; real = abort on missing
  if [ -e "$1" ]; then echo "[ok]      $2: $1"; return 0; fi
  if [ "${3:-}" = ship ]; then WILLSHIP=$((WILLSHIP + 1)); echo "[TO-SHIP] $2: $1 (the MM ships it before the run)"; else MISS=$((MISS + 1)); echo "[MISSING] $2: $1"; fi
  return 1
}
refuse() { echo "[stageb] REFUSED: $*" >&2; if [ "$DRY" = 1 ]; then echo "[dry] (a real run would refuse here)"; REFUSALS=$((REFUSALS + 1)); return 0; fi; exit 4; }
REFUSALS=0
abort() { ev ABORTED "$1 -- ${2:-}"; [ "${LOCK_HELD:-0}" = 1 ] && exec 9>&-; echo "$1 -- ${2:-}" > "$NB/ROLL_ABORTED"; exit 3; }

# ---- 0. guards ----
echo "[stageb] arms: $ARMS   dry=$DRY keep_ckpt=$KEEP post=$POST   tree $TREE"
if grep -q '"done": *true' "$E3/summary.json" 2>/dev/null; then echo "[ok]      E3 finished: $E3/summary.json has \"done\": true"; else refuse "E3 is not finished: $E3/summary.json is missing or lacks \"done\": true"; fi
LIVE=""
for f in "$R"/runs/*/train.pid; do [ -s "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null && LIVE="$LIVE $f"; done
NT=$(ps -eo args= | awk '/refc_v3_train[.]py|sup_refcv7[.]sh|r9e3_chain|r9gate3_chain/ && !/awk/ {n++} END {print n+0}')   # the awk line itself is excluded; no pgrep -f
NA=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')
[ -z "$LIVE" ] && [ "$NT" = 0 ] && [ "$NA" = 0 ] && echo "[ok]      no trainer, no supervisor, no compute app" || refuse "a trainer/job is alive (train.pid:${LIVE:- none}; trainer-ish processes $NT; compute apps $NA)"
[ -z "${R8_NO_POSE_SYNC:-}" ] || refuse "R8_NO_POSE_SYNC is set (the roll reads the CORRECTED pose clock)"
command -v flock >/dev/null 2>&1 || refuse "no flock: a real run without the GPU-lock discipline is refused"

# ---- 1. inputs ----
echo "[stageb] inputs:"
chk "$D1RUN/model_ema.pt" "D1 EMA (step 36,000)"; chk "$D1RUN/config.json" "D1 config"; chk "$D1RUN/summary.json" "D1 summary"
chk "$R9E2_SPLIT" "DEV_HOLD_SPLIT.json"; chk "$R9E2_S2" "s2_windows.json"; chk "$LABELS" "eval labels"
chk "$R8_EVAL_KIT/data/refcv6-b1-416x1024-eval139" "eval cache (symlinks, 12 GB)"; chk "$R9E2_BASE_CWD" "baseline dumps cwd (HAZARD: r8_battery_patch.fix_baselines)"
chk "$R9E2_PF_CODE/roll_seed_r8_pf.py" "R9E2_PF_CODE"; chk "$PF_R8_CODE/r8_repoint.py" "PF_R8_CODE"
chk "$LTAR" "D1 launch tree tar (af1ce565)"; chk "$MANIFEST" "tree manifest (57abcfe2)"; chk "$TCHECK" "tree_check.py"; chk "$KITPKGS/FlyWheels" "kit_pkgs"
chk "$SHIP/overlay_57abcfe2.tar" "overlay tar" ship; chk "$SHIP/make_gate_ckpt.py" "make_gate_ckpt.py" ship
chk "$LOCKF" "GPU lock file"; chk "$PY" "venv python"
if [ -e "$TREE/stack" ]; then echo "[ok]      read tree exists: $TREE"; else echo "[todo]    read tree $TREE is built at run time (step 1)"; fi
for a in $ARMS; do [ -e "$NB/$a" ] && echo "[note]    $NB/$a exists: a complete roll is SKIPPED, a partial one is REFUSED"; done
if [ "$DRY" = 1 ]; then
  [ "$(sha256sum "$R9E2_SPLIT" 2>/dev/null | cut -d' ' -f1)" = "$SPLIT_SHA" ] && echo "[ok]      DEV_HOLD_SPLIT sha256 = pin" || { MISS=$((MISS + 1)); echo "[MISSING] DEV_HOLD_SPLIT sha256 != pin"; }
  [ "$(sha256sum "$LABELS" 2>/dev/null | cut -c1-16)" = "$LABELS_SHA16" ] && echo "[ok]      labels sha256 prefix = $LABELS_SHA16" || { MISS=$((MISS + 1)); echo "[MISSING] labels sha256 prefix != $LABELS_SHA16"; }
  if [ -e "$SHIP/overlay_57abcfe2.tar" ]; then [ "$(sha256sum "$SHIP/overlay_57abcfe2.tar" | cut -d' ' -f1)" = "$OVERLAY_SHA" ] && echo "[ok]      overlay sha256 = pin" || { MISS=$((MISS + 1)); echo "[MISSING] overlay sha256 != pin"; }; fi
  echo "[dry] --- step 1: read tree (only if absent) ---"
  echo "[dry] mkdir $LT && tar -C $LT --exclude=__pycache__ -xf $LTAR && tar -C $LT -xf $SHIP/overlay_57abcfe2.tar"
  echo "[dry] python3 -I $TCHECK $LT $MANIFEST   # must end mismatch=0 missing=0 extra=0"
  echo "[dry] bash $LT/stack/ops/r9e2_read/r9e2_make_read_tree.sh $LT $KITPKGS $TREE ; tree_check again on $TREE ; cross-check the pins against: source $TREE/stack/ops/r9d1_read/r9d1_read_env.thor.sh K2DC02"
  echo "[dry] rm -rf -- $LT   # own temp, logged to $NB/DELETIONS.log"
  for a in $ARMS; do v=$(gate_value "$a"); O="$NB/$a"
    echo "[dry] --- arm $a (gate $v) ---"
    echo "[dry] mkdir -p $O/run $O/logs ; cp $D1RUN/config.json $O/run/config.json"
    echo "[dry] CUDA_VISIBLE_DEVICES= $PY -X utf8 $SHIP/make_gate_ckpt.py --src $D1RUN/model_ema.pt --out $O/run/model_ema.pt --key $KEY --value $v --expect-old $GL_OLD --sidecar $O/gate_ckpt.json"
  done
  echo "[dry] --- step 3: ONE lock hold: flock -w $LOCK_MAX_S $LOCKF ; GPU-empty loop (20 x 15 s) ---"
  for a in $ARMS; do O="$NB/$a"
    echo "[dry] (cd $R9E2_BASE_CWD && renv PYTHONPATH=$PYPATH $PY -X utf8 $R9E2_OPS/run_battery_r9_e2.py --ckpt $O/run/model_ema.pt --config $O/run/config.json --no-g0 --no-baselines --tag E2_K2_pf --infer-seeds 0,1 --lock-held --out-root $O > $O/logs/roll.out 2> $O/logs/roll.err)"
  done
  echo "[dry] release lock; step 4 (post, per non-GL arm and seed 0,1): r9_e2_families.py --mode families --a-dump <arm>/E2_K2_pf/dump_s\$S --b-dump GL/E2_K2_pf/dump_s\$S --dev-split $R9E2_SPLIT ; r9_e2_distkeep.py --lead-block $R9E2_LEAD_BLOCK --merge-into ..."
  echo "[dry] then rm -f -- <arm>/run/model_ema.pt (unless --keep-ckpt): sha256 is in gate_ckpt.json, the copy is re-creatable from D1's EMA"
  echo "[stageb] DRY SUMMARY: missing=$MISS to-ship=$WILLSHIP would-refuse=$REFUSALS"
  [ "$MISS" = 0 ] || { echo "ZZSTAGEB-DRY-MISSINGZZ"; exit 5; }
  echo "ZZSTAGEB-DRY-OKZZ (to-ship items and refusals are listed above, not failures of the inputs)"; exit 0
fi
[ "$MISS" = 0 ] || abort NO-INPUT "$MISS input(s) missing (see the [MISSING] lines)"
[ "$WILLSHIP" = 0 ] || abort NOT-SHIPPED "overlay tar / make_gate_ckpt.py are not in $SHIP"
mkdir -p "$NB" || exit 4
ev START "arms=$ARMS tree=$TREE d1=$D1RUN"
[ "$(sha256sum "$R9E2_SPLIT" | cut -d' ' -f1)" = "$SPLIT_SHA" ] || abort SPLIT-SHA "DEV_HOLD_SPLIT.json sha256 != pin"
[ "$(sha256sum "$LABELS" | cut -c1-16)" = "$LABELS_SHA16" ] || abort LABELS-SHA "labels sha256 prefix != $LABELS_SHA16"
[ "$(sha256sum "$SHIP/overlay_57abcfe2.tar" | cut -d' ' -f1)" = "$OVERLAY_SHA" ] || abort OVERLAY-SHA "overlay tar sha256 != pin"
dellog() { local p="${1:?}"; local sz; sz=$(du -sb -- "$p" | cut -f1); rm -rf -- "$p" && echo "$(date -u +%FT%TZ) DELETED $sz B $p ($2)" >> "$NB/DELETIONS.log"; }

# ---- 1. the frozen read tree ----
if [ ! -e "$TREE/stack" ]; then
  [ ! -e "$LT" ] || abort TREE-TEMP "$LT exists (a previous build died); inspect it, do not reuse"
  mkdir -p "$LT" && tar -C "$LT" --exclude=__pycache__ -xf "$LTAR" && tar -C "$LT" -xf "$SHIP/overlay_57abcfe2.tar" || abort TREE-EXTRACT "tar failed"
  python3 -I "$TCHECK" "$LT" "$MANIFEST" > "$NB/tree_check_lt.out" 2>&1 || abort TREE-CHECK "launch tree + overlay != 57abcfe2 ($(tail -1 "$NB/tree_check_lt.out"))"
  [ ! -e "$TREE" ] || abort TREE-EXISTS "$TREE exists without stack/"
  bash "$LT/stack/ops/r9e2_read/r9e2_make_read_tree.sh" "$LT" "$KITPKGS" "$TREE" > "$NB/make_read_tree.out" 2>&1 || abort TREE-BUILD "r9e2_make_read_tree.sh failed (read $NB/make_read_tree.out)"
  python3 -I "$TCHECK" "$TREE" "$MANIFEST" > "$NB/tree_check_out.out" 2>&1 || abort TREE-CHECK2 "read tree != 57abcfe2 ($(tail -1 "$NB/tree_check_out.out"))"
  printf 'read tree %s\ncommit 57abcfe2bb8dcc6cafb8668518512823dde9c9ac\nbuilt %s by run_stageb_thor.sh from %s + overlay %s + %s; %s\n' "$TREE" "$(date -u +%FT%TZ)" "$LTAR" "$OVERLAY_SHA" "$KITPKGS" "$(tail -1 "$NB/tree_check_out.out")" > "$TREE.provenance"
  dellog "$LT" "step-1 copy; the read tree holds the same files"
  ev TREE-BUILT "$TREE $(tail -1 "$NB/tree_check_out.out")"
fi
# the pins above must equal what the D1 env file produces
for kv in $(bash -c 'export R9E2_TREE="$1"; source "$1/stack/ops/r9d1_read/r9d1_read_env.thor.sh" K2DC02 >/dev/null 2>&1; for v in R9E2_SPLIT R9E2_S2 R9E2_LEAD_BLOCK R9E2_PF_CODE PF_R8_CODE R9E2_REMAP PF_NF_HOLD R8_EVAL_KIT R9E2_BASE_CWD R9E2_OPS R9E2_D1_MODE; do echo "$v=${!v}"; done' _ "$TREE"); do
  v="${kv%%=*}"; [ "${!v}" = "${kv#*=}" ] || [ "$v" = R9E2_D1_MODE ] || abort PIN-DRIFT "$v: runner '${!v}' != D1 env '${kv#*=}'"
done
ev PINS-OK "runner pins == r9d1_read_env.thor.sh K2DC02 (K0/K2/OUT overridden by design)"
PYPATH_CPU="$PYPATH"; if ! penv "$PYPATH" "$PY" -c 'import scipy.ndimage' > /dev/null 2>&1; then [ -f "$SHIM/scipy/ndimage/__init__.py" ] || abort NO-SCIPY "no scipy and no shim"; PYPATH_CPU="$PYPATH:$SHIM"; ev SCIPY-SHIM "$SHIM"; fi

# ---- 2. the gate copies (CPU) ----
for a in $ARMS; do
  O="$NB/$a"; v=$(gate_value "$a")
  if [ -s "$O/E2_K2_pf/r9e2_dev_filter.json" ] && [ -s "$O/E2_K2_pf/dump_s0/manifest.json" ] && [ -s "$O/E2_K2_pf/dump_s1/manifest.json" ]; then ev ROLL-SKIP "$a complete"; continue; fi
  [ ! -e "$O/E2_K2_pf" ] || abort PARTIAL "$O/E2_K2_pf exists but is incomplete: MM decides (never rolled into)"
  mkdir -p "$O/run" "$O/logs" && cp "$D1RUN/config.json" "$O/run/config.json" || abort ARM-DIR "$O"
  [ -s "$O/run/model_ema.pt" ] || CUDA_VISIBLE_DEVICES= "$PY" -X utf8 "$SHIP/make_gate_ckpt.py" --src "$D1RUN/model_ema.pt" --out "$O/run/model_ema.pt" --key "$KEY" --value "$v" \
      --expect-old "$GL_OLD" --sidecar "$O/gate_ckpt.json" > "$O/logs/make_gate.out" 2> "$O/logs/make_gate.err" || abort GATE-COPY "$a: make_gate_ckpt refused (read $O/logs/make_gate.err)"
  ev GATE-COPY "$a value=$v $(tail -1 "$O/logs/make_gate.out" | cut -c1-200)"
done

# ---- 3. ONE lock hold: the ROLL stage only ----
ev LOCK-WAIT "$LOCKF <= ${LOCK_MAX_S}s"
exec 9>"$LOCKF" || abort LOCK-OPEN "$LOCKF"; flock -w "$LOCK_MAX_S" 9 || abort LOCK-TIMEOUT "held for ${LOCK_MAX_S}s; nothing was run"
LOCK_HELD=1; ev LOCK-TAKEN "$LOCKF"
NA=1; for _i in $(seq 1 20); do NA="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')"; [ "$NA" = 0 ] && break; sleep 15; done
[ "$NA" = 0 ] || abort GPU-NOT-EMPTY "$NA compute app(s) under the lock after 5 min; never share the GPU"
for a in $ARMS; do
  O="$NB/$a"
  [ -s "$O/E2_K2_pf/r9e2_dev_filter.json" ] && [ -s "$O/E2_K2_pf/dump_s0/manifest.json" ] && [ -s "$O/E2_K2_pf/dump_s1/manifest.json" ] && continue
  ev ROLL-START "$a ckpt $O/run/model_ema.pt"
  ( cd "$R9E2_BASE_CWD" && renv "$PYPATH" "$PY" -X utf8 "$R9E2_OPS/run_battery_r9_e2.py" --ckpt "$O/run/model_ema.pt" --config "$O/run/config.json" --no-g0 --no-baselines \
      --tag E2_K2_pf --infer-seeds 0,1 --lock-held --out-root "$O" > "$O/logs/roll.out" 2> "$O/logs/roll.err" ); rc=$?     # == r9e2_roll.sh roll_arm (194-195)
  [ -s "$O/E2_K2_pf/r9e2_dev_filter.json" ] || abort ROLL-FAILED "$a rc=$rc: no r9e2_dev_filter.json (read $O/logs/roll.err)"
  for s in 0 1; do [ -s "$O/E2_K2_pf/dump_s$s/manifest.json" ] && [ -s "$O/E2_K2_pf/windows_s$s.json" ] || abort ROLL-FAILED "$a rc=$rc: seed $s dump / windows missing (read $O/logs/roll.err)"; done
  ev ROLL-DONE "$a rc=$rc $O/E2_K2_pf"
done
exec 9>&-; LOCK_HELD=0; ev LOCK-RELEASED "$LOCKF (the ROLLs were the only GPU steps)"

# ---- 4. CPU post: families + distance keeping per arm vs GL, then the gate copies go ----
if [ "$POST" = 1 ]; then
  for a in $ARMS; do [ "$a" = GL ] && continue; O="$NB/$a"; mkdir -p "$O/read"
    for s in 0 1; do
      penv "$PYPATH_CPU" CUDA_VISIBLE_DEVICES= "$PY" -X utf8 "$TREE/stack/scripts/r9_e2_families.py" --mode families --a-dump "$O/E2_K2_pf/dump_s$s" --b-dump "$NB/GL/E2_K2_pf/dump_s$s" \
        --dev-split "$R9E2_SPLIT" --out "$O/read/families_s$s.json" > "$O/logs/families_s$s.out" 2> "$O/logs/families_s$s.err"; [ -s "$O/read/families_s$s.json" ] || abort FAMILIES "$a seed $s (read $O/logs/families_s$s.err)"
      penv "$PYPATH_CPU" CUDA_VISIBLE_DEVICES= "$PY" -X utf8 "$TREE/stack/scripts/r9_e2_distkeep.py" --a-dump "$O/E2_K2_pf/dump_s$s" --b-dump "$NB/GL/E2_K2_pf/dump_s$s" --dev-split "$R9E2_SPLIT" \
        --lead-block "$R9E2_LEAD_BLOCK" --out "$O/read/distkeep_s$s.json" --merge-into "$O/read/families_s$s.json" > "$O/logs/distkeep_s$s.out" 2> "$O/logs/distkeep_s$s.err" || abort DISTKEEP "$a seed $s"
      ev POST-DONE "$a seed $s $O/read/families_s$s.json"
    done
  done
fi
if [ "$KEEP" = 0 ]; then for a in $ARMS; do O="$NB/$a"; [ -s "$O/gate_ckpt.json" ] && [ -s "$O/E2_K2_pf/r9e2_dev_filter.json" ] && [ -e "$O/run/model_ema.pt" ] && dellog "$O/run/model_ema.pt" "gate copy of D1's EMA; sha256 in gate_ckpt.json, re-creatable by make_gate_ckpt.py"; done; fi
ev DONE "arms=$ARMS out=$NB; next: pull $NB/<arm>/E2_K2_pf/dump_s{0,1} + read/ to the dev box, run e2_strategic_navcomp.py with GL as --ref"
echo ZZSTAGEB-DONEZZ
