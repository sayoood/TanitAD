#!/usr/bin/env bash
# r9e3_roll.sh -- THOR-SIDE: the refcv9 E3 FINAL-READ roll.  refcv9 (EMA at 73,280, the run's model_ema.pt) against refcv8, on the HOLD half / all of eval139, at inference seeds 0 AND 1.
# NEW file (E3-READ, 2026-11-29), modelled on r9e2_roll.sh (r9e2_read/); the E2 file is not edited.  NOTHING HERE HAS RUN: no E3 checkpoint exists until the run writes its done-marker.
# The dev-box proof is test_r9e3_read.py (structure + a DRY run); the tests never start python on Thor.
#
#   usage:  [R9E3_DRY=1] bash r9e3_roll.sh [--dry] [--extra-arm NAME=CKPT]      (after: source r9e3_read_env.thor.sh)
#   --dry / R9E3_DRY=1   prints EVERY command ("[dry] ...") and touches nothing: no mkdir, no lock, no log, no status file, no python.  It states whether the E3 done-marker is present.
#   --extra-arm NAME=CKPT  rolls ONE extra REPORT-ONLY arm through the PLANNER stages only (battery roll at seeds 0 and 1, then the families + distance-keeping readers and, when
#                        R9E3_V72_LABELS is set, the strategic rows), paired against refcv9 under $OUT/extra/NAME/.  It NEVER enters INPUTS.json (r9e3_inputs.py reads named files only).
#                        For `E3 + navgate(g*)` (PREREG_NAVGATE_2026-11-29 stage B).  CKPT's config.json is taken from its own dir, else refcv9's.
#
# REFUSES TO START (exit 6) unless the E3 run is DONE: <R9 run>/summary.json holds "done": true AND "final_step": 73280, <R9 run>/model_ema.pt exists, no trainer process is alive
#   (train.pid dead; no refc_v3_train / supervise_run process), and no compute app is on the GPU.  A real run also needs >= R9E3_MIN_FREE_GB (default 15) free on $OUT's filesystem
#   (Thor root was 98 % full, 25 GB free, on 2026-11-29; the D1 read dir of the same shape was 1.2 GB + 0.3 GB, so ~4 GB are expected).
#
# ONE GPU-lock hold (take_lock copied from r9e2_roll.sh): flock -w on thor_gpu.lock, GPU must be empty, then
#   (1) the ALL-WINDOWS battery roll of refcv9 then refcv8:  run_battery_r9_e3.py --no-g0 --no-baselines --infer-seeds 0,1 --lock-held       (S2 + S6, dumps + windows_s<S>.json)
#   (2) per seed the refcv9 CAMERA-BLIND roll (W4):          camblind_roll_r9_e2.py -> camblind_roll_r9.py (UNCHANGED) --camera derange --require-seal --os-only   (all 4,754 windows)
#   (3) the perception dumps on HOLD, refcv9 then refcv8:    r9_e1_dump.py --require-ema --split hold            (BOX / MAP bars, T0, deterministic: read once)
#   (4) the MAPSEL roll (S6c input) of refcv9 then refcv8 at seeds 0 AND 1: mapsel_roll_r9_e3.py (ALL windows; s6c_hold.py filters to HOLD later)
#   (5) the optional extra arm's battery roll.
#   lock released; then CPU on Thor: EVAL_R9 / EVAL_R8 (r9_e1_eval.py --split hold, --packs-b, --map-beside-d3), MAP_PAIRED.json (r9e3_map_paired.py), per seed families + distkeep
#   (r9e3_readers.py, all windows, stamped), the camera-blind read (W4), the ego-only-floor read (W5; the floor dump is built from the pinned corrected-clock table and the roll's own R8 dump right after the R8 roll, see R9E3_FLOOR_TABLE), the strategic rows (optional).
#   OFF-THOR (the dev box; r9e3_s6c_resume.sh): S6c-HOLD scoring + the paired compliance rows, W1/W2 (r9_e3_w12.py: its baseline dump is dev-box only), K-BASE.  The gate: when ALL of
#   $RD/s6c/S6C_R9_s{0,1}.json, compliance_s{0,1}.json, w12_s{0,1}.json, kbase.json are present the roll goes on to INPUTS.json (r9e3_inputs.py) and the judge; when ANY is missing it writes
#   $OUT/AWAIT_OFFTHOR, marker ZZR9E3ROLL-AWAIT-OFFTHORZZ, exits 5 (NO INPUTS.json, NO verdict: a verdict with a null input can never be computed while the rolls exist).
#
# ENV PINS (all REQUIRED, exit 4 when unset; no dev-box default is ever taken on Thor; R8_NO_POSE_SYNC must be UNSET):
#   R9E3_R9_RUN R9E3_R8_RUN   run dirs (model_ema.pt + config.json; the R9 dir also summary.json)     R9E3_TREE  frozen read tree      R9E3_COMMIT  the commit it was cut at (>= 12 hex)
#   R9E3_PF_CODE PF_R8_CODE PF_NF_HOLD R8_EVAL_KIT R9E3_REMAP R9E3_SPLIT R9E3_S2 R9E3_LIFT_VALID R9E3_OUT L1_PF_CODE L1_R8_CODE R9E3_LEAD_BLOCK R9E3_MAP_GT_ROOT   (as r9e2_roll.sh's R9E2_*)
# OPTIONAL: R9E3_PY R9E3_LOCKF R9E3_LOCK_MAX_S R9E3_PATHSEP R9E3_PYTHONPATH R9E3_MAPSEL_CODE R9E3_CAMBLIND_SCRIPT R9E3_CB_CWD R9E3_GATES R9E3_GATE_ARGS R9E3_SHIM R9E3_BASE_CWD
#   R9E3_OWN_PLANES_R9 / R9E3_OWN_PLANES_R8 (skip|require; default derived from each run's config.json as in r9e2_roll.sh)
#   R9E3_DRV_LEVEL (pdrv level for MAP-4's drivable-union IoU; default 128 = p 0.5 for BOTH arms and every band: MM pre-data decision 2026-11-29, E3READ_TRACE.md section 3 item 2)
#   R9E3_FLOOR_TABLE (the CORRECTED-CLOCK ego-only-floor table, FLOOR_S2_eval139_corrclock.npz; DEFAULT /home/nvidia/r8ns/r9e3/floor_table/FLOOR_S2_eval139_corrclock.npz; absent => abort FLOOR-MISSING, sha256 != the pin => abort FLOOR-SHA, both BEFORE the lock)
#   R9E3_FLOOR_DUMP_ROOT (OUTPUT dir of the floor dump the roll builds, s0/ and s1/ in battery-dump format; DEFAULT $R9E3_OUT/floor_dump)
#   R9E3_V72_LABELS (v7.2 labels jsonl.gz for the strategic rows)   R9E3_MIN_FREE_GB   R9E3_DRY
# ARGV GUARD (2026-12-04): before the lock, every absolute path string in each run's config.json must exist (exit 3 ARGV-PATH-MISSING naming path, run and remedy); --dry prints PRESENT/MISSING per path.
# EXIT: 0 PASS | 1 verdict not PASS | 2 judge REFUSED | 3 harness abort (ROLL_ABORTED written) | 4 refused to start (pins / tree) | 5 rolls done, AWAITING the off-Thor inputs | 6 E3 not done / GPU busy / disk.
# TRAPS (TRAPS.md): no `pgrep -f` on a pattern this command line contains; detach with `nohup setsid ... < /dev/null &`; the Thor python needs `-X utf8`.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY="${R9E3_DRY:-0}"; EXTRA_NAME=""; EXTRA_CKPT=""; EXTRA_GIVEN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry) DRY=1;;
    --extra-arm) shift; [ $# -gt 0 ] || { echo "[r9e3_roll] --extra-arm needs NAME=CKPT" >&2; exit 4; }
                 EXTRA_GIVEN=1; case "$1" in *=*) EXTRA_NAME="${1%%=*}"; EXTRA_CKPT="${1#*=}";; *) echo "[r9e3_roll] --extra-arm needs NAME=CKPT, got '$1'" >&2; exit 4;; esac;;
    *) echo "[r9e3_roll] unknown argument '$1'" >&2; exit 4;;
  esac
  shift
done
if [ "$EXTRA_GIVEN" = 1 ]; then
  case "$EXTRA_NAME" in *[!A-Za-z0-9_]*|"") echo "[r9e3_roll] refusing: --extra-arm NAME must match [A-Za-z0-9_]+, got '$EXTRA_NAME'" >&2; exit 4;; esac
  case "$EXTRA_NAME" in R9|R8|READ) echo "[r9e3_roll] refusing: --extra-arm NAME '$EXTRA_NAME' collides with a scored arm" >&2; exit 4;; esac
  [ -n "$EXTRA_CKPT" ] || { echo "[r9e3_roll] refusing: --extra-arm CKPT is empty" >&2; exit 4; }
fi
PINS="R9E3_R9_RUN R9E3_R8_RUN R9E3_TREE R9E3_COMMIT R9E3_PF_CODE PF_R8_CODE PF_NF_HOLD R8_EVAL_KIT R9E3_REMAP R9E3_SPLIT R9E3_S2 R9E3_LIFT_VALID R9E3_OUT L1_PF_CODE L1_R8_CODE R9E3_LEAD_BLOCK R9E3_MAP_GT_ROOT R9E3_V72_LABELS"
MISS=""
for _p in $PINS; do [ -n "${!_p:-}" ] || MISS="$MISS $_p"; done
if [ -n "$MISS" ]; then echo "[r9e3_roll] refusing: unset env pin(s):$MISS -- no dev-box default is taken on Thor" >&2; exit 4; fi
if [ -n "${R8_NO_POSE_SYNC:-}" ]; then echo "[r9e3_roll] refusing: R8_NO_POSE_SYNC is set -- E3 reads the CORRECTED pose clock; unset it" >&2; exit 4; fi
case "$R9E3_COMMIT" in *[!0-9a-f]*|"") echo "[r9e3_roll] refusing: R9E3_COMMIT must be lower-case hex" >&2; exit 4;; esac
[ "${#R9E3_COMMIT}" -ge 12 ] || { echo "[r9e3_roll] refusing: R9E3_COMMIT must be >= 12 hex chars" >&2; exit 4; }

T="$R9E3_TREE"; OUT="$R9E3_OUT"; RD="$OUT/read"; LOGS="$OUT/logs"
RUN9="$R9E3_R9_RUN"; RUN8="$R9E3_R8_RUN"; CK="model_ema.pt"     # E3 scores the EMA only (design 5.1): there is no ckpt-name switch
SPLIT="$R9E3_SPLIT"; S2="$R9E3_S2"
export R8_LAUNCH_TREE="$T"                                      # r8_repoint.LAUNCH_TREE (the E2 driver asserts it equals this pin)
export R9E2_REMAP="$R9E3_REMAP" R9E2_SPLIT="$SPLIT" R9E2_PF_CODE="$R9E3_PF_CODE"      # the names the imported E2 driver reads
PY="${R9E3_PY:-/home/nvidia/venvs/tanitad-train/bin/python}"
LOCKF="${R9E3_LOCKF:-/home/nvidia/refcv7_post/thor_gpu.lock}"
LOCK_MAX_S="${R9E3_LOCK_MAX_S:-43200}"
SEP="${R9E3_PATHSEP:-:}"
PYPATH="${R9E3_PYTHONPATH:-$T/stack$SEP$T/stack/scripts$SEP$T/taniteval}"
OPS="$T/stack/ops/r9e3_read"; R2OPS="$T/stack/ops/r9e2_read"
INC="$T/FlyWheels/TanitAD_EvalFlyWheel/incoming"
MS_CODE="${R9E3_MAPSEL_CODE:-$INC/2026-10-25-refcv9-mapsel/code}"
CB_SCRIPT="${R9E3_CAMBLIND_SCRIPT:-$INC/2026-11-03-refcv9-camblind/code/camblind_roll_r9.py}"
CB_CWD="${R9E3_CB_CWD:-$OUT/camblind_cwd}"
CB_REMAP_REL="C:/Users/Admin/refcv8_pf/refcv9_l1/code/refcv8_eval_remap_devbox_l1.json"       # camblind_roll_r9.py hard-codes this RELATIVE-on-Thor path
SHIM="${R9E3_SHIM:-$T/stack/ops/r9e1_read/shim_scipy}"
SPLIT_SHA_PIN="ca5af0203320aba4f89e09be81a6bf079d9d4d77708ccb8a3ca2a0ea57e8db0a"      # DEV_HOLD_SPLIT.json (as r9e2_roll.sh)
GATES="${R9E3_GATES:-/home/nvidia/r8ns/perc8/out/T_nosync/refcv8_det_presence_gates_train.json}"
GATES_SHA="f4cb9a94f1dc3208599438e6748d19dfd12a0261dd7e476a8934b7ae53b94611"
# STRATEGIC is reported in full (PI 2026-11-16, "strategic is not paused anymore"): R9E3_V72_LABELS is a REQUIRED pin and must be the banked v7.2 EVAL
# label release (`.../Data Engineering/Implementation/incoming/2026-09-04-v72-label-release/raw/s2_labels_v7.2_eval.jsonl.gz`); a NOT-SUPPLIED STRATEGIC
# block may only come from a computation that ran and failed (logged), never from a pin left unset.
V72_LABELS_SHA="78d908f0104b1468528bbb4f0b395ded0d3efc6ff6b57883636086abbba4695b"
BOOT=2000; SEED=0
MIN_FREE_GB="${R9E3_MIN_FREE_GB:-15}"
command -v flock >/dev/null 2>&1 && HAVE_FLOCK=1 || HAVE_FLOCK=0

q() { printf '%q ' "$@"; }
ev() { echo "ZZR9E3ROLL-$1ZZ $(date -u +%H:%M:%SZ) ${*:2}"; [ "$DRY" = 1 ] || echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$OUT/ROLL_STATUS.txt"; }
X() { if [ "$DRY" = 1 ]; then echo "[dry] $(q "$@")"; return 0; fi; "$@"; }
XL() { local lg="$1"; shift; if [ "$DRY" = 1 ]; then echo "[dry] $(q "$@")> $lg.out 2> $lg.err"; return 0; fi; "$@" > "$lg.out" 2> "$lg.err"; }
XC() { local d="$1"; shift; if [ "$DRY" = 1 ]; then echo "[dry] cd $d"; XL "$@"; else ( cd "$d" && XL "$@" ); fi; }
penv() {           # $1 = PYTHONPATH, rest = the command (dump / eval / readers)
  local pp="$1"; shift
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_HUB_TOKEN -u REFCV7_KIT -u REFCV7_REMAP_OVERRIDES -u REFCV7_REPO \
  PYTHONPATH="$pp" PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  HF_TOKEN_PATH=/nonexistent/hf_token REFCV6_KIT=/home/nvidia REFCV6_REMAP_OVERRIDES="$T/stack/ops/refcv8_eval_remap_a2_thor.json" "$@"; }
renv() {           # $1 = PYTHONPATH, rest = the command (the ROLLS: r8_repoint.configure_env() sets REFCV7_* itself and REFUSES a conflicting REFCV6_*)
  local pp="$1"; shift
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_HUB_TOKEN -u REFCV7_KIT -u REFCV7_REMAP_OVERRIDES -u REFCV7_REPO \
  -u REFCV6_KIT -u REFCV6_REMAP_OVERRIDES -u REFCV6_REPO -u R8_NO_POSE_SYNC \
  PYTHONPATH="$pp" PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  HF_TOKEN_PATH=/nonexistent/hf_token "$@"; }

LOCK_HELD=0
take_lock() {      # $1 = max seconds -> 0 when held   (r9e2_roll.sh, verbatim)
  if [ "$HAVE_FLOCK" = 1 ]; then
    exec 9>"$LOCKF" || return 1
    flock -w "$1" 9 || { exec 9>&-; return 1; }
  else
    local t0; t0=$(date +%s)
    while ! mkdir "$LOCKF.d" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt "$1" ] && return 1; sleep 1; done
  fi
  LOCK_HELD=1; return 0
}
release_lock() {
  [ "$LOCK_HELD" = 1 ] || return 0
  if [ "$HAVE_FLOCK" = 1 ]; then exec 9>&-; else rmdir "$LOCKF.d" 2>/dev/null; fi
  LOCK_HELD=0
}
abort() {          # $1 = TAG, $2 = detail
  if [ "$DRY" = 1 ]; then echo "ZZR9E3ROLL-ABORTEDZZ (dry) $1 -- ${2:-}"; exit 3; fi
  printf '%s %s\n%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" "${2:-}" > "$OUT/ROLL_ABORTED"
  ev ABORTED "$1 -- ${2:-}"
  release_lock
  exit 3
}
need() {           # $1 = file, $2 = what   (a real run: must exist and be non-empty; a dry run: print it)
  if [ "$DRY" = 1 ]; then echo "[dry] require nonempty $1  ($2)"; return 0; fi
  [ -s "$1" ] || abort NO-INPUT "$2: $1 is missing or empty"
}

# ---- 0. THE E3 DONE-MARKER, BEFORE ANYTHING ELSE (exit 6) -------------------------------------------------------------------------------
trainer_alive() {
  local pidf="$RUN9/train.pid"
  if [ -s "$pidf" ] && kill -0 "$(cat "$pidf" 2>/dev/null)" 2>/dev/null; then return 0; fi
  ps -eo pid=,args= 2>/dev/null | awk '/refc_v3_train|supervise_run/ && !/awk/ {f=1} END{exit !f}'
}
gpu_apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]'; }
E3_DONE=1
{ grep -Eq '"done": *true' "$RUN9/summary.json" 2>/dev/null && grep -Eq '"final_step": *73280([^0-9]|$)' "$RUN9/summary.json" 2>/dev/null; } || E3_DONE=0
[ -s "$RUN9/$CK" ] || E3_DONE=0
if [ "$DRY" = 1 ]; then
  echo "[dry] E3 done-marker $RUN9/summary.json (done true, final_step 73280) + $RUN9/$CK: $([ "$E3_DONE" = 1 ] && echo PRESENT || echo 'ABSENT -- a real run would refuse here, exit 6')"
  echo "[dry] require no trainer alive (train.pid dead; no refc_v3_train / supervise_run process) and no GPU compute app (a real run refuses, exit 6)"
  echo "[dry] require >= $MIN_FREE_GB GB free on the filesystem of $OUT"
else
  [ "$E3_DONE" = 1 ] || { echo "[r9e3_roll] refusing (exit 6): the E3 run is not done -- $RUN9/summary.json lacks \"done\": true at \"final_step\": 73280, or $RUN9/$CK is missing" >&2; exit 6; }
  if trainer_alive; then echo "[r9e3_roll] refusing (exit 6): a trainer / supervisor process is alive" >&2; exit 6; fi
  NA0="$(gpu_apps)"; [ "${NA0:-0}" = 0 ] || { echo "[r9e3_roll] refusing (exit 6): $NA0 compute app(s) on the GPU" >&2; exit 6; }
  FREE_GB="$(df -Pk "$(dirname "$OUT")" 2>/dev/null | awk 'NR==2 {printf "%d", $4/1048576}')"
  [ "${FREE_GB:-0}" -ge "$MIN_FREE_GB" ] || { echo "[r9e3_roll] refusing (exit 6): ${FREE_GB:-?} GB free under $(dirname "$OUT"), need >= $MIN_FREE_GB (R9E3_MIN_FREE_GB)" >&2; exit 6; }
fi

if [ "$HAVE_FLOCK" = 0 ] && [ "$DRY" != 1 ]; then echo "[r9e3_roll] no flock: refusing a real run without the GPU-lock discipline" >&2; exit 4; fi
# ---- the frozen read tree at a NAMED commit ---------------------------------------------------------------------------------------------
if [ "$DRY" = 1 ]; then echo "[dry] require $T.commit starting with $R9E3_COMMIT (r9e3_make_read_tree.sh writes it)"; else
  [ -d "$T/stack" ] || { echo "[r9e3_roll] refusing: $T is not a read tree" >&2; exit 4; }
  TC="$(tr -d '[:space:]' < "$T.commit" 2>/dev/null || true)"
  case "$TC" in "$R9E3_COMMIT"*) :;; *) echo "[r9e3_roll] refusing: $T.commit is '$TC', not the named commit $R9E3_COMMIT" >&2; exit 4;; esac
  mkdir -p "$OUT" "$RD/s6c" "$LOGS" || exit 4
fi
ev START "dry=$DRY r9=$RUN9 r8=$RUN8 out=$OUT tree=$T commit=$R9E3_COMMIT split=$SPLIT seeds=0,1 extra=${EXTRA_NAME:-none} e3_done=$E3_DONE"

# >>> argv-paths (ARGV-GUARD, 2026-12-04)
# The loaders REPLAY a checkpoint's config.json argv, so every absolute path string in it must still exist.  MEASURED 2026-12-04: the R8 roll died 7 s in, after R9 had rolled 2 h 42 min,
# because R8's argv names a launch_tree/ that a disk sweep had deleted.  The tree is re-creatable from git: <run>/gate_exec_1.json field "commit" names the launch commit.
check_argv_paths() {   # $1 = run label (R9|R8), $2 = run dir ; a real run aborts on the first MISSING set, a dry run only prints PRESENT/MISSING per path
  local lab="$1" rd="$2" cfg="$2/config.json" p miss="" n=0
  if [ ! -s "$cfg" ]; then [ "$DRY" = 1 ] && echo "[dry] require argv paths of $lab exist  (NOT CHECKED: $cfg absent)"; return 0; fi
  while IFS= read -r p; do
    [ -n "$p" ] || continue
    n=$((n+1))
    if [ -e "$p" ]; then [ "$DRY" = 1 ] && echo "[dry] require argv path $lab PRESENT $p"
    else miss="$miss $p"; [ "$DRY" = 1 ] && echo "[dry] require argv path $lab MISSING $p"; fi
  done < <(grep -oE '"/[A-Za-z0-9_.-]+/[^" ]*"' "$cfg" | tr -d '"' | sort -u)
  [ -z "$miss" ] || [ "$DRY" = 1 ] || abort ARGV-PATH-MISSING "run $lab ($rd): the config.json argv names path(s) that do not exist:$miss -- the loader replays that argv.  REMEDY: restore the tree from the run's launch commit (field \"commit\" in $rd/gate_exec_1.json): git export of that commit, blob-verified (the MM tool restore_tree_thor.sh <commit> <dest>); never from the tip"
  return 0
}
# <<< argv-paths
# ---- inputs, checked BEFORE the GPU lock -------------------------------------------------------------------------------------------------
for R in "$RUN9" "$RUN8"; do need "$R/$CK" "run checkpoint (EMA)"; need "$R/config.json" "run config"; done
check_argv_paths R9 "$RUN9"; check_argv_paths R8 "$RUN8"      # every absolute path in each run's argv must exist (before the lock)
[ -z "$EXTRA_NAME" ] || { need "$EXTRA_CKPT" "extra-arm checkpoint"; EXTRA_CFG="$(dirname "$EXTRA_CKPT")/config.json"; [ "$DRY" = 1 ] || [ -s "$EXTRA_CFG" ] || EXTRA_CFG="$RUN9/config.json"; }
need "$SPLIT" "DEV_HOLD_SPLIT.json"; need "$S2" "s2_windows.json"; need "$R9E3_REMAP" "Thor remap json"
need "$PF_R8_CODE/r8_repoint.py" "PF_R8_CODE"; need "$R9E3_PF_CODE/roll_seed_r8_pf.py" "R9E3_PF_CODE"; need "$CB_SCRIPT" "camblind_roll_r9.py"
need "$INC/2026-10-27-refcv9-anticheat/PREREG_ANTICHEAT_REFCV8.md" "camblind PKG prereg"; need "$INC/2026-10-27-refcv9-anticheat/PREREG_ANTICHEAT_REFCV8.sha256" "camblind PKG seal"
need "$INC/2026-10-27-refcv9-anticheat/code/anticheat_common.py" "camblind PKG source"
for f in run_battery_r9_e3.py mapsel_roll_r9_e3.py r9e3_readers.py r9e3_map_paired.py r9e3_inputs.py r9e3_tools.py r9e3_compliance.py r9e3_kbase.py s6c_hold3.py; do need "$OPS/$f" "E3 read tool $f"; done
for f in run_battery_r9_e2.py roll_seed_r9_e2.py camblind_roll_r9_e2.py mapsel_roll_r9_e2.py r9e2_s6c_tools.py s6c_dev.py; do need "$R2OPS/$f" "E2 driver $f (imported by the E3 wrappers)"; done
need "$MS_CODE/mapsel_roll.py" "MAPSEL roll"; need "$MS_CODE/../PREREG_MAPSEL.md" "MAPSEL prereg"; need "$MS_CODE/../PREREG_MAPSEL.sha256" "MAPSEL prereg seal"
need "$T/stack/tanitad/configs/refcv8_join_label_defects_train4572.json" "refcv8 join-defect masks (the R8 dump's remap target)"; need "$T/stack/scripts/r9_e1_dump.py" "dump"; need "$T/stack/scripts/r9_e1_eval.py" "eval"; need "$T/stack/scripts/r9_e2_families.py" "families"
need "$T/stack/scripts/r9_e2_distkeep.py" "distance keeping"; need "$T/stack/scripts/r9_e3_verdict.py" "judge"; need "$T/stack/scripts/r9_e3_w12.py" "w12"
if [ ! -s "$R9E3_LEAD_BLOCK" ] && [ "$DRY" != 1 ]; then abort NO-LEAD-BLOCK "R9E3_LEAD_BLOCK=$R9E3_LEAD_BLOCK is not a file"; fi
[ "$DRY" = 1 ] && echo "[dry] require exists $R9E3_LEAD_BLOCK  (the B1 EVAL lead block on the roll's 0.5 s grid, pose-sync clock)"
if [ ! -e "$R9E3_LIFT_VALID" ] && [ "$DRY" != 1 ]; then abort NO-LIFT-VALID "R9E3_LIFT_VALID=$R9E3_LIFT_VALID is not a sidecar / raster dir"; fi
if [ "$DRY" = 1 ]; then echo "[dry] require sha256($SPLIT) == $SPLIT_SHA_PIN (or DEV_HOLD_SPLIT.sha256 beside it)"; else
  SHAF="$(dirname "$SPLIT")/DEV_HOLD_SPLIT.sha256"
  if [ -s "$SHAF" ]; then EXP="$(awk '{print $1; exit}' "$SHAF")"; else EXP="$SPLIT_SHA_PIN"; fi
  GOT="$(sha256sum "$SPLIT" | cut -d' ' -f1)"; [ "$GOT" = "$EXP" ] || abort SPLIT-SHA "$SPLIT sha256 $GOT != expected $EXP"
fi
if [ -n "${R9E3_GATE_ARGS:-}" ]; then GATEARGS="$R9E3_GATE_ARGS"; else
  if [ "$DRY" = 1 ]; then echo "[dry] require sha256($GATES) == $GATES_SHA"; else
    need "$GATES" "presence gates"; GG="$(sha256sum "$GATES" | cut -d' ' -f1)"; [ "$GG" = "$GATES_SHA" ] || abort GATES-SHA "$GATES sha256 $GG != pinned $GATES_SHA"
  fi
  GATEARGS="--gates-json $GATES"
fi
if [ "$DRY" = 1 ]; then echo "[dry] require sha256($R9E3_V72_LABELS) == $V72_LABELS_SHA"; else
  need "$R9E3_V72_LABELS" "v7.2 eval labels (STRATEGIC)"; VL="$(sha256sum "$R9E3_V72_LABELS" | cut -d' ' -f1)"
  [ "$VL" = "$V72_LABELS_SHA" ] || abort V72-SHA "$R9E3_V72_LABELS sha256 $VL != pinned $V72_LABELS_SHA (the banked v7.2 eval release)"
fi
# ---- W5 EGO-ONLY FLOOR (hold_r9_w5_floorclock, 2026-11-30): the REF-1 floor on the CORRECTED pose clock.  REF-1 (2026-10-27) ran on the UNSHIFTED clock, E3 reads every arm on the corrected one, and the
#      old table's `g` is up to 0.1876 m off a corrected-clock dump's, so r9e3_floor.py would REFUSE it (G_ATOL 1e-4) and W5 would come back incomplete.  The TABLE (the floor's plans on the 4,754
#      eval139 S2 windows, built on the dev box by `r9e3_floor.py table --clock corrected`; ridge on train139, n_train 4,212, DIRECT lambda 0.1) is the PRE-LOCK INPUT: FLOOR-MISSING / FLOOR-SHA refuse before the
#      lock.  The floor DUMP is built at READ time, numpy only, from that table and the roll's OWN R8 dump (windows, g, v0), right after the R8 roll: a table on another clock REFUSES there (FLOOR-DUMP-FAILED).
FLOOR_TABLE="${R9E3_FLOOR_TABLE:-/home/nvidia/r8ns/r9e3/floor_table/FLOOR_S2_eval139_corrclock.npz}"
FLOOR_ROOT="${R9E3_FLOOR_DUMP_ROOT:-$OUT/floor_dump}"; R9E3_FLOOR_DUMP_ROOT="$FLOOR_ROOT"
FLOOR_TABLE_SHA="d5bc28ed93c84c65cae474713fc08c08b92fe97273ae81e30652bb67b36eac78"      # FLOOR_S2_eval139_corrclock.npz (hold_r9_w5_floorclock; corrected pose clock; ADE on all 4,754 windows 0.2680515513 m; the old unshifted table was 99cabded..., 0.2723659039 m)
if [ "$DRY" = 1 ]; then echo "[dry] require sha256($FLOOR_TABLE) == $FLOOR_TABLE_SHA  (the CORRECTED-clock ego-only-floor table of H-R9-ANTICHEAT-REF-1; W5; absent => FLOOR-MISSING, other sha => FLOOR-SHA; the floor dump is built after the R8 roll)"; else
  [ -s "$FLOOR_TABLE" ] || abort FLOOR-MISSING "no corrected-clock ego-only-floor table at $FLOOR_TABLE (build: r9e3_floor.py table --clock corrected, dev box; ship to Thor)"
  FT_GOT="$(sha256sum "$FLOOR_TABLE" | cut -d' ' -f1)"
  [ "$FT_GOT" = "$FLOOR_TABLE_SHA" ] || abort FLOOR-SHA "$FLOOR_TABLE sha256 $FT_GOT != pinned $FLOOR_TABLE_SHA"
fi
PYPATH_CPU="$PYPATH"
if [ "$DRY" = 1 ]; then echo "[dry] probe: import scipy.ndimage under the venv; when absent the CPU steps append $SHIM (assumed absent in a dry run)"; PYPATH_CPU="$PYPATH$SEP$SHIM"; else
  if ! penv "$PYPATH" "$PY" -c 'import scipy.ndimage' > /dev/null 2>&1; then
    [ -f "$SHIM/scipy/ndimage/__init__.py" ] || abort NO-SCIPY "the venv has no scipy and $SHIM is missing"
    PYPATH_CPU="$PYPATH$SEP$SHIM"; ev SCIPY-SHIM "the CPU stages use $SHIM"
  fi
fi
ev INPUTS-OK "done-marker, disk, tree commit, pins, run dirs, split, S2, lift-valid, camblind PKG, scripts, gates checked before the lock"

# ---- the ONE lock hold ---------------------------------------------------------------------------------------------------------------------
ev LOCK-WAIT "taking the Thor GPU lock $LOCKF (<= ${LOCK_MAX_S}s)"
if [ "$DRY" = 1 ]; then echo "[dry] flock -w $LOCK_MAX_S $LOCKF (take_lock) ; GPU-empty loop over nvidia-smi --query-compute-apps (20 x 15 s)"; else
  take_lock "$LOCK_MAX_S" || abort LOCK-TIMEOUT "the Thor GPU lock stayed held for ${LOCK_MAX_S}s; nothing was run"
fi
ev LOCK-TAKEN "$LOCKF"
if [ "$DRY" != 1 ]; then
  NA=1; for _i in $(seq 1 20); do NA="$(gpu_apps)"; [ "$NA" = 0 ] && break; sleep 15; done
  [ "$NA" = 0 ] || abort GPU-NOT-EMPTY "$NA compute app(s) under the lock after 5 min; never share the GPU"
fi
ev GPU-CHECK "no compute app (dry run: skipped)"

roll_arm() {       # $1 = tag label (R9|R8|X_<NAME>), $2 = ckpt, $3 = config.json
  local A="$1" CKP="$2" CFG="$3" TAG="E3_$1_pf"
  if [ "$DRY" != 1 ] && [ -s "$OUT/$TAG/r9e3_all_windows.json" ] && [ -s "$OUT/$TAG/dump_s0/manifest.json" ] && [ -s "$OUT/$TAG/dump_s1/manifest.json" ]; then ev ROLL-SKIP "$A: $OUT/$TAG is complete"; return 0; fi
  ev ROLL-START "$A tag $TAG ckpt $CKP"
  XC "${R9E3_BASE_CWD:-.}" "$LOGS/roll_$A" renv "$PYPATH" "$PY" -X utf8 "$OPS/run_battery_r9_e3.py" --ckpt "$CKP" --config "$CFG" --no-g0 --no-baselines \
      --tag "$TAG" --infer-seeds 0,1 --lock-held --out-root "$OUT"; local rc=$?
  if [ "$DRY" != 1 ]; then
    [ -s "$OUT/$TAG/r9e3_all_windows.json" ] || abort ROLL-FAILED "$A rc=$rc: no $OUT/$TAG/r9e3_all_windows.json (read $LOGS/roll_$A.err)"
    for _s in 0 1; do [ -s "$OUT/$TAG/dump_s$_s/manifest.json" ] && [ -s "$OUT/$TAG/windows_s$_s.json" ] || abort ROLL-FAILED "$A rc=$rc: seed $_s dump / windows missing (read $LOGS/roll_$A.err)"; done
  fi
  ev ROLL-DONE "$A rc=$rc $OUT/$TAG"
}
roll_arm R9 "$RUN9/$CK" "$RUN9/config.json"
roll_arm R8 "$RUN8/$CK" "$RUN8/config.json"

# ---- the W5 floor dump, built at READ time from the pinned corrected-clock table and the roll's OWN R8 dump (numpy only, no GPU: seconds).  A table on another clock / other windows REFUSES here and the roll aborts
#      before the camera-blind / dump / MAPSEL steps (the R8 / R9 rolls are banked and skipped on a resume).
for S in 0 1; do
  if [ "$DRY" != 1 ] && [ -s "$FLOOR_ROOT/s$S/manifest.json" ] && grep -q "\"floor_table_sha256\": \"$FLOOR_TABLE_SHA\"" "$FLOOR_ROOT/s$S/manifest.json"; then ev FLOOR-DUMP-SKIP "seed $S: $FLOOR_ROOT/s$S is complete"; continue; fi
  [ "$DRY" = 1 ] || rm -rf "${FLOOR_ROOT:?}/s$S"
  XL "$LOGS/floor_dump_s$S" penv "$PYPATH" CUDA_VISIBLE_DEVICES= "$PY" -X utf8 "$OPS/r9e3_floor.py" dump --table "$FLOOR_TABLE" --like-dump "$OUT/E3_R8_pf/dump_s$S" --out-root "$FLOOR_ROOT" --seeds "$S"; rc=$?
  if [ "$DRY" != 1 ]; then [ -s "$FLOOR_ROOT/s$S/manifest.json" ] || abort FLOOR-DUMP-FAILED "seed $S rc=$rc: the corrected-clock floor table was REFUSED against the roll's own R8 dump (read $LOGS/floor_dump_s$S.err)"; fi
  ev FLOOR-DUMP-DONE "seed $S rc=$rc $FLOOR_ROOT/s$S (table sha256 $FLOOR_TABLE_SHA, like-dump $OUT/E3_R8_pf/dump_s$S)"
done

CBD="$OUT/E3_R9_camblind"
if [ "$DRY" = 1 ]; then
  echo "[dry] mkdir -p $CBD $CB_CWD/$(dirname "$CB_REMAP_REL")"; echo "[dry] cp $R9E3_REMAP $CB_CWD/$CB_REMAP_REL   (camblind_roll_r9.py's EVAL_REMAP is a RELATIVE path on Thor: cwd = $CB_CWD)"
else
  mkdir -p "$CBD" "$CB_CWD/$(dirname "$CB_REMAP_REL")" && cp "$R9E3_REMAP" "$CB_CWD/$CB_REMAP_REL" || abort CB-CWD "cannot provision $CB_CWD/$CB_REMAP_REL"
fi
for S in 0 1; do
  if [ "$DRY" != 1 ] && [ -s "$CBD/blind_roll_s$S.json" ] && [ -s "$CBD/dump_s$S/manifest.json" ]; then ev CAMBLIND-SKIP "seed $S: $CBD/blind_roll_s$S.json exists"; continue; fi
  ev CAMBLIND-START "seed $S derange-seed 0 (all windows)"
  XC "$CB_CWD" "$LOGS/camblind_s$S" renv "$PYPATH" "$PY" -X utf8 "$R2OPS/camblind_roll_r9_e2.py" --camblind-script "$CB_SCRIPT" --camera derange --derange-seed 0 \
      --ztac-out "$CBD/ztac_blind_s$S.npz" --require-seal -- --ckpt "$RUN9/$CK" --config "$RUN9/config.json" --seed "$S" --dump-dir "$CBD/dump_s$S" \
      --windows-json "$OUT/E3_R9_pf/windows_s$S.json" --device cuda --out-json "$CBD/blind_roll_s$S.json" --os-only; rc=$?
  if [ "$DRY" != 1 ]; then [ -s "$CBD/blind_roll_s$S.json" ] && [ -s "$CBD/dump_s$S/manifest.json" ] || abort CAMBLIND-FAILED "seed $S rc=$rc (read $LOGS/camblind_s$S.err)"; fi
  ev CAMBLIND-DONE "seed $S rc=$rc $CBD/blind_roll_s$S.json"
done

# E3-READ2 FINDING (parse-only probe of refcv8-r101-s0/config.json through refcv7_loader on the tip tree, 2026-11-29): the stock Thor remap (refcv8_eval_remap_a2_thor.json) leaves
# `--join-defect-masks /home/nvidia/refcv8_run/launch_tree/stack/tanitad/configs/refcv8_join_label_defects_train4572.json` as written in refcv8's argv, and THAT PATH DOES NOT EXIST ON THOR
# (refcv8_run/ holds runs/ only; the trainer pin refuses: "join defect masks file ... does not exist").  The file is tracked in the repo and sits in the read tree: the R8 dump gets a derived
# remap = the stock one + that one flag (only the R8 dump; the R9 config names r9e2/launch_tree, which exists).
R8_DEFECTS="$T/stack/tanitad/configs/refcv8_join_label_defects_train4572.json"; R8_DUMP_REMAP="$OUT/remap_r8_dump.json"
dump_arm() {       # $1 = R9|R8, $2 = run dir: the perception dump on HOLD (T0; deterministic, read once)
  local A="$1" RUN="$2" O="$RD/dump_$1" RM=()
  if [ "$A" = R8 ]; then
    XL "$LOGS/remap_r8_dump" "$PY" -X utf8 -c 'import json,sys; d=json.load(open(sys.argv[1], encoding="utf-8")); d["--join-defect-masks"]=sys.argv[2]; json.dump(d, open(sys.argv[3], "w", encoding="utf-8"), indent=1)'         "$T/stack/ops/refcv8_eval_remap_a2_thor.json" "$R8_DEFECTS" "$R8_DUMP_REMAP"
    if [ "$DRY" != 1 ]; then [ -s "$R8_DUMP_REMAP" ] || abort R8-REMAP "could not write $R8_DUMP_REMAP"; fi
    RM=(REFCV6_REMAP_OVERRIDES="$R8_DUMP_REMAP")
  fi
  if [ "$DRY" != 1 ] && [ -s "$O/dump.json" ]; then ev DUMP-SKIP "$A: $O/dump.json exists"; return 0; fi
  ev DUMP-START "$A ckpt $RUN/$CK split hold"
  [ "$DRY" = 1 ] || rm -rf "$O"
  XC "$T/stack" "$LOGS/dump_$A" penv "$PYPATH" ${RM[@]+"${RM[@]}"} "$PY" -X utf8 scripts/r9_e1_dump.py --ckpt "$RUN/$CK" --config "$RUN/config.json" --windows "$SPLIT" \
      --split hold --s2-windows "$S2" --require-ema --out "$O"; local rc=$?
  if [ "$DRY" != 1 ]; then [ -s "$O/dump.json" ] || abort DUMP-FAILED "$A rc=$rc (read $LOGS/dump_$A.err)"; fi
  ev DUMP-DONE "$A rc=$rc $O"
}
dump_arm R9 "$RUN9"
dump_arm R8 "$RUN8"

own_planes_mode() {   # $1 = config.json, $2 = override: skip iff the argv holds the exact token "--r9-map-banded" (a banded head has no 8-way raster by design)
  if [ -n "${2:-}" ]; then echo "$2"; elif grep -q -- '"--r9-map-banded"' "$1" 2>/dev/null; then echo skip; else echo require; fi
}
mapsel_arm() {     # $1 = R9|R8, $2 = run dir, $3 = override: the MAPSEL roll at seeds 0 and 1, ALL windows, inside the SAME lock hold
  local A="$1" RUN="$2" MD="$OUT/E3_$1_mapsel" S OPM rc
  OPM="$(own_planes_mode "$RUN/config.json" "${3:-}")"
  [ "$DRY" = 1 ] || mkdir -p "$MD" || abort MAPSEL-DIR "cannot create $MD"
  for S in 0 1; do
    if [ "$DRY" != 1 ] && [ -s "$MD/trace_s$S.npz" ] && "$PY" -X utf8 "$OPS/r9e3_tools.py" final "$MD/trace_s$S.npz" "$SPLIT" > /dev/null 2>&1; then ev MAPSEL-SKIP "$A seed $S: $MD/trace_s$S.npz is final"; continue; fi
    ev MAPSEL-START "$A seed $S own-planes $OPM ckpt $RUN/$CK"
    [ "$DRY" = 1 ] || rm -rf "$MD/rast_s$S" "$MD/dump_s$S"
    XC "${R9E3_BASE_CWD:-.}" "$LOGS/mapsel_${A}_s$S" renv "$PYPATH" "$PY" -X utf8 "$OPS/mapsel_roll_r9_e3.py" --mapsel-code "$MS_CODE" --infer-seed "$S" --own-planes "$OPM" \
        --trace-out "$MD/trace_s$S.npz" --rast-dir "$MD/rast_s$S" --map-gt-root "$R9E3_MAP_GT_ROOT" --require-seal -- \
        --ckpt "$RUN/$CK" --config "$RUN/config.json" --dump-dir "$MD/dump_s$S" --windows-json "$OUT/E3_${A}_pf/windows_s$S.json" --device cuda \
        --out-json "$MD/roll_s$S.json" --os-only; rc=$?
    if [ "$DRY" != 1 ]; then
      "$PY" -X utf8 "$OPS/r9e3_tools.py" final "$MD/trace_s$S.npz" "$SPLIT" > "$LOGS/mapsel_${A}_s$S.final" 2>&1 || abort MAPSEL-FAILED "$A seed $S rc=$rc: trace not final / not all windows ($(cat "$LOGS/mapsel_${A}_s$S.final" 2>/dev/null); read $LOGS/mapsel_${A}_s$S.err)"
      rm -rf "$MD/dump_s$S"                                          # the battery dump of the roll is a temp copy once the trace is final
    fi
    ev MAPSEL-DONE "$A seed $S rc=$rc $MD/trace_s$S.npz own-planes $OPM"
  done
}
mapsel_arm R9 "$RUN9" "${R9E3_OWN_PLANES_R9:-}"
mapsel_arm R8 "$RUN8" "${R9E3_OWN_PLANES_R8:-}"
if [ -n "$EXTRA_NAME" ]; then roll_arm "X_$EXTRA_NAME" "$EXTRA_CKPT" "${EXTRA_CFG:-$RUN9/config.json}"; fi
if [ "$DRY" = 1 ]; then echo "[dry] release the GPU lock $LOCKF"; else release_lock; fi
ev LOCK-RELEASED "$LOCKF (battery rolls, camera-blind, HOLD dumps, MAPSEL rolls${EXTRA_NAME:+, extra arm $EXTRA_NAME} were the only GPU steps)"

# ---- CPU only (Thor) -------------------------------------------------------------------------------------------------------------------------
LEAD=(--lead-block "$R9E3_LEAD_BLOCK")
for S in 0 1; do
  XL "$LOGS/families_s$S" penv "$PYPATH_CPU" CUDA_VISIBLE_DEVICES= "$PY" -X utf8 "$OPS/r9e3_readers.py" families --a-dump "$OUT/E3_R9_pf/dump_s$S" --b-dump "$OUT/E3_R8_pf/dump_s$S" \
      --seed "$S" --split "$SPLIT" --out "$RD/families_s$S.json"; rc=$?
  if [ "$DRY" != 1 ]; then [ -s "$RD/families_s$S.json" ] || abort FAMILIES-FAILED "seed $S rc=$rc (read $LOGS/families_s$S.err)"; fi
  ev FAMILIES-DONE "seed $S rc=$rc $RD/families_s$S.json"
  XL "$LOGS/distkeep_s$S" penv "$PYPATH_CPU" CUDA_VISIBLE_DEVICES= "$PY" -X utf8 "$OPS/r9e3_readers.py" distkeep --a-dump "$OUT/E3_R9_pf/dump_s$S" --b-dump "$OUT/E3_R8_pf/dump_s$S" \
      --seed "$S" --split "$SPLIT" "${LEAD[@]}" --merge-into "$RD/families_s$S.json" --out "$RD/distkeep_s$S.json"; rc=$?
  if [ "$DRY" != 1 ]; then { [ "$rc" = 0 ] && [ -s "$RD/distkeep_s$S.json" ]; } || abort DISTKEEP-FAILED "seed $S rc=$rc (read $LOGS/distkeep_s$S.err)"; fi
  ev DISTKEEP-DONE "seed $S rc=$rc $RD/distkeep_s$S.json (merged into families_s$S.json under LONGITUDINAL)"
  XL "$LOGS/camblind_read_s$S" penv "$PYPATH_CPU" CUDA_VISIBLE_DEVICES= "$PY" -X utf8 "$OPS/r9e3_readers.py" camblind --a-dump "$OUT/E3_R9_pf/dump_s$S" --b-dump "$CBD/dump_s$S" \
      --seed "$S" --split "$SPLIT" --out "$RD/camblind_s$S.json"; rc=$?
  if [ "$DRY" != 1 ]; then [ -s "$RD/camblind_s$S.json" ] || abort CAMBLIND-READ-FAILED "seed $S rc=$rc (read $LOGS/camblind_read_s$S.err)"; fi
  ev CAMBLIND-READ-DONE "seed $S rc=$rc $RD/camblind_s$S.json"
  XL "$LOGS/egofloor_read_s$S" penv "$PYPATH_CPU" CUDA_VISIBLE_DEVICES= "$PY" -X utf8 "$OPS/r9e3_readers.py" egofloor --a-dump "$OUT/E3_R9_pf/dump_s$S" --b-dump "$FLOOR_ROOT/s$S" \
      --seed "$S" --split "$SPLIT" --out "$RD/egofloor_s$S.json"; rc=$?
  if [ "$DRY" != 1 ]; then [ -s "$RD/egofloor_s$S.json" ] || abort EGOFLOOR-READ-FAILED "seed $S rc=$rc (read $LOGS/egofloor_read_s$S.err)"; fi
  ev EGOFLOOR-READ-DONE "seed $S rc=$rc $RD/egofloor_s$S.json"
  if [ -n "${R9E3_V72_LABELS:-}" ]; then      # STRATEGIC rows, REPORT-ONLY beside FAM-1 (non-fatal: E3 trains --no-strategic, S-DEC is NOT-COMPUTABLE by design)
    ST="$RD/strategic"; [ "$DRY" = 1 ] || mkdir -p "$ST"      # strategic_paired.py does not create its --out parent: without this every table write fails
    { XL "$LOGS/strat_r9_s$S" penv "$PYPATH_CPU" "$PY" -X utf8 "$T/taniteval/tools/strategic_paired.py" table --dump "$OUT/E3_R9_pf/dump_s$S" --labels "$R9E3_V72_LABELS" --arm E3_R9 --out "$ST/table_r9_s$S.json" \
      && XL "$LOGS/strat_r8_s$S" penv "$PYPATH_CPU" "$PY" -X utf8 "$T/taniteval/tools/strategic_paired.py" table --dump "$OUT/E3_R8_pf/dump_s$S" --labels "$R9E3_V72_LABELS" --arm refcv8 --out "$ST/table_r8_s$S.json" \
      && XL "$LOGS/strat_pair_s$S" penv "$PYPATH_CPU" "$PY" -X utf8 "$T/taniteval/tools/strategic_paired.py" pair --a "$ST/table_r9_s$S.json" --b "$ST/table_r8_s$S.json" --a-name E3 --b-name refcv8 --out "$ST/strategic_s$S.json" \
      && XL "$LOGS/strat_merge_s$S" penv "$PYPATH_CPU" "$PY" -X utf8 "$OPS/r9e3_readers.py" strategic --seed "$S" --pair "$ST/strategic_s$S.json" --merge-into "$RD/families_s$S.json"; } \
      && ev STRATEGIC-DONE "seed $S merged into families_s$S.json" || ev STRATEGIC-SKIP "seed $S: strategic rows not produced (report-only; STRATEGIC stays NOT-SUPPLIED) -- see $LOGS/strat_*_s$S.err"
  fi
done
for A in R9 R8; do
  if [ "$DRY" != 1 ] && [ -s "$RD/EVAL_$A.json" ]; then ev EVAL-SKIP "$A: $RD/EVAL_$A.json exists"; continue; fi
  PB=(); [ "$A" = R9 ] && PB=(--packs-b "$RD/dump_R8/perc_det.pkl")
  XC "$RD" "$LOGS/eval_$A" penv "$PYPATH_CPU" CUDA_VISIBLE_DEVICES= "$PY" -X utf8 "$T/stack/scripts/r9_e1_eval.py" --packs "$RD/dump_$A/perc_det.pkl" ${PB[@]+"${PB[@]}"} --rast-dir "$RD/dump_$A/rast" \
      --windows "$SPLIT" --split hold $GATEARGS --boot "$BOOT" --seed "$SEED" --lift-valid "$R9E3_LIFT_VALID" --map-beside-d3 --out "$RD/EVAL_$A.json"; rc=$?
  if [ "$DRY" != 1 ]; then [ -s "$RD/EVAL_$A.json" ] || abort EVAL-FAILED "$A rc=$rc (read $LOGS/eval_$A.err)"; fi
  ev EVAL-DONE "$A rc=$rc $RD/EVAL_$A.json"
done
R9E3_DRV_LEVEL="${R9E3_DRV_LEVEL:-128}"; DRVA=(--drv-level "$R9E3_DRV_LEVEL")      # MM pre-data decision 2026-11-29: one arm-neutral level, never a fitted one
XL "$LOGS/map_paired" penv "$PYPATH_CPU" CUDA_VISIBLE_DEVICES= "$PY" -X utf8 "$OPS/r9e3_map_paired.py" --rast-a "$RD/dump_R9/rast" --rast-b "$RD/dump_R8/rast" --lift-valid "$R9E3_LIFT_VALID" \
    --split "$SPLIT" ${DRVA[@]+"${DRVA[@]}"} --out "$RD/MAP_PAIRED.json"; rc=$?
if [ "$DRY" != 1 ]; then [ -s "$RD/MAP_PAIRED.json" ] || abort MAP-PAIRED-FAILED "rc=$rc (read $LOGS/map_paired.err)"; fi
ev MAP-PAIRED-DONE "rc=$rc $RD/MAP_PAIRED.json drv_level=$R9E3_DRV_LEVEL"

if [ -n "$EXTRA_NAME" ]; then                   # REPORT-ONLY extra arm: planner stages only, paired vs refcv9, NEVER in INPUTS.json
  XD="$OUT/extra/$EXTRA_NAME"; [ "$DRY" = 1 ] || mkdir -p "$XD"
  for S in 0 1; do
    XL "$LOGS/extra_families_s$S" penv "$PYPATH_CPU" CUDA_VISIBLE_DEVICES= "$PY" -X utf8 "$OPS/r9e3_readers.py" families --a-dump "$OUT/E3_X_${EXTRA_NAME}_pf/dump_s$S" --b-dump "$OUT/E3_R9_pf/dump_s$S" \
        --seed "$S" --split "$SPLIT" --out "$XD/families_s$S.json" || ev EXTRA-FAMILIES-FAILED "seed $S"
    XL "$LOGS/extra_distkeep_s$S" penv "$PYPATH_CPU" CUDA_VISIBLE_DEVICES= "$PY" -X utf8 "$OPS/r9e3_readers.py" distkeep --a-dump "$OUT/E3_X_${EXTRA_NAME}_pf/dump_s$S" --b-dump "$OUT/E3_R9_pf/dump_s$S" \
        --seed "$S" --split "$SPLIT" "${LEAD[@]}" --merge-into "$XD/families_s$S.json" --out "$XD/distkeep_s$S.json" || ev EXTRA-DISTKEEP-FAILED "seed $S"
    if [ -n "${R9E3_V72_LABELS:-}" ]; then
      { XL "$LOGS/extra_strat_x_s$S" penv "$PYPATH_CPU" "$PY" -X utf8 "$T/taniteval/tools/strategic_paired.py" table --dump "$OUT/E3_X_${EXTRA_NAME}_pf/dump_s$S" --labels "$R9E3_V72_LABELS" --arm "$EXTRA_NAME" --out "$XD/table_x_s$S.json" \
        && XL "$LOGS/extra_strat_pair_s$S" penv "$PYPATH_CPU" "$PY" -X utf8 "$T/taniteval/tools/strategic_paired.py" pair --a "$XD/table_x_s$S.json" --b "$RD/strategic/table_r9_s$S.json" --a-name "$EXTRA_NAME" --b-name E3 --out "$XD/strategic_s$S.json"; } \
        || ev EXTRA-STRATEGIC-SKIP "seed $S (report-only)"
    fi
    ev EXTRA-DONE "$EXTRA_NAME seed $S $XD (paired vs refcv9; NOT an input of the judge)"
  done
fi

# ---- the OFF-THOR GATE: S6c-HOLD + compliance + W1/W2 + K-BASE must exist before INPUTS / the verdict -------------------------------------------
GATEF=""; for S in 0 1; do GATEF="$GATEF $RD/s6c/S6C_R9_s$S.json $RD/compliance_s$S.json $RD/w12_s$S.json $RD/egofloor_s$S.json"; done; GATEF="$GATEF $RD/kbase.json"
if [ "$DRY" = 1 ]; then for f in $GATEF; do echo "[dry] require nonempty $f  (off-Thor: r9e3_s6c_resume.sh / the floor dump; absent => exit 5, no INPUTS, no verdict)"; done; else
  GMISS=""; for f in $GATEF; do [ -s "$f" ] || GMISS="$GMISS $f"; done
  if [ -n "$GMISS" ]; then
    printf 'Off-Thor scoring is pending (the verdict is NOT computed).\nmissing:%s\npull (dev box): %s/read/ (whole), %s/E3_{R9,R8}_mapsel/trace_s{0,1}.npz + rast_s{0,1}/, %s/E3_{R9,R8}_pf/s6_s{0,1}/ (W1/W2 a-dump)\nrun: r9e3_s6c_resume.sh (R9E3_RD=<pulled read dir> R9E3_MS_ROOT=<pulled %s>)\n' "$GMISS" "$OUT" "$OUT" "$OUT" "$OUT" > "$OUT/AWAIT_OFFTHOR"
    ev AWAIT-OFFTHOR "rolls done; missing:$GMISS -- see $OUT/AWAIT_OFFTHOR; exit 5, INPUTS.json NOT written, judge NOT run"
    exit 5
  fi
fi
ev OFFTHOR-READY "S6c-HOLD, compliance, W1/W2, W5, K-BASE files present under $RD"
XL "$LOGS/inputs" penv "$PYPATH_CPU" "$PY" -X utf8 "$OPS/r9e3_inputs.py" --rd "$RD" --run-summary "$RUN9/summary.json" --out "$RD/INPUTS.json"; rc=$?
if [ "$DRY" != 1 ]; then [ -s "$RD/INPUTS.json" ] || abort INPUTS-FAILED "rc=$rc (read $LOGS/inputs.err)"; fi
ev INPUTS-WRITTEN "$RD/INPUTS.json"
XL "$LOGS/verdict" penv "$PYPATH_CPU" CUDA_VISIBLE_DEVICES= "$PY" -X utf8 "$T/stack/scripts/r9_e3_verdict.py" --inputs "$RD/INPUTS.json" --out-dir "$RD"; VRC=$?
if [ "$DRY" = 1 ]; then ev DRY-DONE "nothing was run"; exit 0; fi
ev VERDICT-DONE "rc=$VRC $RD/E3_VERDICT.json $RD/E3_VERDICT.md (0 PASS / 1 FAIL|INCOMPLETE|VOID / 2 REFUSED)"
case "$VRC" in 0|1) exit "$VRC";; *) echo "[r9e3_roll] the judge REFUSED (rc=$VRC): read $LOGS/verdict.err" >&2; exit 2;; esac
