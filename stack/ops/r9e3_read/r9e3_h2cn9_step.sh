#!/usr/bin/env bash
# r9e3_h2cn9_step.sh -- OPTIONAL post-read step: H2cn9, refcv9's own frozen progress stage (pre-reg H-R9-W5-LEVER-1).  NOT part of r9e3_roll.sh and does NOT change it.
# Triggers ONLY after E3's raw read FAILED W5 (the raw refcv9 read stays THE verdict).  Any Thor time needs a PI go.
#
#   usage:  [H2_DRY=1] bash r9e3_h2cn9_step.sh <phase> [--dry]
#   phases (each is idempotent; a phase refuses when its inputs are absent):
#     roll     THOR, one GPU-lock hold: E3-final on the 297 FRESH clips (battery roll, corrected clock) + the identity-camera z_tac bank on the fresh clips AND on eval139 (seeds 0, 1)
#     fit      DEV BOX, CPU: rows -> fit (refcv8's h2n_fit, seed 0) -> freeze.  STOPS after writing REGISTERED_H2CN9_STAGE.sha256: the MM registers + commits that sha BEFORE `apply`
#     apply    DEV BOX, CPU: gather -> apply (refuses unless sha256(stage) == the registered sha) -> STAGED dumps s0 / s1
#     read     DEV BOX, CPU: the sealed readers on the staged dumps: W5 (egofloor vs the corrected-clock floor), FAM-1 (vs refcv8), W1/W2 inputs (vs refcv8 + H2cn)
#
# ENV PINS (all REQUIRED, exit 4 when unset; R8_NO_POSE_SYNC must be UNSET: the fresh rows, the z_tac banks and E3's eval139 dumps are ALL on the CORRECTED clock; refcv8's own H2cn was
#   fitted AND applied on the UNSHIFTED clock, so its stage must NOT be reused, and a stage fitted on one clock is never applied on the other):
#   H2_TREE      the frozen read tree (the one E3's roll used)       H2_OUT      output dir (F:/refcv9_e3/h2cn9 on the dev box)
#   R9E3_OUT     the E3 roll's output dir (E3_R9_pf / E3_R8_pf dumps, read/, floor_dump/)       R9E3_R9_RUN  refcv9 run dir (model_ema.pt + config.json)
#   H2_FRESH_KIT the eval kit holding the 297 FRESH clips (layout of R8_EVAL_KIT; sha12 list: refcv9_l1c/select/final_ids_fresh_sha12.json; raw clip ids must be re-derived from
#                candidates_sha12.json and re-fetched: F:/l1c was deleted)       H2_FRESH_REMAP  the eval remap re-pointed at that kit (l1c_build_inputs.py)
#   R9E3_PF_CODE PF_R8_CODE R8_EVAL_KIT R9E3_REMAP R9E3_SPLIT   as r9e3_roll.sh        H2_CAMBLIND_SCRIPT  .../2026-11-03-refcv9-camblind/code/camblind_roll_r9.py
# OPTIONAL: H2_PY (python), H2_LOCKF (default /home/nvidia/refcv7_post/thor_gpu.lock), H2_LOCK_MAX_S.
# ESTIMATE (ESTIMATED, not measured): fresh battery roll + both z_tac banks ~ 2-3 Thor-h (D1's ~82 min per arm on eval139's 139 clips; 297 clips is ~2.1x clips, os-only banks are cheaper).
# EXIT: 0 ok | 4 refused to start | 5 a step is not built / its inputs are missing | 3 a step failed.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE="${1:-}"; shift || true
DRY="${H2_DRY:-0}"
for a in "$@"; do case "$a" in --dry) DRY=1;; *) echo "[h2cn9-step] unknown argument '$a'" >&2; exit 4;; esac; done
case "$PHASE" in roll|fit|apply|read) ;; *) echo "[h2cn9-step] usage: r9e3_h2cn9_step.sh roll|fit|apply|read [--dry]" >&2; exit 4;; esac
PINS="H2_TREE H2_OUT R9E3_OUT R9E3_R9_RUN H2_FRESH_KIT H2_FRESH_REMAP R9E3_PF_CODE PF_R8_CODE R8_EVAL_KIT R9E3_REMAP R9E3_SPLIT H2_CAMBLIND_SCRIPT"
MISS=""; for _p in $PINS; do [ -n "${!_p:-}" ] || MISS="$MISS $_p"; done
if [ -n "$MISS" ]; then echo "[h2cn9-step] refusing: unset env pin(s):$MISS" >&2; exit 4; fi
if [ -n "${R8_NO_POSE_SYNC:-}" ]; then echo "[h2cn9-step] refusing: R8_NO_POSE_SYNC is set -- H2cn9 is fitted and applied on the CORRECTED pose clock; unset it" >&2; exit 4; fi
PY="${H2_PY:-python}"; T="$H2_TREE"; OUT="$H2_OUT"; E3="$R9E3_OUT"; OPS="$T/stack/ops/r9e3_read"; CK="$R9E3_R9_RUN/model_ema.pt"; CFG="$R9E3_R9_RUN/config.json"
FRESH="$OUT/fresh"; BANKS="$OUT/banks"; STAGE="$OUT/stage"; STAGED="$OUT/staged"
LOCKF="${H2_LOCKF:-/home/nvidia/refcv7_post/thor_gpu.lock}"; LOCK_MAX_S="${H2_LOCK_MAX_S:-43200}"
run() { if [ "$DRY" = 1 ]; then echo "[dry] $*"; return 0; fi; "$@"; }
need() { [ "$DRY" = 1 ] || [ -e "$1" ] || { echo "[h2cn9-step] $2: $1 is missing (phase '$PHASE' refuses)" >&2; exit 5; }; }
mkdir -p "$OUT" 2>/dev/null || [ "$DRY" = 1 ]

case "$PHASE" in
roll)
  # the raw read must already exist: this step is a post-read lever, never a substitute for it
  need "$E3/E3_R9_pf/r9e3_all_windows.json" "E3's raw roll is not done"
  need "$E3/read" "E3's raw read dir is absent"
  run mkdir -p "$FRESH" "$BANKS"
  # ONE GPU-lock hold (take_lock as r9e3_roll.sh): the three rolls run back to back
  run flock -w "$LOCK_MAX_S" "$LOCKF" bash -c "
    set -e
    $PY -X utf8 $OPS/run_battery_r9_e3.py --ckpt $CK --config $CFG --no-g0 --no-baselines --tag H2_FRESH_R9_pf --infer-seeds 0 --lock-held --out-root $FRESH
    for S in 0 1; do
      $PY -X utf8 $T/stack/ops/r9e2_read/camblind_roll_r9_e2.py --camblind-script $H2_CAMBLIND_SCRIPT --camera identity --ztac-out $BANKS/ztac_eval_s\$S.npz --require-seal -- \\
          --ckpt $CK --config $CFG --seed \$S --dump-dir $BANKS/dump_eval_s\$S --windows-json $E3/E3_R9_pf/windows_s\$S.json --device cuda --out-json $BANKS/roll_eval_s\$S.json --os-only
    done
    $PY -X utf8 $T/stack/ops/r9e2_read/camblind_roll_r9_e2.py --camblind-script $H2_CAMBLIND_SCRIPT --camera identity --ztac-out $BANKS/ztac_fresh.npz --require-seal -- \\
        --ckpt $CK --config $CFG --seed 0 --dump-dir $BANKS/dump_fresh --windows-json $FRESH/H2_FRESH_R9_pf/windows_s0.json --device cuda --out-json $BANKS/roll_fresh.json --os-only
  "
  # the identity camera must reproduce the E3 raw dump's own plans (K-ID: the bank is of THE SAME model + windows the read scored); checked in the `fit` phase
  ;;
fit)
  need "$BANKS/ztac_fresh.npz" "fresh z_tac bank"; need "$FRESH/H2_FRESH_R9_pf" "fresh battery tree"
  run env CUDA_VISIBLE_DEVICES=-1 "$PY" -X utf8 "$OPS/r9e3_h2cn9.py" rows --tree-root "$FRESH" --tree H2_FRESH_R9_pf --bank "$BANKS/ztac_fresh.npz" --clock corrected --out "$OUT/fit_rows.npz" || exit 3
  run mkdir -p "$STAGE"
  run env CUDA_VISIBLE_DEVICES=-1 "$PY" -X utf8 "$OPS/r9e3_h2cn9.py" fit --rows "$OUT/fit_rows.npz" --out-dir "$STAGE" || exit 3
  run env CUDA_VISIBLE_DEVICES=-1 "$PY" -X utf8 "$OPS/r9e3_h2cn9.py" freeze --rows "$OUT/fit_rows.npz" --out-dir "$STAGE" || exit 3
  echo "[h2cn9-step] FROZEN. The MM registers $STAGE/REGISTERED_H2CN9_STAGE.sha256 (sha256 of H2CN9_STAGE_FROZEN.pt) in the register and commits it BEFORE the 'apply' phase: STOP HERE."
  ;;
apply)
  # ORDER GUARD (MM 4a3d05): `freeze` writes REGISTERED_H2CN9_STAGE.sha256 itself, so that file proves the stage's INTEGRITY, never that the sha was
  # registered BEFORE any staged eval139 output. The order is proved by a COMMIT: H2_REG_COMMIT (in the git dir H2_GIT) must be an ancestor of
  # H2_REG_BRANCH and its `Project Steering/GOALS_AND_CLAIMS.md` must carry the stage's sha256. Apply is the step that writes the staged outputs.
  REGBR="${H2_REG_BRANCH:-refs/heads/agent/arch-inf-20260803}"
  if [ "$DRY" = 1 ]; then
    echo "[dry] require H2_REG_COMMIT (git dir H2_GIT) to be an ancestor of $REGBR, with the stage sha256 in its Project Steering/GOALS_AND_CLAIMS.md"
  elif [ -z "${H2_REG_COMMIT:-}" ] || [ -z "${H2_GIT:-}" ]; then
    echo "[h2cn9-step] refusing: apply needs H2_REG_COMMIT and H2_GIT -- the commit that registers the frozen stage's sha256 BEFORE any staged eval139 output exists" >&2; exit 4
  fi
  need "$STAGE/H2CN9_STAGE_FROZEN.pt" "frozen stage"; need "$STAGE/REGISTERED_H2CN9_STAGE.sha256" "REGISTRATION (apply refuses without it)"
  if [ "$DRY" != 1 ]; then
    REGSHA="$(cut -d' ' -f1 "$STAGE/REGISTERED_H2CN9_STAGE.sha256" | tr -d '\r\n')"
    case "$REGSHA" in *[!0-9a-f]*|"") echo "[h2cn9-step] refusing: no 64-hex sha256 in $STAGE/REGISTERED_H2CN9_STAGE.sha256" >&2; exit 4;; esac
    [ "${#REGSHA}" -eq 64 ] || { echo "[h2cn9-step] refusing: no 64-hex sha256 in $STAGE/REGISTERED_H2CN9_STAGE.sha256" >&2; exit 4; }
    git -C "$H2_GIT" merge-base --is-ancestor "$H2_REG_COMMIT" "$REGBR" 2>/dev/null \
      || { echo "[h2cn9-step] refusing: H2_REG_COMMIT $H2_REG_COMMIT is not an ancestor of $REGBR in $H2_GIT (the registration is not committed on the branch)" >&2; exit 4; }
    git -C "$H2_GIT" show "$H2_REG_COMMIT:Project Steering/GOALS_AND_CLAIMS.md" 2>/dev/null | grep -q -F "$REGSHA" \
      || { echo "[h2cn9-step] refusing: the stage sha256 $REGSHA is not in Project Steering/GOALS_AND_CLAIMS.md at $H2_REG_COMMIT (register it first)" >&2; exit 4; }
    echo "[h2cn9-step] registration committed: $REGSHA is in the claims register at $H2_REG_COMMIT (an ancestor of $REGBR)"
  fi
  need "$BANKS/ztac_eval_s0.npz" "eval139 z_tac bank s0"; need "$BANKS/ztac_eval_s1.npz" "eval139 z_tac bank s1"
  # gather: per inference seed, X / Z / prior8 / plan8 per window from E3's battery tree (refcv8's own readers) + the identity-camera z_tac bank; REFUSES unless the rows are exactly
  # the raw read's windows (E3_R9_pf/dump_s<S>) and the bank holds every one of them. K-ID (the identity-camera bank's own plan == the tree's plan8) is RECORDED in each apply_inputs meta; set H2_KID_TOL_M (metres) to make it a refusal. refcv8's own s0 bank differs from its tree on 4630/4754 windows.
  run env CUDA_VISIBLE_DEVICES=-1 "$PY" -X utf8 "$OPS/r9e3_h2cn9.py" gather --tree-root "$E3" --tree E3_R9_pf --bank-s0 "$BANKS/ztac_eval_s0.npz" --bank-s1 "$BANKS/ztac_eval_s1.npz"       --like-dump-s0 "$E3/E3_R9_pf/dump_s0" --like-dump-s1 "$E3/E3_R9_pf/dump_s1" --seeds 0 1 --expect-n 4754 ${H2_KID_TOL_M:+--kid-tol-m "$H2_KID_TOL_M"} --out-dir "$OUT" || exit 5
  run env CUDA_VISIBLE_DEVICES=-1 "$PY" -X utf8 "$OPS/r9e3_h2cn9.py" apply --stage "$STAGE/H2CN9_STAGE_FROZEN.pt" --registered "$STAGE/REGISTERED_H2CN9_STAGE.sha256"       --inputs-s0 "$OUT/apply_inputs_s0.npz" --inputs-s1 "$OUT/apply_inputs_s1.npz" --like-dump-s0 "$E3/E3_R9_pf/dump_s0" --like-dump-s1 "$E3/E3_R9_pf/dump_s1" --out-root "$STAGED" --expect-n 4754 || exit 3
  ;;
read)
  need "$STAGED/s0/manifest.json" "staged dump s0"; need "$STAGED/s1/manifest.json" "staged dump s1"
  run mkdir -p "$OUT/read"
  for S in 0 1; do
    # W5: staged refcv9 vs the corrected-clock ego-only floor (the SAME floor dump the raw read used)
    run env CUDA_VISIBLE_DEVICES=-1 "$PY" -X utf8 "$OPS/r9e3_readers.py" egofloor --a-dump "$STAGED/s$S" --b-dump "$E3/floor_dump/s$S" --seed "$S" --split "$R9E3_SPLIT" --out "$OUT/read/egofloor_h2cn9_s$S.json" || exit 3
    # FAM-1: staged refcv9 vs refcv8 (raw refcv8 dump, as the raw read's FAM-1)
    run env CUDA_VISIBLE_DEVICES=-1 "$PY" -X utf8 "$OPS/r9e3_readers.py" families --a-dump "$STAGED/s$S" --b-dump "$E3/E3_R8_pf/dump_s$S" --seed "$S" --split "$R9E3_SPLIT" --out "$OUT/read/families_h2cn9_s$S.json" || exit 3
  done
  echo "[h2cn9-step] W1/W2 (staged refcv9 vs refcv8 + H2cn) run through r9e3_s6c_resume.sh's r9_e3_w12.py with --a-dump $STAGED/s<S>; refcv8 + H2cn's baseline dump is dev-box only."
  echo "[h2cn9-step] the RAW refcv9 read stays THE verdict; this is the lever arm read beside it."
  ;;
esac
