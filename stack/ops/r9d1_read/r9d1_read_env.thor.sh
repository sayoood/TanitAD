#!/usr/bin/env bash
# r9d1_read_env.thor.sh -- Thor env pins for the refcv9 D1 EARLY READ (E3 stable step 30,000 + decay 6,000 = EMA step 36,000; REFCV9_DESIGN 4.4).  usage:  source r9d1_read_env.thor.sh <V>
#   <V> = the E3 arm, i.e. the E2 GO arm: K2M1N20 | K2DC | K2DC02 (MM 2026-11-14: was hard-wired to K2M1N20; MM 2026-11-29: K2DC02 added = the REAL arm; its D1 run dir is r9e3-K2DC02-d1 with a DASH (MEASURED on Thor 2026-11-29); K2M1N20 / K2DC keep the unprobed _d1 form).
#
# HOW THE MM RUNS THE D1 READ.  The D1 read is driven through the landed E2 roll, r9e2_roll.sh, with R9E2_D1_MODE=1 (this file sets it).  The roll has TWO ARM SLOTS that are hard-named
#   K2 and K0 in every file / dir name; in a D1 read they hold:   slot K2 = the D1 arm  (r9e3-<V>_d1; K2DC02: r9e3-K2DC02-d1; EMA step 36,000 = model_ema.pt, which the trainer writes at step == --steps, so it exists only once D1 has ended)   slot K0 = the E2 arm  (r9e2-<V>, EMA step 6,000)
#   BOTH are ROLLED IN THE SAME READ (same environment, same thread count, same GPU lock hold; the reference is re-rolled, never reused).  D1 mode: no camera-blind roll / read (W4 is an
#   E2 clause; the D1 rule has none), the roll writes $R9E2_OUT/D1_ROLE_MAP.json (slot K2 = D1, slot K0 = K2), and at the end it does NOT run the E2 inputs writer or the E2 judge (no
#   E2_VERDICT is written; a D1 read can never be mistaken for an E2 result).
#     1. THOR HALF:    source r9d1_read_env.thor.sh <V> ; nohup setsid bash $R9E2_OPS/r9e2_roll.sh < /dev/null > $R9E2_OUT.log 2>&1 &      (the ROLL_STATUS.txt markers; ends with exit 5 =
#                      AWAIT_S6C, because S6c-DEV is scored off Thor, exactly as in E2)
#     2. DEV-BOX HALF: pull $R9E2_OUT/read/ and $R9E2_OUT/E2_{K2,K0}_mapsel/ (traces + rast) and D1_ROLE_MAP.json, then run r9d1_s6c_resume.sh (s6c_dev.py on the four traces, then
#                      r9d1_inputs.py -> INPUTS.json -> r9_d1_verdict.py -> D1_VERDICT.json / .md; rc 0 CONTINUE, 1 STOP-DIAGNOSE, 2 REFUSED).  Labels in the output are D1 / K2.
# Everything not set here is taken from the E2 env (sourced below with the same arm <V>): split, S2, lead block, gates, remap, map GT root, base cwd, lift-valid, the kit pins.
# UNVERIFIED (nothing here was probed on Thor): that /home/nvidia/r8ns/r9e3/runs/r9e3-<V>_d1 exists and its model_ema.pt IS step 36,000 (the roll's `need` only checks the file exists; check
#   the run's metrics/step before sourcing), and that R9E2_TREE (the E2 frozen read tree) is the code the D1 run was trained from -- if the E3 launch tree differs, build a new read tree with
#   r9e2_make_read_tree.sh and export R9E2_TREE=<it> BEFORE sourcing this file (the E2 env honours a preset R9E2_TREE).
_D1V="${1:?usage: source r9d1_read_env.thor.sh <V: the E3 arm = the E2 GO arm, K2M1N20 | K2DC | K2DC02>}"
case "$_D1V" in K2M1N20|K2DC|K2DC02) ;; *) echo "r9d1_read_env: unknown E3 arm $_D1V (K2M1N20 | K2DC | K2DC02)" >&2; unset _D1V; return 2 2>/dev/null || exit 2;; esac
_HERE_D1="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_HERE_D1/../r9e2_read/r9e2_read_env.thor.sh" "$_D1V"      # the E2 pins; its K0 / K2 / OUT lines are overridden just below
R9=/home/nvidia/r8ns
export R9E2_K0_RUN="$R9/r9e2/runs/r9e2-$_D1V"                      # slot K0 = the E2 arm (the reference), EMA at step 6,000
_D1DIR="r9e3-${_D1V}_d1"; [ "$_D1V" = K2DC02 ] && _D1DIR="r9e3-K2DC02-d1"   # K2DC02: the D1 run dir has a DASH (MEASURED on Thor 2026-11-29); the other arms keep the old unprobed _d1 form
export R9E2_K2_RUN="$R9/r9e3/runs/$_D1DIR"                         # slot K2 = the D1 arm: EMA at step 36,000
export R9E2_OUT="$R9/r9e3/runs/D1_READ"                            # its own OUT dir: never the E2 read's
export R9E2_OPS="$_HERE_D1/../r9e2_read"                           # the roll's staged drivers (run_battery_r9_e2.py, mapsel_roll_r9_e2.py, ...) live in the E2 ops dir
export R9E2_D1_MODE=1
unset _HERE_D1 R9 _D1V _D1DIR
