# s3fam: STRATEGIC family + TACTICAL goal-setting cell on the refc NAVSIM bridge (WP6, SPEC_REFCV10_S3.md sec. 2.3 / sec. 4)

CPU only. Tier T1-family (NAVSIM v1.1 open loop; the plan / TGP is the model's own, the human log is the reference). Evidence class of any number it emits: MEASURED on the named seams.
No bar, no pooled score: every metric is its own row (CLAUDE.md four-family rule). The module sits BESIDE `paired_families_navsim.py` and the banked kits; none is edited.

## What already existed (checked first) and what is reused
REFe's S_DEC and S_GOAL were already ported by `2026-12-04-famext/code/famext.py` (`strategic_token_columns`, `strategic_family`, lines ~417-455; the `capscorecard` copy differs only by line endings/2 lines).
REFe's definitions live in `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/eval/instruments/strategic_family.py` (header, lines 1-33):
S_DEC = "strategic decision = command adherence ... per-command confusion (commanded vs executed direction), per-class adherence (= recall) with n, all-token and turn-active (LEFT u RIGHT) cells";
S_GOAL = plan vs the logged human future at the 4 s endpoint (pose 7): endpoint error, endpoint heading error, route-progress ratio (ratio of sums, plan arc / logged arc), side-signed lateral offset.
Reused by import, unchanged: REFe `strategic_family.py` + `command_adherence.py` (REFE_EVAL_DIR), `famext.strategic_token_columns` (FAMEXT_DIR, default the sibling kit), `taniteval.ci` (TANITEVAL_ROOT, default `2026-12-04-famext/tests/_ref/taniteval`).

## What is new (`code/s3fam.py`)
1. The paired STRATEGIC rows on the **families' estimator** `taniteval.ci.paired_episode_cluster_bootstrap` (B - A, same resampled logs), the one `paired_families_navsim.py` reaches. famext's STRATEGIC block uses the PDMS estimator `navsim_ci`; REFe's native B 10,000 / seed 20260927 block is carried too (`_refe_native_paired`, `arms.*.strategic.refe_native`). Rows: `s_dec_adherent`, `s_goal_endpoint_error_m`, `s_goal_heading_err_rad`, `s_goal_lateral_offset_m`, `s_goal_route_progress_token_ratio` (the headline ratio of sums is in `refe_native`).
2. The **TACTICAL goal-setting cell** (`tgp_columns`, `tgp_cell`): TGP 4 s error = |tgp_xy - human pose 7|; constant-velocity baseline = |ego_velocity(t0) * 4.0 s - human pose 7| on the SAME tokens; paired tgp - cv; `beats_constant_velocity` is true only if that interval is separated below 0 (else the reading says the cell carries no goal-setting claim, SPEC E-4). Read from seam field `tgp_xy` (alias `r10_tgp_mu`, optional `tgp_valid`); absent -> `UNAVAILABLE` with reason and n.
3. Per-family UNAVAILABLE records with reason and n (no inputs / no command / no TGP field / TGP invalid everywhere); `CANNOT-RULE` below 8 logs (the bridge's navsim_ci rule; the point is still reported).
4. Controls inside every read: P1 self-pair exactly 0 with [0, 0]; P2 human log as the arm (S_GOAL errors literally 0, route ratio literally 1, TGP = human pose reads error 0); P3 same tokens; P4 the pairing mutated (B rolled by one token) must read NONZERO.
The STRATEGIC rows score the executed PLAN against the command (REFe's convention), so on a `strategic_off` seam they are computable once navtest_inputs is given; no strategic-layer output is read.

## Tests (whole files, CPU)
`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-s3fam/tests/test_s3fam.py`, 9 tests: TGP known values; cell must beat CV (perfect TGP wins, TGP = CV reads exactly 0 / [0,0] / not meaningful, TGP far worse reads RED); mutation of both `# EMIT` lines (constant-0 emitters flip the RED arm); strategic known values + regression arm; P1-P4 and the position-join mutation going RED (a seam holding the same rows in another order self-pairs to exactly 0 by token, and a position join does not); UNAVAILABLE paths; seam reader; CLI.
Env: `REFE_EVAL_DIR` (REFe eval/), `TANITAD_REPO` (stack/ + taniteval/); both default to the repo tree when the kit sits inside it.

## Dry run (`code/dryrun.py`, `dryrun/DRYRUN_RECORD.json`)
Real A1X-C seams (`seam_R8_LEGAL.npz`, `_s1.npz`, 12,146 tokens each, read-only): no `navtest_inputs` is banked beside them, so on real inputs both families read UNAVAILABLE (n 12,146, reason recorded) and neither seam has a TGP field. Part 2 builds a SYNTHETIC reference from the seam itself (human := seam s0 poses, etc.) purely to run every cell at scale: plumbing only, the numbers say nothing about A1X-C.

## MM answers (MM 4a3d05, 2026-12-10, at the land review)
1. **`tgp_xy` is the seam field name.** WP7 / WP8 and the R10-H read kit export the TGP's 4 s point (ego frame, metres, t_g = 4.0 s) under it; the MM checks the name when WP7 lands.
2. **Confirmed:** S_DEC and S_GOAL score the emitted PLAN, so they are computable on a `strategic_off` seam whenever the inputs exist; STRATEGIC is therefore NOT unavailable on the refc reads. A `g_str` 10 s cell needs a 10 s ground truth that `navtest_inputs` does not carry (8 future rows = 4 s): it reads UNAVAILABLE with that reason until a long-horizon source is wired (work item, not a pass).
3. **Canonical inputs:** `E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz` (the `INP` default of `2026-12-07-r10-arm-read/dev/r10_pull_read.sh:33` and the attribution kit's dev script). The MM ran this module on the real inputs for the R10-SCR reads (`results/real/`).
4. **REFe eval files:** accepted; the default `REFE_EVAL_DIR` is the repo tree, which holds them at the tip.

## MM questions
1. Seam field name for the TGP: I chose `tgp_xy` [N,2] (+ `tgp_valid`). WP7 must write that name, or tell me another.
2. The brief expects STRATEGIC UNAVAILABLE on the refc bridge (`strategic_off`); the plan-derived S_DEC/S_GOAL (as famext, as REFe) do not need a strategic head, so they read whenever navtest_inputs is supplied. Is that the intended reading, or should a head-derived cell (L8-C `g_str`, T_s 10 s) be added once a seam carries it?
3. Where is the canonical `navtest_inputs.json.gz` for the next read (the A1X-C seam folder has none)?
4. The CV baseline uses the t0 ego velocity vector of `ego_statuses[-1]` (no yaw-rate term), matching SPEC E-4's "constant-velocity extrapolation from the same ego_t0".
5. `REFE_EVAL_DIR` is not in the wp6 export; my local run used `git show` copies of `command_adherence.py`, `strategic_family.py`, `proxy_eval.py` at the TIP (deleted afterwards).
