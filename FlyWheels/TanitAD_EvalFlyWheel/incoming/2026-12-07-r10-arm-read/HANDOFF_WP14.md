# WP14 hand-back: `r10_s3_faminput.py` (open item R10S3-FAMINPUT) -- the S3 outcome's `families` input from the real family instruments

`code/r10_s3_faminput.py` (+ `tests/test_s3_faminput.py`, 11 tests). Pure builder + CLI (`--sources --out [--h --f]`); `r10_s3_outcome.py` and every other existing file are unchanged.
Input `sources[t][i] = {"families": <paired_families_navsim dump>, "s3fam": <s3fam paired dump>}`, t, i in s0, s1. Checks: both dumps read `H - F` (direction string), and carry the
inference-seed tag of i (`_s1` for i1) -- a sign swap or seed swap is refused. Validation is the outcome's own `family_guard`.

## Mapping (source key paths; `CELL_MAP` in the builder)
| outcome cell | source | key path |
|---|---|---|
| TAC_traj_lat_correct, TAC_traj_lon_correct | families dump | `paired/families/tactical/<cell>/{delta,lo,hi}` |
| tgp_err_m | s3fam | `families/tactical_goal_setting/tgp_err_m`; else `unavailable/tactical_goal_setting` |
| s_dec_adherent, s_goal_endpoint_error_m, s_goal_heading_err_rad (DECIDING); s_goal_route_progress_token_ratio, s_goal_lateral_offset_m (beside) | s3fam | `families/strategic/<cell>`; else `unavailable/strategic` |

## Unmapped / UNAVAILABLE cells (nothing invented)
* **No cell is missing an emitter** (`MISSING_INSTRUMENT` empty).
* **`tgp_err_m` reads UNAVAILABLE on the real A1X-C dumps** (both inference seeds): the seams carry no `tgp_xy` / `r10_tgp_mu` field (n 12,146). On the real A1X-C stand-in the outcome is
  therefore `INCOMPLETE_FAMILIES`. **Work item (not a pass):** the S3 H/F seams must export `tgp_xy`; until then no S3 verdict can be reported.
* A `g_str` 10 s strategic cell: not an outcome cell; s3fam README says it needs a long-horizon ground truth (not wired).
* Not reachable on a real S3 pair yet: the real H-F pair dumps (R10-H minus R10-F, per training seed) do not exist; the test uses A1X-C minus A1 for both training seeds (stand-in).
