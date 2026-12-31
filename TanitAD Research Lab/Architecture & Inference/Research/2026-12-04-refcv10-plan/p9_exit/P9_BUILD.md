# P9-EXIT build record (2026-12-06)

Rule: `PREREG_P9_EXIT.md` (sealed sha256 65d64e77c22d9a044100f66def86a581dfad707b69d3989913cfad5cded5b181, written before any EXIT output).
Builder: `build_exit_nav_labels.py` (read-only on the v9 release, writes a separate patch store). Tests: `stack/tests/test_p9_exit_labels.py`.

## Result (MEASURED, `exit_label_counts.json`; base md5s verified against the manifests)

| | expected (prereg) | train4572 | eval139 |
|---|---|---|---|
| CoT EXIT_R rows / EXIT_L rows | 5,072 / 796 ; 237 / 0 | 5,072 / 796 | 237 / 0 |
| EXIT_R agree rows | 2,536-4,565 ; 119-213 | **1,599 (31.5 %) MISS** | **39 (16.5 %) MISS** |
| EXIT_L agree rows | 318-716 ; 0 | 367 (46.1 %) in range | 0 |
| EXIT_R / EXIT_L agree clips | 90-128 / 12-20 ; 4-6 | **56 MISS** / 11 MISS | **2 MISS** |
| undetermined share | <= 5 % | 0.7 % | 0 |
| agree rows previously FOLLOW | 50-80 % | **38.8 % MISS** | **23.1 % MISS** |
| rows changed outside CoT exit rows | 0 | 0 | 0 |
| B4 (EXIT token without CoT), B5 (wrong side / < 15 deg) | 0 / 0 | 0 / 0 | 0 / 0 |

B1, B2, B4, B5, B6 pass; **B3 is a MISS**, so per the prereg the patch is released tagged MISS and goes to the PI. Rule and ranges are not edited.
Train: 1,966 tokens changed (EXIT_L 367, EXIT_R 1,599); 3,902 rows get nav loss weight 0 (3,862 disagree, 40 undetermined).
Eval139: 39 rows change, 198 weight-0 rows, 2 clips with an exit: the eval set cannot carry an EXIT claim (6 CoT exit clips, 2 survive).
Of the train agree rows, 71 have the OPPOSITE-side TURN token today (EXIT now overrides it).

## What the MISS means (post-hoc diagnostic, NOT used to change the rule: `exit_posthoc_theta_diag.json`)
On CoT-EXIT rows the ego path mostly does not leave: median path heading change toward the CoT side is about +1 deg at 50 m
(R: q10/q50/q90 = -19 / +0.9 / +62 deg), and 11.6 % (R) go the OPPOSITE way by >= 15 deg. Share >= 15 deg toward the CoT side:
A30 26 %, A50 32 %, A80 34 % (R); 39 / 46 / 44 % (L). Moving to A80 or lowering the angle to 10 deg buys at most +3 points, so
the shortfall is NOT a constant: the CoT exit bit is a weak "the ego exits" signal (it also fires when the car passes an exit).
The disagree handling (weight 0) is what protects the nav loss from the 3,862 rows. The rule itself behaved as sealed.

## Verification
* `pytest stack/tests/test_p9_exit_labels.py`: 8 passed (CUDA hidden, `tanitad` resolved to the export tree).
* Mutation arms, each RED with a distinct failure: ANGLE_MIN_DEG=0 (sub-threshold row becomes EXIT), REQUIRE_COT=False (5 checks fail),
  EXIT_WINS_OVER_TURN=False (TURN not overridden), VERIFY_MD5=False (wrong base md5 accepted).
* Seal: the builder refuses to run if the prereg digest differs; a test tampers one byte and requires the refusal.

## Notes for the wiring
* `nav_exit_token_ttime` is emitted for symmetry only: `v9_labels.NAV_FORBIDDEN_AS_INPUT` bans `nav_token_ttime` as an input. Do not feed it.
* The existing nav args (`nav_side_next`, `nav_d_next_m`, `nav_d_end_m`, `nav_dyaw_next_deg`, `nav_args_valid`) are built from the TURN table, not the exit; on an
  EXIT row they are whatever the base row had. Whether EXIT needs its own args is open (HANDOFF).
* ECHO: tactical TAKE_EXIT target and the EXIT token share the CoT bit. See prereg section 3; every tactical exit number needs the nav-ablated control.

## Manifest
repo (staged by the MM): the 7 files under `.../p9_exit/` (PREREG md + sha256, builder, counts JSON, post-hoc diag JSON, this file, HANDOFF.md) and `stack/tests/test_p9_exit_labels.py`.
NOT in git, one copy each (re-creatable by `python build_exit_nav_labels.py --split <x>`): `F:/p9exit_work/out/exit_nav_patch_{train4572,eval139}.npz` + `.md5`
(4.4 MB / 139 KB; md5 793c058a...64 / ee98ace1...). Large npz outputs: the MM decides where to bank them (counts JSON holds their md5).
