# famext: DISTANCE KEEPING + STRATEGIC on the refc NAVSIM bridge (+ CAP-5 situation labels)

Closes the two families the bridge reported as UNAVAILABLE (n 0): REFCV10_PLAN sec. 4, RUNBOOK_X2X3 step 11, `paired_families_navsim.py` `unavailable{}`.
CPU only. Tier: **T1-family, NAVSIM v1.1 non-reactive open loop** (the plan is the model's own; agents are the LOGGED tracks and do not react to it).
Evidence class of every number it emits: MEASURED (ours, on the named seam + the metric cache). Nothing here is a PDMS bar; both families are REPORTED, per family, never pooled.

## What is reused, not re-derived
* gap / time gap / TTC: `taniteval/lead_metrics.py` (`per_step_gap`, `distance_keeping`), the programme's one convention. famext only builds the lead track, picks the lead, labels the situation.
* STRATEGIC: REFe `strategic_family.py` (`family_arm`, `family_paired`, which import `command_adherence.py`) called unchanged; imported from `REFE_EVAL_DIR`, not copied.
* intervals: the bridge's PDMS estimator `navsim_ci.paired_log_cluster_bootstrap` / `log_cluster_bootstrap` (single-stage token mean, cluster `log_name`, B 2000, seed 0, `nuplan_drive` sensitivity, >= 8 clusters, refuses when the two arms' NaN patterns differ). Never a quadrature combination.
  It answers "another draw of LOGS" only; training variance (H-ESTIM-SEED-1) and inference variance are not measured here. A separated interval is necessary, not sufficient.
  The STRATEGIC block carries REFe's native estimator (B 10,000, seed 20260927) beside it under `refe_native`.

## Definitions (thresholds are constants at the top of `code/famext.py`)
| term | definition | why |
|---|---|---|
| frame | ego rear-axle frame at t0, x forward, y left; plan and human = 8 poses at 0.5 s, origin excluded | NAVSIM agent-output contract, as `families7.py` |
| agent | metric-cache `PDMObservation` object of type VEHICLE or BICYCLE (51 samples at 0.1 s, t 0..5 s); read with a stub unpickler, no nuplan/navsim/shapely needed (centre = mean of the WKB box's 4 corners, length = box length) | "leading vehicle"; pedestrians, cones, barriers are the scorer's NC business |
| corridor | `lead_metrics.per_step_gap`: agent ahead in the path's own local frame, rear-face gap >= 0, \|lat\| < `LEAD_LAT_M` = 2.0 m | the programme's existing rule; follows the path, so a swerving plan loses its lead |
| lead of a path | nearest agent (smallest gap) in the path's corridor at t0 with gap <= 40 m (`LEAD_RANGE_M`); if none, the agent that ENTERS the corridor first within 4 s (ties nearest) | CAP-5 slice rule |
| headway_min_m | tightest rear-face gap over the 8 plan steps (rig origin to lead rear face, NOT bumper to bumper; the ego origin is the rear axle, so the true bumper gap is smaller by the rear-axle-to-front distance, ESTIMATED about 4 m, not applied) | lead_metrics convention, kept so numbers compare |
| time_gap_min_s | headway_min / ego speed at t0 (export `ego_velocity`); NaN below 0.5 m/s | lead_metrics |
| min_ttc_s | min over closing steps of gap / closing rate (clipped 20 m/s); capped 30 s = censored; `closing` flag kept | lead_metrics |
| tg2_s | gap at 2.0 s / the path's own speed over [1.5, 2.0] s; NaN if the lead is not in the corridor then or speed < 0.5 | CAP-5 (a) target "time gap at 2 s" |
| arm vs human | the same numbers for the LOGGED human future on the same token; reported beside the arm and as arm - human | the brief |
| no lead | `lead_found` False, NaN, counted (`lead_counts`: human has lead, plan has lead, slice present, none, slice-has-lead-but-plan-lost-it); never dropped, never a fake number | per-family n rule |

### CAP-5 per-token attributes (CAPABILITY_CRITERIA.md at 22c29248), from the LOGGED HUMAN path so the slice is arm independent
`cap5_lead_present`, `cap5_lead_speed_t0`, `cap5_lead_min_accel` (and max), `cap5_cut_in` (+ entry step), `cap5_leaving`, `cap5_situation`.
Lead speed v_k = centre displacement over [t_k, t_k+0.5] / 0.5 (0.5 s grid, the plan's own); accel a_k = diff(v)/0.5, k = 0..6 over the 4 s.
Label precedence **d cut-in > c stopped > b braking > e leaving > a steady**; remainder = `f_unlabelled` (reported, never folded):
* d: an agent ahead (gap 0..40 m) NOT in the corridor at t0 that enters it within 4 s AND moves with the path direction (an oncoming agent crossing is not a cut-in; control below);
* c: lead speed at t0 < 0.5 m/s (the file's number);
* b: min accel <= -2.0 m/s^2, or it stops within 4 s (speed over the last 0.5 s < 0.5 while it was moving) (the file's numbers);
* e: it was in the corridor at t0 and is outside it at a later step with a valid centre, OR max accel >= 1.0 m/s^2. **The 1.0 is MY choice** (the complement of (a)'s |a| < 1 bound; the file gives no number for "accelerates away"). MM to confirm;
* a: |accel| < 1.0 m/s^2 throughout (the file's number). A lead whose min accel lies in (-2, -1] is `f_unlabelled`.
Slices with n < 50 are flagged `underpowered` (CAPABILITY_CRITERIA sec. 0.6). `a_steady` also reports the fraction with tg2 >= 1.0 s (the (a) TARGET, descriptive here).
CAP-5 TTC "term" / collision / progress ratio are NOT recomputed here: the TTC term and NC are PDMS sub-scores (join by token), the progress ratio is `s_goal_route_progress_*` of the STRATEGIC block.

### STRATEGIC
S_DEC = turn-active (LEFT u RIGHT) command adherence (executed plan direction by `factor_from_kinematics`, imported by REFe's `command_adherence`), per-class recall + 3x3 confusion; S_GOAL = endpoint error, endpoint heading error, route-progress ratio (ratio of sums), side-signed lateral offset, vs the logged human future, per command class and TURN_ACTIVE. Per-token columns (`s_dec_adherent` 0/1 on turn-active tokens, `s_goal_*`) feed the bridge estimator; the per-token route-progress ratio is descriptive (tokens with logged arc >= 1 m). The PI's strategic pause was lifted 2026-11-16, so the family is reported, with no bar (REFe: authority NONE).

## Tests (`tests/test_famext.py`, `ZZFAMEXT PASS 8/8`; REFe's own `test_strategic_family.py` stays `9/9` unchanged)
* analytic controls (20): lead at fixed 20 m gap, equal speed -> headway 20, time gap 2.0, TTC capped 30, tg2 2.0; closing lead (5 m/s vs 10) -> headway 10, time gap 1.0, TTC 2.5, tg2 2.0; free road -> no lead, NaN; **one control per CAP-5 situation** (steady / braking at 3 m/s^2 / stopped / cut-in / leaving + accelerating-away) with their attributes; oncoming crossing is not a cut-in.
* deliberate regressions: plan driven into a stopped lead (headway and TTC collapse; the check "headway >= 10 m, TTC >= 3 s" passes the safe plan and reads RED on the plan-into-lead); a swerving plan loses its lead and is counted; STRATEGIC: a plan turning AGAINST the command gives S_DEC 0.0, endpoint error > 3 m, negative lateral offset, and a separated arm - base of exactly +1.0.
* mutation: each of the 12 emitting lines (`# EMIT` markers: headway, time gap, TTC, tg2, lead present, lead speed, min accel, cut-in, leaving, situation, v, a) is replaced by `pass`; every mutant makes a control RED (list in `logs/mutation_probe.py` run). The two STRATEGIC emitters (`s_dec_adherent`, `s_goal_endpoint_error_m`) are mutated to a constant that reads like a pass and the regression arm must stop being detectable.
* bootstrap wiring: self-pair arm - arm = exactly 0.0 with CI [0, 0], not separated; token-shuffled pairing widens (lo < 0 < hi); < 8 logs -> `CANNOT-RULE` with the reason; slower base arm -> separated negative headway delta.

## Byte-identity proof (no existing number changes)
`code/x2_read_famext.py` = `x2_read.py` + one additive hook (`code/x2_read_famext.diff`, 15 added lines, nothing removed): four optional `--famext-*` flags that, only when given, write `X2_FAMEXT.json` beside the verdict. Run on the real X2 inputs (A1 and A0, both inference seeds, 12,146 tokens each; navtest_inputs, scorer CSVs and counts.json pulled read-only from the pod, SELECTION synthetic because the proof is about the code, not the verdict):
`sha256(X2_VERDICT.json)` original = patched, no flags = patched WITH the famext flags = `ab69a937d1def7bbb5907629f6cc23e0ffc356997c2c6252b35b288bfc930395`; `cmp` exit 0 in both cases. `famext.py` and `famext_read.py` import nothing of `paired_families_navsim.py` and modify no file of the bridge.
Scope of the proof: the X2 verdict JSON. `paired_families_navsim.py` / `families7.py` need `refav1_arm` + torch + a pod tree and were NOT run; they are untouched (not copied, not imported), so their output cannot move, but that is an argument, not a measurement.
Stale text left on purpose: X2_VERDICT.json `families` still says "STRATEGIC reads UNAVAILABLE, n = 0" (changing it would break the byte identity). MM decides whether to correct it in `x2_read.py` itself on landing.

## What n each family has on the fixture (30 navtest tokens, 23 logs; A1 vs A0, inference seeds 0 and 1)
Pulled: 30 metric caches (6.6 MB), navtest_inputs, 4 seams, 8 score files; sha256 in `logs/fixture_input_sha256.txt`. Tokens: LEFT 5 / STRAIGHT 20 / RIGHT 5 (turn-active 10), stratified on purpose, so these counts say nothing about the navtest rates.
* distance keeping (s0, identical at s1): 30 tokens, 17 with a lead by the slice rule, 13 none (reported); human path has a lead on 15, plan on 15, 2 slice leads lost by the plan. Situations: a_steady 1, b_braking 2, c_stopped_queue 5, d_cut_in 5, e_leaving 2, f_unlabelled 2: every slice UNDERPOWERED (< 50) and the per-situation paired intervals read CANNOT-RULE (fewer than 8 logs). `all_lead_tokens` (n 15, 13 paired with human): headway 14.07 m arm / 14.01 human; paired deltas have intervals; none of this is a result.
* STRATEGIC: 30 tokens, S_DEC turn-active adherence A1 0.90 (n 10) vs A0 0.70; the intervals exist but a 10-token cell is a smoke test.
* The fixture proves the code runs on real caches end to end. It proves nothing about A1 or A0.

## Gaps and risks (be sceptical of these)
1. **Ego-frame transform is only indirectly verified.** The cache's `trajectory` does NOT reproduce the export's `human_future_poses` (it differs from the cached ego state by about 1 m and 0.1 rad at t=0, so it is not the same path or not in the same convention; I did not resolve why), so the exact reconstruction control I wanted failed and is not claimed. What holds: rear-axle = cached ego centre minus `rear_axle_to_center_dist` along heading; and 14 of 19 in-lane agents ahead move forward in that frame (random would be about half). A pod-side check that matters: compare cached agent positions at t0 with the NAVSIM scene's own agents on a few tokens before quoting any n.
2. Agents are the logged tracks (non-reactive). A plan that brakes does not change them, exactly as in PDMS. TTC means are over censored data (30 s cap); `closing` is carried.
3. Lead range and corridor are the programme's (40 m, 2.0 m); the NAVSIM nuPlan ego is 2.3 m wide, so 2.0 m half-width is generous. Not tuned.
4. `LEAVE_ACC` = 1.0 is my choice (see above). `f_unlabelled` exists because the five labels do not partition the space.
5. cut-in rule excludes agents with gap < 0 at t0 (beside the ego) by construction.
6. Pedestrians are excluded as lead candidates.
7. The stub unpickler was written against 30 caches of this devkit version; an unknown class would surface as a missing attribute (loud), not a wrong number.
8. No full-navtest read was run (needs a PI go): the 12,146-token tables are the pod-side run in HANDOFF.md.
