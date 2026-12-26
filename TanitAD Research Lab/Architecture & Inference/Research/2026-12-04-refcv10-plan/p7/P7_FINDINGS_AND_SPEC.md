# refcv10 P7: the light reaches the longitudinal decision. Findings and build spec (2026-12-05)

The Sonnet agent produced the counts and the spec. The harness refused the agent's .md writes, so the MM transcribed its hand-back here. The MM re-read headline 1 at source (`refcv6_tactical.py:144-152`, `refc_v3.py:1553-1574`, `refcv6_tactical.py:777-782`). Every other line is the agent's, MEASURED at mirror tip `ee797111` unless marked. Count scripts and JSON are in this folder.

## Findings

1. **The input edge P7(a) is refused by the repo's own encoding of the PI's 2026-08-03 ruling.**
   - `SITUATION_OUTPUT_TOKENS` holds `tac_SIT`, `YIELD` and every `TRAFFIC_LIGHT*` goal token (`refcv6_tactical.py:150-152`). Its docstring: "They may NEVER be INPUTS to a goal node or to selection".
   - `refc_v3.py:1563-1574` extends this to the refcv6 behaviour gate.
   - The lon posterior feeds the planner (`planner_feeds`: `lon_logprob`, `refcv6_tactical.py:779`).
   - ⇒ A TL-logit -> lon edge is a PI decision, not a build item.
2. **Where the TL logit comes from.**
   - The TL_RED / YELLOW / GREEN goal queries (17 / 18 / 19) run in the same v6 decoder pass as `lon_logits` (`refcv6_tactical.py:659-663`).
   - The keys and values are agent slots and BEV tokens only. FiLM conditioning comes from nav, the speed ceiling, v0 and a0.
   - `RefCV3Model` has no sitclf module. The guard still names TL tokens as "siblings" of the situation field.
3. **refcv10 is A1X-C** (registry §21) on `refc_v3_train.py --tac-decoder-v6`. It has the lon head and the TL goal outputs.
4. **On the NAVSIM line the TL goal heads are untrained.**
   - The nt label build passes `rec=None` (`nt_labels.py:11-16`).
   - On Thor, `v9_labels_nt_train.npz` has 0 rows with a TL weight bit, 0 `red_propagated`, 0 `vlm_has_cot`.
   - OpenScene keeps `(lane_connector_id, is_red)` per frame, with `is_red = status.value == 2`. There is no yellow state.
   - A reader exists for the capscorecard (`cap_label.py:166`, `cap_geom._light_slice` `:241-262`), but the train build never calls it.
   - Red on the ego route: navtest 1,574 of 12,146 tokens; navtrain sample 335 of 2,089 (`p7_navsim_lights.json`).
5. **NAVSIM standstill labels** (6,449 rows): ACCEL 4,700, HOLD 19.
6. **Scoring.**
   - NAVSIM v1.1 PDMS has no traffic-light term (`NAVSIM_PROTOCOL.md:80-107`), so PDMS cannot show P7.
   - EPDMS TLC (NAVSIM v2) can.
   - No TLC is banked for A1 / A1X-C (UNVERIFIED).
   - CAP-6 red-violation (INHERITED): A1 12.01 % vs human 11.05 %, paired +0.95 pp [-0.12, 2.15].
7. **PhysicalAI train labels** (909,651 rows, `p7_counts.json`, `p7_counts2.json`).
   - Standstill: 56,745 rows, of which 23,756 are unlabelled.
   - Red-propagated standstill: 14,950 rows in 196 clips. Labelled HOLD 4,560 (46 %), ACCEL 4,222 (43 %), CREEP 922; 5,099 unlabelled.
   - Red ACCEL rows have a median departure start of 3.9 s, because red propagation ends 3 s before the stop ends (`build_v9_labels.py:456`).
   - ⇒ **Light state alone cannot flip the argmax at red under today's label semantics.**
   - Rule (c) candidates (standstill, unlabelled, h_obs >= 3 s, future always <= 0.5 m/s): 10,566 rows, 3,437 of them red-propagated. Rule (b) adds no rows beyond (c).
8. **Bar power on eval139** (`p7_counts_eval139.json`): standstill HOLD comes from 5 clips and ACCEL from 13; red standstill from 3 and 1. A T0 AUROC bar there is UNDERPOWERED.

## Build spec (the agent's proposal; nothing built)

**Labels first, no PI decision needed beyond the label semantics (D2).**
- PhysicalAI: a rule-(c) patch pass emits a censored HOLD (`lon_allowed = {HOLD}`) on the 3,437 red-propagated candidates. Optional rule (b) is a red-HOLD oversample weight.
- NAVSIM: a new `scripts/build_r10_light_labels.py` wraps `_light_slice` to give TL_RED (y, w) per token from the token table, bound by md5.
  - Flags: `--r10-light-labels` and `--r10-light-labels-md5`.
  - The trainer overrides bit 17 of `v9_goal_y` / `v9_goal_w` (`refc_v3_train.py:5037-5039`), RED only.
  - A G-LIVE check: TL_RED n_pos > 0.

**Only if the PI admits the input edge (D1).**
- In `TacticalBehaviourDecoder.forward`: `lon_logits += lon_light(goal_logits[:, tl_idx].detach())`, where `lon_light` is a bias-free, zero-init `Linear(k, 8)` built in a forked RNG.
- `TacticalDecoderConfig.lon_light` takes off | red | red_yellow. The trainer flag `--tac-lon-light-cond` defaults to off and must be named in the arm's argv.
- Refusals: the flag needs `--tac-decoder-v6` and `--w-tac-v6 > 0`; `red_yellow` is refused on NAVSIM.
- `provenance_roles` gains `lon_inputs`, and the guard exception is named and PI-signed.
- G-DVB: `register("tac_lon_light_cond", "built", check)`. Add the new parameter to `check_untrained_params`.
- Tests (`test_p7_lon_light.py`):
  - the gradient on `lon_light.weight` is non-zero when on, and exactly 0.0 when the TL logit is 0;
  - off ⇒ no new key in the state dict, and `lon_logits` bit-identical;
  - detach ⇒ the lon CE gradient on the goal head is bit-identical on vs off;
  - mutations that must go RED: remove `.detach()`, and delete the emission line;
  - reachability: argv -> namespace -> cfg -> decoder;
  - analytic: forcing the TL logit from -8 to +8 moves lon by exactly W x 16.

**Sealed-bar proposal** (to seal in a prereg before data):
- red-standstill P(argmax ACCEL) <= 20 % (E3 76.9 %);
- standstill HOLD-vs-ACCEL AUROC >= 0.80 with a clip-cluster CI above 0.5, paired against E3;
- T1 stop-at-red and EPDMS TLC / CAP-6 paired delta <= 0;
- the four metric families with none separated worse, PDMS no-regression, and a replicate arm (`H-ESTIM-SEED-1`).

## Open PI decisions

* **D1.** May a detached TL goal logit, or a separate light-state head, feed the lon decision, given `SITUATION_OUTPUT_TOKENS`?
* **D2.** At red standstill, keep "ACCEL = departs within the look-ahead", or relabel red-propagated standstill as HOLD-now?
* **D3.** Censored (c) labels for the 7,129 non-red candidates too, or red-propagated only?
* **D4.** Accept an underpowered eval139 T0 read plus T1 / EPDMS, or fund a larger read (a T1 rollout of the 779 light clips, or an EPDMS read of A1X-C)?
* **D5.** Which line first? The agent leans PhysicalAI, the only line where the TL goal is trained.

Deleted by the agent: its tip copies in `p7_work/src` (19 MB, `p7_work/DELETIONS.log`). `p7_navsim_lights.py` needs the capscorecard fixtures re-exported to re-run.
