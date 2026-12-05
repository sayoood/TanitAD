# PREREG_VAGT_FORECAST: the agent head with history (t0, t0 − 0.5 s, t0 − 1.0 s through C1's frozen trunk), read composed with VT (H-VAGT-FCAST-1)

**MM, 2026-12-01. Frozen by sha256 (`PREREG_VAGT_FORECAST.sha256`) BEFORE any VT or VA head PDMS exists, on HC40 or navtest.**
- At freezing:
  - VDAC-TRK s0 and shuf are trained; s1 waits for the GPU. VAGT HA-s0 and HA-s1 are trained; HA-SHUF is training.
  - No VAGT or VDAC-TRK dump, calibration or read has run, so no head has a tau, a margin, a ranking or a gain.
- Named by: `AMENDMENT_D7_JOINT.md` §6.4 (SHORT → this arm) and §6 last bullet (ADOPT short of 94.55 → this arm); `PREREG_VAGT_TRK.md` §11 (FORECAST-LIMITED → "temporal input to the head … under its own card").
- Parents: `PREREG_VAGT_TRK.md` (VAGT), `AMENDMENT_D7_JOINT.md` (D7), and through D7 `PREREG_VDAC_TRK.md` (VT).
  - Where this card is silent, VAGT's text applies. For the composition, D7's text applies.

## 0. What the MM has seen (disclosure)
1. **PREREG_HIST** (register `H-HIST-ORACLE-1`, landed 9e57441f; `ART/ttcveto/hist/result/HIST_RESULTS.md`): outcome **HISTORY-WEAK**, all controls PASS.
   - Its §4 rule fixes **three** frames (t0, t0 − 0.5 s, t0 − 1.0 s). This card applies it and does not re-decide it.
2. **Oracle cells**, checker `dac_nc_ttc` (true tracked DAC + MF-T agent bits). dPDMS × 100 vs C1, T1, 12,146 tokens, paired log-cluster bootstrap `[M·T1]`.

   | variant | what | agg32 | prog |
   |---|---|---|---|
   | a0m | GT t0 agents, constant velocity from the TRUE t0 velocity | +2.349 | +2.806 |
   | h1m | GT centres, velocity from the 2-frame displacement | +2.050 | +2.537 |
   | h2m | GT centres, CTRA fit to 3 frames | +2.019 | +2.496 |
   | d0m | GT t0 agents, true future | +3.825 | +4.398 |

   - Paired: h1m − a0m = −0.299 [−0.435, −0.177] (agg32).
   - Closure ρ = (h − a0m)/(d0m − a0m) < 0 for h1m and h2m under both rankings.
   - ⇒ **Kinematic history of ≤ 1 s reaches NONE of the a0m → d0m residual.**
     - The realistic target of a history head is the **a0m level**: an observable velocity, with no knowledge of intent.
     - D7 §0's phrase *"the forecast is the dominant residual"* is true of the residual's size. It is NOT a claim that history can close it.
     - Closing it needs a context-conditioned learned forecaster (§11).
3. **Goal arithmetic** (D7 §0): +1.995 is needed. The capture of the a0m cell this requires is **0.849 under agg32** and **0.711 under prog**.
4. **The ENS family** (this session): ENS1 (equal-weight two-seed head ensemble) − C1 = −0.0187 [−0.1158, +0.0825], NULL.
   - ENS-MIN's table pre-check is −0.185 separated on EP and +0.198 separated on TTC (harness confirmation pending).
   - It shares no head and no bit with this card. It is disclosed because it is a REFe selection result seen before freezing.
5. **Frames:**
   - navtest: **12,134 / 12,146 tokens** have all three frames (`NTPREV_RESULT.md`, `NTPREV10_RESULT.md`). 12 tokens lack one history frame: 6 unreleased OpenScene keyframes.
   - VAGT's own training keys: **15,571 / 22,582 (68.95 %)** are three-frame-ready, over 237 of the 239 logs. HC40 calibration list: **2,330 / 3,482 (66.9 %)**, all 40 logs.
   - Source: `probe/pred_probe_vagtpool.py` → `.out`. Controls: 22,582 = `vagt_gate.POOL_KEYS` PASS; 3,482 / 40 PASS.
   - On trainval, a predecessor is on disk only if it is itself a fetched key frame. The gap is our download choice, not the data's.
6. **HC40 is likely in-sample for C1** (VAGT D9): C1 ship 95.917 on HC40 vs 92.555 on navtest. Every HC40 number below inherits that optimism.

## 1. Question and hypothesis
**Question:** VAGT's agent head reads ONE frame. Does the same head design, given t0 − 0.5 s and t0 − 1.0 s through the same frozen C1 trunk, plus the measured ego motion between the frames, forecast agents well enough that the composed selector VT ∘ VA-F raises C1's navtest PDMS? Is the gain attributable to the history itself?

**H-VAGT-FCAST-1:** yes `[H]`.
- A single image does not observe velocity. Three frames do.
- HIST bounds what observed velocity is worth with perfect detection: +2.05 to +2.35 under agg32, +2.50 to +2.81 under prog `[M·T1]`.
- Both bounds are above the goal's +1.995.

## 2. Admissibility (checked)
- **Images:** C1's own cameras at t0, t0 − 0.5 s and t0 − 1.0 s, through the frozen trunk. Each frame uses its own rig calibration, so `visual_ctx_t = scene_proj(backbone(img_t) + pos3d(img_t, calib_t))`.
- **Measured ego motion:** the ego pose of each history frame relative to t0, (dx, dy, dyaw), from the logged ego poses (navtest: the OpenScene scene's ego history; HC40 and train: the DB `ego_pose`, or the pickle `ego2global`).
  - This is "measured ego motion and its history" (PI ruling 2026-10-17, `D-PI-YAWRATE-1`). It is not a steering or action signal, not a goal, and not a route.
- **Label-source check** (CLAUDE.md, vision-only rule): the agent labels are agent boxes, velocities and futures in the t0 ego frame, built from the agents' own poses. No label is a function of the ego's PAST poses. ⇒ no leak.
- **Situation classifier:** never read. **Goal path:** none. **HD map at inference:** none, because the checker is MF-T (VAGT §2, D1).
- **The planner is unchanged:** C1's weights, logits and proposals stay bit-identical (CTRL-PLAN, inherited).

## 3. Heads (each its own training run and its own launch-gate token)
| head | profile | (`--vagt-hist-frames`, `--vagt-hist-mode`, `--vagt-seed`) | role |
|---|---|---|---|
| **HF-s0** | `refe_vagt_hf8` | (3, `true`, 0) | primary |
| HF-s1 | `refe_vagt_hf8_s1` | (3, `true`, 1) | replicate: the head's training variance (H-ESTIM-SEED-1) |
| HF-REP | `refe_vagt_hf8_rep` | (3, `repeat`, 0) | **attribution:** the identical architecture, keys, ego-motion input and recipe, but both history slots carry **t0's** images. It differs from HF-s0 in one lever: the history CONTENT. |

**Architecture** (smallest change from VAGT's agent head, `ART/vagt/build/agent_head.py`):
- the keys of the head's cross-attention are the concatenation over the three frames of `visual_ctx_t + e_time[t] + W_ego · (dx, dy, dyaw)_t`;
- `e_time` is a learned [3, 256] table; `W_ego` is Linear(3 → 256);
- queries, depth, width, heads, outputs, loss and BEV range are all **unchanged** (VAGT §4);
- added parameters: 768 + 1,024 = 1,792 (ESTIMATED by arithmetic; G-DVB measures the built count).

**Recipe:** VAGT §4 unchanged (batch 8, accum 1, epochs 2, max updates 5,000, lr 2e-4, warmup 50, AdamW (0.9, 0.999), wd 0.01, `w_*` as VAGT, fut-steps 8, `obs` future), with this one data change:
- **Training keys:** the 15,571 three-frame-ready keys of VAGT's pool (§0 item 5), written to `HF_POOL_KEYS.txt` with its sha256 before the first token is minted. HF-s0, HF-s1 and HF-REP all use the same list.
- At 2 epochs × 1,947 steps, the epoch cap binds at about 3,894 updates, below 5,000 (ESTIMATED; the gate prints the built schedule).
  - So HF trains on fewer keys and fewer updates than HA-s0. HF-REP has the same schedule, which is why the attribution compares HF-s0 with HF-REP, not with HA-s0.

## 4. Selection arms (CPU; every checker is MF-T; the pick rule is VAGT §3's)
| arm | agents | read |
|---|---|---|
| **VA-F** | HF-s0 at tau\*_F0 | HC40 + navtest (composed) |
| VA-F-r | HF-s1 at tau\*_F1 | HC40 + navtest (composed) |
| VA-F-REP | HF-REP at its own tau\*_FR | HC40 + navtest (composed) |
| VA-F-SHIST | HF-s0 at tau\*_F0, with its history frames and ego poses taken from ANOTHER token: a fixed Sattolo derangement of the ready tokens, seed 20261201 | HC40 only (CTRL-HIST-SHUF) |
| VA-TRK3 | HA-s0's detections on each of the three frames, aligned to t0 by the measured ego motion, Hungarian on BEV centres (2 m gate), velocity from a least-squares line through the matched centres, CV forecast; HA-s0's tau\*_0 | HC40 only: training-free explicit tracking, an attribution arm for §11 |

**Missing history (pre-registered once, for every population and both offsets):**
- On a token that lacks either history frame, the agent bits are the parent single-frame head's: HA-s0 at tau\*_0 (the VA arm of VAGT).
- n is reported per population: navtest 12; HC40 1,152; training keys excluded, not substituted.
- A repeated or substituted frame is never fed to HF, because HF's slots carry fixed time offsets.

**Composed arms (D7 §1 rule, unchanged):**
- **J_F** = VT (HT-s0, m\*_0) ∘ VA-F, with the ranking R\*_JF;
- J_F-r = VT-r (HT-s1, m\*_1) ∘ VA-F-r;
- J_F-REP = VT (HT-s0, m\*_0) ∘ VA-F-REP.
- No survivor ⇒ C1's pick.

## 5. Calibration on HC40 (navtest is never read for it)
- **tau\*_F0, tau\*_F1, tau\*_FR:** VAGT §6's tau rule, unchanged (grid, target `e_miss_vis ≤ 0.25`, false-alarm cap `0.20 + e_fa_floor`, one tau for all classes, CAL-NULL steps).
  - It is computed on the **2,330 three-frame-ready HC40 tokens**, the population where HF acts.
  - `vis` and `e_fa_floor` are VAGT's definitions, restricted to those tokens.
- **R\*_JF:** D7 §2's guard (R_A = agg32 vs R_G = prog, conditions g1–g3) with VA replaced by VA-F.
  - Run on all 3,482 HC40 tokens, with the missing-history rule on the other 1,152, BEFORE any J_F navtest PDMS exists.
- Every HC40 number, τ and R\*_JF goes to `CALIB_F.json`. Its sha256 is registered before navtest bits are joined to `tr`.
- **Reported on HC40** (not deciding, except through §11):
  - VA-F, VA-F-r, VA-F-REP, VA-F-SHIST, VA-TRK3, VA (HA-s0), A0-HC40 and VA-GT0 gains under R\*_JF, on the 2,330 ready tokens;
  - the forecast quality of every head: ADE and FDE of the 8-step future, plus the velocity error on matched true positives (VAGT §6's definitions);
  - recall and precision at 2 m by class, bearing and range;
  - C1's HC40 ship PDMS beside every gain.

## 6. Gates and controls (each can FAIL; a FAIL = INVALID; fix and re-run that step, no bar moves)
- **Launch gate (G-DVB) for each new flag:**
  - `--vagt-hist-frames` is REQUIRED, with no default. 0 = the parent single-frame head; 3 = this card.
  - `--vagt-hist-mode` ∈ {`true`, `repeat`} is REQUIRED.
  - `--vagt-hist-ego` ∈ {0, 1} is REQUIRED. 1 in every arm of this card.
  - `--vagt-hist-keys` + `--vagt-hist-keys-sha256` (the `HF_POOL_KEYS.txt` pin) are REQUIRED.
  - Each flag gets a G-DVB entry (argv lever == built value) and a deliberate-regression arm that makes the gate FAIL. A flag without one is refused by the gate itself.
- **G-LIVE:** a real-data smoke in which `e_time`, `W_ego` and every original head parameter receive a finite, non-zero gradient. The trunk receives none (control: exactly 0.0).
- **ZG (post-train):**
  - every head parameter, `e_time` and `W_ego` included, carries Adam state with non-zero `exp_avg`;
  - no trunk parameter is in the optimiser;
  - regression arm: a checkpoint with `W_ego`'s state removed must FAIL.
- **CTRL-FRAME:**
  - every history slot's image is the planned (log, token, camera), from `tokens_prev.json` / `tokens_prev10.json` (navtest) or the predecessor maps (train, HC40);
  - its timestamp lies within 60 ms of t0 − 0.5 s or t0 − 1.0 s;
  - its ego pose is from the same frame;
  - deliberate regression: slots swapped (−0.5 ↔ −1.0) must FAIL the check.
- **CTRL-REP-ID:** in `repeat` mode, both history slots' tensors equal the t0 tensor bit for bit, and the ego poses equal the true ones.
- **CTRL-HIST-SHUF** (must-lose): VA-F-SHIST's HC40 gain under R\*_JF must be < 0.5 × VA-F's, and its HC40 velocity error must be higher than VA-F's. Otherwise HF is not reading its own history (INVALID).
- **Inherited unchanged** (VAGT §5, D7 §5): CTRL-PLAN, CTRL-DET (now on all three slots), CTRL-ID, CTRL-NOMAP, CTRL-MONO (ii) for each HF head, the D7 reader's CTRL-J-ORACLE / CTRL-J-REG / CTRL-J-C1.
- **CTRL-T:** J_F's picks become seam rows scored by the pinned harness. The CSV must equal the table at J_F's picks to 1e-6 on every token. Until then J_F is PROVISIONAL.

## 7. Navtest read (12,146 tokens, 136 logs, T1, PDMS × 100 by table lookup on `tr`, then CTRL-T)
**Estimator:** paired log-cluster bootstrap vs C1's pick (`p5c_read.Boot`), 10,000 draws, seed 20260927, 95 % percentile.
- Answers: another draw of LOGS, by the bootstrap; another training run, by J_F-r; another inference run: zero (CTRL-DET).

| id | bar |
|---|---|
| **P1** | J_F PDMS CI-lo > 0 |
| **P2** | J_F PDMS point ≥ **0.2316** (the selection-lever bar, unchanged) |
| **G** | J_F's NC, DAC, TTC, EP and C: none separated worse. Strict on all five. |
| **R** | J_F-r meets P1, and G holds for J_F-r |
| **H** (attribution) | paired J_F − J_F-REP: CI-lo > 0 |

**Reported, not deciding:**
- the goal status, 92.5548 + J_F vs 94.55;
- capture J_F / a0m cell (+2.349 agg32, +2.806 prog, under R\*_JF) and J_F / d0m cell;
- paired J_F − J (D7's arm) when J exists;
- switched tokens split into recoveries and false moves;
- the 12 missing-history tokens as a subset;
- every separated-worse row of every arm.

## 8. Four families (binding)
- LONGITUDINAL, LATERAL, TACTICAL and STRATEGIC (in full; unpaused since 2026-11-16) on J_F's and J_F-r's seams, SMOKE=50 first. VAGT §10's role mapping applies.
- Each family has its own CI on the same windows, never pooled. All four are required before ADOPT; the family guard binds on J_F.
- A family that cannot be computed is reported with its reason and n.

## 9. Read condition (decided now)
- **This card is read if and only if neither VDAC-TRK nor VAGT ends INVALID or CAL-NULL.** It is read REGARDLESS of D7's outcome, for the same reason D7 gives in its §3.
  - HIST shows that the residual reachable by observed velocity exists under every outcome.
  - D7 ADOPT does not make it redundant: §10's preference rule decides between J and J_F.
- **Training needs a PI GPU go** for three heads on the dev box. The 2026-11-29 go covers VAGT s0, s1 and shuf only.
  - It is requested with this card. Until it is given, the card is PENDING-GO: a named blocker, not an outcome.
- No download is needed. A full-pool variant (100 % of keys) needs the trainval predecessor re-stream (≤ 99,912 frames, about 680 GB). That is a separate PI go, and it is §11's named next arm, not part of this read.

## 10. Outcomes (in precedence order; each names its next arm)
1. **INVALID:** a §6 control fails. Fix it and re-run. No bar moves.
2. **BLOCKED:** a parent card is INVALID or CAL-NULL (§9). Next: that card's fix.
3. **CAL-NULL-F:** HF-s0 has no tau\*_F0 under the tau rule. Next: §11 read on HC40.
4. **ADVERSE:** J_F's CI-hi < 0, or G fails.
   - DAC alone ⇒ VT is the limiter: VDAC-TRK's named next arm.
   - NC, TTC, EP or C ⇒ the agent head is the limiter: §11.
5. **SHORT:** P1 and G hold, P2 fails. Next: §11.
6. **SINGLE-SEED:** P1, P2 and G hold, R fails. Next: HF-s2, read by these bars unchanged.
7. **ADOPT-CANDIDATE:** P1, P2, G and R hold, and CTRL-T or the families are PENDING.
8. **ADOPT:** the same, plus CTRL-T PASS and all four families present, with none separated worse on a binding component.
   - **Preference:** J_F replaces J (D7) only if paired J_F − J has CI-lo > 0. Otherwise the better adopted arm is kept, and J_F is reported.
   - Deploying is the PI's call.
- **Attribution label, on every outcome where P1 holds:**
  - **HISTORY-ATTRIBUTED** iff H holds;
  - otherwise **"NOT ATTRIBUTED TO HISTORY"**: the gain is the retrained head's, not the history's. It is stated in the verdict, and an ADOPT under this label is reported as such.
- **Every outcome reports** the goal status and the capture of §7.

## 11. Next-arm rule (HC40, under R\*_JF; committed now; HC40 is likely in-sample, D9)
- **HISTORY-UNUSED:** VA-F − VA-F-REP on HC40 (paired, ready tokens) has a CI containing 0, or worse.
  - If VA-TRK3's HC40 gain > VA-F's: next is explicit tracking (VA-TRK3) under its own card. Training-free; navtest read once.
  - Otherwise: next is the full-pool data (the trainval predecessor re-stream, a PI go), then a LoRA trunk copy.
- **KINEMATIC-LEVEL:** VA-F ≥ A0-HC40 (points). The head forecasts at the level of perfect perception with the true velocity.
  - The remaining residual is a0 → d0, which HIST shows history cannot reach.
  - **Next: a context-conditioned learned forecaster** (interaction- and scene-aware, map-free, vision-only), with its own card, trained on the same keys. Its oracle target is the d0m cell.
- **BELOW-KINEMATIC:** VA-F-REP < VA-F < A0-HC40. History helps, but perception or velocity noise limits it.
  - Next: the full-pool data (the PI go above), then the LoRA trunk copy.

⛔ Every outcome is reported as written. No bar, tau, ranking, token list or frame rule moves after a number is seen.

## 12. K ledger
- Navtest table reads: J_F, J_F-r and J_F-REP, so **K + 3**.
- VA-F-SHIST and VA-TRK3 are HC40-only and add none.
- The non-chosen ranking is never read on navtest.

## 13. Build items (before any training; each with tests and a deliberate-regression check)
- **B-F1 history loader:** the predecessor maps (navtest `tokens_prev*.json`; train/HC40 by the `pred_probe10.py` rules), frames from `F:/vagt_run/forecast_frames/navtest_prev*/` and the POOL50 store, ego poses (CTRL-FRAME), and `repeat` mode (CTRL-REP-ID).
- **B-F2 head:** `agent_head.py` plus `e_time` and `W_ego` behind `--vagt-hist-frames`. With `--vagt-hist-frames 0`, it must be the parent head bit for bit (a test).
- **B-F3 launch gate:** the four flags, their G-DVB entries and regression arms, and the three profiles.
  - Landed only after the running VDAC-TRK and VAGT arms have finished, because a closure change voids bound records.
- **B-F4 dump:** the VAGT dump extended to three slots, VA-F-SHIST's derangement, VA-TRK3's association, and the missing-history fallback.
- **B-F5:** the D7 reader B-J1, reused unchanged on J_F's bits.
- **Smoke:** one real step measures s/step with three slots. The GPU request is sized from that (VAGT D10), not from an estimate.

## 14. Compute and blockers
- **GPU:** three head trainings plus HC40 and navtest dumps on the dev box. Each head costs about three times the trunk forward of HA (ESTIMATED; measured by the smoke).
  - Caching the frozen trunk's `visual_ctx` per frame is admissible, because it is deterministic. Whether it fits on disk is measured, not assumed.
- **Blockers:**
  - the PI GPU go (requested with this card);
  - the parents' calibration outputs (VT's m\*_0 and m\*_1; the VAGT dump format);
  - the GPU queue: VAGT shuf, VDAC s1, ENS1r and the VAGT/VDAC dumps run first.

## 15. Registration
`Project Steering/GOALS_AND_CLAIMS.md` row **H-VAGT-FCAST-1 (CARD FROZEN)** goes in the same commit as this card, citing this card's sha256, PREREG_HIST's rule, D7 §6.4 and VAGT §11.
