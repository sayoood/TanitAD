# R10-RL pilot: proposals for the open literals

Scan of mirror commit `7381b380` (read with `git -C C:/Users/Admin/tanitad-push show`), Thor inputs read-only over ssh on 2026-12-15. Facts and proposals only; nothing sealed, no repo file edited. Class tags: MEASURED (command or file:line given), ESTIMATED, UNVERIFIED. Paths are repo-relative; "card dir" = `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10rl-design/`. No token id, log name or clip UUID appears here.

## 1. The dose, as numbers

**Facts (MEASURED).**
* `read.json` (card dir `results/stage0/`) has `"chosen_dose": 0` and `both_pass_doses: [0, 1, 2]`. R1 shares: 0.485 / 0.583 / 0.718; R2 at seed 0: +3.98 / +6.08 / +7.64 points.
* `r10rl_probe_read.py:165-166`: `chosen_dose = both[0]`, an index into the probe's dose list. The Thor script ran `--doses D1,D2,D3` (`thor/thor_r10rl_stage0.sh:131`). `r10rl_probe.py:437` builds that list as `[d for d in V.DOSES if d.name in ...]`, so it keeps the order of `V.DOSES`. `ddv2_refcv10.py:96`: `DOSES = (Dose("D1", 0.0625, 0.025), Dose("D2", 0.125, 0.05), Dose("D3", 0.25, 0.10))`.
* So index 0 = **D1**. This closes the "UNVERIFIED mapping" in PILOT_READINESS sec. 2. The pilot dose is the smallest one, as the card's rule demands.
* The offset is a constant additive scalar pair per sample and step, in the normalised state: `offsets_from_std` (`ddv2_refcv10.py:359`) is `z * sigma / control_norm`. `Dose.plan_shift_4s` (`:90`) gives sigma * 16 / 2 for the 4 s shift.

**Proposed value.** Write the numbers, not "dose 0": **sigma_lon = 0.0625 m/s^2, sigma_lat = 0.025 m/s^2**, i.e. D1. Drawn independently at each of the 2 chain steps (`[10, 0]` ladder). Shift on the plan at 4 s alone: 0.5 m along, 0.2 m across (design sec. 5.2, arithmetic of `plan_shift_4s`). Flag argv as `--r10-rl-dose D1` plus the two sigmas stamped in G-DVB, so the name cannot drift from the numbers.

**Why.** D1 is the smallest dose passing R1 (>= 30 %) and R2 (>= +2.0 at both seeds). One caution, not a blocker: D1's R1 is 0.485 with veto included but only 0.293 for positives alone (`positives_only.share_groups_nonzero`), just below the 30 % line. The dose check in draft sec. 4 (reward must rise +1.0) is what guards that.

## 2. Epoch length

**Facts (MEASURED on Thor).**
* `jq` over `/home/nvidia/r8ns/nt/MANIFEST_A1.jsonl`: 99,400 rows; rows in the 108 RL-HOLD logs = **8,358**; rows outside = **91,042** in **1,046** logs (largest log 1,080 clips). `POOL_REPORT.json` agrees: `n_eligible 91042`, `n_eligible_logs 1046`, `n_in_hold_logs 8358`, `n_in_sample_logs 0`. `RL_HOLD_LOGS.txt` has 108 lines; its sha256 file reads `41cab8e4...c31b1d` and matches the card.
* Note `cache_index.json` has 103,288 entries and 8,370 tokens in hold logs. It is a wider index (sample and extra tokens), not the pool. The manifest is the universe (INPUTS_REPORT).

**Derivation** (design sec. 8: 16 clips per micro-step, 4 micro-steps per update = 64 clips):
| item | value |
|---|---|
| clips in the pass | 91,042 |
| micro-steps, full batches | floor(91,042 / 16) = **5,690** (2 clips left) |
| updates, full | floor(5,690 / 4) = **1,422** (2 micro-steps = 34 clips left) |
| clips used | 1,422 x 64 = 91,008 (0.037 % dropped) |
| design's figures | 90,800 / 5,675 / 1,419; the hold made the pool 242 clips larger than assumed |

**Proposed.** One epoch = **1,422 updates** = 5,690 micro-steps, tail of 34 clips dropped (declared, drop-last). Cosine spans 1,422 updates; 100 warm-up updates (= 400 micro-steps). In-run probes after updates **284 / 569 / 853 / 1,138 / 1,422** (20/40/60/80/100 %, rounded to nearest). Dose-check tenths: updates 1-142 versus 1,281-1,422. Wall: 5,690 x 6 s = 9.5 h (5 s: 7.9 h; 8 s: 12.6 h; 8.5 s: 13.4 h), all ESTIMATED from the design's cost table (no smoke exists).

## 3. The 1,000 in-run probe tokens

**Facts (MEASURED on Thor, one shell command chain, 20 s).** The 8,358 hold clips fall in 108 logs: min 3, p25 23, median 45, p75 92, max 670 clips per log. Sum over logs of min(count, c): c = 10 gives **1,043**; c = 50 gives **3,968**; c = 70: 4,893; 72: 4,970; 74: 5,042; 80: 5,252.

**Defect found in the card:** draft sec. 5 says RL-HOLD is "5,000 tokens, at most 50 per log". With a cap of 50 the hold has only **3,968** tokens, so that line cannot be met. A cap of 74 or more gives >= 5,000. The MM must choose: cap 74, or "up to 3,968 tokens". This affects the offline read, not the in-run probe.

**Proposed rule (deterministic, no RNG).**
1. For each of the 108 hold logs, order its tokens by `sha256(token utf-8)` hex, ascending (the same key as `order_key`, `r10rl_inputs.py:161`).
2. Take the first **10** per log. Total 1,043 (logs with fewer than 10 give all).
3. Order the 1,043 by their sha256 hex, ascending, and keep the first **1,000**. The 43 dropped have the largest hashes.
4. The probe list is these 1,000 tokens, read in sha order.

Why: it needs no seed and a cap keeps one 670-clip log from dominating. It is nested: per-log first-c-by-hash lists grow with c, so the 1,000 are a subset of any later cap-c offline set built the same way, and the in-run and offline reads share tokens. It is disjoint from the pool lists (MEASURED: `grep -F -c` of the 1,000 against `POOL_TOKENS_20000.json` = 0).

**Result (MEASURED, same Thor session, locale-independent: rerun under `LC_ALL=C` matched byte for byte).**
| item | value |
|---|---|
| tokens | 1,000 |
| logs covered | 108 of 108 |
| logs with 10 / 9 / 8 / 7 / 6 / 5 / 3 / 2 / 1 tokens | 86 / 6 / 4 / 4 / 1 / 2 / 1 / 3 / 1 |
| sha256 of the token list, newline-joined, in hash order, trailing newline | `770bc3d015f8bbe110ac0ae5cb697de0dfc2254db158f18021f97fc73b796ad4` |
| sha256 of the same tokens sorted lexicographically (the probe's own "sorted-token" convention) | `6f0f0a771ecfc060548d1a98365debba302308daded2de72c46a277f792e7df8` |
| sha256 of the 1,000 hash values (hash order) | `1a4e48053d62edc59444971fdc4872897a199ff30e7ea0c7b7db0c804a58c8e6` |
| last hash admitted (first 8 hex) | `8db22e2d` |

The MM should seal one of the two token-list sha256 values (pick the convention the in-run reader uses; the stage-0 card sealed the sorted form for the sample, `9dd68698...`). The token list itself is not in the repo or this file: I deleted my scratch copy on Thor. It is a pure function of `MANIFEST_A1.jsonl` + `RL_HOLD_LOGS.txt`, so WP-C should ship a 10-line builder and a test that reproduces the sha256 values above.

## 4. The "step" unit and the pace rule

**Facts.**
* The cost table is per **micro-step of 16 clips** (design sec. 8: "Per micro-step of 16 clips ... total about 6 (5 to 8)" s, ESTIMATED). The draft's cap is "8.5 s per 16-clip step" (sec. 4, sec. 10). The refcv7 script's `step` is an **update** (`ddv2_rl_refcv7.py:753`, one `rl_step` over a list of micro-batches), which is the source of the ambiguity.
* If a "step" were an update, 8.5 s would be impossible: an update is 4 micro-steps, about 24 s expected (ESTIMATED).

**Proposed.** Define two units and use only the first for the pace rule:
* **micro-step** = one 16-clip roll-out, label, gradient pass. Pace = wall seconds per micro-step, **excluding** the in-run probe, checkpoint writes and any GPU-lock wait.
* **update** = 4 micro-steps (64 clips). K1-K3 (sec. 5) and probes are counted in updates.

Pace stop: median over micro-steps **200 to 1,200** (1,001 micro-steps, **updates 50 to 300**) above **8.5 s** halts. Wall time: at the 6 s estimate the window ends after about 1.7 h; at the 8.5 s cap, 2.4 h. The 20 % probe (update 284, micro-step 1,136) falls inside the window; it must be excluded from timing, as stated. The cap in full: 5,690 x 8.5 s = **13.4 h**, which is the number the PI approves. If the PI meant updates (steps 200 to 1,200 = micro-steps 800 to 4,800, 14 % to 84 % of the epoch), the cap would be 34 s per update. I recommend the micro-step reading because the cost table, the 8.5 s and the "16-clip" wording all match it.

## 5. K1-K3

**Facts (MEASURED, `stack/tanitad/rl/ddv2_refcv7.py:601-632`).**
* `halt_check(history, gn_median, oob_median, pdn, window=20)`. A threshold of 0 disables its rule. K1 = **median over the last `window` updates** of `grad_norm` > literal. K2 = median of `x0_out_of_box_frac_final_a_lon`. K3 = the **current** `param_delta_norm` (L2 distance to the start) > literal, no window. K1/K2 are silent until `window` updates exist. History unit = one update (`ddv2_rl_refcv7.py:761-775`). `grad_norm` is the **pre-clip** norm (`ddv2_il.py:332`).
* The CLI defaults are 0.0 = off (`ddv2_rl_refcv7.py:1449-1452`; window 20). A pilot argv that omits them runs with the stops off.
* Three gaps in the draft rule, all MEASURED by reading:
  1. **K2's statistic does not exist for the pilot.** `x0_out_of_box_frac_*` is computed in `ddv2_rl_refcv7.py:483-484` on refcv7's `x0`. `ddv2_refcv10.py` has no such field; the nearest is `ChainRecord.u_final` (`:~380`), the normalised final state.
  2. **K3 cannot be set from a zero-learning-rate smoke.** At lr 0 the distance to the start is exactly 0.0, so "3 x its maximum" = 0 = rule off.
  3. **Zero-lr smoke gradients carry no KL term** (policy equals base, KL gradient exactly 0). That is fine for K1's noise floor, but real training adds KL.

**Proposals.**
* **Window:** keep **20 updates** (= 80 micro-steps = 1,280 clips), as in `halt_check`. Rationale: the code and its tests (`test_ddv2_refcv7.py:771-791`) use it.
* **K1 (median/maximum):** literal = **3 x the per-update maximum** of pre-clip `grad_norm` over the 40-update smoke, tested against the **windowed median** (the halt_check form). Rejected alternative: 3 x the maximum of the rolling medians. Reason: it is the tighter of the two, and with only 40 samples at lr 0 (21 rolling windows) it would false-halt a healthy run on the first KL growth. These stops catch divergence, not drift.
* **K2:** needs the statistic written first (share of chains whose final normalised `a_lon` state exceeds 1 in magnitude, the same box as the sampler's clip range). Literal = 3 x the smoke maximum **but never below a floor of 0.02** (proposal, ESTIMATED, needs the MM): if the base policy reads exactly 0.0, "3 x 0" would turn the rule off silently, which is the exact defect class the repo's launch gate exists to refuse.
* **K3:** the zero-lr smoke gives 0. Two options: (A, recommended) set K3 analytically from the random-walk scale of AdamW: sqrt(P) x lr x sqrt(n). With P about 3.4e6 trainable (ESTIMATED, design sec. 3), average lr about 2.5e-5 over the 1,422 updates, this is about 1.8 (ESTIMATED), so K3 = about 5 (3 x). The coherent-drift upper bound is about 66, so this is an ESTIMATED order of magnitude, not a measurement. (B) a second 40-update smoke at the real lr 5e-5 (flat, KL on) giving a measured d_40; extrapolating that to 1,422 updates by sqrt(n) multiplies it by 6.0 (a 35x extrapolation, outside the repo's own 2x rule). Recommend A and a G-DVB rule that K3 > 0.
* **Smoke.** 40 updates at lr 0 = 160 micro-steps = 2,560 clips on the exact launch tree, about 16 min at 6 s plus build (ESTIMATED). The gate needs it as a real-chain trial with the real labeller. It also serves as a G-LIVE reading for G-DVB, which must require all three halt flags > 0 in the argv (PILOT_READINESS sec. 2).

## 6. KL form and reduction (conditional on the PI's departure ruling)

**Facts.**
* The refcv7 KL (`ddv2_refcv7.py:564`, `step_kl_to_reference`) is the KL of DDv2's surrogate DDIM density, ~ sum (mu_theta - mu_ref)^2 / (2 lik^2) over the full state. It is not usable here: the pilot's policy density is the exact 2-D Gaussian on the **slot-mean** of the sample minus the mean (`gaussian2d_logprob` `ddv2_refcv10.py:423`, `slot_mean_residual` `:416`, `chain_logprob` `:428`).
* Both policies share sigma (the dose), so the exact KL is closed-form.

**Proposal (conditional).** Per candidate c and chain step k, with m-bar = slot-mean over the S knots of the policy mean, measured in m/s^2:

KL_{c,k} = 0.5 x [ ((m_theta,lon - m_ref,lon) / 0.0625)^2 + ((m_theta,lat - m_ref,lat) / 0.025)^2 ]

(control_norm cancels). The chain KL is the sum over the 2 steps (steps are conditionally independent given the shared input state `x_in_k`, taken from the **reference** chain). Reduce as the **uniform mean over all 149 candidates**, then mean over the 16 clips of the micro-batch; loss term = **0.04 x** that. Reference mean = the frozen `gen` copy at A1X-C, no gradient. This anchors exactly the object the RL gradient moves (the slot-mean enters the likelihood the same way), so control 7 (KL at step 0 < 1e-6) is an identity, not a tolerance. Known limit, to be named: modes of the mean orthogonal to its slot-mean carry no KL and no RL gradient either; the 149-candidate position and the frozen `rank` copy are the guard there. Scale: a mean shift of one sigma (0.0625 m/s^2 along) costs 0.5 nats per axis.

## 7. G-MAP-OVERFIT / G-BOX-OVERFIT

**Facts (MEASURED, `stack/scripts/launch_gate.py`).**
* The base `_R8` profile requires both: `required_checks=BASE_CHECKS + ("G-SUITE-PINNED", "G-MAP-OVERFIT", "G-BOX-OVERFIT")` (`:484`). `refcv8-nt`, `x4c` and the `r10scr` profile inherit them (`_r10scr_profile` `:1237` overrides no check list).
* Records bind to the exact launch: "accept only a --binding record whose launch-argv sha256 is THIS argv's and whose code closure equals the launch tree's" (`:658`; judge `:9175-9260`). An inherited record cannot pass a new argv, so a new profile must either re-run both on Thor or declare them not required.
* Precedent for dropping: `refcv8-mapft` (`:1958-1963`) and `refcv9-warm` (`:2149-2153`) remove G-BOX-OVERFIT because the box head is frozen ("the check has no subject"); they keep G-MAP-OVERFIT only because the map head trains. In both, a frozen-tensor bit-identity read in G-LIVE replaces the check.
* **Trap:** `required_checks_of` (`:5462-5468`) **re-adds G-MAP-OVERFIT whenever the argv turns the 10 cm head on** (`hires_on`, `:5453`, switch `--map-hires on`, `:253-254`). A1X-C's argv carries `--map-hires` (`stack/ops/runs.d/nt-a1x-cont-s0.argv.json`; the `on` value not read, UNVERIFIED). A last-layer-only arm must be built from that same argv for G-EVAL and parity, so dropping MAP from the list alone would not take effect.

**Proposal.** Neither check has a subject for an arm that trains only `layers.3`/`adaln.3`/`r8_mod[3]`/`control_heads.3` copies: both prove a head can *learn* its targets, and both heads are frozen. Follow the mapft precedent: drop **G-BOX-OVERFIT** from the `r10rl` list; for **G-MAP-OVERFIT** the profile must also stop `hires_on` from re-adding it (profile key `map_hires.switch` unset, or a profile flag), which is a change to a gate rule that only the MM can approve. In both cases the replacement is G-LIVE's exact-0.0 gradient on the three named frozen tensors plus bit identity of every non-`gen` tensor after the 40-update smoke. The alternative (re-run both on Thor with the r10rl argv) costs Thor GPU time that no document prices (UNVERIFIED). This is a decision for the MM; I have not changed anything.

## 8. The pool human plan (`reward_human`)

**What exists (MEASURED).**
* `r10rl_inputs.py human` (`cmd_human` `:366`, `build_human` `:123`): knots at 0.5-6 s from the log pickle, cross-checked to the devkit's `human_future_poses` (bound 1e-3 m, observed 7.1e-15). Built and banked for the 2,089 sample tokens only: 760,905 B (364 B/token), `human/sample_human_knots.json`, sha256 `67f60380...`.
* Inputs for the pool: `/home/nvidia/r8ns/nt/inputs/a1_inputs.json.gz` (99,824 records, 67,369,973 B) carries `log_name`, `frame_tokens`, `human_future_poses` per token. Log pickles: 1,310 files, 14 GB, under `/home/nvidia/r8ns/navtrain/navsim_logs/trainval`. The stage-0 pool path did **not** build a pool human column (`INPUTS_REPORT.md`, "Pool human plan: not needed"; `plan_layout` `r10rl_probe.py:64-76`).

**What must be built.**
1. The pool file: `r10rl_inputs.py human` over the 91,042 tokens (plus nothing for the hold, which is read, not trained). Command exists; it needs the full inputs file and the pickles. Output size ESTIMATED 91,042 x 364 B = 33 MB.
2. A trainer reader (token to 8x2 knots) and its wiring into the single-call labeller (`reward_human` = the PDMS of the 101st plan), and the 8-knot input to `knots_to_navsim`. This is part of PILOT_READINESS WP-B, not built.
3. Control 10 at pool scale: NC = 1 and DAC = 1 on >= 95 % of the 91,042 clips. Stage 0 checked it on the sample only (the pilot's bar rule depends on it).
4. A policy for clips whose human plan fails NC or DAC: with the bar rule, such a clip's bar is low, so the positive region is wide. Proposed: keep them (the per-term rule against A1X-C still binds) and log their share per probe; do not drop silently.

**Cost (ESTIMATED / UNVERIFIED).** CPU only, can run on Thor (14 cores, 122 GB RAM, 28 GB free disk) or the dev box. Reads the 1,046 pool logs' pickles (about 10.7 MB each on average, 11 GB total). Time per pickle was never measured; at 1 to 3 s each that is 20 to 50 min single-process (ESTIMATED). RAM: one pickle at a time plus the inputs file; INPUTS_REPORT estimates 2 to 3 GB for `json.load` of the full inputs file (UNVERIFIED). Per-step in the loop: one extra plan in 101 per clip, about 1 % of the labelling time (design: 1.4 s per micro-step, ESTIMATED).

## Blockers for sealing

* **K2 statistic is unbuilt** and K2/K3 cannot take a "3 x zero-lr maximum" value (sec. 5): the MM needs to pick the floor (K2) and option A or B (K3), or drop the rule.
* **"At most 50 per log" cannot give 5,000** (sec. 3): cap 74 or 3,968 tokens.
* **Sec. 7** needs an MM ruling because a gate rule changes.
* The KL form (sec. 6) waits on the PI's departure ruling.
* Not verified: that the sealed token-list convention matches the reader's; any timing; K1-K3 values (need the smoke on Thor).

## Manifest

Deliverable: `C:/Users/Admin/r10rl_pilot_scan/LITERALS_PROPOSAL.md` (local, not in the repo, not staged). Thor scratch directory created and **deleted** (about 1.8 MB, my own, literal path). No other file written; no repo file touched; no GPU used.
