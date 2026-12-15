# R10-RL pilot (stage 1): launch-readiness gap report

Read-only scan of mirror commit `58751c50` (2026-12-15). Evidence class: MEASURED by reading source unless marked UNVERIFIED. Nothing was run. Paths are repo-relative (`stack/...`); the card folder is `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10rl-design/` ("card dir"). Hours = agent work, ESTIMATED.

## 0. Verdict

Stage 0 left a good **binding** (capture, replay, log-probability, advantage, parity) but **no trainer, no lever, no gate profile, no in-run probe, no latch wiring**. Draft sec. 12 lists the same gaps. Design sec. 11 says WP3, WP4 and WP5 are unbuilt; `git grep` for `r10rl|r10_rl|rank_copy|gen_copy` in `refc_v3_train.py`, `launch_gate.py`, `launch_gate_arms.py`, `supervise_run.sh` and `stack/tanitad` returns hits only in `ddv2_refcv10.py` docstrings and the stage-0 scripts. Estimated build: about 40 to 55 agent-hours plus Thor G-LIVE/mint time.

## 1. Top blockers (ranked)

1. **The model change does not exist.** The `gen`/`rank` split of the last decoder layer is not in `stack/tanitad/refs/refc.py` (grep: 0 hits). It needs a PI ruling (draft sec. 12.1 [PI]), a checkpoint warm-start that copies `layers.3`, `adaln.3`, `r8_mod` slot 3 and `cascade.control_heads.3` into the `rank` copy (A1X-C's checkpoint has no `rank` keys), and the same split in the eval loader (G-EVAL). The cascade detaches the query after each layer (`refc.py:2932`), so only the last layer can receive gradient (design sec. 3). **Effort 10 to 14 h.**
2. **Where the lever lives is undecided.** Design sec. 11 says put it in `stack/scripts/refc_v3_train.py` (14,954 lines; `train()` at :10279) so the data loader, labeller, warm start and gate checks bind to it. But the loop there is a supervised multi-loss loop; the RL step (roll-out, label, grad pass, KL pass) is a different loop. The alternative, a standalone trainer in the style of `ddv2_rl_refcv7.py:623` `cmd_train`, would not be seen by G-LIVE/G-DVB (they run and build the profile's trainer, `launch_gate.py` `lever_attach_reasons` :4450). **MM decision needed before WP-B starts.** My recommendation: a thin `r10rl` mode inside `refc_v3_train.py` that calls a new module `stack/tanitad/refs/refcv10_rl.py`.
3. **K1-K3 thresholds, KL form and epoch size are open literals** (sec. 5). K1-K3 need a 40-update zero-lr smoke, which is itself a GPU run needing a gate path.
4. **No latch the supervisor honours.** `ddv2_rl_refcv7.py` writes `HALT.json` + `STOP` and refuses a resume (:631-636 area), but `stack/ops/sup_refcv7.sh` contains 0 occurrences of `HALT`. A trainer that exits non-zero on a halt would be relaunched, and a halted run has no DONE-marker (sup_refcv7.sh:180, :246), the "supervisor resurrects the run" class from TRAPS. **Effort 3 h.**
5. **The pilot's data path is not the stage-0 path.** Stage 0 read frames from v2ep files through `BridgeSource`/`V2epBank` (`r10rl_probe.py:168`, `r10rl_inputs.py`). The trainer reads its own dataloader. The pool human plan (bar rule) is unbuilt: draft sec. 12.4. Stage 0 never built it ("pool human plan: not needed", INPUTS_REPORT.md).
6. **Never run for real:** `BridgeSource` against the real bridge was mirrored but, per BUILD_REPORT, "never executed" at build time. Stage 0 on Thor has since passed (GOALS `D-R10RL-STAGE0-READ-1`; `results/stage0/read.json`: P0 64/64 bit-identical, `chosen_dose` 0), which closes that for the probe path only.

## 2. Element table

| element | status | evidence | gap / effort |
|---|---|---|---|
| **Capture, replay, parity (H1-H3)** | EXISTS | `stack/tanitad/rl/ddv2_refcv10.py:158` `capture_sampler_inputs`, `:279` `bind_state`, `:390` `run_chain`, `:452` `parity_report`; `stack/tests/test_ddv2_refcv10.py:135, 146, 169` (parity, per-hop mutations RED, re-drive outside bind raises). Real checkpoint: stage 0 P0 PASS. | Must be re-driven for the `gen` copy: replays must mirror the trainer's build (memory `replays-must-mirror-trainer-build`). 2 h. |
| **Log-probability** | EXISTS | `ddv2_refcv10.py:423` `gaussian2d_logprob`, `:428` `chain_logprob`; tests `test_ddv2_refcv10.py:246, 261, 295, 317` (closed form, finite difference on a real parameter). | Exact only for the 2-scalar sampler at roll-out time. Gradient reaches the decoder only through `fn`; with the split, `make_x0_fn` must route the plan through `gen` and the confidence through `rank`. 3 h. |
| **Exploration, dose** | EXISTS | `ddv2_refcv10.py:80-100` (`Dose`, `DOSES` D1/D2/D3), `:353` `draw_std_normals`, `:359` `offsets_from_std`; test `:241, 280`. | **Naming trap:** `read.json` says `chosen_dose: 0` (first of `--doses D1,D2,D3`, `r10rl_probe.py:412`), so the literal is **D1 = sigma_lon 0.0625, sigma_lat 0.025**. The card must write the numbers, not "dose 0" (UNVERIFIED mapping, confirm against `read.json` dose keys). 0.5 h. |
| **Advantage, admission rules, veto** | EXISTS | `ddv2_refcv10.py:467-527` (`pdms_from_terms`, `veto_mask`, `bar_rule`, `terms_rule`, `proposed_advantage`); tests `:361-460` cover controls 1, 2, 3, 4, 5 of draft sec. 8. | Need the bar's `reward_human` per pool clip (item 5 above). 3 h with the pool human plan. |
| **Candidate selection (16 top + 4 random)** | EXISTS | `ddv2_refcv10.py:556` `select_candidates`; test `:475, 491`. | Training needs it inside the loop with labels for 80 chains + 20 base + 1 human plan = 101 plans per clip. |
| **Reward / labeller** | PARTIAL | `OnlineLabeller` (`stack/tanitad/refs/refcv10_labeller.py`, `TERMS` :31); trainer wiring `refcv10_scorer.py:304` `scorer_loss`, flags `--r10-label-backend/-workers/-python`, `--r10-metric-cache`, `--r10-pdm-code-dir` (`refc_v3_train.py:14185-14200`). | Scorer wires a per-batch BCE target; the RL needs rewards for sampled chains (101 plans per clip, design sec. 8: ~1.4 s). New call site; stale-label refusal (control 9) and >2 % missing stop are specified, not implemented. 4 h. |
| **RL loss (REINFORCE, gamma 0.8 over 2 steps)** | PARTIAL | Reusable: `ddv2_rl.py:284` `discount_weights`, `:295` `rl_loss_per_row`; `ddv2_refcv7.py:500` `microbatch_step_loss`, `:516` `shuffle_permutation` (SHUF arm). | Not combined with `proposed_advantage` anywhere. 3 h. |
| **KL to A1X-C over 149 candidates, beta 0.04** | PARTIAL | `ddv2_refcv7.py:542` `swapped_params`, `:564` `step_kl_to_reference` (DDIM surrogate density; refcv7 only). | The pilot's density is the 2-scalar Gaussian, not the DDIM surrogate. The card says "KL to A1X-C over all 149" without the form. **[MM] literal.** Control 7 (KL step 0 < 1e-6) and 6 (weight 0 for 50 updates = exact 0.0 parameter change) need tests. 4 h. |
| **Trainable set / frozen set** | MISSING | `ddv2_refcv7.py:527` `trainable_named` is refcv7's prefix list. The `gen` tensor list is not written anywhere. | Literal list, optimiser built from it only, weight decay 0, 3 named frozen tensors reading exactly 0.0 (control 8). Precedent: `--r8-train-only-map` machinery (`refc_v3_train.py:14265`, `_mof`). 3 h. |
| **Optimiser / schedule** | PARTIAL | AdamW lr 5e-5, 100 warm-up, cosine, clip 2.0 are specified (draft sec. 2). `ddv2_rl_refcv7.py:599` `lr_at` has warm-up+cosine; trainer `--lr-schedule` supports cosine/wsd. | Wire literals; check `--grad-clip`, `--weight-decay 0` are NAMED in the argv (the refcv7 script defaults are 100.0 and 1e-4, `ddv2_rl_refcv7.py:1441-1443`). 1 h. |
| **K1-K3** | PARTIAL | `ddv2_refcv7.py:601` `halt_check` (K1 median grad-norm, K2 median out-of-box share, K3 param distance). **Defect-class warning:** the flags `--halt-gn-median/-oob-median/-pdn` default to 0.0 = off (`ddv2_rl_refcv7.py:1449-1451`, `halt_on` :659). The draft says "3x its own maximum over the smoke", but `halt_check` compares median-of-window to a fixed literal. | Port; add a G-DVB "halt armed" entry that requires all three > 0 in the argv. The 40-update zero-lr smoke tool is missing (smoke at `ddv2_rl_refcv7.py:859` is a refcv7 timing smoke). Window size [MM]. 5 h. |
| **K4, K5, K6** | MISSING | No code in repo (`grep` K4/K5/K6 outside the card: none). | They are read from in-run probes: K4 two consecutive separated-worse NC/DAC/TTC, K5 pick PDMS below base by more than 0.5 with CI-hi < 0, K6 best-of-fan < -1.0 or endpoint spread < 60 %. Needs the paired bootstrap (`taniteval/ci.py`) in-run. 5 h (inside WP-C). |
| **Pace stop (8.5 s per 16-clip step, steps 200-1,200)** | MISSING | The PI cost-approval file is checked by prelaunch kits (`r10s3_prelaunch.sh`, RUNBOOK_R10S3 line 22), not in-run; `git grep` of `stack/tanitad`, `stack/scripts` for a median-pace stop: none. | "Step" is ambiguous: 1,419 updates vs 5,675 micro-steps of 16 clips. Steps 200-1,200 only fit inside the epoch if updates; the cap is per 16-clip micro-step. **[MM] must define the unit.** 2 h. |
| **Non-resumable latch** | PARTIAL | Trainer-side pattern exists (`HALT.json`, `STOP`, refusal at start; `ddv2_rl_refcv7.py:631`). Supervisor side missing (sec. 1 item 4). | 3 h incl. a test that a halted run is never relaunched. |
| **Checkpointing, EMA** | PARTIAL | Trainer EMA exists (`--ema-decay`, `refc_v3_train.py:14504`; `WeightEMA` built at :12237; `_ema_resume` extension helpers per lever). | EMA 0.998 must cover only the `gen` tensors plus the new `rank` copy (frozen EMA = itself). New resume/extend module like `refcv10_s3_resume.py`. Probe checkpoints at 20-100 % (a few MB, `gen` only). Read weights = EMA at the last update only. 4 h. |
| **In-run probe (1,000 RL-HOLD tokens at 20/40/60/80/100 %)** | MISSING | Stage-0 `r10rl_probe.py` is offline, bridge-based (`BridgeSource`, :168), 518 lines. `r10rl_probe_read.py` is the stage-0 reader. | Needs: the 1,000-token list (selection rule not in the card), A1X-C outputs on those tokens computed once on the same noise, labelling of the full 149-plan fan for K6 and best-of-fan, paired log-cluster bootstrap. ESTIMATED 5 min per probe (design: 2.0 s per 16 clips for 149 plans). 8 h. |
| **Offline read (stage 2)** | PARTIAL | `r10rl_probe_read.py` (stage-0 outcome table only); G and S decomposition, ADE/lateral/longitudinal/tactical families, OFFLINE-PASS rule not implemented. | WP-5 of design sec. 11: 350 lines + 20 tests. LONGITUDINAL distance-keeping and STRATEGIC: UNAVAILABLE on the NAVSIM bridge (per card; strategic is unpaused per memory, so state the reason per family). 8 h. |
| **Launch-gate profile `r10rl`** | MISSING | Pattern: `launch_gate.py:1237-1260` `_r10scr_profile` (base `refcv8-nt-x4c`, `required_values`, `required_flags`, `required_positive`, `forbidden_values`, `open_items`, prereg blob pin), `:1297` `_r10bev_profile`, `:1435+` r10s3. Per-arm argv `stack/ops/runs.d/<arm>.argv.json`. | See sec. 3. 8 h. |
| **Thor run script / supervisor / GPU lock** | PARTIAL | `stack/ops/sup_refcv7.sh`; arm kits are generated, e.g. `r10s3_prelaunch.sh` (bind, gate, fire; `gpu_take` at its top: yield marker, `flock -w 7200` on `/home/nvidia/refcv7_post/thor_gpu.lock`, then `nvidia-smi` must show no compute apps); stage-0's `thor/thor_r10rl_stage0.sh` (card dir) took the same lock. | Needs `r10rl_prelaunch.sh` (derived by generator from r10scr/r10s3 kits), the pi_cost_approval file at the cap, a launch tree `launch_tree_r10rl_<c12>`, and the DONE/HALT handling from item 4. G-MAP-OVERFIT/G-BOX-OVERFIT bindings come with the inherited base profile (`launch_gate.py:123`): whether they apply to a last-layer RL arm is UNVERIFIED and a profile decision. 6 h. |

## 3. Launch-gate needs per check

| check | what `r10rl` needs |
|---|---|
| G-HYG | Config dataclass for the lever must refuse undeclared attributes; any third-party import of the labeller env (`--r10-label-python`) inside the static closure list. |
| G-DVB | (a) Every new flag in `required_values` with its literal and a `required_values_why`: `--r10-rl`, `--w-r10-rl` (must be > 0, so in `required_positive`), `--r10-rl-kl-beta 0.04`, `--r10-rl-dose D1` (or the two sigmas), `--r10-rl-groups 4`, `--r10-rl-k-top 16`, `--r10-rl-k-rand 4`, `--r10-rl-gamma 0.8`, `--halt-*` literals, `--lr 5e-5`, `--weight-decay 0`, `--grad-clip 2.0`, `--ema-decay 0.998`, `--seed 0`. A default of 0.0/off for any of these is the known defect class. (b) A built-model entry: set of trainable names equals the literal `gen` list; `rank` copy present and frozen; the confidence head reads `rank` (the "confidence re-attached to `gen`" regression). (c) `lever_attach_needles` (`:4450`): the hop in the trainer source that attaches the lever. (d) A flag without a G-DVB entry is refused by the gate itself (CLAUDE.md), so the entry list is also the test. |
| G-LIVE | Entry in the live-terms table (`launch_gate.py:6190-6215` pattern: `"w_r10_rl": (predicate, ("r10_rl", "r10_rl_kl", ...), 1.0, why)`); every declared term finite on every logged row; non-zero gradient on every `gen` tensor; exactly 0.0 on three named frozen tensors (one trunk, one layer-2, one `rank`); zero-grad allow-list derived for this arm, not A1's. The smoke needs the real labeller (the synthetic backend is forbidden at launch, `r10scr` precedent). |
| G-CLOCK | Label time: the 101 plans per clip are scored against the metric-cache frame of the same token; the stale-label mutation (`REFCV10_LAB_MUTATE=stale`) must be refused. UNVERIFIED how `G-CLOCK` reads the NAVSIM caches for a profile without egomotion-log windows. |
| G-EVAL | The eval loader must build the split model identically (`rank` copy included) and the eval list must carry the four metric families. |
| G-CKPT | Round trip incl. the optimiser holding only `gen` tensors, the EMA shadow, the RNG state (python/numpy/torch: memory `seed-all-rngs-cross-process-resume`) and the latch file. |
| G-SUITE | Clean-tree suite incl. the new tests; the pinned suite runs split Thor + dev box (memory `pi-ruling-pinned-split`). Adding a profile moves profile fingerprints; run all launch_gate tests (memory `pin-edit-moves-profile-fingerprints`). |
| open items | `_R10RL_PREREG_BLOB` (sealed card blob), `_R10RL_COST_CAP`, K1-K3 literals, base checkpoint md5 and the RL-HOLD sha256 as pins, like `_R10S3_PREREG_BLOB`/`_R10S3_COST_CAP` (`launch_gate.py:1493-1494`). |

## 4. Literals the card leaves open

**Marked in the draft** (`PREREG_R10RL_DRAFT.md`):
- **[PI]** frozen ranking copy (the `rank` layer; adds one layer per pass, ~3.4 M frozen params, ESTIMATED), departures from DDv2 (five, design sec. 14 Q3), the pilot go (stage 0 go done).
- **[MM]** K1 to K3 literals (three numbers, from the 40-update zero-lr smoke, rule "3x its own maximum").
- **[PI]** cost approval at the cap 8.5 s per 16-clip step (draft sec. 10).

**Not marked but unfixed (my reading; these block sealing as much as the marked ones):**
1. The dose as numbers (sec. 2 naming trap).
2. KL density and the reduction over 149 candidates.
3. The 1,000 in-run probe tokens: which, by what rule, and their sha256 (offline RL-HOLD set is "at most 50 per log", draft sec. 5).
4. Epoch length: the design's 90,800 clips / 5,675 micro-steps / 1,419 updates assumed 100 held-out logs; the sealed hold is 108 logs in 15 drives (`PREREG_R10RL_STAGE0.md` sec. 3), so the count must be recomputed from the pool token list (UNVERIFIED value).
5. "Step" unit for the pace rule and for "steps 200 to 1,200".
6. K1-K3 window length (`halt_check` window default 20) and whether the 3x rule uses median or per-step maximum.
7. `reward_human` source for pool clips (v2ep poses reach 6 s, `r10rl_inputs.py`; INPUTS_REPORT.md sec. 1) and the clips where the human plan fails NC/DAC.
8. Whether G-MAP-OVERFIT and G-BOX-OVERFIT bindings apply.
9. Draft sec. 12.5 gate profile `r10rl` blob.

## 5. Proposed build: three work packages

Order: **A first, B and C in parallel after A's interface is frozen** (A defines the `gen`/`rank` model and the tensor list; B and C import it).

### WP-A: the model split and the loss module (about 20 h)
Owns: `stack/tanitad/refs/refc.py` (split layer, behind a config flag with default off and a stamp), new `stack/tanitad/refs/refcv10_rl.py` (trainable list, loss, KL, advantage glue, halt state), new `stack/tanitad/refs/refcv10_rl_resume.py` (warm start copying `layers.3` etc. into `rank`; EMA extension), tests `stack/tests/test_refcv10_rl.py`.
Tests (all CPU, tiny refcv8-type build as in `test_ddv2_refcv10.py`):
- **Reachability:** parse the lever's argv with the real parser, build the model through the trainer's builder, run one step; assert every `gen` tensor has non-zero gradient AND three named frozen tensors read exactly 0.0.
- **Zero controls** (draft sec. 8, 1-8): zero reward veto off = exactly 0.0; bar above = 0.0; bar below = bit-identical; RL weight 0 for 50 updates = parameter change exactly 0.0; KL at step 0 < 1e-6; optimiser names equal the literal list.
- **Parity:** the split model at zero exploration reproduces A1X-C's 149 plans and confidences bit for bit.
- **Mutations that must be RED:** confidence re-attached to `gen`; weight decay > 0; TTC dropped from the veto; `phi` dropped; `gen` list missing one tensor; `--w-r10-rl` default left at 0.0 (the argv-to-loss test goes RED).

### WP-B: the trainer mode, latch and supervisor (about 17 h)
Owns: `stack/scripts/refc_v3_train.py` (a new `r10rl` block only: flags, build hook, step loop, EMA, probe call points, pace stop), `stack/ops/sup_refcv7.sh` (HALT honouring), `stack/tests/test_r10rl_train.py`, `stack/tests/test_sup_halt.py`.
Tests:
- **Reachability from the caller:** argv -> `args.r10_rl*` -> model attribute -> forward -> term in `loss` -> `.backward()` with `file:line` at each hop; one test per new flag (`--halt-*`, `--r10-rl-kl-beta`, dose).
- **Control reading exactly 0.0:** same step with `--w-r10-rl 0` reads 0.0 on every `gen` gradient.
- **Mutation:** delete the single `loss +=` line (in a copy of the trainer) and require RED; delete the `HALT.json` write and require the latch test RED.
- Latch: a halted out-dir refuses resume, the supervisor does not relaunch it, and the DONE marker is not forged.
- Pace stop fires on a synthetic median > 8.5 s only inside steps 200-1,200 and not before.
- 40-update zero-lr smoke tool for K1-K3 (reads gradient norm, out-of-box share, parameter distance; asserts parameter distance exactly 0.0 at lr 0).

### WP-C: gate profile, kit, in-run probe and offline read (about 18 h)
Owns: `stack/scripts/launch_gate.py` (profile `r10rl`, its open items, live-term entry, built-model entries), `stack/ops/runs.d/nt-r10rl-s0.argv.json`, `stack/scripts/r10rl_prelaunch.sh` (generated by the kit generator pattern; refuse missing token/approval; Thor GPU lock as in `r10s3_prelaunch.sh`), new `stack/scripts/r10rl_inrun_probe.py` and `r10rl_read.py` (G + S identity, four families, OFFLINE-PASS rule), tests `stack/tests/test_launch_gate_r10rl.py`, `test_r10rl_inrun_probe.py`, `test_r10rl_read.py`.
Tests:
- **Gate reachability:** for each new required flag, removing it from the argv makes the gate refuse; a flag present in the trainer parser but absent from the G-DVB table makes the gate refuse; `lever_attach_reasons` goes RED on a trainer copy without the attach hop.
- **G-LIVE control:** all declared terms finite, `gen` gradient non-zero, frozen reads exactly 0.0; regression arms (confidence re-attached, weight decay > 0, TTC veto dropped, `phi` dropped) must make the gate FAIL.
- Reader: A1X-C against itself = 0; shuffled pairing widens the interval; G + S = total to 1e-9; every outcome row of draft sec. 7 reachable from synthetic dumps; a separated-worse row is listed, never dropped.

## 6. Order, and what can be done before the PI's go

1. Today, no go needed: the MM fixes the open literals in sec. 4 and seals the card; WP-A starts (CPU only).
2. WP-B and WP-C start once WP-A's tensor list and flag names are frozen; the pool human-plan build (`r10rl_inputs.py human`, CPU) runs on the dev box in parallel.
3. Needs a go: the 40-update zero-lr smoke on Thor (K1-K3 literals), the G-LIVE/mint run on Thor, the pilot (8 to 13 Thor-h ESTIMATED), and the PI cost approval at the cap. The Thor GPU lock protocol (yield marker, blocking `flock`, empty GPU) applies to each.
4. After the pilot: stage 2 read (1 to 2 Thor-h, ESTIMATED); navtest only after OFFLINE-PASS, with A1X-C re-read on the same backend.

## 7. Not verified here

The effort numbers; the `read.json` dose-index mapping; whether `G-CLOCK` and the two overfit bindings apply to this profile; epoch size after the 108-log hold; the speed of the full 149-plan labelling inside the loop; whether `refc_v3_train.py`'s data loader can serve v2ep pool clips with the metric-cache token mapping that stage 0 used through the bridge. No test was run.
