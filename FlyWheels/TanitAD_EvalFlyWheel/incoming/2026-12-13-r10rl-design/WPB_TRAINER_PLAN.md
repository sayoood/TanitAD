# R10-RL pilot, trainer mode: where the data and the in-loop labels come from, and where it hooks into the trainer

Architecture note, 2026-12-15. Read-only investigation of mirror commit `f39f948d` (no code run, no Python, no Thor). Paths are repo-relative. "Card dir" = `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10rl-design/`. Every number carries MEASURED (artifact named), INHERITED (a card document, not re-measured here) or ESTIMATED. Tier: T0 machinery; nothing here is a driving result.

## 0. Recommendation

**Build option (a): an `--r10-rl` mode inside `stack/scripts/refc_v3_train.py` that reads its clips through the trainer's own `V3Dataset` over A1's v2ep cache (`--v2-cache .../v2ep_a1`, `--window-starts first`), forwards a batch of 16 in eval mode with the NavSim LEGAL row stamped, and calls a new module `stack/tanitad/refs/refcv10_rl_train.py` for the micro-step.** The in-run probes stay on the stage-0 bridge instrument (`r10rl_probe.py --full-fan`), run as a blocking subprocess at the five probe updates, so the probe and the stage-2 verdict are read by one instrument.

Why:
* The gate binds to this trainer only (`launch_gate.py:159`; G-LIVE runs `T.main(argv)` in-process, `:6795-6797`). Option (b) would need a second gate (DESIGN sec. 11 agrees).
* Only the trainer path batches. The bridge forwards one token at a time (`r10rl_probe.py:244-252`), and its MEASURED rate sits near the 8.5 s cap (sec. 1.3).
* Frames and ego history of this path are proven bit-equal to the bridge's (E1-K1a′/K1b, 200/200, `TanitAD Research Lab/Architecture & Inference/Research/2026-10-21-nt-decide/build/INTERFACE.md:161-163`). The LEGAL rows, nav token and perception grid are not; one check (KT-RL, sec. 1.4) closes them before any GPU-hour.

**Biggest unknown.** Does a batch-16 eval forward through the trainer path reproduce the bridge's deployed fan for pool tokens, and how long does it take on Thor while 10 label workers load the CPU? No measurement exists. The only MEASURED forward rate is the bridge's, at batch 1 (sec. 1.3).

---

## 1. Data path

### 1.1 What one micro-step (16 pool clips) needs

| need | where it comes from in option (a) | exists today |
|---|---|---|
| scene inputs: t0 stitch frames, ego history, `nav_cmd`, `v0`, perception grid, `r8_nav`, `v_max` | one `V3Dataset` window per token (`refc_v3_train.py:10895` `restrict_window_starts`), forwarded in **eval mode** with `model._r8_legal_row = True` | frames and history are proven equal to the bridge (INTERFACE.md:161-163). The LEGAL rows exist only behind the stamp and eval mode (`stack/tanitad/train/refcv8_train.py:568-575`). Without the stamp, eval mode feeds the KNOWN v9 nav args, which the bridge never feeds (bridge `r8_nav_row`, `…/2026-10-19-refcv8-navsim/code/refcv8_bridge.py:191-207`) |
| the sampler capture | `V.capture_sampler_inputs(decoder)` around the forward (`stack/tanitad/rl/ddv2_refcv10.py:158-211`). It needs eval mode (`:153-154`) | batch-aware code, but run only at batch 1 (stage 0) |
| rank key and keep masks | `out["sel_score_v3"]`, `reach_keep`, `ceil_keep`, `r8_emit_keep` → `rank_key_masked` (`r10rl_probe.py:263-286`, `ddv2_refcv10.py:535`) | yes |
| 20 candidates per clip | `select_candidates` (top 16 + 4 random, `ddv2_refcv10.py:556-569`), with an rng seeded from (seed, token), as stage 0 does (`r10rl_probe.py:295`) | yes |
| 80 chains (20 x G=4), dose D1 | `chain_cols`, `Layout.subset`, `draw_std_normals`, `offsets_from_std`, `run_chain` (`refcv10_rl_loss.py:76-81`, `ddv2_refcv10.py:243-415`) | yes |
| reference chain over all 149 candidates | `reference_chain(dec, inputs, model, GenReference)` (`refcv10_rl_loss.py:103-113`). It is the KL's reference and also **A1X-C's own plan per candidate**: `ref_rec.fan[:, cand]` costs nothing extra | yes |
| 5 sub-scores for 80 + 20 + 1 human + 1 bar plan = **102 plans per clip** | `OnlineLabeller` (`stack/tanitad/refs/refcv10_labeller.py:159-249`) through the clip→token resolver (`refc_v3_train.py:3381-3411`) | partial (sec. 2) |
| human plan | the pool human file of LITERALS row 8 (`{token: [[x,y] x 8]}`, `r10rl_inputs.py:123-157`), read by sha256 | tool exists. Pool file: row 8 says it is built on Thor (`results/pool_human/human_report_91042.json`) |
| bar per clip | the human plan's PDMS, scored in the same call; on the 410 row-9 clips, A1X-C's deployed pick PDMS (LITERALS row 9) | row-9 list exists (sha256 `750b01b4…`). **A1X-C's pick on those 410 clips: missing.** Proposal: precompute its knots once through the bridge (410 x ~0.44 s, about 3 min, ESTIMATED from the stage-0 rate) and score them in slot 102 of the same call. On every other clip, slot 102 holds the human plan a second time, which gives a free determinism control (the two scores must be equal) |

**Why 102 and not 101.** The labeller pins one fan size per run (`refcv10_labeller.py:201-204`), so the layout must be constant. The design's 101 (DESIGN sec. 8) predates row 9.

### 1.2 The pool is the trainer's set minus RL-HOLD (MEASURED)

`results/pool_human/pool_full_report.json`: manifest 99,400 tokens (equal to the trainer's token table of 99,400 rows, `launch_gate.py` R10-LABEL-ENV comment above `:1237`), `n_in_sample_logs` 0, `n_in_hold_logs` 8,358, `n_eligible` **91,042** in 1,046 logs, `n_no_metric_cache` 0. So the trainer's own dataset, with the 108 hold logs removed, is exactly the pool.

* The filter is a `restrict_to_pool(ds, pool_tokens)` placed right after `restrict_window_starts` (`refc_v3_train.py:10895`), before any join walks `ds.index`.
* It refuses unless the count is 91,042 and sha256 of the sorted token list equals the pinned value.
* `ResumableEpochSampler(len(ds), seed, 16)` (`:11581`) with `drop_last` (`:11585`) yields 5,690 micro-steps. The loop consumes 5,688 = 1,422 updates, leaving 34 clips unused, as in LITERALS row 2.
* RL-HOLD is guarded a second time, independently: any batch token whose log is in the hold list is refused.

### 1.3 The three options

| | (a) trainer mode, trainer data path (RECOMMENDED) | (b) separate RL driver on `BridgeSource` (pattern `ddv2_rl_refcv7.py`) | (c) precomputed sampler inputs |
|---|---|---|---|
| **exists** | dataset, joins, resolver, labeller attach, EMA, resume, supervisor, profile pattern (`launch_gate.py:1237-1258`), split + warm start (`refcv10_rl_resume.py:40-58`), loss (`refcv10_rl_loss.py:145-185`), halts (`ddv2_refcv10.py:633-684`) | the stage-0 path, proven on Thor: P0 64/64 bit-identical, 2 x 2,089 + 20,000 tokens dumped (`results/stage0/thor_r10rl_stage0.out`); `LabelPipe` (`r10rl_probe.py:358-397`); refcv7 loop pattern (`ddv2_rl_refcv7.py:623-800`) | nothing |
| **missing** | the RL loop, flags, pool filter, LEGAL stamp, RL optimiser branch, G-LIVE RL switch, KT-RL check | the whole gate (G-LIVE, G-DVB, G-EVAL, `lever_attach_reasons` `:4450` read `refc_v3_train.py`); a batched bridge | a store for `SamplerInputsV10` of 91,042 clips: ESTIMATED 1-3 MB each = 90-270 GB vs ~25 GB free on Thor (INPUTS_REPORT); ranking frozen at A1X-C (a departure) |
| **forward per 16 clips** | batch 16, no_grad: **3.4 s ESTIMATED** (6.855 s / 32 windows, SOURCES.md:89); 4.0-4.5 s if batching gains nothing | batch 1: **4.5 s MEASURED-derived**: stage-0 pool mode 1,401 s per 5,000 tokens = 0.280 s/token, decode 0.025 s/token (`thor_r10rl_stage0.out`, B_5000..B_20000, `BANKCHECK_OK`) | 0 in the loop; the precompute is the same ~7 h of forward (91,042 x 0.28 s), so no saving for one epoch |
| **chains, KL, backward** | 0.4-1.0 s ESTIMATED (SOURCES.md:91), batched | 16 small passes: 1-3 s ESTIMATED (kernel-launch bound) | 0.4-1.0 s |
| **labels (1,632 plans)** | 1.4-2.3 s ESTIMATED (sec. 2), hidden behind the next forward on 3 of the 4 micro-steps of an update | the same, pipelined by `LabelPipe` | the same |
| **median per micro-step** | **~4.5-6.5 s** (ESTIMATED): 2-4 s under the cap; epoch ~7-10 h + ~1 h of probes | ~6.5-9 s (ESTIMATED): **at or above the cap**; stage-0 sample mode already took 7.1 s per 16 clips with no gradient (921 s / 2,089, MEASURED, same log) | ~2-4 s, after 7 h of precompute on a disk that does not exist |
| **parity risk** | **three unproven inputs** (sec. 1.4); batch-16 float differences (harmless for training; probes do not use this path); start noise drawn per batch, not per scene seed (same distribution, declared) | inputs: none, it *is* the deployed path; gate: hand-gated, which the launch-gate rule forbids | inputs exact; ranking and pick from A1X-C, not the current policy (`rank` reads gen's pass-1 plan, `wip/README.md` caveat 1) |

**Rejected.** Option (b): no gate path, and the pace sits at the cap. Option (c): no disk, no saving for one epoch, and a ranking departure.

### 1.4 The parity proof that option (a) must pass first: KT-RL

E1 proved frames (`pack_rows` `torch.equal`, 200/200) and ego history (≤ 1e-6, 200/200) for window t = 0 (INTERFACE.md:161-163). Not proven for this path:

1. **The LEGAL rows.** The bridge stamps `_r8_legal_row = True` (`refcv8_bridge.py:288`) and feeds the unknown `r8_nav` row and the LEGAL `v_max`. The trainer path reaches the same rows only if the RL build stamps the attribute and the forward runs in eval mode (`refcv8_train.py:568-575`). If either is missing, nothing fails: the policy trains on nav args that never exist at deployment. **This is the single most dangerous silent hop of option (a).**
2. **The nav token.** The bridge reads `driving_command[3]` → `NAVSIM_LEGAL_NAV_CMD` (`refcv8_bridge.py:166-180`). The trainer reads `--nav-from-v7` labels (`nt-a1x-cont-s0` argv). INTERFACE.md says the payload carries `driving_command_t0` and the nav token derived from it (`:124`, `:128`). Whether the v7 nav column equals it is UNVERIFIED.
3. **The perception grid.** The bridge lifts from the rig and the median road plane (`hires_lift_for_rig(rig, road_z, …)`, `r10rl_probe.py:237-239`). The trainer's lift for v2ep items is UNVERIFIED.

**KT-RL** (precedent: NAVSIM_EVAL_PLAN B1 "KT8", `…/2026-10-19-refcv8-navsim/NAVSIM_EVAL_PLAN.md:175`):
* On 64 pool tokens at batch 1, with the scene seed set as the bridge sets it (`refcv8_bridge.py:344`), the trainer-path eval forward must give a fan, `sel_score_v3` and pick **bit-identical** to `BridgeSource.forward`.
* At batch 16, the max deviation is recorded, not barred.
* Mutation arms that must go RED: LEGAL stamp removed; train mode; nav column swapped.
* Cost: Thor, about 10 min of GPU (ESTIMATED). It runs before the 40-update smoke.

If KT-RL fails on the nav token or the grid, the fallback is a per-item override in RL mode from the payload's `nt` block (frames and history keep the proven path). That is a WP-B1 change, not a new option.

---

## 2. The labeller in the loop

### 2.1 How it is called today (MEASURED by reading source)

* **Object.** `OnlineLabeller(…, max_fail_frac=0.02, min_sets_for_fail_check=200)` (`refcv10_labeller.py:160-171`); with `--r10-label-python` (Thor: the `navsim-cpu` venv, `stack/ops/runs.d/nt-r10scr-s0.argv.json`) it runs N worker subprocesses (`_SubprocPool`, `:118-156`).
* **Call.** `label(metas, knots[B,N,8,2])` **blocks** (`:194-243`), **one job per clip**, so one clip occupies one worker (`:211`). A job (`:95-115`) loads the token's `metric_cache.pkl` (8-entry LRU per worker), converts with `knots_to_navsim`, runs NAVSIM v1.1 `score_plans`, and returns the sha256 of the fan it scored; a mismatch is refused (`:226-228`; `REFCV10_LAB_MUTATE=stale` is the regression, `:205-207`).
* **Failures.** Exceptions count toward the 2 % guard (`:221-225`, `:240-242`). **A missing parts file is counted in `n_no_parts` and is NOT rate-guarded** (`:230-233`).
* **R10-SCR wiring.** Built before any data read (`refc_v3_train.py:3369-3378`); episode→clip→token→cache resolver after the data source (`:3381-3411`); called **synchronously** inside `compute_losses_v3` (`:7482-7487` → `refcv10_scorer.py:310-336`).
* **Stage 0.** `LabelPipe` (`r10rl_probe.py:358-397`) labels batches of tokens in one background thread while the main thread forwards the next ones.

### 2.2 Can it serve 4 x 16 clips x 102 plans per update inside the cap?

| rate | value | class |
|---|---|---|
| R10-SCR, synchronous, 8 workers: 16 x 149 = 2,384 plans per step for +1.99 s (11.018 vs 9.03 s/step) | about 1,200 plans/s | INHERITED (SOURCES.md:67, :90) |
| stage 0, pipelined, 10 workers: 318 plans per token at 0.441 s/token, sample mode | at least about 720 plans/s (the forward also sat in that wall time) | MEASURED (`thor_r10rl_stage0.out`, 921 s / 2,089) |
| **need**: 16 x 102 = 1,632 plans per micro-step | **1.4-2.3 s per micro-step**, so 5.4-9 s per update against about 22 s of GPU per update | ESTIMATED from the two rates |

**Verdict: yes, if the labels overlap the GPU, and only within an update.**
* Weights are constant inside an update, so micro-step k+1's forward and roll-out may run while k is labelled. The loss for k needs only its captured tensors: `chain_logprob` and `kl_to_reference` re-drive the decoder from `SamplerInputsV10` (`ddv2_refcv10.py:428-442`, `refcv10_rl_loss.py:116-142`), so no graph is held across the wait.
* The 4th micro-step drains before `opt.step()`; otherwise the next roll-out is one update off-policy and the log-probability is no longer exact. So 3 of 4 waits are hidden and the median pace is unaffected.

**Waves.** 16 clips on 10 workers is two waves (10 + 6); splitting a clip doubles its pickle loads, so one clip = one job. 16 workers would compete with 6 DataLoader workers (A1X-C `--workers 6`; Thor's core count UNVERIFIED). **Keep 10 (stage 0, `thor/thor_r10rl_env.sh:84`); the smoke decides.**

### 2.3 What must be built (all CPU-testable with the synthetic backend)

1. **Asynchronous submit/collect.** Move `LabelPipe` from `stack/scripts/r10rl_probe.py:358` into the new module, or add `submit()`/`collect()` to `OnlineLabeller`. At most one micro-step in flight. Rows return in order.
2. **A distinct attribute: `model._r10rl_labeller`, not `_r10_labeller`.** Two reasons, both MEASURED from source:
   * `compute_losses_v3` fires R10-SCR's `scorer_loss` whenever `_r10_labeller` exists in a training forward (`refc_v3_train.py:7482`). That would raise on the missing `r10_term_logits` (`refcv10_scorer.py:313-315`) in any gate replay.
   * R10-SCR's G-DVB entries `_c_backend` and `_c_workers` expect "no labeller without the switch" (`refcv10_scorer.py:374-392`).
3. **Pin `n_cand=102` explicitly.** Do not pass `0` (`refcv10_labeller.py:201-202`): a wrong layout must be loud at the first call.
4. **⛔ Mask unlabelled clips OUT of the loss.** `r10rl_loss` has no clip mask (`refcv10_rl_loss.py:145-185`).
   * A clip the labeller could not score comes back as zeros with `mask` 0 (`refcv10_labeller.py:213-235`).
   * Zero terms mean NC = 0, so the veto fires and every chain of that clip gets advantage -1 (`ddv2_refcv10.py:473-527`). **A missing label would silently become a push away from everything.**
   * The micro-step must drop rows with `mask == 0` before the loss. Test: an all-masked micro-step contributes exactly 0.0.
5. **The 2 % missing stop counts `n_no_parts + n_failed`** over sets, after at least 200 sets. It is latched as HALT rule `LABELS`, not a crash. A stale-sha raise is caught and latched as `FAIL-BUILD`. A crash would be relaunched by the supervisor and loop.
6. **Human plan and bar.** Read the pool human file, the row-9 list and the row-9 pick knots, each by sha256, and refuse a mismatch (row 9: "the trainer must read the list by sha256").
   * `reward_bar[b]` = PDMS of slot 101 (human), or of slot 102 on row-9 clips.
   * Log the human NC/DAC pass share per update (card control 10, 95 %; the pool control measured 410 / 91,042 failing).
7. **Close and reopen the labeller around each in-run probe** (sec. 3, row P). Otherwise 20 NAVSIM worker processes are resident at once.

---

## 3. Hook list for option (a)

Anchors are in `refc_v3_train.py` unless another file is named. **New module:** `stack/tanitad/refs/refcv10_rl_train.py`, called `_rlt` below. It holds the config dataclass, the pool, human and bar readers, the micro-step, the update loop, the halts and the probe call. The trainer gets thin hooks only.

| # | where | add or change | check it must carry |
|---|---|---|---|
| F | parser, beside `--r10-rl-split` (`:14194`) | `--r10-rl` (mode); `--w-r10-rl` (default 0.0 = off); `--r10-rl-kl-beta`; `--r10-rl-gamma`; `--r10-rl-dose D1`; `--r10-rl-groups`; `--r10-rl-k-top`; `--r10-rl-k-rand`; `--r10-rl-accum`; `--r10-rl-grad-clip` (no default); `--halt-k1` and `--halt-k2` (no default); `--r10-rl-init` + `-md5`; `--r10-rl-pool` / `-hold` / `-human` / `-row9` / `-row9-knots` / `-probe-tokens` / `-probe-base`, each with `-sha256`; `--r10-rl-probe-code`. Reused as they are: `--r10-label-*`, `--r10-metric-cache`, `--r10-pdm-code-dir`, `--lr`, `--warmup`, `--weight-decay`, `--ema-decay`, `--seed`, `--snapshot-steps`. **`--steps` = updates (1,422); `--batch` = clips per micro-step (16)** | every flag gets a G-DVB entry (sec. 4). A default of 0 or off is named in the argv |
| P0 | `_pin_r10rl(args)` beside `_pin_r10` (`:3347-3366`, called at `:10784`) | both directions. `--r10-rl` needs `--r10-rl-split`, `--refcv8`, `--v2-cache`, `--nt-token-table`, `--window-starts first`, every halt literal > 0, `--weight-decay 0`, `--r10-label-backend pdm` at launch. It forbids `--online-pdm-scorer`, `--init-from`, `--r8-train-only-map`, `--r10-bev-sem` and the other head levers. Any RL flag without `--r10-rl` is refused | refusal tests, both directions |
| B1 | build, at `:10784-10786` (before the data source `:10793`, so the gate's model capture sees it) | `_rlt.attach(model, args)`: `freeze_all_but_gen(model)` **once** (`refcv10_rl.py:76-82`); `model._r8_legal_row = True`; `model._r10rl_labeller` (no file read); `model._r10rl_cfg` (a frozen dataclass that refuses undeclared attributes, for G-HYG). **The eval build is a no-op except the split** (precedent `_r10_eval_build`, `refcv10_scorer.py:366`) | G-DVB: LEGAL stamp True; trainable set = literal gen list |
| B2 | data, after `:10895` | `_rlt.restrict_to_pool(ds, args)`: 91,042 tokens, sha256, hold guard. The resolver (`:3381`, today gated on R10-SCR's cfg) is opened to RL mode | count and sha refusals; a hold token is refused |
| B3 | init, a new branch beside `--init-from` (`:11727-11740`) | fresh out-dir: load `--r10-rl-init` (A1X-C EMA at 21,837, `{"model": …}` as `_save_ema_model` writes it, `:5964`), check md5, then `warm_start` + `verify_warm_start` (`refcv10_rl_resume.py:40-66`). Own `ckpt.pt`: the strict branch (`:11692-11693`). The R10-SCR/BEV/WPS/WPI warm branches (`:11666-11690`) must not trigger | step-0 identity: the split model reproduces A1X-C's fan bit for bit (KT-RL, P0) |
| B4 | after init or resume | `GenReference` **built from the init source's gen tensors, never from the live model after a resume.** Its sha256 goes into `ckpt.pt`, and a resume whose re-derived reference differs is refused | ⛔ built after `load_state_dict(ckpt.pt)`, it would re-anchor the KL at every relaunch. That is WP-RL A0's "no anchor to the start model" (DESIGN sec. 1) in a new costume. The refcv7 trainer saved its `base` for the same reason (`ddv2_rl_refcv7.py:720`) |
| O | `build_optimizer` (`:9635`), a branch like `_mof` (`:9659`); `assert_optimizer_matches_recipe` (`:9419`, `_mof` at `:9435`) | `AdamW([gen], lr=5e-5, weight_decay=0.0)`, one group `gen`. Schedule: `_lrs.make_sched` cosine, `--warmup 100`, `--steps 1422` | G-DVB: optimiser names = literal list; group wd = 0.0 |
| E | EMA, `:12242` | `WeightEMA(model, 0.998, exclude=<all but gen>)` (`_mof.ema_exclude_for` precedent). The shadow starts equal to A1X-C's gen | G-DVB: shadow keys = gen list |
| L | loop: branch before `model.train()` (`:12296`): `if _rlt.is_on(args): return _rlt.run(...)` | per micro-step: `next_train_batch` (same sampler and `_dpos`); eval forward under `capture_sampler_inputs` + `no_grad`; `reference_chain` over 149; `select_candidates`; `run_chain` with D1 offsets; submit 102 plans per clip; collect the previous micro-step's labels; mask; `r10rl_loss` (`refcv10_rl_loss.py:145`); `(total / 4).backward()`. Per update: drain the labels; pre-clip gen grad norm (K1); `clip_grad_norm_(gen, 2.0)` (the supervised loop hard-codes 10.0, `:12577`); `opt.step()`; EMA; K2 (`k2_out_of_box_share`, `ddv2_refcv10.py:598`); K3 (L2 distance to the reference); `halt_check_r10` (`:633`). Every micro-step asserts `trainable_names == gen list` (WP_A2 item 3: a `requires_grad` toggle moves outputs by about 2e-7). Seeds: exploration generator (seed, micro-step); candidate rng (seed, token) | the supervised `compute_losses_v3` is never called in RL mode |
| H | halt latch | on fire: `<out>/HALT.json` {rule, value, threshold, update, reason, verdict, run_hash, utc} + `STOP` (pattern `ddv2_rl_refcv7.py:776-780`). The landed supervisor latch reads `rule`/`value` and exits 8 (`stack/ops/sup_refcv7.sh:237-289`). The trainer refuses to start on an existing latch (`ddv2_rl_refcv7.py:638`). Rules: K1, K2, K3, K3-UNARMED, PACE, LABELS, FAIL-BUILD, K4-K6 | mutation: delete the write and the latch test must go RED |
| T | pace | `micro_step_s` = wall time between consecutive micro-step completions, including data and label waits. Logged per micro-step. PACE is judged at micro-step 1,200 (LITERALS row 4) | synthetic median 8.6 s fires only inside 200..1,200 |
| P | probe points, updates 284, 569, 853, 1,138, 1,422 | `--snapshot-steps` writes `ckpt_ema_<u>.pt` (`:12706-12711`; `{"model", "step", "kind"}`); the run's `config.json` carries `--r10-rl-split`. Then: close the labeller; subprocess `r10rl_probe.py --mode sample --chains off --full-fan` on the 1,000 probe tokens (bridge, batch 1, scene seed, so the noise is the same as the A1X-C base dump made before launch); subprocess `r10rl_inrun_probe.py` (new) applies K4-K6 (`stack/tanitad/rl/r10rl_probe_rules.py:45-95`) with the paired log-cluster CI and writes `probe_<u>.json` and, on fire, `HALT.json` (`halt_record`, `:90`); reopen the labeller. The GPU lock token goes by env, not argv. A resume past a probe point without its verdict is refused | PROBE-UNEVALUABLE fails closed |
| C | `ckpt.pt`, at update boundaries only | `model` (split), `opt` (gen only, so the zerograd gate's population is the gen list), `step` (= update), `data_pos.batch` (= 4 x update), `ema`, `rng` (+ the exploration generator), and an `r10rl` block: RL-argv run hash, reference sha256, init md5, the K1-K3 history tail, `micro_step_s`, label counters | G-CKPT round trip |
| M | `metrics.jsonl` | per micro-step: the keys of WP_A2 item 5, label latency and stall, `n_labelled`. Per update: lr, grad norm, K2, K3 | G-LIVE reads them |

**Not needed: no supervisor change.** The HALT latch has landed, and the probe runs inside the trainer process, so the one-shot `PAUSE_AT_STEP` (`sup_refcv7.sh:208-235`) stays untouched.

**Check `MILESTONES` (`:12706`)** before launch: a value ≤ 1,422 writes extra snapshots (harmless, but Thor disk).

---

## 4. What the gate needs

**Profile `r10rl`** = `refcv8-nt-x4c` (A1X-C's argv; the base of `_r10scr_profile`, `launch_gate.py:1237-1258`) with literals **replaced**, not added:

| item | value |
|---|---|
| replaced literals | `--lr 5e-5`, `--warmup 100`, `--steps 1422`, `--ema-decay 0.998`, `--weight-decay 0`, `--snapshot-steps 284,569,853,1138,1422`; `--init-from` dropped (RL init is its own). No A1X-C `ckpt.pt` is staged into `--out` |
| `required_values` | `--w-r10-rl 1.0`, `--r10-rl-kl-beta 0.04`, `--r10-rl-gamma 0.8`, `--r10-rl-dose D1`, `--r10-rl-groups 4`, `--r10-rl-k-top 16`, `--r10-rl-k-rand 4`, `--r10-rl-accum 4`, `--r10-rl-grad-clip 2.0`, `--batch 16`, `--seed 0`, `--r10-label-backend pdm`, `--r10-label-workers 10`, the six sha256 and the init md5 |
| `required_positive` | `--w-r10-rl`, `--halt-k1`, `--halt-k2`, `--r10-rl-kl-beta` (LITERALS row 5d) |
| `forbidden_values` | `--r10-label-backend synthetic` |
| open items (`_R10RL_*`, as `_R10S3_PREREG_BLOB` / `_R10S3_COST_CAP`, `:1493-1494`) | `R10RL-PREREG` (card blob); `R10RL-COST` (PI cap 8.5 s per micro-step, asked with the G-LIVE-measured pace); `R10RL-K12` (smoke literals); `R10RL-KTRL` (the KT-RL record) |
| overfit bindings | drop G-MAP-OVERFIT and G-BOX-OVERFIT (LITERALS row 7). Exempt from the re-add under `--map-hires on` (`:5462-5468`) only through the trainable-literal check |

**G-DVB entries** (`stack/tanitad/train/declared_vs_built.py` `register`, pattern `refcv10_scorer.py:342-404`):
* every flag in F, against the built config object;
* **trainable set = a pinned literal gen list** (`refcv10_rl.check_trainable`, `:95`): optimiser names, `requires_grad` names and EMA shadow keys;
* `rl_rank` present and frozen, and the confidence reading `rank` (WP-A1 isolation);
* `_r8_legal_row is True` in RL mode;
* optimiser: one group, wd 0.0, lr literal.

The `elsewhere` reason entries for the file and sha flags follow the R10-SCR precedent (`refcv10_scorer.py:399-404`). **`lever_attach_needles`:**
* `--r10-rl` → `_rlt.run(` and `_rlt.attach(model, args)`;
* `--r10-rl-split` → `cfg.core.decoder.r10_rl_split = bool(getattr(args, "r10_rl_split", False))` (`:645`).

**G-LIVE.** `declared_terms` (`launch_gate.py:6315-6347`) always demands the planner terms `loss, traj, cls` (`:6291`), plus every supervised weight that A1X-C's argv makes positive. RL mode produces neither.
* Add an RL switch with the perception-rig precedent (`RIG_LIVE` / `RIG_ABSENT`, `:6295-6313`): under `--r10-rl`, the live set is `loss, r10_rl, r10_rl_kl, r10_rl_frac_admitted, r10_rl_n_labelled`.
* Every supervised term must be ABSENT (`traj`, `cls`, `u0`, `agent*`, `box3d*`, `map*`, `r8_*`, `tac_*`, `r10_scorer`).
* `w_r10_rl` goes into `LIVE_WEIGHT_RULES` (exhaustive over `REFC_WEIGHT_GATES`, `refc_v3_train.py:2879`).
* `run_smoke` (`:6795`) observes `compute_losses_v3` today. It must also wrap `_rlt.micro_step`.
* Gradient: non-zero on every gen tensor. **Exactly 0.0 and bit-unchanged after the smoke** on three named frozen tensors (one trunk, one `layers.2`, one `rl_rank`), with the `map_only` frozen record (`:6808-6818`) as the pattern.
* The smoke uses the real labeller and runs 3 updates (12 micro-steps), so it also measures the pace for the PI's cost approval.

**G-EVAL, G-CKPT, G-CLOCK.**
* G-EVAL: the loader builds the split model with no trainer objects (WP-A1 real-loader test).
* G-CKPT: round trip of the C row, including the reference sha256.
* G-CLOCK: whether it reads NAVSIM caches for this profile is UNVERIFIED (`PILOT_READINESS.md` sec. 3). The label/fan sha identity is the label-time proof.

**Deliberate-regression arms (each must FAIL the gate):**
1. confidence re-attached to gen;
2. wd > 0;
3. TTC dropped from the veto;
4. `phi` dropped (`R10RL_BIND_MUTATE=drop_phi`);
5. `--w-r10-rl` absent;
6. the loss/backward line deleted in a trainer copy;
7. **LEGAL stamp removed**;
8. **GenReference built after the resume**;
9. one map tensor trainable (row 7);
10. a halt literal 0;
11. `REFCV10_LAB_MUTATE=stale`;
12. **unlabelled clip left unmasked**.

Arms 7, 8 and 12 are new in this note.

---

## 5. Packages and order (one agent, ~150k context, dev-box CPU, tiny refcv8-type rig + synthetic labeller)

| WP | owns | tests (CPU) | size (ESTIMATED) |
|---|---|---|---|
| **B1** micro-step + data | `refcv10_rl_train.py` (config, pool / hold / human / row-9 readers, 102-plan layout, async labeller, mask, `micro_step`) | micro-step on the tiny rig; all-masked = 0.0; sha refusals; layout pin; card controls 1-5 through the micro-step | 1 session |
| **B2** trainer mode | `refc_v3_train.py` hooks F, P0, B1-B4, O, E, L, H, T, C, M | argv→loss reachability per flag; `--w-r10-rl 0`: gen grads exactly 0.0; 50 updates at weight 0: parameter change exactly 0.0; KL < 1e-6 at step 0; latch and resume refusal; resume keeps the reference; mutation of the loss line → RED | 2 sessions |
| **B3** in-run probe | `r10rl_inrun_probe.py`, call point P, the A1X-C base-dump step | K4-K6 on synthetic dumps; PROBE-UNEVALUABLE; HALT body read by `sup_refcv7.sh` | 1 session |
| **B4** gate | `launch_gate.py` profile, G-DVB entries, G-LIVE switch, 12 arms, `stack/ops/runs.d/nt-r10rl-s0.argv.json`; **all** `test_launch_gate*.py` (a pin edit moves fingerprints) | per-flag removal refuses; arms FAIL | 1-2 sessions |
| **B5** Thor kit | `r10rl_prelaunch.sh` (GPU lock as `r10s3_prelaunch.sh`), KT-RL script, 40-update zero-lr smoke tool (K1, K2), row-9 knots builder | dry modes on CPU | 1 session |

**Order.** B1 → B2 → (B3 ∥ B4) → B5. Then on Thor, each step under the PI's go:
1. KT-RL, about 10 min (ESTIMATED);
2. the zero-lr smoke, about 16 min plus build (LITERALS);
3. G-LIVE and the mint;
4. the pilot.

Total: **6-7 sessions**.

---

## 6. Open items this note found (for the MM)

1. **KT-RL must pass** before the smoke. It covers the LEGAL rows, the nav token source and the perception grid.
2. **Row-9 bar.** Precompute A1X-C's deployed pick knots for the 410 clips and score them in the same call. The alternative, a precomputed PDMS, is weaker on "same call".
3. **Which weights the in-run probes read**, EMA or raw. I recommend EMA, which is also what the verdict reads.
4. **"A1X-C's own rank key"** (DESIGN sec. 5.1): this note reads it as the **current** model's key, because the `rank` copy reads gen's pass-1 plan. A literal reading would need a second forward per micro-step.
5. **DataLoader under RL.** A1X-C's joins (agents, 3D boxes, map GT, v9) still load per item. They feed 16 items per about 5.5 s instead of 9 s, beside 10 label workers. This is unmeasured: watch the stall in the smoke.
