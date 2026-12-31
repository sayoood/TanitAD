# TanitAD — MODEL REGISTRY

> **Purpose (Sayed, 2026-07-20):** *"be able to reconstruct any of our major model versions from a code
> point of view and from a documentation point of view."*
>
> **The acceptance test for every row below:** a reader with this repo + the pods can rebuild that exact
> model — architecture, params, training command, data, code state — and knows what it scored and why it
> exists. Where that chain is broken, the row says so in a **RECONSTRUCTION RISK** block rather than
> pretending.
>
> **Compiled:** 2026-07-20 · **Method:** every architecture fact read from `stack/tanitad/` source; every
> training command read from the run's own `config.json` / run-manifest / live `ps` on the pod; every ADE
> read from the raw eval JSON on `tanitad-eval`, not from prose. Pods were read-only.
>
> Companion docs: `Project Steering/PROGRAM_OVERVIEW.md` (whole-program briefing) · `DECISIONS.md` (ADR
> log) · `TanitAD Research Lab/HYPOTHESIS_LEDGER.md` (H-numbers) · `Paper/TANITAD_PAPER.md`.

**Verification legend**

| Mark | Meaning |
|---|---|
| ✅ | Verified this session against source / run config / raw result JSON |
| ⚠️ | Verified but carries a caveat stated inline |
| 🟥 **UNVERIFIED** | Could not be confirmed from a primary artifact — do not rely on it for a rebuild |

---

## 0. Shared substrate — true for every row unless a row overrides it

### 0.1 Training corpus and parity

| Item | Value | Source |
|---|---|---|
| Corpus | **NVIDIA PhysicalAI-AV**, front-wide camera, **2,376 episodes** (train split only) | run logs (`[refa+] … 2376 eps / 406099 windows`), cache-guard `(2376 files)` ✅ |
| Strict-parity build key | **`physicalai-train-e438721ae894`** | `/workspace/data/physicalai_phase0/PARITY_OK`; `refb_pipeline.sh: EXPECT_KEY`; `stack/tanitad/lake/filtering.py:60 STRICT_PARITY_BUILD_KEY` ✅ |
| Corrupt-clip skip-hash | **`f09e44db`** — 24 corrupt front-wide clips excluded | `stack/tanitad/lake/filtering.py:59 PARITY_SKIP_KEY`; `TANITDATASET_V1_STRATEGY.md` ✅ |
| Cache paths | pod1/pod2 `/workspace/data/physicalai_phase0/_epcache` · pod3 `/workspace/pai_epcache` | run configs ✅ |
| Episode contract | `ep_*.pt` per episode: `frames_u8 [T,9,256,256] uint8` (3 RGB frames at 100 ms spacing, channel-stacked — D-015), `actions [T,2]` = (steer, accel), `poses [T,4]` = (x, y, yaw, v) | `taniteval/registry.py` CORPORA note; `stack/tanitad/data/` ✅ |
| Rebuild-from-origin | `stack/scripts/build_pai_cache.py`, `stack/scripts/physicalai_r0.py fetch-camera`, `stack/scripts/rebuild_pai_rolling.py --expect-key e438721ae894 --skip-idx …`; full chained supervisor at `/workspace/refb_pipeline.sh` (pod1) | ✅ |
| Parity gate | `refb_pipeline.sh` refuses to launch training unless the build reproduces `EXPECT_KEY` with zero per-clip-intrinsics fallbacks and no disk-guard firing | ✅ |

**Known data caveat (memory-of-record):** PhysicalAI front-wide contains **two camera rigs** (cy ≈ 543 rig A,
cy ≈ 755 rig B). The phase-0 cache crops around the per-clip principal point. Any rebuild that uses a
geometric-center crop will be ~215 px off for rig B. ⚠️

#### 0.1.1 ⚠️ NAMED REGIME BOUNDARY — the steer-label wheelbase (option B, PI-approved 2026-07-26)

**Two label regimes exist. They are NEVER comparable, and no paired test may cross this line.**

| regime | steer label | cache-key contribution | who is in it |
|---|---|---|---|
| **`const2p9`** (LEGACY) | `atan(2.9 · κ)` for every clip | **none** — `e438721ae894` keeps its exact current meaning | **every arm, cache and published number in this registry** |
| **`per_clip_v1`** (CORRECTED) | `atan(L_clip · κ)`, `L_clip` joined per clip from the dataset's own `calibration/vehicle_dimensions` | adds `wheelbase_mode`, so a corrected cache **cannot collide** with a legacy one | new arms only, from 2026-07-26 |

**Why the boundary exists.** `WHEELBASE = 2.9` is an approximation, not a platform fact — **no Hyperion
platform in this corpus has a 2.9 m wheelbase.** MEASURED over the 197 chunks the parity corpus draws
from: **2.730 (47.0 %, the mode) · 2.850 (1.8 %) · 3.135 (13.9 %) · 3.165 (25.5 %) · 3.216 (11.8 %)**,
clip-mean **2.9568 m** ⇒ **98.2 % of clips carry a >5 % error**, and the populations are geographically
coherent (`I(wheelbase; country) = 0.769` of `H = 1.880` bits; the 2.85 m slice is **100 % United States**).

**What it does NOT change — the parity statement.** Option B is **fix-forward only**. It changes **no**
existing cache, **no** existing arm and **no** published number. **It does not re-select episodes**: the
cache key hashes the *ordered clip-id list* plus build params, and the clip list is untouched — the fix
alters label VALUES for future builds only. `e438721ae894` (2,376 episodes, skip-hash `f09e44db`) is
bit-identical, enforced in code by `physicalai.label_params()` returning `{}` for the legacy regime and
asserted by `stack/tests/test_wheelbase_regime.py`.

**Measured size of the defect** (input-side bound on flagship-v1, paired episode-cluster bootstrap,
B = 2000, 881 windows / 40 val episodes): ADE **+0.00560 [+0.00070, +0.01130]** m (**+1.31 %**,
CI-separated) — but **cross-track@2s 0.2742 → 0.2977 m, +8.6 % relative**, which is the largest honest
statement of its size. A re-baseline (option A) was rejected at **~53 A40-days** to move numbers by
**9.3 % of their own CI half-width**. Full measurement:
`…/incoming/2026-07-26-wheelbase-impact/WHEELBASE_IMPACT.md`; execution:
`…/incoming/2026-07-26-trafficsim-wheelbase/TRAFFICSIM_WHEELBASE.md`.

⚠️ **Related, and NOT the same constant:** `taniteval/closedloop.py` mints and integrates steer at
**2.7 m**. The closed-loop *path* is wheelbase-invariant (it cancels), but the action *fed to the model*
is 2.7-derived while the model trained on 2.9 — a **+7.41 % train/serve skew**, open-loop cost
**+0.0026 [−0.0006, +0.0062]** (not separated). Documented in code, **not** silently changed, because
aligning it would move every future closed-loop number. **Open PI decision.**

### 0.2 REF-A feature cache (frozen-encoder arms only)

| Item | Value |
|---|---|
| Path (pod3) | `/root/phase0_dinofeats/` → `physicalai-train-e438721ae894-dinov2-b14`, `physicalai-val-0c5f7dac3b11-dinov2-b14` ✅ |
| `META.json` | `{"encoder":"dinov2-b14","size":224,"grid":"16x16","dim":768,"note":"latest-frame features; 3-frame windows reconstructed at train time from consecutive rows"}` ✅ |
| Builder | `stack/scripts/dino_precompute.py` — tries `facebook/dinov3-vitb16-pretrain-lvd1689m` (gated) first, **falls back to `dinov2_vitb14` via torch.hub** and records which ran. Phase-0 ran the **fallback**. ✅ |
| I-JEPA variant | `/workspace/tmp/ijepa_feats` (pod3), `d_dino=1280`, frozen I-JEPA ViT-H/14 ✅ |
| 320-ep variant | `/workspace/tmp/dino_feats_320` (pod3), `d_dino=768` ✅ |

### 0.3 Evaluation substrate — **TanitEval**

| Item | Value |
|---|---|
| Location | `/root/taniteval/` on **`tanitad-eval`** (A40). **NOT in this repo.** ✅ |
| Val set | `physicalai-val-0c5f7dac3b11` — **40 episodes → 881 windows**, episode-disjoint from train ✅ |
| Protocol | window 8, stride 8, K = 20 steps @ 10 Hz, waypoints `[5,10,15,20]` = 0.5/1/1.5/2 s, metric-BEV ego frame, `nav=follow`, operative step **intent-free** ✅ |
| Statistic | 🟥 **`heldout` = `overlapping_holdout_se` — DEPRECATED, and BOTH its mean and its interval are defective.** *(This row read "**8-split episode-disjoint jackknife**" until 2026-07-26 — a **retracted label**, corrected in §6 1,300 lines below but not here, so every reader who stopped at §0.3 inherited it.)* `val_frac 0.2`, 8 **overlapping** random holdouts: the interval is **1.107–3.100× too narrow** and the "mean" is a **mean-of-split-means** that shifts the point estimate **−6.67 % to +11.69 %, bidirectionally** (27 dumps = 25 distinct arms — C126). **Decision-grade = `full_set` mean + `taniteval/ci.py` episode-cluster bootstrap; paired for two arms.** Both are published; they differ. **Always name which — and never decide on `heldout`.** |
| Trivial floor | **CV ADE@2s = 0.8248 heldout / 0.8377 full-set**; CTRV oracle 0.523; best-of-3 kinematic floor 0.5005; learned ego-status (no-vision) ceiling 0.5735 ✅ |
| Invocation | `python3 -m taniteval.runner run --model <key> --episodes 40` → `results/<key>.json`; also `ab`, `imagination`, `hierarchy`, `report`; `python3 -m taniteval.closedloop --arm <key>`; `python3 -m taniteval.planner_p2 --arm <key>` ✅ |
| Model registry | `/root/taniteval/taniteval/registry.py` — the mapping from arm key → checkpoint path → arch flags. **This file is the eval-side twin of this document.** ✅ |

> 🟥 **RECONSTRUCTION RISK — TanitEval is uncommitted.** Every headline ADE in this registry was produced
> by code that exists only on `tanitad-eval:/root/taniteval`. If that pod is lost, the numbers become
> unreproducible even though the checkpoints survive. The in-repo evaluators
> (`stack/scripts/evaluate_checkpoint.py`, `eval_grounded_rollout_4b.py`, `eval_metric_rollout.py`,
> `compare_arms.py`) implement the **older camera-frame D1/D2/D3 gate**, which is *not* the same metric —
> `LEADERBOARD.md`'s newest row is still camera-frame ADE@1s @27k and is stale.

### 0.4 In-repo reference implementations (the code side of the acceptance test)

| Component | File |
|---|---|
| All flagship/REF-A architecture presets | `stack/tanitad/config.py` |
| 4-brain assembly (encoder → operative → tactical → strategic + grounding) | `stack/tanitad/models/fourbrain.py` |
| Flagship loss + grounding + `v0` speed channel | `stack/tanitad/train/flagship_losses.py` (`v0 = pose_last[:,3]/10.0`, **SPEED_SCALE = 10.0**) ✅ |
| REF-A frozen-DINO adapter + predictor | `stack/tanitad/refs/refa.py`, `stack/experiments/reset-speed4b/refa_plus.py` |
| REF-B end-to-end BC stack | `stack/tanitad/refs/refb.py` |
| REF-C anchored-diffusion stack | `stack/tanitad/refs/refc.py` |
| Label derivation (maneuver / nav / route / path targets, v1 + v2) | `stack/scripts/refb_labels.py` |
| Trainers | `stack/scripts/train_flagship4b.py`, `refa_train.py`, `refa_train4b.py`, `refb_train.py`, `refc_train.py`, `stack/experiments/reset-speed4b/refa_train_plus.py` |

---

## 1. FLAGSHIP — 4-brain latent world model, trained ViT encoder

All five versions share `--config flagship4b` → `flagship4b_config()` (`stack/tanitad/config.py:307`):

```
encoder            ViT  in_ch 9, 256 px, patch 16 → 16×16 grid, d768 × depth 12, 12 heads, grad-ckpt
operative pred     d768 × depth 10, 12 heads, window 8, horizons (1,2,4), residual, change-weighted
tactical_pred      d512 × depth 6,  8 heads, window 8, horizons (8,16)
tactical_policy    d512 × depth 6,  8 heads, 5 maneuvers, wp (5,10,15,20), d_intent 256, cadence 5
strategic_policy   d384 × depth 4,  6 heads, 4 nav cmds, d_cmd 128, d_ctx 256, n_route 3, cadence 20
readout            spatial grid 4×4, d_readout 128  →  state_dim 2048   (A7: never global-pool)
h15 imagination    enabled, mask_prob 0.5, weight 0.5, depth 3, observed_weight 0.1
loss               SIGReg n_slices 512, β 1.0, w 0.1, free_dims 64 · pred 1.0 · inv_dyn 0.5
optimizer          AdamW lr 3e-4, wd 0.05, betas (0.9, 0.95), warmup 2000, cosine
```

Conditioning flow: `strategic ctx --FiLM--> tactical --intent FiLM--> operative predictor`.
Grounding heads live **outside** the model (separate ckpt keys) so a vanilla `WorldModel` still loads a
4b checkpoint.

---

### 1.1 flagship-v1 **no-speed** — `flagship4b-phase0-30k` ⚠️ *(commonly mistaken for "the deployed v1")*

| Field | Value |
|---|---|
| **Status** | **SUPERSEDED** — killed by the 2026-07-14 speed reset at step **22,950**; retained as the causal ablation control |
| **Location** | 🔴 **`tanitad-pod2` IS TERMINATED.** The run dir `/workspace/experiments/flagship4b-phase0-30k/` went with it, and it is **absent from pod4's rescue dump** (MEASURED 2026-08-03, read-only `ls /workspace/rescue/experiments/`). **Reachable copies — of `ckpt.pt` ONLY:** (a) dev box `_pod_backup/pod2-2026-08-03/ckpts/` file `flagship4b-phase0-30k_ckpt.pt`, **3 302 176 350 B**, md5 `74be81035699c362e2fd0e5197880506` (per `_pod_backup/pod2-2026-08-03/ckpts/BACKUP_LOG.txt`) — ⚠️ **git-ignored by `.gitignore:48`, so it is NOT in the repo and one disk failure ends it**; (b) HF `Sayood/tanitad-flagship-4b-phase0`. ⛔ **`config.json`, `train_log.jsonl` and the per-gate JSONs have no reachable copy.** |
| **⛔ UNRESOLVED citation** | This row used to cite `gate_step{1k,5k,10k}.json`, which is wrong twice over: a **shell brace expansion names no file**, and the stem is wrong as well. MEASURED 2026-08-03 from the emitters — `stack/scripts/watch_gates.py:213` and `stack/scripts/evaluate_checkpoint.py:201` both write `f"gates_step{step}.json"` — so the real name is **gates_step<full-integer>.json** (plural `gates`, no `k` abbreviation), and **no `gate_step*` writer exists anywhere in the tree**. ⛔ **I did not rewrite it to a guess**: the host is terminated and the dir is not in the rescue dump, so neither the filenames nor the gate steps can be verified, and a confidently wrong citation is worse than an obviously broken one. Tracked as the single `unresolved` entry in `tools/registry_paths_allow.json`; resolving it means finding the run dir, then lowering that file's `max_unresolved`. |
| **Distinguishing flags** | `speed_input=false`, `action_dim=2`, `jerk_weight=0.0`, `aux_accel=false`, `rollout_k=4` |
| **Params (from run config)** | encoder 87,121,280 · operative 96,607,490 · tactical_pred 26,534,912 · tactical_policy 22,736,141 · strategic_policy 8,385,027 · h15 22,055,683 · grounding_heads 13,432,338 → **total_model 263,440,533 / trainable 276,872,871** ✅ |
| **Data** | `physicalai-train-e438721ae894`, skip-hash `f09e44db`, cache `/workspace/data/physicalai_phase0/_epcache` |
| **Exact command** | run manifest `/workspace/ops/runs.d/flagship-phase0.env.disabled`:<br>`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u scripts/train_flagship4b.py --data cached --cache-dirs /workspace/data/physicalai_phase0/_epcache --config flagship4b --sigreg-free-dims 64 --rollout-k 4 --steps 30000 --batch-size 16 --accum 4 --grad-checkpoint --lr 3e-4 --warmup 2000 --ckpt-every 1000 --log-every 50 --workers 4 --guard-limit-gb 45 --out /workspace/experiments/flagship4b-phase0-30k` ✅ |
| **Code state** | `stack/scripts/train_flagship4b.py` with **no** optional flags; pod tree at `main@0f93b98`. Reconstructible from the repo. |
| **Results** (TanitEval key `flagship-nospeed`, ckpt ≈22k) | ADE@2s **2.9176 ± 0.3558** heldout / **3.0175** full-set · FDE@2s 4.9395 · miss@2m 0.7395 · **does not beat CV** ✅ |
| **HF** | `Sayood/tanitad-flagship-4b-phase0` (gated, public+manual) |
| **Why it matters** | It is the *causal control* for the speed fix: identical architecture and data, only `speed_input` differs → 2.918 vs 0.452. Do not delete. |

---

### 1.2 flagship-v1 **speed+jerk** — `flagship4b-speedjerk-30k` — ⭐ **THE DEPLOYED MODEL**

| Field | Value |
|---|---|
| **Status** | ✅ **DEPLOYED / operative arm.** `summary.json`: `done: true, final_step: 29999, wallclock_s: 191206.2` (~53 h A40) |
| **Location** | `tanitad-pod2:/workspace/experiments/flagship4b-speedjerk-30k/` · eval copy `tanitad-eval:/root/models/flagship-30k/ckpt.pt` |
| **TanitEval keys** | `flagship-30k` (step 29999 FINAL) · `flagship-speed` (19k relay ckpt, same run) |
| **Distinguishing flags** | `--speed-input --jerk-weight 0.02 --aux-accel`, `rollout_k=4`, `action_dim=3` |
| **The speed channel (the single most important reconstruction detail)** | `v0 = poses[t,3] / 10.0` appended as the **3rd action channel** to both `actions` and `future_actions` in `stack/tanitad/train/flagship_losses.py:228`. **SPEED_SCALE = 10.0** — this constant is a hard contract with `eval_grounded_rollout_4b_speed.py`; get it wrong and the checkpoint decodes garbage. ✅ |
| **Params** | encoder 87,121,280 · operative 96,609,283 · tactical_pred 26,535,424 · tactical_policy 22,736,141 · strategic_policy 8,385,027 · h15 22,055,683 · grounding 13,432,338 · aux_accel 528,897 → **total_model 263,442,838 / trainable 277,404,073** ✅ |
| **Data** | identical to §1.1 (strict parity) |
| **Exact command** | run manifest `/workspace/ops/runs.d/flagship-speed.env`:<br>`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u scripts/train_flagship4b.py --data cached --cache-dirs /workspace/data/physicalai_phase0/_epcache --config flagship4b --sigreg-free-dims 64 --rollout-k 4 --steps 30000 --batch-size 16 --accum 4 --grad-checkpoint --lr 3e-4 --warmup 2000 --ckpt-every 1000 --log-every 50 --workers 4 --guard-limit-gb 45 --speed-input --jerk-weight 0.02 --aux-accel --out /workspace/experiments/flagship4b-speedjerk-30k` ✅ |
| **Code state** | ⚠️ The v1 run trained with a **pod-side trainer that was never committed at the time** (noted in the 2026-07-18 review). The `--speed-input` flag was subsequently committed to `stack/scripts/train_flagship4b.py` (`config.py:211 speed_input`, `train_flagship4b.py:525`) so a rebuild from HEAD is now possible. `--jerk-weight` / `--aux-accel` are **not** in the committed `train_flagship4b.py` arg list — see risk block. |
| **HF** | `Sayood/tanitad-flagship-4b-speedjerk` (gated-manual). Also pushed 07-16 mid-run as `Sayood/flagship-4b-phase0` / `Sayood/tanitad-flagship-4b-phase0` |

**Results — step 29999 (`flagship-30k`), 881 windows** ✅ *(read from `results/flagship-30k.json`)*

| Metric | heldout mean ± CI95 | full-set |
|---|---|---|
| ADE@0.5s | 0.0762 ± 0.0046 | — |
| ADE@1s | 0.1584 ± 0.0149 | — |
| ADE@1.5s | 0.2883 ± 0.0227 | — |
| **ADE@2s (`ade_0_2s`)** ⚠️ **= `wm_fidelity_ade_2s` — a WORLD-MODEL FIDELITY number, NOT a planning number** | **0.4522 ± 0.0312** | **0.4271** |
| FDE@2s | 0.9437 ± 0.0630 | — |
| miss@2m | 0.0602 ± 0.0121 | — |

⛔ **WHAT THIS ROW MEASURES — verified in code 2026-07-27, and it is NOT what it has repeatedly been
quoted as.** `taniteval/rollout.py:170` sets **`actions_source="expert_future"`** and `:174` names the
metric **`wm_fidelity_ade_2s`**. ⇒ **the model is HANDED THE EXPERT'S TRUE FUTURE ACTIONS and asked
only to roll them out.** `0.4271` therefore measures **how well v1's world model integrates known
actions**, not how well anything *chooses* them.

⚠️ **CONSEQUENCE: `0.4271` IS NOT A PLANNING BAR AND MUST NOT BE USED AS ONE.** A selector that must
*choose* actions is not expected to beat a world model that was *given* them — that bar is closer to
an oracle than to a baseline, which is part of why nothing in the program has cleared it. *(Flagged
independently by two streams on 2026-07-26 and 2026-07-27; it had already propagated into `V5_PLAN.md`'s
STRONG bar and into several agent briefs, mine included. The legitimate same-surface bar is the
in-sample re-scoring ceiling **0.4907**.)*

⚠️ **AND `0.4907` CARRIES ITS OWN DEPLOYMENT TAG — added 2026-07-27, because it is being quoted
against 600-episode numbers.** **`0.4907` is an 881-window / 40-episode number** (the canonical val
deployment, the same surface as `0.4271`), on which the `a0` as-trained reference reads **0.4714**.
**MEASURED** — `…/incoming/2026-07-26-bar-a-selector/raw/bar_a_produced.json`:
`in_sample_ceiling.ce.ade_0_2s_in_sample = 0.4907`, `_cache.n_eval_windows = 881`,
`_cache.n_episodes = 40`, `_goal_mode "produced"`, `_ckpt_step 29999` — i.e. an **IN-SAMPLE** ceiling
(*"fit and scored on the same windows … NOT deployable, NOT a generalization number"*, the artifact's
own `_read`) over the **frozen** produced-surface fan of `flagship-v4-fromscratch` @ 29 999 (§1.5.5).
`0.4714` = REF-C-XL's full-set `ade_0_2s` on that same deployment (§1.5's v1.6 table, row *ADE@2s
full-set*). ⛔ **The 600-episode panels are a DIFFERENT deployment** — 13 198 windows / 600 episode
clusters, where the same `a0` reads **0.5015** (`…/incoming/2026-07-28-egoal-4-joint/raw/e4_summary.json`,
`deployment.a0_as_trained`). **A 0.4907-vs-600-episode comparison is cross-deployment and is not a
result**, by the same rule that forbids substituting v1's 600-ep 0.4108 for its 0.4271 (§1.2a).

Clears every trivial bar on the same 881 windows: best-of-3 kinematic floor 0.5005 · CTRV oracle 0.523 ·
no-vision ego-status ceiling 0.5735 · CV 0.8248 heldout / **0.8377 full-set**.
⚠️ **Read this comparison LIKE-FOR-LIKE (noted 2026-07-26).** The three bars are **full-set means by
construction** (`bench.py:511`, `:558`) while `0.4522` is a split-mean — so the row as originally written
compared two different estimators. On the full set the verdict **survives unchanged: 0.4271 vs
0.5005 / 0.523 / 0.5735 / 0.8377.**

#### 1.2a ⭐ v1's TWO val DEPLOYMENTS — added 2026-07-26. **Two rows, never one number.**

`flagship-30k` now has a reference on the **600-episode** clean val as well as the canonical 40. The
600 build is a strict **order-preserving superset** of the 40 (`published40[i] == val600[i]` for every
`i ∈ [0,39]`, MEASURED — `…/2026-07-26-pod2-eval-host/artifacts/prefix_disjointness_result.json`), so
parity is not violated. **The two numbers are still not interchangeable**, and both are recorded here so
nobody has to choose which one "the" v1 number is.

| deployment | `ade_0_2s` **full-set mean** | **episode-cluster bootstrap** CI95 (B = 2000, unit = val episode) | n windows | **n episode clusters** | CV floor on the SAME deployment | paired Δ vs CV | artifact |
|---|---|---|---:|---:|---|---|---|
| **40 eps — CANONICAL** (`--episodes 40`) | **0.4271** | **[0.3675, 0.4871]** hw 0.0299 | 881 | **40** | **0.8377** | +0.4106 [+0.2050, +0.6240] ✅ sep | `taniteval/results/driving_flagship-30k.json` · re-run `…/2026-07-26-pod2-eval-host/artifacts/RESULT_v1_40ep_preflight.json` |
| ⭐ **600 eps — NEW, NOT a correction** (`--episodes 600`) | **0.4108** | **[0.3956, 0.4273]** hw 0.0159 | **13 198** | **600** | ⚠️ **0.6917** | +0.2809 [+0.2457, +0.3142] ✅ sep | `…/2026-07-26-pod2-eval-host/artifacts/RESULT_v1_600ep.json` |

> ⛔ **THE 600-EPISODE NUMBER IS NOT A CORRECTION TO 0.4271 AND MUST NEVER BE SUBSTITUTED FOR IT.**
> It is a **different deployment**, and the reason is measurable rather than stylistic: **the 600 is an
> EASIER corpus.** The trivial CV floor moves **0.8377 → 0.6917**, i.e. the 560 added episodes are on
> average *more predictable* than the published 40. v1's margin over the floor therefore **falls**
> (paired Δ **+0.4106 → +0.2809**) even though its absolute ADE improves. **A 40-vs-600 delta is
> confounded by corpus composition and is not a model result.**
>
> **Rules, binding:**
> 1. **Never mix.** Every arm in a comparison must be on the *same* deployment. The §5 leaderboard is the
>    **40-episode / 881-window** table; `0.4108` may not appear in it, and no arm's 40-episode number may
>    be compared to another arm's 600-episode number.
> 2. **Always quote n as BOTH counts** — windows *and* episode clusters. The episode cluster is the
>    resampling unit; stride changes windows by up to **×5.9** and clusters by **exactly 0**
>    (MEASURED, `…/2026-07-26-pod2-eval-host/artifacts/horizon_analysis.json`).
> 3. **Estimator named on every interval:** `episode_cluster_bootstrap` (`taniteval/ci.py`) B = 2000,
>    paired form for any two arms on shared windows. The `legacy_overlapping_holdout_se` block in both
>    JSONs is **not quoted here and must not be**.
>
> ⭐ **What the 600 buys, MEASURED not projected:** the CI half-width shrinks **×2.8–3.9 (mean ≈ 3.4)**
> across eight open-loop metrics, against the **×3.87** that `√15` predicts. One driving-panel verdict
> flips on power alone — `along_track_vs_cv` goes δ 0.2543 **[−0.0278, +0.5304] "tie"** at 40 to
> δ 0.2525 **[+0.1926, +0.3104] "model wins, separated"** at 600, with the point estimate moving **0.7 %**.
> ⚠️ **Consequence for this registry: any verdict here that rests on a 40-episode "not separated" is
> UNPOWERED, not refuted.** (`…/2026-07-26-pod2-eval-host/artifacts/v1_40_vs_600.json`.)
>
> Both rows are `wm_fidelity_ade_2s` under `pc2` — the scored pass does not traverse the hierarchy
> (`actions_source=expert_future`). Same protocol on both, which is why they are comparable *to each
> other* in kind, and not in value.

**Strata — skill-vs-floor** (model ÷ per-stratum floor; <1 beats floor): straights **1.032** · gentle
**0.679** · sharp **0.599** · **high-speed top decile 1.785 ← the one open weakness.**

**Failure signature (`pathspeed.py`, 2 s):** long-RMSE 1.04 m / lat-RMSE 0.36 m → **89 % of squared error is
longitudinal**; speed bias **+0.19 m/s**; along-track overshoot +0.38 m; speed-decoupled cross-track only
0.10 m. At high speed: speed over-prediction **+0.66 m/s**, long-RMSE 1.38 m vs CTRV 0.077 m.
**Interpretation: the residual is a longitudinal/speed problem, not a geometry problem.**

**Genuine-prediction (causal) panel:** on high-CTRV-divergence windows it beats the CTRV *oracle* by
+0.796 m on 94 % of them; mean-replacing the scene inverts this to −0.529 m → **vision effect +1.325 m,
CI [+1.04, +1.64]** (CI-separated). Upcoming-curvature decode R² 0.254 vs 0.031 ego-only.

**OOD:** physicalai (in-dist) 0.427 vs floor 0.523, win 49.7 % ✅ | comma2k19 0.849 vs floor 0.372, win
17.5 % ✗ | cosmos 0.583 vs 0.358, win 29.4 % ✗. **Generalization is the open gap.**

**Self-action OPEN loop (imagination-in-the-loop, no renderer — ⛔ re-labelled 2026-09-02, this is NOT closed loop):** closed_bike ADE@2s **1.7318** [1.5707, 1.9070]
(episode-cluster bootstrap, 881 win / 40 ep), FDE **3.6190** [3.2453, 4.0215], divergence >5 m **23.50 %**
[16.80 %, 30.27 %]. Open-loop **0.4271** → closed-loop **1.7318** (**4.05×**): **open-loop does not
predict closed-loop.**

> ✅ **THE 2026-08-03 "estimator NOT STATED" FLAG IS ANSWERED AND CLOSED — 2026-08-17.** It was
> `overlapping_holdout_se`, the banned estimator. This line previously read *"1.685 ± 0.098 … FDE 3.530,
> divergence >5 m 22.2 %"*; **all three were legacy `heldout` split-means**, and all three are corrected
> above. MEASURED from `…/incoming/2026-07-26-closedloop-artifact-rerun/closedloop_flagship-30k.CORRECTED.json`
> (`cluster_bootstrap.model` vs `legacy_overlapping_holdout_se.heldout.closed_bike`):
>
> | | superseded `heldout ± overlapping_holdout_se` (BANNED) | **decision-grade full_set [episode-cluster bootstrap]** | point shift | CI too narrow by |
> |---|---|---|---|---|
> | ADE@2s | *1.6852 ± 0.0977* | **1.7318** [1.5707, 1.9070] | **−2.69 %** | **1.722×** |
> | FDE@2s | *3.5296 ± 0.2548* | **3.6190** [3.2453, 4.0215] | **−2.47 %** | **1.523×** |
> | divergence >5 m | *0.2216 ± 0.0431* | **0.2350** [0.1680, 0.3027] | **−5.70 %** | **1.564×** |
>
> ⭐ **All three moved the same direction: the closed-loop failure was UNDERSTATED.** ⚠️ **And 1.6852 is
> exactly the number that became the `G4_pass` threshold** (§5) — a legacy split-mean promoted to a gate
> bar, making the old gate 2.69 % *harder* than the honest one. The open-loop→closed-loop degradation
> ratio also sharpens from 3.73× to **4.05×**.

**Efficiency — TWO DIFFERENT TICKS. Neither may be quoted without its definition.**

| tick | what it actually measures | hardware | ckpt / corpus | p50 | Hz |
|---|---|---|---|---|---|
| **decision tick** = `encode(1 frame) + select_K9` | imagine-and-select only — **does NOT include the 20-step rollout** | RTX 4060 (declared Orin proxy, single-stream) | step **6,500** / **comma2k19** | **11.16 ms** fp16+CUDA-graph (17.75 fp32, **1.59×**) | 89.6 |
| **planning tick** = `encode(8-frame window) + 20 SEQUENTIAL predictor steps → per-step metric Δpose → SE(2) accumulate` | the intent-free operative path that **produces the trajectory ADE@2s scores** | A40, exclusive (contamination-checked) | step **29,999** / **physicalai val** | **103.42** fp32 · **93.76** tf32 · **104.49** amp16 | 9.7 / 10.7 / 9.6 |

**A THIRD instance of the *decision* tick exists and was missing from this registry — added 2026-07-26.**
`Paper/TANITAD_PAPER.md §7.10` publishes **14.331 ms p50** (encode 9.273 + K = 9 select 5.058) as the
beyond-ADE suite's headline latency — rounded to **14.33 ms** in `PROGRAM_OVERVIEW.md:54` and
`LOOP_STATE.md:64` — and that value appeared **nowhere in this document** until now: the exact defect
corrected below for "11.16 ms", repeated on a second tick. Traced and MEASURED:
`TanitAD Research Lab/Benchmarks & Evals/Implementation/incoming/2026-07-24-traffic-light-scenario-metric/real_tms_cnce.json`
(`latency.decision_tick_p50_ms`), generator `real_telemetry_tms_cnce.py:109`. **Conditions:** RTX 4060 ·
**fp32 eager** (no autocast, no CUDA graph) · **comma2k19 val, n = 30 episodes** · log-replay ·
architecture **`base250cam`, `params_billions` 0.2628 = 262.8 M, instantiated fresh (random init)** —
latency is weight-independent, so this is an *architecture* read and **not** a read of the deployed
263.44 M flagship. It is the same tick definition as row 1: **14.331 fp32 (base250cam) vs 17.75 fp32
(step 6,500)** differ by architecture config, not by regression. Do not quote it as "the deployed
architecture".

⚠️ **DEFECT CORRECTED 2026-07-20.** This line previously read *"deploy tick 11.16 ms / 89.6 Hz"* with no
definition, hardware, checkpoint or corpus, and propagated in that bare form to `PROGRAM_OVERVIEW.md`,
`Progress Reports/2026-W33.md` and the 360-review. It is a **1-frame encode plus a K=9 select, on a
different GPU, a different checkpoint and a different corpus** — it is **not** the latency of the
trajectory the leaderboard scores. The two figures differ in **five** dimensions at once and are not
comparable; the 9× apparent discrepancy is definitional, not a regression.

**The planning tick MISSES the 10 Hz budget at p99 in all three precisions** (146.60 / 102.71 /
113.13 ms). Rollout = **83.7 → 96.7 %** of it (20 sequential steps @ 4.35–5.08 ms/step); encoder only
15–26 %. Achieved **3.7–4.3 TFLOPs** ⇒ **launch/serialisation-bound, not arithmetic-bound**. `amp16` is
*slower* than `tf32` here — precision cannot help a launch-bound dependent chain. Peak 1217 MB.
Encoder-caching (encode only the new frame) → 84.74 ms. Batched: best **34.8 windows/s** @ batch 32.

**✅ OPTIMISED PLANNING TICK — MEASURED 2026-07-21** (A40, batch 1, exclusive under `gpu_lock.sh`,
`contamination_check.valid` sampled before/after *and between* every variant; raw:
`taniteval/results/eff_levers_flagship-30k.json`). Eager reference this session **100.29 / 113.98 ms**:

| lever | tick p50 | ×p50 | max abs dev | 10 Hz @p99 |
|---|---:|---:|---:|:--:|
| eager fp32 | 100.29 | 1.00 | — | ❌ |
| **L1b** CUDA-graph the 20-step rollout | 57.18 | **1.75** | **0.0 m (exact)** | ✅ |
| L1d `torch.compile(reduce-overhead)` | 52.89 | 1.90 | 3.8e-6 m | ✅ |
| L2 encoder cache alone | 95.11 | 1.05 | 1.9e-6 m | ❌ |
| L3 fp16 weights alone | 98.47 | 1.02 | 0.024 m | ❌ |
| L7 drop 2 unused horizon heads alone | 100.47 | 1.00 | 0.0 m | ❌ |
| **L4 = L1+L2+L3+L7 composed** | **18.75** | **5.35** | 0.024 m | ✅ **53.3 Hz** |

**The flagship MEETS the 10 Hz budget at p99 with 5.3× headroom (18.76 ms).** Rollout *stage*
95.03 → 28.73 ms (**3.31×**, 4.75 → 1.44 ms/step); the tick multiple is diluted by the eager encoder.
Orthogonality confirmed: fp16 gives the encoder **3.81×** and the rollout **1.01×**; the graph gives
the rollout 3.31×. Free refinement: keeping SE(2) accumulation in fp32 halves fp16's deviation
(0.0241 → 0.0127 m).

⚠️ **Levers are SEQUENCED, not additive — capture FIRST.** L2/L3/L7 are worth ~1.0× *before* L1 and
24 / 32 / 0.6 ms *after* it. The 2026-07-18 "levers compose additively" result **does not generalise**
from a 1-step select to a 20-step rollout.

⚠️ **`torch.compile(reduce-overhead)` beats manual capture on Linux (52.89 vs 57.18) — the opposite of
the Windows result** (`TritonMissing`; the `cudagraphs` backend ran 20× slower). It is **not
bit-identical**, so **manual capture stays the deploy default**.

⭐ **CEM is NOT latency-blocked.** An 8-candidate imagine-and-select fan costs **20.82 ms p50 /
23.72 p99** (K=32: 28.41 ms); marginal candidate ≈ **0.3 ms** — provided you **encode once and
broadcast** (re-encoding per candidate costs +5.6 ms at K=8, +26.9 ms at K=32). This **refutes** the
`n_candidates × horizon × per_step` arithmetic that projected 723 ms.

Predictor **2.57×** is the *`predict_1pass` stage* on an RTX 4060 — a stage figure, never a tick.

Sources: `taniteval/results/eff_flagship-30k.json` (2026-07-20, `taniteval.efficiency`) ·
`agent/prod-opt-20260718` combined-tick note (2026-07-18) — ⚠️ **that harness is NOT in HEAD**
(`combined_tick_harness.py`, reconstruction gap; see §6).

**✅ DEPLOYMENT EXPORT — MEASURED 2026-07-22** (A40 SM 8.6 **proxy**; raw in
`TanitAD Research Lab/Architecture & Inference/Implementation/incoming/2026-07-22-orin-thor-deployment/artifacts/`;
full staged plan `DEPLOYMENT_PLAN.md` in that folder). The **exact deployed arch** (`action_dim=3`,
263.44 M = `total_model 263,442,838`) exports to **static-shape ONNX** (encoder `[1,9,256,256]→[1,2048]`,
predictor `states[1,8,2048], actions[1,8,3]`), torch-vs-ORT parity ≤ **1.9e-6** (`export_report.json`);
builds to a **TensorRT-FP16** engine — encoder **1.205 ms** / predictor **0.666 ms** p50, and **TRT fuses
our MHA** (no standalone softmax → the NVIDIA #4537 ViT-fusion risk does not bite on SM 8.6)
(`trt_fp16_report.json`); and an independent A40 reproduces the **CUDA-graph rollout** lever — eager
**96.40 → graph 27.87 ms** p50, K=20, **3.46×** (`bench_latency_report.json`), matching the eval pod's
rollout-stage 95.03→28.73 ms to 3 %. **Per-chip precision map (PUBLISHED, vendor specs):** Orin (Ampere
SM 8.7) = FP16 baseline, INT8 only per-layer-gated, **no FP8/FP4**; Thor (Blackwell) = FP16/FP8 + **NVFP4**
(Thor-only 4× weight-traffic win). ⚠️ **A40 is a PROXY — TRT engines are not portable across GPU
architectures;** real Orin/Thor throughput, the on-device engine build, and any NVFP4 number are
**hardware-blocked** (silicon not on hand), not fabricated. Consistent with the §1.2 composed tick
(18.75 ms) via a different (TRT) route.

**Results — 19k relay (`flagship-speed`), same run** ✅

ADE@2s **0.6277 ± 0.0551** heldout / **0.6152** full-set · FDE 1.3173 · miss 0.1799 · **first CV-beater.**

> ⚠️ **Number-hygiene note that resolves a repo-wide conflict.** The 19k relay is quoted in docs as
> 0.628, 0.615 and 0.640. From the raw JSON: **0.6277 = heldout**, **0.6152 = full-set** (this is the
> "0.615" in the H26 hierarchy panel — same eval, different statistic), and **0.640 is derived
> arithmetic** (0.4522 + the paired 0.188 m win-delta), never a measured mean.
> ⛔ **THE CITE INSTRUCTION IS REVERSED — CORRECTED 2026-08-17.** This note ended *"Cite 0.628
> (heldout)"*, i.e. it **instructed readers to quote the banned split-mean** over the decision-grade
> full-set value sitting next to it. That is backwards under §0.3's own rule (*"Decision-grade =
> `full_set` mean + episode-cluster bootstrap … never decide on `heldout`"*). ⇒ **Cite 0.6152
> [0.5422, 0.6951] (full-set, §6).** The note's actual contribution — that 0.640 is derived arithmetic
> and never a measured mean — stands and is the reason to keep it. *(This is the sharpest instance of the
> class in the document: not a stale number, but a **standing instruction to prefer the banned one**.)*

> 🟥 **RECONSTRUCTION RISK — v1 speedjerk.** The committed `stack/scripts/train_flagship4b.py` arg parser
> has **no `--jerk-weight` and no `--aux-accel`** (verified: `grep add_argument` returns neither), yet the
> run's `config.json` records `jerk_weight: 0.02, aux_accel: true` and `summary.json` books an
> `aux_accel: 528897`-param head. **A clean-checkout rebuild of the deployed v1 is therefore not
> byte-exact today.** The pod2 working tree at `/workspace/TanitAD/stack` still carries the modified
> trainer (`git status` shows `M stack/scripts/train_flagship4b.py`). **Action: commit the pod2 trainer
> diff, or add the two flags, before pod2 is recycled.**

---

### 1.3 flagship-v2 — `flagship4b-v2-30k` — **ABANDONED at step 7,800**

| Field | Value |
|---|---|
| **Status** | ❌ **ABANDONED.** Launched 2026-07-18 19:48:09Z on pod2; last logged step **7,800**; killed after the 6k diagnostic. Superseded by v3enc. |
| **Location** | `tanitad-pod2:/workspace/experiments/flagship4b-v2-30k/` (`ckpt.pt`, `ckpt_step5000.pt`, `config.json`, `train_log.jsonl`, `supervisor.log`) |
| **Distinguishing flag** | `--v2` — one flag that turns on the whole lever pack |
| **Params** | operative 96,609,284 · tactical_pred 26,535,424 · tactical_policy 30,098,063 · strategic 8,385,411 · encoder 87,121,280 · h15 22,055,683 · grounding 13,432,338 → **total_model 272,906,913 / trainable 286,339,251** ✅ (+9.5 M over v1: the anchored tactical decoder) |
| **Exact command** | run manifest `/workspace/ops/runs.d/flagship-v2.env`; identical to §1.2 plus `--v2` (which implies `--speed-input`, `--labels-v2`, and defaults `rollout-k` to 12) |
| **Code state** | `stack/scripts/train_flagship4b.py:513 --v2`; lever definitions `stack/tanitad/config.py:164-237`; labels `stack/scripts/refb_labels.py` v2 path; decorr `stack/tanitad/train/decorr.py`. Commits **`f583bb4`** (six levers), **`b8d3fc8`** (labels-v2), **`a01ad24`** (v2 levers + v3enc schedule). ✅ |
| **HF** | none |

**The lever pack as actually recorded in the run's `config.json`** (this is the definitive list — the
`--v2` help string in the trainer names only six; ten flags are set):

| # | Flag | v2 value | What it does |
|---|---|---|---|
| 1 | `v2_ego_to_planners` | `true` | feed `[v0, yr0]` to the strategic + tactical brains |
| — | `v2_ego_dropout` | `0.25` | ego-vector dropout — shortcut guard for (1) |
| 2 | `v2_fa_dropout` | **`0.30`** | future-action dropout inside the rollout loss |
| 3 | (via `--v2`) `rollout_k` | **`12`** | K-step recursive rollout, up from 4 |
| 4 | `v2_goal_decode` | `true` | goal-conditioned trajectory head |
| 5 | `v2_nav_dropout` | `0.5` | nav-command dropout → route must come from vision |
| 6 | `v2_traj_jerk` | `0.02` | jerk penalty on predicted waypoint paths |
| 7 | `v2_gated_intent` | `true` | ReZero gate on the intent→operative term (H26: ungated intent was net-harmful) |
| 8 | `v2_anchor_tactical` | `true` | **time-anchored multi-anchor (DiffusionDrive-style) tactical decoder** replacing the unimodal `wp_heads` — the +9.5 M |
| 9 | `v2_route_from_vision` | `true` | always-on nav-zeroed route aux (weight 0.3) — fixes the command-echo strategic head |
| 10 | `v2_encoder_ego_decorr` | `true` | linear decorrelation penalty (weight 0.05) between pooled `z_t` and fed ego `[v0, yr0]` |
| — | `v2_invdyn_gradscale` | **`0.25`** | gradient scale on encoder latents feeding the inverse-dynamics real-pair term |
| — | `v2_labels` | `true` | curvature-relative strategic/tactical labels (data-side only, no param change) |

**Results — step 6,000 (`flagship-v2-6k`)** ✅ *(from `results/flagship-v2-6k.json`)*

ADE@0.5s **1.2389** · ADE@1s 2.3276 · ADE@1.5s 4.0048 · **ADE@2s 6.179 ± 1.2845** (7.4× CV; ⚠️ **estimator label added 2026-08-03** — `±` in this document is `overlapping_holdout_se`, **DEPRECATED and BIASED in the point estimate** (§1.4's header states the convention). The decision-grade interval is the episode-cluster bootstrap; §6 gives it as **5.9396 [4.3273, 7.6249]**) · FDE@2s
12.7015 · miss@2m 0.8407. Offline reproduction (full-set) 5.94.

**Diagnosis (why it was killed, not continued):**
- Encoder speed-probe R² **0.30** (v1: 0.861); operative step-1 decoded-speed R² 0.723 (v1: 0.9987);
  step-1 speed error **+2.39 m/s** (v1: +0.06). Rollout speed diverges 15.1 → 23.9 m/s vs flat GT ≈12.7.
- Error is **79 % longitudinal** at 2 s, signed **+9.74 m overshoot**.
- **Learning-rate-of-improvement, the decisive read:** same-step `g_op_fwd_ade_m` power-law exponent
  **v2 = −0.50 vs v1 = −0.84**; the v2/v1 ratio *widened* 1.51 → 4.33 over 0–7 k. v1 reached v2's 7.5 k
  value at **step ~250** (~30× faster). Projection to 30 k: v2 0.273 vs v1's actual 0.030 → **~9× worse
  for the same ~4 days of A40**. ✅
- Per-lever telemetry was otherwise healthy (anchored decoder converging, no NaN, no gnorm spike) — the
  problem was **all ten levers at once**, not any one of them.

---

### 1.4 flagship-v3enc — `flagship4b-v3enc-30k` — ⏹️ **STOPPED at step 10,800** · 🟥 **10 k GATE: `RESTART`** (2026-07-21)

| Field | Value |
|---|---|
| **Status** | ⏹️ **STOPPED 2026-07-21 ~14:35 local (12:35 UTC) at step 10,800**, on Sayed's decision after the 10 k gate returned `RESTART`; superseded by **flagship v4** (`V4_FLAGSHIP_DESIGN.md`). Killed by explicit parent PID 1388768 — clean exit, no orphaned workers, GPU released. `ckpt.pt` was still the step-10,000 write (md5-identical to `ckpt_step10000.pt`), so only 800 uncheckpointed steps were lost. Ran on **`tanitad-pod`** (RTX A6000) from **2026-07-20 05:27 UTC, step 0** (fresh, not resumed). ⚠️ **DO NOT RECYCLE `tanitad-pod`** — `ckpt_step10000.pt` was never on D-032's archive list and is the only 10 k state that will ever exist; it is the evidence behind the RESTART verdict and two settling experiments need it. |
| **Prior attempt** | `tanitad-pod2` launched 2026-07-19 21:42 UTC → **died at step 1,950** on 2026-07-20 03:56 UTC in the checkpoint write (`PytorchStreamWriter failed writing file data/967`); pod2 overlay was 98 % full with a stale 3.36 GB `ckpt.tmp`. Dead dir preserved at `tanitad-pod2:/workspace/experiments/flagship4b-v3enc-30k/`. ✅ |
| **Distinguishing flags** | `--v2 --staged-levers` |
| **Params** | identical to v2: **total_model 272,906,913 / trainable 286,339,251** ✅ |
| **Exact command** *(read live from `ps` on `tanitad-pod`)* | `cd /workspace/TanitAD/stack && PYTHONPATH=/workspace/TanitAD/stack PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup python3 scripts/train_flagship4b.py --data cached --cache-dirs /workspace/data/physicalai_phase0/_epcache --config flagship4b --sigreg-free-dims 64 --steps 30000 --batch-size 16 --accum 4 --grad-checkpoint --lr 3e-4 --warmup 2000 --ckpt-every 1000 --log-every 50 --workers 4 --guard-limit-gb 45 --speed-input --v2 --staged-levers --out /workspace/experiments/flagship4b-v3enc-30k` ✅ |
| **Code state** | `stack/scripts/train_flagship4b.py:519 --staged-levers`, schedule at `:293-306`, per-step application via `staged_lever_schedule()`. Commit **`a01ad24`**. ✅ |
| **HF** | none |

**What "staged" means** — v3enc is v2 with the four **encoder-grounding** levers softened and time-staged,
while every **decode-side** lever (anchored tactical, gated intent, goal decode, labels-v2, jerk,
ego→planners, route-from-vision) stays on from step 0:

| Lever | v2 | v3enc |
|---|---|---|
| `decorr_weight` | 0.05 constant | **0.0 until step 10,000, then 0.02** |
| `rollout_k` | 12 constant | **4 (<5k) → 8 (<10k) → 12** |
| `v2_invdyn_gradscale` | 0.25 | **0.5** (softer decouple) |
| `v2_fa_dropout` | 0.30 | **0.15** (gentler withhold) |

**Results — step 10,000 (`flagship-v3enc-10k`), 881 windows / 40 episodes** ✅ *(read from
`taniteval/results/flagship-v3enc-10k.json`; eval 2026-07-21 12:56 CEST on `tanitad-eval` under
`gpu_lock.sh acquire v3enc-gate`, `TANITEVAL_STACK_OVERRIDE=/root/models/assess-20260719/stack-v2`)*

The gate ckpt is `tanitad-pod:/workspace/experiments/flagship4b-v3enc-30k/ckpt_step10000.pt`
(`atomic_archive`, ckpt `step` field verified 10000) → `tanitad-eval:/root/models/flagship-v3enc-10k/ckpt.pt`,
md5 `3654a99935d456a56874359e93934b70` identical both ends. **10 k was NOT on D-032's archive list
(5k/15k/20k/30k) — this is the only 10 k state that will ever exist.**

| Metric | episode-cluster bootstrap (PRIMARY) | `overlapping_holdout_se` (DEPRECATED) |
|---|---|---|
| ADE@0.5s | 0.5629 [0.4719, 0.6631] | 0.6146 ± 0.0727 |
| ADE@1s | 0.9382 [0.7918, 1.0972] | 1.0160 ± 0.1065 |
| ADE@1.5s | 1.4178 [1.1981, 1.6517] | 1.5329 ± 0.1552 |
| **ADE@2s (`ade_0_2s`)** | **1.9654 [1.6556, 2.2859]** | 2.1072 ± 0.2020 |
| FDE@2s | 3.6084 [2.9973, 4.2290] | 3.8298 ± 0.3600 |
| miss@2m | 0.6901 [0.6039, 0.7682] | 0.7187 ± 0.0492 |

**Paired vs v1 `flagship-30k`, same 881 windows** (`paired_episode_cluster_bootstrap`, B=2000):
ADE@2s Δ **+1.5383 [+1.2697, +1.8159]** — CI-separated **against** v3enc (v1 0.4271). ⚠️ 10 k vs 30 k is
**not** an equal-budget comparison. Against the trivial floor v3enc is also CI-separated **worse than CV**
(Δ +1.1277 [+0.8741, +1.4134]; CV 0.8377, hold-v0 0.7876).

**Driving panel (TanitEval v2 tier-0)** — along-track 3.2166 [2.699, 3.757] · cross-track 1.0627
[0.734, 1.429] · speed MAE **1.8075** [1.550, 2.079] vs hold-v0 **0.4818** · straight-road heading MAE
**3.642°** vs CV 1.399°. `where_the_win_lives = neither axis separated`; `tracks_speed_better_than_cv = False`.
**Notable:** straight-road heading 3.642° is **better than half of v1's 7.980°** on the identical windows.

**Pre-registered gate — `Project Steering/Gates/flagship-v3enc.card.json`, adjudicated by
`stack/scripts/run_gate.py check` → `Gates/flagship-v3enc-gate-10k-2026-07-21.json`:**

| criterion | threshold | measured | |
|---|---|---|---|
| primary `ade_0_2s` | ≤ 2.5 m | **1.9654** (upper CI 2.2859) | ✅ PASS |
| `encoder_speed_probe_r2` | ≥ 0.55 | **0.393** (v2 0.300 · v1 0.861) | 🟥 **FAIL** |
| `highspeed_long_overshoot_m` | ≤ 8.0 | **+2.195** (v2 +23.7 · v1 +0.831) | ✅ PASS |

### 🟥 **VERDICT: `RESTART`** — one pre-registered secondary failed. Restart budget was 1/2 for lever family `encoder-grounding`; a second restart exhausts it, and a third failure **refutes the family**.

**Secondaries are `diag_v2mech.py` verbatim** — the pod copy at `tanitad-eval:/root/diag_v2mech.py` is
byte-identical to the repo's `taniteval/diag_v2mech.py` (already rescued in `4124be0`), and it was driven
unmodified by `taniteval/diag_v3enc_gate.py` (which only appends a registry entry in memory).
Definitions per `2026-07-19-flagshipv2-6k-diagnostic.md:196-199`:
`probe_speed_r2` = ridge z_t→v0, per-episode held-out (8 eps), λ∈(1e-2,1e-1,1,10); `op_long2s_high` =
mean **signed** along-track error at the 2 s waypoint in the high-speed tercile.

**🔑 The finding that reframes the failure — decorr was NEVER ON.** `train_flagship4b.py:92` sets
`decorr_w = 0.0 if step < 10000`. The whole 0–9,999 window carries **zero** decorrelation penalty, so the
gate measured the arm *before* the staged lever under test was applied. D-031 attributed v2's collapsed
probe (0.300) to decorr "strangling speed capacity" — but with decorr removed entirely for 10 k steps the
probe only reached **0.393**, not v1's 0.861. **Decorr is not the main cause.** The levers still active at
the gate step and absent from v1 are `invdyn_gradscale` **0.5 vs v1's 1.0** (default `config.py:224`) and
`v2_ego_dropout` **0.25 vs 0.0** — those are the surviving suspects. (In-sample `ego_r2` runs 0.79–0.85
while the episode-held-out probe reads 0.393: the encoder's speed content exists but does not generalise
across episodes.)

**Matched-step ratio on `g_op_fwd_ade_m`** (`run_gate.py`, no exponent): mean **2.629** CI [2.454, 2.807]
over steps 50–10,200; first 0.757 → last 3.314, **WIDENING**.
🔴 **RETRACTED 2026-07-21 — "v1 reached v3enc's current 0.4101 at step 450 (~23× step-efficiency)".**
Both the step and the multiple are withdrawn. That was a **single-row noise artifact**: v1's raw rows
around step 450 swing 0.758 / 0.616 / 0.404 / 0.687 / 0.384 / 0.816 — the 0.404 is one draw from a wide
distribution, not a level v1 had reached. `g_op_fwd_ade_m` is a **per-batch (B=16)** train metric that
swings ~2× between adjacent logged rows, which the then-current 3-point rolling median in
`run_gate.py:reference_reached_at` could not smooth.

**Replacement figure and its estimator** — v1 reaches 0.4101:

| estimator | result | step-efficiency vs v3enc's 10 k |
|---|---|---|
| **fixed-width 2 k bucket mean** (crossing bucket, primary) | **2 k–4 k**, bucket mean **0.3389** (raw log) · 0.3465 (gate artifact) | **2.5–5×** |
| **k=3 consecutive crossings** (point estimate) | **step ≈ 2 500** | **≈ 4×** |

**Quote it as ≈4× (point), 2.5–5× (interval) — never 23×.** The interval's low end is 2.5×, not the
3.5× of this row's first draft: 3.5× came from interpolating between bucket centres, whereas the bucket
the crossing actually falls in only licenses 2.5–5×. The k-consecutive point estimate is computed on the
gate artifact's matched-step reference series (`per_step[].ref`, n=204); recomputation against the raw
pod-side log is **pending** and may move it within the interval — the interval itself is unaffected, both
sources put the crossing in 2 k–4 k. *(Same failure mode as the retired exponent gate: a scalar read off a
noisy curve at one point. Prefer bucket means or the matched-step ratio, never a single row.)*
**Fixed in code 2026-07-21:** `reference_reached_at` now requires k consecutive crossings, returns the
bucket interval alongside the point, and ships a mandatory `estimator` field so the statistic cannot be
quoted without its rule; regression-tested in `stack/tests/test_run_gate_reached_at.py`. The two gate
JSONs still on disk (`Gates/flagship-v3enc-gate-2026-07-20.json`,
`Gates/flagship-v3enc-gate-10k-2026-07-21.json`) retain `"reached_at_step": 450` under
`"smoothing": "3-point rolling median"` — **that field is void in both**; they were not re-run (no GPU).
Budget 10.34 vs 10.89 s/step → 348 vs 331 steps/GPU-h; **29.3 GPU-h** spent. Per-1k bucket vs the
v2 table in the diagnostic §4:

| bucket | v1 | v3enc | v3enc/v1 | v2 | v2/v1 |
|---|---|---|---|---|---|
| 0–1k | 0.954 | 1.304 | 1.37 | 1.443 | 1.51 |
| 1–2k | 0.484 | 0.842 | 1.74 | 1.222 | 2.52 |
| 3–4k | 0.267 | 0.532 | 1.99 | 0.862 | 3.23 |
| 5–6k | 0.201 | 0.451 | 2.25 | 0.627 | 3.12 |
| 6–7k | 0.140 | 0.482 | 3.45 | 0.604 | 4.31 |
| 9–10k | 0.100 | 0.548 | **5.50** | — | — |
| 10–11k | 0.110 | 0.431 | 3.90 | — | — |

**The staging worked, and it was not enough.** v3enc's ratio is below v2's at *every* matched bucket
(≈half the excess early) and the level is far better (ADE 1.97 vs v2's 5.94, overshoot +2.2 vs +23.7) — but
the ratio is still **widening**, so D-A7's own falsifier ("no improvement in same-step forward-consistency
vs v1 at 10 k") is also not cleared. *(Exponent logged as a diagnostic only: R²=0.179 over 1500–10000,
n=171 — **UNSUPPORTED**, below the 0.80 floor. It decides nothing.)*

⚠️ **CONFOUND that travels with this row: v3enc trained on the PRE-v2.1 (broken) route labels** — 26 %
coverage, 63 % of genuine turns unlearnable, masked windows still emitting `ROUTE_STRAIGHT`, and no token
for any longitudinal mode (`stop_at_point`/`hold_stop`/`creep`). Measured in this run's log: `nav_valid_frac`
≈ 0.21, `route_acc` 0.68–0.84 ≈ the majority-class rate. **This does not explain the failing criterion** —
a 3-way *lateral* topology label cannot remove *scalar speed* from a linear encoder probe — but it does
invalidate any route/strategic reading from this arm, and it is a live confound on the wp/goal heads via
the gated-intent path.

**Remaining gates (unchanged, not yet run):**
- **Acceptance gate should be the OOD panel, not in-distribution:** beat the comma2k19 floor (0.372 m) on
  **≥ 35 %** of windows, up from v1's 17.5 %.

---

### 1.4b flagship-v1.6 — `flagship-v16-ab-ft` — ✅ **COMPLETE at 5,999** · ⚖️ **TIED with the deployed v1 (NOT "best in program")**

> 🔴 **HEADLINE CORRECTED 2026-07-25.** This header read *"⭐ best ADE in the program"* for four days
> **after its own body had retracted that claim** (C1, 07-21) — the retraction edited the prose and left
> the headline standing. Decision-grade re-derivation (**paired episode-cluster bootstrap**, B=2000,
> 40 episodes / 881 windows, corr 0.453, reproduced digit-for-digit):
> **Δ(v1.6 − v1) = +0.0104 m, CI95 [−0.0888, +0.1147] — NOT separated**, and v1.6 is *behind* on the
> point estimate (**0.43746 vs v1's 0.42711**; lower is better). The tie is **not** a power artifact —
> the paired half-width (±0.1018) is *tighter* than the invalid quadrature (±0.1199) and still spans 0.
> ⚠️ The table's `0.4886 ± 0.0800` below is the **deprecated `overlapping_holdout_se`** (verified:
> 1.96 × 0.1155 / √8 = 0.0800 exactly) — **not quotable**; widths run 1.30×/1.92× narrow vs the paired
> bootstrap, inside the documented 1.28–2.06× band. **Both G-A gates are TIES → treat as UNRESOLVED,
> not pass/fail** (v1.6 vs REF-C-XL: Δ −0.0340 [−0.1060, +0.0511], also not separated), which settles
> the contradiction between the `❌ ❌` and `✅ ✅` gate lines further down this section.
> Raw: `…/incoming/2026-07-25-v16-paired-interval/v16_vs_v1_paired_bootstrap.json`.
> ⚠️ **STRANDING: v1.6's ckpt exists on exactly ONE disk (pod2, currently training v4 = off-limits);
> `Sayood/flagship-v16-ab-ft` holds NO weights and §1.4b has no `Location` row.**

LP-FT completion of the v1.5 ladder: the `ab` head warm-started, then **4 encoder blocks + the
predictor UNFROZEN** (head-LR 1e-4 / trunk-LR 1e-5, 500-step ramp). pod2, 20:01→01:02 UTC, 18,038 s.

**CANONICAL eval — `eval_flagship_v16.py`, 881 windows, run 2026-07-21 02:20 on pod2 under
`gpu_lock.sh`** ✅ *(`/workspace/experiments/flagship-v16-ab-ft/eval_v16.json`)*

| | **v1.6** | v1.5 `ab` | flagship v1 | REF-C-XL |
|---|---:|---:|---:|---:|
| **ADE@2s heldout** | **0.4886 ± 0.0800** | 0.5437 | **0.4522** | 0.4577 |
| **ADE@2s full-set** | **0.43746** | — | **0.4271** | 0.4714 |
| **WM canary** | **1.1022** | 0.4521 | *0.452 (base)* | n/a |

**❌ v1.6 does NOT beat v1.** `beats_cv` ✅ · **G1 (beat REF-C 0.458) ❌ · G2 (beat v1 0.4522) ❌ ·
G3 (miss ≤0.10) ❌.** On heldout it is the **worst of the three** (0.4886 vs 0.4522 / 0.4577); on the
full set it sits between them but still **behind v1** (0.43746 vs 0.4271).

> 🔴 **RETRACTED — "v1.6 ADE 0.44201, the best in the program."** That figure is the **trainer's own
> in-loop val**, a *different protocol*, and it is **~10 % optimistic** versus the canonical harness
> (0.44201 vs 0.4886 heldout). I entered it into this registry as a headline, which is precisely what
> §0 forbids: **a training-log number is not an eval number.** Trainer val is for watching a curve;
> only `eval_*.py` output may be quoted. *(Third revision of this arm in one night: "decisive failure"
> → "best in program" → this. Each error came from quoting a faster-moving source than the harness.)*

**The finding stands, with the direction unchanged and the magnitude corrected:** unfreezing bought
fan quality (oracle 0.3073 → 0.2815, in-loop) and **cost the world model 144 %** (canary 0.452 →
1.1022) — and on the canonical harness the ADE trade came out **net negative**. Unfreezing 4 ViT
blocks is not the route to a REF-C-grade fan, and it damages the substrate v3.5 is built on.

**✅ PAIRED EPISODE-CLUSTER BOOTSTRAP — run 2026-07-21, and it settles the arm:**

```
Δ(v1.6 − v1) = +0.0104 m   CI95 [−0.0888, +0.1147]   separated = FALSE
full-set 0.4375 vs 0.4271 · per-window corr 0.453 · 40 episodes · 881 windows
```

**v1.6 and v1 are statistically INDISTINGUISHABLE on ADE.** Neither of the earlier claims survives:
not "best in the program", not "clearly worse". **Unfreezing changed nothing measurable on ADE while
costing 144 % of the world model** — a cleaner and more damning result than either framing, because
we paid a large measured price and got back nothing that survives a valid test.

⚠️ **`heldout` means are NOT comparable across arms — v1.6's 0.4886 vs v1's 0.4522 is an invalid
comparison, and the paired bootstrap above is the valid one.** *(Conclusion unchanged. **MECHANISM
CORRECTED 2026-07-26** — the reason previously given here was wrong, and wrongly reassuring; see below.)*

Two eid FAMILIES do exist: `bench.py` clusters on **file indices 0–39**, while
`stack/scripts/eval_flagship_v15.py` and `stack/scripts/eval_flagship_v16.py` deliberately cluster on
the **real `episode_id`** (`real_episode_ids()` — `eval_flagship_v15.py:125`, `eval_flagship_v16.py:171`;
e.g. 808464434) *because the eval pod's estimator does* — see the v15 docstring
(`stack/scripts/eval_flagship_v15.py:128-130`): *"using file indices instead would produce a DIFFERENT
episode partition and therefore a different heldout mean."*

> 🔧 **CORRECTION (2026-07-26). This block used to say `split_by_episode` "hashes the id *values*", so
> the two families drew "different random partitions". IT DOES NOT HASH.** MEASURED from the emitter:
> `stack/tanitad/eval/gates.py:139-152` takes `sorted(set(int(e)))` and hands it to
> `stack/tanitad/instruments/checks.py:49-58` (`i3_episode_split`), which calls
> `torch.randperm(len(episode_ids))` — it permutes **positions in the sorted list**, never the values.
> An **order-preserving** relabelling therefore yields the **identical** partition. MEASURED
> 2026-07-26 on the two dumps themselves: both `windows_flagship-30k.pt` (0–39) and
> `windows_flagship-v16-ab-ft.pt` (real ids) are order-preserving w.r.t. file order, and
> `split_by_episode` returns **byte-identical val index lists for all 8 seeds** (176/881 windows each).
> The v15 docstring's warning is a **real hazard for an order-CHANGING relabel** — it just is not what
> happened here.
>
> **Why the correction matters rather than being pedantry:** the old wording implied that *same-family*
> split-means ARE comparable. **They are not.** The defect is the **estimator itself** — the split-mean
> is biased −6.67 % to +11.69 % per arm, bidirectionally (§6), which is present *within* a family and is
> larger than most gaps being compared. v1.6 is the extreme case in the whole program: its split-mean
> 0.4886 overstates its full-set 0.4375 by **+11.69 %**, while v1's 0.4522 overstates 0.4271 by
> +5.88 % — so the legacy Δ reads `+0.0364` where the true full-set Δ is `+0.0104` (**×3.5**). No part of
> that distortion needs two eid families to occur. *(Root-cause class: a plausible mechanism was inferred
> from a correct observation and never read off the code — the same class as the `df`/quota and
> `step_s` traps in `CLAUDE.md`.)*

Both families partition the same 40 episodes, so **episode-cluster bootstrap and full-set are
unaffected** either way. Alignment for pairing was proven from the data, not assumed: `gt` and `cv` are
identical **elementwise, max diff 0.0** (re-verified 2026-07-26).
⚠️ **Use `eval_flagship_v16.py` ONLY**: it re-encodes val frames through the unfrozen trunk; cached
`states_val.pt` would silently score the OLD trunk. The pod copy was stale (248 lines, no
`windows_*.pt` persistence) and was synced from HEAD before this run.

**The result, stated honestly — unfreezing TRADES the world model for planning quality:**
- planning **improved**: ADE −18.7 % vs `ab`, and the fan improved **−8.4 %** (0.3073 → 0.2815);
- the world model was **destroyed**: the intent-free canary went **0.452 → 1.1022, +144 % (2.44×)**.

**G-A verdict: PARTIAL — 2 of 5.** ✅ G1 (<0.458) ✅ G2 (<0.4522) · ❌ oracle ≤0.22 (0.2815)
· ❌ miss ≤0.10 (0.1067, narrow) · ❌ canary flat (+0.650). **Branch 1 does not fire.**

**What it settles:** unfreezing 4 ViT blocks is **not** the route to a REF-C-grade fan, and the WM
cost makes it actively hostile to a design built on that WM (v3.5). Frozen-vs-trained encoder is
confirmed as the *direction* only.

⛔ **CORRECTED 2026-08-03 — the earlier sentence here conflated two different quantities.** It read
*"buys only 8.4 % of the fan gap — nowhere near REF-C's 0.1640"*. Both halves were wrong:

| quantity | value |
|---|---|
| **relative** improvement in the fan number (0.3073 → 0.2815) | **8.40 %** ← *this is what 8.4 % actually is* |
| fraction of the gap **to REF-C-XL** (0.1640) closed | **18.0 %** |
| fraction of the gap **to REF-C-base** (0.1914) closed | **22.3 %** |
| fraction of the distance to **this gate's own `oracle ≤ 0.22` bar** closed | **29.55 %** |

**8.4 % is a relative change in the fan, not a fraction of a gap.** And **0.1640 is REF-C-XL's fan,
not base's** — base is **0.1914**, so comparing a base-scale lever against XL's number overstates
the shortfall. The verdict is unchanged (18–22 % of a gap is not closing it, and the canary went
+144 %), but the magnitude must be quoted correctly.

⚠️ **DO NOT MERGE THIS 8.4 % WITH THE OTHER ONE.** §4's *"a learned re-scorer recovers at most 8.4 %
of the gap across 47 trained arms"* is an unrelated quantity that coincidentally shares the digits —
that one **is** a fraction-of-gap, about a re-scorer, on REF-C. This one is a relative change, about
unfreezing, on the flagship. Two numbers, one string; quote the section, never the bare figure.
⚠️ The re-scorer 8.4 % resolves to a **prose note, not a results JSON** — it is `INHERITED` until
someone re-derives it from the 47 arms' raw output, and it is load-bearing for the D-SEL adverse
prior (`PREREG_D-SEL_REFC_SELECTION_SURFACE.md`).

⚠️ **Process note (mine).** At step 2500 a transient spike (oracle 2.08, gnorm 161) plus a monotone
canary trend led me to report a "decisive failure". **It recovered completely** — 5,999 lands ~~the best
ADE in the program~~ **STATISTICALLY TIED with the deployed v1** (corrected 2026-07-25; paired bootstrap
Δ +0.0104 [−0.0888, +0.1147], v1.6 behind on the point estimate — see the header note). *This sentence
wrapped across a newline and so evaded the line-based grep of the 07-21 retraction sweep — presence-
detection hitting the same trap as absence-detection; retraction sweeps must be MULTILINE.*
The confirming-eval discipline saved the run; the premature *communication* did
not. Second such call this session. **A single post-spike eval is not a verdict.**

### 1.5 flagship-v4 line — three planners over the v1 world model, **trained JOINTLY, nothing frozen**

The v4 family is a single architecture (`stack/tanitad/models/flagship_v4.py`, `FlagshipV4Head` +
`V4Config`; trainer `stack/scripts/train_flagship_v4.py`) trained across a lineage of restarts —
**v4 → v4.1 → v4.2 → v4.2b (+ a from-scratch fallback)** — that differ **only** in one lever each
(trunk learning-rate / λ_plan-canary-controller behaviour / warm-start-vs-random-init). Every headline
below is read from the **raw held-out eval JSON**, not from `LOOP_STATE.md` prose; the first
decision-grade v4 numbers were produced 2026-07-23 by `stack/scripts/eval_flagship_v4.py` after that
harness was validated on the known v1 checkpoint (MODE A: **0.42148** vs registry full-set **0.4271**,
`taniteval/results/v1-validation.json`, `HARNESS_VALIDATED: true`).

**Shared architecture** — v1's trunk (trained-from-scratch ViT encoder + action-conditioned operative
predictor) + a **strategic planner** (its own predictor in a compressed 128-d subspace) + **tactical and
operative anchored-diffusion planners** (two `FlagshipV15Head` / DiffusionDrive-style instances, 256
anchors), λ_plan curriculum coupling the planner gradient into the trunk. It warm-starts the trunk from
the deployed v1 (`flagship4b-speedjerk-30k`, step 29999) and then **trains everything jointly** —
except the from-scratch fallback, which random-inits the trunk. Head config (from the run's own
`config.json`): `cond_imagination=false`, `cond_vtarget=true`, `cond_route=true`, `factorised=true`,
`n_anchors=256`, dense 1..20-step horizons, decoder d384×4L.

**Params — MEASURED by instantiation** (`V4_FLAGSHIP_DESIGN.md` §3.1; `scratchpad/v4_param_budget.py`
under venv `C:/Users/Admin/venvs/tanitad`; the same script reproduces `WorldModel(flagship4b_config())`
= **263,440,533** byte-identical to §1.1 as the faithfulness check; G0-preflight re-verifies vs §3.1 at
launch, `V4_FLAGSHIP_DESIGN.md` §17 line 1737):

| Module | Params | vs v1 |
|---|---:|---|
| shared trunk — encoder+readout **87,121,280** · operative predictor `action_dim 3` **96,609,283** · H15 imagination **22,055,683** | (v1 verbatim) | unchanged |
| ① strategic planner — `E_strat` 2048→128 + strategic predictor in the 128-d subspace + option-prior + goal-scalar + KV proj | **5,152,911** | NEW |
| imagination-horizon-scaling direct-head baselines (falsifier control arm) | **3,149,824** | NEW |
| ② tactical planner — `FlagshipV15Head` d384×4L, 256 anchors, 5 s coarse (diffusion #1) | **9,767,320** | NEW |
| ③ operative planner — `FlagshipV15Head` d384×4L, 256 anchors, **dense 20-step** (diffusion #2) | **9,778,604** | NEW |
| factorised LAT(8)/LON(7)/DIST(8) heads + 3 zero-init anchor grafts | **≤ 811,543** | NEW |
| removed from v1 — `tactical_policy` −22,736,141 · `tactical_pred` −26,534,912 · `strategic_policy` −8,385,027 · aux-accel −528,897 | | REMOVED |
| grounding heads (op/tac/str, outside the model) | 13,432,338 | v1 verbatim |
| **v4 TRAINABLE TOTAL** | **≈ 247,878,786** | ✅ **~30 M *smaller* than v1's 277,404,073; 62 % of the 400 M cap** |

> ⚠️ The **247,878,786** total is MEASURED by local instantiation, not printed in the run's
> `config.json`. Do **not** quote "~247.9 M" from prose bare: its authority is §3.1's per-module
> instantiation + the G0-preflight faithfulness check, and it is the single authoritative figure (an
> earlier "≈239 M" was the pre-strategic-planner count; O-02 CLOSED). The `flagship-v4.card.json` gate
> carries no param field.

**Not frozen — MEASURED run-side, two independent probes** (both required, per the operating standard's
"two probes" rule): the v4.2 run's `config.json` records `not_frozen_proof` = `{not_frozen: true,
encoder_params_requires_grad "149/149", predictor_params_requires_grad "159/159", trunk_tensors_frozen
0, trunk_group_lr 1e-4}` (`taniteval/results/trainlogs/flagship-v4.2-step4000_config.json`); and the
v4.1 trainer banner reads `[v4] warm-started trunk+grounding from …/flagship4b-speedjerk-30k/ckpt.pt
step=29999 (TRAINABLE)` (`…/incoming/2026-07-23-v41-10k-gate/v4.1_train.log:1`). ✅

> 🔬 **The root-cause through-line — HYPOTHESIS (with MEASURED support), tied to the pending v4.2b test.**
> Every warm-start v4 arm stresses the world model: coupling a *new* anchored-diffusion planner's
> gradient into v1's **already-prediction-converged** WM yanks it off-manifold (v4 hot-trunk canary
> **0.452 → ~1.3**; v4.1 avoided it only by *starving* the planner; v4.2 protects the planner but the WM
> canary degrades to **0.7222**). v1 avoided this by co-evolving WM + planner **jointly from scratch**
> (canary held **0.42**). **HYPOTHESIS: the degradation is a warm-start artifact, not intrinsic.**
> MEASURED support: the from-scratch smoke-loop co-evolves the WM from random init with **no collapse**
> (canary 1.52 → 1.165, §1.5.5). The pending **v4.2b Phase-B canary** is the discriminating test: if a
> floored-λ planner still breaches the canary, the coupling is *not* floor-tunable ⇒ from-scratch.
> ⚠️ **STATUS MOVED 2026-07-27 — this block was written while the from-scratch arm was still a
> *fallback*; it has since RUN TO 30 k** (§1.5.5, corrected the same day). Its real-run canary is
> **1.1409** from a random-init baseline of **15.6742** — i.e. **no collapse**, consistent with the
> hypothesis, but still far from v1's **0.452**. **This line records the new evidence and does NOT
> re-adjudicate the hypothesis**, which remains owned by the v4.2b Phase-B read.

---

#### 1.5.1 flagship-v4 (original, hot trunk) — `flagship-v4-30k` — ❌ **KILLED ~step 3,500**

| Field | Value |
|---|---|
| **Status** | ❌ **KILLED / superseded by v4.1** — Sayed-authorized restart 2026-07-22 ~18:10 local, after Phase-B showed the WM degrading. No held-out gate eval was ever run (killed before the 10 k gate). |
| **Location** | `tanitad-pod2:/workspace/experiments/flagship-v4-30k/`. Launched 2026-07-22 16:00 local, PID **75844**, step-0 canary baseline **0.42148**. |
| **Distinguishing lever** | **`--lr-trunk 3e-4` (hot)**; batch 16, accum 1 (eff batch 16); λ_plan `sched`. |
| **Result** | ⚠️ **No eval JSON exists** (never gated). MEASURED **in-loop** (trainer WM-integrity canary, NOT a held-out headline): canary ran **0.452 → ~1.3 by ~step 3,500** (`V4_FROMSCRATCH_LAUNCH.md` §0), oscillating with peaks creeping up; WM loss rose **2.3 → 4.24** — and it kept degrading with the planner gradient fully clamped (`lam_mult=0`), so the **hot trunk LP-FT itself** (lr_trunk 3e-4), not the planner, was the culprit. *(In-loop canary ≠ eval output — quotable only as the kill trigger, per CLAUDE.md C1.)* |
| **Exact command** | `PYTHONPATH=/workspace/TanitAD/stack python scripts/train_flagship_v4.py --train-cache …/physicalai-train-e438721ae894 --val-cache …/physicalai-val-0c5f7dac3b11 --trunk …/flagship4b-speedjerk-30k/ckpt.pt --anchors-dense …/flagship_v4_anchors_dense.pt --out …/flagship-v4-30k --labels v3 --lambda-plan sched --phase-a-steps 2000 --phase-b-steps 8000 --strategic full --long-horizon-k 50 --steps 30000 --gate-step 10000 --batch 16 --lr-head 1e-4 --lr-trunk 3e-4 --eval-every 500 --save-every 1000 --eval-episodes 40 --rollout-k 4 --seed 0 --device cuda` (LOOP_STATE launch record). |
| **HF** | none |

---

#### 1.5.2 flagship-v4.1 (lr_trunk 3e-5) — `flagship-v4.1-30k` — 🟥 **10 k GATE: primary FAILS** (2026-07-23)

| Field | Value |
|---|---|
| **Status** | 🟥 **10 k gate primary FAILS**; superseded by v4.2/v4.2b. WM stayed healthy; the **planner** was gradient-starved. Sayed decision pending (kill, or bank the healthy WM to 30 k) — not killed unilaterally. |
| **Location** | trained `tanitad-pod2:/workspace/experiments/flagship-v4.1-30k/`, PID **79542**. Gate ckpt `ckpt_step10000.pt` (**3,243,109,310 B**, md5 `8ae1ca6890bc73c7c32816ab6a4228fb`) → read-only eval copy `tanitad-eval:/root/models/flagship-v4.1-10k/ckpt_step10000.pt`. ⚠️ **single pod disk** — HF-back it once a transfer path is chosen. |
| **Distinguishing lever** | **`--lr-trunk 3e-5`** (10× cut from v4's 3e-4) + the canary controller ran **naive halve-to-zero** (a controller *bug* vs the design's cap-and-hold/O-14): `lam_mult` decayed 2.4e-4 → **1.5e-5** by step 10 k, i.e. the planner gradient was ≈ OFF since ~step 2,000. Batch 16, accum 1 (eff batch **16**). |
| **Params** | shared v4 line: **≈ 247,878,786** (see §1.5 preamble). |
| **Data** | `physicalai-train-e438721ae894`, skip-hash `f09e44db` (strict parity); val `physicalai-val-0c5f7dac3b11`. |
| **Exact command** | as §1.5.1 with `--out …/flagship-v4.1-30k --lr-trunk 3e-5` (no `--accum` → eff batch 16). Config: `taniteval/results/trainlogs/flagship-v4.1-10k_config.json`. |
| **Code state** | `stack/scripts/train_flagship_v4.py`, `stack/tanitad/models/flagship_v4.py` (STAGED). |
| **HF** | none |

**Results — step 10,000 (`flagship-v4.1-10k`), 881 windows / 40 episodes** ✅ *(read from
`taniteval/results/flagship-v4.1-10k.json`, produced by `eval_flagship_v4.py` MODE B, gate stream
`a938e1c0`; harness validated first — MODE A on v1 = 0.42148 vs registry 0.4271)*

| Metric | episode-cluster bootstrap (PRIMARY) | full-set | gate bar | |
|---|---|---|---|---|
| ADE@0.5s | 0.2376 [0.2146, 0.2601] | 0.2376 | — | |
| ADE@1s | 0.4075 [0.3643, 0.4521] | 0.4075 | — | |
| ADE@1.5s | 0.6304 [0.5591, 0.7073] | 0.6304 | — | |
| **ADE@2s (`ade_0_2s`)** | **0.8522 [0.7468, 0.9800]** | **0.8522** | ≤ 0.60 | 🟥 **FAIL** (~1.9–2.0× v1's 0.4271; CI entirely above the bar) |
| FDE@2s | 1.5176 [1.2563, 1.8213] | 1.5176 | — | |
| **miss@2m (`miss_at_2m`)** | **0.2486 [0.1714, 0.3379]** | 0.2486 | ≤ 0.10 | 🟥 **FAIL** |
| **`oracle_in_fan`** (4wp best-in-256-anchor) | **0.4838** | — | ≤ 0.30 | 🟥 **FAIL** (worse than v1.5-`ab`'s *frozen*-trunk 0.3073 → the KILL condition; dense-20 oracle 0.3603 also fails) |
| **`wm_canary_ade_2s`** (plan-free WM) | **0.4599** | — | ≤ 0.55 | ✅ **PASS** (v1 base 0.452, Δ+0.008 ≈ unchanged → **WM HEALTHY**) |
| `seam_norm_ratio_max` | 0.1796 | — | ≤ 1.0 | ✅ PASS |
| `encoder_touching_levers` | 2 | — | ≤ 2 | ✅ PASS (door closed) |

**Where the failure lives (paired episode-cluster bootstrap vs floors, from `driving_flagship-v4.1-10k.json`):**
aggregate ADE **ties** CV (Δ −0.0145 [−0.1508, +0.1448], not separated) — the point estimate 0.8522 is
even slightly worse than CV 0.8377 / hold-v0 0.7876. **Speed/longitudinal is decisively worse than every
trivial floor:** speed-MAE vs CV Δ **−0.3662** [−0.4908, −0.2446] (separated, favours floor); steady-cruise
speed (n=639) vs hold-v0 Δ **−0.5593** [−0.6482, −0.4689] (separated, favours floor). Straight-road heading
8.25° vs CV 1.399° (separated worse). **The one genuine win: speed-decoupled path GEOMETRY beats CV**
(Δ +0.1145 [+0.0171, +0.24], separated, favours model). ⇒ **the fault is the PLANNER (speed/selection),
not the WM** (consistent with the canary PASS).

**Pre-registered gate — `Project Steering/Gates/flagship-v4.card.json`, adjudicated by
`stack/scripts/run_gate.py check` → `Project Steering/Gates/flagship-v4-gate-10k-2026-07-23.json`:**

| verdict field | value |
|---|---|
| formal machine verdict | **`INCOMPLETE`** — 3 of 8 KILL secondaries have **no emitter anywhere in the codebase** (`speed_benefit_recovered_frac`, `deploy_tick_p99_ms`, `nonav_route_beats_majority`; the last needs the un-landed strategic ROUTE head) |
| primary | `ade_0_2s` 0.8522 ≤ 0.60 → **pass: false** |
| measurable KILL secondaries | 3 PASS (`wm_canary`, `seam_norm_ratio_max`, `encoder_touching_levers`) / **2 FAIL** (`oracle_in_fan`, `miss_at_2m`) |

### 🟥 **VERDICT: formal `INCOMPLETE`, substantively FAIL.** The primary fails outright (CI [0.7468, 0.98] sits **entirely above** the 0.60 bar — not a marginal miss) and 2 of the 5 measurable KILL secondaries fail. Restart budget **0/2** for lever family `joint-planner-wm` (nothing forces `REFUTE_LEVER_FAMILY`; nothing supports `CONTINUE`). Reads as `RESTART`-shaped once the 3 missing instruments are accepted as open — **Sayed's call**.

> ⚠️ **Discrepancy noted (raw JSON wins):** `LOOP_STATE.md` shorthands this gate as "FAIL". The raw
> `run_gate.py` verdict is **`INCOMPLETE`** (`pass:false` on the primary + 3 unmeasured secondaries).
> Both are true at different resolutions: formally INCOMPLETE, substantively a decisive primary FAIL.
> The gate-completeness gap (3 secondaries with no v4 producer) is itself a reconstruction risk — see
> `…/incoming/2026-07-23-v41-10k-gate/STATUS_BLOCKED.md`.

> 🔴 **Do NOT quote the in-loop `train.log` numbers as the gate primary** (`val.ade@2s 0.7054 /
> oracle 0.3598 / miss 0.2486` at step 10 k). Those are a **dense-20-step mean** (0.1–2.0 s) — a
> *different* convention that dilutes the 2 s endpoint and reads **lower** than the 4-waypoint
> `ade_0_2s`. C1 class: a trainer-log number is not an eval number. The held-out 4wp `ade_0_2s`
> (0.8522) is the quotable figure.

---

#### 1.5.3 flagship-v4.2 (cap-and-hold, floor 0.25) — `flagship-v4.2-30k` — ❌ **superseded @ ~step 5 k**

| Field | Value |
|---|---|
| **Status** | ❌ **superseded by v4.2b** (killed, both ckpts preserved). Interim @ step 4,000 measured to decide continue-vs-restart before its own 10 k gate. |
| **Location** | `tanitad-pod2:/workspace/experiments/flagship-v4.2-30k/` → eval copy `tanitad-eval:/root/models/flagship-v4.2-step4000/ckpt.pt` (relay md5 `c42ae39cfbd6afd4aae58e5713d05d67`). |
| **Distinguishing lever** | canary controller **cap-and-hold, floor 0.25** (`--lam-mult-floor 0.25`; `config.json` `canary_controller.kind = "cap-and-hold-floor (v4.2 fix for v4.1 halve-to-zero)"`) + **`--lr-trunk 1e-4`** (raised back from v4.1's 3e-5) + **eff batch 64** (batch 16 × **accum 4**, matching v1). |
| **Exact command** | as §1.5.1 with `--out …/flagship-v4.2-30k --batch 16 --accum 4 --lr-trunk 1e-4 --lam-mult-floor 0.25`. Config: `taniteval/results/trainlogs/flagship-v4.2-step4000_config.json`. |

**Results — INTERIM step 4,000 (`flagship-v4.2-step4000`), 881 windows** ✅ *(read from
`taniteval/results/flagship-v4.2-step4000.json`, `eval_flagship_v4.py` MODE B)*

| Metric | value | note |
|---|---|---|
| **ADE@2s (`ade_0_2s`)** | **0.9869 [0.8795, 1.1088]** (4wp cluster bootstrap; full-set 0.9869) | worse than v4.1@10k's 0.8522 at **<½ the steps** |
| **`wm_canary_ade_2s`** | **0.7222** | 🟥 breaches the KILL bar (≤ 0.55) — the floor protects the planner **at the WM's expense**; independent harness canary matched the in-loop log to the digit (0.72224) |
| miss@2m | 0.2940 [0.2216, 0.3716] | |
| oracle (4wp) | 0.5009 | |

**Read:** v4.2@4 k is worse than v4.1@10 k on **every** measured axis (0.9869 vs 0.8522 primary; 0.7222 vs
0.4599 canary) — not a "needs more time" pattern. In-loop canary trend **0.86@2k / 0.72@4k / 0.77@5k**.
Per the pre-registered rule this **confirms "floor too high"** → v4.2b (floor 0.15) warranted.

---

#### 1.5.4 flagship-v4.2b (floor 0.15) — `flagship-v4.2b-30k` — 🟡 **LIVE / PENDING** (do not quote a number)

| Field | Value |
|---|---|
| **Status** | 🟡 **LIVE, in-flight** on `tanitad-pod2` (streams table PID **99197**; v4.2 killed, both ckpts preserved; fresh warm-start from v1). As of `LOOP_STATE` LAST_UPDATED 2026-07-23: ~step 900, Phase A, in-loop canary 0.495 (= v4.2's Phase A — indistinguishable until λ_plan ramps at step 2000). |
| **Distinguishing lever** | canary controller floor lowered to **0.15** (`--lam-mult-floor 0.15`); otherwise byte-identical to v4.2 (eff batch 64, lr_trunk 1e-4, λ_plan sched). |
| **Result** | 🟡 **PENDING — no held-out eval; DO NOT fabricate a number.** THE TELL is the **Phase-B canary @ steps 2500–3000**. Pre-registered rule (v4.2 hit 0.86/0.72/0.77): **≤0.55 & <v4.2 & gnorm_pred↑ → PASS**, continue to 10 k; **≥0.65 (~v4.2) → FAIL**, fire from-scratch; **0.55–0.65 → floor 0.10 or pivot** per planner trend. |
| **Location** | `tanitad-pod2:/workspace/experiments/flagship-v4.2b-30k/` (in progress). |

---

#### 1.5.5 flagship-v4 from-scratch — `flagship-v4-fromscratch` — ✅ **COMPLETE (30 k, `rc=0`)**

> 🔴 **ROW CORRECTED 2026-07-27 — it recorded an INTENT and was never advanced to an OUTCOME.**
> **Superseded text, kept visible on purpose** (a registry whose history is erased cannot be audited).
> Until 2026-07-27 the heading read *"✅ **READY, not launched**"* and the Status row read verbatim:
> *"✅ **CODE STAGED + VALIDATED, NOT LAUNCHED.** Fires **only** if v4.2b's Phase-B canary runs away,
> and only on Sayed's go. **Zero GPU-day committed.**"*, with **Cost** *"~53 h / 30 k (ESTIMATED)"*.
> **All of that was false from 2026-07-23T21:54:44Z onward** — the arm launched that night, ran
> **59.04 h** to `final_step 29999`, exited `rc=0`, and by 2026-07-27 was **the substrate of every
> selection experiment of the week** (Bar A, T3, E-V5-1, the fan work, E-GOAL-1→4). A reader auditing
> those results was told their substrate did not exist. **Every field below was re-read from the run's
> own artifacts on pod2 on 2026-07-27** (`metrics.json`, `supervisor.log`, `config.json`, `train.out`,
> `ls -la`) — **not** from any summary, changelog or report. Root-cause class and the standing check
> that would have caught it: `Project Steering/RETRACTION_LOG.md`, entry **2026-07-27 / class C41**.

| Field | Value |
|---|---|
| **Status** | ✅ **LAUNCHED 2026-07-23T21:54:44Z, RAN TO COMPLETION 2026-07-26T09:01:37Z.** **MEASURED** (mine, direct pod2 reads 2026-07-27): `metrics.json` → **`final_step 29999`**; `supervisor.log` → *"launch attempt (**restarts=0**)"*, *"trainer **pid=108011**"*, **`trainer exited rc=0`**, *"clean finish"*, *"supervisor exiting (run complete)"*. ⚠️ *"clean finish (**summary.json** done)"* is a **fixed log string** — `summary.json` does **not** exist in the run dir; the branch of `is_done()` that actually fired is the trainer's own terminal line in `train.out`: `{"done": true, "final_step": 29999, …}` (both re-read; state it this way so nobody hunts a `summary.json` artifact). **Parity intact** — the run's `config.json` carries `train_corpus_key physicalai-train-e438721ae894`, `skip_hash f09e44db`. Spec: `…/incoming/2026-07-23-v4-fromscratch/V4_FROMSCRATCH_LAUNCH.md`; launch record `…/incoming/2026-07-23-v4-fromscratch-launch/LAUNCH_CONFIRMED.md`. |
| **Distinguishing lever** | **`--from-scratch`** = skip `_warmstart_trunk`, random-init the trunk (the not-frozen gate then passes trivially). Byte-identical to v4.2b in every other flag (eff batch 64, lr_trunk 1e-4, floor 0.25, λ_plan sched) → **one-lever attributability**: if v4.2b's canary runs away and this one does not, the warm-start coupling is confirmed as the cause. |
| **Validation** | MEASURED: full `pytest -q` **786 passed / 2 skipped** + 5 new from-scratch tests (14 passed in `test_train_flagship_v4.py`). `--smoke-loop` from random init: canary baseline **1.5189** → drops monotonically **1.385 → 1.312 → 1.232 → 1.179 → 1.165** as the WM co-evolves — **improves, does not collapse** (the existence-proof for the through-line above). |
| **Cost** | **MEASURED 59.04 h** — `metrics.json` `wallclock_s` **212 544.6** (= 212 544.6 / 3600), on **pod2 / NVIDIA A40 46 068 MiB**, host `08f6ce7d8e55` (the supervisor's *"supervisor UP on 08f6ce7d8e55"* matches pod2's live `hostname`, both MEASURED 2026-07-27). ⚠️ The superseded row carried **~53 h ESTIMATED**: the estimate was **~11 % low**, and *"zero GPU-day committed"* understated the real spend by **≈2.5 GPU-days**. |
| **Result** | ⚠️ **Two protocols — never mix them.** **(a) TRAINER in-loop val** (`metrics.json`, n = **881**): `ade@2s` **0.5063**, `oracle_ade@2s` 0.1892, `sel_gap@2s` 0.3172, `miss@2m` 0.2145; `canary_ade@2s` **1.1409** against a random-init `canary_baseline` **15.6742** (the co-evolution signature — no collapse). ⛔ **Trainer val is NOT quotable against v1** (§0, and the v1.6 retraction at §1.5's sibling row). **(b) DECISION-GRADE** `eval_flagship_v4.py`, **episode-cluster bootstrap**, **881 windows / 40 val episodes**: @ step **15 000** `ade_0_2s` **0.5839 [0.4962, 0.6821]**, **paired** vs deployed v1 **+0.1568 [+0.0630, +0.2504]** (`p_delta_gt0` 1.0, ✅ separated; **positive = BEHIND v1**) — `…/incoming/2026-07-25-flagship-v4-midtrain-eval/flagship-v4-fromscratch-15k.json` + `…_lateral_and_paired.json`. @ step **29 999**: deployable **produced** surface **0.8563 [0.7282, 1.0035]**, `beats_cv` **❌** (CV floor 0.8377 on the same windows); **oracle-goal** surface 0.6423 [0.5348, 0.7586], `beats_cv` ✅ but `goal_provenance.deployable = false` ⇒ **not a leaderboard number** — `…/incoming/2026-07-26-v4-30k-gate/raw/flagship-v4-fromscratch-30k-produced.json` and `…/incoming/2026-07-26-v4-30k-gate/raw/flagship-v4-fromscratch-30k-oracle.json` (both `ckpt_step 29999`). ✅ **Both raw files re-read 2026-08-03 and both match this row exactly**: `cluster_bootstrap.model.ade_0_2s` 0.8563 [0.7282, 1.0035] and 0.6423 [0.5348, 0.7586], `goal_provenance.deployable` `true` and `false`. |
| **Code state** | `--from-scratch` / `--trunk none` sentinel in `stack/scripts/train_flagship_v4.py`; the run's own `config.json` proves the lever was **in force**: `"from_scratch": true`, `trunk.init "from-scratch (random)"`, `trunk.ckpt null`, `trunk.step -1`. **As launched** (`config.json` → `args`): `steps 30000, batch 16, accum 4 (eff 64), lr_head 1e-4, lr_trunk 1e-4, warmup 2000, lam_mult_floor 0.25, phase_a_steps 2000, phase_b_steps 8000, gate_step 10000, labels v3, strategic full, dense_plan true, rollout_k 4, eval_episodes 40, seed 0`. Tests in `stack/tests/test_train_flagship_v4.py`. |
| **Location** | `tanitad-pod2:/workspace/experiments/flagship-v4-fromscratch/` — `ckpt.pt` **3 243 109 310 B** (step 29999) + `ckpt_step5000.pt`, `ckpt_step10000.pt`, `ckpt_step15000.pt`, `ckpt_step20000.pt` (written out 2026-08-03; the ckpt_step<full-integer>.pt form is MEASURED from the HF sibling `ckpt_step20000.pt` listed later in this row); `train_log.jsonl` **661 rows**, last row step **29999** (`plan_ade 0.3659`, `oracle_ade 0.1647`). ⭐ **Partly HF-backed** (MEASURED 2026-07-27, HF API): `Sayood/flagship-v4-fromscratch`, public + **`gated: manual`**, `lastModified` **2026-07-26T09:12:06Z**, files `ckpt.pt`, `ckpt_step20000.pt`, `config.json`, `metrics.json`, `train_log.jsonl`, `README.md`. 🔴 **`ckpt_step5000.pt`, `ckpt_step10000.pt` and `ckpt_step15000.pt` have NO REACHABLE COPY** (MEASURED 2026-08-03, read-only `ls`: `tanitad-pod2` is terminated and this run dir is **absent from pod4's rescue dump** `/workspace/rescue/experiments/`; the HF file list in this row is `ckpt.pt` + `ckpt_step20000.pt` only) — the 15 k milestone that carries this arm's decision-grade read is **gone**, unless a copy exists somewhere not yet probed (three locations were probed: pod2, pod4's rescue dump, HF). |

> 🟥 **GATE-COMPLETENESS / RECONSTRUCTION RISK (the whole v4 line).** The v4 held-out eval **driver was
> the standing blocker** — it did not exist until `eval_flagship_v4.py` was built + O-03-validated on
> 2026-07-23. **3 of 8 pre-registered KILL secondaries still have no emitter** anywhere in the codebase
> (`speed_benefit_recovered_frac`, `deploy_tick_p99_ms`, `nonav_route_beats_majority`), so **no v4 gate
> can render a *complete* formal verdict today** even with a held-out primary. The `run_gate.py`
> comparative matched-step-ratio path is also dead for v4: `g_op_fwd_ade_m` is computed in
> `v4_loss_step` but never reaches `train_log.jsonl` (whitelist gap in `_training_loop`). Checkpoints
> live on single pod disks (v4.1 3.24 GB, v4.2 both on pod2) and are **not HF-backed**.
> *(⭐ **One exception, MEASURED 2026-07-27:** `flagship-v4-fromscratch` **is** HF-backed —
> `Sayood/flagship-v4-fromscratch`, gated:manual — but only `ckpt.pt` + `ckpt_step20000.pt`; its
> 5 k / 10 k / **15 k** milestones are still single-disk. See §1.5.5 **Location**.)*

---

### 1.6 Flagship variants that exist but are not "versions"

| Run | What it is | Where |
|---|---|---|
| `p0-sB01-realmix` | the pre-reset 2-corpus (comma+PAI) realmix run; source of the **27 k D1/D2/D3 gate ladder** and the 3000-sample spectral fit; **stale since 2026-07-12 @ step 28,600** — the `gate-eval` skill still targets it ⚠️ | pod1 `/workspace/experiments/p0-sB01-realmix/` |
| `axis6-clean` / `axis6-relaxed` | `flagship4b_reduced` (d384, encoder 8, ~53 M model / 66 M trainable) A/B pre-check of `--sigreg-free-dims 64` vs `0` on comma2k19 | pod1 `/workspace/experiments/` |

---

### 1.7 flagship-v2**corpus** — `flagship-v2corpus-30k` — 🟢 **RUNNING** (launched 2026-07-25T02:41Z)

**The corpus experiment: §1.3's recipe, unchanged, on 3.8× the data.** Every lever
matches `flagship4b-v2-30k`; the **corpus is the only differing variable**.

> ⚠️ **STATUS ANNOTATION APPENDED 2026-08-16 by the stale-blocker sweep — nothing below is changed,
> corrected or restated; this note adds only a re-probe flag.** This row's status reads
> **🟢 RUNNING** with **ETA 2026-07-29T01:10Z**, which is **18 days in the past**, and no completion
> row, final-step row or final-eval row for `flagship-v2corpus-30k` was found anywhere in this
> registry. Meanwhile `Project Steering/BACKLOG.md` C1 records pod1 — this run's host — as having
> `/dev/nvidia*` **empty**. ⇒ **Treat the 🟢 RUNNING status as UNVERIFIED, not as a live run.**
> ⛔ **This annotation does NOT assert that the run finished, and does NOT assert that it died** —
> neither was probed (this sweep is CPU-only and does not touch pods). It asserts only that the
> status is stale on its face and must be re-probed before anything waits on it or quotes it.
> Downstream: `BACKLOG.md` C2 is gated on this run and has been marked UNVERIFIABLE for the same
> reason. ⚠️ Do not confuse this arm with `flagship-v1arch-v2bal-30k`, which shares the **v2bal
> corpus** but is the **v1-architecture / every-v2-lever-false** arm.

| Field | Value |
|---|---|
| **Status** | 🟢 RUNNING on `tanitad-pod` (pod1, RTX A6000). Trainer PID **699286** (parent `bash -c` wrapper 699284). ETA **≈2026-07-29T01:10Z** (30,000 × MEASURED 11.3 s/step ≈ 94 h). |
| **Location** | `tanitad-pod:/workspace/experiments/flagship-v2corpus-30k/` · log `tanitad-pod:/tmp/flagship-v2corpus-30k.log` |
| **Corpus** ⚠️ | **`physicalai-v2bal-4b7eeeac222d`** — 9,000 clips / **49.742 trainable h** / 22.3 GiB JPEG cache. **NOT the parity corpus.** Key **`4b7eeeac222d`** recomputed from the built clip-ids at consolidation. **Record it here because the run's own `config.json` does NOT** — under `--v2-cache` the trainer writes `"cache_dirs": null, "data": "realmix"`. |
| **Windows** | **1,538,710** (parity arms: ~198 k) |
| **Params** | operative 96,609,284 · tactical_pred 26,535,424 · tactical_policy 30,098,063 · strategic 8,385,411 · encoder 87,121,280 · h15 22,055,683 · grounding 13,432,338 → **total_model 272,906,913 / trainable 286,339,251** ✅ — **identical to §1.3**, verified from the run's own `[init]` line |
| **Levers** | `v2_labels true` · `speed_input true` · `rollout_k 12` · `anchor_tactical true` · `gated_intent true` — each read from **both** config.jsons and confirmed equal to §1.3 |
| **Exact command** | run manifest `/workspace/ops/runs.d/flagship-v2corpus-30k.env` (`TRAIN_CMD` copied verbatim from `/proc/699286/cmdline`):<br>`PYTHONPATH=/workspace/TanitAD/stack PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u scripts/train_flagship4b.py --v2-cache /workspace/data/physicalai_v2/epcache-physicalai-v2bal-4b7eeeac222d --config flagship4b --v2 --sigreg-free-dims 64 --steps 30000 --batch-size 16 --accum 4 --grad-checkpoint --lr 3e-4 --warmup 2000 --workers 8 --v2-lru 64 --guard-limit-gb 45 --ckpt-every 1000 --log-every 50 --out /workspace/experiments/flagship-v2corpus-30k` ✅ |
| **Code state** | repo `bdb6ba1` synced to pod1 and verified by full trainer import. Requires `tanitad/data/v2_dataset.py` (`--v2-cache` lazy loader) and the `finetune_traj.py` OOM-guard fix (the guard matched **0** files on any v2 cache before it). Both staged, uncommitted at launch. ⚠️ |
| **Supervision** | `supervise_run.sh` attached **death-only** (`TRAIN_MATCH` prevents double-launch); heartbeat `/workspace/ops/heartbeats/flagship-v2corpus-30k.json` |
| **HF** | none |

**Pre-registered comparison (committed BEFORE the run):** vs **§1.3
`flagship4b-v2-30k`**, **corpus only**. Primary = **ADE@2s** at **matched step
5,000** (the control's cleanly archived `ckpt_step5000.pt`), via **episode-cluster
bootstrap** over the 40 val episodes, paired where windows match — never
`overlapping_holdout_se`. Secondary = turn-stratified ADE. 30k-vs-30k does not
exist: the control's log ends at step **7,700** (registry text elsewhere says 7,800)
with resume-duplicated rows in its tail.

> ⚠️ **Turn share depends on the labeler, the scenes do not.** This corpus reads
> **28.04 %** turns under the v1 labeler (its selection target) and **18.83 %**
> under the v2 labeler now in force — the same 9,000 clips either way. Quote
> **18.83 %** for this run's labels, **28.04 %** for the corpus design target.

> ⚠️ A first launch at 02:21Z used `--v2 --no-labels-v2` and was killed at ~20 min
> (no checkpoint had been written); it is preserved at
> `…/flagship-v2corpus-30k_ABORTED-labelsFALSE-20260725T0221Z/`. `--no-labels-v2`
> would have made **labels a second differing variable** vs §1.3.

Full provenance: `TanitAD Research Lab/Data Engineering/Implementation/incoming/2026-07-25-v2-launch-readiness/V2_LAUNCH_READINESS.md`.

---

### 1.8 flagship-v5f — `flagship-v5f-w120-30k` — ✅ **COMPLETE at 30,000** (2026-08-09T19:23Z)

**FINAL EVAL [TIER T0 — teacher-forced WM; see EVAL_DOCTRINE.md] — MEASURED 2026-08-09,
`eval_flagship_v4.py` on the full 600-episode w120 val corpus (881 windows, frame parity
`176x624f305.5775cyl` MATCHES the ckpt config; imagination probes fed via the run's frozen
`probe_vocab.pt`):**

| metric (dense 1..20 @ 10 Hz) | value |
|---|---|
| **ade@2s (selected)** | **0.4011 m** |
| **oracle_ade@2s (best-in-fan)** | **0.1975 m** |
| **sel_gap** | **0.2036 m — the selector still leaves ~half** |
| miss@2m | 0.1487 |
| 4-wp convention: ade / oracle | 0.5191 / 0.2453 |
| seam_norm_ratio_max | 0.099 (clamp 1.0 — grafts healthy) |
| wm_canary_ade@2s | 1.245 *(inert-controller regime, benign by construction)* |

⚠️ **w120 geometry ⇒ NOT comparable to any 256×256-pinhole number** (cross-frame). ⛔ All
values T0; T1 closed-loop is queued (E1.4). **ckpt frozen `ckpt_30k_final.pt`, HF:
`Sayood/tanitad-flagship-v5f-w120` (public, gated=auto: ckpt + config + train log + eval
JSON).** Post-30k queue: T1 eval · fan-feasibility dump · X0 diffusion-MPC re-rank ·
selector ranking retrofit · w120 E-H1. Eval-harness fixes this required (both committed):
frame args via the existing shared helper, and `_imagination_inputs` + `probe_vocab.pt`
threading for cond-imagination heads.

#### (history) run record — was 🟢 RUNNING (step 3,650 @ 2026-08-03T18:57Z)

**The 120° wide-FOV cylindrical arm with conditional imagination.** Added to the registry
2026-08-03 — it had been the programme's headline live run for days **with no registry row**, so
every quoted v5f fact was un-anchored. All fields below are MEASURED off the pod in one probe.

| Field | Value |
|---|---|
| **Status** | 🟢 RUNNING on `tanitad-new` (pod5, `<pod address redacted 2026-10-18>`), trainer PID **19412**. Migrated from the faulty pod2. Resumed `[resume] step 1001`. |
| **Location** | `tanitad-new:/workspace/experiments/flagship-v5f-w120-30k/` · log `…/train_log.jsonl` (+ `/workspace/v5f_run.log`) |
| **Corpus** ✅ | **PARITY VERIFIED by the trainer itself**: `physicalai-train-e438721ae894-w120-256x640cyl`, **2400 clips**, clip sha256 `e61a04553df5…` matching the committed manifest; sibling of `physicalai-train-e438721ae894`, skip-hash **`f09e44db`**. Val: `physicalai-val-0c5f7dac3b11-w120-256x640cyl`, 600 clips, sha256 `0b176d2e5cb4…`. |
| **Geometry** | 256×640, `f_ref` 305.5775, **cylindrical**, HFOV 120°, subframe 176×624, `frame_tag` `256x640f305.5775cyl` |
| **Levers** | `--from-scratch` (trunk *init* only) · `--cond-imagination` · `--batch 4 --accum 16` (eff_batch **64**) · `--anchors-dense` · `--save-every 250` · ⚠️ `--no-heldout-gate` with `--heldout-off-reason` *"PI directive: no heldout gate. Migrated from the faulty pod2…"* |
| **Trainability** | `[v4][not-frozen]` self-check PASSES: **631/631** trunk tensors require grad and sit in the AdamW `trunk` group at lr 1e-4; encoder **149/149**, predictor **159/159** trainable; `gnorm_trunk > 0` confirmed in the log. |
| **Throughput** | **MEASURED 19.58 s/step** over the last 250 steps ⇒ **143.3 h ≈ 6.0 days** remaining to 30 k. |
| **Container RAM** | ⚠️ `memory.max` = **49,999,998,976 B (50 GB)** — the *same* cap as the pod2 that was OOM-killed 6×. The migration runbook asked for more and did not get it. |
| **HF** | `Sayood/tanitad-flagship-v5f-w120` (ckpt + config + probe_vocab) |

#### ⛔ The 13:00 "v5f IS GOING THE WRONG WAY" alarm is WITHDRAWN

MEASURED, **500-step block medians** (n ≥ 4 per block — never one logged line):

| step block | `g_op_fwd_ade_m` | `plan_ade` | `oracle_ade` | `sel_gap` | `rank_acc` | `frac_sel_2x_worse` |
|---|---|---|---|---|---|---|
| 1000–1500 | 0.3522 | 1.4935 | 0.8798 | 0.4510 | 0.2500 | 0.2500 |
| 1500–2000 | 0.2933 | 1.3949 | 0.8382 | 0.4878 | 0.0000 | 0.3750 |
| **2000–2500** | **0.4191** ← *the alarm* | 1.6597 | 0.9450 | 0.5681 | 0.1250 | 0.2500 |
| 2500–3000 | 0.1784 | 1.0714 | 0.5902 | 0.3980 | 0.1250 | 0.2500 |
| 3000–3500 | 0.2389 | 0.9762 | 0.5663 | 0.3432 | 0.0000 | 0.2500 |
| 3500–4000 *(n=4)* | 0.1893 | 1.0251 | **0.5254** | 0.4715 | 0.3750 | 0.5000 |

The 13:00 report read **0.64–1.02 around step 2300** and headlined *"v5f IS GOING THE WRONG WAY"*.
Block medians show that was the **2000–2500 bump**, and the run has since printed 0.1784 / 0.2389 /
0.1893 — **better than anything before the bump**. ⇒ **No restart. The HYPOTHESIS stated alongside
the alarm (LR warm-up under a changed `--batch 4 --accum 16` regime) is the reading the data now
supports**, and the recommendation *"hold to 5 k, do not restart on 3 noisy points"* was correct.
⭐ **Root-cause class: a 3-point read inside an LR warm-up is not a trend — block-median it or do
not raise it.** Same family as the three earlier `g_op_fwd_ade_m` misreads, in both directions.

#### ⭐ What the same table shows instead — the fan is good and the SELECTOR is the defect

- `oracle_ade` **improves monotonically after the bump**: 0.9450 → 0.5902 → 0.5663 → **0.5254**.
  The best candidate in the fan is getting substantially better.
- `sel_gap` = `plan_ade − oracle_ade` **does not close**: 0.4510 / 0.4878 / 0.5681 / 0.3980 /
  0.3432 / 0.4715 — no trend across 2,650 steps.
- `rank_acc` sits at **0.000–0.375** and `frac_sel_2x_worse_than_oracle` at **0.25–0.50**: the
  selector picks a candidate **≥2× worse than the oracle on a quarter to a half of logged steps**.
- ⇒ At step 3,650 `plan_ade` **1.0251** vs `oracle_ade` **0.5254** — **the arm would be ~2× better
  if it merely chose correctly among candidates it already generates.**

⇒ **This is the TACTICAL family failing live in the flagship's own training log**, independent of
REF-C's manoeuvre head (§ the D-TAC1 stream) and of the sitclf work — three instruments now point at
selection rather than generation. ⛔ It is **not** visible in `g_op_fwd_ade_m`, which is why an
ADE-only read of this run says "healthy".

⚠️ **These are TRAINER-log numbers, not eval output.** Per the operating standard they are a curve
watch and are **not quotable as a result** — trainer val has run ~10 % optimistic vs `eval_*.py`
before. The 5 k gate must be adjudicated on `stack/scripts/run_gate.py`, on the four families, with
the paired episode-cluster bootstrap.

---

### 1.9 flagship-**v1arch** — `flagship-v1arch-v2bal-30k` — ✅ **COMPLETE at step 29999** (2026-08-05)

**The v1 ARCHITECTURE on more, better-distributed data.** ⛔ **Every `v2_*` lever in its own
`config.json` is `false`** — MEASURED off the run's `cfg` block on pod4, 2026-08-05:
`v2_anchor_tactical`, `v2_ego_to_planners`, `v2_gated_intent`, `v2_goal_decode`, `v2_labels`,
`v2_route_from_vision`, `v2_encoder_ego_decorr` all `false`; `v2_ego_dropout`, `v2_fa_dropout`,
`v2_nav_dropout`, `v2_traj_jerk` all `0.0`; `v21_route_labels` `false`. So **architecture is held
constant and only the data varies** — which is what makes the PI's question (*the effect of more
and better-distributed data*) attributable. ⚠️ **It is NOT a v2-architecture arm and must never be
quoted as one.**

| Field | Value |
|---|---|
| **Status** | ✅ COMPLETE, clean finish at step **29999**. Supervisor **adopted** it (`trainer ALREADY RUNNING outside this supervisor (pid 9076)`), did not launch it, and exited without relaunching. |
| **Location** | `tanitad-pod4:/workspace/experiments/flagship-v1arch-v2bal-30k/` (`ckpt.pt`, `ckpt_step5000.pt`, `ckpt_step15000.pt`, `ckpt_step20000.pt`, `config.json`, `train_log.jsonl`) |
| **Checkpoint shape** | keys `['grounding','model','opt','step']` — **no `head` key**. ⛔ `eval_flagship_v4.py` gates its full metric path on `is_v4 = … and ("head" in ck)`, so on this checkpoint it can ONLY run `MODE_A_canary_only_validation`: it exits 0, prints an ADE, and **emits no per-window `pred`/`gt` at all**. Use `taniteval/tools/eval_four_families.py`. |
| **Architecture** | `predictor` d_model 768 / depth 10 / heads 12 / window 8 / **action_dim 3** (`speed_input` true) · `tactical_policy` **n_maneuvers 5**, wp horizons [5,10,15,20], cadence 5 · `strategic_policy` n_commands 4, **n_route 3**, d_ctx 256, cadence 20 · `h15` enabled (mask_prob 0.5) · state_dim 2048 |
| **Corpus** ⛔ | `"v2_parity": {"parity": false, "checked": false, "clips_present": 9000}`, `"require_parity": false`. **This arm is OFF the parity corpus by design** (that was the experiment). ⛔ **21 of the 40 canonical val episodes are INSIDE its 9000-clip training pool** — see `LEAK_v1arch_val_2026-08-05.md`. Canonical-val numbers for this arm are train-contaminated and inadmissible. |
| **HF** ⭐ | `Sayood/tanitad-flagship-v1arch-v2bal` — **PUBLIC + GATED (`auto`)**, published 2026-08-05. `ckpt.pt` (3,302,203,998 B, the exact evaluated artifact), `config.json`, `summary.json`, `train_log.jsonl`, model card. Verified ANONYMOUSLY: metadata 200, `private False`, `gated auto`, and an unauthenticated `ckpt.pt` fetch returns **401 — the gate is enforced**, while the card (7,439 B) is publicly readable so the caveats reach a reader before the gate does. ⚠️ The milestone checkpoints are NOT published: `ckpt.pt` is the artifact every number below was measured on, and shipping the others invites *"which one produced this?"*. |
| **The admissible eval corpus** | `physicalai-oodval-6f4b94e4c7ce-q90` — PhysicalAI-AV's **own official eval split** (HF dataset `nvidia/PhysicalAI-Autonomous-Vehicles`, `ood_reasoning.parquet` under its `reasoning` prefix; split sizes `{train 1450, val 290}`), **290 clips, ZERO overlap** with the training pool, JPEG-q90 round-tripped to the training format. 6,382 windows / 290 episode clusters. |

#### Result — the first COMPLETE four-family block in the programme (`_complete: true`)

⛔ **ADE is one row of four.** Estimator: **episode-cluster bootstrap** over the 290 clips,
n_boot 2000. ⛔ **Not comparable to any canonical-val number** until other arms are scored here.

| family | headline | reading |
|---|---|---|
| — (ADE) | `ade_mean_4wp` **0.5752** [0.5370, 0.6142] · `fde_2s` **1.4018** [1.3040, 1.5010] | |
| **LONGITUDINAL** | `speed_bias` **+0.484 m/s** · `along_final_bias` **+0.943 m** · `ego_progress` **1.0795×** · time-gap at 15+ m/s **1.43 s** | ⛔ systematic **over-speed**, and MEASURED it is **71.95 %** of windows ahead at 2 s and **75.51 %** faster than the human — a **prior**, not a tail |
| **LATERAL** | `cross_mae` **0.0552 m** [0.0500, 0.0611] · `heading_mae` 0.806° · `curvature_bias` −0.000126 | tight; not where effort belongs |
| **TACTICAL** | κ **0.6033** (SUBSTANTIAL), agreement 0.8881 [0.8740, 0.9021] · **`seams_beneficial_of_3` = 0** | the manoeuvre label is honest; the **seam is FALSIFIED at this checkpoint** |
| **STRATEGIC** | `route_acc_follow` **0.8031** == `majority_straight_rate` **0.8031** · `follow_pred_distribution` **{left 0, straight 1737, right 0}** · `route_acc_nav` 1.0000 | ⛔ **no vision-only route skill at all** — a constant predictor. `route_acc_nav` is an **echo** of its own input. Confirmed **off-leak**. |

Distance-keeping (n = 2,846 lead windows): headway **25.53 m**, time-gap **5.76 s**, min-TTC
**14.73 s** (632 censored at the 30 s cap). Window states LEAD 3,002 / NO_LEAD 2,752 / NO_LABEL 628.

**JPEG-format control:** raw uint8 vs the q90 round-trip on the same 6,382 windows — max |pixel
delta| **185**, every metric moves **< 0.03** (largest: heading 0.0236°); tactical and strategic
identical. **q90 is the headline** because it is format-faithful.

⚠️ **Two harnesses disagree 0.8 %** on this corpus: `eval_flagship_v4.py`'s MODE-A canary gives
**0.5705**, `eval_four_families.py` gives **0.5752**. Recorded, not smoothed over; unresolved.

**Artifacts:** `TanitAD Research Lab/Benchmarks & Evals/Implementation/incoming/2026-08-05-v1arch-oodval-four-families/`
(RESULT.md + raw JSON) · protocol `EVAL_PROTOCOL_OODVAL_2026-08-05.md` · videos
`TanitAD Research Lab/Evaluation/Videos/v1arch-oodval-openloop-2026-08-05/` · pod4
`/workspace/evalout/` (windows dumps, lead block).

---

### 1.10 flagship-**v1.6** — `flagship-v16-unicycle` — ✅ **COMPLETE** (2026-08-06) — the unicycle trajectory readout on the FROZEN v1arch trunk

⛔ **NAME DISAMBIGUATION, load-bearing:** "v1.6" ALSO names §1.4b's `flagship-v16-ab-ft`
(2026-07, the arm behind the retracted "best-in-program" claim). These are **different
models**. Quote the registry key, never the bare "v1.6".

| | |
|---|---|
| **architecture** | `flagship-v1arch-v2bal-30k` trunk (encoder 87.02 M + predictor 91.36 M + policies), **entirely frozen** (md5 `c1157528…` proved identical before/after training) + `UnicycleStepReadout` **2.11 M** trainable — latent transition `(z_prev, z_hat)` → per-step `(accel, yaw_rate)`, integrated non-holonomically (`dy ≡ 0`, `yaw_rate` bounded by `\|v\|·κ_max`, v carried from the TRUE v0). ⛔ `speed_input=False, predict_delta=False` — the head reads ONLY the WM latents; the v0/feedback shortcut surface was REMOVED after run 4 failed the reliance gate at 0.0891 (`…/2026-08-06-v1-defect-triage/results/UNICYCLE_RUN4_RESULT.md`). |
| **training** | 3,000 steps, batch 32, AdamW lr 3e-4 cosine, 58 min on one A40. Loss = pos-L1 + 0.3·heading + 0.5·net-yaw + 0.05·accel-barrier + 0.05·jerk-barrier (barriers above the TRAIN-corpus human p99; dense 0.1 s grid). Train corpus: 600 eps of `epcache-physicalai-v2bal-4b7eeeac222d` (local copy). Head warm-started from `grounding.step.op`, zero-init output (= constant-velocity start). |
| **parity** | trunk untouched ⇒ inherits v1arch's parity (skip-hash `f09e44db` lineage). Eval corpus: `physicalai-oodval-6f4b94e4c7ce-q90`, 40 episodes, stride-1 rollout grid, **6,834 windows** — the SAME grid as every banked v1arch temporal/kinematic number. |
| **ckpt** | `pod4:/workspace/experiments/unicycle-readout-v2-latentsonly/unicycle_readout.pt` · **banked in-repo 2026-08-06**: `TanitAD Research Lab/Architecture & Inference/Implementation/incoming/2026-08-06-v1-defect-triage/results/unicycle_readout_v16.pt` (8.4 MB, md5 `81f7f3a19ad0da97fb55ed9270f2f884` verified matching the pod copy — single-disk risk closed) |

**RESULTS [TIER T0 — teacher-forced; see EVAL_DOCTRINE.md] — MEASURED 2026-08-06, paired episode-cluster bootstrap over 40 episodes, 2,000
draws** (`…/2026-08-06-v1-defect-triage/results/v16_full_eval.json.xz`). Δ = v1.6 − v1arch,
same windows, same frozen-trunk latent rolls (decoder-only contrast by construction):

| metric | v1arch | **v1.6** | Δ [CI95] | separated |
|---|---|---|---|---|
| ADE 2 s (m) | 0.3584 | **0.3398** | −0.0186 [−0.0706, +0.0293] | ✗ (parity) |
| speed bias (m/s) | +0.3793 | **−0.0265** | −0.4058 [−0.5162, −0.3022] | ✅ |
| along-final bias (m) | +0.7524 | **−0.0511** | −0.8036 [−1.0197, −0.5851] | ✅ |
| accel RMS (m/s²) | 2.9465 | **0.7172** | −2.2293 [−3.0886, −1.4641] | ✅ (human ≈ 0.91) |
| accel MAE (m/s²) | 1.8240 | **0.5499** | −1.2741 [−1.6534, −0.9324] | ✅ |
| jerk RMS (m/s³) | 36.1682 | **1.1334** | −35.0348 [−46.6907, −24.8134] | ✅ (human ≈ 1.71) |
| **net-yaw err (rad)** | 0.0307 | **0.0108** | −0.0199 [−0.0248, −0.0153] | ✅ (−65 %) |
| heading MAE (rad/step) | 0.0027 | **0.0015** | −0.0012 [−0.0015, −0.0009] | ✅ |
| cross-track MAE (m) | 0.0502 | **0.0363** | −0.0139 [−0.0193, −0.0091] | ✅ |
| replan shift (m, 0.1 s) | 0.0947 | **0.0604** | — | (point est.) |
| **replan accel jump (m/s²)** | 1.1310 | **0.1016** | — | (point est., **11×** lower) |

**WM-reliance** (canary-grade, 128-window fixed batch): final **0.6233 — gate PASS ≥ 0.5**;
per-arm decomposition shows real latents ~halve the heading error vs batch-mean latents at
every canary. Baseline control: the displacement readout scores 8.72 (cannot function without
latents), and its **frozen-latents arm collapses to the CV floor** — what both decoders consume
is the **predictor's rolled prediction**.

**DISTANCE-KEEPING — MEASURED 2026-08-06** (`…/2026-08-06-v1-defect-triage/results/v16_distance_keeping.json`,
built from a fresh 40-episode lead block — `lead_block_40.report.json`: 880 stride-8 windows, LEAD 419 /
NO_LEAD 329 / NO_LABEL 132; 5 clips lack `obstacle.offline`, 1 stationary clip fails registration — joined
row-for-row to the stride-8 subset of the SAME scored dump as the table above, no re-inference; paired
episode-cluster bootstrap, 30 lead-bearing episodes, 2,000 draws; sign below is **v1arch − v1.6** / **GT − v1.6**):

| metric | v1arch | **v1.6** | GT | v1arch−v1.6 [CI95] | GT−v1.6 [CI95] |
|---|---|---|---|---|---|
| min headway (m) | 25.23 | **25.52** | 25.39 | −0.238 [−0.385, −0.091] ✅ | −0.026 [−0.225, +0.153] ✗ |
| min time-gap (s) | 7.71 | **7.98** | 7.98 | −0.138 [−0.252, −0.049] ✅ | −0.010 [−0.064, +0.042] ✗ |
| min TTC (s) | 14.97 | **17.82** | 17.10 | **−2.818 [−3.892, −1.784] ✅** | −0.597 [−1.393, +0.099] ✗ |

Reading: v1arch is CI-separated **more aggressive** on all three (2.8 s lower min-TTC — the longitudinal
speed/accel defect showing up against real traffic), while **v1.6 is statistically indistinguishable from
GT on every distance-keeping metric** at this n. ⚠️ 40-episode subset grid, not the 290-corpus grid the
v1arch OOD-val LEAD numbers use — compare within this table only.

**⛔ Standing caveats:** (1) all trajectory numbers are **action-conditioned WM rollouts under
TRUE future actions — NOT closed-loop planning**; applies equally to both arms and to every
v1arch number banked before. (2) STRATEGIC UNAVAILABLE (no map — unchanged). ~~distance_keeping
UNAVAILABLE~~ — closed above; the 2026-08-06 claim "lead block not on pod4" was itself a **stale
absence-claim** (the 290-episode block and v1arch's complete LEAD JSON already existed at
`pod4:/workspace/evalout/` — `v1arch_oodval_q90_4fam_LEAD.json`, `families_unavailable=[]`).
(3) TACTICAL **declared-head** metrics are identical to v1arch's (policies untouched — the
declared dwell 0.55 s toggling defect is NOT fixed by v1.6 and still needs its own lever).
The **EXECUTED-manoeuvre** side, MEASURED 2026-08-06
(`…/results/v16_tactical_executed.json`, `classify_maneuver` over each window's 2 s path,
6,834 stride-1 windows; ⚠️ yaw at horizon from last-segment heading — the dump stores xy only):
agreement with GT-executed **v1arch 0.5016 → v1.6 0.7694**; executed toggle rate v1arch 0.0620
→ v1.6 **0.0309** vs GT 0.0318 — paired Δ(v1.6−v1arch) −0.0311 [−0.0462, −0.0177] separated,
Δ(v1.6−GT) −0.0009 [−0.0066, +0.0055] NOT separated; executed dwell 2.61 s → 4.38 s (GT 3.52 s
— v1.6 slightly over-steady: it under-executes `accelerate`, 577 vs GT 975, the conservative
tail of its speed profile). v1arch's executed distribution over-calls `accelerate` 2,668 vs
GT 975 — the longitudinal defect visible in decision space. (4) reliance CI not computed
(canary batch); families CI'd as above.

### 1.11 flagship-v1.7 — `flagship-v17-speedloss` — pre-registered run 6, outcome **B**

**MEASURED 2026-08-06** (`…/2026-08-06-v1-defect-triage/PREREG_V161_SPEEDLOSS.md` — gates and
both outcomes were committed BEFORE launch). v1.6's exact recipe + **one change**:
`--w-speed 0.5` speed-profile L1. Trunk frozen; head 2.11 M latents-only; 3,000 steps, 55 min.
**ckpt:** `pod4:/workspace/experiments/unicycle-readout-v3-speedloss/unicycle_readout.pt`, banked
in-repo as `results/unicycle_readout_run6.pt` (md5 `e389f638cc2e7ac4d67bf57479936b7f`).

**Gates verdict [TIER T0 — teacher-forced; see EVAL_DOCTRINE.md] — the PRIMARY gates FAILED;
the pre-registered hypothesis is REFUTED:**

| gate | target | measured (eval-grade, same 6,834-window grid) | verdict |
|---|---|---|---|
| P1 decel response ratio | ≥ 0.40 | **0.1547** (v1.6: 0.1623 — unchanged) | ❌ |
| P2 accel lag | ≤ +0.15 s | **+0.173 s** (from +0.28) | ❌ |
| N1 ADE vs v1.6 | not CI-worse | **−0.0549 [−0.0713, −0.0412] CI-BETTER** (0.2849 vs 0.3398) | ✅ |
| N2 jerk RMS | ≤ 3.42 | 1.567 (human 1.71) | ✅ |
| N3 net-yaw | not CI-worse | Δ +0.0001, not separated | ✅ |
| N4 reliance | ≥ 0.5 | **1.1849** (>1: cannot function without WM) | ✅ |
| N5 replan accel jump | ≤ 0.30 | 0.125 *(GT-frame approx transform)* | ✅ |

⇒ **Outcome B binds:** the position-loss hypothesis for the decel ramp is refuted for the
speed-L1 lever — near-term response barely moved while everything global improved. The next
pre-registered lever is the **event-weighted near-term accel-matching term**, NOT weight tuning.
v1.7 **is** CI-separated better than v1.6 on ADE (−16 %) and speed MAE (−0.072 [−0.094, −0.051]),
with every non-regression gate green — registered as the best open-loop head in the lineage,
**not** as the lag fix. Speed_l1 evidence: `results/run6_train_log.jsonl.xz`; analysis:
`results/closed_loop_analysis.json`.

### 1.12 SELF-ACTION OPEN LOOP (decoder-conditioned predictor) — MEASURED 2026-08-06 [TIER T1 — the PRIMARY OFFLINE eval per EVAL_DOCTRINE.md]

> ⛔ **RE-LABELLED 2026-09-02 (PI ruling).** This section was titled "CLOSED-LOOP" and every figure in it has been quoted as a closed-loop result. It is **OPEN LOOP**: the predictor consumes its own actions, but the trajectory never reaches the ego data, which keeps arriving from the recording. The MEASUREMENTS BELOW ARE UNCHANGED AND REMAIN VALID — only the word changes. See `RETRACTION_LOG.md` entry #13. ⛔ **This banner first claimed no true closed-loop number existed; that was FALSE (RETRACTION_LOG #14).** ⭐ **We DO have closed-loop numbers**: the AlpaSim/NuRec panel of 2026-08-03 (PROGRAM_OVERVIEW §5.0.1) — 9 rollout starts x 50 ticks in a reconstruction RENDERED ON THE JETSON THOR, 437 paired windows, four families, `stack/experiments/alpasim-gsplat/`. ⚠️ But the scene has **no reactive agents**, so safety-grade metrics (collision, off-road) remain out of reach — and **neither refav1 nor refcv3 has been through that harness**.

> ⛔⛔ **AND THAT PANEL HAD NO FLOOR — CORRECTED 2026-09-04. Its headline is 98.75 % a model
> losing to a straight line.** The panel's quoted contrast is `flagship-v1 − refc-base`
> `ade_0_2s` **+7.1642 [+5.2654, +8.9661]** (437 paired windows). Scored against a **trivial
> constant-velocity control** (`cl_ha0`: `a = 0`, `kappa = 0` at the measured `v0`) driven
> through the **identical** rollout/render/metric path, on the **same 437 windows** with the
> **same paired episode-cluster bootstrap**, it decomposes exactly:
> `flagship-v1 − cl_ha0` = **+7.0745 [+5.1151, +9.0440]** (separated — the FLOOR wins) minus
> `refc-base − cl_ha0` = **−0.0897 [−0.4029, +0.1994]** (**indistinguishable from doing
> nothing**), and **+7.0745 − (−0.0897) = +7.1642**, the published number to four decimals.
> ⇒ **`+7.1642` is a valid measurement of flagship-v1's failure and is NOT evidence that
> refc-base drives.** ⛔ Never quote it again without this decomposition.
>
> ⛔ **The same correction applies to the 2026-09-04 refcv3 panel.** `refcv3 − cl_ha0` =
> **+0.1307 [−0.6213, +0.8809]** and `refc-base − cl_ha0` = **−0.0897 [−0.4029, +0.1994]** —
> **neither arm is separated from the trivial control**, and the best `ade_0_2s` on the scene
> belongs to a trivial constant-turn-rate extrapolation (`cl_ha0_ext` **2.6552 m**;
> refc-base 2.6554, `cl_ha` 2.6651, `cl_ha0` 2.7452, refcv3 **2.8755**, flagship-v1 9.6955).
> That panel's verdict line *"refcv3 drives closed-loop"* is **not supported by its own
> instrument once the floor is present**; the supportable form is *"refcv3 completes a
> closed-loop rollout; its `ade_0_2s` is not separated from the trivial control's."*
> ⭐ What the models **do** buy is LATERAL: vs `cl_ha0`, refcv3 wins every lateral metric
> (cross-track −1.6906 m, heading −0.0716 rad, curvature −0.0026 1/m, yaw-rate −0.0284 rad/s)
> and **no** longitudinal one; and the floor **beats** refcv3 on `manoeuvre_plan_eq_logged`
> (−0.1517 [−0.2736, −0.0489]).
>
> ⭐ **Cross-corpus replication of the open-loop finding.** The same three floors run through
> `openloop_drive.py` on the same NuRec scene give `refcv3 − cl_ha0_ext` = **+0.3558
> [+0.0224, +0.6981]**, separated, floor wins — the same sign as the PhysicalAI read
> (`os − ha` = +0.1423 [+0.1187, +0.1658], 4,823 windows / 141 episodes, `refcv3_arm.py`)
> through a **different instrument on a different corpus**.
>
> **Instrument:** `KinematicFloorPolicy` in `stack/experiments/alpasim-gsplat/closedloop_drive.py`
> (`--arm cl_ha0|cl_ha|cl_ha0_ext`) and `openloop_drive.py --floor …`; guards in
> `stack/tests/test_closedloop_floor.py` (29). **Controls:** determinism and
> render-independence both **BIT-IDENTICAL 450/450 steps** and `delta = 0.0` with a
> zero-width CI on 13/13 scored metrics; `cl_ha0`'s commanded steer and accel read **exactly
> 0.0** on all 450 steps. **Raw + full four-family tables:**
> `taniteval/results/2026-09-04-closedloop-floor/` (`RESULT.md`, `FLOOR_SUMMARY.json`, `raw/`).
> ⚠️ **n = 1 SCENE**, 9 rollout starts as bootstrap clusters — a provisioning ceiling (2 of 79
> NuRec dirs hold a real volume, and one of those is in refcv3's training set).

**The predictor rolled on the DECODER'S OWN actions** (steer = atan(2.9·κ), accel direct — the
`signals_at` contract), no recorded future anywhere; perception context unchanged (imagination
closed loop, not re-perception). `tools/closed_loop_dump.py` → `results/closed_loop_analysis.json`;
grid identical to §1.10 (o16 arm reproduces the banked v1.6 dump **byte-exactly, max |Δ| = 0.0**).

| metric | v1.6 open | v1.6 closed | v1.7 open | v1.7 closed | CV floor |
|---|---|---|---|---|---|
| ADE (m) | 0.3398 | **0.4714** (+0.132 [0.112, 0.152]) | 0.2849 | **0.4616** (+0.177 [0.148, 0.208]) | 0.5352 |
| net-yaw err (rad) | 0.0108 | **0.0725** (×6.7) | 0.0109 | 0.0761 | — |
| speed MAE (m/s) | 0.441 | 0.606 | 0.369 | 0.598 | — |
| **S-curve reproduction** | **0.9785** | **0.0538** | 0.9785 | 0.0430 | 0 |

**⛔ The finding that re-frames the open-loop numbers:** the **hold-action arm reproduces 0.0 %
of S-reversals** (and closed-loop ~5 %) vs 97.9 % open-loop — the counter-steer in the open-loop
eval came from the TRUE-action conditioning, **not from vision**. Open-loop LATERAL skill is
largely an action echo; closed-loop the stack drives near-straight with speed control, retaining
**~33 %** of its open-loop ADE advantage over CV (v1.6: (0.535−0.471)/(0.535−0.340)). The §1.10
vision-attribution (35 % of the CV gap, swap-latents) still holds at the ADE level — vision
carries speed/scene content — but the lateral reversal channel specifically is action-driven.
This is the measured content of the standing "NOT closed-loop planning" caveat, and the
programme's next lever set (policy-actions closed loop, lateral-capable heads, MPC-style search
over the predictor) starts from these numbers.

### 1.13 v5.8f wedge ladder — W1/W2/W2b (X0-lite) — MEASURED 2026-08-09 [TIER T0 diagnostic on the v5f 30k fan]

One GPU pass over the exact §1.8 grid (881 windows, oracle goal, `sel_idx` = the head's own
pick), full 256-candidate `anchor_traj` fan in **float32** (an f16 first pass gave the same
census to 3 decimals — the jitter is model output, not storage precision). Artifacts:
`…/incoming/2026-08-07-hierarchical-wm-redesign/{x0_lite_f32.json, tools_x0_lite.py}`.
Point estimates on the fixed grid; no interval computed (wedge diagnostic, not an eval row).

| quantity | value |
|---|---|
| **W1 (PRE-REGISTERED gate: kinematic re-rank of top-8 closes ≥ 30 % of sel_gap)** | **REFUTED: −16.7 %** (re-rank WORSENS: sel ADE 0.4011 → 0.4351; gap 0.2036 → 0.2376) |
| W2 census: fan steps violating \|a\|≤4 ∨ \|yr\|≤0.33v+0.05 | **97.6 %** of all 256×20×881 steps |
| W2 census: candidates infeasible (>5 % bad steps) — selected / oracle / all | **100 % / 100 % / 100 %** |
| W2: mean \|accel\| over ALL candidates | 252.1 m/s² |
| W2: selected-candidate accel MAE | **8.10 m/s²** — cross-validates §1.8 four-families' 8.11 on an independent code path |
| W2b (exploratory, NOT pre-registered): 3-tap [.25 .5 .25] smoother | sel ADE 0.4011→**0.3975**, oracle 0.1975→**0.1879**, sel accel MAE 8.10→**3.09**, sel mean \|yaw-rate\| 81.9→49.0 °/s, still 32 % steps infeasible; smoothed-cost re-rank still fails (−17.1 %) |

**Reading.** The fan's step-level jitter is truncated-denoise residue AROUND the true path —
smoothing improves BOTH ADE numbers, which noise-around-signal predicts and signal-content does
not. Consequences: (1) any waypoint-space kinematic cost ranks jitter, not manoeuvre quality —
W1's failure is structural, so **W7 (WM-roll re-rank) must run on a kinematically clean fan**;
(2) a free smoother is a partial "W4-lite" (accel 3.09, still 2× the W4 gate of 1.5) — worth
stacking, not a substitute; (3) **W4 (unicycle-anchor emission head) stays the load-bearing
v5.8f wedge**, launched 2026-08-09 ~22:45Z on pod5 (`train_v58f_unicycle_head.py`, gates
pre-registered in `w4_gate.json`: selected accel MAE < 1.5 ∧ oracle ADE ≤ 1.10×0.1975).

**W4 RESULT — MEASURED 2026-08-10 [TIER T0 diagnostic, same 881-window grid]: both
pre-registered gates PASS.** `UnicycleEmission` (109,096 trainable params, 2-layer MLP off the
offset-head query, a=4·tanh / κ=0.2·tanh, unicycle-integrated; trunk+head frozen, md5-identical
before/after; 4,000 steps, 5.7 h — two prior attempts died in the 2026-08-10 ~05:00Z MooseFS
I/O incident, third ran clean). Artifact: `…/2026-08-07-hierarchical-wm-redesign/w4_gate.json`;
weights: HF `Sayood/tanitad-flagship-v5f-w120` `/w4/`.

| quantity (new unicycle fan vs original, SAME grid) | new | original |
|---|---|---|
| oracle ADE | **0.1077 m** | 0.1991 m |
| selected-candidate accel MAE | **0.774 m/s²** (winner 0.261; census-violation frac **0.0**) | 9.297 m/s² |
| selected ADE (FROZEN selector's pick) | 0.7933 m | 0.4056 m |

**Reading.** The re-parameterised fan is feasible BY CONSTRUCTION *and* its oracle nearly
halves — the waypoint jitter was hiding coverage, not providing it. The one regression is the
**frozen selector**: its scores were learned against the old fan's geometry, so its argmax on
the new fan is near-uninformed (0.79 ≈ CV-floor territory). That is a selector-calibration
defect, NOT a fan defect — and it is exactly the seam W7 (MPC re-rank) and an L4-style selector
re-distill were built for. Next rung: re-rank/retrain the SELECTOR on the frozen new fan
(cheap, selector-only) — pre-register before running. Estimator note: corpus-grid point
estimates; the episode-cluster bootstrap runs before any leaderboard/publication claim.

**W4b RESULT (feat variant) — MEASURED 2026-08-10 ~18:20Z, held-out 881 grid, per
PREREG_W4B_SELECTOR.md: G1 FAILED, G2 engaged, pruner NOT viable.** Selected ADE **0.5600**
vs gate ≤ 0.45 (frozen-selector reference 0.7933 — the rescorer recovers a large fraction but
not enough); top-8 oracle **0.3185** vs pruner threshold ≤ 0.15 (full oracle 0.1077 — the
rescorer's ranking does not concentrate the good candidates). ⚠️ The TRAIN monitor sat at
0.21–0.33 while held-out is 0.56 — the rescorer memorises train-window selection rather than
generalising it; the offset-query feature alone does not carry a generalising selection
signal for the unicycle fan. Per the prereg's bound G2 consequence: **W7 (WM-roll re-rank on
the clean fan) is now the primary selection mechanism** for v5.8f; the kin variant (adds
(a,κ) inputs) is running and reported when it lands. Artifact:
`…/2026-08-07-hierarchical-wm-redesign/w4b_gate_feat.json`.

**W4b kin variant — MEASURED 2026-08-10 ~21:30Z: G1 FAILED IDENTICALLY** (held-out selected
ADE **0.5637** vs feat's 0.5600; top-8 oracle 0.3155, pruner not viable). Adding the
candidates' own (a,κ) kinematics to the scorer moved the held-out number by <0.004 —
**the failure is not the input surface; pooled-feature per-candidate scoring on this trunk
memorises train-window selection.** Per PREREG_W4C_SPATIAL_SCORING.md this ACTIVATES W4c
(spatial cross-attention scoring, the REF-C conf mechanism, no grafts/gating) as the last
fast-selector attempt; its G-null retires fast scoring to a W7-distillation target.
Artifact: `w4b_gate_kin.json`.

**W4c RESULT — MEASURED 2026-08-11 ~00:50Z: G-NULL ENGAGED — the spatial port ALSO fails**
(held-out selected ADE **0.6609** vs gate ≤ 0.45; entropy 5.37 — still smeared; final
train-vs-heldout gap 0.139 — the memorisation signature persists even with spatial
attention + dropout). **Three independent scoring surfaces (pooled query / +kinematics /
spatial cross-attention) have now failed the same held-out gate.** Per the bound G-null:
⛔ **fast per-candidate scoring on this trunk is RETIRED** — no fourth attempt without new
evidence; selection moves ENTIRELY to **W7 (WM-roll re-rank)**, and a fast selector may
return only as a DISTILLATION of W7 (L4). Scientifically this is the programme's own thesis
arriving by elimination: the selection information is not in light readouts of the trunk's
features — it is in the CONSEQUENCES, i.e. rolling the world model. Artifact:
`w4c_gate.json`.

### 1.13b E4.4 — tactical stage-0, first trained instance — MEASURED 2026-08-10 ~21:50Z [TIER T0 diagnostic, 881-grid val, n@4s = 761]

**Pre-registered gate (goal FDE@4s < CV-extrapolated): FAILED — but by SELECTION, not
generation.** Goal FDE of the SELECTED tactical goal: 5.89 / **12.86** / 21.50 m at 2/4/6 s
vs CV baseline 1.65 / 6.09 / 12.46. The FAN's oracle: 2.38 / **5.28** / **9.92** —
**the 8-candidate goal fan BEATS CV at 4 s and 6 s; the selector throws the advantage away**
(sel_gap_tac 8.95 in the mixed-unit ordering quantity). Trainer: `train_tactical_stage0.py`
(6.39 M trainable on the frozen trunk, 4,000 steps + eval-only gate recovery after the
reporting-bug fix `0f6367e`). Artifact: `e44_gate.json`.

**Cross-level finding (programme-defining, now measured at BOTH hierarchy levels):**
operative fan oracle 0.108 vs selected 0.56–0.79; tactical fan oracle 5.28 vs selected
12.86. **Fans generate adequate hypotheses; learned pooled-feature selectors fail to find
them.** Convergent suspects: (a) the scoring features (W4c tests the spatial-attention
alternative), (b) the ranking objective itself (margin at GT-nearest under a MIXED-UNIT
error for the tactical level — flagged by the artifact's own units_note), (c) selection as
argmax at all (W7's roll-and-cost is the structural alternative). E5 goal-conditioning
should train with ORACLE (hindsight) goals and treat predicted-goal selection as the
separately-gated component it has now proven to be.

### 1.13c STAGE-A POST-TRAINING — MEASURED 2026-08-11 ~07:20Z [TIER T1-diagnostic, 881 grid]: **ALL GATES PASS — the action interface is REPAIRED**

Predictor-only post-training (`train_stage_a.py`, 3,000 steps, L_ctrl response-form vs the
unicycle analytic + L_factual + L_scene; encoder/head/emission frozen, md5-proof). Before →
after on the full held-out W3 pack: **lateral gain 0.27 → 0.971/0.966** (gate [0.5, 2.0]);
**longitudinal sign 0.745/0.787 → 1.0/1.0** (gate ≥0.95); lateral sign stays 1.0;
longitudinal gain 0.972 (reported); **P6 subspace stays exactly 3-dim**; no-harm passed.
The single root defect behind the action echo, the three scoring failures and W7's ceiling
is closed at head-scale cost. Repaired ckpt: `/workspace/experiments/stage-a-predictor/ckpt_stage_a.pt`
(pod copy gone — hosts terminated; durable copy verified 2026-08-18 on HF
`Sayood/tanitad-flagship-v5f-w120` at `release/v58f/ckpt/` `ckpt_stage_a.pt`, per the
`stack/scripts/release_v58f.py` manifest + HF tree listing);
artifact `stage_a_gate.json`. W7-on-repaired (K=32) ran ~07:35Z: gate FAIL by INSTRUMENT
COMPOSITION (the frozen-trunk-trained W4 head/selector don't compose with the repaired
trunk — §1.14), while roll-cost calibration nearly doubled (ρ 0.716) — the repair's
signal survives; W4r head refit on the stage-A trunk is the queued next pairing.

### 1.14 v5.8f — FIRST ASSEMBLED T0 NUMBERS — MEASURED 2026-08-10 ~22:35Z [TIER T0, 881 grid; families + cluster-CI rescore pending on the banked windows]

Assembly = frozen v5f-30k trunk + W4 UnicycleEmission fan + selector per gate
(`tanitad/models/v58f.py`, eval `eval_v58f.py`; artifacts HF `/v58f/`, windows banked for
rescore). Two arms, same 881 windows:

| arm | selected ADE | oracle ADE | sel accel MAE | vs v5f baseline (0.4011 / 0.1975 / 8.10) |
|---|---|---|---|---|
| **v58f rescorer-top8-kincost** (gate-decided) | **0.4815** | **0.1077** | **0.515** | ADE +0.08 WORSE · oracle 1.8× BETTER · accel **16× BETTER** |
| v58f frozen-argmax (control) | 0.7933 | 0.1077 | 0.774 | reproduces the W4 selector-mismatch reference |

**Honest reading.** v5.8f currently trades +0.08 m selected ADE against a 16× kinematic
improvement (0.515 vs 8.10 m/s², violations ~0) and a fan whose oracle nearly halves. The
whole deficit is SELECTION (sel_gap 0.374 vs v5f's 0.204) — and unlike v5f's, this gap sits
over a feasible fan with 0.37 m of recoverable headroom. Selection ladder state: W4b
feat/kin FAILED (memorisation), W4c (spatial attention) TRAINING, W7 (WM-roll re-rank)
primary. Notable: top8+kinematic-cost (0.4815) beats the trained rescorer argmax (0.560) —
on a clean fan the W1-refuted kinematic cost becomes USEFUL as a tie-breaker, exactly as the
fusion doc predicted. NOT yet a release row: four families + episode-cluster CIs on the
banked windows, then T1 (E1.4), complete it.

**W7 RESULT + K-SWEEP — MEASURED 2026-08-11 ~02:45Z [T0, 881 grid]: gate FAILED at every K,
and the failure CONVERGES the night onto one root cause.** K=8: sel 0.5772 (shortlist oracle
0.4401 — pruner-starved) but the roll-cost is the programme's FIRST CALIBRATED selection
signal (Spearman ρ 0.399 vs 0.05–0.26 for every learned scorer). K=32/64: shortlist oracle
improves hugely (0.182 / 0.142) yet selection stalls (0.5173 / 0.5319) and cost-calibration
COLLAPSES (0.106 / 0.047) — with many similar good candidates, the WM's rolled consequences
barely differ, so the cost drowns. **Why: W3 measured the WM's action-response gain at ~0.27
(¼ physical). W4b/W4c's scoring failures, W7's ceiling, and §1.12's action echo are ONE
DEFECT: the trunk under-weights actions in its rollout.** ⇒ **Stage-A post-training
(V18 E3.4: L_ctrl gain repair, targets measured by W3 — lateral gain into [0.5, 2],
longitudinal sign ≥95 %, preserve the 3-dim action subspace) is THE critical path** for
selection AND closed-loop capability; W7 re-runs after it. Artifacts:
`…/incoming/2026-08-07-hierarchical-wm-redesign/w7_gate_k8.json` + `w7_gate_k32.json` + `w7_gate_k64.json`.

**W7-ON-REPAIRED (stage-A trunk, K=32) — MEASURED 2026-08-11 ~07:35Z [T0, 881 grid]: gate
FAIL (selected 2.3468 vs thr 0.4505; frac closed −2.27) — but the failure is INSTRUMENT
COMPOSITION, not a repair verdict.** Mechanism inside the same artifact: the in-run FROZEN
selector on the recomputed fan reads **3.448** (banked 0.7933 on the frozen trunk) and the
fan oracle degrades **0.289** (banked 0.1077) — stage-A necessarily moved the trunk's
feature/state distribution, and the W4 emission head + frozen selector, both trained on
FROZEN-trunk features (`w4_meta.w4_base_ckpt = ckpt_30k_final.pt`), no longer compose with
it; winner-in-shortlist only 19.6 %. Evidence FOR the repair in the same run: across-window
roll-cost calibration **ρ 0.7164 [0.5847, 0.7696]** (episode-cluster bootstrap, n=881; P7
gate PASS — ~1.8× the frozen trunk's 0.399, the strongest calibration measured in the
programme), and W7's pick ≤ the in-run frozen pick on **71.1 %** of windows. Families
stated per the 2026-08-02 rule: LON speed MAE 0.989 m/s, accel MAE 1.067; LAT heading MAE
0.173 rad, curvature MAE 6.05 pm, yaw-rate MAE 0.250; TACTICAL winner-hit 0.9 %, sel-rank
29.9 %; STRATEGIC n/a (no route label — settled). ⇒ **W4r: refit the 4000-step unicycle
emission head on the stage-A trunk (cheap), then W7 re-runs — that pairing is the selection
verdict.** Artifact `w7_gate_repaired_k32.json`; per-window arrays `w7_eval_windows.pt`
(pod5, `w7-repaired-k32/`).

**P1/P2 (decodability battery) — MEASURED 2026-08-11 ~02:30Z [T0-diagnostic]:** driving-state
decodability from the PREDICTED latent EXCEEDS the encoded one (speed R² 0.99 vs 0.73,
curvature 0.84 vs 0.51, yaw-rate 0.86 vs 0.80 at k=5) — the rollout carries the
action-implied state strongly (caveat stamped: partly the action conditioning itself, the
P5/T1 lens applies). Lead-gap probe NOT JUDGEABLE (negative R² both sides — the
class-agnostic join needs the vehicle-class filter; instrument fix queued, not a model
verdict). Artifact: `p12_gate.json`.

**W7-FULL (selector-free, all 256 candidates) — MEASURED 2026-08-12 ~00:15Z [T0, 881
grid, pod4]: GATE FAIL 3.3348 vs 0.4505 — and it closes the selection question with a
MECHANISM, not another confound.** This run removed every stale component at once: the
repaired stage-A trunk, the W4r head refit on it, NO shortlist (topk = 256, so
`winner_in_shortlist_frac` = 1.0 — the true best candidate is always available), selection
= argmin of roll-cost + kinematic cost. Result: fan **oracle 0.1273** (excellent) but
**selected 3.3348**, sel_gap 3.207; the frozen selector on the same fan reads 4.4159, so
W7 beats it on 67.5 % of windows and still fails absolutely.
**The diagnostic pair that explains it:** the cost's *within-window* rank correlation over
the 256 candidates is **ρ_mean 0.445 / ρ_median 0.497** (it ranks broadly correctly) while
*across-window* calibration is ρ 0.3185 [0.2064, 0.4086] — yet the **argmin** is 26× the
oracle. That combination is the **winner's curse**: with a noisily-correlated cost over 256
candidates, the minimiser selects for cost UNDER-estimation, not for quality, and enlarging
the candidate set makes argmin worse — the same direction as the earlier frozen-trunk
K-sweep (0.577 → 0.517 → 0.532 at K = 8/32/64). ⇒ **Two consequences, both load-bearing:**
(1) **v5.8f ships the FROZEN-trunk assembly** (rescorer-top8+kincost, selected 0.4815
[0.393, 0.577], §1.14 above) — the stage-A trunk's physics is better but every frozen
consumer trained on the old features mis-ranks on it (frozen selector 0.7933 → 4.4159),
and **you cannot repair a trunk and keep its planner**; (2) that sentence IS the staged-
training argument for v6 — consumers must be (re)trained ON the trunk they consume
(S-W → S-T → S-S), and argmin-over-a-large-fan must be replaced by a
noise-robust rule (top-m aggregation / sharpened cost), pre-registered before it is used.
Artifact: `w7_full_gate.json`; per-window arrays `/workspace/experiments/w7-full-roll/w7_eval_windows.pt`
[⛔ UNBANKED — lived on pod4 (terminated) per this block's header, emitter `stack/scripts/w7_roll_rerank.py:715`;
never committed, and NOT in the v5.8f HF release (tree listed 2026-08-18)].

**P8 BEV-OCCUPANCY READOUT (attempt 2) — MEASURED 2026-08-12 ~00:05Z [T0-diagnostic,
881 grid, pod4]: GATE PASS — the PREDICTED latent retains the environment.** Attempt 1's
all-empty collapse was an instrument failure (unweighted BCE on overwhelmingly empty
rasters, IoU 2.7e-4 — see `p8_gate_attempt1.json`); attempt 2 (measured `pos_weight`
79.7 from 1.239 % positive cells, + soft-Dice, + a 9-point threshold sweep with τ* chosen
on the ENCODED arm — the conservative side) lifts the readout **74×** and makes the gate
computable: at k=10, **IoU(decode(ẑ)) 0.01869 vs IoU(decode(z_enc)) 0.02005 → retention
ratio 0.932** (gate ≥0.80) at **τ* = 0.7** (interior maximum of the sweep;
0.0149→0.0191→0.0180 across 0.05→0.7→0.8). ⇒ **rolling the predictor forward loses only
~7 % of the scene the encoder itself exposes** — the environment survives prediction, which
is the property P8 exists to test. **Object permanence (P4's gate, now VISUALISED):
occluded-agent recall is NOT worse than visible — enc 0.2178 occluded vs 0.1881 visible;
pred 0.1743 vs 0.1717 at k=10** (n 194/548), i.e. the latent carries agents the camera
cannot see. ⚠️ Honest limitation stamped: the ABSOLUTE IoU is low (~0.02) — a 1 M-param
readout on frozen latents against sparse rasters — so the admissible claim is the
RETENTION RATIO (one instrument, two inputs), not the absolute occupancy quality; and the
occluded≥visible parity must be re-checked against a diffuseness control before it is
quoted as permanence on its own. Artifacts: `p8_gate_attempt2.json`; reel
`p8-occupancy-c/reel/` (camera | decode(ẑ) | belief∩truth at the same τ*).

⛔⭐ **P4 PREDICATE STAMP — MEASURED 2026-08-16, and it changes how this row may be
read AND how it may be "fixed".** The join's `occ` flag (`build_obstacle_join.
visibility_occ`) and `bev_raster.fov_mask` are **THE SAME PREDICATE** — 0 of 7 680 cells
disagree at every half-angle tested (30/60/90/117/120/150/179°), and the two defaults are
**bit-identical** IEEE doubles (`0x1.0c152382d7365p+0`); they differ only in granularity
(agent centre vs cell centre). Three consequences:
(1) ⛔ **The `occluded` arm IS the out-of-field set, so the `_infov` twin that the
2026-08-16 `bev_raster` consumer audit added everywhere else MUST NOT be added here — it
would EMPTY the finding, not correct it.** MEASURED over 10 000 occluded agents per
extent: a sub-cell agent keeps 0.0–1.5 % of its cells, an automobile 10.8 % (60.4 %
emptied outright), a heavy truck 26.7 % — the survival fraction **rises with vehicle
length**, i.e. the twin re-selects the population by extent. Guarded by
`stack/tests/test_p4_fov_predicate.py`, which fails if a twin is ever added.
(2) ⚠️ **The two arms are DISJOINT REGIONS, not just two visibilities** — the occluded arm
is scored entirely inside a 590-cell wedge (7.68 % of the grid, all at x < 9.24 m) and the
visible arm over the other 92 %. That is the concrete form the required diffuseness
control must take: `--p4-region-control` (`train_p8_occupancy.py`) adds
`visible_near`/`visible_far` at the same range boundary and reports
`occluded_over_visible_near` — **≈1.0 ⇒ the gap is REGIONAL, not permanence; >1.0 ⇒ it
survives.** Pre-registered with both outcomes; NOT YET RUN (needs `p8_head.pt` + the join
file on a pod; ~5 min GPU).
(3) ⚠️ **The `pred` half of the sentence above is k=10-only.** Re-read of the banked
artifact across all four k: the ENC ordering occluded > visible holds at k = 5/10/15/20,
but the PRED ordering holds at **k = 10 alone** and reverses at 5/15/20 (−0.0035 /
−0.0034 / −0.0057). k=10 is the pre-registered gate k, so the choice is principled — but
quote the enc arm, or quote the pred arm *with* this. Also: the join flagged at the
sensor's 120° while the encoder saw the 117° sub-frame, which puts unseen agents in the
*visible* bucket and can only SHRINK this gap ⇒ the banked number is **conservative**.
Artifacts: `…/incoming/2026-08-16-p4-fov-predicate/P4_FOV_PREDICATE.md` +
`raw/p4_predicate_identity.json`; both `p8_gate_attempt1.json` + `p8_gate_attempt2.json` annotated in place.

**I4a IMAGINATION ABLATION — MEASURED 2026-08-11 ~19:40Z [T0, 881 grid]: the imagination
channel is LOAD-BEARING, not decorative.** Three arms, same checkpoint, same grid, only the
imagination input changed (`eval_flagship_v4 --imagination-ablate`): **intact ADE 0.4011**
(byte-matches the banked v5f baseline — an in-run instrument-parity proof), oracle 0.1975,
miss@2m 0.149; **zeroed 7.6493** (19× collapse; oracle 1.457, miss@2m 0.805); **shuffled
1.2492** (3.1×; oracle 0.426). The ordering zero ≫ shuffle ≫ intact is the discriminating
result: shuffling preserves the marginal statistics and destroys only the
window↔consequence correspondence, so the planner is reading imagination as CONTENT, not
as a bias term. ⚠️ Caveat stamped: the head was TRAINED with imagination present, so this
measures the dependence of THIS architecture, not the value of retraining without it;
I4b (occluded-split stratification) is the next refinement. Artifacts: three JSONs in
pod5 `/workspace/experiments/i4a/` (local stems flagship-v5f-w120-30k-i4a-none/zero/shuffle;
pod terminated, never committed) — durable copies verified 2026-08-18 on HF
`Sayood/tanitad-flagship-v5f-w120` at `release/v58f/gates/` as `i4a_none.json` /
`i4a_zero.json` / `i4a_shuffle.json`, per the `stack/scripts/release_v58f.py` manifest +
HF tree listing; banked in-repo (md5-verified against that manifest) at
`…/incoming/2026-08-18-v58f-artifact-banking/gates/i4a_none.json` + `i4a_zero.json` +
`i4a_shuffle.json`.

**W4r + W7-w4r — MEASURED 2026-08-11 ~19:10Z [T0, 881 grid]: the repair arc closes on ONE
remaining stale part.** W4r (unicycle head refit ON the stage-A trunk, 4000 steps, trunk
md5-frozen): **GATE PASS — fan oracle 0.1273** (cap 0.2173 vs the 0.1975 reference ✓),
winner accel MAE 0.276, selected-accel 0.697, violations 0.0. The fan on the repaired
trunk is HEALTHY. Same fan through the FROZEN selector: selected **4.416** — and W7-w4r
(K=32, frozen-selector shortlist) FAILS at **3.614** (thr 0.4505) because the shortlist
itself is poisoned: fan oracle 0.127 vs shortlist ceiling set by a selector still trained
on frozen-trunk features. Chain of eliminations now complete: trunk repaired (§1.13c),
head refit PASS, roll-cost calibrated (ρ 0.716) — **the frozen selector is the last stale
component, and it sits in W7's PRUNER, not its cost.** ⇒ **W7-FULL queued (topk 256 = no
shortlist, selector-free): roll-cost + kinematic cost over the whole healthy fan — the
first selection read of the fully-repaired pipeline with NO stale part anywhere** (pod4,
behind p8c; W4r head relayed via HF /battery/). Artifacts: `w4r_gate.json`,
`/workspace/experiments/w7-repaired-w4r-k32/w7_gate.json` (pod5, terminated — durable copy
verified 2026-08-18 on HF `Sayood/tanitad-flagship-v5f-w120` at `release/v58f/gates/` as
`w7_w4r_k32_gate.json`, per the `stack/scripts/release_v58f.py` manifest + HF tree listing;
banked in-repo, md5-verified against that manifest, at
`…/incoming/2026-08-18-v58f-artifact-banking/gates/w7_w4r_k32_gate.json`).

**P1 LEAD-GAP RESOLUTION — MEASURED 2026-08-11 ~17:20Z (two runs, pod4): the instrument
was fixed AND the failure survived it — MODEL VERDICT "missing state variable".**
Run 1 (class filter applied, provenance in-artifact, n=266 vehicle-lead windows): still
R²(enc) ≤ 0; P1's other 3 targets PASS their retention gates (speed pred 0.993/enc 0.744).
Run 2 (transform + capability-ceiling probes, episode-disjoint OOF, CPU off the banked
arrays): log1p/inverse/TTC-proxy linear ALL fail and the 2-layer MLP ceiling reads
**−0.334** — the latent lacks a readable lead-distance variable in any parameterization
tested (small-n caveat stamped in the battery doc). Load-bearing consequence: 88.7 % of
the oracle gap is longitudinal, and this is the missing longitudinal state variable.
⚠️ **The aux-label-loss lever originally proposed here was RETRACTED the same day by the
PI (labels into the trunk break the JEPA self-supervised thesis); the response is the
LABEL-FREE lever program in `JEPA_PHYSICS_SURVEY.md`** — LF0 (locate: probe PRE-POOL
spatial tokens + P8 decoded-BEV read-off; probe-only, admissible) then
interaction-weighted sampling / masked-latent objectives / dense near-field loss shaping,
each gated on the SAME frozen P1 lead battery. Headway/TTC stay GT-join instruments.
Artifacts: `p12_gate_clsfilter.json`, `p1_lead_transforms.json` (+ HF /battery/ arrays).

**⭐ T1 PSEUDO-CLOSED-LOOP — MEASURED 2026-08-11 ~23:27Z, analysed 2026-08-12 ~00:10Z
[TIER T1 = PRIMARY; 6 844 windows / 40 val episodes, stride 1; episode-cluster bootstrap;
pod5]. THE HEADLINE MEASUREMENT OF THE v5.8f CAMPAIGN, and it is two findings, not one.**

Instrument `taniteval/tools/t1_eval.py` (`--v2-val-cache --grounding-readout`), three
surfaces per arm: **`cl`** = action-closed loop (the model conditioned on its OWN actions,
**T1**), **`ol`** = teacher-forced (**T0**, a WM diagnostic and never driving performance),
**`ha`** = hold-action control (**T1**). Point estimates are `full_set` pooled means;
intervals are the episode-cluster bootstrap and cross-arm deltas the **paired** version on
the same windows — `overlapping_holdout_se` is used nowhere.

| arm | surface | tier | ADE dense (m) | FDE last (m) | LON speed MAE (m/s) | LON along MAE (m) | LAT cross MAE (m) | LAT heading MAE (°) |
|---|---|---|---|---|---|---|---|---|
| `v5f-30k` | `cl` | **T1** | **23.9837** [21.442, 26.347] | 53.4756 | 26.9356 | 23.8965 | 0.9993 | 3.6204 |
| `v5f-30k` | `ol` | T0 | 0.9397 [0.8162, 1.0679] | 2.8003 | 1.4431 | 0.8762 | 0.1947 | 3.3483 |
| `v5f-30k` | `ha` | **T1** | 0.9597 [0.8361, 1.0879] | 2.8631 | 1.4531 | 0.8901 | 0.2072 | 4.5954 |
| `stage-a-repaired` | `cl` | **T1** | **9.3697** [6.6822, 12.2576] | 19.5256 | 9.7291 | 9.2655 | 0.7446 | 5.3945 |
| `stage-a-repaired` | `ol` | T0 | 0.3659 [0.2926, 0.4521] | 1.0231 | 0.5113 | 0.2990 | 0.1534 | 1.8351 |
| `stage-a-repaired` | `ha` | **T1** | 0.4246 [0.3500, 0.5132] | 1.2242 | 0.5671 | 0.3487 | 0.1689 | 3.9859 |

**FINDING 1 — the stage-A repair wins on every surface, decisively and separated.**
Paired `stage-a-repaired − v5f-30k`, same windows: `cl` ADE **−14.6139 [−16.9319, −12.2010]**
(`p_delta_gt0` 0.0, ✅ separated) with `cl` LON speed MAE **−17.2064 [−19.7815, −14.4927]`;
`ol` ADE −0.5739 [−0.7002, −0.4570]; `ha` ADE −0.5351 [−0.6644, −0.4181]. The repair was
designed to restore action-response gain (0.27 → 0.971/0.966, longitudinal sign 1.0, §1.13c)
and it improves **exactly the axis it targeted** — a clean confirmation, not a coincidence.

**FINDING 2 — ⛔ THE CLOSED LOOP DIVERGES, AND THE HOLD-ACTION CONTROL BEATS IT BY 22×.**
For the repaired arm `ha` **0.4246** vs `cl` **9.3697**; for v5f `ha` 0.9597 vs `cl` 23.9837.
A control that simply holds the last action is an order of magnitude better than the model
driving itself. Within-arm paired `cl − ol`: **+9.0039 [6.3659, 11.8487]** (repaired) and
**+23.0439 [20.5613, 25.3884]** (v5f), both separated at `p_delta_gt0` 1.0. ⇒ **No
closed-loop driving competence may be claimed for either arm.** The T0 number (0.3659) and
the T1 number (9.3697) differ by **25×** on the same checkpoint and the same windows — this
row is the strongest evidence yet for the tier doctrine, and it is exactly the failure
`EVAL_DOCTRINE.md` was written to expose.

**⭐ THE DIVERGENCE IS ~99 % LONGITUDINAL — visible ONLY because the four families are
reported.** Of the repaired arm's `cl` ADE 9.3697, **LON along-track MAE is 9.2655** while
**LAT cross-track MAE is 0.7446**; for v5f, 23.8965 of 23.9837 against 0.9993 lateral. The
car holds its lane and its SPEED integrates away (LON speed MAE 9.73 and 26.94 m/s — both
physically implausible, i.e. a true blow-up rather than a graceful degradation). This
sharpens the standing "88.7 % of the oracle gap is longitudinal" (§1.14, T0) to **~99 % at
T1**, and it converges with the P1 verdict that the latent lacks a readable lead-distance
variable. ⚠️ A scalar ADE would have shown a 25× gap and NOT shown that it is one axis —
this is the four-family rule earning its cost in a single row.

**Consequences for v6, all load-bearing.** (1) The staged ladder is now empirically, not
just architecturally, motivated: **S-W must produce a world model stable under its OWN
actions before any planner is attached** — that is precisely the quantity `cl − ol` measures,
and it is the natural S-W gate. (2) The longitudinal channel is the design target, not the
lateral one. (3) `ha` is the floor any closed-loop claim must clear first; clearing `ol` is
not evidence of anything driving-related.

⚠️ Scope stamped honestly: `ha` is a strong baseline partly *because* the corpus is
short-horizon and near-constant-speed — that is what makes it the right "do nothing clever"
floor, not a reason to discount it. TACTICAL/STRATEGIC were `UNAVAILABLE` in this run
(`_families_unavailable`); TACTICAL has since been closed at source for all future T1 runs
(`t1_eval.py` now passes `tactical_from_traj=True, tier=t` — at T1 the driven path IS the
manoeuvre decision), and STRATEGIC stays `n/a` with reason + n because PhysicalAI-AV carries
no map, lane graph or route signal. Distance-keeping remains UNAVAILABLE pending a lead
block on this dense grid (`tools/build_lead_block.py`) — a WORK ITEM, not a pass.

> ⚠️ **PATH ANNOTATION APPENDED 2026-08-16 by the stale-blocker sweep — the numbers and the verdict
> above are untouched; only the citation is corrected.** **`tools/build_lead_block.py` does not
> exist.** The repo-root `tools/` holds 16 files and none of them is `build_lead_block.py` (probed
> three ways: `git ls-tree HEAD -- tools/`, `git ls-files -- tools/`, filesystem). The instrument
> **does exist**, at **`taniteval/tools/build_lead_block.py`**, with its pure-join sibling
> `taniteval/taniteval/lead_source.py` and metric `taniteval/taniteval/lead_metrics.py`.
> ⇒ **This is exactly the defect §4.2 of this registry names — "it sends the next reader to a path
> that does not exist" — and here it is worse than a dead link: it makes a BUILT instrument look
> UNBUILT, which invites re-commissioning work that is already done.**
> ⛔ **The WORK ITEM itself STANDS and is NOT closed:** the lead block has not been built *for this
> dense 6 844-window T1 grid*, so distance-keeping is genuinely UNAVAILABLE **on these rows**. What
> is wrong is only the path — and the implication that the tool is missing.
> ⚠️ **Scope note, because these two facts are easy to read as a contradiction:** distance-keeping
> **is** closed on the **OOD-val 290/40-episode grid** (§ above, `families_unavailable=[]`,
> `v1arch_oodval_q90_4fam_LEAD.json`) and **not** closed on **this T1 dense grid**. Both are true;
> they are different grids and different arms. Always carry the grid with the availability claim.

⚠️ Instrument note for anyone reproducing: both arms rolled all 40 episodes and then died in
`analyze()` on `from taniteval import selgap` (pod5's package predates the module). The
dumps survived, so the numbers above come from `--analyze-only` over them with **zero GPU
recompute** — but an analysis-time import that fails after 11 minutes of rollout is a
standing hazard, and the same class as the `UnicycleStepReadout` failure earlier the same
night. Artifacts: `t1_v58f_summary.json` (banked in
`…/incoming/2026-08-07-hierarchical-wm-redesign/`), per-arm `t1_v5f_30k.json` /
`t1_stage_a_repaired.json` and the 80 episode dumps (pod5:`/workspace/experiments/t1-v58f/`).

**⭐ T1 FOUR-FAMILY RESCORE — MEASURED 2026-08-12 ~00:55Z [6 arms, 15 paired contrasts,
`FF_EXIT=0`, same 6 844-window grid; `taniteval/tools/ff_rescore.py`]. THE MECHANISM BEHIND
THE DIVERGENCE, AND IT IS DIRECTIONAL, NOT NOISE.** The binding rule is now satisfied on
these rows (`rule_satisfied: true`, `_families_unavailable: ['strategic']` only).

**LONGITUDINAL — the closed loop ACCELERATES AWAY.** `stage-a-repaired · cl`: speed MAE
**9.7291** m/s with **speed BIAS +9.3892** — the bias is ~96 % of the error, so this is a
systematic over-speed, not scatter. Along-track MAE 9.2655 with **bias +9.0407** and final
bias **+18.5801 m**; accel MAE **19.0948 m/s²** (>1.9 g — physically impossible, i.e. a true
blow-up); **ego progress ratio 1.7279** (median 1.0994), so the arm drives **1.73× the
distance the human did**. Target-speed accuracy: **0.3398 / 0.5069 / 0.6564** within
0.5 / 1.0 / 2.0 m/s. ⇒ **the v6 longitudinal work item is a runaway-acceleration failure with
a known sign** — far more actionable than "ADE 9.37".

**LATERAL — healthy, and NOT the problem.** heading MAE **3.8776°**, yaw-rate MAE
**4.9188 °/s**, curvature MAE **0.0186 1/m** (bias −0.0024), cross-track MAE **0.7446 m**
(final 2.1565). n_steps 128 988 heading / 122 151 curvature, 7 892 steps excluded below
`min_ds` 0.05 m. All four LATERAL members the rule names are present — heading, curvature,
yaw-rate and cross-track — and none of them is where the failure lives.

**TACTICAL — the factored view shows longitudinal decision-making is AT CHANCE.**

| decision axis | accuracy | Cohen's κ |
|---|---|---|
| lateral (`stage-a-repaired · cl`) | 0.7515 | **0.3795** |
| **longitudinal** (`stage-a-repaired · cl`) | 0.3327 | ⛔ **0.0405** |
| collapsed 5-way | 0.3036 | 0.1404 |
| lateral — **hold-action control** | 0.8675 | 0.6427 |
| longitudinal — **hold-action control** | 0.5586 | 0.2072 |

κ 0.0405 is chance agreement. The collapsed 5-way (κ 0.1404) sits *between* the two axes and
reports neither — **the direct measurement of the lat/lon-mixing softmax defect CLAUDE.md
names as our largest known architectural problem**, and it is only visible because the family
is reported factored. Per-class lateral: `lane_keep` recall 0.8092 / precision 0.8747;
`turn_left` 0.4994 / 0.6627; `turn_right` recall 0.6003 / **precision 0.2879** (1 195
predicted against 573 true — right turns over-predicted 2.1×). ⚠️ The hold-action control
beats the model on BOTH axes, which is the tactical restatement of Finding 2 above.

**TACTICAL goal-setting — the DIRECTION is right and the DISTANCE is wrong.** Goal bearing
MAE **4.8098°** (bias −1.8323°, n 6 603, 241 windows excluded below 0.5 m) against goal range
ratio **1.7584** and long-bias **+18.5801 m** vs lat-bias **−1.2061 m**. ⇒ **the model knows
WHERE to go and not HOW FAR** — one clean sentence that ADE, and even ADE-plus-FDE, cannot
express. (`goal_point_error_m` 19.5256 is FDE under another name and is labelled as such in
the artifact, not sold as a new metric.)

**STRATEGIC — `n/a` with reason and n = 6 844**, per clause 5 of the binding rule:
PhysicalAI-AV carries no map, no lane graph, no junction/roundabout label, no traffic-light
feature and no route/goal signal (the dataset card says verbatim *"we do not include open
maps data"*). No rescore can close this; the programme's instrument is the VLM pipeline
PH0→PH1→PH2. Distance-keeping (the other half of LONGITUDINAL) also remains UNAVAILABLE
pending a lead block on this dense grid (`tools/build_lead_block.py`) — a WORK ITEM, not a
pass, and the half where 88.7 % of the T0 oracle gap was measured to live.

> ⚠️ **PATH ANNOTATION APPENDED 2026-08-16 (same correction as §1.13's, repeated here because this
> line is quoted independently).** The instrument is **`taniteval/tools/build_lead_block.py`**, not
> `tools/build_lead_block.py` — the latter does not exist. The **WORK ITEM stands** for this dense
> grid; only the citation and the "tool is missing" implication are wrong. Distance-keeping **is**
> closed on the OOD-val grid (`families_unavailable=[]`) — carry the grid with the claim.

**⭐ PH0 v2 VLM EXTRACTION — GATE PASS — MEASURED 2026-08-12 [8-clip smoke, pod4,
`Qwen/Qwen3.5-9B` via `AutoModelForImageTextToText`, grammar-constrained].** The PI's
decided stack (engine B Qwen3.5-9B · engine C SAM3 · engine A algorithmic integrated ego
path) against the pre-registered v2 gate in `PH0_TARGET_STRUCTURE_v2.md` §5:

| criterion | v0.1 MEASURED | v2 threshold | v2 MEASURED | |
|---|---|---|---|---|
| clips with ALL calls valid | 1 / 8 | ≥ 6 / 8 | **8 / 8** | ✅ |
| hard `no parseable JSON` failures | 3 / 8 | 0 / 8 | **0 / 8** | ✅ |
| B1 scene valid | — | ≥ 7 / 8 | **8 / 8** | ✅ |
| B4 goal ∈ vocabulary | — | ≥ 7 / 8 | **8 / 8** | ✅ |

`retried = 0` — every call was valid on its first attempt; the retry path never fired.
Extracted symbols are coherent: `urban/day` 3 signs → `follow_main_road`+`hold_corridor`;
`urban/night` → `turn_left`+[`prepare_lane_change`,`reduce_to`]; `highway/snow` 0 signs →
abstained to `follow_main_road`; one `route_to` carrying its required `goal_evidence_sign`.

**What made it solvable** (all four are mechanisms, not tuning): the single 5-section /
4-level / ~30-field object split into **four flat calls**; grammar-constrained decoding, so
an unparseable output is impossible by construction; `max_consecutive_whitespaces=1`, since
the default 12 let the model burn its budget on tabs and truncate mid-object; and
`force_json_field_order=True`, which makes `n_signs` genuinely precede `signs[]` rather than
by luck. ⭐ **The organising principle is the load-bearing part: the VLM chooses SYMBOLS, the
algorithm supplies NUMBERS, SAM3 supplies PIXELS.** Every metric slot (`within_m`,
`by_time_s`, `at_arc_m`, `hold_for_s`, `v_target_ms`) was REMOVED from the VLM's job —
Engine A measures them — and a test fails if any reappears.

⚠️ **Two of the defects on the way were OURS, and both had misled a report.** (1) The arm was
called "unusable / text-only" for a day; it was a `[swscaler]` EAGAIN (ffmpeg sizing its pool
to the HOST's 96 CPUs) plus loading a VLM through the **text-only** `AutoModelForCausalLM`,
which loads fine and then rejects the vision kwargs at `generate()`. (2) `bbox
[952,100,975,160]` was read as an out-of-frame hallucination against a 448 px maximum —
Qwen-VL emits **normalized 0–1000** coordinates, its own trained convention, so the model was
self-consistent and the check was wrong twice over (frames are 179×448, so y never reaches
448 either). Also retracted: duplicate actions are a padding artifact, not a content error,
and rejecting the record for them discarded a good `goal_kind`.

⚠️ **Scope stamp: n = 8 is a SMOKE, not a measurement.** The prereg is explicit that PH1's
50 clips produce quotable rates; this gate exists to decide whether PH1 is worth launching,
and it says yes. Still open: the processor reports `fps=24` for a 2 fps sample (a temporal
mismatch that B4's hindsight premise depends on), `alpamayo_rows = 0` on every clip (engine D
contributed nothing), and SAM3's real API is installed but not yet wired.
Artifacts: `/workspace/ph0_mini/v2/ph0_v2.json` (every prompt + raw model output banked
per call) [⛔ UNBANKED — lived on pod4 (terminated) per this block's header, out-dir per
`stack/scripts/ph0_v2_chain.sh:20`; never committed, and NOT in the v5.8f HF release
(tree listed 2026-08-18)],
`ph0_mini/v2/viz/` (overlay MP4 + stills); instruments `stack/scripts/ph0_v2.py`,
`ph0_v2_chain.sh`, `ph0_v2_overlay.py`, 44 CPU tests.

**⛔ LF0 — MEASURED 2026-08-12 ~08:30Z [T0 diagnostic, 900 windows scanned / 129 labelled,
pod4]: THE DECODED BEV DOES NOT READ THE LEAD GAP. RC1 IS NOT SUPPORTED — there is no
zero-training fix.** `scripts/lf0_bev_lead.py`, a **zero-parameter geometric read**: walk the
decoded occupancy raster forward along the ego corridor, return the range of the first cell
≥ τ. τ = 0.7 **inherited** from the P8 gate, never re-tuned. Nothing is fitted, so a spatial
arm cannot win by having more capacity than P1's pooled probe — which is why this and not a
spatial-token probe is the admissible first test.

**Reader sanity gate: PASSED**, and it is a precondition, not a formality. GT reads at other
corridor widths rank-agree with the headline: `gt@1.0` ρ **1.0** (R² 0.9998, MAE 0.0144 m),
`gt@2.0` ρ **0.9596** (R² 0.8904, MAE 0.2829 m). The corridor geometry is right and the reader
recovers the labelled scene essentially exactly.

| arm (corridor 1.5 m) | R² | ρ | MAE (m) | n paired | **censored on labelled** |
|---|---|---|---|---|---|
| `gt@1.5` (= truth, by construction) | 1.0 | 1.0 | 0.0 | 129 | 0 % |
| **`enc@1.5`** (decoded ENCODED latent) | **−21.00** | 0.3826 | **26.85** | 24 | ⛔ **81.4 %** |
| **`pred@1.5`** (decoded PREDICTED latent) | **−16.12** | −0.7091 | **42.65** | 10 | ⛔ **92.3 %** |

**⭐ THE FINDING IS THE CENSORING RATE, not the R².** In **81.4 %** (encoded) and **92.3 %**
(predicted) of the windows where the ground truth has a lead vehicle in the ego corridor, the
decoded BEV has **no occupied cell there at all** — it shows an empty lane. That statistic rests
on all **129** labelled windows and is decision-grade. When the decode does fire, the read is
wrong by **26.85 m / 42.65 m** on a grid only 60 m deep. ⚠️ The R² and ρ values sit on n = 24 and
n = 10 (the latter exactly at the pre-declared floor) and are **NOT decision-grade** — in
particular `pred`'s ρ = −0.71 on n = 10 is noise, not an inverted signal, and must not be quoted
as one.

**This is the concrete consequence of P8's own stamped limitation, not a contradiction of it.**
§1.14 already records that P8's absolute IoU is ~0.02 and that "the admissible claim is the
RETENTION RATIO, not the absolute occupancy quality". LF0 is what that caveat means in practice:
the decode preserves enough *relative* structure to score retention 0.932, and is far too diffuse
to support the statement *"there is a vehicle at 18 m in my lane"*. Both results stand together.

**⭐ REFINEMENT (2026-08-12, from the rendered panels — `Paper/figures/lf0_bev_panels.svg`):
"the decode shows an empty lane" UNDERSTATES it. The decode is NOT blank.** In the three
inspected windows it puts **40 / 43 / 45** (encoded) and **68 / 43 / 35** (predicted) cells
above τ — *comparable to the ground truth's 33 / 31 / 31* — but essentially none inside the
ego band. The failure is **confident MISLOCATION, not absence of output**, which is exactly
what IoU ≈ 0.02 beside a retention ratio of 0.932 means: the relative structure survives
prediction, the absolute placement does not.

**⚠️ A "small lateral offset" hypothesis was raised from eyeballing those panels (the decoded
mass sits just outside the band) and TESTED — it is NOT SUPPORTED.** Corridor-width sweep on
the same run:

| width | `enc` censored | `enc` n | `enc` R² | `enc` MAE | `pred` censored | `pred` n |
|---|---|---|---|---|---|---|
| ±1.0 m | 82.17 % | 23 | −21.31 | 27.93 | 92.25 % | 10 |
| ±1.5 m | 81.40 % | 24 | −21.00 | 26.85 | 92.25 % | 10 |
| ±2.0 m | **68.22 %** | 41 | **−28.66** | **30.71** | 92.25 % | 10 |

Widening to ±2.0 m recovers 14 points of encoded censoring but makes **R² and MAE WORSE**, so
the extra detections are **other traffic at wrong distances**, not a laterally-displaced lead —
a genuine offset would have recovered the lead at the *right* range and improved the fit. The
predicted arm is **completely flat across all three widths** (identical censoring, n, R² and
MAE), i.e. widening the band adds nothing whatsoever. ⇒ the failure is not a calibration or
band-geometry artefact.

**⇒ Consequences, and they are load-bearing.** (1) **The survey's RC1 is REFUTED**: exposing an
existing read-off does not close the lead gap, so there is **no zero-training fix** and the
longitudinal lever must be training-side. (2) This is the **second independent test**, with a
different instrument class — a zero-parameter geometric read versus P1's fitted probe (linear
R²(enc) ≤ 0, every transform failed, 2-layer MLP ceiling **−0.334**) — reaching the same verdict:
**the lead gap is not readable from this latent in any form yet probed**. (3) It converges with
the T1 result above: the closed loop is ~99 % longitudinal and over-accelerates (progress ratio
1.7279, speed bias +9.3892 m/s), and the model cannot see the vehicle in front of it. Artifacts:
`/workspace/experiments/lf0-bev-lead/lf0_gate.json` (pod4, terminated) [⛔ UNBANKED — out-dir per
`stack/scripts/lf0_chain.sh:17`; never committed, and NOT in the v5.8f HF release (tree listed
2026-08-18)]; instrument `stack/scripts/lf0_bev_lead.py` + `lf0_chain.sh`,
21 CPU tests.

**W7-PROG — MEASURED 2026-08-12 ~05:40Z [EXPLORATORY, 881 grid, pod4]: PRE-REGISTERED
OUTCOME = PARTIAL. The anti-degeneracy term is REAL, MONOTONE, and FAR TOO SMALL.**
Pre-registration `PREREG_W7_PROG.md` (written before the run, all three outcomes bound). Only
`--w-prog` changes against the W7-FULL control, so the contrast is attributable. PRIMARY endpoint
was declared to be the **argmin's mean ERROR-RANK over the 256-candidate fan**, not ADE, because
the mechanism under test is a ranking claim.

| arm | `--w-prog` | **error-rank of argmin** /256 | gate `w7_selected_ade` |
|---|---|---|---|
| control (= W7-FULL) | 0.0 | **132.3** | 3.3348 |
| `w7-prog-01` | 0.1 | **130.31** | 3.4360 |
| `w7-prog-05` | 0.5 | **126.69** | 3.7398 |

The rank falls **monotonically** with the weight (132.3 → 130.31 → 126.69) — so the degenerate-
minimiser account is **not** wrong: switching on the progress term does move the argmin toward
better candidates, exactly as predicted. But the whole effect is **5.6 rank positions of 256
(2.2 % of the fan)**, the argmin still sits essentially at the median, and the gate ADE gets
**monotonically worse** (3.3348 → 3.4360 → 3.7398). ⇒ **PARTIAL**, by the pre-registered rule
(`w7-prog-05` clears the <128 clause; neither arm approaches the <100 CONFIRM threshold and
neither improves ADE). Per the pre-registration's own PARTIAL branch, the consequence is binding
and was fixed in advance: **the cost needs a goal-conditioned component, not a larger
anti-degeneracy weight, and W7-style self-consistency selection is retired as a headline route**
(the V-JEPA-2-AC / DINO-WM goal-cost contrast in the paper is the next lever).

⚠️ Also measured and worth its own line: with the progress term the across-window calibration
**flips sign** — Spearman(cost, realised error) goes **+0.3185 (control) → −0.4244 (w-prog 0.1)**.
A cost that is *negatively* calibrated across windows is worse than an uninformative one, which is
the mechanism behind the ADE regression and independent evidence that this cost family is not
merely under-tuned. ⚠️ EXPLORATORY stamp holds: this re-uses the W7 scoring windows, so no arm
here is quotable as a v5.8f number. Artifacts: `w7_gate.json` + `rules.json` in each arm run dir,
w7-prog-01/ and w7-prog-05/, on pod4 [⛔ UNBANKED — pod terminated, never committed, and NOT in
the v5.8f HF release (tree listed 2026-08-18)].

Instrument change that made this possible: `t1_eval.py` now calls
`all_families(win, tactical_from_traj=True, tier=t)`. At T1 nothing steers the rollout but the
arm's own actions, so the driven path IS its manoeuvre decision; at T0 the same block is
stamped as substantially an ACTION ECHO so a teacher-forced tactical number can never be read
as skill. Artifacts: the six per-tier JSONs ff_{stageA,v5f30k}_{cl,ol,ha}.json + `ff_comparison.json`
(pod5:`/workspace/experiments/t1-v58f/four_families/`, terminated — all seven durable, verified
2026-08-18 on HF `Sayood/tanitad-flagship-v5f-w120` at `release/v58f/gates/four_families/`, same
basenames, per the `stack/scripts/release_v58f.py` manifest + HF tree listing; all seven banked
in-repo, md5-verified against that manifest, at
`…/incoming/2026-08-18-v58f-artifact-banking/gates/four_families/` — six under the same
basenames, the full comparison as `ff_comparison.full.json`, basename-disambiguated on purpose
from the smaller in-repo demo
`…/incoming/2026-08-07-hierarchical-wm-redesign/ff_rescore_val40_demo/ff_comparison.json`).

## 2. REF-A — the frozen-encoder arm (H4)

**Shared:** frozen **DINOv2-B/14** features (224 px, 16×16 grid, dim 768) precomputed once; only the
adapter + predictor(s) train. `refa4b_config()` returns the **identical** `StackConfig` as
`flagship4b_config()` — REF-A consumes only the non-encoder fields, so **the flagship and REF-A differ in
exactly two things: (1) the encoder, (2) the SIGReg target** (`pred_only` vs `full_relaxed`).

Trainers: `stack/scripts/refa_train.py` (base, `--adapter pool|grid`) → `stack/scripts/refa_train4b.py`
(4-brain from features) → `stack/experiments/reset-speed4b/refa_train_plus.py` (**the one that trained
every post-reset arm**; `--adapter pool|grid|temporal`, `--speed-input`, `--yaw-input`, `--dyn-input`,
`--four-brain`, `--aux-egomotion`, `--aux-accel`, `--ego-dropout`, `--d-dino`, `--anchor-tactical`).

| Run | Steps | `action_dim` | adapter | key flags | Result (ADE@2s heldout) | Status |
|---|---|---|---|---|---|---|
| `refa-phase0-30k` | 30 k | 2 | grid | rollout_k 4 | **3.726 / "3.73"** | superseded — the pre-fix baseline |
| `refa-plus-speed-30k` | 30 k | 3 | temporal | `--speed-input --aux-egomotion --aux-accel`, rollout_k 12 | in-training fwd-ADE **3.73 → 0.83**, speed-R² 0.61 → 0.965 | the **isolated proof** of the speed fix — preserve |
| `refa-4brain-speed-30k` | 30 k | 3 | temporal | `+ --four-brain` | **2.1322 ± 0.1821** | the canonical "REF-A DINOv2 4B" |
| `refa-4brain-speedyaw-30k` | 30 k | 4 | temporal | `+ --yaw-input` | 🟥 no TanitEval record | superseded by dyn-in |
| `refa-ijepa-4brain-speed-15k` | 15 k | 3 | temporal | `--d-dino 1280`, I-JEPA ViT-H/14, **320 eps** | fwd-ADE 3.194 (vs DINOv2 3.796) @15k; best 2.816 @7k | ⚠️ **val-leaked, see below** |
| `refa-dino320-4brain-speed-15k` | 15 k | 3 | temporal | `--d-dino 768`, 320-ep DINO feats | the matched control for the I-JEPA arm | diagnostic |
| `refa-dynin-4brain-30k` | 30 k | 4 | temporal | `+ --dyn-input --ego-dropout 0.25` | **2.9196 ± 0.3937** | the H4 **final answer** |

---

### 2.1 REF-A **dinov2-4b** — `refa-4brain-speed-30k` — the canonical frozen-encoder reference

| Field | Value |
|---|---|
| **Status** | ✅ **ACCEPTED AS REFERENCE** (ceiling proven; see §8 D-A5) |
| **Location** | `tanitad-pod3:/workspace/experiments/refa-4brain-speed-30k/` · eval `tanitad-eval:/root/models/tanitad-refa-dinov2-4b/ckpt.pt` |
| **Architecture** | frozen DINOv2-B/14 + **temporal adapter** → 4-brain (`flagship4b` brains verbatim), predictor `d768 × depth 10, 12 heads, window 8, horizons (1,2,4), action_dim 3` ✅ |
| **Training args (from `config.json`)** | `--data-root /root/phase0_dinofeats --steps 30000 --rollout-k 12 --batch 64 --lr 3e-4 --warmup 500 --invdyn-weight 2.0 --fwd-weight 1.0 --pose-scale 10.0 --fwd-step-weight 0.5 --adapter temporal --aux-egomotion --aux-speed-weight 1.0 --aux-yaw-weight 1.0 --aux-accel --aux-accel-weight 1.0 --scale-weight 0.5 --jerk-weight 0.02 --speed-input --four-brain --log-every 50 --save-every 500 --seed 0` ✅ |
| **Trainer** | `stack/experiments/reset-speed4b/refa_train_plus.py` (committed, archive copy) |
| **Results** | ADE@2s **2.1322 ± 0.1821** heldout / **2.1675** full-set · FDE 3.2619 · miss 0.6245 · **does not beat CV** ✅<br>Pod-side gate (`refa4b_gate_30k.json`, different harness): 2.1355 ± 0.1963 / 2.1688 — cross-checks to within 0.003 m. |
| **Mid-run** | 14 k = 2.05 → 30 k = 2.14 → **plateaued** |
| **HF** | `Sayood/tanitad-refa-dinov2-4b` |

---

### 2.2 REF-A **ijepa-4b** — `refa-ijepa-4brain-speed-15k`

| Field | Value |
|---|---|
| **Status** | ⚠️ **DIAGNOSTIC ONLY — the canonical-val number is unusable** |
| **Architecture** | frozen **I-JEPA ViT-H/14**, `d_dino = 1280`, otherwise identical to §2.1 |
| **Args** | as §2.1 but `--data-root /workspace/tmp/ijepa_feats --steps 15000 --d-dino 1280 --yaw-input false` ✅ |
| **Results** | fwd-ADE **3.194 vs DINOv2's 3.796 at 15 k**; its own best was **2.816 @ 7 k** (7 k beats 15 k = overfit) |
| 🟥 **Why the number is unusable** | `taniteval/registry.py` records: *"320-ep variant … Canonical val 80 % LEAKED into its train set → guard excludes; clean number lives on the f1b378 val (pod3 gates)."* Both arms also overfit hard at 320 eps, so the I-JEPA-beats-DINOv2 read is an **overfit-regime ranking with data binding, not a feature-quality verdict.** ✅ ⛔ **THE QUOTED REMEDY IS INVERTED — flagged 2026-07-28.** `f1b378` is **not** the clean val: **62 of its 80 episodes (77.5 %) are bit-identical to parity-train episodes** (MEASURED by content — sha256 of raw `poses` and `frames_u8`). The clean val is `physicalai-val-0c5f7dac3b11` (0/40, 0/600 by content). The wording lives in `taniteval/registry.py:85-87` and must be fixed there; see R8 and `…/incoming/2026-07-28-leaky-cache-audit/`. |
| **HF** | `Sayood/tanitad-refa-ijepa-4b` |

---

### 2.3 REF-A **dyn-in** — `refa-dynin-4brain-30k` — the H4 final answer

| Field | Value |
|---|---|
| **Status** | ✅ **COMPLETE (step 29999).** The last frozen-encoder attempt; its result closed H4. |
| **Location** | `tanitad-pod3:/workspace/experiments/refa-dynin-4brain-30k/` — with **milestone ckpts at 5 k / 15 k / 20 k / 30 k** (D-032) |
| **Distinguishing flags** | `--dyn-input` (ego `[v0, yr0]` → `action_dim 4`) `--ego-dropout 0.25` `--four-brain --speed-input` |
| **Architecture** | frozen DINOv2-B/14 + temporal adapter; predictor `d768 × depth 10, 12 heads, window 8, horizons (1,2,4), **action_dim 4**` ✅ |
| **Args (`config.json`)** | `--data-root /root/phase0_dinofeats --out /workspace/experiments/refa-dynin-4brain-30k --steps 30000 --rollout-k 12 --batch 64 --lr 3e-4 --warmup 500 --invdyn-weight 2.0 --fwd-weight 1.0 --pose-scale 10.0 --fwd-step-weight 0.5 --adapter temporal --aux-egomotion --aux-speed-weight 1.0 --aux-yaw-weight 1.0 --aux-accel --aux-accel-weight 1.0 --scale-weight 0.5 --jerk-weight 0.02 --speed-input --dyn-input --ego-dropout 0.25 --d-dino 768 --four-brain --seed 0` ✅ |
| **Code state** | commit **`35956b2`** ("guarded yaw-rate conditioning for the frozen-DINO REF-A arm — SUPPLY dynamics + anti-shortcut ego-dropout, keep DINOv2 frozen"); milestone archiving **`6808c2d`** |
| **Final training metrics** | step 29999: `fwd_ade 0.6489` (train), `aux_speed_r2 0.9825`, `aux_yaw_r2 0.7575`, `aux_accel_r2 0.7569`, `man_acc 0.8438` ✅ |
| **HF** | none (eval copy scp'd to `tanitad-eval:/root/models/refa-dynin-30k/`) |

**Results — 881 windows** ✅ *(`results/refa-dynin-30k.json`)*

| Metric | heldout 🟥 **DEPRECATED — `overlapping_holdout_se`** | vs flagship-30k 🟥 **also heldout** |
|---|---|---|
| ADE@0.5s | 1.2680 ± 0.1657 | 0.0762 |
| ADE@1s | 1.8201 ± 0.2440 | 0.1584 |
| ADE@1.5s | 2.3650 ± 0.3209 | 0.2883 |
| **ADE@2s** | **2.9196 ± 0.3937** (**full-set 3.0471** [2.4984, 3.6878] — decision-grade, §6) | 0.4522 (**full-set 0.4271**) |
| FDE@2s | 4.5832 | 0.9437 |
| miss@2m | 0.7246 | 0.0602 |

⚠️ **BOTH COLUMNS ARE `heldout` SPLIT-MEANS, so the right-hand column is a CROSS-ARM COMPARISON OF TWO
SPLIT-MEANS — which §4.1b of this document explicitly rules invalid** (*"`heldout` means are NOT
comparable across arms"*). Only the ADE@2s row has both forms; the other five rows have **no
decision-grade value published anywhere**. Flagged 2026-08-17, not fixed — closing them needs a
re-emission from `driving_refa-dynin-30k.json` / `driving_flagship-30k.json`, which is a §6 job.

Paired A/B (881 windows): flagship wins **95.9 %**, Δ **+2.62 m**.
⛔ **INTERVAL CORRECTED 2026-08-17 — this line published `CI95 [2.447, 2.798]`, which is the BANNED
`overlapping_holdout_se` paired form.** The decision-grade paired episode-cluster bootstrap for the *same
delta* is already published in §6 of this same document: **[+2.0945, +3.2570]**. ⚠️ **The banned interval
was 3.31× too narrow** (width 0.351 vs 1.1625) — **above the top of the programme-wide 1.107–3.100×
band**, and it is a **paired delta**, the exact statistic the 2026-07-25 blast radius measured errors of
up to **×−4.15 including a sign flip** on. *The same document carried both intervals for the same
quantity, 800 lines apart, with the narrow one unlabelled.* ✅ **The verdict is untouched** — the delta is
separated from zero by a wide margin under either estimator. *Superseded, kept visible: [2.447, 2.798].*

**The overfitting question — answered NO** (this is why D-032 milestone archiving matters): the curve is
**monotonically improving**, 5 k **3.755** → 15 k **3.694** → 20 k **3.016** → 30 k **2.920** (best is
last). Held-out error is not rising, so REF-A is **not overfitting — it is at a capability ceiling.**

**Failure signature:** long-RMSE 6.21 m / lat-RMSE 1.54 m → **94.2 % longitudinal**; speed bias +0.77 m/s;
overshoot +1.53 m; train fwd-ADE 0.65 → held-out 2.92 (**4.5× generalization gap**). Earlier ablation on
the pre-fix arm: `vision_use` **3.4 %**, imagination 1.5 % → "a dynamics integrator", earning ~96 % of its
accuracy from integrating `v0`.

---

### 2.4 The "4-brain variant" — clarification

There is **no separate model called "the 4-brain REF-A."** `--four-brain` is a *flag* on
`refa_train_plus.py` that swaps the bare predictor for the full flagship brain stack
(`FeatureWindowDataset4B` + the ported `flagship_loss`). It is **on** for `refa-4brain-speed-30k`,
`refa-4brain-speedyaw-30k`, `refa-dino320-…`, `refa-ijepa-…` and `refa-dynin-…`; **off** for
`refa-phase0-30k` and `refa-plus-speed-30k`. Given by hand during the 2026-07-14 reset and
CPU-smoke-validated before launch.

---

### 2.4 REF-A **v1** — `refav1-b1-v72-ep3-speed` — ✅ **COMPLETE at step 21,109 (one full epoch)** · ✅ **EVAL LANDED 2026-09-04 (open loop, 141 clips)** · ⛔ **the PLANNER arm is a trivial baseline on 282/282 windows — quote no planning number from `cl`**

**The latent world model + planner line** (not a frozen-encoder arm like 2.1–2.3). Trained
on Thor, `/home/nvidia/experiments/refav1-b1-v72-ep3-speed/`.

| Field | Value |
|---|---|
| **Status** | ✅ COMPLETE — final step **21,109 / 21,109**, MEASURED from the checkpoint's own `step` field, not the log |
| **Checkpoint** | `ckpt.pt` · **2,122,997,633 B** · keys `['cfg','model','opt','step']` · **407 tensors** · **182,459,701 params** |
| **Copies (2026-10-25)** | ⚠️ **ONE verifiable copy**: Thor `/home/nvidia/experiments/refav1-b1-v72-ep3-speed/ckpt.pt`, md5 `1189bc020018c2c67ce03d566c390285` (MEASURED). The dev-box copy `C:/Users/Admin/refav1_eval_slice/ckpt_ep3/ckpt.pt` is GONE (exact-size search of C: and E: found nothing; F: offline), and there is no HF copy. The byte-identical duplicate `/home/nvidia/refav1_lon/ckpt/ckpt.pt` was approved for deletion in the 2026-10-25 Thor cleanup; this file was KEPT. Make a second copy before any further cleanup: `TanitAD Research Lab/Architecture & Inference/Implementation/incoming/2026-10-25-thor-cleanup-records/README.md` |
| **Reading it** | ⛔ requires a `stack/` on `PYTHONPATH` — without it `torch.load` dies `ModuleNotFoundError: No module named 'tanitad'`. ⚠️ **NOT `/home/nvidia/TanitAD/stack`**: that checkout on Thor is stale (HEAD `30d6d60`) and carries no `refav1_arm.py` at all. The 2026-09-04 read shipped a self-contained 1.9 MB tree to `/home/nvidia/refav1_evalrun/repo/` and used `PYTHONPATH=$R/repo/stack:$R/repo/taniteval` — see `REFAV1_ARM.md` §6 |
| **Precision** | bf16 + TF32 (requested and effective) |
| **Corpus** | 168,910 windows over 4,572 episodes; v7.2 labels, join 4,572/4,572 eps (0 missing), md5 `0ff902130ce76886b8a925eceed9e3a5` |
| **Ego input** | `--speed-channel` ON — speed enters as a THIRD action channel `(a, steer, v)`. ⭐ Unlike refcv3 it has **no ego dropout and no zero-fill**: a missing `v0` **raises** (`refa_v1.py:1343`), so a zero there means exactly one thing |
| **Eval** | ✅ **DONE 2026-09-04, OPEN LOOP.** `taniteval/results/RESULT-refav1-21109-openloop.md` (+ `refav1-21109-openloop*.json`, `openloop-suite-refav1-21109.*`, dump tarball). **n = 282 windows / 141 episode clusters**, the full v7.2 EVAL split, stride 40, K=10 @ 0.2 s, `--action-units kappa` (legacy), episode-cluster bootstrap `n_boot 2000`. Criteria registry v2.5.0: **0 violations, 3 work items**; `const0` control OK. **ADE: `ol` 0.4237 [0.3466, 0.5070] < `ha0` 0.5316 [0.4710, 0.5939] < `ha` 0.5391 [0.4544, 0.6301] < `cl` 0.5474 [0.4839, 0.6108]** — ⛔ the deployed arm is **last**, and paired `cl − ha0` = **+0.0158 [+0.0007, +0.0315] separated**, i.e. *worse than constant velocity*. ⛔ **ADE is one row of four; read the RESULT for LON / LAT / TACTICAL / STRATEGIC** |
| **Eval — `ccos` (2026-09-05, D-REFAV1-CCOS-EVAL)** | 🔄 **IN PROGRESS, OPEN LOOP, same 282 windows / 141 clusters, same checkpoint (md5 `1189bc020018c2c67ce03d566c390285`).** `Research/2026-09-05-refav1-ccos-eval/`. **Panel (MEASURED, real `_goal_term`, `raw/panel_282.json`):** iteration-0 population excluded before the WM is consulted — `cos` **100.00 %**, `chord` **100.00 %** (deliberate regression, fails as it must), `ccos` **1.67 %**; ⛔ `ccos` HOLD stratum **133/282** (every candidate exactly 1.0, ptp 0.0 — the term carries nothing there); `ccos(cv)` in-batch **0.777–1.177** (rounding decides the floor); decision-scale weight factor **643×** (non-HOLD n = 149) ⇒ compensated triple **(12.859, 32.149, 64.297)** ⇒ 100 % exclusion again (pre-registered: flat). **`cos` vs `ha0_ext` echo control (T1, n = 282):** ADE +0.0267 [−0.0285, +0.0813] straddles; LON speed +0.2706 [+0.2140, +0.3312] separated WORSE; LAT cross −0.1409 [−0.1844, −0.1015] better; TAC lon −0.1277 [−0.1879, −0.0674] WORSE (`thor/rec_cos_ext.json`; criteria 0 violations / 0 work items, const0 OK). **Arms `ccos` naive / compensated and `chord` on the full grid: RUNNING** (Thor `/home/nvidia/refav1_ccos/`, dev box `C:\Users\Admin\ccos_eval\devbox\`) — four families + paired deltas + echo gate land in this row. ⛔ Default metric unchanged (`"cos"`). |
| **Eval — COST GEOMETRY (2026-09-05, `D-REFAV1-CG-*`)** | ⛔⛔ **ON THE p4 TURN-DENSE PANEL THE SHIPPED CONFIGURATION EMITS THE CONSTANT-VELOCITY BASELINE ON 40/40 WINDOWS, BIT FOR BIT.** ⚠️ **SCOPE FIRST: this row is the 8-episode / 40-window `refav1_margin/p4` turn-ENRICHED panel, NOT the 282-window / 141-cluster v7.2 EVAL grid the rows above use. The two are different denominators and must never be mixed.** Package `Research/2026-09-05-refav1-cost-geometry/` (`RESULT.md`, `PREREG_COST_GEOMETRY.md`, `raw/`, records + dumps banked under `raw/arms/`). All arms T1, ckpt 21,109, vocab v7.0, `plan-seed 0`, paired episode-cluster bootstrap. **(a) `cos` + the module constants `(0.02, 0.05, 0.10)` — run here for the FIRST time; every banked p4 / A-B / oracle arm used the zeroed triple `(0, 0, 64.297)` — gives an EXACTLY ZERO control tensor on 40/40 windows and a trajectory BIT-IDENTICAL to `ha0` (max abs diff 0.000000e+00; paired `cl − ha0` ADE +0.0000 [0,0]); control that must differ, `ccos_argmax`, reads 1.508e+01 m apart. It reaches that BY SEARCH (`plan_source` cem 0.425), so the shipped cost's own optimum is the do-nothing plan.** Cause, registered before the arm ran: the `cos` goal term's whole decision range is **1.79e-07** (median `cv` − winner) against `W_KAPPA·kappa_max² = 2e-03`, a ratio of **1.1e+04**; under `ccos` the same gap is **0.967197** (**5.4e+06×**). **(b) `W_KAPPA` DOSE-RESPONSE, a clean INTERIOR OPTIMUM:** ADE `ccos`+0 **1.3272** → `ccos`+**15.11245 0.8934** → `ccos`+151.1245 **0.9084** → `cos`+SHIPPED **0.9251**, against floors `ha0_ext` **0.8772** / `ha` 0.8888 / `ha0` 0.9251; plans bit-identical to `ha0` climb **11/40 → 10/40 → 17/40 → 40/40** over that order. At the optimum, curvature MAE **0.030982**, heading **15.2704**, yaw-rate **6.6750** — all three the best of any arm — and paired vs `W_KAPPA = 0`: ade **−0.4338**, cross **−0.5114**, heading **−3.8969**, yaw-rate **−0.1571** (better) with `LON speed_mae` **+0.0764** and `accel_mae` **+0.0874** (WORSE), every one separated and **2.3–20× the measured inference-seed floor**. ⚠️ `cl − ha0_ext` **+0.0162 [−0.1648, +0.1980]** is SMALLER than that floor ⇒ **PARITY, never "beats"**. **(c) BY STRATUM: refav1 already beats `ha0_ext` ON TURNS** — `ccos`+0 **0.9195 vs 1.1521** (−0.2326; seed replicate 0.9238, so **54× the stratum noise**) — **and the entire deficit is on STRAIGHT road** (1.6960 vs 0.6285), as a TAIL (median +0.1933 vs mean +1.0675). **(d) SAFETY: refav1 is the ONLY arm that never leaves the actuator box (`envelope_rate` 0.0000, `max\|kappa\|` exactly the 0.2 clip) and it leaves the μ = 0.7 FRICTION CIRCLE on 29.6 % of windows at `v0 >= 2 m/s`, 42.1 % at ≥ 5, `peak_g` to 3.262 against a ground truth of 0.373** — because `kappa_max` is a CONSTANT; sustaining `GOAL_KAPPA_TURN = 0.08` at 20 m/s is 3.26 g, the measured maximum, recovered independently. `--kamm-mu 0.7` (`\|kappa\| ≤ μg/v²` on the candidate's own speed) takes `peak_g` max to **0.707**, halves the violation rate, **preserves `turn_left` recall and GT-turn ADE bit-identically**, and costs both LON metrics **less than their noise floors**. **(e) TWO NULLS, both with a non-zero same-breath control:** the `ccos` HOLD BRANCH (`ccosh`) repairs the cost on 25 % of windows (`basecost_cv` frac==1.0 0.2500 → 0.0000) and changes **not one plan** (`+0.0000 [0,0]` on all ten family metrics); the SEED LADDER at R 500–25 m is **never chosen** (not one window of 40 realises a rung) while `wk15` reaches the same band with no ladder ⇒ **the binding constraint is the COST, not the candidate set.** ⛔ **THREE LEVERS IMPLEMENTED, PINNED, OFF BY DEFAULT — defaulting any of them is a PI / Master Mind decision:** `cost_metric="ccosh"` (16 tests), `plan(seed_kappa_ladder=)` (13), `PlanConfig.kamm_mu` (15); every default is bit-identical and no banked number moves. ⚠️ **`D-REFAV1-CCOS-EVAL`'s pre-registered "compensated triple" `(12.859, 32.149, 64.297)` is superseded as a W_KAPPA prescription:** it was derived from a 643× decision-scale factor and predicted flat; the MEASURED optimum here is **15.11245**, fixed as 10 % of the goal decision at the realised curvature. The two rows are on different panels and neither retracts the other |

**Training health — MEASURED over 350 logged rows, `train_log.jsonl`:**

| signal | first 40 | middle | last 40 |
|---|---|---|---|
| `participation` | 15.9482 | 21.4348 | **22.7930** |
| `tgt_std_op` | 0.9991 | 1.0001 | 0.9978 |
| `tgt_std_tac` | 0.0958 | 0.2491 | **0.3160** |
| `loss` | 0.7214 | 0.6103 | 0.6139 |
| `grad_norm` | 1.5343 | 1.1498 | 1.3099 |

**0 non-finite loss rows of 350. 0 drift alarms in the training signal.** Participation rises
monotonically and `tgt_std_op` stays pinned at the anti-collapse target — the representation is
EXPANDING, not collapsing. ⛔ **This is a TRAINING-DYNAMICS claim only. Rank is NECESSARY, NOT
SUFFICIENT (C131)** — flagship v1 carried the highest rank ever measured here and had no
environment interpretation. No capability claim may be made from these curves.

⚠️ **TWO ARTIFACTS IN THIS RUN DIRECTORY ARE RED HERRINGS — both are the DONE-MARKER TRAP.**
`train_log.jsonl`'s last ROW reads **21,100**, not 21,109, purely because `--log-every 50` and
21,109 is not a multiple of 50 — the checkpoint is authoritative and says 21,109. And a
**`DRIFT_ALARM` file exists** saying *"log stale 9332s with trainer alive (hang?)"*: it fired
because `summary.json` was never written, so the supervisor relaunched the **already-finished**
run **80 times over 2.7 h** (`supervisor.log`, relaunch #1..#80, then *"REFUSING further
relaunches at step 21100"* at 03:34:55Z). Each relaunch resumed, printed `done: 21109 steps`,
and exited cleanly without logging — which is exactly what a stale log beside a briefly-alive
process looks like. **Neither artifact indicates a training failure.** The done-marker was
written by the Master Mind 2026-09-04 and both trainer and supervisor are confirmed gone.

⛔ **THE OPEN DEFECT IS NOW CLOSED AS A QUESTION AND OPEN AS A DEFECT — ANSWERED 2026-09-04 ON THE
FULL 141-CLIP SPLIT.** The question was whether the earlier 120/120 and 140/140 constant-velocity
reads survive the epoch. They do, and the larger sample makes the statement **sharper, not weaker**:

| quantity, n = 282 windows / 141 episode clusters | value |
|---|---|
| `cl` bit-identical to `ha0` (< 1e-9 m) | **270/282 = 0.9574** (max residual 2.7000 m) |
| `cl_controls` **exactly zero** | 270/282 |
| **κ identically zero** | ⭐ **282/282 = 1.0000 — the planner never turns, on any window** |
| **acceleration constant in time** | **282/282 = 1.0000** |
| **distinct plans emitted, in total** | ⭐ **2** — `a = 0` (270) and `a = −1.5` (12), **both entries of `_baseline_controls` that `icem_plan` injects into its own population** |

⇒ **the plan is an injected trivial baseline on 282/282 = 100 % of windows**; the 12 exceptions are
the `decel_1.5` baseline winning instead of `cv`/`hold_v0`, not evidence of planning. Paired
`cl − ha0` ADE **+0.0158 [+0.0007, +0.0315] separated** — the arm is *worse* than the floor it
collapses onto. Every LATERAL and trajectory-TACTICAL `cl − ha0` delta is exactly 0.0000 with a
zero-width interval. **MECHANISM** (source-grounded, `RESULT-refav1-21109-openloop.md` §1): the cost
adds `W_JERK·jerk² + W_KAPPA·κ²`, which only the injected constant-accel straight lines pay zero of,
while the world-model term varies along κ by a **median 1.99e-06 at THIS checkpoint** (mean 1.26e-05, p90
3.16e-05, max 1.26e-04; n = 282 — `D-REFAV1-COST-SCALE`, MEASURED 2026-09-04). ⚠️ **AMENDED 2026-09-05
(RETRACTION_LOG #21):** this clause used to quote *1.63e-10 against a float32 `1−cos` step of 5.96e-08* — that
is `D-REFAV1-COST-SURFACE`'s **incumbent**-checkpoint figure (its companion checkpoint read 5.82e-08, a 357×
spread inside that study's own table); float32 does NOT annihilate the signal (the κ sub-box spans 33.3 ulp;
what float32 costs is RESOLUTION — the argmin over 10 κ candidates is TIED on 45.4 % of windows); and the
binding penalty is **JERK, not κ²** (99.5 % of the median 0.362 penalty on the searched population;
`W_KAPPA = 0` leaves the plan flat, `W_JERK = 0` does not). **It is a property of the COST, not of the weights — so "it is early in
training" is refuted as an explanation and must not be offered again.**

⛔ **`planner.baseline_won_frac` UNDER-REPORTS this and must not be quoted.** It reads **0.6631**
while the true trivial-plan rate is **1.0000**: `plan_source` says `cem` on 95 windows and on
**95/95** of them the returned controls are bit-exactly an injected baseline. Both existing
tie-break repairs are gated on the LABEL rather than the content (`refa_v1_plan.py:277-281`,
`refa_v1.py:2203`). The honest statistic is the CONTENT of `cl_controls`.

⭐ **What the epoch DID buy, and it is not nothing** (same record): the **world model beats the
persist-last-field floor**, separated, at every horizon from 1.0 s out, with the margin growing
0.1129 → 0.2454 to 6 s (and honestly LOSING at 0.2 s, −0.0442); the **declared LON tactical head**
reads 0.4326 [0.3546, 0.5177] against a 0.2979 majority floor **under nav_zero**, the deployment
condition; and the **tactical decoder now asks for turns on 13.5 %** of windows (`TURN_R` 31 /
`TURN_L` 7 of 282) against the incumbent's `LANE_KEEP` on 140/140. ⛔ But the **strategic route head
is a pure nav echo**: 1.0000 under true nav, κ **−0.1427** under shuffle, and exactly the
majority-class rate with nav withheld.

⚠️ **Action-unit contract:** `actions[:, 0]` is a **road-wheel STEER ANGLE**, `arctan(L·κ)` at
the ENCODER's **L = 2.9000000 ± 3e-8** — NOT curvature, and ~2.9× its magnitude. See
RETRACTION_LOG #15: the old docstring inferred the channel's identity from an r = 0.995
correlation, and Pearson r is scale-invariant, so it cannot distinguish κ from 2.9κ. Anything
consuming that channel as a curvature is off by the same factor.

## 3. REF-B — hierarchical vision→action, **NO world model** (H1/D4 control)

**Shared** (`refb_config()`, `stack/tanitad/refs/refb.py`) — budget-matched to the flagship within ±2 %:

```
encoder      the SAME ViTEncoder class, trained from scratch: 9-ch 256 px patch16, d768 × depth 25
             (the ~130 M freed by having no predictor/imagination buys 25 blocks instead of 14)
readout      spatial grid 4, d_readout 128 ;  window 8
operative    d768 × depth 6, 12 heads, action_dim 2, action_seq 5 (0.5 s DIRECT heads, no recursion)
tactical     d512 × depth 6, 8 heads, 5 maneuvers, wp (5,10,15,20), d_intent 256   ← rev2 depth 4→6
strategic    d384 × depth 4, 6 heads, 4 nav cmds, d_cmd 128, d_ctx 256, n_route 3  ← rev2: real transformer
fallback     ConfidenceHead (hidden 512, fully DETACHED) + FeatureOOD (frozen buffers, 0 trainable)
optimizer    read PROGRAMMATICALLY from base250cam_config().train — lr 3e-4, wd 0.05, betas (0.9,0.95),
             warmup 2000, cosine.  Loss weights: action 1.0, seq 1.0, wp 1.0, man 0.5, route 0.5,
             inv 0.5, conf 1.0, route_ce_clamp 10.0
```

REF-B **structurally cannot** do imagination-error (D8), latent rollout (LOPS/SC-02), imagine-and-select
(D4), or closure reasoning (SC-01). That is the point of the arm. It is also **architecturally excluded**
from the closed-loop harness (no operative latent predictor + metric step-readout).

| Version | Run dir | Distinguishing flags | Params (total) | ADE@2s | Status |
|---|---|---|---|---|---|
| **v1 initial (4-layer)** | `refb-phase0-30k` | none (`speed_input=false`) | 262,509,213 | **0.8682 ± 0.0817** @6 k | superseded |
| **rev2 (2026-07-11)** | *(architecture revision, not a separate run)* | strategic → real d384×4 transformer + per-window nav derivation + route aux CE; tactical 4→6 | 260.7 M (rev1 `e616b23`), −0.124 % at rev2 `38cf9ca` | 🟥 never separately evaluated | folded into v1 |
| **speed-input reset (07-14)** | `refb-speed-30k` | `--speed-input --jerk-weight 0.02` → `speed_input`, `aux_accel` | 262,771,870 | **0.8255 ± 0.0992** @10 k | superseded |
| **refbpatch (07-17)** | `refb-refbpatch-30k` | `--refbpatch` → `+ aux_yaw`, `ego_dropout 0.5`, `path_dists (2,5,10,20)` | 263,038,375 | 🟥 crashed ≈step 500 | dead |
| **v2 / arch-v2 (07-18)** | `refb-refbpatch-v2-30k` | `--arch-v2 --refbpatch` | **271,619,880** | **0.5921 ± 0.0685** @29999 | ✅ **FINAL** |

---

### 3.1 REF-B v1 — `refb-phase0-30k`

Launched by the chained supervisor `/workspace/refb_pipeline.sh` (pod1), which gates the launch on
reproducing `physicalai-train-e438721ae894`. Params: encoder 179,263,616 · operative 51,731,724 ·
tactical 21,685,517 · strategic 8,385,027 · fallback 1,443,329 → **262,509,213**. ✅
Result (`refb`, 6 k): ADE@2s **0.8682 ± 0.0817** heldout / 0.8629 full-set, FDE 1.7341, miss 0.3343 —
**does not beat CV**. Mechanism: rotation-gain in curves 0.03, **yaw-rate probe R² = 0.11 (yaw-blind)**.
HF: `Sayood/tanitad-refb-speed` (the lineage repo).

### 3.2 REF-B rev2 (2026-07-11)

An **architecture revision**, not a distinct trained artifact. Fixed a real defect: the strategic head had
been training on a constant `follow` command. rev2 gives it a genuine `d384 × 4` causal transformer,
per-window nav commands derived from 15–25 s of future heading (`refb_labels.nav_command`), and its own
auxiliary route-heading CE. Tactical depth 4→6, funded by encoder 27→25. Commits `e616b23` (rev1, 260.7 M,
−0.82 %, 204 tests) → `38cf9ca` (rev2, −0.124 %). 🟥 No standalone eval exists.

### 3.3 REF-B speed-input reset — `refb-speed-30k`

`--speed-input` sets `cfg.speed_input` **and** `cfg.aux_accel` together (gated: off = byte-identical
state_dict, old ckpts resume). Command:
`python scripts/refb_train.py --data-root /workspace/data/physicalai_phase0/_epcache --out /workspace/experiments/refb-speed-30k --steps 30000 --speed-input --jerk-weight 0.02 --grad-checkpoint --ood-warmup 2000 --save-every 500 --seed 0` ✅
Result (`refb-10k`): **0.8255 ± 0.0992** heldout / 0.8372 full-set, FDE 1.6714, miss 0.2641 — turns
+0.255 m better than the 6 k, straights slightly worse.

> ⚠️ **Lineage trap, documented:** `tanitad-pod4:/workspace/rescue/experiments/refb-speed-30k/ckpt_prepatch_step8500.pt`
> is **byte-identical (md5)** to
> `tanitad-pod4:/workspace/rescue/experiments/refb-speed-30k/ckpt.pt`. There is one checkpoint, and it is
> at **step 10,000**, not 8,500. The file name is wrong.
>
> 📍 **Host added 2026-08-03 (this citation was a host-less fragment and resolved to nothing).** The run
> was produced on `tanitad-pod` at `/workspace/experiments/refb-speed-30k/`; that pod refuses connections
> as of 2026-08-03 and the **only reachable copy is pod4's rescue dump**. MEASURED (mine, read-only `ls`
> over ssh, 2026-08-03): both files present, **3 153 889 214 B each** — equal size, consistent with the
> byte-identical claim above, though I did **not** re-run md5 (that would put sustained disk I/O on a pod
> that is training `flagship-v1arch-v2bal-30k`). ⛔ **No HF copy**: no repo under `Sayood/` holds a file of
> that size (corpus-durability sweep, 2026-08-03) — so this arm is **single-disk on a rented pod**.

### 3.4 REF-B refbpatch — `refb-refbpatch-30k` (crashed)

`--refbpatch` bundles: `aux_yaw=True`, `ego_dropout=0.5`, `path_dists=(2,5,10,20)` and implies
`--speed-input` (`stack/scripts/refb_train.py:398-406`). Crashed at ≈step 500:
`RuntimeError: DataLoader worker exited unexpectedly — bus error — insufficient shared memory`, root cause
a MooseFS mmap slice crossing the worker boundary. Fixed by cloning mmap window tensors in `__getitem__`
(commit **`986b688`**) — the same fix that unblocked `--workers>0` and the REF-C launch.

---

### 3.5 REF-B **v2 (arch-v2)** — `refb-refbpatch-v2-30k` — ⭐ FINAL, 0.592

| Field | Value |
|---|---|
| **Status** | ✅ **COMPLETE at step 29999** (`metrics.json: {"final": {"step": 29999, …}, "steps": 30000}`, ckpt written 2026-07-19 20:19 UTC) |
| **Location** | `tanitad-pod:/workspace/experiments/refb-refbpatch-v2-30k/` · milestones `tanitad-pod:/root/refb_milestones/ckpt_step5000.pt`, `tanitad-pod:/root/refb_milestones/ckpt_step15000.pt`, `tanitad-pod:/root/refb_milestones/ckpt_step20000.pt` · eval copy `tanitad-eval:/root/models/refb-v2-30k/ckpt.pt`. ⚠️ **Reachability MEASURED 2026-08-03:** both `tanitad-pod` and `tanitad-eval` return `Connection refused` at their recorded addresses (a RunPod volume resize presents the same way, so this is *unreachable*, not *proven destroyed*), and `/root/refb_milestones/` is **not** in pod4's rescue dump. The **run dir itself IS rescued** — `tanitad-pod4:/workspace/rescue/experiments/refb-refbpatch-v2-30k/` — and its `ckpt.pt` size-matches the `ckpt.pt` in HF `Sayood/tanitad-refb-speed`. ⛔ **The three milestones have no reachable copy.** |
| **Distinguishing flags** | `--arch-v2 --refbpatch` (arch-v2 **implies** refbpatch) |
| **The v2 architecture delta** | `yaw_input=True` (**B2**: ego proprioception widened `v0` → `[v0, yr0]`) and `anchored_tactical=True` (**B1**: a DiffusionDrive/VADv2-faithful **time-anchored** tactical decoder replacing the unimodal `wp_heads`), with `anchor_space="time"`, `anchor_n=128`, `anchor_pool=4096`, `anchor_d=384`, `anchor_layers=4`, `anchor_heads=8`. Anchors are **FPS over real GT trajectory targets** built from the dataset at launch, not the synthetic default. ✅ |
| **Params** | encoder 179,263,616 · operative 52,256,526 · **tactical 30,270,742** (was 21.7 M) · strategic 8,385,667 · fallback 1,443,329 → **271,619,880** ✅ |
| **Exact command** | `/root/launch_v2.sh` on `tanitad-pod`:<br>`cd /workspace/TanitAD/stack && PYTHONPATH=/workspace/TanitAD/stack:/workspace/TanitAD/stack/scripts nohup setsid python3 scripts/refb_train.py --data-root /workspace/data/physicalai_phase0/_epcache --out /workspace/experiments/refb-refbpatch-v2-30k --arch-v2 --refbpatch --jerk-weight 0.02 --steps 30000 --grad-checkpoint --save-every 500 --workers 4 --prefetch 2 --amp --milestone-dir /root/refb_milestones --seed 0` ✅ |

**Results** ✅ *(`results/refb-v2-30k.json` and `refb-v2-20k.json`)*

| Metric | @20 k | @30 k (29999) |
|---|---|---|
| ADE@0.5s | — | 0.1033 ± 0.0120 |
| ADE@1s | — | 0.2173 ± 0.0260 |
| ADE@1.5s | — | 0.3793 ± 0.0450 |
| **ADE@2s** | **0.6462 ± 0.0548** | **0.5921 ± 0.0685** (full-set 0.5904) |
| FDE@2s | 1.3050 | 1.2305 |
| miss@2m | 0.2132 | 0.2025 |

@20 k it became the **first REF-B to beat the CV floor in every speed stratum** — validating the
time-anchored proposal decoder. Final training metrics at 29999: `man_acc 0.75`, `route_acc 1.00`,
`anchor_acc 0.469`, `n_modes 33`, `aux_yaw_r2 −0.106`.

> ✅ **Conflict resolved this session.** Weekly report W33 recorded this run as *"DEAD at 22,600/30,000"*.
> That was a **stale-log misread**: `refb-refbpatch-v2-30k.log` stopped being written at 12:08 UTC while
> training continued; `ckpt.pt` and `metrics.json` are both timestamped 20:19 UTC with `final.step 29999`,
> and 7,400 steps × ~3.9 s/step ≈ 8 h exactly accounts for 12:08 → 20:19. **The run completed. 0.592 is
> real and is confirmed in the raw eval JSON.**

> 🟥 **RECONSTRUCTION RISK — REF-B v2 is UNCOMMITTED.** `--arch-v2`, `anchored_tactical`, `yaw_input`,
> `anchor_space` **do not exist in this repo.** Verified: `stack/tanitad/refs/refb.py` has no
> `anchored_tactical`; `stack/scripts/refb_train.py` has no `--arch-v2`. The only copies are
> **pod-side, on `tanitad-pod`**:
> - `/root/refb_train_v4.py` (38,802 B) and `/root/refb_v4.py` (35,975 B) — the authored versions
> - `/workspace/TanitAD/stack/scripts/refb_train.py` and `.../tanitad/refs/refb.py` — the working-tree
>   copies actually executed (`git status` on that pod shows both as `M`, on `main@0f93b98`)
> - originals backed up as `/root/refb_train_orig_backup.py`, `/root/refb_orig_backup.py`
>
> The eval side is equally pinned: `taniteval/registry.py` notes the v2 checkpoints need
> `TANITEVAL_STACK_OVERRIDE=/root/models/assess-20260719/stack-v2b`.
> **The best-scoring reference arm we have cannot be rebuilt from this repo today. Highest-priority
> commit.**

---

## 4. REF-C — Anchored-Diffusion-C (DiffusionDrive-style)

`stack/tanitad/refs/refc.py` (committed: `6025769` redesign, `7e9c402` sizing). Replaces the old TCP-C GRU
trajectory/control branches with a fixed **anchor vocabulary** whose queries cross-attend the conv feature
map, emitting per-anchor confidence + offset, optionally refined by truncated denoising. Anchors are built
by **furthest-point sampling** (not k-means — comma2k19 is ~74 % straight and k-means collapses onto the
straight mode). Kept from TCP-C: torchvision-free ResNet encoder, measurement encoder with per-sample
ego-dropout, the **LAW** latent-world-model aux, the strategic-ctx hierarchy graft, the REF-C.1
target-speed head. Grafts: `hierarchy`, `graft_maneuver` (H19 maneuver→anchor prior, live from step 0),
`graft_imagination` (H15 belief field — **XL only**).

**Three presets exist in code; only two were ever instantiated, and only one was really trained.**

| Preset | `--config` | Encoder | Decoder | Anchors | Imagination | Measured params | Trained? |
|---|---|---|---|---|---|---|---|
| `refc_small_config()` | `small` | base_width 64, blocks (3,6,16,6) | d256, 4 heads, 3 layers | 64 / pool 2048 | off | **54,690,001** ✅ | ✅ **yes** — `refc-diffusion-small-v21-30k`, 30 k complete + evaluated (§4.2) |
| `refc_config()` | `base` | base_width 88, blocks default | d384, 4 layers | 128 / pool 4096 | off | **104,191,577** ✅ *(measured 2026-07-20; the docstring's "~110 M" was 5.6 % high)* | ✅ **yes** — `refc-diffusion-base-v21-30k`, 30 k complete + evaluated (§4.3) |
| `refc_xl_config()` | `xl` | base_width 124, blocks (3,8,20,6) | d512, 8 heads, 6 layers | 256 / pool 4096 | **on** | **251,932,584** ✅ | ✅ **yes** |

---

### 4.1 REF-C-XL — `refc-diffusion-xl-30k` — ✅ **COMPLETE at step 29,999**

| Field | Value |
|---|---|
| **Status** | ✅ **FINISHED** on `tanitad-pod3` 2026-07-20 09:19 UTC at step **29,999 / 30,000**. GPU released. |
| **Location** | `tanitad-pod3:/workspace/experiments/refc-diffusion-xl-30k/` (source) · **final eval copy `tanitad-eval:/root/models/refc-xl-30k/ckpt.pt`, md5 `966d4eff1ea5ddf86efba01b8344e198`** (pulled after the trainer exited, so the file was quiescent) · superseded mid-training snapshots: `refc-xl-snap` (~16 k / 28 k) |
| **Architecture** *(from run `config.json`)* | encoder 9-ch 256 px, `base_width 124`, blocks (3,8,20,6) → 8×8×F map · measurement `{hidden 128, d_out 128}` · trajectory horizons (5,10,15,20) · anchors `{n 256, pool 4096, seed 0}` · decoder `{d 512, 8 heads, 6 layers, ff_mult 4, aux_hidden 512, diffusion_steps 2, noise_std 0.1}` · law `{hidden 2048}` · strategic `{hidden 768, d_ctx 96}` · imagination `{d 512, depth 6, 8 heads, ff_mult 4, head_hidden 1024}` · `ego_dropout 0.5` · `hierarchy true`, `graft_maneuver true`, `graft_imagination true`, `graft_target_latent false`, `grounded_selector false`, `refc1 false`, `path_dists (2,5,10,20)`, `speed_bins 4`, `speed_max 30.0` ✅ |
| **Params** | encoder 199,496,532 · measurement 17,280 · strategic 4,133,472 · decoder 22,702,345 · imagination 20,986,339 · aux 513,960 · law 4,082,656 → **251,932,584** ✅ |
| **Optimizer** | **Adam** (DiffusionDrive/TCP convention, *not* AdamW), lr **1e-4**, warmup 2000, cosine. Loss weights: traj 1.0, cls 1.0, law 0.5, route 0.1, man 0.1, speed_cls 0.2 ✅ |
| **Data** | `/workspace/pai_epcache` (pod3 copy of the same 2,376-ep parity set); anchors `/workspace/experiments/refc_anchors_full.pt` built by `stack/scripts/build_refc_anchors.py` |
| **Exact command** *(live `ps`)* | `cd /workspace/TanitAD/stack && PYTHONPATH=/workspace/TanitAD/stack PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup python3 scripts/refc_train.py --data-root /workspace/pai_epcache --out /workspace/experiments/refc-diffusion-xl-30k --steps 30000 --mode diffusion --config xl --anchors /workspace/experiments/refc_anchors_full.pt --batch 20 --workers 6` ✅ |
| **Code state** | `stack/tanitad/refs/refc.py` + `stack/scripts/refc_train.py` are **committed in this repo** (`6025769`, `7e9c402`, 15 refc tests). ⚠️ On pod3 the file shows as **untracked** (`?? stack/tanitad/refs/refc.py`) — the pod predates the commit; verify the pod copy matches HEAD before claiming byte-parity. |
| **HF** | ✅ **`Sayood/tanitad-refc-xl`** — public + **gated `manual`** (access by owner approval), pushed 2026-07-25. Files: `ckpt.pt` **3,024,021,445 B** (md5 `966d4eff1ea5ddf86efba01b8344e198`, re-verified against this row immediately before upload), `config.json`, `metrics.json`, model card. An anonymous `HEAD` of `https://huggingface.co/Sayood/tanitad-refc-xl/resolve/main/ckpt.pt` returns **401 `GatedRepo`** *(re-verified by me 2026-08-03, unauthenticated request, `X-Error-Code: GatedRepo`)* — weights are NOT world-downloadable (verified, not assumed). Now 3 copies (HF + eval pod + pod3). Note: `…/incoming/2026-07-25-refc-hf-push/NOTE.md` |

**Results — FINAL step 29,999 (`refc-xl-30k`), 881 windows** ✅ *(read from the raw eval run 2026-07-20)*

| Metric | **FINAL 29,999** | 28 k (provisional) | ≈16 k snapshot |
|---|---|---|---|
| **ADE@2s** | **0.458 ± 0.057** | 0.470 ± 0.057 | 0.5645 ± 0.0447 |
| FDE@2s | **0.972** | — | 1.1076 |
| miss@2m | **0.146** | 0.154 | 0.1495 |
| TMS | 0.203 | — | — |

> ❌ **RETRACTED 2026-07-20 — "REF-C-XL finishes 0.006 m behind the deployed flagship v1 (0.4522)".**
> Wrong magnitude **and** wrong conclusion. The 0.006 m was a difference of *split-means* (0.4522 vs
> 0.4577); on the full 881 windows the gap is **0.0443 m — 8× larger**. The leaderboard was ranking on
> a statistic that **compresses between-arm differences**. Under the **paired episode-cluster
> bootstrap** (`taniteval/ci.py`, 2000 resamples over the 40 val episodes) the two arms are
> **NOT separated**: Δ(REF-C − flagship) **+0.0443 m, CI95 [−0.0544, +0.1465]**, P(Δ>0) = 0.809.
>
> **Correct statement: flagship v1 and REF-C-XL are statistically indistinguishable on ADE@2s.** A
> budget-matched direct-head diffusion arm ties the world-model stack. Leaderboard rows 1–2 are a tie,
> not an ordering — and per-window correlation is only 0.207 here, so pairing buys little power
> (1.02×); the tie is real, not an artefact of a weak test.
> Source: `Project Steering/CI_RECOMPUTE_2026-07-20.json`. **The `± ci95` values in the table above are
> the deprecated `overlapping_holdout_se`** (measured **1.28–2.06× too narrow** across 10 arms; see §7).
> Decision-grade: full-set **0.4714**, bootstrap CI95 **±0.0830** → **[0.3896, 0.5556]**.

> 🔬 **The selection flaw — REF-C ranks with the UN-refined anchor's score.**
> Read from `refc.py::AnchoredDiffusionDecoder.forward`: all 256 anchors ARE denoised (no
> top-K gate), **but selection uses the t=0 classifier score over the ORIGINAL anchors — the
> denoise passes return `_, off` and their own confidences are DISCARDED.** Geometry is
> refined; ranking is not.
>
> **CORPUS figures (n=881, canonical val — use THESE):**
> selected **0.4714** full-set · **oracle-in-fan 0.1640** · gap **0.3075 m** ·
> `frac_sel_2x_worse` **0.454**. ⚠️ An earlier revision of this section quoted
> *0.295 / 65 %* — those were **single-clip** (ep11, stride-1) values mis-stated as corpus
> figures. The ep11 illustration itself stands: ADE(selected) 2.572 m vs oracle 0.305 m (8.4×),
> and the raw vocabulary already held a 0.290 m plan, so it is neither a coverage nor a
> refinement failure.
>
> **⛔ THE ORACLE GAP IS ~92 % IRREDUCIBLE — stop quoting it as available headroom.**
> REF-C v1.2 settled this across **47 trained arms**: a learned re-scorer recovers at most
> **8.4 % of the ORACLE gap, on its own training data** *(qualifier added 2026-08-03: an unrelated **8.4 %** at §1.6 is a **relative** change in the flagship's fan — the two were merging)*. Not capacity (smaller heads are worse), not
> overfitting (dev tracks train). The 0.1640 oracle is a **minimum over 256 candidates scored
> against ONE realised future** — most of the distance below the incumbent is that minimum's
> *statistics over aleatoric outcomes*, not recoverable signal. An earlier revision of this
> section (mine) claimed "oracle within top-8 = 87 % of the gap, so fund the learned ranker".
> That framing was wrong: top-8 bounds where the *lottery* is least severe, not what is
> *learnable*. **Selection is no longer the productive lever on REF-C.**
>
> ❌ **REFUTED — do not add a target-speed term to the selection score.** REF-C v1.0 measured
> it: cost re-ranking recovers **0.0 %** (best blend point is λ=0, the unmodified baseline;
> pure cost −171 %). A **GT-perfect speed-matcher scores 1.1236, WORSE than baseline**, and a
> GT-perfect along-track-only ranker caps at 34 %. VTARGET sits +1.42 m/s above v0 and is a
> 10–20 s free-flow *aspiration* — used as a 2 s reference it is worse than holding v0
> (MAE 1.65 vs 0.475) and makes braking windows **+0.51 m worse**. Right quantity, wrong
> timescale.
>
> ⚠️ **Do NOT naively "score the refined trajectory" either.** Selecting on the discarded
> refined-pass confidence scores **1.36593 — 2.9× WORSE than baseline** — because
> `refc_train` never supervises the conf head at denoise timesteps, so that signal is
> *unsupervised noise*. This retroactively explains why flagship v1.5's version of the same
> fix degraded as its fan sharpened.
>
> **The two selection experiments, both settled:**
>
> | | approach | full-set ADE@2s | verdict |
> |---|---|---|---|
> | **REF-C v1.0** | hand-written cost re-rank, 0 new params | 0.4714 (λ=0 best) | **0.0 % recovered** — best blend point is the untouched baseline; pure cost −171 % |
> | **REF-C v1.2** | learned re-scorer, soft distance-weighted target, frozen decoder | **0.46251** vs 0.47144 | **+2.9 % of the gap; NOT significant** (paired Δ +0.00893, CI [−0.0062, +0.0250]) |
>
> v1.2's one clean win is over v1.0: **a learned ranker does what a hand-written cost provably
> cannot** — qualitatively real, quantitatively small. Also established there: **hard-argmin is
> the worst target in all five feature configurations** (pointwise ≈ warm-listwise >
> cold-listwise > hard), the frozen decoder embedding is nearly worthless (+3.01 % on geometry
> + frozen logit alone vs +3.61 % with it), and top-K is target-dependent (`regress` collapses
> on the full fan, `soft` tolerates it; K=8–32 a flat plateau).
>
> **Where the lever actually is now:** REF-C **proposes** ~2× better than flagship v1.5
> (oracle 0.164 vs 0.338) while v1.5 **mis-ranks** about half as often (0.235 vs 0.454). The
> two arms fail in opposite directions, so the open question is proposal quality and the
> architecture that produces it — not the ranker.
> Evidence: `taniteval/taniteval/plan_fan.py`, `taniteval/taniteval/refc_rerank.py`,
> `stack/tanitad/models/refc_rescorer.py`, `Benchmarks & Eval/PLANNER_VIZ_CONCEPT.md`,
> `Research/2026-07-20-refc-cost-rerank-tier0.md`,
> `Research/2026-07-20-refc-v12-learned-rescorer.md`.

**Strata — FINAL step 29,999** *(read live from `results/refc-xl-30k.json`; an earlier revision of this
row printed the ~16 k model column against the FINAL header — the CV baselines were right, the model
numbers were stale, which understated REF-C everywhere)*:

| stratum | model ADE@2s | CV | n |
|---|---|---|---|
| speed **high** | **0.3243** | 0.6468 | 294 |
| speed med | 0.4989 | 0.9345 | 293 |
| speed low | 0.5912 | 0.9322 | 294 |
| curv straight | 0.3865 | 0.4393 | 634 |
| curv gentle | 0.6751 | 1.3566 | 125 |
| curv sharp | 0.7040 | 2.3764 | 122 |

**Beats CV in every stratum, including straight** (0.3865 vs 0.4393 — the 16 k row had it LOSING there
at 0.523 vs 0.439; that ✗ was an artefact of the stale numbers). Overall full-set 0.47144, miss@2m
0.14188, FDE 1.00614, TMS 0.21351.

> 🔬 **The high-speed win is bigger than previously briefed.** Against flagship v1's 0.5513 in the same
> stratum, REF-C FINAL scores **0.3243** — not the 0.330-vs-0.551 quoted from the 28 k provisional. This
> is the stratum flagship is weakest in, and a direct-head diffusion arm beats the world-model stack
> there by ~41 %.
Evaluated through `taniteval.refc_eval` — REF-C has its **own** trajectory decoder, no grounded operative
rollout (`step_readout = None`).

---

### 4.2 REF-C-small (54.7 M) — `refc-diffusion-small-v21-30k` — ✅ **COMPLETE at step 29,999 · EVALUATED 2026-07-22** — closes the D-030 ladder

*(History: the prior `small` instantiation was a **150-step classifier smoke** at
`tanitad-pod3:/workspace/experiments/refc-smoke320/`, `param_breakdown.total = 54,690,001`, never trained
on the full set. As of 2026-07-22 the real 30 k run below **supersedes it** — small is now trained on the
2,376-ep parity set and evaluated on the canonical val.)*

**The ambiguity, stated precisely — three distinct claims are in circulation:**

1. **Task-brief / some docs:** *"REF-C small 54.7 M (DiffusionDrive-scale preset) vs XL ~252 M (the one
   actually trained, 0.565@16k)."* — correct on both sizes and on which was trained.
2. **A conflicting framing in the eval-path note** described the live run as *"diffusion-XL … ~54.7 M."*
   That is **wrong**: the live run passes `--config xl` and its own `config.json` books **251,932,584**
   params. `taniteval/registry.py` carries an explicit corrective: *"this is the XL scale arm, ~252 M —
   NOT the 54.7 M `small`/DiffusionDrive-scale preset."* ✅
3. **Internal drift in `small`'s own size:** commit `36d979f` introduced it as **~28 M**; commit `7e9c402`
   re-anchored it to **54.7 M** ("research-anchored, DiffusionDrive scale, per Sayed"); the docstring now
   says "~55 M, tests pin the 45–65 M band". The 54,690,001 measurement confirms the *current* code.

**RESOLVED 2026-07-22 — the bottom rung landed.** `refc-diffusion-small-v21-30k` (tanitad-pod2 A40,
30,000 steps, ~7 h 10 m, PID 57658). **Same command as base §4.3, only `--config small` + the 64-anchor
vocab differ; `--labels v21` held constant, so small-vs-base isolates SCALE with NO label confound.**
Parity proven live: **2,376 eps / 406,099 windows**, v21 label coverage **[0.121 / 0.5645 / 0.115 /
UNKNOWN 0.1995]** bit-identical to base, `param_breakdown.total = 54,690,001`. Anchors
`refc_anchors_small64.pt` = **base128[:64] == full256[:64]** (bit-exact nested FPS prefix, seed 0), so the
scale-A/B matched-vocabulary control nests vs both base and XL (`nested vocabulary: True` in both runs).
Eval **identical to base/XL**: `taniteval.refc_eval` on the canonical 40-ep / 881-window val, nav=follow,
2 truncated-denoise steps.

**Results — FINAL step 29,999 (`refc-small-30k`), 881 windows** ✅

⛔ **CITATION CORRECTED 2026-08-03.** This block previously cited
`taniteval/results/refc-small-30k.json` as *the raw* and the hub directory as *"repo copies"*.
**`taniteval/results/refc-small-30k.json` DOES NOT EXIST** (probed at `taniteval/results/`,
`taniteval/taniteval/results/`, and repo-wide by name). The hub directory is not a copy — **it is
the only source**, and it holds more than the dead citation claimed:

```
TanitAD Research Lab/Benchmarks & Evals/Implementation/incoming/2026-07-22-refc-small-30k/
  refc-small-30k.json                          ← the raw eval output
  scaleab_refc-small-30k_vs_refc-base-30k.json
  scaleab_refc-small-30k_vs_refc-xl-30k.json   ← the brace form `{base,xl}` was never a real path
  windows_refc-small-30k.pt   fan_refc-small-30k.pt
  refc_anchors_small64.pt     provenance.json  eval_registry_after.py
```

⇒ **RULE: a shell brace expansion is not a citation.** `…_vs_refc-{base,xl}-30k.json` names no file
and cannot be checked by anything that reads the registry literally — which is every reader and
every script. Write both paths.
⇒ **RULE: never label the only copy of an artifact a "copy".** It invites deletion of the thing the
number rests on, and it sends the next reader to a path that does not exist.

| Metric (full-set, episode-cluster bootstrap B=2000) | **small** (54.7 M) | base (104.2 M) | XL (251.9 M) |
|---|---|---|---|
| **ADE@2s (selected)** | **0.5261 [0.4295, 0.6262]** | 0.4728 [0.3835, 0.5699] | 0.4714 [0.3896, 0.5556] |
| FDE@2s | 1.1115 [0.9041, 1.3224] | 1.0031 | 1.0061 |
| miss@2m | 0.1714 [0.1168, 0.2281] | 0.1419 | 0.1419 |
| TMS-openloop | 0.159 | 0.1957 | 0.2135 |
| plan tick p50 fp32 | **11.50 ms** | 21.78 ms | 44.06 ms |

**Paired (small − X), same 881 windows:** vs base **+0.0533 [+0.0167, +0.0925] SEPARATED** · vs XL
**+0.0546 [+0.0189, +0.0940] SEPARATED**. Beats CV (0.8377) with margin, and in every stratum
(high 0.358 / med 0.549 / low 0.672 · straight 0.408 / gentle 0.813 / sharp 0.848).

**Oracle-in-fan (proposal quality) — the read the decision needs:**

| | small (64 anc) | base (128) | base@64 | XL (256) | XL@64 |
|---|---|---|---|---|---|
| oracle-in-fan | **0.2213** | 0.1914 | 0.2833 | 0.1640 | 0.4368 |
| sel_gap | 0.3048 | 0.2813 | 0.1895 | 0.3075 | 0.0346 |
| frac_sel_2x_worse | 0.3825 | 0.4109 | 0.2940 | 0.4540 | 0.1771 |

Paired oracle: small − base **full** +0.0299 SEPARATED (small worse — fewer anchors); small − base **@64
matched** **−0.0620 [−0.0801, −0.0435] SEPARATED — small BETTER**; small − XL@64 **−0.2155 SEPARATED —
small far better**. Oracle-over-first-K: small ≤ base ≤ XL at **every** shared K (4→64), i.e. the small
encoder's fan is the **tightest per-anchor**.

### ✅ **VERDICT — the ladder has a small knee, and it is ANCHOR-COUNT, not encoder scale.**
Small does **not** hold the base≈XL tie on the shipping metric: selected ADE@2s is **SEPARATED-worse than
both base and XL by ~0.053 m** (base≈XL was +0.0013, not separated — so small is the ladder's first
separation). **But the mechanism is decisive.** On the matched 64-anchor vocabulary small's fan is
**better** than base's and far better than XL's, and small's full-fan oracle (0.221) trails base's (0.191)
**only because small carries half the anchors** (64 vs 128) — anchors are ~0.05 MB buffers, not params.
The **2.4× encoder/param cut (48 M vs 90 M encoder) did NOT degrade proposal quality**; the smaller
encoder proposes at least as tightly per-anchor. This **extends §4.3 a full rung down: the fan lever is
anchor-vocabulary WIDTH, not encoder scale.**

**For v4's decoder budget:** REF-C's encoder is over-provisioned even at base — v4 can shrink the encoder
toward small's **~48 M with no measured loss of fan quality**, provided the anchor vocabulary stays wide
(**≥128**, nearly free). The selected-ADE knee is recoverable by anchor count, not encoder params.
small-vs-base is the **clean** scale test (shared v2.1 labels); small-vs-XL still carries the base/XL label
confound. Efficiency bonus: small's **11.5 ms** plan tick is 1.9× faster than base, 3.8× faster than XL,
at 12 % of the 100 ms budget. Evidence class: **MEASURED** (this run + eval, artifacts staged in-repo).

---

### 4.3 REF-C-base (medium, 104.2 M) — `refc-diffusion-base-v21-30k` — ✅ **COMPLETE at step 29,999 · EVALUATED 2026-07-21**

| Field | Value |
|---|---|
| **Status** | ✅ **FINISHED** on `tanitad-pod3` 2026-07-21 04:44 UTC at step **29,999 / 30,000** (`metrics.json` `final.step` 29999, `steps` 30000 — report it as step-29999). GPU released. Evaluated on `tanitad-eval` 2026-07-21 05:18–05:19 UTC under the `refc-base-eval` GPU lock. |
| **Location** | `tanitad-pod3:/workspace/experiments/refc-diffusion-base-v21-30k/` (source, + 5 k/15 k/20 k milestones) · **eval copy `tanitad-eval:/root/models/refc-base-30k/ckpt.pt`, md5 `8f10d6f934f4199e11ddc7352e074939`** (pod3→eval direct agent-forwarded scp, 1.25 GB in 70 s ≈ 17.9 MB/s, md5 identical both ends; the pod3 trainer had already exited so the source was quiescent) · TanitEval key **`refc-base-30k`** |
| **Params** *(measured at instantiation)* | encoder 90,458,632 · decoder 8,634,505 · strategic 1,903,680 · law 2,902,720 · aux 274,760 · measurement 17,280 · imagination **0** (graft off, XL-only) → **104,191,577** ✅ |
| **Parity with XL** | same corpus `physicalai-train-e438721ae894` (2,376 eps / 406,099 windows), 30 k steps, **Adam** lr 1e-4 / warmup 2000 / cosine, same loss weights, `--mode diffusion`, `--batch 20 --workers 6` |
| **Deliberate differences** | `--config base` (2.42× smaller) · **128** FPS anchors — verified a **strict prefix of XL's 256** (`refc_anchors_base128.pt`, same script/source/pool-cap/seed) · H15 imagination OFF (preset design) · **route labels v2.1** |
| **⚠️ Confound** | XL trained with **v1** route labels (`route_target(nav_cmd)` — circular *and* straight-by-default; `labels_v2` was never set in `refc_train.py`). This run uses **v2.1** (`route_from_future_v21`, `use_net_dyaw=False`, ROUTE_UNKNOWN=3 **masked** out of the 0.1-weight CE, never clamped). **medium-vs-XL therefore conflates scale and labels.** Calibration: the flagship v1.5 end-to-end label effect was +0.025 m, not CI-separated. |
| **Label coverage** *(4,000-window sample, in `config.json`)* | left 0.121 · straight 0.5645 · right 0.115 · **UNKNOWN 0.1995 (masked out)** → 80.05 % judgeable, vs v1's straight-by-default target |
| **Code** | `stack/scripts/refc_train.py` gained `--labels {v1,v21}` (**default `v1` = XL-reproducible**), `RouteV21Dataset`, a fail-loud masked route CE, and 5 k/15 k/20 k/30 k **milestone archiving** (the gate series XL lacks). 15/15 `tests/test_refc.py` pass. Pod3 drift repaired before launch (`refb_labels.py` still had `use_net_dyaw=True`; `ckpt_io.py` was absent) — backups in `/workspace/ops/backup-20260720-refcmed/`. |
| **Eval** | canonical `taniteval.refc_eval` path, **identical to XL**: n=881 windows / 40 val eps / `/root/valdata/physicalai-val-0c5f7dac3b11`, window 8 / stride 8, nav=follow, 2 truncated-denoise steps. Parity proven three ways: same 881 `eid`s, bit-identical GT, and **bit-identical CV baseline in every stratum** (0.6468 / 0.9345 / 0.9322 high/med/low, 0.4393 / 1.3566 / 2.3764 straight/gentle/sharp — the same numbers §4.1 prints for XL). Registry entry `refc-base-30k` added to `taniteval/taniteval/registry.py` with `config_preset="base"`. |
| **Note** | `TanitAD Research Lab/Benchmarks & Evals/Research/2026-07-20-refc-medium-scaling.md` (pre-registered the reading rule) |
| **HF** | ✅ **`Sayood/tanitad-refc-base`** — public + **gated `manual`**, pushed 2026-07-25. Files: `ckpt.pt` **1,250,838,325 B** (md5 `8f10d6f934f4199e11ddc7352e074939`, re-verified immediately before upload), `config.json`, `metrics.json`, model card. An anonymous `HEAD` of `https://huggingface.co/Sayood/tanitad-refc-base/resolve/main/ckpt.pt` returns **401 `GatedRepo`** *(re-verified by me 2026-08-03, unauthenticated request, `X-Error-Code: GatedRepo`)*. Now 3 copies (HF + eval pod + pod3). Note: `…/incoming/2026-07-25-refc-hf-push/NOTE.md` |

**Results — FINAL step 29,999 (`refc-base-30k`), 881 windows** ✅ *(raw: `taniteval/results/refc-base-30k.json`)*

| Metric | **REF-C-base** (104.2 M) | REF-C-XL (251.9 M) | paired Δ (base − XL), episode-cluster bootstrap |
|---|---|---|---|
| ADE@2s *(full-set, decision-grade)* | **0.4728** · CI95 [0.3835, 0.5699] | 0.4714 · [0.3896, 0.5556] | **+0.0013 [−0.0281, +0.0316] — NOT separated** |
| FDE@2s *(full-set)* | **1.0031** · [0.8148, 1.2087] | 1.0061 · [0.8301, 1.1875] | **−0.0030 [−0.0619, +0.0584] — NOT separated** |
| miss@2m *(full-set)* | **0.1419** · [0.0874, 0.2000] | 0.1419 · [0.0943, 0.1918] | **+0.0000 [−0.0261, +0.0272] — NOT separated** |
| TMS-openloop *(full-set)* | 0.1957 | 0.2135 | — |
| *legacy `heldout ±` (deprecated, for continuity with §4.1's published row)* | *0.4523 ± 0.0497* | *0.458 ± 0.057* | — |

> **Verdict: REF-C-base and REF-C-XL are statistically indistinguishable on everything that ships.**
> All three paired intervals straddle zero and the point deltas are ≤0.003 m — a 2.42× parameter cut
> and a **2.20× encoder cut** (90,458,632 vs 199,496,532) cost **nothing measurable** on this corpus.
> Per-window ADE correlation 0.789, so the pairing is doing real work (the test is not weak).
> Estimator: `taniteval/ci.py` episode-cluster bootstrap, B=2000 over the 40 val episodes; paired form
> for the deltas. Reproduce from `taniteval/results/windows_refc-base-30k.pt`, `taniteval/results/windows_refc-xl-30k.pt`, `taniteval/results/fan_refc-base-30k.pt` and `taniteval/results/fan_refc-xl-30k.pt` (four files, all verified present 2026-08-03) with
> `taniteval/refc_scale_ab.py analyze`.

**Strata — FINAL step 29,999** *(CV column is bit-identical to §4.1's, which is the parity proof)*:

| stratum | base ADE@2s | XL ADE@2s | CV | n |
|---|---|---|---|---|
| speed **high** | 0.3510 | **0.3243** | 0.6468 | 294 |
| speed med | **0.4483** | 0.4989 | 0.9345 | 293 |
| speed low | 0.6189 | **0.5912** | 0.9322 | 294 |
| curv straight | 0.3866 | 0.3865 | 0.4393 | 634 |
| curv gentle | 0.6778 | 0.6751 | 1.3566 | 125 |
| curv sharp | 0.7105 | 0.7040 | 2.3764 | 122 |

**Beats CV in every stratum**, including straight. The two arms trade strata (base wins med by 0.051,
XL wins high by 0.027 and low by 0.028) — no stratum-level ordering survives as a scale story.

**Fan quality — the read the decision actually needs** *(raw: `taniteval/results/scaleab_refc-base-30k_vs_refc-xl-30k.json`)*

| | base (128 anchors) | XL (256 anchors) | XL restricted to its first **128** |
|---|---|---|---|
| **oracle-in-fan** | **0.1914** [0.1654, 0.2184] | **0.1640** [0.1414, 0.1902] | 0.2624 [0.2262, 0.3011] |
| sel_gap (selected − oracle) | 0.2813 | 0.3075 | 0.2091 |
| `frac_sel_2x_worse` | 0.4109 | 0.4540 | 0.3190 |

*Paired:* base − XL(256) **+0.0275 [+0.0142, +0.0405] SEPARATED** (XL better) · base − XL(128)
**−0.0710 [−0.0965, −0.0502] SEPARATED** (base better).

> 🔬 **The fan lever is anchor-vocabulary WIDTH, not encoder scale.** base's 128 anchors are a
> **bit-exact prefix** of XL's 256 (verified at load: `max|A − B[:128]| = 0`), so the fans can be
> compared over the identical vocabulary. Oracle-in-fan over the first K anchors:
>
> | K | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
> |---|---|---|---|---|---|---|---|
> | **base** | 3.193 | **1.686** | **0.813** | **0.527** | **0.283** | **0.191** | — |
> | **XL** | 3.535 | 2.274 | 1.226 | 0.806 | 0.437 | 0.262 | **0.164** |
>
> base is at least as good at **every matched K**, and XL's entire oracle advantage arrives with
> anchors 129–256. Anchors are a **buffer, not parameters** (0.048 M of buffers total) and the decoder
> is only **~1.7 ms of base's 21.8 ms tick** (encoder 90.7 %), so widening the vocabulary is nearly
> free while widening the encoder demonstrably bought nothing here.
> ⚠️ **Two caveats, both real.** (1) A prefix restriction structurally penalises XL: its
> winner-takes-all training spread modes across 256 slots, so the interstitial anchors nearest ~half
> its targets are exactly what the restriction removes. Read the curve's shape, not one K. (2) The
> **label confound below is of the same magnitude as every oracle delta here** and points the same
> way as base — so "base's encoder proposes better" is NOT established; "XL's bigger encoder does not
> buy fan quality" is what the evidence supports.

> ⚠️ **CONFOUND — SCALE, ANCHOR COUNT AND LABELS MOVE TOGETHER.** base trained on route labels
> **v2.1**, XL on **v1** (row above). The matched-K control removes the anchor-count confound; nothing
> removes the label one. Calibration from flagship v1.5, the only place the label change was measured
> end-to-end: ADE **+0.025 m (not CI-separated)** but **oracle −0.058 m** — i.e. v2.1 labels
> *improved the proposal set* by more than either oracle delta measured here, and base is the arm that
> had them. **Do not present a clean scaling conclusion.** What IS separable: on ADE/FDE/miss the arms
> tie, so the label effect would have to be ≥0.03 m *and* exactly cancel a scale effect to hide one —
> possible but unevidenced. What is NOT separable: the sign and size of the encoder-scale effect on
> oracle-in-fan. The clean resolution remains one control run (XL-with-v2.1 or base-with-v1).

**Efficiency — batch 1, one A40, identical precision flags** *(raw: `results/eff_refc-base-30k.json`)*

| | base | XL | ratio |
|---|---|---|---|
| plan tick p50 fp32 / tf32 / amp16 | **21.78 / 15.81 / 15.88 ms** | 44.06 / 27.78 / 21.00 ms | **1.32–2.02× faster** |
| p99 fp32 | **22.33 ms** | 44.44 ms | meets 10 Hz in all 3 precisions (both arms do) |
| GFLOPs / peak MB | **292.5 / 556.7** | 702.2 / 1178.4 | 0.42× / 0.47× |
| encoder share of the tick | 90.7 % | 88.7 % | — |

**What this settles for v3.5** (`V35_DESIGN.md` §3.6 fires the "base ≈ XL" branch): (i) the decoder
geometry can be trimmed to base's **d384 / 4-layer / 128-anchor** (8.6 M vs XL's 22.7 M); (ii) ⭐
REF-C-**base**'s 90.5 M encoder is **validated** as the second-KV candidate that makes §2.3
alternative ② fit under the 400 M cap (≈348 M) — the XL form (≈457 M) stays over cap and now has no
measured accuracy argument for itself either; (iii) the ~140 M headroom should **not** be spent
widening this encoder — on the only near-matched test we have (base's 90.5 M vs flagship v1's
87.1 M encoder, within 3.8 %), 2.2× the encoder bought **0.001 m**.

---

### 4.4 REF-C CLOSED-LOOP — AlpaSim NuRec suite (n = 12) · ⚠️ **RECONSTRUCTION-OOD CONFOUNDED** — MEASURED 2026-07-22

The program's first **external-simulator** closed-loop numbers (the §8.1-#3 imagination-in-the-loop harness
was self-referential). AlpaSim on **NuRec** photoreal reconstructions, **480×854**, 20 s rollouts. Raw
(`…/incoming/2026-07-22-alpasim-closedloop-evalpod/`): `REFC_suite_results.json`
(+ `REFC_suite_base_results.json` and `REFC_suite_xl_results.json`, both verified present 2026-08-03), open-loop control `REFC_openloop_diagnostic.json`, flagship
`Flagship_v1_results-summary.json`. **"pass" = no at-fault collision AND no off-road** (`score_criteria`).

> ⚠️⚠️ **These numbers are ENV-CONFOUNDED, not a clean model result (`RETRACTION_LOG.md` C6, 07-22).**
> The open-loop control settles it: **REF-C's open-loop ADE *on the AlpaSim reconstructions* is 1.52 m
> (de@2s 2.58), 3.21× its taniteval real-footage 0.4728** (4 scenes / 288 predictions, per-scene
> 1.40–1.77 m; `REFC_openloop_diagnostic.json`). REF-C is fed NuRec input **~3× off its training
> distribution** → the at-fault / pass rates measure **model × reconstruction-fidelity, NOT the model.**
> The base-vs-XL *ordering* survives (same OOD both); **"REF-C collides closed-loop" is NOT a clean model
> indictment.**

| metric | **REF-C-base** (104.2 M) | **REF-C-XL** (251.9 M) |
|---|---|---|
| at-fault collision | **33.3 % (4/12)** | **33.3 % (4/12)** |
| off-road | 16.7 % (2/12) | 25.0 % (3/12) |
| pass rate | **6/12** | 5/12 |
| mean score | **0.345** | 0.246 |
| dist-to-GT trajectory (m) | **1.642** | 1.973 |
| progress-rel | 0.877 | 0.885 |

**⚠️ n = 12 subset** of the 916-scene public suite (one scene = 8.3 pp; the raw JSON's own caveat is "wide
binomial CIs at n = 12"). NuRec reconstructions, not real-world; 480×854 (single-scene runs were
1080×1920). Both arms' collisions are entirely at-fault (`collision_any == collision_at_fault`).

**What DOES survive the confound.** (1) **base ≥ XL ordering** — both arms eat the same reconstruction-OOD,
so the ordering is readable even though the levels are not a clean model result: base scores **0.345 > XL
0.246**, passes **6/12 vs 5/12**, closer to GT (**1.64 vs 1.97 m**); scale bought no closed-loop advantage,
consistent with the open-loop tie at 2.4× fewer params (§4.2/§4.3). (2) **Flagship v1 CAN drive closed-loop
and passes the scene REF-C crashes (n = 1, directional):** on `01d503d4` (41-actor highway; all three REF-C
variants collide at-fault), flagship v1 (WM + `tactical_policy` head) drives **collision-free — PASS,
at-fault 0.0, score 0.699, dist-to-GT 4.25 m** (rollout `71f9740c`, `Flagship_v1_results-summary.json`;
⚠️ cite that rollout ONLY — the file's aggregate is contaminated by a stray REF-C-small rollout `17e55c6a`,
collision 1.0, on the same clip). This **corrects an earlier "v1 can't drive closed-loop" claim** — v1
drives from observations via its tactical policy (same reconstruction-OOD caveat applies).

> ⚠️ **`RETRACTION_LOG.md` 07-22:** **C5** — the n=1 *"REF-C collides at-fault"* over-read the worst-case
> scene `01d503d4`. **C6** — the n=12 *"REF-C fails ~half closed-loop"* is **reconstruction-OOD confounded**
> (open-loop-on-reconstructions control 3.21×): run the open-loop-vs-known control **before** attributing a
> closed-loop failure to the model.

---

### 4.5 REF-C **v3** — `refcv3-b1-v72-30k` — ✅ **COMPLETE at 40,284** · ✅ **FINAL step-40,284 EVALUATED 2026-09-04 (four families, T1-stamped/UNRULED, OPEN LOOP)** · ✅ **PUBLISHED to HF** · ⛔ **a trivial hold-action control STILL BEATS it**

**The goal-mediated strategic/tactical/operative hierarchy on the supervised anchor arm.** Code
`stack/tanitad/refs/refc_v3.py`, trainer `stack/scripts/refc_v3_train.py`. Design + pre-registration:
`TanitAD Research Lab/Architecture & Inference/Research/2026-08-18-refc-v3-design/`
(`REFC_V3_DESIGN.md` = edge list E1..E12, `PREREG_REFC_V3.md` = the experiment).

| Field | Value |
|---|---|
| **What it is** | a supervised **ONE-SHOT** anchor-trajectory model: **128 anchors × 8 slots**, the whole 6 s path from **one forward pass**. **No action input, no rollout, no per-step decode** — MEASURED, `refc_v3.py:480` (the signature has no action argument), `:196`/`:197`/`:106`, and the checkpoint's own `core.decoder.anchors` buffer of shape `(128, 8, 2)` |
| **Inference inputs** | vision (3 frames → 9 ch, **256×640 cylindrical**) · the **v7.2 nav command** · **one** measured ego scalar `v0` = speed at the last OBSERVED frame (`refc_v3_train.py:445`). **No future ego, no GT future.** `lan` is a TRAIN-ONLY label (E12); no ego reaches any goal head (E11) |
| **`ego_dropout`** | **0.5, TRAINING ONLY** — `refc.py:2033` guards on `self.training` (default at `refc.py:429`). At inference `v0` is always present |
| **Role** | **REFERENCE ARM**, not the flagship |
| **Params** | **107,032,901** — MEASURED twice and in exact agreement: `config.json` `param_breakdown.total`, and `ckpt_30000.pt`'s state_dict (544 tensors / 107,082,365 elements − 201 buffer tensors / 49,464 elements). ⚠️ **107,082,365 is the all-tensor count; quote 107,032,901** |
| | breakdown: core 104,879,522 · phi_tac 1,757,440 · tac_latent_proj 262,656 · gstr_cond 66,816 · nav_inject 50,176 · tac_heads 14,364 · scorer 1,156 · str_goal_head 771 |
| **Horizons** | `(5,10,15,20,30,40,50,60)` @ 10 Hz = **0.5…6.0 s** (`refc_v3.py:106`) · goal taus `(20,40,60)` = **2/4/6 s** |
| **Corpus** | ⛔ **B1 `physicalai-b1-w120-256x640cyl` — NOT the `physicalai-train-e438721ae894` parity set.** 4,572 train clips / 141 eval clips; labels `s2_labels_v7.2_train.jsonl.gz` md5 `0ff902130ce76886b8a925eceed9e3a5`, eval md5 `aa12c948f062181c3297265b51526ec5`. `config.json` records `require_parity false`, `v2_parity.parity false`, `checked false`, `corpus_key null`, and the trainer prints its own NON-PARITY warning on line 2 of `train.log` |
| **Args** | `--arm hier --size base --image-hw 256 640 --steps 40284 --batch 20 --workers 6 --lr 1e-4 --warmup 2000 --seed 0 --nav-from-v7 --u8-batches --v2-lru 24` |
| **Nav source** | ⚠️ **ORACLE** — `config.json` `nav_cmd_derivation` = *"v7.2 nav_command token (oracle, provenance ego-future; allow_oracle_nav=True)"*. On PhysicalAI-derived data the only route supplier is the ego's own future path, so a supplied nav command is **optimistic by construction** |
| **Goal provenance** | `contains_situation_classifier_output: false`, `situation_classifier_in_graph: false`, `supplied_or_predicted: "predicted"`, goal inference inputs = `pooled` conv features only. Shared **encoder** declared; attributability rests on the zero-init gates (an argument, not a measurement) |
| **Split** | ⭐ **LEAK-GUARDED.** `/root/data/train` and `/root/data/eval` are symlink views of ONE built B1 epcache, split by v7.2 `clip_id` by `stack/scripts/refcv3_make_split.py`, which **refuses to run if the label sets intersect**. It exists because of a MEASURED leak (2026-09-02): v7.2 ships 4,572 train / **147** eval, and raw B1 is **4,713 = 4,572 + 141 of those eval clips** (the other 6 are val40 clips the parity gate drops) — so training on all of B1 and evaluating on the v7.2 eval split would have trained on 141 of the 147 eval clips. The run's own **4,572 + 141 = 4,713** is the independent check that the split happened. |
| **Location** | `tanitad-refcv3` (= `tanitad-a40`) `:/workspace/experiments/refcv3-b1-v72-30k/` — `ckpt.pt` (model+opt+step), milestones `ckpt_{5000,15000,20000,30000}.pt` (`MILESTONES` at `refc_v3_train.py:103`; **40,284 is NOT a milestone**, so the trainer's final artifact is `ckpt.pt`). The eval stream made two immutable step-stamped copies: `ckpt_40284_FINAL.pt` (= `ckpt.pt`, model+opt+step) and `ckpt_step40284_frozen.pt` (model+step only). ⭐ **No longer single-copy — all three are now on HF** |
| **Run completion** | ✅ **step 40,284**, verified two ways: `summary.json` = `{"done": true, "final_step": 40284, "target": 40284}`, and `torch.load(ckpt)["step"]` = **40284** (MEASURED on the dev box after transfer) |
| **`ckpt_30000.pt`** | 428,519,790 B, md5 **`00da81c6efcd91e7b618a1fbddb3b78f`** (MEASURED on the pod and again after transfer to the dev box — both agree) |
| **`ckpt_40284_FINAL.pt`** ⭐ | the FINAL checkpoint, `{model, opt, step}`, **1,284,991,701 B**, md5 **`fc304b62686ddb9e685d14bdab482404`** (MEASURED on the pod and again after transfer — both agree). `step` field reads **40284** |
| **`ckpt_40284.pt`** (HF name; `ckpt_step40284_frozen.pt` on the pod) | model-only view, `{model, step}`, **428,518,255 B**, md5 **`b1ed7075ff730d0993d2eaa3c86f6b56`**. ⭐ Its `model` dict is **BITWISE IDENTICAL** to `ckpt_40284_FINAL.pt`'s — MEASURED, 544/544 tensors compare equal, same sha256 `158fef8f25edbc49dff542e68b75e900ae1e0508ad462e94d5176d1becb17a4e` |
| **HF** | ✅ **`Sayood/tanitad-refc-v3`** — public + **gated `manual`**, created 2026-09-03, **final weights + final eval published 2026-09-04**. Naming follows the family convention `tanitad-<arm>-<variant>` (cf. `tanitad-refc-base`, `tanitad-refc-xl`). In-repo card copy: `Project Steering/HF_CARD_tanitad-refc-v3.md` (kept byte-identical to the published `README.md`, checked by `stack/scripts/publish_refcv3_hf.py`). ⛔ **No file in the HF repo is named bare `ckpt.pt`** — every checkpoint is step-stamped so 30,000 and 40,284 cannot be confused |

#### Results — MEASURED 2026-09-04 on the FINAL `ckpt_40284.pt` [TIER T1 stamped, **ruling UNRULED**; ⛔ OPEN LOOP on every arm]

⛔ **Scope.** Raw: `taniteval/results/refcv3-40284-openloop.json` (md5
`5cfe3258c18871218bd85d691904eb20`) and `taniteval/results/refcv3-40284-openloop.ARM.json` (md5
`0de8e8a4ece162332bc3a387fd5d679c`), both published under `eval/` on HF. Step **40,284**, verified
by the checkpoint's own `step` field AND by `summary.json`. Instruments
`taniteval/tools/openloop_suite.py` over `taniteval/tools/refcv3_arm.py`'s dump;
**n = 4,823 windows / 141 episodes** of the v7.2 EVAL split (labels md5
`aa12c948f062181c3297265b51526ec5`); grid `2s`, dt 0.5 s, 4 horizon steps;
**episode-cluster bootstrap B = 2,000, seed 0, paired for every delta**.
**Criteria checker (registry 2.5.0): 0 violations / 0 work items.**
⛔ **NON-PARITY** (`v2_parity.parity false`, `checked false`, `corpus_key null`) — not cross-arm
comparable with refc-base/refc-xl; only the margin over the shared `ha0` floor is admissible.

| arm | what it is | ADE (m) | FDE (m) |
|---|---|---|---|
| ⭐ `ha` | hold-action: the (a, steer) closing at t0, held | **0.2996** [0.2755, 0.3278] | 0.6588 [0.6044, 0.7192] |
| `oracle_sel` (T0) | GT-nearest anchor's refinement — a ceiling | 0.3668 [0.3437, 0.3914] | 0.7770 [0.7261, 0.8297] |
| **`os`** | **the model**, own `sel_score_v3` choice, oracle nav | **0.4419** [0.4098, 0.4743] | 0.9288 [0.8611, 0.9947] |
| `os_navshuf` | nav permuted | 0.4563 [0.4240, 0.4884] | 0.9582 [0.8887, 1.0246] |
| **`os_navzero`** | **nav withheld — the deployment condition** | **0.4659** [0.4310, 0.5010] | 0.9655 [0.8935, 1.0362] |
| `ha0` | constant velocity at measured v0 — the trivial floor | 0.6723 [0.6007, 0.7469] | 1.4029 [1.2484, 1.5646] |

**Paired margins** (the only admissible cross-model comparison is the `ha0` row):

| contrast | ADE Δ | CI95 | verdict |
|---|---|---|---|
| `os` − `ha0` | **−0.2304** | [−0.2881, −0.1781] | ✅ WON |
| `os_navzero` − `ha0` (deployment) | −0.2064 | [−0.2673, −0.1479] | ✅ WON |
| ⛔ **`os` − `ha`** | **+0.1423** | [+0.1187, +0.1658] | ⛔ **LOST — the trivial control won** |
| `ha` − `ha0` | −0.3727 | [−0.4346, −0.3161] | ✅ |
| `os` − `os_navzero` (oracle nav's worth) | −0.0239 | [−0.0428, −0.0089] | ✅ |
| `os` − `os_navshuf` | −0.0144 | [−0.0220, −0.0069] | ✅ |
| `oracle_sel` − `os` (selection headroom, **T0−T1**) | −0.0751 | [−0.0884, −0.0618] | ✅ |

> ⛔⛔ **THE HEADLINE IS UNCHANGED BY TRAINING TO THE END: A TRIVIAL HOLD-ACTION CONTROL BEATS THE
> MODEL.** `ha` 0.2996 vs `os` 0.4419, paired **+0.1423 [+0.1187, +0.1658], separated**. The final
> 10,284 steps closed **21 %** of the step-30,000 deficit (+0.1803 [+0.1563, +0.2047] → +0.1423).
> Any claim that refcv3 "works" must survive this row.
>
> ⭐⭐ **AND THE DEFICIT IS NOT IN SELECTION AND NOT IN ROUTING — IT IS IN THE ANCHOR FAN.**
> A perfect anchor chooser over this model's own fan buys **0.0751 m** (`oracle_sel` − `os`) and the
> oracle nav is worth **0.0239 m** (`os` − `os_navzero`). **0.0751 + 0.0239 = 0.099 m, still short
> of the 0.1423 m by which `ha` wins** ⇒ **a perfect selector WITH its oracle route would still not
> reach hold-action.** This is the single most decision-relevant line in the row: the next
> experiment belongs on the **trajectories on offer**, not on the scorer or the nav conditioning.
>
> ⚠️ The oracle nav — the input that will not exist at deployment — is worth **2.39 cm** of ADE.

**The four families** (never pooled; each with its `n`):

| family | headline | verdict vs `ha0` | n |
|---|---|---|---|
| **ADE** | see the tables above | ✅ **WON** 2/2 | 4,823 win / 141 eps |
| **LONGITUDINAL** | speed MAE **0.4516** [0.4197, 0.4828] m/s, bias +0.0327 · along MAE 0.4030 [0.3722, 0.4332] m · **accel MAE 0.6806** [0.6464, 0.7156] m/s² · target-speed within 0.5/1.0/2.0 m/s = 0.7135/0.8784/0.9713 · ego-progress ratio 1.0031 [0.9886, 1.0144] | ⛔ **LOST** 2/3 won, **accel +0.2020 [+0.1713, +0.2342] LOST** | 4,823 win / 19,292 steps |
| *distance-keeping* | headway **28.06 m** [24.02, 32.32] · time-gap 3.97 s [3.21, 4.86] · min TTC 24.99 s [23.56, 26.32] ⚠️ **788/1,252 censored at the 30 s cap; n_closing = 464** — never quote the TTC mean alone | — | 1,252 win / 67 eps |
| **LATERAL** | heading MAE **1.3109°** [0.8087, 2.2671] · yaw-rate MAE 1.7940 [1.5761, 2.0309] °/s · curvature MAE 0.008815 [0.0063, 0.0121] m⁻¹ · cross-track MAE 0.1084 [0.0958, 0.1222] m, final 0.2337 m | ✅ **WON 3/3 since 2026-09-26** — on the MASKED cell yaw-rate is **−0.0100 [−0.0168, −0.0037] rad/s, WON** (n 4,524; `RETR-2026-09-26-YAWMASK`). Before that it read ⛔ LOST 2/3 won, yaw-rate +0.1700 [+0.1006, +0.2534] rad/s LOST on the unmasked cell (see the scope warning below) | 18,115 heading / 13,538 curv+yaw steps |
| **TACTICAL** | lateral acc **0.9540** [0.9396, 0.9664], κ **0.8113** [0.7541, 0.8578] · ⛔ longitudinal acc 0.7477, κ 0.3078: **brake_stop recall 0.3835**, accelerate recall **0.3439** | ⚠️ **MIXED** — lat +0.0881 [+0.0580, +0.1233] WON, lon −0.0100 [−0.0356, +0.0162] TIED | 4,823 |
| **STRATEGIC** | ⛔ **UNAVAILABLE, `n = 0`**: *"strategic decisions not present in the scored pass (missing `['route_pred', 'route_gt']`). A world-model FIDELITY pass does not traverse the hierarchy… Producing this family needs a hierarchy-traversing eval, which is a WORK ITEM."* `how_to_populate`: *"supply `optionset` (map-derived option sets from `stack/experiments/nurec-gsplat/strategic_gt.py`, consumed by `taniteval.strategic_optionset`). A route label read off the ego's own future yaw is NOT a substitute: it cannot tell whether the map admitted a choice."* **A WORK ITEM, not a pass.** | — | **0** |

⇒ block reports **`_complete: false`**, `_families_unavailable: ['strategic']`, `_rule_satisfied: true`
(the latter records only that the missing family was declared properly — it is not a pass),
`gaps.n_gaps: 0`.

⛔⛔ **THE YAW-RATE ROW CARRIES A SCOPE TRAP AND MUST NEVER BE QUOTED BARE.** The two yaw-rate
numbers in this row are over **different populations and disagree in SIGN**, and both are MEASURED:
the **level** (`os` 1.7940 °/s vs `ha0` **2.3714** °/s — `os` is *better*) is over the **13,538 steps
that pass the 0.25 m minimum-arc filter**, while the **paired delta** (+0.1700 rad/s ≈ 9.7 °/s —
`os` is *worse*) is over **all 4,823 windows, unfiltered**. The family verdict uses the paired,
unfiltered figure because that is what the criteria registry keys on. **HYPOTHESIS (not measured):**
the flip is carried by near-stationary steps where yaw rate = dθ/dt is unstable. ⭐ **RESOLVED 2026-09-26 — the HYPOTHESIS is now MEASURED** (`RETR-2026-09-26-YAWMASK`): the paired cell scored step pairs with no tangent. Masked exactly as heading (`pred.pair_valid & gt.pair_valid`), `os − ha0` = **−0.0100 [−0.0168, −0.0037]** (n 4,524), so refcv3 WINS yaw-rate against `ha0` and the LATERAL family goes LOST (2/3) → **WON (3/3)**; `os − ha` = +0.0064 [+0.0023, +0.0107] (n 4,535; the floor still wins there). The level and the paired delta now agree in sign. Evidence: `TanitAD Research Lab/Benchmarks & Evals/Research/2026-09-26-yaw-rate-mask/raw/claims/refcv3_40284_arm.result.json`. Note also that
yaw-rate is the **one lateral metric the instrument does NOT mark dt-invariant**
(`dt_invariant: ['heading_mae_deg', 'curvature_*', 'cross_*']`). *Same family as the `df` / Thor
`free` / cgroup `usage_in_bytes` traps: a true measurement quoted outside its scope.*

⭐ **ONE VERDICT FLIPPED between 30,000 and 40,284: the longitudinal claim is now admissible.** At
30,000, `os` − `ha0` speed MAE was +0.0112 [−0.0169, +0.0395], **not separated**, and the instrument
stamped `_longitudinal_claim_admissible: false`. At 40,284 it is **−0.0364 [−0.0636, −0.0079],
separated**, the anti-echo block reads **BEATS_HOLDV0** (arm 0.4516 vs hold-v0 0.4880), and the flag
is **`true`**. ⚠️ **The deployment row does NOT inherit it**: `os_navzero` − `ha0` speed MAE is
**−0.0134 [−0.0437, +0.0179], TIED**; and acceleration is worse than constant velocity either way.

**The route head — reported AS A PROBE, ⛔ NOT as the STRATEGIC family** (substituting it is
RETRACTION_LOG #16; the JSON itself stamps `_strategic_source: "refcv3 route head (sidecar)"`):
accuracy **0.7667 [0.7097, 0.8224]** vs a no-information rate of 0.6742, κ 0.4604, n = 3,622 win /
128 eps (1,201 windows excluded, no route label). ⛔ It reads **0.7667 identically under true,
shuffled AND zero nav**, and paired `true − shuffled` is **exactly +0.0000 [0.0000, 0.0000]** — the
head is **nav-insensitive by construction**, so "it is not a nav echo" is **vacuous** (it cannot echo
what it never reads) and the shuffle/zero controls have **no power** on it.

**Degeneracy / echo guards — why the numbers are readable:** selection profile **50 of 128** anchors
used, modal anchor 57 at **14.82 %**, entropy 2.8425/4.8520 nats (**ratio 0.5858**), agrees with the
oracle on **56.52 %** → **`degenerate: false`** · `os` `trivial_frac` **0.0000** (only `ha0` is
trivial, by construction) · ⭐ **`const0` constant-only control reads its KNOWN values exactly** —
paired against itself `delta 0.0 [0.0, 0.0]` (bit-exact), analytic ADE **14.248286** vs expected
14.248286 (|Δ| 1.07e-07) and speed MAE **11.395674** vs expected 11.395674 (|Δ| 0.0); *if this fails,
the harness is wrong, not the model* · anti-echo: **BEATS_HOLDV0**, copy-detector **CLEAN** (echo
index 0.0193 vs GT 0.1719) · `goal_gate` **0.17444** on `score_absmean` **4.0686** (report both —
the gate alone cannot distinguish "not yet open" from "never opens") · `law_diagnostic` **REFUSED**
and `goal_setting.anchor_selection` **UNAVAILABLE** (no fan+selector surface in a one-path dump) —
both work items, not passes.

#### What changed from step 30,000 to step 40,284 (same instrument, same 4,823 windows)

| | step 30,000 | **step 40,284** | |
|---|---|---|---|
| `os` ADE | 0.4798 | **0.4419** | improved |
| **`os` − `ha`** | **+0.1803** | **+0.1423** | ⛔ still LOST; 21 % closed |
| `os` − `ha0` | −0.1924 | **−0.2304** | improved |
| `os_navzero` − `ha0` | −0.1689 | **−0.2064** | improved |
| `_longitudinal_claim_admissible` | **false** | **true** | ⭐ the one verdict that flipped |
| lateral decision κ | 0.7753 | **0.8113** | improved |
| brake_stop recall | 0.3106 | **0.3835** | improved; still misses 62 % |
| accelerate | 1,014 predicted vs 538 true (over) | **456 predicted vs 538 true** (under) | over-prediction gone |
| STRATEGIC | UNAVAILABLE, n = 0 | **UNAVAILABLE, n = 0** | unchanged — a work item |
| selection entropy ratio | 0.5782 | **0.5858** | unchanged in kind |

⚠️ **One seed, no replicate** — none of these movements is separated from seed variance, and the
two-point sequence is not a learning curve. ⛔ Do not fit an exponent to it.

#### In-training monitor — a T0 loss-surface diagnostic, **never a result**

| row | step 30,000 | **step 40,284 (final)** |
|---|---|---|
| `eval_loss` | 7.94893 | **7.94446** |
| `eval_traj` | 0.93026 | **0.92696** |
| `eval_anchor_acc` | 0.56875 | **0.62500** |
| `eval_slot_valid_frac` | 0.91953 | **0.91953** |
| `eval_goal2s_err_m` | 1.91019 | **1.97867** ⚠️ *worse* |
| `eval_goal_gate` | 0.15595 | **0.17444** |
| `eval_goal_score_absmean` | — | **4.07210** |

MEASURED, `metrics.jsonl`, 8 batches / 160 windows. The trainer's own source says this block *"is NOT
the four-metric-family result and must never be quoted as one"*. Note the rows do not all move
together — `eval_goal2s_err_m` **regressed** while the loss fell.

#### ⚠️ Three caveats that travel with this row

1. **The run is a RESUMED COMPOSITE and its recipe changed mid-run.** `supervisor.log` records relaunches
   at steps 2,000 / 4,500 / 6,000 / 10,500 / 17,000 / 17,500 / 18,500; **`--nav-from-v7` was added at step
   17,000** (supervisor v2) and **`--u8-batches` at step 18,500** (supervisor v3, after repeated cgroup OOM
   kills at eval boundaries). Steps 0–17,000 did **not** take the nav command from the v7.2 token. Resume is
   a strict `load_state_dict` (`refc_v3_train.py:1093`). **Do not describe this as a single-recipe run.**
   ⭐ **But the final segment IS clean:** `supervisor.log` records **no relaunch after step 18,500**, so
   the last **21,784 steps ran uninterrupted under one recipe** to step 40,284 (MEASURED, `supervisor.log`).
2. **Six buffer values may carry a held-out-label EMA.** `compute_losses_v3` called
   `core.update_tactical_prior()` unconditionally, so the in-training eval's held-out label marginals EMA'd
   into `core.lat_log_prior` / `core.lon_log_prior` (3 + 3 values, which shape the manoeuvre decode through
   `logit_adjust`). The `if model.training:` guard (`refc_v3_train.py:501`) is **confirmed live in the
   running trainer** (read in the repo AND on the pod), but it landed 2026-09-02 — after this run's early
   segments — and buffers carry across resumes. 6 of 107,032,901 values.
3. **The 6 s band's statistics are NOT inherited from the 2 s band.** v1/v2 REF-C planned to 2.0 s over
   4 slots. The 2 s-band reachability figures (72.08 % clipped / 3.58×) must not be quoted here;
   `slot_valid_frac ≈ 0.92` at step 30,000 **and unchanged at 40,284** means ~8 % of far slots are
   masked on a given batch — training to the end did not improve far-slot coverage.

---

### 4.6 REF-C **v4b** — `refcv4b-b1-v72-40k` — ✅ **COMPLETE at 40,284** (44.6 h; `summary.json` `done: true`) · ✅ **FINAL step-40,284 EVALUATED 2026-09-06 (four families, T1-stamped/UNRULED, OPEN LOOP, 4,823 windows / 141 episodes)** · ⭐ **BEATS refcv3 by −0.1444 m ADE, separated** · ⛔ **but only TIES the trivial controls, and LOSES to the echo control once the ORACLE nav is withheld**

**refcv3's goal-mediated hierarchy (`stack/tanitad/refs/refc_v3.py`, trainer `stack/scripts/refc_v3_train.py`)
with FIVE levers moved at once against refcv3 — attribution forfeited BY DESIGN (PI decision, recorded in the
supervisor header): this arm answers "does the stack work", not "which lever".** Registered 2026-09-05 from the
run's own `config.json` (dev-box copy `C:\Users\Admin\refcv4b_viz\config.json`, md5 `58ad809aaf241729c1695bec2ab30d8e`;
INHERITED from the launch stream that it is md5-identical to the pod's), the launch supervisor
`…/2026-09-04-refcv4b-vocabulary/sup_refcv4b_v3.sh`, `PREREG_REFC_V4.md` §A17 and
`Project Steering/Decisions/2026-09-04-refcv4b-decisions.md`.

| Field | Value |
|---|---|
| **Lineage** | `refcv4-b1-v72-40k` (128 FIXED ego-frame paths, launched 2026-09-04 07:10 UTC) → ⛔ **ABORTED at step 6,400** (`pod:…/refcv4-b1-v72-40k.ABORTED-step6400`) because its raw vocabulary's ceiling sat ABOVE hold-action (`D-REFCV4-GATE1`: OIV 0.3773 vs `ha` 0.2996, +0.0777 [+0.0528, +0.1044] separated). A first `refcv4b` with a **flat-curvature** 13 × 9 family (`PREREG_REFC_V4.md` §A10) ran to **step 200 and was STOPPED** when the Kamm check found **104/117 anchors over μ = 0.7 at 3.96 g** at 27 m/s (`…/refcv4b-b1-v72-40k.SUPERSEDED-flatkappa-step200`); the run in this row is the **speed-clamped `alat`** family (§A17), launched **2026-09-04 11:40:23 UTC** |
| **The five levers vs refcv3** | (1) **v0-CONDITIONED, SPEED-CLAMPED anchor vocabulary** — 117 constant-`(a_lon, a_lat)` controls, curvature DERIVED per window as `clamp(a_lat / max(v0, 4.0)², ±0.12)` in `refc.py::roll_bank` (`--anchors … --n-anchors 117 --anchor-v0-conditioned --anchor-control-units alat`); (2) `--sel-accel-max 2.0` — the S2 reach band re-derived for the 6 s horizon (±12 m/s; `D-REFCV4-CLAMP1`); (3) `--goal-str` — the strategic goal head is SUPERVISED (refcv3's was supervised in **0 of 614** logged rows); (4) `--ego-state-inject --ego-dropout 0.5` — the registered E11'/X15 lever (five measured t0 channels `v0, a_long, yaw_rate, curvature, keep`; `echo_base false`, `tactical_speed_input false`); (5) **Defect A resolved, option (a)** — `derive_man5_logprobs` is fed the core's own 3-wide kin3 heads, no longer the 8-wide v7 heads (`D-REFCV4-DEFECTA1`), so the H19 anchor prior is live and correctly fed while the **v7 8-wide tactical vocabulary reaches the decoder only through E7/E9** (`…/2026-09-04-refcv4b-seam-state/SEAM_STATE.md`). ⛔ **NO `--echo-base`, NO `--graft-lan`** (E12) |
| **Role** | **REFERENCE ARM**, not the flagship. `size base`, `rig_rung false`, `ablate_frames false` |
| **Params** | **107,058,488** (`config.json` `param_breakdown.total`; not yet re-counted from a checkpoint) — core 104,879,584 · phi_tac 1,757,440 · tac_latent_proj 262,656 · gstr_cond 66,816 · nav_inject 50,176 · **ego_inject 25,536** · tac_heads 14,364 · scorer 1,145 · str_goal_head 771. (+25,587 vs refcv3's 107,032,901: the ego-injection MLP and 11 scorer/core parameters) |
| **Horizons** | `(5,10,15,20,30,40,50,60)` @ 10 Hz = 0.5…6.0 s · goal taus `(20,40,60)` · `selection.horizon_s 6.0`, `band_ms 12.0`, `admission_sigma_m 0.8` — same as refcv3 |
| **Corpus** | ⛔ **B1, NON-PARITY, same as refcv3**: `/root/data/train` 4,572 clips + `/root/data/eval` 141 (`v2_parity.parity false`, `checked false`, `corpus_key null`, `require_parity false`); labels `s2_labels_v7.2_train.jsonl.gz` md5 `0ff902130ce76886b8a925eceed9e3a5`, eval md5 `aa12c948f062181c3297265b51526ec5`, `tac_vocab_version v7.0`, `image_hw 256×640` |
| **Args (`config.json['argv']`)** | `--arm hier --size base --v2-cache /root/data/train --v7-labels …/s2_labels_v7.2_train.jsonl.gz --eval-cache /root/data/eval --eval-labels …/s2_labels_v7.2_eval.jsonl.gz --eval-every 500 --eval-batches 8 --image-hw 256 640 --steps 40284 --batch 20 --workers 6 --prefetch-factor 1 --v2-lru 24 --lr 1e-4 --warmup 2000 --seed 0 --log-every 50 --save-every 500 --nav-from-v7 --u8-batches --anchors /workspace/experiments/refcv4b-b1-v72-40k/anchors.pt --n-anchors 117 --anchor-v0-conditioned --anchor-control-units alat --sel-accel-max 2.0 --goal-str --ego-state-inject --ego-dropout 0.5 --out /workspace/experiments/refcv4b-b1-v72-40k` |
| **Nav source** | ⚠️ **ORACLE from step 0** (`--nav-from-v7`; `nav_cmd_derivation` = *"v7.2 nav_command token (oracle, provenance ego-future; allow_oracle_nav=True)"*) — unlike refcv3, which switched at step 16,500/17,000. Train `follow 2897 / left 811 / right 864`, eval `90 / 13 / 38`, `missing 0` in both. The nav-shuffle AND nav-zero controls remain mandatory for every nav-conditioned number (`D-REFCV3-NAVZERO`) |
| **Goal provenance** | `contains_situation_classifier_output false`, `situation_classifier_in_graph false`, `supplied_or_predicted "predicted"`; goal inference inputs = `pooled` conv features **+ the measured t0 ego state** (E11'); `refused_edges` names `lan → inference`, `situation classifier output → any goal node`, `future_poses/future_actions → any goal node`. Shared **encoder** declared; attributability rests on the zero-init gates (an argument, not a measurement) |
| **Anchor vocabulary (BY CONTENT)** | `anchors.pt` file sha256 **`e86cf507d55a4585435025fe52f33817d08dab879e1f65ff6a1fc9b0eb81e8fb`** (10,597 B); `anchors` [117, 8, 2] sha256 `51f930dc…a66df`, `controls` [117, 2] sha256 `b072f4c0…089664`; `control_units alat` — **column 1 is LATERAL ACCELERATION in m/s², NOT curvature**; a_lon grid RE-CENTRED to `−4.0 … +2.9167` with **0.0 at index 7** (control index 67 of 117), a_lat `±3.0` in 9 steps (0.31 g comfort bound, chosen on physics — the {3, 4, 6} sweep clears the gate at every value); `straight_ahead_control_present true`; `ref_speed_ms 10.0`, `alat_v_floor 4.0`, `kappa_cap 0.12`. Builder `…/2026-09-04-refcv4b-vocabulary/scripts/emit_anchors_alat.py`; full build record `anchors.build.json` + units record `anchors.units.json` beside the dev-box copy (`C:\Users\Admin\navcomp\ckpt\`) |
| ⭐ **Vocabulary gate — ⛔ MODEL-FREE** | Held-out **oracle-in-vocabulary ADE 0–2 s = 0.1987 m (ALONG 0.1432 / LAT 0.1037)**, n = **4,823 windows / 141 episodes** (the banked refcv3-40284 open-loop dump surface), paired vs `ha` = 0.2996 → **−0.1009 [−0.1213, −0.0813], BEATS ha separated** (paired episode-cluster bootstrap, n_boot 2000, seed 0, cluster = episode). **MEASURED 2026-09-04**, `…/2026-09-04-refcv4b-vocabulary/raw/refc_anchors_6s_v0cond_alat_117.pt.json` (`gate` block) = `anchors.build.json['gate']`. ⛔ **Stamped MODEL-FREE per `Project Steering/GATE_SPEC_MODEL_FREE_VS_INCLUSIVE.md`: a min over RAW anchors with no forward pass — a CEILING on the anchor PRIOR (`refc.py::_decode` adds an unclamped offset), NEVER a driving result, and NEVER comparable to a decoded arm's `os`/`oracle_sel`/`ha`-relative achievement.** Applying `ha` as an abort bar to the raw quantity is exactly the scope error that nearly killed refcv4 (`D-REFCV4-GATE1`). For scale only: refcv3's raw vocabulary read 1.0838 on the same surface, refcv4's 0.3773 |
| **Flyability (MODEL-FREE)** | `D-REFCV4B-FLYLOW1` (MEASURED 2026-09-04, `stack/tanitad/instruments/flyability.py`, 14 tests): the friction load is worst at **LOW** speed — peak **5.51 g at v0 = 4 m/s** (the 0.12 κ cap binds at 4 m/s and the anchor then accelerates to 21 m/s carrying that curvature; **the cap bounds curvature, not load**); **32/117** anchors break μ = 0.7 somewhere in range; **~16.27 %** of the fan is undrivable at the window's own v0 (median 15.38 %, max 29.06 %) — and half the corpus sits below 10 m/s (v0 < 4 m/s: 15.43 %; < 10: 49.26 %; median 10.090). **But the supervision target is barely affected: the oracle-best anchor exceeds μ = 0.7 on 15 of 4,823 windows (0.31 %)**, μ = 1.0 on 3 (0.06 %), never 1.5 g; median selected load 0.059 g, p95 0.292 g ⇒ **candidate-pool waste, NOT a supervision defect, NOT a restart reason** (Decisions D3: clamp κ against the REALISED speed in the NEXT build). ⚠️ The `anchors.build.json['kamm']` figures are slot-finite-difference and under-report peak load ×1.21–1.85 (`D-REFCV4B-KAMMINSTR1`) — quote the per-step instrument |
| **Turn coverage (MODEL-FREE)** | `D-REFCV4B-TURNCOV1`: the flagged 8.85 % "no >30° candidate" is an END-BEARING artifact; by TERMINAL HEADING it is **0.00 %**, and GT 6 s heading demand exceeds the best candidate on **0 of 4,823** windows — no action. Retire end-bearing from turn gates (Decisions D4) |
| **Pace** | **3.844 s/step** marginal median (n = 14, LIVE) against refcv3 segment 8's **3.942** (n = 392, same trainer/pod/cache/batch/workers/LRU) — the "pace regression" against the aborted refcv4's 1.964 s/step is **REFUTED** (Decisions D1, `…/Tools & DevEnv/Research/2026-09-04-refcv4b-pace-regression/`); ETA **~44.5 h** from launch ⇒ ~2026-09-06 08:00 UTC (ESTIMATED). ⚠️ This trainer logs no `step_s`; `elapsed_s` is CUMULATIVE — never divide it by 50 |
| **Location** | `tanitad-refcv3` (= `tanitad-a40`) `:/workspace/experiments/refcv4b-b1-v72-40k/` — `config.json`, `metrics.jsonl`, `train.log`, `ckpt.pt` (+ `--save-every 500`); supervisor `pod:/workspace/sup_refcv4b_v3.sh` (lock `/workspace/.sup_refcv4b_v3.lock`, `200>&-` on the trainer AND both `sleep`s; done-marker DERIVED from `metrics.jsonl` reaching 40,284; embedded launch line — edit the file only with the supervisor stopped). Dev-box copies: `config.json` + `anchors.pt` (+ sidecars) + `ckpt_step9500.pt` (1,285,301,425 B, pulled 2026-09-05 ~00:20 Berlin ⇒ the run had passed step 9,500 by then) at `C:\Users\Admin\navcomp\ckpt\`. ⛔ **Never eval on this pod while it trains; never modify the run dir except to add a sidecar; never ship a trainer file to the pod mid-run** |
| **Status** | ✅ **COMPLETE + EVALUATED.** GATE 0 PASS (`done: true`, `metrics.jsonl` max step 40,284 independently, supervisor 0 / trainer 0, rolling→immutable md5-equal under a length guard); `ckpt_40284_FINAL.pt` md5 **`99b573e8277d94a5e3bfbf630cb4d751`**, own `step` field 40284. **LANDING READ — T1, 4,823 windows / 141 episodes, paired episode-cluster bootstrap (`taniteval/ci.py`), n_boot 2000, seed 0** (`…/2026-09-06-refcv4b-landing/LANDING_RESULT.md`, artifacts in its `raw/`): `os` **0.2975 m** [0.2706, 0.3295] · `ha` 0.2996 · **`ha0_ext` 0.2874** · `ha0` 0.6723 · `os_navshuf` 0.3013 · **`os_navzero` 0.3928** · `ego_zero` 1.1310 · `frames_blind` 1.0491. ⭐ **vs refcv3 @40,284 on the SAME windows: −0.1444 m [−0.1647, −0.1227], separated**, 4,823/4,823 windows differ — and the model-free arms return **bit-identical** across both runs (`ha` paired delta **0.0000000000, CI [0, 0], 0/4,823 differing**), so this is ONE surface. ⛔ **`os − ha` = −0.0021 [−0.0178, +0.0154] NOT separated** and **`os − ha0_ext` = +0.0101 [−0.0050, +0.0273] NOT separated** — refcv3's +0.1423 separated deficit is closed 7×, the bar is NOT crossed. ⛔ **`os_navzero − ha0_ext` = +0.1054 [+0.0874, +0.1241] separated WORSE — with its ROUTE INPUT REMOVED the arm falls below the echo control.** ⛔ **VOCABULARY CORRECTED 2026-09-06 (measurement untouched): per the binding PI ruling of 2026-09-04 (`VOCABULARY.md`) the v7.2 nav command is GROUND TRUTH and a FIRST-CLASS ROUTE INPUT — the signal a map router supplies at deployment — so `os` IS the deployment-relevant arm, `os_navzero` is a ROBUSTNESS ABLATION, and +0.1054 m is a ROBUSTNESS-ABLATION MARGIN, NOT a "deployment gap" and NOT an "oracle" effect. Admissible reading: refcv4b has NO ROUTE-FREE FALLBACK. ⚠️ Nuance for any comparison to published work: ours is derived from the ego's own future path, so it is noiseless and perfectly timed where a real router is coarser — a CLEAN deployment signal, not an absent one. ⚠️ And see `H-NAVPRED-1`: 95.7 % of what `os_navzero` removes is the E13 conditioning vector's PRESENCE, 4.3 % its CONTENT, so this is a PATHWAY margin.** **LONGITUDINAL** speed MAE 0.2909 m/s (refcv3 0.4516, −35.6 %), target-speed acc@0.5 0.8317, along MAE 0.2555 — but `os − ha` speed MAE **+0.0368 [+0.0197, +0.0557] separated WORSE**; distance-keeping OK n=1,225/67 eps, min headway 28.47 m, time-gap 4.12 s, min TTC 24.83 s ⚠️ **753/1,225 censored at TTC_CAP 30 s, n_closing 472**. **LATERAL** heading 1.2950°, yaw-rate 1.7309°/s, cross-track **0.0979 m (best of every arm)** — ⛔ but **curvature MAE 0.008097 1/m sits ABOVE the straight-line floor `ha0` 0.006802 and 2.2× the echo control's 0.003712: refcv4b tracks the road WORSE than a plan that never steers** (refcv3 0.008815, same sign). A SHAPE defect, not a positional one. **TACTICAL** LAT acc 0.9583 / κ **0.8289** with `turn_left` 0.813 (n 251) and `turn_right` 0.886 (n 396) — **beats every control** (`ha` κ 0.7374, `ha0` κ 0.0000 / recalls 0.000); LON acc 0.8258 / κ **0.5178** (refcv3 0.3078) with `brake_stop` 0.539 and `accelerate` 0.504 — ⛔ **still below `ha` κ 0.6071 / 0.697 / 0.649**. Goal FDE 0.6365 m, goal-bearing MAE 1.5475°. **STRATEGIC** route acc 0.7786 [0.7205, 0.8324], **κ 0.4852 [0.4057, 0.5671]**, n = 3,622 / 128 eps; **nav echo index 0.6405** ⚠️ *(CORRECTED 2026-09-06 — published 0.1621 was a TYPE ERROR: `route_pred` is a 3-wide `ROUTE_CLASSES` index, `nav_cmd` a 4-wide `NAV_COMMANDS` one, and `refb_labels._ROUTE_TO_NAV` = {0:1,1:0,2:2} is not the identity. RETRACTION_LOG.md 2026-09-06 + `…/2026-09-06-refcv4b-navpred/raw/ECHO_INDEX_CORRECTION.json`)*; ⭐ identical under `nav_true`/`nav_shuffled`/`nav_zero` (`paired_true_minus_shuffled` **0.0000, CI [0, 0]** — a STRUCTURAL identity, not a noisy null: the route head reads the observed window only), and on the **1,736-window changed subset** it follows the TRUE LABEL **0.7437** [0.6803, 0.8067] vs the SHUFFLED NAV **0.3370** ⚠️ *(CORRECTED 2026-09-06 from 0.2264, same type error; on the n = 1,311 subset where the two hypotheses really are exclusive: LABEL 0.7124 vs NAV 0.1739 — the verdict is SHARPER, not weaker)* ⇒ **genuine route prediction from vision, NOT an echo**. `nav_compliance` populated for the first time on a refcv3/v4 record (`plan` n=352/29 eps, `gstr` n=1,211/47 eps). **ATTRIBUTION** BASE (vision+ego) LAT κ 0.8289 / LON κ 0.5178 → `ego_zero` (vision only) **0.8015 (96.7 %) / 0.2473 (47.8 %)** → `frames_blind` (ego only) 0.1548 / 0.0592. ⛔ **The win is NOT vision-only** — `ego_zero` 1.1310 m confirms the preliminary's 1.1137 m at 28× the windows (paired −0.8335 [−0.9431, −0.7281] separated). ⚠️ **CORRECTION: the preliminary's vision-only longitudinal κ 0.0653 ("near chance") was a 20-clip artefact — on the full grid it is 0.2473, ~4× larger and comparable to refcv3's κ WITH ego.** VOID gate `frames_blind` PASSES (deliberate regression regresses; `ha`/`ha0` bit-identical) ⇒ panel ADMISSIBLE under `PREREG_REFC_V4` §7 OUTCOME IV. **CRITERIA** `tools/criteria_check.py` registry **v2.9.0**: tier **T1**, **0 violations, 2 work items** (per-arm `strat.decision`/`strat.route_goal`). ⚠️ Before this session the artifact read **UNKNOWN_SCOPE** — v2.7.0 added only the `arms.cl.*` markers, so **every refcv3/refcv4b eval was invisible to the census**; v2.9.0 adds `arms.os.*`. ⛔⛔ **INSTRUMENT DEFECT — `oracle_sel` (T0, 1.2154 m) and `anchor_acc`/`sel_agrees_oracle` (0.0993) are NOT VALID ON THIS ROW.** `refcv3_arm.py:1492` computes `a_star` against `model.core.decoder.anchors`, which `refc_v3_train.py:538-545` explicitly forbids for a **v0-conditioned** vocabulary (the trainer uses `out["anchor_bank"]`). refcv4b's argv carries **`--anchor-v0-conditioned`**; refcv3's does NOT (MEASURED, both `config.json`) — so refcv3's `oracle_sel` 0.3668 IS a valid ceiling and refcv4b's is not, and the apparent inversion is the INSTRUMENT, not the model. ⚠️ Scope: no ADE, no LONGITUDINAL/LATERAL row and no lateral/longitudinal decision reads `a_star` — the headline stands. ⚠️ **Single-seed arm: every margin above answers "would another draw of EPISODES say this?" only** (`H-ESTIM-SEED-1` OPEN). The INFERENCE-seed question is closed by construction — `refc.py:1599` sets the decoder's noise to `torch.zeros_like` when not training, so refcv4b is deterministic at inference. **Reel:** 15 clips / 2,571 frames / 4:17, selection by a pre-stated ego-only rule (top-8 `abs_turn_deg` ∪ top-8 `v_span`, reproduced exactly); `verify_mp4.py` 2,571 frames decoded clean, and the new `taniteval/tools/verify_reel_geometry.py` decoded-pixel probe reads **r ≥ 0.999445 vs a 3.9 %-stretched control at max r 0.6507 — PASS with the control PROVEN ABLE TO FAIL**. ⛔ Still: **do not quote `anchor_acc`, `goal_str` or any `metrics.jsonl` value as a result** (T0 loss-surface diagnostics, C1) |

#### ⚠️ Four caveats that travel with this row

1. **Attribution is forfeited by design.** Five levers vs refcv3 in one arm; a refcv4b-vs-refcv3 delta is a
   valid *arm* delta (same `/root/data/train`), never a lever attribution, and a LEVEL against `refc-base`
   is invalid (non-parity corpus).
2. **Its `config.json` predates the seam stamp.** `hierarchy`, `graft_maneuver`, `factored_maneuver`,
   `graft_prior_center`, `lan_enable`, `goal_str` are ABSENT from this run's record at every nesting level
   (MEASURED, `SEAM_STATE.md`); their live values are `True / True / True / True / True (via --goal-str) /
   True`, established from source (`refc.py:490-511`, `refc_v3.py:437`). The trainer stamps a `seams` block
   from 2026-09-05 on; this run's own file will not carry it unless a sidecar is added.
3. **The standalone `anchors.pt` carries NO units field** — read in isolation, column 1 of `controls`
   (m/s²) is indistinguishable from a curvature (1/m), and read as curvature the same bytes give **396 g at
   36 m/s with 104/117 anchors over μ = 0.7** against the true **0.31 g and 0/117**. The RUN record is
   complete (`argv` carries `--anchor-control-units alat`; `config.json['anchors']['control_units']`
   reads `alat`); the sidecar `anchors.units.json` exists beside the dev-box copy; new artifacts are
   self-describing and the loader refuses a units-less controls file without the explicit override
   (`tanitad/refs/anchor_meta.py`, 2026-09-05). ⛔ The live file is not modified.
4. **Under `ego_dropout 0.5` the withheld-row bank is rolled at a fixed 10 m/s** — its geometric ceiling
   on this corpus is **7.5941 m vs 1.1112 m** at the measured v0 (`D-REFCV4B-EGODROP1`, model-free);
   turn coverage there is intact. A measured property of the registered lever, not an abort reason; a
   speed-bucketed reference roll needs a pre-registration.

---

### 4.7 REF-C **v5** — `refcv5-ddim-b1-v72-40k` — 🛑 **STOPPED at step 5,950 / 40,284 (14.77 %) on 2026-09-06, PI directive** · ⛔ **NO RESULT EXISTS AND NONE EVER WILL** · SUPERSEDED by **§4.8 `refcv5-v2`**

⚠️ **STATUS CORRECTED 2026-09-10 — this header read "🟡 TRAINING" for four days after the run was killed.** The PI ordered a clean stop because the arm *"implements one lever, not the instructed design"*; the kill is recorded in `TanitAD Research Lab/Architecture & Inference/Research/2026-09-06-refcv5-stop/RESULT.md` (supervisor killed FIRST, no `summary.json` written, so nothing can read this as a completed 40,284-step run). The redesigned arm that DID run to 40,284 is **§4.8**. ⛔ Everything below this line describes the STOPPED launch and is kept for its argv, corpus and precondition record only.

### 4.7 REF-C **v5** — ⛔ **TWO RUNS LIVE IN THIS SECTION, READ 4.7.0 FIRST** · result from **`refcv5-v2-noagents-b1-v72-40k`** (arm label **`refcv5-v2`**), launch record from `refcv5-ddim-b1-v72-40k` — ✅ **COMPLETE at 40,284** · ✅ **EVALUATED 2026-09-09 at TWO INFERENCE SEEDS (four families, T1, 4,823 windows / 141 episodes)** · ⛔ **FAILED its pre-registered bar `BAR-REFCV5V2-1` — it does NOT beat the echo control `ha0_ext`; it is SEPARATED WORSE** · ⛔ **and LOSES to refcv4b on ADE by +0.0114 m, separated** · the **WP-4 diffusion-sampler** rung

#### 4.7.0 ⛔⛔ IDENTITY — THE EVALUATED CHECKPOINT IS **NOT** THE RUN THIS SECTION'S LAUNCH TABLE DESCRIBES

MEASURED 2026-09-11 by diffing the two `config.json['argv']` blocks. The section below carries **two different runs**, and conflating them is the `df` / cgroup / `step_s` scope error with the scope being a **run directory**:

| | **the LAUNCH record** (tables + caveats 2–5 below) | **the EVALUATED arm** (every number above) |
|---|---|---|
| `--out` | `/workspace/experiments/**refcv5-ddim-b1-v72-40k**` | `/workspace/experiments/**refcv5-v2-noagents-b1-v72-40k**` |
| extra flags vs the other | — | **`--sel-refined`**, **`--sel-score-emitted`**, **`--tac-goal-tok-head`** |
| appears in this registry | 3× (the launch tables) | ⛔ **0× before today** — and 0× in `GOALS_AND_CLAIMS.md` |

⛔ **Therefore every row of the launch table and caveats 2–5 below describes `refcv5-ddim-b1-v72-40k` and is NOT a statement about the arm that produced these numbers.** Two consequences that would otherwise read as contradictions: the launch table's *“Everything else is refcv4b's argv byte for byte ⇒ exactly one mechanism moved”* is **FALSE for the evaluated arm** (see 4.7.0b), and caveat 5's *“`--sel-refined` is not passed and could not be”* is **true of the ddim run and FALSE of the evaluated arm**, which passes it.

⚠️ **What is NOT established here:** whether `refcv5-ddim-b1-v72-40k` completed, died, or was superseded by the v2 run. Its status is **UNKNOWN as of 2026-09-11** and is a work item; nothing above or below should be read as answering it.

#### 4.7.0b ⛔ THE COMPARISON IS **NOT SINGLE-LEVER** — TWO MECHANISM GROUPS MOVED

MEASURED by argv diff (refcv4b 30 flags, refcv5-v2 36; **zero** flags in refcv4b only, and only `--out`/`--anchors` differ in value):

| group | flags | status on this arm |
|---|---|---|
| **WP-4** — the intended lever | `--sampler ddim` · `--w-u0 0.5` | **LIVE** — `--w-u0` effective 0.5, `builds_graph true` |
| **P14** — selection, a SECOND mechanism | `--sel-refined` · `--sel-score-emitted` | **LIVE, and its effect on this arm is UNMEASURED** |
| tactical vocabulary | `--tac-goal-tok-head` | **INERT** — built but never supervised (`--w-tac-goal` 0.0; weights proven at init) |
| agents | `--agents off` | **INERT** — refcv4b had no agent seam either |

⭐ **P14 is the PAIRED form, and the pairing is exactly what makes it not the known-harmful lever.** `--sel-refined` **alone** is MEASURED **0.0259 m separated WORSE** (`D-REFCV4B-SELREF-1`: `os` 0.3055 → 0.3314, paired −0.0259 [−0.0505, −0.0033], p 0.017, 29.82 % of picks flipped) because it ranks by a score **one denoising pass STALE**. `--sel-score-emitted` is the fix that makes the score describe the **emitted** fan. `refc_v3_train.py:386–401` **REFUSES the split in either direction**, so this arm could not have carried the harmful half. ⛔ **Do not quote the 0.0259 m as refcv5-v2's handicap** — that number belongs to the unpaired lever on refcv4b's checkpoint, and quoting it here would be the scope error this section is about. The roll log confirms P14 is live at eval: *“`--sel-score-emitted` on a ddim arm: `sel_score_emitted_t` −1 → 0 (the emitted fan IS the denoised state)”*.

⇒ ⛔ **THE `+0.0114` m LOSS TO refcv4b IS NOT ATTRIBUTABLE TO WP-4.** Two live mechanism groups moved together, which is the `--v2` conflation failure in miniature. ⭐ **The cheapest discriminating experiment is ZERO-TRAINING and the machinery already exists:** re-score refcv5-v2's **banked dump** with the selection lever ablated (`--ablate sel_refined`, the same instrument that produced `D-REFCV4B-SELREF-1` — `raw/paired_ablate.py`), which separates WP-4 from P14 on the windows already paid for. Until that runs, WP-4's sign on this arm is **UNKNOWN**, not negative.

⛔⛔ **THE RESULT EXISTS, AND IT IS A FAILURE. BOTH READINGS ARE WRITTEN HERE ON PURPOSE:
reporting only the FAIL overstates what was measured; reporting only the fragility launders a
failure.**

**Reading 1 — the committed bar, as written.** `BAR-REFCV5V2-1` (registered 2026-09-07, while
the arm was at step ~2,600 of 40,284) states: *"refcv5-v2 must BEAT the echo control `ha0_ext` on
ADE, SEPARATED: paired `os - ha0_ext` delta < 0 AND the whole episode-cluster interval below
zero."* Predicate: `delta < 0 and hi < 0`. **MEASURED: `+0.0205` m [`+0.0043`, `+0.0390`].** The
delta is **positive** and the interval lies **entirely above** zero. ⇒ **FAILED — and
failed in the strongest possible direction: refcv5-v2 is SEPARATED WORSE than a plan that simply
holds its own t0 action and curvature.** `BAR-REFCV5V2-2` (`os - ha`, same predicate) is **also
FAILED**: `+0.0082` [`-0.0082`, `+0.0267`], **NOT SEPARATED**.

**Reading 2 — the tool's own words, carried VERBATIM, on that same `os - ha0_ext` row:**

> *"⛔ NOT YET MEASURED — separated but FRAGILE (the interval reaches back to within 25 %
> of the point estimate). At ONE seed this is not a direction."*

⇒ The instrument refuses to call the **magnitude** a direction at one seed. The row carries
`fragile: true`. **Both readings stand together:** the arm missed its bar, and the size of the
miss is not yet a quotable direction.

⚠️ **`separated` here does NOT mean "did better".** Three of this panel's rows are
separated *against* the arm. A separated interval states only that the episode draw would say the
same thing; the **sign** says who won, and on `os - ha0_ext` and on `refcv5-v2 - refcv4b` the sign
is against refcv5-v2.

#### The bar, both seeds, and the arm delta — metric `ade_m`, tier **T1**, lower is better

| row | refcv5-v2 (seed 0) | refcv5-v2 (seed 1) | refcv4b | reading |
|---|---|---|---|---|
| **`os - ha0_ext`** — `BAR-REFCV5V2-1` | **+0.0205** [+0.0043, +0.0390] · sep · **fragile** · p 0.9965 | **+0.0204** [+0.0047, +0.0395] · sep · **fragile** | **+0.0091** [−0.0055, +0.0254] · **NOT separated** · p 0.8715 | ⛔ **refcv5-v2 FAILS; separated WORSE. refcv4b merely TIES.** |
| **`os - ha`** — `BAR-REFCV5V2-2` | +0.0082 [−0.0082, +0.0267] · **NOT sep** | +0.0082 [−0.0081, +0.0274] · **NOT sep** | −0.0032 [−0.0179, +0.0133] · **NOT sep** | ⛔ **FAILS** (predicate needs `hi < 0`) |
| `os - ha0` | −0.3644 [−0.4219, −0.3128] · sep | −0.3645 [−0.4216, −0.3129] · sep | −0.3758 [−0.4336, −0.3233] · sep | both beat the zero-action control; **refcv4b by more** |
| **`refcv5-v2 - refcv4b` (`os`)** — `BAR-REFCV5V2-3`, *informational* | **+0.0114** [+0.0059, +0.0172] · sep · p 1.0 · margin 0.0059 | **+0.0114** [+0.0052, +0.0174] · sep | — | ⛔ **refcv5-v2 is WORSE than refcv4b, separated** |
| `os - refcv3` | −0.1341 [−0.1536, −0.1128] · sep | — | −0.1455 [−0.1655, −0.1240] · sep | both beat refcv3; **refcv4b by more** |
| **absolute `ade_m`** | **0.3079** [0.2795, 0.3390] | **0.3078** | **0.2965** [0.2697, 0.3280] | the +0.0114 is 0.3079 − 0.2965 |
| CONTROL `ha` / `ha0` / `ha0_ext` cross-arm | **0.0000** [0, 0] | **0.0000** [0, 0] | — | all three read **exactly 0**, as they must |

**Grid:** 4,823 windows / 141 episodes, `dt_s` 0.5, `horizon_steps` 4 (= 2 s), `n_boot` **2000**,
estimator **`paired_episode_cluster_bootstrap`**, pairing status `PAIRING OK`,
`constant_arm_checks` **5/5 pass**. ⛔ `overlapping_holdout_se` is NOT used anywhere in this
panel; point estimates are `full_set`.

⚠️ **ORACLE-NAV stamp (both arms, from the panel):** *"both arms consume the v7.2 nav
command and all 4,719 v7.2 nav records are `ego-future` (derived from the ego's own future path).
FAIR — refcv4b shares the identical input — and a first-class ROUTE INPUT under the PI
ruling of 2026-09-04, but noiseless and perfectly timed where a real router is coarse. ⛔
NEITHER ARM's nav may be read as a production command."*

#### ⭐ THE INFERENCE-SEED REPLICATE — caveat 2 was DISCHARGED, and it is good news for the verdict

`land.log` records `--infer-seed 0` and `--infer-seed 1` as two separate rollouts of the **same
checkpoint**. The planner samples, so this is the third-variance replicate `refc.py` demanded.

| quantity | seed 0 | seed 1 | Δ |
|---|---|---|---|
| `ade_m` (`os`) | 0.3079 | 0.3078 | **0.0001** |
| `os - ha0_ext` (the bar) | +0.0205 | +0.0204 | **0.0001** |
| `os - refcv4b` | +0.0114 | +0.0114 | **0.0000** |
| distinct anchors selected | 62 | 64 | 2 (the sampler *did* re-roll) |

⇒ **The inference-seed floor on THIS rig is ≈0.0001 m — about 200× smaller than the
+0.0205 bar miss.** The **FAILURE is therefore robust to inference seed**; refav1's ~0.30 m floor
does not transfer here. ⚠️ This is *not* a general licence: the anchor-diversity change
(62 → 64) proves the sampler really is stochastic, so the floor is small, not absent.
⛔ **TRAINING variance remains UNMEASURED** — there is no replicate arm at a second
training seed, so `H-ESTIM-SEED-1` still binds on the `+0.0114` arm delta.

#### ⛔ THE FOUR METRIC FAMILIES — per family, with n. ADE is ONE ROW OF FOUR.

**1. LONGITUDINAL** — *88.7 % of the programme's oracle gap lives here.* Speed statistics
n = **4,823** windows / 141 episodes; distance-keeping n = **1,308** windows / 68 episodes
(refcv5-v2) and **1,224** / 67 (refcv4b) — the remainder have no lead agent in frame.

| metric | refcv5-v2 | refcv4b | better |
|---|---|---|---|
| `speed_mae_mps` | 0.2919 | **0.2900** | refcv4b |
| `speed_bias_mps` | +0.0399 | **+0.0331** | refcv4b |
| `along_mae_m` | 0.2655 | **0.2544** | **refcv4b** — ⭐ *this is where the ADE loss comes from* |
| `accel_mae_mps2` | **0.3596** | 0.4346 | **refcv5-v2** (−17.3 %) |
| target-speed acc within 0.5 / 1.0 / 2.0 m/s | **0.8346** / **0.9437** / 0.9881 | 0.8329 / 0.9422 / **0.9892** | split |
| `headway_min_m` | 27.8285 [23.9407, 32.4796] | 28.4517 [24.4003, 32.7611] | overlapping |
| `time_gap_min_s` (n 1,167 / 1,154) | 4.0885 [3.2646, 5.0234] | 4.1118 [3.2775, 5.0945] | overlapping |
| `min_ttc_s` | 24.6454 [23.2247, 26.0281] | 24.8434 [23.3648, 26.1655] | overlapping |
| `n_closing` | 524 of 1,308 | 470 of 1,224 | — |

⚠️ **The TTC mean is over CENSORED data** — 784/1,308 (refcv5-v2) and 754/1,224
(refcv4b) windows never close on the lead and are censored at `TTC_CAP_S` 30.0 s. ⛔ Quote
`n_closing` beside it, never the mean alone. ⚠️ The panel also flags its own grid: the
min-over-steps is a min over **2 instants [1.0, 2.0] s**, coarser than the block's 10-step grid, so
a lead closest *between* them is not seen — a **WORK ITEM**
(`taniteval/tools/build_lead_block_b1.py --dt 0.5 --k 4`). Distance-keeping is additionally
stratified into 6 speed bands (`min_stratum_n` 30) in the banked JSON; ⛔ never pool them.

⇒ **Verdict: MIXED, not a clean loss.** refcv5-v2 loses along-track (which carries the ADE
result) and wins acceleration error by 17 %.

**2. LATERAL** — curvature n = **13,553** valid step-pairs (refcv5-v2) / **13,558** (refcv4b);
**1,140** / **1,146** steps excluded by the `min_ds_m` 0.25 validity mask.

| metric | refcv5-v2 | refcv4b | better |
|---|---|---|---|
| `heading_mae_deg` | **1.2121** | 1.2964 | refcv5-v2 |
| `yaw_rate_mae_degps` | **1.0534** | 1.7368 | **refcv5-v2 (−39.4 %)** |
| **masked `curvature_mae_1pm`** | **0.003485** | 0.008150 | **refcv5-v2 (−57.2 %)** |
| `curvature_bias_1pm` | −0.000268 | +0.000103 | — |
| `cross_mae_m` | 0.0994 | **0.0978** | refcv4b (marginal) |
| **straight-line floor** `1pm` | 0.006802 | 0.006802 | *the same floor for both* |
| `ratio_to_straight_line_floor` | **0.5123** | 1.1982 | — |

⭐⭐ **THIS IS refcv5-v2's ONE UNAMBIGUOUS STRUCTURAL WIN, AND IT IS A REAL ONE.** The
straight-line floor is the curvature error of a plan that **never steers**. refcv4b reads
**1.1982 — ABOVE the floor**, which the instrument calls *"a SHAPE defect: a plan that never
steers tracks the road better"*. refcv5-v2 reads **0.5123 — BELOW the floor**: *"tracks the
road better than a plan that never steers"*. ⇒ **WP-4's control-space anchored Gaussian fixed
the path SHAPE**, which is exactly the mechanism it was pre-registered to fix. ⚠️ It did
so while **losing** along-track, and ADE is dominated by the longitudinal term — which is why
the arm can fix its declared defect and still fail its bar. ⛔ The curvature number is only
admissible **with** its validity mask and `excluded_below_min_ds`; an unmasked curvature is
inadmissible (pinned by `taniteval/tests/test_four_families_curvature_analytic.py` against an
analytic circle `1/R` and a straight line, exactly 0).

**3. TACTICAL** — n = **4,823** windows / 141 episodes, all rows.

| row | refcv5-v2 | refcv4b | better |
|---|---|---|---|
| lateral decision **accuracy** | 0.9563 [0.9430, 0.9676] | **0.9579** [0.9455, 0.9687] | refcv4b (CIs overlap heavily) |
| lateral decision **kappa** | 0.8193 [0.7689, 0.8606] | **0.8277** [0.7779, 0.8660] | refcv4b (overlapping) |
| longitudinal decision **accuracy** | **0.8354** [0.8121, 0.8580] | 0.8260 [0.8019, 0.8500] | refcv5-v2 (overlapping) |
| longitudinal decision **kappa** | **0.5463** | 0.5186 | refcv5-v2 |
| `accelerate` **recall** | **0.5967** (prec 0.6245) | 0.5056 (prec 0.5862) | **refcv5-v2** |
| `brake_stop` recall | 0.5008 (prec 0.7960) | **0.5388** (prec 0.7780) | refcv4b |
| `steady` recall | **0.9283** (prec 0.8671) | 0.9228 (prec 0.8598) | refcv5-v2 |
| `turn_left` recall | 0.7769 (prec 0.8667) | **0.8127** (prec 0.8395) | refcv4b |
| `turn_right` recall | 0.8838 (prec 0.8121) | **0.8889** (prec 0.8282) | refcv4b |
| goal setting: FDE m | 0.6607 [0.6026, 0.7239] | **0.6345** [0.5781, 0.6964] | refcv4b |
| goal `bearing_mae_deg` (n 4,614) | **1.3730** | 1.5484 | refcv5-v2 |
| goal `range_ratio` (1.0 = correct reach) | 1.0194 | **1.0143** | refcv4b |
| goal `long_bias_m` (+ = further ahead than human) | +0.0946 [+0.0441, +0.1524] | +0.0728 [+0.0230, +0.1305] | **both separated from 0 — both over-commit ahead** |
| goal `lat_bias_m` (+ = left of human) | −0.0061 [−0.0270, +0.0152] | −0.0053 [−0.0295, +0.0172] | neither separated |

⭐ **Neither `kappa` is dominated by the majority class** — the panel says so itself and
publishes kappa as *"the readable number"*; `never_predicted` is **empty** for both arms on both
axes, i.e. no class collapse. ⛔ **`anchor_selection` is UNAVAILABLE for BOTH arms** (n =
4,823 each), reason given verbatim: *"this dump's arm commits to ONE path per window, so there is
no candidate fan and no selection to score."* Closing it needs a fan+selector surface
(`<arm>_fan_err` / `<arm>_sel_idx`). **A WORK ITEM, not a pass.**

**Anchor statistics** (from the per-arm JSONs, not the paired panel) — n = 4,823 / 141:

| | refcv5-v2 (seed 0) | refcv5-v2 (seed 1) | refcv4b |
|---|---|---|---|
| `anchor_acc` | 0.5271 [0.4858, 0.5685] | 0.5271 | 0.5275 [0.4883, 0.5664] |
| chance (`1/117`) | 0.008547 | 0.008547 | 0.008547 |
| **lift over chance** | **61.67×** | 61.67× | **61.72×** |
| `n_distinct_selected` of 117 | **62** | **64** | **51** |
| `modal_anchor` | 67 | 67 | 67 |

⇒ **Anchor accuracy is INDISTINGUISHABLE between the arms** (0.5271 vs 0.5275, CIs almost
coincident) — the 61.67× / 61.72× gap is noise. The real difference is **diversity**:
refcv5-v2 commits to **62–64** distinct anchors against refcv4b's **51**. ⛔ This
comparison is legal only because **both arms carry the identical 117-anchor bank**; the sidecar
schema states *"Never compare an `anchor_acc` against a bank size it was not measured on."*

**4. STRATEGIC** — n = **3,622** windows / **128** episodes, **for BOTH arms**.

| metric | refcv5-v2 | refcv4b | better |
|---|---|---|---|
| `route_acc` | 0.7708 [0.7146, 0.8254] | **0.7791** [0.7248, 0.8318] | refcv4b (CIs overlap almost entirely) |
| `route_kappa` | 0.4614 | **0.4864** | refcv4b |
| chance (`1/3`) | 0.3333 | 0.3333 | — |
| `nav_echo_index` | 0.6458 | 0.6422 | — |
| `route_pred_identical_under_nav_shuffle` | **1.000000** | **1.000000** | *structural identity* |
| `route_pred_identical_under_nav_zero` | 1.000000 | 1.000000 | *structural identity* |

⭐ **The route head is NOT an echo of its input, and this is a structural result rather than a
noisy null.** A shuffle of the nav token changes **nothing** in the route prediction, because the
head reads the observed window only and never the nav token. That is the anti-echo property the
programme has repeatedly failed to demonstrate elsewhere — and it holds for **both** arms.
⚠️ `nav_echo_index` must be computed through `_ROUTE_TO_NAV {0:1, 1:0, 2:2}`; comparing
the raw indices is a **TYPE ERROR** (3-wide `ROUTE_CLASSES` vs 4-wide `NAV_COMMANDS`) and
published a wrong number on 2026-09-06.

⛔⛔ **CORRECTION — "refcv5-v2 is the only arm with a strategic output; refcv4b reads
n = 0" is FALSE, and the error is a SUB-KEY read.** The `STRATEGIC` block has **two** children and
they must not be mixed: `as_declared_by_refcv3_arm` reads `status UNAVAILABLE, n 0` —
**identically for BOTH arms**, because a world-model fidelity pass does not traverse the hierarchy
— while `computed_here` reads `status OK, n 3622` — **also for both arms**. Reading the
`n = 0` child for refcv4b and the `n = 3622` child for refcv5-v2 manufactures a difference that
does not exist. The `computed_here` block names its own provenance: *"refcv3_arm.py's own
four_families reports STRATEGIC UNAVAILABLE while writing route_pred_*/route_label into the
decisions dump it produced. Computed, not dropped."* ⇒ **Both arms have a strategic output;
refcv4b's is marginally the better one.** *(Same family as the `df` / cgroup / `step_s` traps: a
true value quoted from the wrong scope — here the scope is a sub-key.)*

#### ⛔ NON-ATTRIBUTION — what this result may NOT be credited to

1. ⛔⛔ **THE 22-TOKEN TACTICAL VOCABULARY WAS NEVER SUPERVISED.** `--tac-goal-tok-head`
   *is* passed, so the head is **built** (`tac_goal_tok_head`, **11,286** params, confirmed in
   `config.json['param_breakdown']`), but **`--w-tac-goal` is absent from `argv`** and therefore
   takes its default **0.0** — the trainer states the dependency itself: *"`--w-tac-goal`
   needs `--tac-goal-tok-head`"*. **MEASURED FROM THE CHECKPOINT'S OWN TENSORS, not from a
   gradient log:** `tac_goal_tok_head.net.weight` has `max|w| = 0.0441898` against the default
   `nn.Linear` bound `1/sqrt(512) = 0.0441942` and the expected maximum of 11,264 draws from that
   bound, `0.0441903` — **agreement to six significant figures.** ⇒ the head is still at
   its initialisation. ⛔ **NO refcv5-v2 RESULT MAY BE CREDITED TO THE 22-TOKEN TACTICAL
   VOCABULARY.**
2. ⛔ **THREE HEADS, 18,472 PARAMETERS, TOOK NO GRADIENT — proven by weight VALUES:**

   | head | params | `max|w|` | init bound | verdict |
   |---|---|---|---|---|
   | `core.decoder.offset_head` | 6,160 | 0.0510276 | `1/sqrt(384)` = 0.0510310 | **at init — never moved** |
   | `tac_goal_tok_head` | 11,286 | 0.0441898 | `1/sqrt(512)` = 0.0441942 | **at init — never moved** |
   | `scorer.goal_point` | 1,026 | **exactly 0** (0 of 1,024 weights non-zero) | zero-init | **never moved — emits the constant origin** |

   ⭐ **And the FOURTH goal head DID train, which is the discriminating control that makes the
   other three readable:** `tac_goal_head` (**6,156** params — the E8/E14 *geometric*
   goal-delta head, zero-initialised under `echo_base`) reads `max|w| = 0.209529`, **4.74× its
   init bound**. A blanket "nothing trained" reading is therefore wrong.
   ⚠️ **`tac_goal_head` and `tac_goal_tok_head` are DIFFERENT HEADS** and the source says
   so at `stack/tanitad/refs/refc_v3.py:995`: *"NOT `tac_goal_head` — that name is TAKEN, by
   the GEOMETRIC …"*. Conflating them inverts this entire block.
   ⚠️ Also distinct: `config.json['effective_weights']` reports `--goal-point-w` with
   `missing: "no --goal-point-inject: the head that predicts the point is never built"`. That is
   the **E15 GP-2 injection** head, which genuinely does not exist in this build — it is
   **not** `scorer.goal_point`, which *is* in the checkpoint and is merely dead.
3. ⭐ **SETTLED — the panel's `goal_setting` row does NOT flow through the dead
   `scorer.goal_point` head, so it is admissible.** One read closes it:
   `taniteval/taniteval/four_families.py` (`tactical_from_trajectory`, ll. 1138–1155) computes
   **every** `goal_setting` number from `pred[:, -1]` — the **planned trajectory's last
   waypoint** — via `err = norm(pe - ge)`. It never references a goal head.
   ⇒ the row is valid **and** it is **not** evidence that any goal head works, because no goal
   head is in its path. The block labels itself: *"`goal_point_error_m` IS the final-displacement
   error … reported for continuity, NOT offered as a new metric."*
4. ⛔ **THE DIFFUSIONDRIVE AGENT COUPLING WAS ABSENT, NOT TESTED.** The run carried
   **`--agents off`** throughout: `config.json` reads `agent_join = None` and
   `agent_join_digest = None`, and `effective_weights` records `--w-agent` at **effective 0.0**,
   **`builds_graph: false`**, `missing: "--w-agent needs `--agents head` AND `--agent-join` (no
   seam => no `agent_slots` in `out`; no join => no labels)"`. The two companion terms
   `--agent-w-project` and `--agent-w-ground` are likewise 0.0 / `builds_graph false`, both
   because *"--agents off: no AgentSeamConfig is built, so `refc_agents.agent_losses` is never
   called"*. ⇒ **WP-6 is untested by this arm; nothing here supports or refutes it.**
5. ⭐ **ONLY ONE OF FIVE TRACKED *LOSS TERMS* BUILT A GRAPH — ⛔ WHICH IS NOT THE SAME AS ONE LEVER MOVING; SEE 4.7.0b.** `effective_weights` reports
   `n_terms 5, n_builds_graph 1`. The single live term is the WP-4 lever itself — `--w-u0`,
   declared 0.0, **requested 0.5, effective 0.5, `status: TRAINS`, `builds_graph: true`**. The
   other four (`--w-agent`, `--agent-w-project`, `--agent-w-ground`, `--goal-point-w`) are all
   effective 0.0 and build no graph. ⛔ **This says the WP-4 term is the only one contributing
   GRADIENT — it does NOT say WP-4 is the only mechanism that moved.** `effective_weights`
   tracks *loss weights*; **P14 (`--sel-refined --sel-score-emitted`) changes SELECTION, carries no
   loss term of its own, and is therefore INVISIBLE to this block.** ⇒ the four-family split
   above is attributable to **WP-4 and P14 jointly**, and to neither alone (4.7.0b).

#### Provenance — the primary artifacts, banked and byte-verified

All numbers above are re-read from the raw JSON, not inherited. Banked 2026-09-11 into
`TanitAD Research Lab/Benchmarks & Evals/Research/2026-09-07-refcv5-v2-comparison/raw/`
(size **and** sha256 asserted equal source-to-destination, both 64-char, both non-zero — a
`cp` from a failing mount can exit 0 and leave a 0-byte file whose hash is the perfectly valid
empty blob `e69de29b`):

| artifact | bytes | sha256 (first 16) |
|---|---|---|
| `refcv5-v2_vs_refcv4b.json` ⭐ *the adjudicating paired panel* | 1,136,103 | `8acbcc1700e9476b` |
| `refcv5-v2_vs_refcv4b.txt` | 22,890 | `6caf0857ee8eddfb` |
| `refcv5-v2-seed1_vs_refcv4b.json` *(inference seed 1)* | 1,133,215 | `11e31e9537186a78` |
| `refcv5-v2-seed1_vs_refcv4b.txt` | 21,556 | `a7067a88d9eb921f` |
| `refcv5-v2.json` *(per-arm, seed 0)* | 801,457 | `f1bdd70a3fce9105` |
| `refcv5-v2-seed1.json` *(per-arm, seed 1)* | 801,473 | `706c34c4d22a20b6` |
| `panel.log` | 23,380 | `5ccc8e48531a1b9a` |
| `panel_seed1.log` | 22,043 | `220a01a0f86f2946` |
| `refcv5-v2_run_config.json` *(the run's `config.json` — carries `effective_weights`, `param_breakdown`, `goal_provenance`)* | 12,393 | `31acb9ce74b8868d` |
| `refcv5-v2_land.log` *(records `--infer-seed 0` / `--infer-seed 1`)* | 417 | `d19b2b49d5f60f02` |

Manifest: `raw/_BANK_MANIFEST_2026-09-11.json`. Checkpoint `C:/Users/Admin/refcv5v2_final/ckpt.pt`
(**step 40,284** read from the checkpoint itself), baseline
`C:/Users/Admin/refcv4b_final/ckpt_40284_FINAL.pt`. Tool `refcv5_compare.py`, panel UTC
`2026-09-09T19:50:58Z`. ⚠️ `land.log` records that the code sync was **SKIPPED** (a G:
mount `OSError`), so the md5 manifest it prints is what actually ran:
`taniteval/tools/refcv3_arm.py` `5247ea911e8270e83ff8e929b9e7f81c`,
`stack/tanitad/refs/refc.py` `c912896e8f438b8039984b8ca1568da2`,
`refcv5_compare.py` `cc98f17f7a4447cbdabf0e4e96ec5bf3`.

⚠️ **`goal_provenance` (from the run config) discharges the 2026-08-03 goal-input rule
explicitly:** `contains_situation_classifier_output: false`,
`situation_classifier_in_graph: false`, inference inputs = *"pooled (mean-pooled conv features,
last frame)"*, form *"geometric (bearing + signed along-track preference)"*,
`supplied_or_predicted: **predicted**`, and the admissibility question is answered in the file:
*"could this goal have been computed from the situation classifier's output? NO — that output
is not in the graph, is not a batch field, and is not a label source here."* The label source is
`tanitad.data.lan.lan_window_features` — **TRAIN ONLY; never read at inference**.

#### ⚠️ What this row does NOT say

* ⛔ **Not driving performance.** Tier **T1** = self-action open loop: *"One forward pass at
  t0; the path is the model's own selection. A planner feeding its own predictor is STILL open
  loop (PI ruling 2026-09-02). ⛔ NOT driving performance — no simulator, no vehicle,
  nothing closed."*
* ⛔ **Not a cross-parity LEVEL.** The corpus is the **NON-PARITY** B1 set (see the launch
  table below). The refcv5-v2 ↔ refcv4b delta is a valid **ARM delta**; a level against any
  parity arm is invalid.
* ⛔ **Not a training-variance claim.** One training seed per arm. `H-ESTIM-SEED-1` binds.

#### ⭐ The next lever, and why it is this one

Attribution ranks the levers, and the arithmetic is unambiguous: WP-4 **fixed the SHAPE**
(curvature 0.5123× the never-steer floor, from refcv4b's 1.1982× — a 57 % cut in
curvature MAE and a 39 % cut in yaw-rate MAE) and **lost the RESULT along-track**
(`along_mae_m` 0.2655 vs 0.2544, which is the whole of the +0.0114 ADE delta). ⇒ **the
remaining gap is LONGITUDINAL, which is where 88.7 % of the oracle gap has always been.** The
cheapest discriminating next experiment is therefore a longitudinal one on the WP-4 sampler
— not another lateral mechanism, and not more evaluation windows, which would narrow an
interval that is already answering the wrong question. ⚠️ A **training-seed replicate**
is the prerequisite for quoting `+0.0114` as a lever effect at all.

#### How the run was launched — the record, preserved


| | |
|---|---|
| **Status** | ✅ **COMPLETE at step 40,284** (read from the checkpoint's own `step` field, not from a log) · evaluated 2026-09-09. *Launch record, preserved:* supervisor pid **2530709**, trainer pid **2530863**, GPU **43,421 MiB / 46,068 at 100 %**; progress verified in `metrics.jsonl` (steps 50 / 100 / 150), stderr empty; target **40,284** steps |
| **The ONE lever vs refcv4b** | **WP-4: `--sampler ddim --w-u0 0.5`.** The metre-space truncated denoise is replaced by an **anchored Gaussian in CONTROL space**, so every sample re-rolls through the kinematic model and is **flyable by construction** rather than by penalty. ⭐ Everything else is refcv4b's argv **byte for byte** — same corpus, same labels, same anchors file, same seed, same step target ⇒ **a matched-step, matched-corpus comparison in which exactly one mechanism moved** |
| **Args (`config.json['argv']`)** | `--arm hier --size base --v2-cache /root/data/train --v7-labels …/s2_labels_v7.2_train.jsonl.gz --eval-cache /root/data/eval --eval-labels …/s2_labels_v7.2_eval.jsonl.gz --eval-every 500 --eval-batches 8 --image-hw 256 640 --steps 40284 --batch 20 --workers 6 --prefetch-factor 1 --v2-lru 24 --lr 1e-4 --warmup 2000 --seed 0 --log-every 50 --save-every 500 --nav-from-v7 --u8-batches --anchors /workspace/experiments/refcv5-ddim-b1-v72-40k/anchors.pt --n-anchors 117 --anchor-v0-conditioned --anchor-control-units alat --sel-accel-max 2.0 --goal-str --ego-state-inject --ego-dropout 0.5 --sampler ddim --w-u0 0.5 --agents off --out /workspace/experiments/refcv5-ddim-b1-v72-40k` |
| **Seam stamp (`config.json['seams']`)** | `sampler ddim`, `sampler_space control`, `sampler_infer_t 8`, `sampler_steps 2`, `sampler_groups 1`, `control_norm [4.0, 3.0]`, **`w_u0 0.5`**, `agents off`, `w_agent 0.0`, `cross_agent false`, `feasible_decode false`, `goal_str true`, `withheld_bank fixed`. **`size base`**, **`rig_rung false`** ⇒ registry-grade |
| ⭐ **The lever is LIVE, not merely stamped** | `metrics.jsonl` carries a **non-zero `u0` at every logged step** — **0.27576 / 0.18663 / 0.32519** at steps 50 / 100 / 150. *A weight that reaches `config.json` and adds zero to the total is the M18 dead-flag defect (and `agent_w_ground`'s 1.16e-10 is a live example); this one is measured non-zero.* Loss falling **61.1346 → 57.7430 → 28.1739** |
| **Corpus — ⛔ NON-PARITY** | `/root/data/train`, **4,572** `*.v2ep.pt` (B1), **the same corpus refcv4b trained on** — deliberately, so the comparison is matched. The trainer says so itself: `[parity] ⚠ NON-PARITY v2 corpus … Results off it are NOT cross-arm comparable with the parity arms.` ⇒ **a refcv5-vs-refcv4b delta will be a valid ARM delta; a LEVEL against any parity arm is invalid.** Episode ids collision-free 4,572/4,572 |
| **Labels** | `s2_labels_v7.2_train.jsonl.gz` md5 `0ff902130ce76886b8a925eceed9e3a5`, **4,572/4,572 = 100.0 %** (trainer floor 0.50); nav_from_v7 follow 2,897 / left 811 / right 864, missing 0. Eval `…_eval.jsonl.gz` md5 `aa12c948f062181c3297265b51526ec5`, 141 clips. **781,635** train windows; held-out **24,114** windows / 141 episodes, 8 fixed batches every 500 steps |
| **Anchor vocabulary (BY CONTENT)** | **The same file as refcv4b, byte-identical**: `file_sha256` **`e86cf507d55a4585435025fe52f33817d08dab879e1f65ff6a1fc9b0eb81e8fb`**, `anchors` [117, 8, 2] sha256 `51f930dc…a66df`, `controls` [117, 2] sha256 `b072f4c0…089664`. ⛔ The file declares **no** `control_units`, so `--anchor-control-units alat` is passed **by name** and the run records `control_units_source: cli-override-legacy-file` — i.e. **the record says the units came from the operator, not the artifact**. The units are not a guess: this is the identical tensor that trained refcv4b for 40,284 steps under `alat` |
| ⭐ **A DECLARED bank now exists for the NEXT rung** | `pod:/workspace/anchors_117_alat_declared.pt` (11,829 B) — same tensors, **proven unmoved** (`anchors_sha256` and `controls_sha256` re-asserted on both sides of the write), units resolving from the **file** (`control_units alat, source=file, horizon_s 6.0, dt 0.1, ref_speed_ms 10.0, kappa_cap 0.12, alat_v_floor 4.0`), constants read from `anchors.units.json` and corroborated by §4.6. A **same-breath negative control** confirms the undeclared original is **still refused**, so the guard was not weakened to let the new file pass. Builder `stack/scripts/restamp_refcv4b_anchors.py`; log `…/2026-09-06-refcv5-launch/raw/restamp_anchors.log`. ⛔ The live run's file is **not** modified |
| **Pace / ETA** | **4.046 s/step** steady-state over **34 intervals, steps 100 → 1,750** (startup excluded) ⇒ **~43.3 h remaining, ~45.3 h total**, landing **≈ 2026-09-08 07:33 UTC**. Against refcv4b's **3.844 s/step** on the same pod/cache/batch/workers/LRU, **WP-4 costs +5.3 %**. ⚠️ **CORRECTED at step 1,750** — the launch record's **3.938 s/step ⇒ 06:20 UTC** came from a SINGLE interval (steps 100 → 150) and was 2.7 % optimistic; a rate carries its **n and window** or it is not quotable. ⚠️ **This trainer logs no `step_s`; `elapsed_s` is CUMULATIVE — difference two rows, never divide** |
| **Location** | `tanitad-refcv3` (= `tanitad-a40`) `:/workspace/experiments/refcv5-ddim-b1-v72-40k/` — `config.json`, `metrics.jsonl`, `train.log`, `supervisor.log`, `ckpt.pt` (`--save-every 500`). Supervisor `pod:/workspace/sup_refcv5.sh` = repo `stack/scripts/sup_refcv5.sh` (md5 **`ce882e31ba0b3d1371379d2f52ea9fa2`**, identical both sides, 227 lines, `bash -n` clean). ⛔ **Never eval on this pod while it trains; never modify the run dir except to add a sidecar; never ship a trainer file to the pod mid-run** |
| **Done-marker (TWO independent writers)** | (1) the **trainer** writes `summary.json` on a clean exit — MEASURED in the 3-step smoke, `[v3:hier] DONE at 3 — summary.json written`; (2) the **supervisor** derives the condition **from the data** (`max step in metrics.jsonl >= 40284`) and writes `{"done": true, "final_step": …}` in the same breath as the decision, then exits 0. Neither depends on the other. Plus a **three-relaunch no-progress crash-loop stop** (writes `{"done": false, "crash_loop": true}`, exit 7) and `MAX_RELAUNCH 40`. `last_step()` is carried over in its **fixed** form (the `\|\| echo 0` fallback that emitted two lines and made the done branch unreachable is not reintroduced) |
| ⭐ **Lock-fd audit — VERIFIED, not merely written** | `200>&-` on the trainer's redirection list **and on BOTH `sleep`s** (the half a partial fix missed the same day it shipped). Proven by the `/proc/*/fd` holder scan: **exactly one holder, `bash /workspace/sup_refcv5.sh`** — no trainer, no dataloader worker, no `sleep`. A future supervisor restart is therefore possible rather than permanently blocked |
| **Pre-launch refusals (all fired green)** | missing `anchors.pt` → exit 5; a bank without `controls` / straight-ahead → exit 6; ⭐ **NEW in v5 — the WP-4 seam absent from the shipped stack → exit 8**, a positive import assertion (`DDIMSchedule`, `roll_controls`, `build_agent_head`). It is the direct answer to the stale-pod finding below |

#### ⚠️ Five caveats that travel with this row — (1) and (2) now DISCHARGED

1. ✅ **THE RESULT NOW EXISTS — this caveat is DISCHARGED and replaced by the verdict
   block at the top of this section.** It formerly read *"NO RESULT EXISTS"*, which was true at
   launch and false from 2026-09-09. ⛔ What survives from it, unchanged: `metrics.jsonl`
   values (`loss`, `u0`, `traj`) are **T0 loss-surface diagnostics** and must never be quoted as a
   result (C1) — the same prohibition that stands on refcv4b's row. The quotable numbers are
   the **T1** panel figures above, and no others.
2. ⛔⛔ **refcv5 IS STOCHASTIC AT INFERENCE, AND THIS CHANGES THE LANDING EVAL.** refcv4b is
   deterministic outside training (`noise = torch.randn_like(x) if self.training else
   torch.zeros_like(x)`), so its single-seed separated CIs closed the inference question by
   construction. **The v5 sampler cannot**, and `refc.py` says so at the anchored-Gaussian
   block: *"THIS IS STOCHASTIC AT EVAL, BY DESIGN AND NOT BY OVERSIGHT … a SAMPLER cannot,
   because sampling is the mechanism"*, adding *"A refcv5 sampler arm must be replicated
   over INFERENCE seeds, and an effect smaller than that floor is not an effect."* On refav1
   the measured inference-seed floor was **~0.30 m ADE**. ⇒ **A landing read without an
   inference-seed replicate will produce separated CIs that answer a question nobody asked**
   (`H-ESTIM-SEED-1`; the third-variance rule).
   ✅ **DISCHARGED 2026-09-09 — and the caveat was RIGHT to demand it, though the answer
   was the opposite of the one it feared.** The landing eval WAS replicated over inference seeds
   (`--infer-seed 0` / `--infer-seed 1`, `land.log`). MEASURED floor on this rig: **≈0.0001 m
   ADE**, not refav1's ~0.30 m — so the +0.0205 bar miss clears it by ~200× and the
   FAILURE is robust to inference seed. ⚠️ The floor is small, not absent: the arm
   selected **62** distinct anchors at seed 0 and **64** at seed 1, so the sampler is genuinely
   stochastic. ⛔ The *training*-seed question is UNTOUCHED by this and still binds.
3. ⛔ **WP-6 (the agent seam) is NOT in this arm, and the reason is measured.** `--agents
   oracle` was the intended first rung and **does not run without agent ground truth**: the
   forward raises *"this build is `--agents oracle` but no agent_gt reached the forward. The
   oracle's tokens ARE the ground-truth boxes"*. ⇒ *"oracle needs no detector"* is true about
   the **detector** and false about the **join**. There is **no agent join on this pod**, and
   the only one the programme holds is **parity**-scoped (`train2400_agents.jsonl.xz`, 2,308
   clips), which covers ~**4 %** of this B1 corpus. **Blocked on a B1-scoped
   `obstacle.offline` join (DataFlyWheel);** the code, guards and tests are already in HEAD.
4. ⛔ **The pod's stack was STALE at launch time and was shipped, not fetched.**
   `refc_sampler.py` and `refc_agents.py` were **ABSENT**; `refc_v3_train.py` read **1,846**
   lines against HEAD's **3,634**. A launch from that tree would have had no `--sampler` flag
   at all. Shipped as a tarball (md5 `4aff70f6200d559f328969d4c2f1d303`, identical both
   sides) and verified **by content** — every load-bearing file re-read at its exact HEAD
   line count, with same-breath controls reading non-zero. ⛔ `git fetch` on a pod HANGS and a
   failed fetch followed by a checkout **destroys shipped files**; it was never used.
   `taniteval` was also absent entirely and was shipped (md5 `789407da18b5df52a1b4190ff0bea075`)
   — otherwise the **landing eval** would have died on `import taniteval.ci` *after* ~45 h of
   paid compute, which is the documented analysis-time-import trap.
5. ⚠️ **`--sel-refined` is not passed and could not be** — `grep -c sel_refined` on the
   trainer reads **0** against a same-breath control (`sel_accel_max` = 5): the flag does not
   exist here. Its prohibition stands regardless (MEASURED **0.0259 m separated WORSE** on
   refcv4b, because the ranking head was never trained to rank). **WP-7 selector *training*
   remains the load-bearing item; the wiring is not the fix.**

✅ **The landing eval HAS been run** (2026-09-09, two inference seeds, four families, banked
above), so the *"owed before this run lands"* note is closed. ⚠️ **Still owed, and now
the load-bearing items:** (a) a **training-seed replicate** of refcv5-v2, without which the
`+0.0114` arm delta cannot be quoted as a lever effect (`H-ESTIM-SEED-1`); (b) a **fan+selector
surface** so the `anchor_selection` family stops reading UNAVAILABLE for both arms; (c) a
**B1-scoped `obstacle.offline` join** to make WP-6 testable at all (caveat 3). ✅ **A LANDING PRE-REGISTRATION DOES EXIST** —
`Project Steering/PREREG_REFCV5_V2_LANDING.md` (written 2026-09-07 at step ~17,650) plus
`PREREG_REFCV5_V2_LANDING.ERRATUM-1.md`. ⚠️ I asserted the opposite here on 2026-09-11
from a single probe and it was **wrong** — logged in `RETRACTION_LOG.md` under the
absence-from-one-location class. ⭐ The erratum **independently corroborates** the
non-attribution finding above by a different route: it records `--tac-goal-tok-head` as built but
receiving **NO GRADIENT** (`grad_abs_sum` 0, 2/2 grads `None`), which is the same conclusion this
section reaches from the checkpoint's weight values — two independent probes, one answer.

---

### 4.8 REF-C **v5-v2** — `refcv5-v2-noagents-b1-v72-40k` — ✅ **COMPLETE at 40,284** · ✅ **EVALUATED 2026-09-07/09 (four families, T1, OPEN LOOP, 4,823 windows / 141 episodes, TWO inference seeds)** · ⛔⛔ **FAILS BOTH PRE-REGISTERED BARS** · ⛔ **and is separably WORSE than refcv4b on ADE**

⛔⛔ **THE HEADLINE IS A FAILURE AND IS REPORTED AS WRITTEN.** `os − ha0_ext` = **+0.0205 m
[+0.0043, +0.0390]** — **separated in the WRONG DIRECTION**: the arm is *worse* than the echo
control, and the interval excludes zero on the losing side. The bar was registered
**2026-09-07, before the checkpoint existed**. ⭐ Per RULE ZERO, a stricter *stopping* condition
never lowers the *evidence* bar: this row says FAIL.

Primary artifact: the four-family panel, run twice at two inference seeds
(`C:\Users\Admin\refcv5v2_final\panel.log` seed 0, `panel_seed1.log` seed 1); comparison package
`TanitAD Research Lab/Benchmarks & Evals/Research/2026-09-07-refcv5-v2-comparison/`.

| | |
|---|---|
| **Lineage** | §4.7's `refcv5-ddim-b1-v72-40k` was **STOPPED at step 5,950 / 40,284 (14.77 %)** on PI directive — *"it implements one lever, not the instructed design"* (`…/2026-09-06-refcv5-stop/RESULT.md`). This row is the **redesigned v2** (`…/2026-09-06-refcv5-redesign/`, composed in `…/2026-09-07-refcv5-v2-compose/`), run to the full **40,284** |
| **Args (`config.json['argv']`)** | `--arm hier --size base --v2-cache /root/data/train --v7-labels …/s2_labels_v7.2_train.jsonl.gz --eval-cache /root/data/eval --eval-labels …/s2_labels_v7.2_eval.jsonl.gz --eval-every 500 --eval-batches 8 --image-hw 256 640 --steps 40284 --batch 20 --workers 6 --prefetch-factor 1 --v2-lru 24 --lr 1e-4 --warmup 2000 --seed 0 --log-every 50 --save-every 500 --u8-batches --out /workspace/experiments/refcv5-v2-noagents-b1-v72-40k --nav-from-v7 --ego-state-inject --ego-dropout 0.5 --anchors …/anchors.pt --n-anchors 117 --anchor-v0-conditioned --anchor-control-units alat --sel-accel-max 2.0 --sampler ddim --w-u0 0.5 --sel-refined --sel-score-emitted --goal-str --tac-goal-tok-head --agents off` |
| ⛔ **FOUR levers vs refcv4b, not one — attribution is FORFEITED** | MEASURED by argv set-difference against §4.6 (refcv4b's flag set is a strict subset): **(1)** `--sampler ddim --w-u0 0.5` (WP-4); **(2)** `--sel-refined --sel-score-emitted` (WP-7 selector wiring); **(3)** `--tac-goal-tok-head`; **(4)** `--agents off`. ⛔ **This row may NOT be read as "the diffusion sampler did X".** §4.7 was designed as a one-lever arm; **v2 is not**, and any per-lever claim needs its own arm |
| ⛔ **`--sel-refined` is LIVE here, and it was MEASURED WORSE on refcv4b** | §4.7 caveat 5 recorded the flag as absent from that pod's stale stack, with its prohibition standing on a refcv4b measurement of **0.0259 m separated WORSE** (the ranking head was never trained to rank). v2 passes it anyway. ⇒ **a known-negative lever is inside this arm**, and it is a candidate explanation for the ADE regression that this arm cannot separate from the other three |
| **Corpus — ⛔ NON-PARITY** | `/root/data/train`, **4,572** `*.v2ep.pt` (B1) — the same corpus refcv4b trained on, deliberately, so the comparison is matched. ⇒ **a v2-vs-refcv4b delta is a valid ARM delta; a LEVEL against any parity arm is invalid** |
| **Parameters (`config.json['param_breakdown']`)** | total **108,257,502** — `core` **106,067,312**, `phi_tac` 1,757,440, `tac_latent_proj` 262,656, `gstr_cond` 66,816, `nav_inject` 50,176, `ego_inject` 25,536, `tac_heads` 14,364, `tac_goal_tok_head` **11,286**, `scorer` 1,145, **`str_goal_head` 771** |
| ⭐ **The strategic level is nearly free** | `str_goal_head` is **771 parameters** and delivers **route accuracy 0.7708** against a **0.3333** chance baseline, while `core` is **106,067,312** — five orders of magnitude larger. ⚠️ Read as a *cost* statement, not a capability one: the head is small and works; it does not follow that the hierarchy thesis is proven |

#### 4.8.1 ⛔ THE FOUR FAMILIES — T1, 4,823 windows / 141 episodes, paired episode-cluster bootstrap

*⛔ `overlapping_holdout_se` is NOT used anywhere in this panel: it biases the POINT ESTIMATE
(mean-of-split-means, not `full_set`), not merely the interval. Estimator on every margin below is
the **paired episode-cluster bootstrap** (`taniteval/ci.py`), `n_boot 2000`, `seed 0`,
cluster = **episode**. ⛔ ADE is ONE of four families and is never "the result".*

| family | metric | **refcv5-v2 `os`** | **refcv4b `os`** | `ha` | `ha0_ext` | `ha0` |
|---|---|---|---|---|---|---|
| **ADE** | `ade_0_2s` m [CI95] | 0.3079 [0.2795, 0.3390] | **0.2965** [0.2697, 0.3280] | 0.2996 | **0.2874** | 0.6723 |
| **LONGITUDINAL** | speed MAE m/s | 0.2919 | 0.2900 | **0.2540** | **0.2540** | 0.4880 |
| | target-speed acc@0.5 | 0.8346 | 0.8329 | **0.8662** | **0.8662** | 0.7047 |
| | along-track MAE m | 0.2655 | 0.2544 | 0.2348 | **0.2341** | 0.4705 |
| | headway / time-gap / min TTC | 27.83 m / 4.089 s / 24.65 s | 28.45 m / 4.112 s / 24.84 s | 28.05 / 4.207 / 25.59 | 28.02 / 4.197 / 25.55 | 27.46 / 4.118 / 24.11 |
| **LATERAL** | heading ° | **1.2121** | 1.2964 | 1.5489 | 1.4322 | 2.7799 |
| | yaw-rate °/s | **1.0534** | 1.7368 | 1.4542 | 1.3395 | 2.3714 |
| | cross-track m | 0.0994 | **0.0978** | 0.1226 | 0.1070 | 0.3132 |
| | ⭐ curvature MAE 1/m | **0.003485 (0.512× floor)** | ⛔ 0.008150 (**1.198×** — ABOVE) | 0.004030 (0.593×) | 0.003712 (0.546×) | 0.006802 (**= the floor**) |
| **TACTICAL** | lateral acc / κ | 0.9563 / 0.8193 | **0.9579 / 0.8277** | 0.9382 / 0.7374 | 0.9419 / 0.7548 | 0.8659 / 0.0000 |
| | longitudinal acc / κ | 0.8354 / 0.5463 | 0.8260 / 0.5186 | 0.8443 / **0.6071** | 0.8443 / **0.6071** | 0.7576 / 0.0000 |
| | anchor selection acc | 0.5271 [0.4858, 0.5685] (lift **61.67×**) | 0.5275 [0.4883, 0.5664] (61.72×) | — | — | — |
| | goal FDE m / bearing MAE ° | 0.6607 / **1.3730** | **0.6345** / 1.5484 | 0.6588 / 1.6673 | 0.6323 / 1.5529 | 1.4029 / 2.8832 |
| **STRATEGIC** | route acc [CI95] | 0.7708 [0.7146, 0.8254] | **0.7791** [0.7248, 0.8318] | ⛔ n = 0 | ⛔ n = 0 | ⛔ n = 0 |
| | route κ · n | 0.4614 · 3,622 / 128 eps | **0.4864** · 3,622 / 128 eps | — | — | — |
| | nav echo index | 0.6458 | 0.6422 | — | — | — |

⚠️ **Why the three control columns read `n = 0` on STRATEGIC, stated per family with its reason
rather than silently dropped:** `ha` / `ha0_ext` / `ha0` are model-free trajectory constructions and
emit no `route_pred` / `route_gt`, so a strategic number does not exist for them **by
construction**. It is a structural absence, not a missing measurement.

⚠️ **Distance-keeping is heavily censored and the mean is over censored data**: for refcv5-v2,
**784 of 1,308** windows never close on the lead and are censored at `TTC_CAP_S = 30.0 s`
(`n_closing` 524). Quote the censoring with the number.

⚠️ **Curvature uses the MASKED estimator**: refcv5-v2 `n_steps` 13,553 with 1,140 excluded below
`min_ds = 0.25 m`. ⭐ `ha0`'s own curvature is **exactly 0**, so its MAE **is** the straight-line
floor — a reference, not a result.

#### 4.8.2 PAIRED MARGINS AND THE PRE-REGISTERED VERDICT

| margin | delta m [CI95] | separated | reading |
|---|---|---|---|
| **`os − ha0_ext`** (**BAR-REFCV5V2-1**) | **+0.0205 [+0.0043, +0.0390]** | **yes — WRONG WAY** | ⛔ **FAIL** |
| **`os − ha`** (**BAR-REFCV5V2-2**) | **+0.0082 [−0.0082, +0.0267]** | no | ⛔ **FAIL** |
| `os − ha0` | −0.3644 [−0.4219, −0.3128] | yes | beats the straight-line floor only |
| **`refcv5-v2 − refcv4b` (`os`)** (BAR-3, informational) | **+0.0114 [+0.0059, +0.0172]** | yes | ⛔ **v2 is separably WORSE than refcv4b** |
| `refcv5-v2 − refcv3` (`os`) | −0.1341 [−0.1536, −0.1128] | yes | beats refcv3 |
| `refcv4b − refcv3` (`os`) | −0.1455 [−0.1655, −0.1240] | yes | refcv4b beats refcv3 by more |
| **CONTROL** `refcv5-v2 − refcv4b` on `ha` / `ha0` / `ha0_ext` | **0.0000 [0.0000, 0.0000]** ×3 | no | ⭐ the model-free arms are **bit-identical** ⇒ **ONE surface**, not two |

⭐ **The control row is what makes the comparison admissible.** All three model-free arms return
exactly zero with zero-width intervals across the two runs, so refcv5-v2 and refcv4b were scored on
the *same* windows by the *same* instrument; the +0.0114 is an arm difference, not a surface
difference.

**HEADLINE (verbatim from the panel):** ⛔ **FAIL — refcv5-v2 has NOT cleared the pre-registered
bar: it does not separate from the do-nothing baselines on this surface, which is exactly where
refcv4b also stands.**

#### 4.8.3 ⭐ THE INFERENCE-SEED REPLICATE — the third variance, and it was actually run

§4.7 caveat 2 required it: refcv5 **samples at inference** (`--sampler ddim`), so a single-seed
separated CI answers *"would another draw of EPISODES say this?"* and is blind to *"would another
INFERENCE RUN say this?"*. **The panel was therefore re-run at a second inference seed**, and the
verdict does not move:

| margin | seed 0 | seed 1 |
|---|---|---|
| `os − ha0_ext` | +0.0205 [+0.0043, +0.0390] sep | **+0.0204 [+0.0047, +0.0395] sep** |
| `os − ha` | +0.0082 [−0.0082, +0.0267] not sep | **+0.0082 [−0.0081, +0.0274] not sep** |
| `os − refcv4b` | +0.0114 [+0.0059, +0.0172] sep | **+0.0114 [+0.0052, +0.0174] sep** |

⛔ **This closes the INFERENCE-seed question only.** The **TRAINING**-run question
(`H-ESTIM-SEED-1`) is still **NOT MEASURED** — one training seed per arm — and the panel prints the
reason beside every separated cell. ⚠️ Panel multiplicity: **6 of 9 cells read separated (66.7 %)**
against a pure-replicate false-positive rate of **14.3 % (6/42)**; the panel rate exceeds the
replicate rate, but each individual cell still answers only the episode-draw question.

#### 4.8.4 ⛔ TWO DEAD-WEIGHT FACTS — without them this row is misleading

1. ⛔⛔ **`tac_goal_tok_head` was 11,286 parameters with `grad_abs_sum` EXACTLY 0 for all 40,284
   steps.** The head was wired and never trained. ⇒ **NO refcv5-v2 result may be credited to the
   22-token tactical vocabulary.** The `--tac-goal-tok-head` lever is, on this run, a parameter
   count and nothing else — and the tactical numbers in §4.8.1 were produced *without* it
   contributing.
2. ⛔ **`--agents off` throughout.** The DiffusionDrive agent coupling (WP-6) was **ABSENT, NOT
   TESTED**. Nothing here supports or refutes it. Per §4.7 caveat 3 the blocker is unchanged: there
   is **no B1-scoped `obstacle.offline` join**, and the only join the programme holds is
   parity-scoped (2,308 clips, ~4 % of this corpus).

#### 4.8.5 Artifacts — ⚠️ SINGLE-DISK, and that is a stranding risk

| artifact | where | note |
|---|---|---|
| `ckpt.pt` | `C:\Users\Admin\refcv5v2_final\ckpt.pt` | 1,299,559,201 B, md5 **`9405ec73b2d797c4cebd44f82dbce54b`** |
| `config.json` | same dir | the argv + `param_breakdown` quoted above |
| `extrinsics141.json` | same dir | 107,849 B |
| `panel.log` / `panel_seed1.log` | same dir | **the primary four-family artifact**, both seeds |
| `video/refcv5-v2_long.mp4` | same dir | **116,228,756 B** |
| `video/refcv5-v2_long_view.mp4` | same dir | 12,911,098 B |

⚠️ **Every one of these lives on ONE DISK (the dev box).** Per the operating standard that is
*not* done. They are too large for the repo; the correct home is the PI's private HF account.
**ESCALATED as a work item — this is not a note in a README.**

---

## 5. P2 — CEM planner over the frozen v1 world model

**Not a trained model. A reconstructible evaluation artifact — and the evidence base for the v3 pivot.**

| Field | Value |
|---|---|
| **Status** | ✅ **MEASURED, both gates PASS.** Nothing trained, nothing committed. Built 2026-07-19 on Sayed's greenlight (V3_HIERARCHICAL_PLANNING_DESIGN §8). |
| **Location** | `tanitad-eval:/root/taniteval/taniteval/planner_p2.py` → `results/planner_p2_flagship-30k.json` |
| **Frozen substrate** | `flagship-30k` (step 29999, `action_dim 3`) operative predictor + `grounding.step['op']` metric step-readout, loaded strict via `loaders.load`. Rollout is the **exact gate path** `metric_dynamics.rollout_decode` (encode window → predictor K steps under the action sequence → per-step metric Δpose → SE(2) accumulate). **Nothing is fit.** |
| **Decision variable** | future action sequence `[steer, accel] × 20` steps (2 s @ 0.1 s). The `v0` channel is the observed current speed, held constant (leakage-safe, matches every trainer). Open-loop holds the observed last action fixed; closed-loop lets the planner emit `a0` directly. |
| **Proposal set** | v1 has no multi-mode decoder, so: a **5 steer × 3 accel + coast = 16-seed constant-action grid**, plus the v1 tactical head's own 0.5 s control as one learned proposal-prior seed. CEM initialises from the best seed per window. |
| **CEM** | **N = 64 samples, 3 iterations, elite-8**, per-window Gaussian over the 20×2 action tensor, clamped to `|steer| ≤ 0.03`, `|accel| ≤ 2.5`. Fully batched over windows × samples. Closed-loop uses a lighter **N = 48 × 2 iterations**. |
| **Cost** | `J = w_v·(v̂ − v_target)² + w_c·(accel² + jerk²) + w_s·steer_rate² − w_p·progress`, weights **(w_v, w_c, w_s, w_p) = (1.0, 0.1, 50, 0.02)** — **engineered from physical scales, not fit to GT ADE** (fitting would make G1 circular). **Gap/TTC barrier deliberately SKIPPED (v0)** — the data has no lead-agent boxes or HD map. |
| **VTARGET** | per window, the **85th percentile of future speed over the next 10–20 s**, dropping steps braking harder than 1.5 m/s² (free-flow only); falls back to current speed when the free-flow sample < 3 s. Valid on **94.2 %** of windows. Provenance **kinematic** — no VLM sign-read on the eval pod (an honest gap). |
| **Repro** | `python3 -m taniteval.planner_p2 --arm flagship-30k --episodes 40` (G1)<br>`python3 -m taniteval.planner_p2 --arm flagship-30k --closed-loop --cl-episodes 20 --replan-every 1` (G4) |

**Results**

> ⛔ **ESTIMATOR — CORRECTED 2026-08-17. Every number this section published on 2026-07-19 was
> `overlapping_holdout_se`, the BANNED estimator, and it was DECIDING both gates.** The artifact says so
> in its own protocol field: `planner_p2_flagship-30k.json` → `protocol.ci = "8-split episode jackknife"`,
> which is the mislabel `taniteval/ci.py:5-27` documents as *neither a jackknife nor a valid SE*.
> ✅ **NEITHER `G1_pass` NOR `G4_pass` FLIPS** — re-decided CPU-only on banked per-window data
> (`…/incoming/2026-08-16-jack-in-gates/JACK_IN_GATES.md`, raw `raw/g1_g4_both_estimators.json`).
> **Both values are printed below. The superseded number is never deleted.** MEASURED.
>
> **What the correction moves even though no verdict does** — carry these with the numbers, they are not
> footnotes: point estimates shift **−6.9 % to +6.8 %, bidirectional *within this single artifact***
> (head −6.9 %, operative +5.9 %); intervals were **1.17×–2.17× too narrow**; the **divergence rate — the
> safety-shaped number — was overstated by +20.3 %** (8.7 % → **7.2 %**); and the **G4 threshold itself
> was a legacy `heldout` mean, 2.69 % LOW** (1.6852 vs **1.7318**) — *i.e. the old gate was HARDER than
> the honest one, so the correction only strengthens the PASS.* The banned statistic also gave **7 of the
> 40 val episodes weight exactly 0** (ids 1, 9, 22, 23, 27, 28, 34) — a **wrong-population** defect
> (class **C73**), not a precision one.

| Gate | Metric | Planner — **decision-grade** [episode-cluster bootstrap CI95] | Baseline — **decision-grade** | Verdict | *superseded `± overlapping_holdout_se` (BANNED)* |
|---|---|---|---|---|---|
| **G1** open-loop, **881** windows / 40 eps | ADE@2s | ⚠️ **PENDING — arm not banked per-window** (see below) | tactical head **3.3839** [2.8336, 3.9722] | **PASS** — ⚠️ **PARTIAL re-decision**; sign and separation confirmed, magnitude pending | *planner 0.893 ± 0.114 · head 3.150 ± 0.347 · Δ +2.257 ± 0.329, 72 % reduction* |
| **G4** closed-loop, 221 windows / 20 eps | ADE@2s | **0.9799** [0.7456, 1.2312] | v1 head **1.7318** (881 win/40 ep) | **PASS**, and `hi` **1.2312 < 1.7318** ⇒ **CI-separated** | *1.038 ± 0.202 vs 1.685 ± 0.098, "38 % less drift"* |
| **G4 — PAIRED** ⭐ *(NEW 2026-08-16, first ever computed)* | ADE@2s δ | **−0.7375** [−0.9362, −0.5295], **p(δ>0) = 0.0000** | head **1.7174** on the *same* 221 windows | **PASS — the strongest form of this claim the programme has** ⇒ **42.9 % less closed-loop drift** | *−0.6873 ± 0.2191 (banned paired)* |
| | FDE@2s | **2.0583** [1.5463, 2.6134] | **3.6190** [3.2453, 4.0215] ⚠️ unpaired, 881/40 | 43.1 % closer ⚠️ *scope-mismatched* | *2.194 ± 0.455 vs 3.530* |
| | divergence >5 m | **7.24 %** [2.25 %, 14.09 %] | **23.50 %** [16.80 %, 30.27 %] ⚠️ unpaired, 881/40 | **3.2× fewer** ⚠️ *scope-mismatched* | *8.7 % ± 4.6 vs 22.2 %* |

⭐ **The PAIRED G4 row is strictly stronger than the two-interval claim it replaces.** The published G4
compared a 221-window/20-episode planner against an 881-window/40-episode baseline and rested its
"CI-separated" claim on **two independent intervals, both banned**. The planner's windows are the
**stride-16 subset** of the baseline's stride-8 windows on the same 20 episodes (verified by GT waypoint
equality to `atol=1e-5`, window-for-window, for all 221), which made a paired test possible for the first
time. It agrees with the verdict it replaces — at `p(δ>0) = 0.0000`.

⚠️ **All THREE baseline closed-loop numbers were the banned estimator, not just the threshold** — MEASURED
2026-08-17 from `closedloop_flagship-30k.CORRECTED.json`: ADE 1.6852 → **1.7318** (−2.69 %), FDE 3.5296 →
**3.6190** (−2.47 %), divergence 0.2216 → **0.2350** (−5.70 %); CI widening **1.722× / 1.523× / 1.564×**.
**All three moved the same way — the v1 head baseline is WORSE than published**, so every P2-vs-head
margin in this section widens under correction. The registry previously carried only the threshold
correction; the FDE and divergence baselines are corrected here for the first time.

⚠️ **`n` was also wrong: G1 is 881 windows, not 880.** `planner_p2_flagship-30k.json` →
`open_loop.n_windows = 881`. Corrected here.

⚠️ **UNSEEDED CEM — this is a property of every P2 number above, not a note about the code.**
`planner_p2.py` draws `torch.randn` with **no seed**, so no P2 figure is bit-reproducible and each one
carries a **sampling component that has been measured but never bounded** (drift **0.019 %** between the
2026-07-19 published run and the 2026-07-26 re-drive, `planner_p2_G4.CORRECTED.json`). *Measured is not
bounded*: 0.019 % is one observation of the drift, not a bound on it. Any re-drive of these rows must
seed first, or state that it did not.

⚠️ **G1's re-decision is PARTIAL, and the cell is marked partial rather than clean.** `collect_openloop`'s
`plan_wp` — the open-loop CEM arm — **was never dumped per-window** (probed at three locations). What can
be said rigorously: the corrected head is **3.3839**, so for G1 to flip the planner's corrected mean would
have to reach **≥ 3.3839**, i.e. the banned estimator would have to have been wrong on that one arm by
**−73.6 %**, against a MEASURED envelope on this exact window set and split structure of **−6.9 % to
+5.9 %** (and a programme-wide 27-arm envelope of −6.67 % to +11.69 %). **A flip needs an error ~11×
larger than anything ever measured for this estimator.** G1 does not flip. Closing it properly costs
**~400 s of GPU** (`wall_s = 400.4` in the artifact) re-running `collect_openloop` **with the `plan_wp`
dump this time**; `…/2026-08-16-jack-in-gates/code/recompute_g1_g4.py` needs no changes.

> ⛔ **A THIRD VERDICT ON THIS PATH WAS NEVER RE-DECIDED, AND UNLIKE G1/G4 ITS FLIP IS REACHABLE.**
> MEASURED 2026-08-17 (this pass, not inherited): the published artifact carries **five** boolean
> verdicts, not two — `G1_pass`, `G1…separated`, `G4_pass`, **`planner_beats_cv = False`**, and
> `weight_sensitivity.beats_head_all = True`. The jack-in-gates re-decision covered the first three.
> **`planner_beats_cv` is banned on BOTH sides** (planner 0.8929 vs CV 0.8248) and its corrected CV floor
> is **0.8377** — *higher*, which moves the comparison toward the planner. For the verdict to flip to
> "beats CV" the planner's corrected mean must fall below **0.8377**, i.e. the banned estimator must have
> overstated it by **+6.59 %** — against a measured local upper edge of **+5.877 %** and a programme-wide
> upper edge of **+11.69 %**. ⇒ **This one is genuinely UNDECIDED, not "no flip"**, and the same ~400 s
> GPU re-drive settles it. Do not quote `planner_beats_cv` in either direction until then.
> *(`beats_head_all` is **not** a banned-estimator verdict — it compares raw point values, 0.6476 vs
> 3.1342 — but see the scope stamp on the Robustness line below.)*

> ## ⭐ **UPDATE 2026-08-18 (C101): the QUESTION `planner_beats_cv` stood for is now ANSWERED — against the planner — at the PRIMARY tier, from banked data and with NO GPU.**
>
> ⚠️ **First, a scope correction to the block above:** `planner_beats_cv` is computed inside
> **`analyze_openloop`** (`planner_p2.py:621`, fn at `:555`) from `collect_openloop`'s
> `plan_wp`/`cv_wp` — **OPEN LOOP, 881 windows / 40 episodes / stride 8.** The banked
> `p2win_flagship-30k.pt` is the **CLOSED-loop** collection (221 win / 20 ep / stride 16). **Different
> tier, different windows, different episode count** ⇒ the banked path cannot reach that verdict, and
> **no open-loop CEM planner arm is banked anywhere** (confirmed at three probes including an
> exhaustive walk of every `.pt` in the repo — independently reproducing `JACK_IN_GATES.md` §3.1).
>
> ⛔ **But the published G4 compared planner vs HEAD, never vs CV — so "does the planner beat CV?" had
> never actually been asked.** Computed from banked data, **paired**, **[TIER T1 — PRIMARY]**:
>
> | | value |
> |---|---|
> | **planner − CV** | **+0.2585 m [+0.0869, +0.4309]**, CI-separated, **p(δ>0) = 0.9975** |
> | ⇒ | **the CEM planner is 35.8 % WORSE than constant velocity, closed-loop** |
> | **operative under TRUE actions − CV** | **−0.3151 m** ⇒ the WM rolls out *better* than CV when handed true actions |
>
> ⇒ ⭐⭐ **THE LOSS IS IN THE ACTION SEARCH, NOT IN THE WORLD MODEL.** The CEM cannot find actions that
> exploit a predictor that demonstrably works.
>
> ⛔ **AND IT LOSES ON THE FAMILY IT IS DESIGNED FOR.** Per family, never pooled:
> **LONGITUDINAL 1.9062 vs CV 1.6705 m**, speed error **0.9431 vs 0.7607 m/s**, bias **+0.2737 vs
> −0.0995 m/s**. The *lateral* loss its own scope note predicts; **the longitudinal loss it does not.**
> **TACTICAL** and **STRATEGIC** are genuine **N/A with reasons**: the CEM emits no manoeuvre class,
> and the cost carries **no route/goal term**. Distance-keeping/TTC uncomputable — no lead-agent track.
>
> ⚠️ **The OPEN-LOOP verdict remains UNDECIDED and still needs the re-drive** — the flip requirement
> above (−6.589 % against a −6.909 %…+5.877 % local envelope) is reproduced to 4 dp, and **no bound
> closes it**: the banned estimator gives **7 of 40 episodes weight exactly 0**, leaving those windows
> unconstrained by the published mean. ⏳ Its only missing input is the **4.70 GB val cache** — a **PI
> decision**, not an agent's.
> ⭐ **The CEM is now SEEDED** (`cem_seed`, default 0, `fa4b3d1`, 9 pinning tests), so the re-drive is
> reproducible; the previously "unbounded sampling component" is measured at **0.0193 % drift** on the
> closed-loop reproduction gate, with `cv` and `open_grnd` **bit-exact**.
> ⚠️ **Verdict inventory correction:** the artifact holds **14 boolean instances across 6 distinct
> names**, not five — the block above collapsed the 9 `beats_head` grid entries.
> Source: `…/Benchmarks & Eval/Implementation/incoming/2026-08-18-planner-beats-cv-redrive/`.

Reference points on the same pass: CV **0.8377** [0.6234, 1.0716] *(legacy 0.825)* · operative rollout with
**true** actions (the WM ceiling) **0.4271** [0.3675, 0.4871] open-loop *(legacy 0.452)* / **0.4063**
[0.3293, 0.4907] closed-loop *(legacy 0.424)*.

**Strata:** straight (634 windows, 72 %) planner **0.564** vs true-action 0.393 vs CV 0.439 vs head 3.297.
Curved (top-10 % curvature, 89) planner **2.114** vs true-action 0.484 vs CV 2.426 vs head 3.344.
✅ **These are NOT banned-estimator numbers** — MEASURED 2026-08-17 from the artifact: the stratum entries
carry no `ci95` and no estimator field, i.e. they are plain `.mean()` over the stratum, full-set by
construction on their own subset (same situation as the `bench.py` trivial bars in §6). They are
comparable to each other but **not** to the split-mean headline figures they sit beside — which is why
the stratum head (3.297 / 3.344) does not equal the headline head (3.150).

**The honest signature:** long-RMSE 1.41 / lat-RMSE 1.97 → **only 34 % of the 2 s squared error is
longitudinal; 66 % is lateral.** Speed-decoupled cross-track 0.445 m; speed bias +0.47 m/s. The planner
tracks its own minted `v_target` to **1.03 m/s** — *better than the GT log tracks it (1.54 m/s)*.
This is mechanism, not surprise: **the P2 cost has no lateral/route/goal term** (that is P3). The lateral
residual *is the measurement of what P3/P4 must add.*

**Robustness:** a 3×3 sweep of `w_c ∈ {0.05,0.1,0.2} × w_p ∈ {0.01,0.02,0.04}` (a 4× band) moves planner
ADE only **0.647 → 0.669 m (3.4 %)** and beats the head in **all 9** configs. G1 is not a tuning artifact.
⚠️ **SCOPE STAMP, added 2026-08-17 — this sweep is on an 8-EPISODE SUBSET, not the 40-episode val set**
(`weight_sensitivity.note`: *"8-ep subset; planner ADE@2s vs w_c,w_p; weights NOT selected on GT ADE"*),
which is why its head reads **3.1342** rather than the headline 3.1501. ✅ Its `beats_head_all` verdict is
**not** a banned-estimator verdict — it compares raw point values across a 4.8× gap — so it stands as
written. But the sweep was published without its `n` for three weeks; quote it as *"8 episodes"* or not
at all.

> 🟥 **RECONSTRUCTION RISK — P2 is uncommitted.** `planner_p2.py` exists only on `tanitad-eval`. It is the
> single strongest piece of evidence for the v3 direction and it is one pod-loss away from gone.

---

## 6. Cross-arm leaderboard — identical harness, identical 881 windows

> ⚠️ **ESTIMATOR DEFECT — CORRECTED 2026-07-20. The `± CI95` column below is NOT decision-grade.**
> This block was historically labelled *"8-split episode-disjoint jackknife"*. It is **neither a
> jackknife nor a valid SE**: `bench.py` draws 8 **independent random 20 % holdouts** from the same 40
> episodes and takes `1.96·std/√8` over overlapping estimates — Monte-Carlo CV, measuring
> **split-selection noise**, not model uncertainty. Measured **1.107–3.100× too narrow, median 1.499×**
> across **27 dumps = 25 distinct arms** *(two double-banked pairs — C126,
> `taniteval/results/dump_exclusions.json`)* — MEASURED 2026-07-25,
> `TanitAD Research Lab/Benchmarks & Evals/Implementation/incoming/2026-07-25-jack-blast-radius/jack_recompute.json`.
> *(The older **1.28–2.06×, median 1.51×** band was never wrong, only **under-sampled at 10 arms**: all
> 10 reproduce bit-for-bit against `Project Steering/CI_RECOMPUTE_2026-07-20.json`.)* Coverage
> simulation: naive **62.3 %** vs cluster-bootstrap **93.8 %** (target 93–97 %).
> **The `mean` column is ALSO defective, and that is the newer and larger finding.** It is a
> mean-of-split-means, so besides **compressing between-arm gaps** (rows 1–2: 0.006 m here vs
> **0.0443 m** on the full set) it **shifts the single-arm point estimate by −6.67 % to +11.69 %,
> bidirectionally — 11 inflated / 14 deflated over the 25 distinct arms (11/16 over dumps — C126), none flat.** No legacy point estimate may be
> assumed conservative, and no ranking may be read off two split-means.
>
> **Decision-grade intervals: `taniteval/ci.py` episode-cluster bootstrap** (2000 resamples over the 40
> val episodes); for two arms on the same windows use the **paired** form, never a quadrature
> combination. All 10 corrected intervals: `Project Steering/CI_RECOMPUTE_2026-07-20.json`.
>
> **UPDATE 2026-07-21 — rank 1 is now a THREE-WAY tie.** `refc-base-30k` (104.2 M) is paired-tied with
> `refc-xl-30k` on all three headline metrics: ADE Δ **+0.0013 [−0.0281, +0.0316]**, FDE Δ **−0.0030
> [−0.0619, +0.0584]**, miss Δ **+0.0000 [−0.0261, +0.0272]** — none separated (§4.3). The 1= slot is
> therefore held by a **263 M world model, a 252 M diffusion arm and a 104 M diffusion arm** that no
> paired test can order. base is also the cheapest tick in the table (21.8 ms fp32 p50).
>
> **Ranks 1 and 2 are a TIE, not an ordering** — paired Δ **+0.0443 m, CI95 [−0.0544, +0.1465]**,
> P(Δ>0) = 0.809, **not separated**. Ranks that DO survive the paired test: flagship > REF-B v2
> (+0.1642, [0.043, 0.285]) · flagship > REF-A (+2.6200, [2.0945, 3.2570]) · REF-C > REF-B v2
> (+0.1199, [0.0649, 0.1771]) · v1-30k > v1-19k (+0.1881, [0.1512, 0.2265]). Every `Beats CV` ✅ was
> re-verified and **holds**.

**RE-EMITTED 2026-07-26 under the corrected estimator** (from the 2026-07-25 blast-radius recompute).
The primary ADE column is now the **full-set
mean over all 881 windows** with its **episode-cluster bootstrap** CI95 (`taniteval/ci.py`, B = 2000,
resampling unit = the val episode); every ordering claim comes from the **paired** bootstrap on the same
windows, never from differencing two column values. The final column retains the superseded figure,
explicitly labelled **`legacy_split_mean ± overlapping_holdout_se` (DEPRECATED)** — kept rather than
deleted so every previously published number stays traceable. Sources: the per-row inline
`src:` drift pointers below (machine-checked by `tools/registry_lint.py`), cross-validated against
`…/incoming/2026-07-25-jack-blast-radius/jack_recompute.json` (27 dumps = 25 distinct arms recomputed from the raw
`windows_*.pt` dumps, dev-box CPU, no GPU). MEASURED.

> ⚠️ **THE ROW ORDER CHANGED — the rows were NOT shuffled, the ranking moved.** Recomputing all 27
> in-repo arms moves **10 of 27 positions** (dump-level ranking; 27 dumps = 25 distinct arms — C126) in the cross-arm ranking. Three of those order changes land
> inside *this* table, and each is a finding rather than a re-render:
> 1. **REF-C-XL and REF-C-base SWAP.** Legacy: base 0.4523 ahead of XL 0.4577. Full-set: **XL 0.4714
>    ahead of base 0.4728.** The paired delta **flips sign** — legacy `+0.0054` → true **−0.0013,
>    CI95 [−0.0316, +0.0281]**. Neither is separated, so **the 1= three-way tie stands**; what moved is
>    the sign of a non-significant gap, which is exactly why it must not be read as an ordering.
> 2. **`refb-10k` crosses the CV floor.** Legacy 0.8255 vs CV 0.8248 → ✗. Full-set 0.8372 vs CV 0.8377
>    → ✅. The paired bootstrap does **not** separate them, so the honest verdict is **TIE** — neither
>    the ✗ this table used to print nor the ✅ `LEADERBOARD.md` prints. The arm sits *between* the two
>    circulating CV floors (0.8248 split-mean / 0.8377 full-set), which is the whole reason the two
>    documents have been contradicting each other on this one row.
> 3. **Flagship v3enc is no longer "🟥 not evaluated"** — `driving_flagship-v3enc-10k.json` is in-repo
>    and gives 1.9654 [1.6556, 2.2859]. That row contradicted §1.4's own RESTART verdict; it now ranks,
>    which pushes REF-A/no-speed/v2 down one slot each. Ranks were renumbered accordingly (old 3–12 →
>    new 5–15); the `Beats CV` column is unchanged for every arm except `refb-10k`.
>
> ⚠️ **The three trivial bars are deliberately NOT re-emitted — they were never split-means.** MEASURED
> from the emitter: `bench.py:485-511` (`kinematic_floor` → `best_of_3_ade_0_2s`) and `bench.py:558`
> (`ctrv_ade`) both take a plain `.mean()` over all 881 windows. **Consequence, and it is not small:
> every legacy "clears the floor" verdict in this program compared a *split-mean* model number against a
> *full-set* floor** — an estimator mismatch, not a like-for-like test. Re-checked like-for-like on the
> full set: v1 (0.4271), REF-C-XL (0.4714) and REF-C-base (0.4728) still clear all three bars, but
> **REF-C-small no longer clears the CTRV oracle** (0.5261 vs 0.523; its legacy 0.5007 did). The CV row
> is the one floor that has both forms, and both are printed.

> ⛔ **DEPLOYMENT, stamped 2026-07-26: this table is the 40-EPISODE / 881-WINDOW val deployment, every
> row.** A second deployment now exists (600 episodes / 13,198 windows, §1.2a) and it is a **different and
> EASIER corpus** — CV floor 0.8377 → 0.6917. **Do not substitute a 600-episode number into this table**
> (v1 reads 0.4108 there, which is not an improvement on 0.4271, it is a different measurement), and do
> not compare any row here against any number measured on 600. n is **881 windows / 40 episode clusters**
> for every ranked row.

| Rank | Arm | TanitEval key | Step | Params | **ADE@2s — full-set mean [episode-cluster bootstrap CI95]** | FDE@2s | miss@2m | Beats CV | `legacy_split_mean ± overlapping_holdout_se` (DEPRECATED) |
|---:|---|---|---:|---:|---|---:|---:|:--:|---|
| **1=** | **Flagship v1 (speed+jerk) FINAL** | `flagship-30k` | 29 999 | 263.4 M | **0.4271** [0.3675, 0.4871] <!-- src: taniteval/results/driving_flagship-30k.json#headline.ade_0_2s.mean --> | 0.9075 | 0.0454 | ✅ sep | *0.4522 ± 0.0312* |
| **1=** | **REF-C-XL** (anchored diffusion) **FINAL** | `refc-xl-30k` | 29 999 | 251.9 M | **0.4714** [0.3896, 0.5556] <!-- src: taniteval/results/driving_refc-xl-30k.json#headline.ade_0_2s.mean --> | 1.0061 | 0.1419 | ✅ sep | *0.4577 ± 0.0572* |
| **1=** | **REF-C-base** (anchored diffusion) **FINAL** | `refc-base-30k` | 29 999 | **104.2 M** | **0.4728** [0.3835, 0.5699] <!-- src: taniteval/results/driving_refc-base-30k.json#headline.ade_0_2s.mean --> | 1.0031 | 0.1419 | ✅ sep | *0.4523 ± 0.0497* |
| 4 | **REF-C-small** (anchored diffusion) FINAL — SEPARATED 3rd rung of the REF-C ladder (§4.2) | `refc-small-30k` | 29 999 | **54.7 M** | **0.5261** [0.4295, 0.6262] | 1.1115 | 0.1714 | ✅ sep | *0.5007 ± 0.0671* |
| — | *best-of-3 kinematic floor* — full-set by construction (`bench.py:511`) | — | — | — | *0.5005* | — | — | — | *n/a — never went through the estimator* |
| — | *CTRV oracle* — full-set by construction (`bench.py:558`) | — | — | — | *0.523* | — | — | — | *n/a* |
| — | *no-vision ego-status ceiling* — full-set by construction | — | — | — | *0.5735* | — | — | — | *n/a* |
| 5 | **REF-B v2** (arch-v2) FINAL | `refb-v2-30k` | 29 999 | 271.6 M | **0.5913** [0.4766, 0.7131] <!-- src: taniteval/results/driving_refb-v2-30k.json#headline.ade_0_2s.mean --> | 1.2434 | 0.2066 | ✅ sep | *0.5921 ± 0.0685* |
| 6 | Flagship v1, 19 k relay | `flagship-speed` | 19 000 | 263.4 M | 0.6152 [0.5422, 0.6951] <!-- src: taniteval/results/driving_flagship-speed.json#headline.ade_0_2s.mean --> | 1.3168 | 0.1669 | ✅ sep | *0.6277 ± 0.0551* |
| 7 | REF-B v2 @20 k milestone | `refb-v2-20k` | 20 000 | 271.6 M | 0.6435 [0.5410, 0.7516] <!-- src: taniteval/results/driving_refb-v2-20k.json#headline.ade_0_2s.mean --> | 1.3218 | 0.2157 | ✅ sep | *0.6462 ± 0.0548* |
| 8 | REF-B speed | `refb-10k` | 10 000 | 262.8 M | 0.8372 [0.6753, 1.0218] <!-- src: taniteval/results/driving_refb-10k.json#headline.ade_0_2s.mean --> | 1.6964 | 0.2679 | ⚠️ **TIE** (flip) | *0.8255 ± 0.0992* |
| — | **Constant velocity (the floor)** | — | — | 0 | **0.8377** [0.6234, 1.0716] <!-- src: taniteval/results/driving_flagship-30k.json#floor_values.cv.ade_0_2s.value --> | 1.7406 | 0.3042 | — | *0.8248* |
| 9 | REF-B v1 | `refb` | 6 000 | 262.5 M | 0.8629 [0.6928, 1.0385] <!-- src: taniteval/results/driving_refb.json#headline.ade_0_2s.mean --> | 1.7351 | 0.3178 | ✗ | *0.8682 ± 0.0817* |
| 10 | **P2 CEM planner** over frozen v1 | `planner_p2` | (n/a) | 0 trained | ⛔ **THIS CELL WAS WRONG — CORRECTED 2026-08-16.** It read *"NOT RECOMPUTABLE — no raw JSON and no `windows_*.pt` in the repo"*. **Both are in-repo, at depth 6–8**, and the recompute is **CPU-only**. That stale absence claim is why this gate sat un-re-decided for **21 days** (classes **C69** — an absence asserted from a depth-bounded search — and **C70** — a blocker never revisited). ✅ **NOW MIGRATED AND RE-DECIDED:** `planner_p2.py` uses `episode_cluster_bootstrap` / `paired_episode_cluster_bootstrap`; the legacy value is kept beside it under `legacy_overlapping_holdout_se` with its `ci_width_ratio` and `point_estimate_shift_pct`. **NEITHER G1 NOR G4 FLIPS** (details in `…/incoming/2026-08-16-jack-in-gates/JACK_IN_GATES.md`). ⚠️ **THE ADE CELL STAYS BLANK ON PURPOSE — the open-loop CEM arm was never dumped per-window**, so this arm has *no* decision-grade point estimate; §5 states the flip requirement (−73.6 % vs a measured −6.9 %/+5.9 % envelope) and the ~400 s GPU that closes it. ⛔ **The `✗ Beats CV` in this row is ITSELF an un-re-decided banned verdict** (`planner_beats_cv`, banned on both sides) and its flip IS reachable — see §5. Treat it as **UNDECIDED**, not ✗. Every P2 number also carries an **unbounded unseeded-CEM sampling component** | — | — | ⚠️ **undecided** | *0.893 ± 0.114* |
| 11 | Flagship **v3enc** (RESTART, §1.4) | `flagship-v3enc-10k` | 10 000 | 272.9 M | 1.9654 [1.6556, 2.2859] <!-- src: taniteval/results/driving_flagship-v3enc-10k.json#headline.ade_0_2s.mean --> | 3.6084 | 0.6901 | ✗ | *2.1072 ± 0.2020* |
| 12 | REF-A DINOv2 4B | `refa-dinov2` | 29 999 | — | 2.1675 [1.9081, 2.4212] <!-- src: taniteval/results/driving_refa-dinov2.json#headline.ade_0_2s.mean --> | 3.2803 | 0.6129 | ✗ | *2.1322 ± 0.1821* |
| 13 | Flagship **no-speed** (ablation control) | `flagship-nospeed` | ~22 000 | 263.4 M | 3.0175 [2.5450, 3.5444] <!-- src: taniteval/results/driving_flagship-nospeed.json#headline.ade_0_2s.mean --> | 5.0282 | 0.7423 | ✗ | *2.9176 ± 0.3558* |
| 14 | REF-A dyn-in 4B | `refa-dynin-30k` | 29 999 | — | 3.0471 [2.4984, 3.6878] <!-- src: taniteval/results/driving_refa-dynin-30k.json#headline.ade_0_2s.mean --> | 4.7642 | 0.7412 | ✗ | *2.9196 ± 0.3937* |
| 15 | Flagship **v2** (killed) | `flagship-v2-6k` | 6 000 | 272.9 M | 5.9396 [4.3273, 7.6249] <!-- src: taniteval/results/driving_flagship-v2-6k.json#headline.ade_0_2s.mean --> | 12.4011 | 0.8524 | ✗ | *6.179 ± 1.2845* |
| — | Flagship v1 tactical **head** (not rollout) | `plan_flagship-30k` | 29 999 | — | **3.3839** [2.8336, 3.9722] <!-- src: TanitAD Research Lab/Benchmarks & Evals/Implementation/incoming/2026-08-16-jack-in-gates/raw/g1_g4_both_estimators.json#G1.arms.tactical_head.corrected_mean --> ⚠️ **the "🟥 no windows dump — legacy only" that stood here is REFUTED (2026-08-16):** `clwin_flagship-30k.pt`'s `plan_direct` **is** this arm — it reproduces the legacy 3.1501 ± 0.3472 **bit-exactly at 4 dp**, and its `full_set` mean is 3.3839. Same stale-absence class (**C69**/**C70**) as the P2 row above | — | — | ✗ | *3.38 (3.150 ± 0.347 in the P2 pass)* |

*Arms recomputed but not ranked here (same 881 windows; full table in `jack_recompute.json`):*
**v1.6** `flagship-v16-ab-ft` 0.4375 [0.3423, 0.5501] (legacy 0.4886 — the largest single-arm bias in the
program, **+11.69 %**; paired-TIED with v1, §1.4b) · **v4.1-10k** 0.8522 [0.7468, 0.9800] (legacy 0.8707)
· **v4.2-step4000** 0.9869 [0.8795, 1.1088] (legacy 1.0490) · the REF-C v1.2 family and the REF-A
milestone ladder. **Every one of these was previously published as a split-mean.**

**Two readings that matter:**
1. The **trained-encoder** arms occupy every slot above CV. The **frozen-encoder** arms occupy slots **12
   and 14** (slots 9 and 11 before the 2026-07-25 re-emission renumbered the table). That is H4, in one
   table — and it **survives the estimator correction**: REF-A's gap to v1 is a paired **+2.6200 m
   [+2.0945, +3.2570]**, separated by ~40× the largest measured bias.
2. The flagship's supervised **tactical head** (**3.3839** [2.8336, 3.9722]) is *worse than CV*
   (**0.8377**), while the same model's operative rollout is **0.4271 m** [0.3675, 0.4871]. **The head is
   a lossy readout of a good world model** — which is exactly what P2 exploits and what v3 is built on.
   ✅ **UPGRADED 2026-08-16/17 — this reading is now decision-grade on BOTH sides.** The caveat that stood
   here (*"both sides are still legacy statistics … `plan_flagship-30k` has no windows dump, and P2 is
   un-recomputable"*) was **wrong on both counts**: the head's windows are in `clwin_flagship-30k.pt`
   (`plan_direct`) and the rollout's are in `taniteval/results/windows_flagship-30k.pt`. The head/rollout
   ratio is **7.92×** on full-set means (legacy 6.96×) — the correction *widens* it. ⚠️ The one thing here
   that remains un-recomputable is the **P2 planner arm**, which this reading does not depend on.
3. **Ranks 1–2 tie on accuracy, so latency is the tiebreaker — and it is not close.** Measured
   2026-07-20 on one A40, batch 1, identical precision flags. ⛔ **UNRESOLVED SOURCE (2026-08-03).** This reading cited a wildcard, which names no file — and the figures below are **not in any committed artifact**, so it cannot simply be repointed. MEASURED 2026-08-03, `plan_step.p50_ms` in the committed files: `taniteval/results/eff_flagship-30k.json` → **97.32 / 97.70 / 123.83** and `taniteval/results/eff_refc-xl-30k.json` → **44.06 / 27.78 / 21.00** (fp32/tf32/amp16). ⇒ **neither** triple below matches its own artifact, which extends **R14** (that row had REF-C's fp32/tf32 as agreeing; amp16 is 26.12 vs **21.00**). ⛔ **Do not re-cite these six figures** — re-measure on an idle A40, or restate from the committed JSONs. The ranking they support is unaffected:
   flagship planning tick **103.42 / 93.76 / 104.49 ms** (fp32/tf32/amp16) vs REF-C **44.28 / 27.84 /
   26.12 ms** — **2.3–4.0× faster**, and REF-C **meets the 10 Hz budget at p99 in all three precisions
   while the flagship misses in all three**. REF-C does **1.75× the FLOPs** (702 vs 402 GFLOPs) and is
   still faster because it achieves **15.9–25.2 TFLOPs vs 3.7–4.3**: the flagship's 20-step sequential
   rollout is **launch/serialisation-bound**, not arithmetic-bound. ⚠️ Direction reverses for *batched*
   throughput (flagship 34.8 vs REF-C 29.9 windows/s @ batch 32) — REF-C wins latency, the flagship wins
   bulk eval. See §1.2 for the two-tick definition and the retracted "11.16 ms" framing. ⚠️ These three
   latency figures conflict with the committed `taniteval/results/eff_flagship-30k.json` and `taniteval/results/eff_refc-xl-30k.json` (and so does the REF-C row — see the UNRESOLVED-SOURCE note at reading 3) — see **R14**.
4. **The 1= tie is not a tie on driving — and latency is no longer the only separator.** MEASURED
   2026-07-21, TanitEval v2 tier-0 over these same 881 windows (`taniteval/results/driving_refc-xl-30k.json`, `taniteval/results/driving_refc-base-30k.json` and `taniteval/results/driving_flagship-30k.json`, key `vs_floor_paired.cv.long_abs_2s_m` — all three re-read 2026-08-03, exact, `estimator paired_episode_cluster_bootstrap`;
   `Benchmarks & Eval/LEADERBOARD.md` §2). Splitting the 2 s residual on the GT path tangent:
   **REF-C-XL beats CV along-track by +0.2170 [+0.0584, +0.3783] and REF-C-base by +0.2300
   [+0.0773, +0.3816], both CI-separated — while flagship v1's along-track win is +0.2543
   [−0.0278, +0.5304] and is NOT separated.** All three separate on cross-track. **Among its own rank
   tier the flagship is the only arm with no CI-separated longitudinal competency**; its entire
   separated advantage over CV is lateral (+0.7720 [+0.4166, +1.1914]). Two further reads a single ADE
   column hid: **(a)** every one of the 14 arms with a window dump is CI-separated *against* the
   hold-v0 floor on the 639 longitudinally steady windows (flagship v1 **−0.2122 [−0.2778, −0.1443]**,
   i.e. 2.0× worse than doing nothing) while winning brake/accel — cruise quality and transient
   response point in opposite directions program-wide; **(b)** `flagship-v16-ab-ft` (§1.4b), an ADE tie
   with v1, is the **only arm in the program whose speed MAE beats CV with a separated interval**
   (+0.0785 [+0.0066, +0.1516]) and it paid for that laterally (cross 0.423 vs v1's 0.237,
   path-geometry 0.204 vs 0.111, κ-sign 0.865 vs 0.954). §1.4b's "unfreezing changed nothing
   measurable" is exact **on ADE** and wrong in both directions on the split: unfreezing **traded
   lateral geometry for longitudinal tracking**.
5. **Closed-loop was measured on an EXTERNAL simulator — but the REF-C numbers are RECONSTRUCTION-OOD
   confounded (§4.4, RETRACTION_LOG C6).** AlpaSim NuRec (n=12, 2026-07-22): REF-C-base 33 % at-fault /
   6-of-12 pass, XL 5-of-12 — **but REF-C's open-loop ADE *on the reconstructions* is 1.52, 3.21× its
   real-footage 0.4728**, so those rates measure model × reconstruction-fidelity, not the model. What
   survives: **base ≥ XL ordering** (score 0.345 vs 0.246, same OOD both), and — the ONLY admissible
   reading of the v1 scene — **v1 does drive closed-loop at all via its tactical policy** (`01d503d4`
   collision-free, PASS score 0.699, rollout `71f9740c`).
   ⚠️ **CORRECTED 2026-07-25 — do NOT quote that scene as "v1 beats REF-C".** The n=1 framing
   ("the one scene all three REF-C variants crash") was a **lucky scene** and is **retracted**
   (`RETRACTION_LOG` C7). It reverses under power, twice, on independent instruments:
   **n=12 paired AlpaSim** — REF-C base vs flagship v1 pass **8/12 vs 2/12**, score 0.496 vs 0.066,
   paired Δ **−0.430 [−0.646, −0.215]**, sign-test 8-0 (p = 0.008), collisions TIED; and
   **n=40 real-footage low-OOD** (1.02–1.20× OOD, ≪ NuRec's 3.2×) — ADE@2s **0.564 [.452,.676] vs
   1.488 [1.329,1.647]**, departure-rate 0.0134 vs 0.0318 (§4.4, LEADERBOARD §5.5).
   **Standing closed-loop ordering: REF-C base > flagship v1, triple-confirmed.** v1's deficit is
   **longitudinal, not lane-keeping**; its tactical head is a high-deviation planner
   (plan_dev 1.12 vs 0.34) → offroad, not collision.

---

## 7. Reconstruction-gap register — what would block a rebuild today

| # | Gap | Severity | Where the only copy lives | Fix |
|---|---|---|---|---|
| R1 | 🟠 **RE-OPENED 2026-07-20 (I closed this prematurely — on file *presence*, not file *identity*).** The code is rescued, but the registry named the **wrong file** as the as-trained artifact. The trained arm (0.5921, **271,619,880 / tactical 30,270,742**) is reproduced by **`refb_v3.py`**, NOT `refb_v4.py`. The two differ by exactly **Δ255 params** in the tactical brain = `LayerNorm(128)`'s 256 params minus v4's 1-param gate; their **only** difference is the H19 prior mechanism. *Independently reproduced: v3 271,090,974 / tac 30,266,638 vs v4 271,090,719 / tac 30,266,383 — Δ255 exactly, on a config missing two aux flags so neither hits the absolute figure; the exact match to 271,619,880 is the wiring-comparison agent's measurement.* **So the as-trained REF-B v2 used the LayerNorm-pinned prior** — a scaler now on the never-worked list (it pins ‖prior‖ at √N instead of bounding it), which makes v4 an untrained *improvement*, not the artifact | 🟠 high | in-repo: `stack/experiments/refb-v2/{refb_v3.py,refb_v4.py,refb_train_v4.py,launch_v2.sh}` | point reproduction at **`refb_v3.py`**; record v4 explicitly as the later untrained successor so nobody rebuilds the wrong arm |
| R2 | ✅ **CLOSED 2026-07-20.** TanitEval vendored — **68 files tracked** incl. `registry.py`, `bench.py`, `closedloop.py`, `refc_eval.py`, `hierarchy.py`, `plan_fan.py`, `ci.py`, `efficiency.py` | — | in-repo: `taniteval/` | done |
| R3 | ✅ **CLOSED 2026-07-20.** P2 planner vendored | — | in-repo: `taniteval/taniteval/planner_p2.py` | done |
| R4 | **Flagship v1 `--jerk-weight` / `--aux-accel` missing from the committed trainer** — the deployed model is not byte-rebuildable from HEAD | 🟠 high | `tanitad-pod2:/workspace/TanitAD/stack/scripts/train_flagship4b.py` (shows `M`) | commit the pod2 diff |
| R5 | ✅ **CLOSED 2026-07-21.** `Benchmarks & Eval/LEADERBOARD.md` rewritten from §6 with units labelled on every column (**metric-BEV `ade_0_2s`, m**); the camera-frame ADE@1s @27 k gate ladder is retained but demoted to a clearly-labelled historical section (§8) so it cannot be read as current. Added: the TanitEval v2 **tier-0 driving-capability** tables (along/cross split, speed MAE vs hold-v0, cruise vs transient, heading by curvature, κ-sign) for **all 14 arms with a window dump**, plus the 04b latency column. Regenerable offline: `python -m taniteval.runner driving-all` → `python -m taniteval.driving --leaderboard` | — | in-repo: `Benchmarks & Eval/LEADERBOARD.md`, `taniteval/taniteval/driving.py`, `taniteval/results/driving_*.json` | done |
| R14 | **Two primary sources disagree on the flagship's planning tick.** §6 reading 3 quotes **103.42 / 93.76 / 104.49 ms** (fp32/tf32/amp16, "measured 2026-07-20, `taniteval/results/eff_*.json`"); the committed `eff_flagship-30k.json` says **97.32 / 97.70 / 123.83**, its own kept replicate says **97.13** fp32, and `eff_repeatability.json` (5 clean reps, exclusive GPU) says **99.03–100.05** p50 — three values, none matching §6. REF-C-XL's fp32/tf32 agree across both (44.28≈44.06, 27.84≈27.78) but amp16 does not (**26.12 vs 21.00**). The two sets were evidently taken in different sessions and only one survived into the repo. **No conclusion changes** (REF-C is 2.2–4.6× faster; the flagship misses 10 Hz at p99 in all three precisions in every version) — but a prose figure and its cited artifact must not disagree | 🟡 medium | in-repo artifacts + this table | one reconciliation pass: re-measure on an idle A40 or restate §6 from the committed JSONs. `LEADERBOARD.md` §5 currently quotes the artifact and flags the conflict |
| R6 | **`gate-eval` skill targets a dead run** (`p0-sB01-realmix`, frozen since 2026-07-12 @ step 28,600) | 🟡 medium | `.claude/skills/gate-eval/SKILL.md` | retarget to the live arm |
| R7 | **REF-C three-size scaling study never ran** — 🟡 **middle rung now training** (`base` measured 104,191,577 and launched 2026-07-20, §4.3); `small` still only smoked, and the `base` run carries a **scale/label confound** (v2.1 labels vs XL's v1) | 🟡 medium | n/a | let `base` finish + evaluate; then either add a label-controlled arm or state the confound wherever the ladder is quoted |
| R8 | **REF-A I-JEPA canonical-val result is leak-contaminated** (80 % of val in its train set) | 🟡 medium | flagged in `taniteval/registry.py` | 🟥 **REMEDIATION CORRECTED 2026-07-28 — this cell used to read "re-evaluate on the `f1b378` val", which prescribed the 77.5 %-LEAKED split as the cure for a leak.** Re-evaluate on the **content-verified clean** `physicalai-val-0c5f7dac3b11` (0/40 and 0/600 by sha256 of raw `poses` and `frames_u8`, 2026-07-28). ✅ **ALL FOUR SITES CLOSED 2026-07-28** (`…/incoming/2026-07-28-leaky-cache-audit/`): the **source** `taniteval/registry.py:85-97` now names `0c5f7dac3b11` and records why (taniteval 773 passed); `Paper/TANITAD_PAPER.md` §7.2 corrected — ⚠️ **that paper contradicted itself, since its own §5 already recorded the 78 % overlap AND that the harness "refuses it in code"**; `DOC_CORRECTION_SWEEP.md` corrected with its superseded wording preserved. **§2.2 is deliberately NOT reworded** — it *quotes* the defective source, so the quote stands and carries an inline ⛔. ⇒ **One `note=` string propagated into four documents because each inherited the phrase instead of checking the artifact.** |
| R9 | **REF-B rev2, `refa-4brain-speedyaw-30k`** have no eval record | 🟢 low | n/a | either evaluate or mark explicitly superseded |
| R10 | **`tanitad-pod4:/workspace/rescue/experiments/refb-speed-30k/ckpt_prepatch_step8500.pt` is misnamed** — it is step 10,000 and byte-identical to `ckpt.pt` | 🟢 low | ⚠️ **host corrected 2026-08-03: NOT "pod1".** The originating pod (`tanitad-pod`) refuses connections; the only reachable copy is `tanitad-pod4:/workspace/rescue/experiments/refb-speed-30k/` (MEASURED, read-only `ls`, both files 3 153 889 214 B) | rename — ⛔ **but not while pod4 is training**; and this arm has **no HF copy**, so the rename must not be a move that risks the only copy |
| R11 | ~~`combined_tick_harness.py` is not in HEAD~~ ✅ **NOT A GAP — retracted within the hour it was written 2026-07-20.** The harness and its raw JSONs **are** tracked: `Production & Optimization/Implementation/combined_tick/{combined_tick_harness.py, combined_tick_20260718.json, vram_fp16/fp32_20260718.json}`. I asserted the gap from `REPO_TRIAGE_2026-07-20.md`, which was written **before** this session's merges landed, instead of checking `git ls-files` — the exact prose-over-primary-source failure this document exists to prevent. Kept visible as a worked example, not deleted | — | in-repo | ⚠️ `REPO_TRIAGE_2026-07-20.md` is now stale on this point and should be date-stamped or retired |
| R12 | ✅ **CLOSED 2026-07-21 — measured.** The planning tick now has an optimised variant and **the 10 Hz miss is resolved**: composed **18.75 ms p50 / 18.76 p99 = 53.3 Hz**, 5.35× (§1.2). ⚠️ **Four predictions written into this row on 07-20 were REFUTED by the measurement** — recorded rather than deleted, because the pattern is the lesson: (1) *"capturing all 20 steps in ONE graph should beat 2.57×"* — **no**, whole-rollout capture equals per-step capture to **7.7 µs/step** (57.18 vs 57.33 ms); inter-step CPU round-trips were **never** the cost, and a constrained runtime that can only capture one step loses **0.3 %**; (2) tick-level gain is **1.75×**, not 2.57× — 2.57× was a *stage* figure and stage speedups do not equal tick speedups; (3) `torch.compile(reduce-overhead)` **wins on Linux** (52.89) though it failed on Windows; (4) levers are **sequenced, not additive** — capture first, everything else is worth ~1.0× before it | — | `taniteval/results/eff_levers_flagship-30k.json`, `taniteval/taniteval/efficiency.py`, `Production & Optimization/Research/2026-07-20-flagship-v1-inference-levers-measured.md` | done |
| R13 | **Three code sites were escalated as CUDA-graph "prerequisites" and are NOT** — capture succeeded with zero build errors and **exact** equivalence despite ~38 allocating `torch.cat`s (`metric_dynamics.py:241-242`) and a per-call mask rebuild (`predictor.py:112`), because allocations *inside* a capture come from the graph's own private memory pool. They remain real waste (L7's 2 discarded horizon heads = ~252 MB/tick of needless DRAM reads) and matter on a bandwidth-bound Jetson, but they **never blocked anything** | 🟢 low | in-repo | treat as an efficiency cleanup, not a blocker; the "static-address" rule applies to tensors crossing the capture boundary, not to internal allocation |
| R15 | **`dynenc-branchB` trained ckpt (step 40000, md5 `a0d7e7c1…`) has no HF backup** — the gated `Sayood/tanitad-dynenc-branchB` push was **classifier-blocked** (pod3 has no HF auth; credential-move refused). Arch/trainer/eval are in-repo (`stack/tanitad/models/dynamics_encoder.py`, `train_dynamics_encoder.py`, `run_branchb_transfer.py`), so the recipe is rebuildable, but the exact trained weights (the evidence behind the §10 FAIL) live on **pod3 + MooseFS only** | 🟡 medium | `tanitad-pod3:/workspace/experiments/dynenc-branchB/ckpt.pt` (durable MooseFS, dd-verified) | Sayed/user authorizes HF token handling, or push from an HF-auth box (`push_ckpt.py` precedent). Failed-arm evidence, so lower urgency than a deployed model — but still one pod-loss from gone (§10) |

---

## 8. Decision log — the *why* behind every row above

Chronological. IDs `D-0xx` reference `DECISIONS.md`; `D-Axx` are lineage decisions recorded here because
they were made in the operator loop and never got an ADR.

| # | Date | Decision | Rationale | Evidence | Superseded / affected |
|---|---|---|---|---|---|
| **D-003** | 07-05 | Main track = from-scratch 4-brain latent world model; **frozen-encoder is a comparison arm, not a hedge to adopt** | Every component individually validated in ALPS-4B or externally (LAW, IDOL, V-JEPA-2-AC); the from-scratch arm is what makes the data-efficiency claim disruptive | ALPS-4B assets A1–A10 | Created the flagship / REF-A split that everything below reads against |
| **D-008** | 07-05 | Model scale **≥ 250 M**; H15 imagination promoted into Phase 0 | A scale where hierarchy is expressible and Orin/Thor is still reachable | — | Fixed the ~261 M budget every arm is matched to |
| **D-009** | 07-06 | **Real camera data first**; toy demoted to CI fixture | Toy proofs don't transfer; comma2k19 gives real actions at zero annotation cost | — | `base250cam` becomes primary; later PhysicalAI-AV |
| **D-015** | 07-06 | Encoder input = **3 RGB frames at 100 ms spacing, channel-stacked (9 ch, 256 px)** | Acceleration and curvature become observable *inside one encoder input* | — | The `[T,9,256,256]` contract every arm shares |
| **D-027** | 07-10 | **K-step rollout loss** (`rollout_k=4`) for all post-30k training | Multistep-as-augmentation (2512.24497) | K-step bake-off probe | v1 runs at k=4; v2/v3enc raise it to 12 |
| **D-A1** | 07-11 | **REF-B rev2**: strategic becomes a real `d384×4` transformer with per-window nav commands + its own route CE | **A defect, not an upgrade** — the strategic head had been training on a constant `follow` | `refb_labels.nav_command` derivation over 15–25 s of future heading | `e616b23` → `38cf9ca`; the strategic block all later arms inherit |
| **D-A2** | 07-13/14 | **The 3-arm parity design**: flagship / REF-A / REF-B, one pod each, on the *identical* 2,376-ep set | Only strict same-data parity makes the encoder axis (H4) and the hierarchy axis (H1/D4) causally readable. Each arm isolates exactly one thing | parity key `e438721ae894` + skip-hash `f09e44db`; `refb_pipeline.sh` **refuses to launch** unless the build reproduces the key | Every comparison in §6 depends on this |
| **⭐ D-A3** | **07-14** | **`v0` (current speed) as the 3rd action channel** — and **restart all three arms from scratch** to get it | Actions are *derivatives* `[steer, accel]`; absolute displacement needs `v0`, which a frozen encoder cannot recover from pixels. The models were being asked to integrate without an initial condition | Validated **in isolation before committing the retrain**: REF-A operative fwd-ADE **3.73 → 0.83 m**, speed-decodability **R² 0.61 → 0.965**. Later confirmed causally: flagship no-speed **2.918** vs speed **0.452** on identical data/arch, paired A/B **+2.21 m [2.04, 2.39]**, win-rate 83.8 % | Voided all pre-07-14 REF-A numbers (the 14.2/17.0/20.2/7.6 m spread); created `flagship4b-speedjerk-30k`, `refa-plus-speed-30k`, `refb-speed-30k`; archived to `stack/experiments/reset-speed4b/`. **`SPEED_SCALE = 10.0` is a hard contract** |
| **D-A4** | 07-14 | REF-A given the **full 4 brains by hand** (`--four-brain`) | Without it, REF-A vs flagship confounds *encoder* with *hierarchy*. With it, the two differ in exactly two things (encoder, SIGReg target) | CPU-smoke-validated before launch; `refa4b_config()` returns the identical `StackConfig` | Makes `refa-*-4brain-*` the only fair REF-A arms |
| **⭐ D-A5** | 07-17→19 | **REF-A accepted as a frozen-encoder REFERENCE — H4 closes negative** | The ceiling is **capability, not overfitting**: the milestone curve is monotonically *improving* (5 k 3.755 → 15 k 3.694 → 20 k 3.016 → 30 k **2.920**, best is last). Held-out error never rises. Every remedy was tried — speed input, yaw input, dyn-input `[v0,yr0]`, ego-dropout, temporal adapter, 4 brains, I-JEPA features — and it still plateaus above CV | dyn-in **3.0471** [2.4984, 3.6878] vs flagship **0.4271** [0.3675, 0.4871] (full-set, decision-grade); paired win-rate 95.9 %, Δ **+2.62 m [+2.0945, +3.2570]** (paired episode-cluster bootstrap, §6); train fwd-ADE 0.65 → held-out 2.92 (4.5× gap); pre-fix ablation `vision_use` 3.4 % → "a dynamics integrator". ⛔ **ESTIMATOR CORRECTED 2026-08-17** — this row published *2.9196 ± 0.394 vs 0.4522* and *CI [2.447, 2.798]*, all `overlapping_holdout_se`; the paired interval was **3.31× too narrow**. ✅ **The H4 verdict is untouched and in fact strengthens** (the gap widens 2.467 → 2.620 m on full-set means). *Superseded, kept visible: 2.9196 ± 0.394 · 0.4522 · [2.447, 2.798].* | A clean publishable negative. Motivates the trained encoder. Ends the REF-A retrain line; anchored-decoder retrain dropped |
| **D-030** | 07-18 | **REF-C redesigned** to a DiffusionDrive anchored truncated-diffusion decoder + a 3-size scaling study (55/104/252 M) | The 2022-era tiny-TCP GRU was not a fair modern reference. Anchored multimodal decoding is the published standard and directly tests H19 (maneuver→anchor graft). FPS not k-means because ~74 % of the data is straight | REF-C-XL @16 k = **0.5645** — 2nd of the trained-encoder arms, beats CV in all three speed terciles | `6025769`, `36d979f`, `7e9c402`. ⚠️ **The scaling study itself was never run — only XL exists (§4.2, OPEN)** |
| **D-032** | 07-18 | **Milestone checkpoints at 5 k/15 k/20 k/30 k** instead of overwriting `ckpt.pt` | No earlier checkpoint survived for re-gating, overfitting curves, or lineage forensics | The REF-A overfitting-vs-ceiling verdict (D-A5) is **only possible because of this** | `b298cef`, `6808c2d`. Costs disk — and pod2's 98 %-full overlay is what killed v3enc's first attempt |
| **D-A6** | 07-17 | **flagship-v2: ten levers at once** (six named in the directive, ten set) | The 30 k flagship had three named weaknesses: high-speed longitudinal overshoot, a command-echo strategic head (`route_skill_vs_chance = 0.0`), and an encoder redundantly re-encoding ego dynamics (`vision_use` ~12 %). Each lever targets one | Every lever individually motivated by an H25/H26 measurement | `f583bb4`, `b8d3fc8`; run `flagship4b-v2-30k` |
| **⭐ D-031** | **07-19** | **Kill flagship-v2 at 7.8 k; do not grind it to 30 k** | The 6 k number (6.18 m) alone would *not* justify killing — it was correctly diagnosed as **mechanism-A**: the levers removed the kinematic speed shortcut **by design** (encoder speed-probe R² 0.30 vs v1's 0.86). **The decisive read was the rate of learning, not the level:** the same-step v2/v1 forward-consistency ratio *widened* 1.51 → 4.33; the power-law exponent was **−0.50 vs v1's −0.84**; v1 reached v2's 7.5 k value at **step ~250**. Projection to 30 k: 9× worse for the same 4 days of A40 | `flagshipv2-6k-diagnostic.md`; per-lever telemetry otherwise healthy (no NaN, no gnorm spike, anchored decoder converging) → **the failure was simultaneity, not any single lever** | `flagship4b-v3enc-30k` |
| **D-A7** | 07-19 | **v3enc restart with STAGED levers** | Keep every *decode-side* lever from step 0 (they were healthy); soften and time-stage only the four *encoder-grounding* levers: decorr off until 10 k then 0.02, rollout-k 4→8→12, invdyn_gradscale 0.25→**0.5**, fa_dropout 0.3→**0.15** | The diagnostic isolated the encoder-grounding group as the optimization burden | `a01ad24`; `--staged-levers`. **Pre-registered falsifier:** no improvement in same-step forward-consistency vs v1 at 10 k → restart again |
| **D-A8** | 07-19 | **Acceptance gate for v3enc should be the OOD panel, not in-distribution** | v1 already passes in-distribution (0.427 vs floor 0.523) but fails OOD (comma 0.849 vs floor 0.372, 17.5 % win-rate). Optimizing the passed gate teaches nothing | the OOD panel | Proposed target: **≥ 35 %** win-rate vs the comma floor |
| **⭐ D-033** | **07-19** | **v3 pivot: hierarchical world-model PLANNING. Supervised heads demote to proposal priors** | Three measured pathologies all trace to head-supervision: longitudinal mean-regression (REF-A 94 % longitudinal, flagship high-speed the only above-floor stratum), a degenerate strategic seam (`route_skill_vs_chance` 0.0 — pure command echo), and an actively **harmful** intent→operative seam (cos vs-none **−0.238**). Making target-speed and mode-switching a **planning cost** instead of a head fixes all three at once | **P2 passed both decisive gates at zero training cost — and BOTH VERDICTS SURVIVE the estimator correction (2026-08-16/17).** ⛔ **The numbers this row published were `overlapping_holdout_se`, the BANNED estimator, and it was DECIDING both gates.** ✅ **Neither flips.** Decision-grade (episode-cluster bootstrap; §5 for the full table): **G4 closed-loop 0.9799 [0.7456, 1.2312] vs threshold 1.7318 → PASS, CI-separated**, and ⭐ **the first-ever PAIRED form −0.7375 [−0.9362, −0.5295], p(δ>0) = 0.0000, n = 221 win / 20 ep — strictly stronger than the two-interval claim it replaces**, ⇒ **42.9 % less drift**; **divergence 7.24 % [2.25 %, 14.09 %] vs 23.50 %** ⇒ 3.2× fewer. **G1: head 3.3839 [2.8336, 3.9722]; the planner arm was never dumped per-window ⇒ the re-decision is PARTIAL** — sign and separation hold, magnitude pending ~400 s GPU; a flip would need a **−73.6 %** error against a measured **−6.9 % to +5.9 %** envelope. ⚠️ **Carry with these numbers:** point estimates moved **−6.9 % to +6.8 %, bidirectional within one artifact**; intervals were **1.17×–2.17× too narrow**; the **divergence rate — the safety-shaped number — by +20.3 %**; the **G4 threshold itself was a legacy heldout mean 2.69 % LOW (1.6852 vs 1.7318), so the old gate was HARDER than the honest one**; and the banned statistic gave **7 of 40 val episodes weight exactly 0** (**C73**). ⚠️ **`planner_beats_cv` is a THIRD verdict on this path, still UNDECIDED, and its flip IS reachable** (§5). ⚠️ **Unseeded CEM** ⇒ every P2 figure carries an unbounded sampling component. *Superseded, kept visible: G1 0.893 ± 0.114 vs head 3.150, Δ +2.257 ± 0.329, "72 % reduction"; G4 1.038 ± 0.202 vs 1.685 ± 0.098, "38 % less drift"; divergence 8.7 % vs 22.2 %, "2.5× fewer".* Weight-sweep robust across a 4× band (0.647→0.669, wins all 9) — ⚠️ **on an 8-EPISODE subset**, not banned-estimator-decided | `V3_HIERARCHICAL_PLANNING_DESIGN.md` + `V3_GOAL_VOCABULARY_V1.md` (frozen). v1 remains the operative arm. Sayed's framing: v3 = the **original DINO-WM recipe** (frozen encoder + feature-prediction of action-consequences, **no supervised head**) + CEM/diffusion/MPC planner |
| **D-A9** | 07-19 | **VTARGET moved strategic → tactical** | P2 measured that the planner tracks its minted `v_target` to **1.03 m/s** — *better than the GT log tracks it (1.54 m/s)*. The longitudinal target is a **control-rate** quantity that must be re-derived faster than the strategic cadence (20 ticks); leaving it at strategic starves the cost function between updates | P2 §2.3 + §5.2; strategic route decode remains at the strategic level | `V3_GOAL_VOCABULARY_V1.md`. ⚠️ The exact vocabulary-level wording should be read from that doc before implementation — this row records *that* it moved and *why* |
| **D-A10** | 07-19 | **P2's residual is 66 % lateral — that is the P3/P4 scope, not a failure** | P2's cost is longitudinal + comfort + progress **only**; it carries no lateral/route/goal term by design. So it nails longitudinal and defaults laterally to the smoothest option. Curved-window error 2.114 m *is* the measured cost-of-no-lateral-goal | long-RMSE 1.41 / lat-RMSE 1.97; speed-decoupled cross-track 0.445 m; true actions reach 0.484 on the same curved windows | P3 = strategic lateral goal in the cost; P4 = goal-conditioned tactical predictor to lift the WM from imitation-era to planning-grade |
| **D-A11** | 07-20 | **Cosmos-Reason1-7B chosen as the dataset VLM labeler; Cosmos3 is not a labeler** | Byte-pull gating check (2026-07-20): Cosmos3-Nano/Super (OpenMDW 1.1 omnimodel, commercial-OK), Cosmos-Reason1-7B and Reason2-32B are **ungated**; only Reason2-2B/8B are gated. The pilot verdict then separated *serving* from *labeling*: Cosmos3 needs `vllm-omni`/`sglang` rather than vanilla vLLM and did not behave as a labeler | commit **`547c8ec`** "dataset: VLM pilot verdict — Cosmos-Reason1-7B for labeling, Cosmos3 is not a labeler"; pilot artifacts in `TanitAD Research Lab/Data Engineering/` | ⚠️ Sayed had earlier asked for **Cosmos3 for the dataset**; the pilot changed the answer. Every VLM label maps onto the frozen `V3_GOAL_VOCABULARY_V1` |

### 8.1 Open questions this log deliberately does not close

1. **REF-C scale (§4.2/§4.3).** `base` (104,191,577 — measured) is **training since 2026-07-20**;
   `small` is still a 150-step smoke. And `base` runs **v2.1** route labels while XL ran **v1**, so the
   first medium-vs-XL number conflates **scale with labels** — a clean rung needs a label-controlled
   arm. The "where does bigger help vs overfit" claim D-030 commissioned stays **unsupported** until
   §4.3 is evaluated. 🟡
2. **v3enc has no result.** Every statement about staged levers working is a hypothesis with a
   pre-registered falsifier, not a finding. 🟥
3. **Closed-loop is self-referential — PARTLY UNBLOCKED 2026-07-22, but the first external run is
   reconstruction-OOD confounded.** The imagination-in-the-loop harness uses the world model as both
   estimator and simulator. The external cure **ran** (AlpaSim NuRec, n=12, REF-C base+XL, §4.4) — but the
   open-loop-on-reconstructions control shows REF-C is fed **3.21×-OOD** input (open-loop ADE 1.52 vs
   real-footage 0.4728), so the failure rates confound model with reconstruction-fidelity (RETRACTION_LOG
   C6). What survives: **base ≥ XL ordering**, and that **v1 drives closed-loop at all** (`01d503d4`
   collision-free, n=1, §4.4). ⚠️ **UPDATED 2026-07-25 — the OOD confound is now RESOLVED and the n=1
   v1-vs-REF-C reading is RETRACTED (C7).** The real-footage low-OOD instrument eliminated the
   reconstruction confound by construction (on-policy OOD **1.02–1.19×** vs NuRec's 3.2–3.75×; Δ=0
   open-loop ADE 0.4045 reproduces the real level) and at **n=40** gives **REF-C base > flagship v1**
   (ADE@2s 0.564 vs 1.488) — the same ordering as the n=12 paired AlpaSim run (8/12 vs 2/12), so it is
   **not** a reconstruction artifact. Still open: the low-OOD instrument is **map/agent-free** → it emits
   drift/lane-departure but **never off-road/collision** (those need reactive agents = a sim = OOD); that
   gap is ~fundamental until a lower-OOD *reactive* renderer exists. CARLA pixels remain host-blocked.
   D5/D6 remain 🟡.
4. **D2/D3 gate evidence is stale** — measured at step 27 k on the *pre-reset* `p0-sB01-realmix` run, in
   camera-frame units, and never re-gated after the speed reset.
5. **VTARGET's exact placement in the frozen goal vocabulary** should be read from
   `V3_GOAL_VOCABULARY_V1.md` before implementation (D-A9). ⚠️
6. **Supervised-IDM does not transfer cross-domain (2026-07-22 finding — not a model row).** A 2.9 M
   inverse-dynamics head reaches PhysicalAI held-out speed R² **0.930** but **fails cross-domain** —
   comma2k19 speed R² 0.657 / yaw R² 0.000, and even same-corpus **rig-B speed R² −2.4654** (ADE ratio
   2.40 / 4.01; both FAIL the cross-domain >0.9 gate).

   ⛔ **CORRECTED 2026-08-03 — do NOT quote "0.930 → −2.465" as the cross-rig drop.** Those two
   numbers come from **two different experiments**: 0.930 is the *held-out* read of one run, while
   −2.4654 is the *cross-rig* read of another, **whose own within-rig baseline is +0.7863**. The
   honest cross-rig pair is therefore **+0.7863 → −2.4654**; pairing it with 0.930 borrows a
   baseline from an experiment that was not the one generalised across rigs, and overstates the drop.
   ⇒ **RULE: a "X → Y" degradation pair must come from ONE experiment.** If the baseline and the
   stressed read are from different runs, the difference contains the between-run delta as well as
   the effect, and nothing separates them afterwards.
   *(MEASURED in the D-APPEAR audit, 2026-08-03; see also R-2026-08-03-appear.)*
   ⚠️ **And the cross-rig collapse itself does not reproduce in the current cache**: A→A +0.7052,
   B→A +0.7127, paired **+0.0075 [−0.0318, +0.0502] NOT separated**. The −2.4654 is **not
   attributed** — cache geometry (the rigs' horizons agree on 8 of 256 rows here) and MLP
   extrapolation both remain live explanations. Do not cite it as an established mechanism. The YouTube-scale IDM data pipeline is **gated on
   the re-gate** and does not proceed on these numbers. Raw:
   `TanitAD Research Lab/Architecture & Inference/Implementation/incoming/2026-07-22-idm-proof/results.json`.
   **UPDATE 2026-07-24 — the fix was built and it FAILED.** The own dynamics-encoder designed to give this
   head a rig-robust latent (from-scratch, GAIA-2 all-block camera-conditioned, `dynenc-branchB` @ 40k) was
   measured on the decisive held-out-rig transfer gate and **REFUTED**: best cross-rig speed R² **−0.667**
   vs the plain frozen flagship-v1 encoder's **+0.657** (paired dR2 CI excludes 0, Branch B worse, on 3/4
   arms). See **§10**. The YouTube-scale IDM thesis resting on this encoder is now **not supported** by
   measurement, not merely gated. 🟥
   > 🔴 **LABEL-PROTOCOL CORRECTION 2026-07-27 (C29) — the `yaw R² 0.000` above is STALE-PENDING, and
   > the `speed R²` numbers beside it are NOT.** Every comma2k19 yaw number in this program before
   > 2026-07-27 was scored with **`heading_repair` OFF**: comma's heading is `arctan2` of the ENU
   > velocity and is **undefined at standstill**. MEASURED (`…/2026-07-27-idm-v3/results/labels_v3.json`):
   > **26.27 % of comma frames below 0.5 m/s are physically impossible, 0.000 % above it; PhysicalAI is
   > zero in every bin.** ⇒ **`0.000` is a fact about the LABEL, not about transfer.** The superseded
   > value is kept above deliberately. **It is NOT replaced here**, because no repaired measurement
   > exists on *this* substrate (PhysicalAI-trained head, 12,420 comma windows, **no `v_min` gate**);
   > the repaired A0 number lives on a different split and is not substitutable.
   > **What IS measured, on the v3 val split (`heading_repair` ON, `v_min` 0.5, 2,992 comma windows,
   > nothing retrained):** the deployed head reads comma2k19 `yaw_rate` **R² +0.3308** (was **+0.0114**
   > with the repair off), and a head *retrained* on repaired labels reads **+0.679**.
   > ⭐ **Honesty condition, which must travel with this correction:** on comma2k19 alone the repair
   > moves **R² +0.0114 → +0.3308** and **MAE −42.5 %**, but **medAE moves only −1.1 % and nMedAE gets
   > 8.0 % WORSE**, with Spearman ρ flat (+0.001). **The repair fixes the tail and the summary
   > statistic, not typical accuracy** — a correction quoting only the R² jump overstates it.
   > Full inventory + what is still stale-pending: `TanitAD Research Lab/Benchmarks & Evals/
   > Implementation/incoming/2026-07-27-comma-yaw-reissue/COMMA_YAW_REISSUE.md`.
   > ⚠️ **PhysicalAI/rig-B numbers in §8.1 #6 and §10 are UNAFFECTED and must not be re-issued.**
   >
   > 🔴 **AMENDED 2026-07-27 (`anchor-settlement`, class C43) — `+0.3308` IS WITHDRAWN.**
   > *(The block above keeps every value and its date. The `yaw R² 0.000` cell is unchanged and
   > remains STALE-PENDING; this amendment changes only what "what IS measured elsewhere" says.)*
   > Settled **BY CONTENT** — sha256 of the raw `poses` float32 bytes **and** of the raw
   > `frames_u8 [300,9,256,256]` sensor bytes, on both hosts, 6 hash families agreeing, filenames and
   > `episode_id` used only as a cross-check: **2 of the 22 comma val episodes the `+0.3308` was
   > scored on are bit-identical to 2 of the deployed head's own 40 comma TRAINING clips**
   > (`76b:ep_00018 ≡ 61c:ep_00008`, `76b:ep_00039 ≡ 61c:ep_00020`). Those 2 carry the entire figure:
   > without them the same head reads comma yaw **R² −0.746 (CI [−1.574, −0.177])**. Its published
   > interval **[−1.2982, +0.7047]** already spanned zero, and the OFF→ON contrast measures
   > **+0.3194, CI [−1.262, +0.6425], NOT separated**. ⛔ **Do not quote `+0.3308` anywhere.**
   > ✅ **`+0.679` is NOT withdrawn** — it is `R0` (= the shipped `V3F`'s rotation head), trained on a
   > content-disjoint split. But on the 20 content-clean episodes it reads **+0.3038
   > (CI [+0.054, +0.479], separated)**, and all 18 persisted v3 arms lose 0.36–0.58 R² the same way.
   > ⇒ **The registry's quotable statement is now:** *comma2k19 yaw is TESTABLE — a retrained head
   > reads **+0.3038 [+0.054, +0.479]** on content-verified-disjoint comma val clips — and the
   > DEPLOYED head does not recover it on any content-disjoint comma substrate* (strict-admissible
   > **−0.288** on its own held-out clips, ρ 0.211, nMedAE 2.36). **Testable ≠ working.**
   > ⚠️ PhysicalAI remains UNAFFECTED and was **re-measured, not inherited**: `n_pai_changed = 0`,
   > yaw R² **+0.903482 bit-identical** under legacy, repaired and strict-admissible protocols.
   > Record: `TanitAD Research Lab/Benchmarks & Evals/Implementation/incoming/
   > 2026-07-27-anchor-settlement/ANCHOR_SETTLEMENT.md` (raw: `anchor_overlap.json`,
   > `anchor_resettlement.json`, `arms_resettlement.json`).

---

## 9. Maintenance contract

- **One row per major version.** A run that only changes hyperparameters within a version is a milestone,
  not a row.
- **Every row must carry:** architecture + measured param count, the *exact* command, corpus + parity key,
  the flags/commit that define it, results with the statistic named, HF repo, status.
- **Numbers come from raw result JSONs, never from prose.** Where two numbers exist, name both and name
  the statistic (`heldout` vs `full_set`).
- **A fact that cannot be verified is marked 🟥 UNVERIFIED, not guessed.** A wrong reconstruction recipe
  is worse than a flagged gap.
- **Refresh:** at every version boundary (new run launched, run completes, new eval lands), and whenever
  `PROGRAM_OVERVIEW.md` is refreshed.

---

## 10. OWN DYNAMICS-ENCODER LINE — rig-robust IDM substrate (SIDE model, NOT the WM parity arm)

*(New top-level section, appended 2026-07-24 so §1–§9 keep their numbers. This is a distinct experimental
line, **not** a REF-C sub-arm.)*

A **side model**: a from-scratch dynamics-estimation encoder built to give a small inverse-dynamics (IDM)
head a **rig-robust** latent — the substrate the YouTube-scale IDM-pretraining thesis
(`IDM_VIDEO_PRETRAIN_DESIGN.md`, `Research/2026-07-22-encoder-strategy-and-vjepa2ac.md`) depends on. It
**never** reads the WM parity key `e438721ae894` / skip-hash `f09e44db` and never re-selects parity
episodes (splits are **by rig / by corpus**, orthogonal to the WM selection). It is therefore **not** on the
§6 trajectory leaderboard — it is scored by a **cross-rig IDM probe** (speed/yaw R² on a held-out camera
rig), a different harness. Design docs:
`…/incoming/2026-07-22-own-dynamics-encoder/DESIGN.md`, `…/incoming/2026-07-22-own-dynamics-encoder/LAUNCH_PLAN.md` and `…/incoming/2026-07-22-own-dynamics-encoder/PRE_REGISTRATION.md` (all three verified present 2026-08-03).

**The refutation chain (every step MEASURED, artifact-cited).** The target is a latent whose cross-rig
speed R² clears the **>0.9** gate:

| step | recipe | cross-rig rig-B speed R² | artifact |
|---|---|---|---|
| frozen v1-encoder IDM | supervised IDM head on frozen flagship-v1 | **−2.465** | `…/incoming/2026-07-22-idm-proof/results.json` (§8.1 #6) |
| light-FT | unfreeze last 4 ViT blocks | **−1.65** single-dom / **−1.61** multirig (data-diversity **refuted**) | `results_regate.json` / `results_multirig.json` |
| **Branch A** | warm-start + suffix camera-conditioning (ON) | **−2.25** rig / **−2.06** multirig (refuted) | `…/own-dynamics-encoder/RESULTS_camcond.md` |
| **Branch B** | **from-scratch, all-block conditioning, multi-rig** | **§10.1 below** | `…/incoming/2026-07-24-branchb-transfer-eval/` |

> ⚠️ **Regime note (C5/C6):** the four rows above are **not** a single comparable series — the first three
> are light-FT / suffix regimes, Branch B is frozen-encoder + a converged fresh head. The Branch-B verdict
> is anchored on the **paired same-regime contrast vs flagship-v1** and the **regime-free own-head number**
> (§10.1), never on a cross-regime point comparison. Do not read "−0.667 beats −1.61 so Branch B improved."

---

### 10.1 dynenc-branchB (step 40,000) — 🟥 **FAIL** — decisive held-out-rig transfer

| Field | Value |
|---|---|
| **Status** | 🟥 **FAIL — REFUTED.** From-scratch GAIA-2 camera-conditioning does **not** engineer rig-robustness at 40 k steps / 2 466 clips, and is a **weaker** dynamics substrate than the plain flagship-v1 encoder. **The own-encoder / YouTube-IDM thesis resting on it is not supported.** Transfer eval landed 2026-07-24 ~01:46 UTC on pod3 (A40); training completed 40 k on pod3 (`BRANCHB_LAUNCH.md`, launched 2026-07-23, Sayed-approved). |
| **Location** | `tanitad-pod3:/workspace/experiments/dynenc-branchB/ckpt.pt` — **step 40000, md5 `a0d7e7c19e8105cde04e743f6ed6ee26`** (weights identical to the step-40000 save; final save re-inits the optimizer only) — + `history.json` + `milestone_step2000.pt`; durable MooseFS (dd-verified, 500 MB @ 389 MB/s). Eval-cached latents `pod3:/workspace/tmp/branchb_eval/`. |
| **Distinguishing design** | **From scratch** (no warm-start); GAIA-2 **all-block** camera conditioning — separate intrinsics/extrinsics/distortion embeds + known/unknown mask, per-clip `cy`, **zero-init per-block inject** (grown to weight-norms ~10–18 across the 12 blocks by step 10 k, verified rig-discriminating); objective = masked-latent SSL + action-cond forward-pred + SIGReg (λ 0.1) + supervised IDM head + odometry metric grounding. `geom_augment` (±12 px vertical shift + matched cam params) every window. |
| **Params (MEASURED at instantiation)** | ViT **87.0 M** + GAIA-2 all-block cond **7.4 M** + readout 0.1 M + IDM head 2.9 M → **deployable 97.4 M**; + predictor 3.49 + masked-pred 2.63 + invdyn 2.37 → **total(train) 105.9 M** — sub-300 M. (`BRANCHB_LAUNCH.md`; `stack/tests/test_dynamics_encoder.py`, `smoke_report.json`.) |
| **Data (SIDE — NOT parity)** | **2 466 clips**: PhysicalAI **rig-A 637** + **rig-B 1 739** (per-clip cy, f-theta fisheye) + **comma2k19 90** (rectilinear). Multi-rig, 3 geometries. Corpus-sampled fixed (resume-safe) standardizer. **Never the parity key `e438721ae894`.** |
| **Exact command (trainer)** | `PYTHONPATH=/workspace/TanitAD/stack python3 scripts/train_dynamics_encoder.py … --out experiments/dynenc-branchB` — `DynEncConfig(grad_checkpoint=True)`, AdamW lr 3e-4 / wd 0.05 / warmup 1000 / grad-clip 1.0, batch 16, grad-checkpoint, **40 000 steps**; memory-safe SHARD loader (48 clips resident, rotate every 200). Supervisor `pod3:/workspace/tmp/dynenc_supervise.sh` (auto-resume; staged copy in the design folder). |
| **Code state** | ✅ **In-repo (staged, `git ls-files` confirms):** `stack/tanitad/models/dynamics_encoder.py` (`CameraConditionedEncoder` / `DynamicsEncoderModel` / `DynEncConfig`), `stack/scripts/train_dynamics_encoder.py`, transfer runner `stack/scripts/run_branchb_transfer.py`, `stack/tests/test_dynamics_encoder.py`. Arch + trainer + eval are rebuildable from HEAD. |
| **HF** | ❌ **none — push BLOCKED.** The backup to a gated `Sayood/tanitad-dynenc-branchB` was **gated by the safety classifier** (pod3 has no HF auth; the credential-move was refused and not worked around). Ckpt preserved on pod3 + durable MooseFS (not the sole copy). **Action for Sayed/user:** authorize the token handling or push from an HF-auth box (precedent: `push_ckpt.py`). |

**Gate (pre-registered, frozen — `PRE_REGISTRATION.md` / `BRANCHB_LAUNCH.md`):** on the held-out **rig-B**
contrast, **cross speed R² > 0.9 AND yaw R² > 0.9 AND ADE@2s < 1.5× in-domain**.

**Results — MEASURED, converged head (epochs = 50, decision-grade)** ✅ *(read from
`TanitAD Research Lab/Architecture & Inference/Implementation/incoming/2026-07-24-branchb-transfer-eval/results_branchb_transfer_e50_CONVERGED.json`;
ckpt md5s above; flagship-v1 frozen paired control md5 `b5f07d9e3dd2ca643949bc86832e6585`, step 29999;
episode-cluster bootstrap over rig-B eval clips, 2000×; clips train rigA 100 / rigB 120 / comma 80, val
rigA 26 / rigB 54, ~~**episode-disjoint**~~ 🟥 **FALSE — CORRECTED 2026-07-28.** The val clips are
`physicalai-val-f1b378f295ae`: **rig-A 21 of 26 (80.8 %) and rig-B 41 of 54 (75.9 %) are BIT-IDENTICAL to
episodes in the parity train corpus the flagship-v1 control was trained on** (MEASURED by content, see the
Leakage bullet below). LOOP_STATE operational run-tag: `ad4e13c4`.)*

Cross = held-out **rig-B** speed R² (the pre-registered headline). Paired dR2 = Branch B − flagship-v1 on
**identical windows + identical converged head-fit** (the C6-clean, regime-robust contrast).

| arm | rig-B set | **Branch B** cross | **flagship-v1** cross | **paired dR2** [95% CI] frac+ | PASS |
|---|---|---:|---:|---|:--:|
| rig_train | train-cache (⚠ LEAKED) | −2.662 | −2.948 | +0.286 [−0.270, +0.988] .83 | ❌ |
| multirig_train | train-cache (⚠ LEAKED) | −1.703 | **+0.382** | −2.085 [−2.902, −1.519] **.00** | ❌ |
| **rig_val** ~~(clean, disjoint)~~ 🟥 **75.9 % LEAKED** | val-cache `f1b378` | −1.923 | −1.169 | −0.755 [−1.336, −0.108] .01 | ❌ |
| **multirig_val** ~~(clean, disjoint)~~ 🟥 **75.9 % LEAKED** | val-cache `f1b378` | **−0.667** | **+0.657** | −1.325 [−2.295, −0.801] **.00** | ❌ |

🟥 **The "(clean, disjoint)" labels on the two `*_val` rows were FALSE and are struck, 2026-07-28.** The
val cache is `physicalai-val-f1b378f295ae`; **3,600 of the 4,742 rig-B eval windows (75.9 %) are
bit-identical to parity-train episodes**, and the paired `dR2` column contrasts a **parity-trained**
control (flagship-v1, which saw them) against an arm whose overlap is **unmeasured**. The two paired
`dR2` values are **CONFOUNDED, not clean**; Branch B's absolute failure of the +0.9 gate is not.

**Branch B's OWN 40k-trained head, in-sample on rig-B** (regime-free — no fresh-head fit): speed R²
**0.156** (train-cache) / **0.242** (val-cache); yaw R² ≈ 0. The deployed model reads rig-B speed at
R² ≈ 0.2 *even where its head trained on rig-B*.

**Verdict — three findings, ranked by robustness:**
1. **Cross-rig transfer FAILS the gate by a wide margin, at every regime.** Best Branch B cross-rig speed R²
   = **−0.667** (gate +0.9); no arm passes; cross **yaw R² is negative on every cross set**.
2. **Weaker dynamics substrate than the plain flagship-v1 encoder — even in-domain.** With a converged
   fresh head (the same fit that gives flagship-v1 in-domain rig-A speed R² **+0.862 / +0.910** — see the
   harness check), Branch B's own in-domain rig-A reads **+0.039 / −0.603**; corroborated by its own 40 k
   head (in-sample rig-B **0.24**). Two independent heads read the latent weakly ⇒ **it is the
   representation, not the head.**
3. **Paired, same-regime: Branch B ≤ flagship-v1 cross-rig.** dR2 CI excludes 0 (Branch B worse) on **3 of
   4** arms (multirig_train −2.085, rig_val −0.755, multirig_val −1.325). The only Branch-B-favoring arm
   (rig_train, +0.286) has a **CI spanning 0** and is the **leaked** arm (Branch B trained SSL + supervised
   IDM on those exact rig-B clips; the edge vanishes on disjoint clips). Flagship-v1 frozen **does** transfer
   to rig-B with a converged multi-domain head (+0.382 / +0.657); Branch B does not.

**Controls + caveats (why this is honest, not an artifact):**
- **Harness validated (MEASURED):** flagship-v1 frozen in-domain (train rig-A held-out, converged head)
  speed R² **+0.862 / +0.910**, reproducing the known frozen-flagship quality (registry frozen in-dist
  ~0.93) — the probe works; Branch B's low numbers are its own.
- **Leakage — CORRECTED 2026-07-25, RE-MEASURED BY CONTENT 2026-07-28 (was WRONG here):** this bullet
  previously called `physicalai-val-f1b378f295ae` *"episode-disjoint from …-train-e438721ae894"*. It is
  **NOT**.
  **CURRENT FIGURE (MEASURED BY CONTENT, 2026-07-28): 62 of its 80 episodes = 77.5 % are IN the parity
  train `e438721ae894`** — sha256 of the raw `poses` float32 bytes **and** of the raw `frames_u8` sensor
  bytes, six identifying hash families agreeing at 62, `poses_bitwise_equal` true for every pair
  (`…/incoming/2026-07-28-parity-leak-check/raw/KNOWNPOSITIVE_f1b378_x_train.json`; first content
  measurement at the poses level `…/incoming/2026-07-26-s3-decision-grade/disjointness_result.json`).
  Frame mass: **12,328 of 15,906 frames = 77.5 %**.
  ⚠️ **SUPERSEDED VALUE, KEPT: "62 of its 79 populated episodes (78.5 %)"** — carried here from
  **2026-07-25** to 2026-07-28, sourced from
  `incoming/2026-07-25-closedloop-horizon-and-shift/E1a_E2a_RESULTS.md` §1.1, an **`episode_id`
  intersection**. The denominator was wrong: the cache holds **80** `ep_*.pt` files with **80 distinct**
  poses/frames hashes but only **79 distinct `episode_id`s** (two files share an id). **The figure is
  hereby upgraded from an `episode_id` claim to a CONTENT claim** — and it is the one place where
  `episode_id` happened to agree with the bytes.
  ⛔ **`episode_id` is not evidence in either direction** (RETRACTION_LOG **C43**): on
  `physicalai-val-0c5f7dac3b11` @600 it manufactures **20 false positives** (20 val episodes share an id
  with a train episode and share **no content**), and it is not even a key inside train (**2,342 distinct
  ids for 2,376 episodes**). Any "episode-disjoint" claim below that rests on `episode_id` is flagged, not
  trusted.
  f1b378 is **hard-refused in code** since 07-23 (`data.list_val_episodes(..., allow_leaky=False)` raises;
  canonical CLEAN val is `physicalai-val-0c5f7dac3b11`, **content-verified 0/40 and 0/600**, 2026-07-28).
  **Effect on the Branch-B contrast — the previous mitigation is WITHDRAWN.** This bullet used to argue
  *"the leak inflates both arms' val R² equally … so the WORSE-Branch-B ordering is conservative, not
  manufactured."* That is **not established and the asymmetry runs the other way**: flagship-v1 is the
  parity-trained control and **provably** saw the leaked episodes (MEASURED); Branch B trained on a
  different 2,466-clip set whose content overlap with f1b378 is **UNMEASURED**. A memorisation advantage
  for flagship-v1 is therefore a live candidate explanation for the very gap the paired `dR2` rows
  report. **Finding 1 survives** (Branch B's own cross-rig speed R² −0.667 fails the +0.9 gate on its own
  absolute value) and so does **Finding 2** (in-domain / own-head, not measured on f1b378); **Finding 3,
  the paired `dR2` on the two `*_val` rows, is CONFOUNDED and must not be quoted as a clean contrast**
  until Branch B's own overlap with f1b378 is measured by content.
  Per-row leaked mass, MEASURED 2026-07-28
  (`…/incoming/2026-07-28-leaky-cache-audit/leak_mass_by_result_set.json`):
  **rig-A val 26 clips → 21 leaked (80.8 %), 1,848 / 2,286 windows; rig-B val 54 clips → 41 leaked
  (75.9 %), 3,600 / 4,742 windows.** The `*_train` sets remain separately flagged ⚠ best-case.
  *(R8/§ line ~1556 — I-JEPA's leak vs its OWN 320-ep subset — is a DIFFERENT overlap, still unmeasured;
  do not assume f1b378 is clean there. Related and MEASURED by content 2026-07-26: the 320-episode
  `physicalai-train-51f40f5ebc21` overlaps the parity train on **256 / 320 = 80 %**.)*
- **"Held-out rig" = seen GEOMETRY, disjoint EPISODES:** rig-B's cy ≈ 753 geometry *was* in Branch B's
  multi-rig SSL (the GAIA-2 "conditioning ⊗ multi-rig, both required" regime, by design). It fails the
  **easier** seen-geometry test, so the stricter never-seen-rig (YouTube) question is moot.
- **C5 — head-fit convergence is a large lever:** e10 → e50 moved cross-rig R² by 1–3.5 pts. Both JSONs are
  staged (`…_e50_CONVERGED.json` = decision-grade; `…_e10_UNDERFIT.json` = the head-fit-sensitivity lesson).
  The verdict is anchored on the **paired same-regime contrast** + the **regime-free own-head number**, not
  on external point estimates in a different (light-FT) regime.
- **⚠ Residual confound on finding #2:** Branch B trained with `geom_augment`; eval feeds **clean** frames —
  this train/eval mismatch may depress its clean-frame readout. But the deployment target *is* clean
  heterogeneous video, and the cross-rig paired contrast (findings #1/#3) holds regardless. Cheapest
  follow-up: re-encode with matched augmentation to isolate — it does not touch #1/#3.

**⭐ Positive finding (flag, do not over-claim):** flagship-v1's **trained** encoder, frozen + a converged
multi-domain head, is the **stronger cross-rig substrate** — it transfers to rig-B at **+0.657**
(multirig_val) where Branch B collapses (−0.667). **But NOT uniformly rig-robust:** on the single-domain
rig_val arm flagship-v1 is **−1.169**. So the cross-rig problem is **partly narrowed, not solved.** (C5
head-fit note: this +0.38/+0.66 is materially better than the prior −1.61 light-FT baseline — a
head-fit-sensitivity flag for the encoder line, **not** a relitigation of prior MEASURED artifacts.)

> **Decision (pre-registered outcome = "≈ ablation → conditioning insufficient", and stronger, a
> regression).** Both the cheap warm-start ablation (Branch A, −2.1) and the expensive from-scratch Branch B
> are refuted → **explicit camera-conditioning at this scale does not close the cross-rig problem**; the
> deficit is upstream of rig-invariance — representation *quality*. Any further encoder-line spend
> (Plücker / PRoPE geometry-as-input, YouTube pretrain) must be **re-pre-registered** against this evidence.
>
> **HYPOTHESIS pivot — NOT proven; a Sayed-gated NEW training arm, NOT auto-launch.** Since the paired data
> says the frozen flagship-v1 encoder is the stronger cross-rig substrate, a **flagship-warm-started,
> longer-trained, augmentation-matched** encoder variant is the more promising lever than more from-scratch
> conditioning. This is a **new GPU-day arm requiring Sayed's explicit go** (LOOP_STATE: pod3 is held for
> exactly this decision); it does **not** auto-launch. Because flagship-v1 is better-but-not-uniformly-
> rig-robust (−1.169 on rig_val), this pivot is a hypothesis to test, not a fix in hand.

**RETRACTION_LOG:** no retraction (fresh pre-registered result, reported plainly per Operating-Standard rule
5); it re-demonstrates **C5** — cross-rig R² is head-fit-sensitive, so the decision-grade read uses a
converged head + the paired same-regime contrast, never an under-converged point estimate.

---

## 11. PRODUCED DATASETS — artifacts this programme *created* (not models)

> Why this section exists: the Alpamayo-2 augmentation set was the programme's largest
> single inference spend (78.4 wall-hours) and **had no registry row for 11 days**, so
> `Paper/TANITAD_PAPER.md` carried its counts as **INHERITED** with the flag *"pending a
> registry row"*. Same failure mode as v5f being the headline live run with no row (§1.8).
> A produced dataset is quotable only from here or from its own parquet.
>
> **Rows: §11.1** the A2 augmentation set · **§11.2** the PH1-fused hierarchy layer derived from it · **§11.3** the count ledger that pins the bytes and commands behind every Alpamayo-augmentation count (§11.1, §11.2, §12.4, the paper) and adds the v7.2 label-release layer.
>
> ⛔ **The counting rule for this section, learned twice the hard way: COUNT RECORDS, NEVER FILES.**
> A listing probe sees a **missing** file but never a **short** one — that is how an 8-clip gap was
> really 115 (§11.2), and how a 1-row hole was really 356 (§11.1). Every count here is a row tally,
> a per-clip task tally, or a per-record key census, and each states its **n**. Where a stage's
> coverage is not conserved (`n_out != n_in`), the row says so with the number.

### 11.1 Alpamayo-2-Super augmentation of PhysicalAI-AV — `Sayood/tanitad-alpamayo2-augmentation` — ✅ **COMPLETE** (produced 2026-08-06 → 2026-08-09)

**Every count below is MEASURED BY ME, 2026-08-15, by direct aggregation over
`records.parquet`** — not from the dataset card, which disagrees (see the ⛔ block). The
local copy is proven to BE the published artifact: sha256
`ecae276db9969de115abb3caa1e87d97eae0535544be8f5edcc33ec45d925ed2` matches the far-side
LFS oid, and both sides are **25,970,018 B**. Extraction/verification script
`…/2026-08-06-alpamayo-augmentation/tools/verify_a2_parquet.py`; the earlier read is
`Project Steering/Reports/2026-08-15-2200-campaign-science-addendum.md` §2.5, which this
row reproduces independently and then extends.

✅ **RE-VERIFIED 2026-08-16 by a second, independently written probe**
(`…/2026-08-06-alpamayo-augmentation/tools/reverify_a2_counts.py` → `…/tools/a2_reverify_2026-08-16.json`), which recomputed every
count from the parquet rather than re-running the first script. **All headline counts below
reproduced exactly** (23,644 / 4,729 / per-task / 78.36 h / 59.65 s per clip / one quantisation
arm / 0 errors), the far-side sha256 + byte-size match was re-confirmed, and the manifest
accounting was re-derived from a fresh pull of `selection_manifest.json`. **One paragraph did
NOT survive** — the `trajectory`-task claim, corrected in its own block below. Counts are
**RECORD counts** throughout: rows and per-clip task-row tallies, never a file listing.

| Field | Value |
|---|---|
| **What it is** | 5-task `nvidia/Alpamayo2-Super` (34.3 B) inference over a stratified selection of PhysicalAI-AV. ⛔ **No raw sensor data** — every row joins back by `clip_id` + `t0_us`. |
| **Source corpus** | `nvidia/PhysicalAI-Autonomous-Vehicles` — **306,152 clips ≈ 1,701 h** (MEASURED, `data_collection.parquet` row count 2026-08-06, `…/2026-08-06-alpamayo-augmentation/DESIGN.md`). |
| **Coverage of source** | **4,729 / 306,152 clips = 1.54 %** of the corpus by clip. ⚠️ The PI brief targeted **100 h ≈ 18,000 clips (5.9 %)**; delivered is **26.3 % of that target** — a scope fact, not a failure, and it is the number a "scale the augmentation" decision starts from. |
| **Delivery vs selection** | **4,729 delivered / 4,800 selected = 98.52 % of the manifest**; **23,644 / 24,000 rows = 98.52 %**. |
| **Pipeline entry point** | `TanitAD Research Lab/Benchmarks & Evals/Research/2026-08-06-alpamayo-augmentation/tools/a2_alltasks.py` (the 5-task battery), driven per batch by `…/2026-08-05-alpamayo2-super/tools/a2_batch.py`; the single-clip quantised runner is `…/2026-08-05-alpamayo2-super/tools/a2_quant_run.py` (+ its `run_4bit_a40/` copy). Design + stage plan: `…/2026-08-06-alpamayo-augmentation/DESIGN.md`. ⚠️ **The orchestration ran pod-side and the pods are dead** — §2.6 of the addendum records that `a2_batch_out/` did not reach the repo, so the *driver invocation* is 🟥 UNVERIFIED even though the entry points are in-repo. |
| **Artifacts live** | HF `Sayood/tanitad-alpamayo2-augmentation` (5 files, far-side listing MEASURED 2026-08-16) · in-repo tooling + road-class labels under `…/2026-08-06-alpamayo-augmentation/` (`aug_road_class.json`, `a2_records_stats.json`, `tools/`, `pilot_rows_10clips.jsonl`, `aug_candidates_phase1.json.xz`) · local verified copy of the parquet in the session scratchpad (not committed — 25.97 MB). |
| **Status** | ✅ COMPLETE, on HF, **`error` non-null on 0 of 23,644 rows** |
| **HF** | `Sayood/tanitad-alpamayo2-augmentation` · 5 files: `records.parquet` (25,970,018 B), `README.md`, `selection_manifest.json` (340,800 B), `vqa_bank_500.json`, `.gitattributes` |
| **Rows / clips** | **23,644 rows · 4,729 unique `clip_id` · 5 tasks · 12 columns** |
| **Schema (12 cols)** | `clip_id` · `t0_us` · `task` · `model_id` · `quantisation` · `seed` · `wall_s` · `error` · `vqa_qid` · `vqa_category` · `question` · `raw_json` (all `large_string` except `t0_us`/`seed` int64, `wall_s` double, `error` **null-typed**) |
| **Determinism** | `seed` = **42** on **23,644/23,644**; `model_id` = `nvidia/Alpamayo2-Super` on **23,644/23,644**; `t0_us` = **5,100,000** on every row (single distinct value — the loader default) |
| **Parity** | ⛔ **NOT the training-parity corpus.** Selection is its own manifest, not `e438721ae894`/`f09e44db`. Nothing here re-selects training episodes, so §0.1 parity is untouched — but no A2 row may be joined to a parity arm without an explicit clip-level join. |
| **License** | `nvidia-physicalai-derivative` (card), inheriting `nvidia/PhysicalAI-Autonomous-Vehicles`. 🟥 **OPEN PI DECISION — two in-repo documents disagree and this row does NOT pick a side.** See the ⚖️ block below. |

**Per-task rows and measured cost** (`wall_s`, the throughput record the DESIGN doc said the
pilot would produce):

| task | rows | mean s/clip | median s/clip |
|---|---|---|---|
| `trajectory` | 4,729 | 11.47 | 9.5 |
| `meta_action` | 4,729 | 11.74 | 10.0 |
| `auto_labeling` | 4,729 | **17.40** | 18.1 |
| `vqa` | 4,729 | 8.59 | 8.2 |
| `grounding_via_vqa` | **4,728** | 10.45 | 10.1 |
| **total** | **23,644** | **59.65 s/clip** (full 5-task battery) | **78.4 wall-hours** |

⇒ Against the DESIGN doc's **ESTIMATE ~200 s/clip**, the realised pipeline is **~3.4×
cheaper**; the earlier single-task MEASURED anchor ("meta-action 40 s/clip") was **3.4×
slower than the batch rate**. This is the cost basis for any future A2 pass.

⭐ **THE QUANTISATION COLUMN — one arm, and it is stamped unvalidated in the data:**

| `quantisation` value | rows |
|---|---|
| `NF4-backbone-4bit-UNVALIDATED` | **23,644 (100.0 %)** |

⛔ **There is NO bf16 arm, therefore NO quantized-vs-full comparison inside this dataset.**
Anyone reaching for one is reaching for a column that does not exist. The only
quantized-vs-full evidence in the programme is the *indirect* one below, explicitly declared
non-comparable.

**The quantisation measurement itself (MEASURED, addendum §2.2; INHERITED into this row and
so marked):** NF4 applied to `vlm.model.language_model.*` only — **448 `Linear4bit`
modules**, expert and vision tower left BF16 — ran the 34.3 B model at **25.84 GiB peak on a
46 GB A40** against NVIDIA's published **72,115 MiB on 1 × H100 80 GB** = **2.79×**.
⚠️ **Not a like-for-like reduction claim**: different GPU, different profile methodology,
and NVIDIA states other architectures are unvalidated. The `UNVALIDATED` stamp in the data
is the honest carrier of that.

### ⛔ THE DATASET CARD DISAGREES WITH THE PARQUET, AND IT UNDERSTATES THE HOLE BY 356×

The card (`README.md` on HF) claims *"4,800 clips … 23,999 inference rows"* and, under
**Known holes**, *"One task row of 24,000 missing (23,999)."* **MEASURED against the
selection manifest and the parquet:**

| quantity | card | MEASURED | |
|---|---|---|---|
| clips | 4,800 | **4,729** | −71 |
| rows | 23,999 | **23,644** | **−355** |
| rows missing vs 4,800 × 5 = 24,000 | "one" | **356** (1.48 %) | ⛔ **356× understated** |

**The exact accounting** (it closes to the row):

| effect | clips | rows |
|---|---|---|
| selected in `selection_manifest.json` (4,800 unique `clip_id`, all `t0_us` = 5,100,000) | 4,800 | 24,000 |
| ⛔ **selected but produced ZERO rows** | **−81** | **−405** |
| ⛔ **present in the parquet but NEVER in the manifest** | **+10** | **+50** |
| ⚠️ one clip missing its `grounding_via_vqa` row (4,728 clips have 5 tasks, 1 has 4) | — | **−1** |
| **delivered** | **4,729** | **23,644** ✅ |

⚠️ **The +10 is the more serious of the two.** The delivered set is **not a subset of the
selected set**, so nothing may be inferred about the delivered 4,729 from the manifest alone.

⭐ **But the stratification SURVIVES INTACT, and this is MEASURED, not assumed.** Joining the
parquet's own `clip_id` to
`TanitAD Research Lab/Benchmarks & Evals/Research/2026-08-06-alpamayo-augmentation/aug_road_class.json`
(3,592 labelled clips; `_rule` = *"ego-derived (labels-may-use-ego); highway frac(v>20)>0.6;
intersection_rich stop+turn or big turn at low speed; urban vmed>2; else unstructured"*):

| stratum | manifest (4,800) | **delivered (4,729)** |
|---|---|---|
| urban | 1,884 | **1,884** |
| intersection_rich | 1,241 | **1,241** |
| highway | 384 | **384** |
| unstructured | 83 | **83** |
| *(unlabelled remainder)* | 1,208 | **1,137** |

⇒ **Every one of the 81 zero-row clips and all 10 off-manifest clips fall in the UNLABELLED
remainder** — the four stratified classes are delivered **100 % complete**. The card's
stratum table is therefore correct for the delivered set as well as the manifest, and the
1.48 % hole is confined entirely to the unstratified remainder. *(`no_ego` = 0, so the
ego-derived rule labelled every clip it could.)*
⚠️ The road-class labels are **ego-derived** — admissible as labels under the binding
label/inference rule, ⛔ **never as an inference-time input.**

✅ **The stratum table above was RE-DERIVED INDEPENDENTLY 2026-08-16** (fresh manifest pull +
fresh parquet join, `…/2026-08-06-alpamayo-augmentation/tools/reverify_a2_counts.py`): manifest 4,800 → urban 1,884 ·
intersection_rich 1,241 · highway 384 · unstructured 83 · unlabelled 1,208; delivered 4,729 →
identical on all four labelled strata, unlabelled **1,137**; and the **81 zero-row clips are
81/81 unlabelled** and the **10 off-manifest clips 10/10 unlabelled**. `aug_road_class.json`
carries `counts` + `classes` (**3,592 labelled clip_ids**) and is git-tracked at
`TanitAD Research Lab/Benchmarks & Evals/Research/2026-08-06-alpamayo-augmentation/aug_road_class.json`.
*(An earlier draft of this row asserted that file "IS NOT THERE" — that absence-claim was wrong
and is retracted; it is present and tracked. Operating-Standard rule 2: absence at one probe is
not absence.)*

### ⚖️ OPEN PI DECISION — MAY THIS DATASET BE USED IN A PUBLIC CLAIM? TWO DOCS DISAGREE

**Recorded, not resolved. This row takes no side; the PI decides.** The two documents are not
obviously talking about the same object, which is exactly why it needs a decision rather than a
reading:

| document | claim | scope it names |
|---|---|---|
| `TanitAD Research Lab/Data Engineering/TANITDATASET_V1_STRATEGY.md:61` | **"PhysicalAI-AV/Alpamayo … commercial-OK for internal AV dev but no-derivatives → firewalled, `recipe-only`"**; `:42` `firewalled` = *"never enters the lake — recipe-only"*; `:35` `assemble_lake_record` **raises `PermissionError`** if PhysicalAI-AV is fed to the lake | the **source dataset** |
| `…/Research/2026-08-05-alpamayo2-super/ALPAMAYO2_SUPER_ANALYSIS.md:24, :162, :229` | **"OpenMDW-1.1 … fine-tuning, derivatives, commercial redistribution"**, and **"OpenMDW-1.1 permits derivative use"** cited as the licence basis for auto-labelling | the **model weights** |

⚠️ **This dataset is precisely the object the two scopes collide on:** it is a **derivative of
the restricted DATASET, produced by the permissive MODEL**, and it is **already published on
HF**. Under the strategy doc's reading it is `firewalled`/`recipe-only`; under the analysis
doc's reading the derivative is permitted.
⛔ **Until the PI rules, no public claim, demo, paper figure or external release may rest on
this dataset**, and no agent may cite either document as having settled it. Internal
programme use (auto-labelling, distillation targets, the PH0/PH1 fusion in §11.2) is unaffected
by the dispute as framed — both readings permit internal AV development.

⚠️ **Two provenance fields the card promises are ABSENT from the data.** The card lists
*"`model_id`, `seed`, `_quantisation` (4-bit bnb load), `_contamination` note, `peak_gib`"*.
MEASURED, two independent probe shapes (JSON-key parse of every `raw_json`, and a raw
substring scan of all 23,644 rows): `model_id` ✅ and `seed` ✅ are top-level **columns**;
the column is `quantisation`, not `_quantisation`; **`_contamination` = 0/23,644** and
**`peak_gib` = 0/23,644**. ⇒ The per-row contamination note and the memory figure exist only
in prose, not in the artifact.

### ⛔ CORRECTED 2026-08-16 — THE `trajectory` TASK IS NOT 94 % EMPTY; IT HAS TWO SCHEMA VARIANTS

**The first read of this paragraph was wrong and is retracted here.** It said *"only 255 of
4,729 `trajectory` rows carry `min_ade_m` — the rest have `num_trajectory_samples: None`,
i.e. the GT-dependent metric block never ran."* **MEASURED on re-verification** (independent
re-derivation from the same parquet, `…/2026-08-06-alpamayo-augmentation/tools/reverify_a2_counts.py` →
`…/tools/a2_reverify_2026-08-16.json`): `raw_json` holds **two disjoint schema variants**, and a
key-presence probe over a heterogeneous column mistook the minority variant's vocabulary for
the whole task's completeness.

| variant | rows | keys present | GT-referenced error | waypoints |
|---|---|---|---|---|
| **A — waypoints** | **4,474** (94.61 %) | `cot` · `pred_xyz` · `pred_rot` · `logprob` · `ade_vs_gt_m` (all 5 on 4,474/4,474) | **`ade_vs_gt_m` on 4,474/4,474, 0 null** | **`pred_xyz` = 64 points on 4,474/4,474** |
| **B — metric block** | **255** (5.39 %) | 15+, incl. `figure_style` · `clip_id` · `t0_us` · `camera_indices` · `input_profile` · `coc_label` · `cots` · `pred_xyz_shape` · `num_trajectory_samples` · `min_ade_m` · `min_fde_m` | `min_ade_m` / `min_fde_m` on 255/255 | `pred_xyz_shape` = `[1,1,1,64,3]`; ⛔ **no `pred_xyz` on any of the 255** |

⛔ **No row carries both.** `pred_xyz` = 4,474 rows, `pred_xyz_shape` = 255 rows, disjoint;
`4,474 + 255 = 4,729` = one trajectory row per clip. ⛔ **The key `num_trajectory_samples` is
ABSENT ENTIRELY** on the 4,474 variant-A rows — 255 substring hits over the whole column — so
*"the rest have `num_trajectory_samples: None`"* is false, and so is the inference drawn from
it.

**The better-powered read is variant A, and it corroborates variant B at 17.5× the n:**

| statistic | variant A `ade_vs_gt_m` | variant B `min_ade_m` |
|---|---|---|
| **n** | **4,474** | 255 |
| mean (m) | **2.2584** | 2.3469 |
| median (m) | **1.5245** | 1.5233 |
| p10 / p90 (m) | 0.4061 / 5.0252 | — |
| nulls | **0** | 0 |
| (`min_fde_m`, variant B only) | — | mean 6.8726 / median 4.6711 |

⇒ **What the `trajectory` task can be used for is BROADER than previously recorded:** predicted
waypoints exist for **4,474 of 4,729 clips** (not 255), and a GT-referenced along-path error
exists for **4,729 of 4,729** (4,474 `ade_vs_gt_m` + 255 `min_ade_m`).

⚠️ **Whether `ade_vs_gt_m` and `min_ade_m` are the SAME estimator is 🟥 UNVERIFIED** — they come
from different code paths and are differently named. Their agreement (2.2584 vs 2.3469 mean;
1.5245 vs 1.5233 median) is *consistent with* identity but does not prove it. ⛔ **Do not pool
the two columns into one distribution** without settling that first.
⛔ **Neither is comparable to the published minADE₆ 0.911 m** — both are **1 sample** at
Alpamayo's native **6.4 s** horizon on a different corpus slice (the §2.2 three-reasons rule).

**Root-cause class:** the same family as **C18** (a defect scoped by the probe that found it) —
here a key-presence probe over a **heterogeneous** JSON column, which can see a key MISSING but
cannot see that a *different key answering the same question* is present. Logged in
`RETRACTION_LOG.md`.

**Reconstruction risk.** 🟥 The production pods are dead; the run is reproducible only from
`…/2026-08-06-alpamayo-augmentation/DESIGN.md` plus the manifest. The 81 zero-row clips have
**no PER-CLIP recorded reason** — `error` is null-typed for the whole column, so a clip that
failed before writing a row is indistinguishable from one never attempted. ⇒ A rebuild must
re-derive completeness by joining the manifest, exactly as this row does.
⚠️ **Corrected 2026-08-16 — a RUN-LEVEL cause *is* recorded, and an earlier draft of this row
said there was none.** The card's *Known holes* section names it verbatim: the missing rows
occurred **"after two MooseFS I/O incidents during"** the run (card text re-read directly from
HF, 1,746 B, this session). ⇒ The gap is **not** unexplained: it is attributed to storage I/O,
which is consistent with the losses falling in an unstratified, non-systematic pattern (§ the
stratum table above). What is missing is only the **per-clip** attribution.
*(Operating-Standard rule 2 again: "no recorded reason" was an absence-claim made without
reading the one document that records it.)*

**Card text verified verbatim 2026-08-16** (direct fetch, not inherited): *"**4,800 clips
(~26.7 h of driving), 23,999 inference rows, 5 tasks per clip**"*; *"One task row of 24,000
missing (23,999)"*; `license_name: nvidia-physicalai-derivative`; and the card's pointer to
*"per-clip road classes: `aug_road_class.json` in the TanitAD repo"* — **which resolves
correctly** (git-tracked, 3,592 labelled clips). ⇒ **Delivered scale: 4,729 clips ≈ 26.3 h**
by the card's own per-clip rate.

**Sources.** `records.parquet` (sha256 verified above) · `selection_manifest.json` ·
`Project Steering/Reports/2026-08-15-2200-campaign-science-addendum.md` §2.2/§2.5 ·
`TanitAD Research Lab/Benchmarks & Evals/Research/2026-08-06-alpamayo-augmentation/DESIGN.md` ·
comparison analysis `…/Research/2026-08-05-alpamayo2-super/ALPAMAYO2_SUPER_ANALYSIS.md`.

⇒ **`Paper/TANITAD_PAPER.md` may now promote its A2 counts from INHERITED to MEASURED,
citing this row — but it must quote 4,729 / 23,644, NOT the card's 4,800 / 23,999.**
*(Done 2026-08-16 at `TANITAD_PAPER.md` §7.15 and §8-item-9.)*

#### 11.1a — What the A2 labels ACTUALLY CONTAIN, and the two limits on using them (added 2026-08-17)

**Why this subsection exists:** §11.1 establishes *how much* A2 there is. It does not say *what the
labels are* or *what they cannot do* — and both usage limits below are the kind that get discovered by
a trainer eating the corpus rather than by a reader.

⛔ **PARITY — state this before anything else. These clips are NOT in the canonical train corpus.**
A2 covers 4,729 clips of `nvidia/PhysicalAI-Autonomous-Vehicles`; the parity set is
`physicalai-train-e438721ae894` (2,376 episodes, skip-hash `f09e44db`). **A2 is a SEPARATE labelled
corpus, never an extension of the parity set.** Any trainer that eats it across that boundary breaks
cross-arm comparability and must be refused — the standing rule in `CLAUDE.md` under *Parity is sacred*.

| Field | Value |
|---|---|
| **Identity** | `Sayood/tanitad-alpamayo2-augmentation` → `records.parquet`. **4,729 clips × 5 tasks** (`trajectory`, `meta_action`, `auto_labeling`, `vqa`, `grounding_via_vqa`). ⚠️ **It is LABELS, not video.** |
| **Label structure** | Three axes — **Longitudinal / Lateral / Lane** — **7 values each**. |
| **Parse rate** | **Zero unparsable rows.** The 304 apparent "unparsed" are exactly the **304 `Stop` rows**, where a stopped vehicle legitimately emits one axis. |
| ⭐ **LAT×LON simultaneity** | **40.62 % of clips declare non-trivial action on LON and LAT at the same time** — direct label-side support for v6's LAT×LON factoring, and an argument against any single mixed softmax over the two (the defect named in `longitudinal-blindness-root-cause`). |
| **Reasoning fields** | `meta_action.cot` at **100 % coverage, 1,103 distinct strings**. `auto_labeling.chain_of_causation` is only **22.18 % string-identical** to it ⇒ semi-independent, usable as a repeat measurement. |
| ⛔ **`answer` is NOT corroboration** | `answer` is a **BYTE-DUPLICATE of `cot` on 4,729/4,729**. It may **never** be cited as agreement with `cot` — it is the same string. *(Named here because it is exactly the field someone reaches for to "confirm" a finding.)* |

**⛔ TWO USAGE LIMITS — these belong with the labels, not in a footnote.**

1. **`Stop` is a STATE, not an action — a naive `Stop → BRAKE_TO` mapping is wrong on most of them.**
   MEASURED: on `Stop` rows the ego is at **v(t₀) = 0.51 m/s** and **rising to 2.95 m/s by the 2 s
   horizon** (Δv **+2.44**), and the `cot` strings say *"Resume speed from stop"*. The label describes
   the situation the clip **starts in**, not the manoeuvre it executes.
2. **The LON axis always abstains ⇒ Alpamayo cannot corroborate a longitudinal tactical label.**
   This is why **`a_tac_lon` is independently corroborated on 0/201** clips of the aug120 fused corpus
   (§11.2). Any fusion design that assumes A2 votes on longitudinal is assuming a signal that is not
   in the corpus.

**AGREEMENT — and why the old 2-of-3 vote is retired.**

| pair | κ | reading |
|---|---|---|
| Alpamayo ↔ VLM | **0.1717** | low |
| VLM ↔ ego | **0.7608** | ⛔ **NOT an independent agreement** |

⛔ **The VLM and ego legs are not independent:** `_ego_prompt_mode == 'past'` on **201/201**, i.e. the VLM
was shown the very fields the ego voter reads. **The old 2-of-3 majority vote was one source counted
twice**, and it is **retired**. ⇒ **Alpamayo is the only trustworthy leg of the three.**

⚠️ **BUT — aggregate corroboration and per-clip discrimination are DIFFERENT PROPERTIES, and A2 has only
the first.** MEASURED on the PI's 80 removed lane-change records: A2 covers only **23/80**; its single
`Left Lane Change` call lands on a clip the PI adjudicated **WRONG**; and **3 of his 4 CORRECT clips read
`Lane Keep`**. ⇒ **A per-clip rule built on A2 would have promoted a wrong clip and flattened three right
ones.** Use A2 to corroborate a distribution; do not use it to adjudicate a clip.

**COVERAGE AT OUR GEOMETRY — the operationally important number.**

| slice | clips | note |
|---|---|---|
| have w120 video | **257** | |
| processed (the aug120 corpus, §11.2) | **201** | ⊂ the 257 |
| **no w120 cache at all** | **4,472** | **94.6 % of the corpus** |
| | **= 4,729** | ✅ 257 + 4,472 = 4,729 — identity checked by me, 2026-08-17 |

⇒ **Closing it is an EXTRACTION job, not a labelling one — the labels are already valid for all 4,729.**
Cost: **1,418 of 3,146 camera chunks ≈ 1.84 TB**. **Deferred by PI decision (2026-08-17)** to Thor
post-30k, **densest-chunks-first** (top 50 chunks ⇒ **1,317 clips / 65 GB**, i.e. 28 % of the remaining
clips for 3.5 % of the bytes).

**Evidence class.** All figures in 11.1a are **MEASURED** by this session's streams and **INHERITED into
this row and so marked** — owning packages: `TanitAD Research Lab/Data Engineering/Implementation/incoming/2026-08-16-tactical-labels/TACTICAL_LABEL_VALIDATION.md`,
`…/incoming/2026-08-17-aug120-refuse/AUG120_REFUSE.md`, `…/incoming/2026-08-15-aug120-fusion/NEXT_4472_BUILD_INPUTS.md`
(all three paths verified to resolve, 2026-08-17 — note they live under **Data Engineering**, not
*Benchmarks & Eval*). ⚠️ **The 1.84 TB is MEASURED counts × an ESTIMATED mean chunk size (1.30 GB)** —
1,418 × 1.30 GB = 1.84 TB, arithmetic checked by me; the *estimate* is the chunk size, not the count.
⚠️ **I did not re-derive the κ values, the Δv, or the 80-record adjudication from the parquet** — they
are quoted from the owning packages and are marked INHERITED for that reason.

⚠️ **STALE-TEXT FLAG for §11.2, raised not fixed (2026-08-17):** `goal_evidence: grounded` is
**retired**, the **geometric lane-change gate is removed**, and the **aug120 corpus was re-fused**. Any
§11.2 text describing the old label emission or the 2-of-3 vote is therefore stale. Left for the owning
stream rather than rewritten blind — but it is flagged here so it is corrected rather than re-derived.

---

### 11.2 PH1-fused hierarchical label layer over the aug120 slice — `Sayood/tanitad-ph0-aug120/fused_aug120/` — ✅ **COMPLETE, with a NAMED 57.2 % perception hole** (produced 2026-08-15)

**Why it is a registry row:** it is the first **derived** product of §11.1 — the layer that turns
A2 rows into v6 hierarchy tokens — and its headline coverage number was **understated 14×** in the
document that first reported it. A produced dataset with a hole that large is quotable only from
here or from its own summary JSON.

**Evidence classes, stated per group rather than blanket-stamped:**

- ⭐ **MEASURED BY ME 2026-08-16, re-derived from the artifacts** (`…/2026-08-06-alpamayo-augmentation/tools/reverify_a2_counts.py`
  P3 over the in-repo raw JSONs, **plus a direct re-read of all 201 fused records**): the record
  count, the SAM3 coverage, corroborations/conflicts, the per-batch conservation columns, **every
  vocabulary tally**, the voter-majority counts, the winning-vote tally, `sign_text_status`,
  `inference_admissible`, the `goal_evidence` verdict split, and the A2 join. **All reproduced the
  owning document EXACTLY** — 8/8 aggregate columns and 100 % of the token counts.
  ⭐ The strongest of these is a **cross-artifact join**: the 201 aug120 `clip_id`s are **201/201
  present in §11.1's `records.parquet`** and pull **exactly 1,005 rows = 201 × 5, 201 per task** —
  so §11.1 and §11.2 are joined by measurement, not by assertion.
- **MEASURED by the owning run, INHERITED into this row and so marked:** the far-side verification
  (204/204 files, 6/6 md5 byte round-trip), the test counts, **G1 CLOSED at 0/31**, and the SAM3
  sign-class reliability note (⅔ of best crops had no sign). *(Locally I confirm 204 files = **201
  records + 3 meta** — `_summary.json`, `_batch_accounting.json`, `_label_sources.json` — which is
  the very "count records, not files" distinction this row exists to make.)*

| Field | Value |
|---|---|
| **What it is** | Adversarially-fused per-clip hierarchy labels (`schema ph1-fused-v1`): ego geometry + VLM (PH0 Engine B) + SAM3 perception + **the §11.1 Alpamayo layer**, voted 2-of-3 into v6 `g_str` / `g_tac_lat` / `g_tac_lon` tokens. |
| **Source population** | The aug120 slice = `records.parquet` clips (§11.1) ∩ w120 corpus − the 600 already-fused val clips. Reconstructed from primary sources as **201 clips**, matching the pipeline's own `todo=201` log line. |
| **Records** | **201 fused records** (201/201 of the population; `n_v2` 201, `no_v2` 0, `no_ego` 0). |
| **Alpamayo coverage** | **201/201 (100 %)** — the slice is *defined* by carrying an A2 record; **1,005 A2 rows = 201 × 5 tasks**, all five task keys present on all 201. |
| ⛔ **SAM3 (perception) coverage** | **86 / 201 = 42.8 %.** **115 clips (57.2 %) carry NO SAM3 record**, stamped `perception.absent = "AUG120_SAM3_STAGE_GAP"` per record. |
| **Corroborations / conflicts** | **88 / 10** — ⚠️ a **floor, not a rate**: with SAM3 absent on 115 clips, 2 of the 6 checks cannot fire at all. |
| **Artifacts live** | HF `Sayood/tanitad-ph0-aug120/fused_aug120/` (204 files, far-side verified 204/204 + a 6/6 md5 byte round-trip) · in-repo raw + code at `TanitAD Research Lab/Data Engineering/Implementation/incoming/2026-08-15-aug120-fusion/` (`raw/fused_aug120_summary.json`, `raw/fused_aug120_batch_accounting.json`, `raw/fused_aug120_label_sources.json`, `raw/aug120_coverage.json`). |
| **Pipeline entry point** | `stack/scripts/ph1_fuse.py` (fuser) · `stack/scripts/aug120_pipeline.py` (label production) · `stack/scripts/ph0_sam3.py` (perception stage) · run driver `…/2026-08-15-aug120-fusion/code/aug120_fuse_run.py`. Strategy: `…/2026-08-07-hierarchical-wm-redesign/PH1_FUSION_STRATEGY.md`. |
| **Parity** | ⛔ **NOT the training-parity corpus** (inherits §11.1's position). Disjoint by construction from the val-600 fused set. |
| **License** | Inherits §11.1's 🟥 **OPEN PI DECISION** verbatim — it is a derivative of a derivative. |

**Vocabulary emitted (MEASURED, tokens imported from `tanitad.models.v6`, not re-declared):**
`g_str` FOLLOW_MAIN_ROAD 151 · ROUTE_TO 31 · TURN_LEFT 17 · TURN_RIGHT 2 · `g_tac_lat` LANE_KEEP
186 · LANE_CHANGE_L 7 · LANE_CHANGE_R 7 · null 1 · `g_tac_lon` CRUISE 112 · BRAKE_TO 52 · HOLD 36
· YIELD_MERGE 1. True 2-of-3 majority backs **178/201 lateral** and **61/201 longitudinal**;
winning-vote sources ego 316 · alpamayo 245 · vlm 211.

⛔ **THE 14× UNDERSTATEMENT, AND ITS ROOT CAUSE (both MEASURED).** `STOP_2026-08-15_RESUME_RUNBOOK.md`
§6.11 recorded the SAM3 gap as **`batch_00184`, 8 clips**. The true gap is **115 of 201 (57.2 %)**,
spread across *every* batch — **14.4× larger**.

| | runbook §6.11 | **MEASURED** | |
|---|---|---|---|
| clips missing SAM3 | 8 (one batch) | **115** (every batch) | ⛔ **14.4×** |
| SAM3 files present | 25 of 26 prefixes | 25 — *all present* | the listing looked fine |
| **SAM3 RECORDS inside them** | not counted | **93** (25 files × exactly 4), **86 distinct clips** | the hole was *inside* the files |

- **Mechanism:** `stack/scripts/aug120_pipeline.py` passed `--n` to the bridge and to the VLM and
  **omitted it for SAM3**, whose default is **4** (`ph0_sam3.py:387`, consumed at `:411` `[:a.n]`).
  Every batch got SAM3 on its first 4 clips **and printed `SAM3_RC=0`**. Fixed in place
  (`--n str(len(batch))`); ⚠️ **the fix does not retro-fill** — the 115 need a GPU re-run.
- **Root-cause class C18** (`RETRACTION_LOG.md`): *a defect found by a structural listing probe is
  bounded by that probe's granularity* — **a listing sees a MISSING file, never a SHORT one.**
  ⇒ **The standing check is a conservation count `n_out == n_in` per stage per batch.**

**Known gaps, each with its n — none silently dropped:**
1. 🟥 **115/201 clips have no perception layer.** Needs ~30 min GPU + a re-fuse; the fuser resumes,
   so only new records are written. **This is the only thing between this row and a complete layer.**
2. ⚠️ **`scene_vs_situations` fired 0/201** — the frozen situation detectors never ran on these
   batches and the v2 records carry no `situations` key. *Absence of an instrument, recorded as
   absence*, not a zero.
3. ⚠️ **`fused_w120val/` (the 600-clip baseline, NOT this row) still carries 4 records fused with a
   silently empty perception layer.** Correcting them would re-baseline the published 175/41/56 →
   flagged as a PI call, not silently redone.
4. ⚠️ `sign_text_status == pending_g1_gate` on **201/201** — **G1 is CLOSED at 0/31**, so sign text
   stays extraction-only and never reaches a goal token.
5. 🟥 **15 `goal_evidence: grounded` verdicts** rest on SAM3 sign tracks whose class reliability is
   flagged (⅔ of best crops had no sign) — a threshold study is scoped but not run.

**Owning document.** `TanitAD Research Lab/Data Engineering/Implementation/incoming/2026-08-15-aug120-fusion/AUG120_FUSION_RESULT.md`
(+ `MANIFEST.md`, `NEXT_4472_BUILD_INPUTS.md` for the follow-on build). Tests:
`stack/tests/test_ph1_fuse.py` 14 passed; full suite 2,812 passed / 0 failed / 17 skipped / 2 xfailed.

---

### 11.3 Alpamayo-augmentation COUNT LEDGER — every count re-derived from the bytes (BACKLOG E10) — MEASURED 2026-10-18

**Why this row exists.** BACKLOG E10 asked for the Alpamayo-augmentation counts to have "their own registry row" because the paper carried them INHERITED. ⚠️ **That premise had already gone stale**: at paper blob `c9c56706` (tip `d6a4ce9`) §7.15 states the A2 counts as *"MEASURED and registry-anchored"* to §11.1, and every A2 / aug120 figure the paper prints reproduces exactly below (the single exception is the denominator of the "4.3 %", see the cross-reference). What §11.1 / §11.2 / §12.4 did **not** give a reader is (a) **the bytes** — §11.1 pins the parquet's sha256, but its counts were produced by two earlier scripts whose outputs name a scratchpad path; (b) **the command** that yields each count, runnable from this repo; and (c) the counts in the **other layers** — the v7.2 label release that actually trains models, and the A2 ∩ parity chain that §12.4 states in prose.

**Evidence class.** Every row is **MEASURED by me, 2026-10-18**, by `count_alpamayo.py` over the artifacts in the table below, unless its class column says otherwise (two `ESTIMATED` hour figures; one row whose denominator is INHERITED card text). Counts are **RECORD counts** (rows, per-clip tallies, per-record key censuses), never file listings — the §11 counting rule. ⛔ **Quote an Alpamayo-augmentation count from here with its LAYER; the layer is part of the number.**

| layer | meaning | ledger groups |
|---|---|---|
| **PUBLISHED** | NVIDIA's PhysicalAI-AV corpus as released | `PUB*` |
| **EPISODE** | our episode build: the parity-train cache, the w120 caches, the S2 clip index | `B*` |
| **AUGMENTED** | an augmented **label release** we produced: the A2 augmentation set, the PH1-fused aug120 layer, the v7.2 labels | `A*`, `C*`, `D*` |

**Reproduce** (needs `pyarrow`; stdlib otherwise; byte-deterministic — two runs, different cwd, `cmp` identical):

```
PYTHONUTF8=1 python -I count_alpamayo.py --repo <a checkout holding the K4-K17 paths (tip d6a4ce9 layout)> \
    --a2-dir <dir holding K1 + K2> --dc <K3> --out counts.json [--skip-paper-pins]
```

`--skip-paper-pins` lets the counts run on a checkout whose paper blob is not `c9c56706` (the 114 counts are byte-identical on the `D:` checkout, whose paper blob differs; only the curated paper-line pins fail there, loudly).

Package: `FlyWheels/TanitAD_DataFlyWheel/incoming/2026-10-18-e10-alpamayo-counts/` (`count_alpamayo.py`, `counts.json`, `CONFLICTS.md`, `RESULT.md`). The script asserts its closure identities and every cross-artifact set equality (exit 1 otherwise); it writes **counts only — no clip id**. Run on registry blob `8a0ece41` / paper blob `c9c56706`.

**Artifacts counted — which bytes** (the sha256 is of the file as counted; "blob" is the git blob id at `d6a4ce9`):

| key | role | bytes | sha256 | blob @ d6a4ce9 |
|---|---|---|---|---|
| K1 | A2 `records.parquet` — HF `Sayood/tanitad-alpamayo2-augmentation` (uncommitted local copy; sha256 = the far-side LFS oid pinned in §11.1) | 25,970,018 | `ecae276db9969de115abb3caa1e87d97eae0535544be8f5edcc33ec45d925ed2` | — |
| K2 | A2 `selection_manifest.json` — same HF repo (uncommitted local copy) | 340,800 | `7d9f4a7950cfaec1d6600eae0dd61e1f623f38d53352b2e51e2fdc0645cf7bc3` | — |
| K3 | `metadata/data_collection.parquet` — `nvidia/PhysicalAI-Autonomous-Vehicles` (uncommitted local download) | 11,339,400 | `9624750cadabf8028264cc1404e75e81777654be9def06b00e35c9f834b173d5` | — |
| K4 | ego-derived road-class labels for A2 clips; `TanitAD Research Lab/Benchmarks & Evals/Research/2026-08-06-alpamayo-augmentation/aug_road_class.json` | 192,521 | `31e3b3c726596814c046c5d6c812cee2662169d1a6c8a23a212a3436a126f278` | `935959c818f8` |
| K5 | banked list of the A2 clip ids (4,729 lines); `TanitAD Research Lab/Architecture & Inference/Implementation/incoming/2026-08-17-thor-concurrency-pilot/alpamayo_clip_ids.txt` | 174,973 | `5f775c5f9a34c0d2320985214d51767bc7edb883b60d2e123033717a2bc6ea04` | `2258753341a5` |
| K6 | banked exclusion list: A2 clips inside parity train; `TanitAD Research Lab/Architecture & Inference/Implementation/incoming/2026-08-17-thor-concurrency-pilot/alpamayo_IN_parity_train_EXCLUDE_FROM_EVAL.txt` | 7,437 | `94878eb438a0a05959eeb9058a067f79cb6438da48456f8e5994f320cdeb0c2d` | `dab38341471e` |
| K7 | listing of the parity-train w120 cache on Thor (2026-08-17); `TanitAD Research Lab/Architecture & Inference/Implementation/incoming/2026-08-17-thor-concurrency-pilot/parity_ls.txt` | 108,061 | `ba3836ab0b9cab1a787f4925ac95ad73a0128d9a8331f67a78e4bcd0afa4816d` | `f9d56a6c1195` |
| K8 | committed per-clip sha256 membership oracle for the parity-train clip set; `stack/tanitad/data/parity_train_clip_digests.json` | 168,949 | `a26850df7eb47685c18dc770c787872cc0e24bb1bdb8feb543859ff0929a8a89` | `8eac035df3b2` |
| K9 | S2 clip index = the set of clips with a w120 cache (aug120 + w120val); `TanitAD Research Lab/Data Engineering/Implementation/incoming/2026-08-16-s2-v1-labels/review/labels_v2/clip_index.json` | 281,448 | `7c298893e17846758a76b5b68a7c21224457bba29332558b3a11e14d22d39b99` | `7bce763065c5` |
| K10 | aug120 fusion coverage lists; `TanitAD Research Lab/Data Engineering/Implementation/incoming/2026-08-15-aug120-fusion/raw/aug120_coverage.json` | 25,780 | `6ee4620dd140ab0f6c8b43dd3b388e186e2eabec1b7d00a3b18ad8216978c630` | `5bdf189c2ece` |
| K11 | aug120 fusion run summary; `TanitAD Research Lab/Data Engineering/Implementation/incoming/2026-08-15-aug120-fusion/raw/fused_aug120_summary.json` | 181 | `3b1d40843ac694ce6cc2ac9d8918cc2600bd453808bce2f87ead0601826770ae` | `2658597857df` |
| K12 | aug120 per-batch conservation accounting; `TanitAD Research Lab/Data Engineering/Implementation/incoming/2026-08-15-aug120-fusion/raw/fused_aug120_batch_accounting.json` | 5,200 | `2b200bb9741f4bc0203bd67b87490f81c1bbad9196569a0ee9b6ecba3d088b48` | `6b600bcc3830` |
| K13 | aug120 per-clip label-source map; `TanitAD Research Lab/Data Engineering/Implementation/incoming/2026-08-15-aug120-fusion/raw/fused_aug120_label_sources.json` | 18,910 | `5d4a3732a2ecfc53bbea3cbaaa278a5016837c7d0065e9a38504b5e77f7b2cd9` | `d457bf03b8b2` |
| K14 | v7.2 label release, train split; `TanitAD Research Lab/Data Engineering/Implementation/incoming/2026-09-04-v72-label-release/raw/s2_labels_v7.2_train.jsonl.gz` | 1,999,886 | `1f557d1cc4c061ef747cac6171a689447047ec368b52b90af26cb81debdd489e` | `d643acd0329d` |
| K15 | v7.2 label release, eval split; `TanitAD Research Lab/Data Engineering/Implementation/incoming/2026-09-04-v72-label-release/raw/s2_labels_v7.2_eval.jsonl.gz` | 65,787 | `78d908f0104b1468528bbb4f0b395ded0d3efc6ff6b57883636086abbba4695b` | `f587ec609893` |
| K16 | canonical val-40 lead index (ids); `TanitAD Research Lab/Architecture & Inference/Implementation/incoming/2026-08-18-thor-stranded-rescue/rescued_beyond_a11/leadwork/val40_lead_index.json` | 16,267 | `09fb8d1c360a61cbdf21152404a93d01df92b453c27aaab09d9c9b558d4f6eb8` | `6cc4b4b3a5ee` |
| K17 | val-40 lead index, anonymised (sha8 cross-check); `TanitAD Research Lab/Data Engineering/Implementation/incoming/2026-08-04-instrument-durability/raw/val40_lead_index_ANON.json` | 14,680 | `caaf48db379b228181f8221754e782987211e941d9555ceeebae8cd1761bdf45` | `20e069d29151` |

#### PUBLISHED layer — the corpus A2 was drawn from

| ID | what is counted | value | layer | artifacts | counting expression | evidence class |
|---|---|---|---|---|---|---|
| `PUB1` | clips in published corpus (data_collection.parquet rows) | **306,152** | PUBLISHED | K3 | `pq.read_table(dc).num_rows` | MEASURED 2026-10-18 |
| `PUB2` | distinct clip_id in data_collection.parquet | **306,152** | PUBLISHED | K3 | `len(set(clip_id))` | MEASURED 2026-10-18 |
| `PUB3` | A2 delivered clips found in data_collection.parquet | **4,729** | PUBLISHED | K3,K1 | `len(a2 & dc)` | MEASURED 2026-10-18 |
| `PUB4` | A2 clips / published clips (%) | **1.5447** | PUBLISHED | K3,K1 | `100*4729/306152` | MEASURED 2026-10-18 |
| `PUB5` | published clips x 20 s, in hours | **1,700.8** | PUBLISHED | K3 | `306152*20/3600` | ESTIMATED (20 s/clip assumed, not read from the file); 2026-10-18 |


#### AUGMENTED layer — the A2 augmentation set (`Sayood/tanitad-alpamayo2-augmentation`; extends §11.1)

| ID | what is counted | value | layer | artifacts | counting expression | evidence class |
|---|---|---|---|---|---|---|
| `A01` | A2 rows | **23,644** | AUGMENTED | K1 | `pq.read_table(records).num_rows` | MEASURED 2026-10-18 |
| `A02` | A2 distinct clip_id | **4,729** | AUGMENTED | K1 | `len(set(clip_id))` | MEASURED 2026-10-18 |
| `A03` | A2 columns | **12** | AUGMENTED | K1 | `table.num_columns` | MEASURED 2026-10-18 |
| `A04.auto_labeling` | A2 rows, task=auto_labeling | **4,729** | AUGMENTED | K1 | `sum(task=='auto_labeling')` | MEASURED 2026-10-18 |
| `A04.grounding_via_vqa` | A2 rows, task=grounding_via_vqa | **4,728** | AUGMENTED | K1 | `sum(task=='grounding_via_vqa')` | MEASURED 2026-10-18 |
| `A04.meta_action` | A2 rows, task=meta_action | **4,729** | AUGMENTED | K1 | `sum(task=='meta_action')` | MEASURED 2026-10-18 |
| `A04.trajectory` | A2 rows, task=trajectory | **4,729** | AUGMENTED | K1 | `sum(task=='trajectory')` | MEASURED 2026-10-18 |
| `A04.vqa` | A2 rows, task=vqa | **4,729** | AUGMENTED | K1 | `sum(task=='vqa')` | MEASURED 2026-10-18 |
| `A05.4rows` | A2 clips carrying 4 task rows | **1** | AUGMENTED | K1 | `Counter(Counter(clip_id).values())[4]` | MEASURED 2026-10-18 |
| `A05.5rows` | A2 clips carrying 5 task rows | **4,728** | AUGMENTED | K1 | `Counter(Counter(clip_id).values())[5]` | MEASURED 2026-10-18 |
| `A05.short_task` | task missing on the short clip(s) | **{grounding_via_vqa: 1}** | AUGMENTED | K1 | `tasks absent for clips with <5 rows` | MEASURED 2026-10-18 |
| `A06` | A2 rows with non-null error | **0** | AUGMENTED | K1 | `num_rows - column('error').null_count (column is null-typed)` | MEASURED 2026-10-18 |
| `A07.model_id` | A2 rows per distinct model_id | **{nvidia/Alpamayo2-Super: 23,644}** | AUGMENTED | K1 | `Counter(column('model_id'))` | MEASURED 2026-10-18 |
| `A07.quantisation` | A2 rows per distinct quantisation | **{NF4-backbone-4bit-UNVALIDATED: 23,644}** | AUGMENTED | K1 | `Counter(column('quantisation'))` | MEASURED 2026-10-18 |
| `A07.seed` | A2 rows per distinct seed | **{42: 23,644}** | AUGMENTED | K1 | `Counter(column('seed'))` | MEASURED 2026-10-18 |
| `A07.t0_us` | A2 rows per distinct t0_us | **{5100000: 23,644}** | AUGMENTED | K1 | `Counter(column('t0_us'))` | MEASURED 2026-10-18 |
| `A08.entries` | selection manifest entries | **4,800** | AUGMENTED | K2 | `len(json list)` | MEASURED 2026-10-18 |
| `A08.rows` | selected clips x 5 tasks | **24,000** | AUGMENTED | K2 | `5 * len(set(clip_id))` | MEASURED 2026-10-18 |
| `A08.t0` | manifest distinct t0_us | **[5,100,000]** | AUGMENTED | K2 | `sorted(set(t0_us))` | MEASURED 2026-10-18 |
| `A08.unique` | selection manifest distinct clip_id | **4,800** | AUGMENTED | K2 | `len(set(clip_id))` | MEASURED 2026-10-18 |
| `A09.in_manifest` | delivered clips that are in the manifest | **4,719** | AUGMENTED | K1,K2 | `len(a2 & manifest)` | MEASURED 2026-10-18 |
| `A09.off_manifest` | delivered clips NEVER in the manifest | **10** | AUGMENTED | K1,K2 | `len(a2 - manifest)` | MEASURED 2026-10-18 |
| `A09.off_manifest_rows` | rows carried by the off-manifest clips | **50** | AUGMENTED | K1,K2 | `sum(rows per clip in a2 - manifest)` | MEASURED 2026-10-18 |
| `A09.short_deficit` | rows missing from partially-delivered clips | **1** | AUGMENTED | K1 | `sum(5 - rows) over clips with <5 rows` | MEASURED 2026-10-18 |
| `A09.zero_row` | selected clips that produced ZERO rows | **81** | AUGMENTED | K1,K2 | `len(manifest - a2)` | MEASURED 2026-10-18 |
| `A09.zero_row_rows` | rows those clips would have carried | **405** | AUGMENTED | K1,K2 | `5 * len(manifest - a2)` | MEASURED 2026-10-18 |
| `A10.closure` | closure: selected rows - zero-row + off-manifest - short = delivered rows | **23,644** | AUGMENTED | K1,K2 | `24,000 - 405 + 50 - 1` | MEASURED 2026-10-18 |
| `A11.missing_pct` | missing rows as % of selected rows | **1.4833** | AUGMENTED | K1,K2 | `100*356/24000` | MEASURED 2026-10-18 |
| `A11.missing_rows` | rows missing vs selected x 5 | **356** | AUGMENTED | K1,K2 | `24,000 - num_rows` | MEASURED 2026-10-18 |
| `A12.clip_pct` | delivered clips / selected clips (%) | **98.5208** | AUGMENTED | K1,K2 | `100*4729/4800` | MEASURED 2026-10-18 |
| `A12.row_pct` | delivered rows / selected rows (%) | **98.5167** | AUGMENTED | K1,K2 | `100*23644/24000` | MEASURED 2026-10-18 |
| `A13.card_understatement` | missing rows (measured) / missing rows the card admits ('one') | **356** | AUGMENTED | K1,K2 | `356 / 1` | MEASURED numerator / INHERITED denominator; 2026-10-18 |
| `A14.delivered.highway` | delivered clips, road class highway | **384** | AUGMENTED | K4,K1 | `Counter(classes.get(clip,'unlabelled') for clip in delivered)` | MEASURED 2026-10-18 |
| `A14.delivered.intersection_rich` | delivered clips, road class intersection_rich | **1,241** | AUGMENTED | K4,K1 | `Counter(classes.get(clip,'unlabelled') for clip in delivered)` | MEASURED 2026-10-18 |
| `A14.delivered.unlabelled` | delivered clips, road class unlabelled | **1,137** | AUGMENTED | K4,K1 | `Counter(classes.get(clip,'unlabelled') for clip in delivered)` | MEASURED 2026-10-18 |
| `A14.delivered.unstructured` | delivered clips, road class unstructured | **83** | AUGMENTED | K4,K1 | `Counter(classes.get(clip,'unlabelled') for clip in delivered)` | MEASURED 2026-10-18 |
| `A14.delivered.urban` | delivered clips, road class urban | **1,884** | AUGMENTED | K4,K1 | `Counter(classes.get(clip,'unlabelled') for clip in delivered)` | MEASURED 2026-10-18 |
| `A14.labelled_complete` | delivered road-class-labelled clips carrying all 5 task rows / delivered labelled clips | **[3,592, 3,592]** | AUGMENTED | K4,K1 | `[count(rows==5), len] over delivered clips present in classes` | MEASURED 2026-10-18 |
| `A14.labelled_total` | road-class labelled clips (aug_road_class.json) | **3,592** | AUGMENTED | K4 | `len(classes)` | MEASURED 2026-10-18 |
| `A14.manifest.highway` | manifest clips, road class highway | **384** | AUGMENTED | K4,K2 | `Counter(classes.get(clip,'unlabelled') for clip in manifest)` | MEASURED 2026-10-18 |
| `A14.manifest.intersection_rich` | manifest clips, road class intersection_rich | **1,241** | AUGMENTED | K4,K2 | `Counter(classes.get(clip,'unlabelled') for clip in manifest)` | MEASURED 2026-10-18 |
| `A14.manifest.unlabelled` | manifest clips, road class unlabelled | **1,208** | AUGMENTED | K4,K2 | `Counter(classes.get(clip,'unlabelled') for clip in manifest)` | MEASURED 2026-10-18 |
| `A14.manifest.unstructured` | manifest clips, road class unstructured | **83** | AUGMENTED | K4,K2 | `Counter(classes.get(clip,'unlabelled') for clip in manifest)` | MEASURED 2026-10-18 |
| `A14.manifest.urban` | manifest clips, road class urban | **1,884** | AUGMENTED | K4,K2 | `Counter(classes.get(clip,'unlabelled') for clip in manifest)` | MEASURED 2026-10-18 |
| `A14.off_manifest_unlabelled` | off-manifest clips that are unlabelled | **10** | AUGMENTED | K4,K1,K2 | `count((a2 - manifest) not in classes)` | MEASURED 2026-10-18 |
| `A14.zero_row_unlabelled` | zero-row clips that are unlabelled | **81** | AUGMENTED | K4,K1,K2 | `count((manifest - a2) not in classes)` | MEASURED 2026-10-18 |
| `A15.s_per_clip` | sum(wall_s) / distinct clips (s) | **59.65** | AUGMENTED | K1 | `sum(wall_s)/4729` | MEASURED 2026-10-18 |
| `A15.wall_hours` | sum(wall_s) in hours | **78.36** | AUGMENTED | K1 | `sum(wall_s)/3600` | MEASURED 2026-10-18 |
| `A16.ade_vs_gt_m` | trajectory rows with ade_vs_gt_m | **4,474** | AUGMENTED | K1 | `count(ade_vs_gt_m is not None)` | MEASURED 2026-10-18 |
| `A16.both_or_neither` | trajectory rows with both / neither variant | **[0, 0]** | AUGMENTED | K1 | `[both, neither]` | MEASURED 2026-10-18 |
| `A16.min_ade_m` | trajectory rows with min_ade_m | **255** | AUGMENTED | K1 | `count(min_ade_m is not None)` | MEASURED 2026-10-18 |
| `A16.var_a` | trajectory rows with pred_xyz (variant A) | **4,474** | AUGMENTED | K1 | `'pred_xyz' in json(raw_json) and 'pred_xyz_shape' not in` | MEASURED 2026-10-18 |
| `A16.var_b` | trajectory rows with pred_xyz_shape (variant B) | **255** | AUGMENTED | K1 | `'pred_xyz_shape' in json(raw_json) and 'pred_xyz' not in` | MEASURED 2026-10-18 |
| `A17.answer_eq_cot` | meta_action rows where answer[0] == cot[0] | **4,729** | AUGMENTED | K1 | `count(answer[0]==cot[0])` | MEASURED 2026-10-18 |
| `A17.cot_distinct` | distinct meta_action cot strings | **1,103** | AUGMENTED | K1 | `len(set(cot[0]))` | MEASURED 2026-10-18 |
| `A17.cot_nonempty` | meta_action rows with non-empty cot[0] | **4,729** | AUGMENTED | K1 | `count(json(raw_json)['cot'][0] != '')` | MEASURED 2026-10-18 |
| `A18.est_hours` | A2 clips x 20 s, in hours | **26.3** | AUGMENTED | K1 | `4729*20/3600` | ESTIMATED (20 s/clip assumed); 2026-10-18 |

- `A12.clip_pct` — numerator includes the off-manifest clips; in-manifest delivered / selected is 98.3125 %
- `A13.card_understatement` — card text 'One task row of 24,000 missing (23,999)' is registry §11.1 INHERITED; not re-fetched here

#### EPISODE layer — A2 against the parity-train cache and the w120 caches (extends §12.4)

| ID | what is counted | value | layer | artifacts | counting expression | evidence class |
|---|---|---|---|---|---|---|
| `B01.ids_eq_parquet` | alpamayo_clip_ids.txt == parquet clip set | **yes** | EPISODE | K5,K1 | `set(lines) == set(clip_id)` | MEASURED 2026-10-18 |
| `B01.ids_lines` | alpamayo_clip_ids.txt lines (distinct) | **[4,729, 4,729]** | EPISODE | K5 | `[len(lines), len(set(lines))]` | MEASURED 2026-10-18 |
| `B02.listing_reproduces_oracle` | sha256(sorted ids joined by LF) == oracle clip_id_sha256_sorted | **yes** | EPISODE | K7,K8 | `sha256('\n'.join(sorted(ids)))` | MEASURED 2026-10-18 |
| `B02.oracle_n` | oracle n_clips / digests | **[2,400, 2,400]** | EPISODE | K8 | `[n_clips, len(clip_id_digests)]` | MEASURED 2026-10-18 |
| `B02.parity_clips` | parity-train cache listing: distinct *.v2ep.pt clip ids | **2,400** | EPISODE | K7 | `len({name[:-8] for name in lines if name.endswith('.v2ep.pt')})` | MEASURED 2026-10-18 |
| `B03.excl_eq_overlap` | exclusion list == derived overlap (set equality) | **yes** | EPISODE | K6,K7,K8,K1 | `set(excl) == listing_overlap == oracle_overlap` | MEASURED 2026-10-18 |
| `B03.excl_list` | banked exclusion list: lines / distinct | **[201, 201]** | EPISODE | K6 | `[len, len(set)]` | MEASURED 2026-10-18 |
| `B03.overlap_listing` | A2 clips inside the parity-train clip set (id listing) | **201** | EPISODE | K1,K7 | `len(a2 & parity_listing)` | MEASURED 2026-10-18 |
| `B03.overlap_oracle` | same, by the committed sha256 oracle | **201** | EPISODE | K1,K8 | `count(sha256(clip) in oracle)` | MEASURED 2026-10-18 |
| `B04.catalogue_pct` | overlap / ALL A2 clips (%) — the paper's 4.3 % | **4.2504** | EPISODE | K1,K7 | `100*201/4729` | MEASURED 2026-10-18 |
| `B05.a2_w120_by_split` | …of which per label_split | **{aug120: 201, w120val: 56}** | EPISODE | K1,K9 | `len(a2 & split) per split` | MEASURED 2026-10-18 |
| `B05.a2_with_w120` | A2 clips that have a w120 cache (A2 ∩ S2 clip index) | **257** | EPISODE | K1,K9 | `len(a2 & set(clip_index.clips))` | MEASURED 2026-10-18 |
| `B05.no_w120` | A2 clips with NO w120 cache | **4,472** | EPISODE | K1,K9 | `4729 - 257` | MEASURED 2026-10-18 |
| `B05.no_w120_pct` | …as % of A2 | **94.5654** | EPISODE | K1,K9 | `100*4472/4729` | MEASURED 2026-10-18 |
| `B05.s2_clips` | S2 clip index: clips / by label_split | **{total: 801, aug120: 201, w120val: 600}** | EPISODE | K9 | `len(clips), Counter(label_split)` | MEASURED 2026-10-18 |
| `B06.buildable_overlap` | buildable A2 clips inside parity train | **201** | EPISODE | K1,K9,K8 | `count(sha256(clip) in oracle for clip in a2 & s2idx)` | MEASURED 2026-10-18 |
| `B06.buildable_pct` | buildable contamination (%) — the registry §12.4 'quote 78.21 %' | **78.2101** | EPISODE | K1,K9,K8 | `100*201/257` | MEASURED 2026-10-18 |
| `B07.aug120_in_parity` | S2 split aug120: clips inside parity train / clips | **[201, 201]** | EPISODE | K9,K8 | `count(sha256(clip) in oracle) / len(split)` | MEASURED 2026-10-18 |
| `B07.w120val_in_parity` | S2 split w120val: clips inside parity train / clips | **[0, 600]** | EPISODE | K9,K8 | `count(sha256(clip) in oracle) / len(split)` | MEASURED 2026-10-18 |
| `B08.val40` | canonical val episodes / inside A2 records / sha8 cross-check agreements / in parity train | **[40, 6, 40/40, 0]** | EPISODE | K16,K17,K1,K8 | `[len(val40), len(val40 & a2), sha8 agreements, in-oracle count]` | MEASURED 2026-10-18 |

- `B02.parity_clips` — the committed corpus is 2,376 EPISODES after a 24-clip corrupt skip-set (parity.py:80-81); this listing and the digest oracle both enumerate 2,400 clip ids
- `B05.a2_with_w120` — 'has w120 video' is read from the S2 clip index (which enumerates the built w120 set), not from the video files, which are pod/Thor-side

#### AUGMENTED layer — the PH1-fused aug120 slice (extends §11.2)

| ID | what is counted | value | layer | artifacts | counting expression | evidence class |
|---|---|---|---|---|---|---|
| `C01.cov` | aug120 coverage lists (todo / v2_union / s3_union / no_v2 / no_s3 / no_ego / b184) | **{todo: 201, v2_union_ids: 201, s3_union_ids: 86, no_v2: 0, no_s3: 115, no_ego: 0, b184: 8}** | AUGMENTED | K10 | `len(list) per key` | MEASURED 2026-10-18 |
| `C02.sets_equal` | aug120 todo == v2_union == S2 aug120 split == banked exclusion list | **yes** | AUGMENTED | K10,K9,K6 | `set equality of four id sets` | MEASURED 2026-10-18 |
| `C03.sam3` | label_sources.json: clips / with a SAM3 source / without | **[201, 86, 115]** | AUGMENTED | K13 | `[len(sources), count(sam3 truthy), count(sam3 null)]` | MEASURED 2026-10-18 |
| `C04.acct` | batch accounting summed over 25 batches | **{clips_attributed_here: 201, with_alpamayo: 201, sam3_absent: 115, sam3_attributed_here: 86, corroborated: 88, conflicts: 10}** | AUGMENTED | K12 | `sum(batch[k]) per key` | MEASURED 2026-10-18 |
| `C05.summary` | fused_aug120_summary.json | **{corroborated: 88, conflicts: 10, with_alpamayo: 201, sam3_missing: 115, n_fused: 201, n_v2: 201, n_sam3: 86} (reason `AUG120_SAM3_STAGE_GAP`)** | AUGMENTED | K11 | `json.load` | MEASURED 2026-10-18 |
| `C06.sam3_pct` | SAM3 coverage % / gap % | **[42.79, 57.21]** | AUGMENTED | K13 | `100*86/201, 100*115/201` | MEASURED 2026-10-18 |
| `C07.gap_ratio` | true SAM3 gap / the '8 clips' first recorded (cov['b184']) | **14.375** | AUGMENTED | K13,K10 | `115 / len(b184)` | MEASURED 2026-10-18 |
| `C08.a2_join_rows` | A2 parquet rows for the 201 aug120 clips / per task | **[1,005, {trajectory: 201, meta_action: 201, auto_labeling: 201, vqa: 201, grounding_via_vqa: 201}]** | AUGMENTED | K10,K1 | `count(rows with clip in aug120) / Counter(task)` | MEASURED 2026-10-18 |
| `C09.a2_join_clips` | aug120 clips present in the A2 parquet | **201** | AUGMENTED | K10,K1 | `len(aug120 & a2)` | MEASURED 2026-10-18 |


#### AUGMENTED layer — the v7.2 label release (`s2-geom-v7` / vocab `v7`): NEW to the registry as a counted release

| ID | what is counted | value | layer | artifacts | counting expression | evidence class |
|---|---|---|---|---|---|---|
| `D01.eval` | v7.2 eval: records / distinct clip_id | **[147, 147]** | AUGMENTED | K15 | `[len(records), len(set(clip_id))]` | MEASURED 2026-10-18 |
| `D01.release` | v7.2 train+eval: distinct release | **{v7.2: 4,719}** | AUGMENTED | K14,K15 | `Counter(record['release'])` | MEASURED 2026-10-18 |
| `D01.schema_version` | v7.2 train+eval: distinct schema_version | **{s2-geom-v7: 4,719}** | AUGMENTED | K14,K15 | `Counter(record['schema_version'])` | MEASURED 2026-10-18 |
| `D01.train` | v7.2 train: records / distinct clip_id | **[4,572, 4,572]** | AUGMENTED | K14 | `[len(records), len(set(clip_id))]` | MEASURED 2026-10-18 |
| `D01.vocab` | v7.2 train+eval: distinct vocab | **{v7: 4,719}** | AUGMENTED | K14,K15 | `Counter(record['vocab'])` | MEASURED 2026-10-18 |
| `D02.eval_in_a2` | v7.2 eval clips present in A2 parquet | **147** | AUGMENTED | K15,K1 | `len(eval & a2)` | MEASURED 2026-10-18 |
| `D02.parity_overlap_breakdown` | the 201 A2 clips inside parity train, split by where they sit: [total, in v7.2 train, in v7.2 eval, off-manifest, in none of the three] | **[201, 190, 11, 0, 0]** | AUGMENTED | K14,K15,K7,K1,K2 | `[\|overlap\|, \|overlap&train\|, \|overlap&eval\|, \|overlap&(a2-manifest)\|, remainder]` | MEASURED 2026-10-18 |
| `D02.train_cap_eval` | v7.2 train ∩ eval | **0** | AUGMENTED | K14,K15 | `len(train & eval)` | MEASURED 2026-10-18 |
| `D02.train_in_a2` | v7.2 train clips present in A2 parquet | **4,572** | AUGMENTED | K14,K1 | `len(train & a2)` | MEASURED 2026-10-18 |
| `D02.train_in_parity` | v7.2 train clips inside parity train (oracle) | **190** | AUGMENTED | K14,K8 | `count(sha256(clip) in oracle)` | MEASURED 2026-10-18 |
| `D02.union_vs_a2_in_manifest` | v7.2 (train ∪ eval) / A2 ∩ manifest / equal? | **[4,719, 4,719, yes]** | AUGMENTED | K14,K15,K1,K2 | `[len(train\|eval), len(a2&manifest), equal]` | MEASURED 2026-10-18 |
| `D03.eval_TL` | v7.2 eval: traffic-light tactical goals | **RED 8 / GREEN 15 / YELLOW 3 / colourless 0 (sum 26); records with any TL goal 26, with a COLOURED TL goal 26, colourless-only 0, of 147; provenance ['vlm-cot']** | AUGMENTED | K15 | `same expression over the eval file` | MEASURED 2026-10-18 |
| `D03.train_TL` | v7.2 train: traffic-light tactical goals | **RED 376 / GREEN 363 / YELLOW 22 / colourless 18 (sum 779); records with any TL goal 779, with a COLOURED TL goal 761, colourless-only 18, of 4,572; provenance ['vlm-cot']** | AUGMENTED | K14 | `per record: [k for k in record['g_tac']['goals'] if k.startswith('TRAFFIC_LIGHT_REACT')]` | MEASURED 2026-10-18 |
| `D04.goal_provenance` | v7.2 train: g_tac.goals entries by provenance | **{vlm-cot: 3,472, geometry: 3,629, null: 5,474, alpamayo-structured: 3}** | AUGMENTED | K14 | `Counter(goal['provenance'] for all goals)` | MEASURED 2026-10-18 |
| `D04.records_with_vlm_cot_goal` | v7.2 train: records with >=1 provenance=='vlm-cot' goal | **2,708** | AUGMENTED | K14 | `count(any(goal.provenance=='vlm-cot'))` | MEASURED 2026-10-18 |
| `D05.cot_source.chain_of_causation` | v7.2 train: records with non-empty cot_source.chain_of_causation | **4,572** | AUGMENTED | K14 | `count(bool(record['cot_source']['chain_of_causation']))` | MEASURED 2026-10-18 |
| `D05.cot_source.cot` | v7.2 train: records with non-empty cot_source.cot | **4,572** | AUGMENTED | K14 | `count(bool(record['cot_source']['cot']))` | MEASURED 2026-10-18 |
| `D05.cot_source.meta_action` | v7.2 train: records with non-empty cot_source.meta_action | **4,572** | AUGMENTED | K14 | `count(bool(record['cot_source']['meta_action']))` | MEASURED 2026-10-18 |
| `D05.scene_provenance` | v7.2 train: scene.provenance values | **{alpamayo-grounding-box: 4,572}** | AUGMENTED | K14 | `Counter(record['scene']['provenance'])` | MEASURED 2026-10-18 |
| `D06.coc_eq_a2.eval` | v7.2 eval: records whose cot_source.chain_of_causation is byte-equal to the A2 auto_labeling chain_of_causation / records | **[147, 147]** | AUGMENTED | K15,K1 | `count(record.cot_source.chain_of_causation == json(A2[clip].auto_labeling.cot[0])['chain_of_causation'])` | MEASURED 2026-10-18 |
| `D06.coc_eq_a2.train` | v7.2 train: records whose cot_source.chain_of_causation is byte-equal to the A2 auto_labeling chain_of_causation / records | **[4,572, 4,572]** | AUGMENTED | K14,K1 | `count(record.cot_source.chain_of_causation == json(A2[clip].auto_labeling.cot[0])['chain_of_causation'])` | MEASURED 2026-10-18 |
| `D06.cot_eq_a2.eval` | v7.2 eval: records whose cot_source.cot is byte-equal to the A2 meta_action cot / records | **[147, 147]** | AUGMENTED | K15,K1 | `count(record.cot_source.cot == A2[clip].meta_action.cot[0])` | MEASURED 2026-10-18 |
| `D06.cot_eq_a2.train` | v7.2 train: records whose cot_source.cot is byte-equal to the A2 meta_action cot / records | **[4,572, 4,572]** | AUGMENTED | K14,K1 | `count(record.cot_source.cot == A2[clip].meta_action.cot[0])` | MEASURED 2026-10-18 |


#### Cross-reference — every Alpamayo-augmentation figure `Paper/TANITAD_PAPER.md` prints, against the ledger

Paper line numbers are for blob `c9c56706`; each curated line was machine-checked to contain the quoted form. `derived` is the ledger value (id in the 2nd column).

| claim | ledger id | paper lines | paper says | ledger says | status |
|---|---|---|---|---|---|
| PC01 A2 delivered clips | `A02` | 198, 2518, 3068, 3886, 3891, 3894, 6488, 6599 | 4,729 | 4,729 | MATCH |
| PC02 A2 delivered rows | `A01` | 2518, 6488 | 23,644 | 23,644 | MATCH |
| PC03 rows per task (x4) | `A04.trajectory` | 2519 | 4,729 | 4,729 | MATCH |
| PC04 grounding_via_vqa rows | `A04.grounding_via_vqa` | 2520 | 4,728 | 4,728 | MATCH |
| PC05 missing rows | `A11.missing_rows` | 2526 | 356 | 356 | MATCH |
| PC06 missing rows % | `A11.missing_pct` | 2526 | 1.48 | 1.4833 | MATCH |
| PC07 zero-row clips | `A09.zero_row` | 2526 | 81 | 81 | MATCH |
| PC08 zero-row rows (-405) | `A09.zero_row_rows` | 2526 | 405 | 405 | MATCH |
| PC09 off-manifest clips | `A09.off_manifest` | 2526 | 10 | 10 | MATCH |
| PC10 off-manifest rows (+50) | `A09.off_manifest_rows` | 2527 | 50 | 50 | MATCH |
| PC11 short-clip deficit (-1) | `A09.short_deficit` | 2527 | 1 | 1 | MATCH |
| PC12 urban | `A14.delivered.urban` | 2528 | 1,884 | 1,884 | MATCH |
| PC13 intersection_rich | `A14.delivered.intersection_rich` | 2528 | 1,241 | 1,241 | MATCH |
| PC14 highway | `A14.delivered.highway` | 2528 | 384 | 384 | MATCH |
| PC15 unstructured | `A14.delivered.unstructured` | 2529 | 83 | 83 | MATCH |
| PC16 aug120 fused clips | `C04.acct` | 2535 | 201 | 201 | MATCH |
| PC17 Alpamayo layer on 201/201 | `C04.acct` | 2536 | 201 | 201 | MATCH |
| PC18 SAM3 covered | `C03.sam3` | 2536 | 86 | 86 | MATCH |
| PC19 SAM3 coverage % | `C06.sam3_pct` | 2536 | 42.8 | 42.79 | MATCH |
| PC20 SAM3 gap clips | `C03.sam3` | 2536 | 115 | 115 | MATCH |
| PC21 gap first recorded as 8 clips | `C01.cov` | 2538 | 8 | 8 | MATCH |
| PC22 gap ratio 14.4x | `C07.gap_ratio` | 2538 | 14.4 | 14.375 | MATCH |
| PC23 SAM3 gap % (changelog) | `C06.sam3_pct` | 6489 | 57.2 | 57.21 | MATCH |
| PC24 A2 clips inside parity train | `B03.overlap_listing` | 198, 3068, 3072, 3894, 3923, 6599 | 201 | 201 | MATCH |
| PC25 '4.3 % contaminated' (any eval split built on the augmentation) | `B06.buildable_pct` | 199, 3073, 3924, 6600 | 4.3 | 78.2101 | **CONFLICT — denominator** (see below) |
| PC26 the card's 4,800 / 23,999 (retracted by the paper) | `A08.entries` | 2523, 3887, 3892, 6488 | 4,800 | 4,800 | MATCH |

⇒ **25 of 26 paper figures reproduce exactly.** The other one is PC25, and it is the registry's own §12.4 (C113) correction arriving at the paper: **`201 / 4,729 = 4.2504 %` is arithmetically right, but it divides by the CATALOGUE; a split can only contain clips that exist, and only 257 of the 4,729 have a w120 cache, 201 of which are parity-train: **78.21 %**.** The paper (blob `c9c56706`) still says "4.3 %" at L199, L3073, L3924 and L6600 and contains no "78.21". Logged in this package's `CONFLICTS.md`; the paper was NOT edited.

#### What this ledger adds that §11.1 / §11.2 / §12.4 did not state

1. **The v7.2 label release is built entirely from A2 clips.** All 4,572 train and 147 eval clip ids are A2 clip ids, train ∩ eval = 0, and (train ∪ eval) is **exactly** the 4,719 A2 clips that are in the selection manifest (`D02.union_vs_a2_in_manifest` = yes) — the 10 off-manifest clips are the only A2 clips outside it. Field-level lineage holds too: `cot_source.cot` is byte-equal to A2's `meta_action` cot on 4,572/4,572 train and 147/147 eval records, and `cot_source.chain_of_causation` to A2's `auto_labeling` chain_of_causation on 4,572/4,572 and 147/147. ⇒ the `vlm-cot` goals in `g_tac.goals` are derived from A2 text, by measurement.
2. **The traffic-light goal count, stated precisely.** In v7.2 train: RED 376 / GREEN 363 / YELLOW 22 / colourless 18; **779 records carry a TL goal, 761 of them with a colour** and 18 colourless (`state: unknown`). The sentence "779 … WITH THE COLOUR ATTACHED" in `CLAUDE.md` rule 2 therefore overstates the coloured set by 18; 779 is the any-TL-goal total. Layer: **AUGMENTED label release** — the PUBLISHED corpus has none (CLAUDE.md rule 2).
3. **Where the 201 parity-train A2 clips sit:** 190 in v7.2 **train**, 11 in v7.2 **eval**, 0 off-manifest. The 11 is independently corroborated by the 2026-09-18 digest-set artifact `…/2026-09-18-refcv6-eval-parity-clean/raw/oracle_intersections.json` (`v72_eval_INTER_parity_train` = 11) — a different script over different inputs — so the non-parity v7.2 eval set is 11/147 = 7.5 % parity-train-contaminated against any arm trained on the parity corpus. Already known and handled by the `eval128_clean` carve; stated here because it is an A2 count.

#### Limits of this ledger — what it does NOT establish

- **`B05.a2_with_w120` (257) is read from the S2 clip index**, which enumerates the built w120 set; the w120 *video* is Thor/pod-side and was not opened. Same for `B05.no_w120` (4,472).
- **The dataset card's numbers (4,800 clips / 23,999 rows / "one" missing row) are INHERITED** — the card is not banked in the repo and was not re-fetched. `A13` divides the measured 356 by the card's "one", so its denominator is INHERITED. The 4,800 that the paper correctly calls "the card's" is **also** the manifest size (`A08.entries`, measured) — two facts, one number.
- **`A10` is a bookkeeping identity** (24,000 − 405 + 50 − 1 = 23,644 holds by algebra for any manifest; a one-entry mutation of the manifest still closes it). Its worth is that the three terms were counted consistently. The *independent* cross-artifact check is `D02.union_vs_a2_in_manifest`, which a one-entry mutation turns `NO`.
- **`PUB5` / `A18.est_hours` assume 20 s per clip** (ESTIMATED); the files carry no durations. `PUB1` (306,152) is a row count of K3.
- **`C04` / `C03` come from the producing run's accounting JSON and label-source map**, which agree with each other and with the summary (asserted). The per-record fused files are HF-only: §11.2's vocabulary tallies (`g_str` 151/31/17/2, `g_tac_*`, voter majorities, the 15 `grounded` verdicts) are **not** re-derived here and keep their §11.2 class.
- **2,400 vs 2,376.** The parity-train membership (K7, K8) enumerates **2,400** clip ids; `CLAUDE.md` / `parity.py` call the corpus 2,376 *episodes* after a 24-clip corrupt skip-set. The 201 is membership in the 2,400; whether any of the 201 is among the 24 skipped cannot be told from these artifacts.
- **Text-artifact sha256s are of the LF blob bytes.** On a CRLF checkout (`D:` / `E:` with autocrlf) the worktree copies of K5–K13, K16 and K17 hash differently while parsing identically (measured: the `D:` checkout yields 114 counts byte-identical to the tip run, yet 11 of its 17 inputs differ in sha256 and size). Verify those by git blob id (`git hash-object --no-filters`), not by the sha256 of a worktree file. K1–K3, K14 and K15 are binary and checkout-independent.
- **v7.2 lineage is tested field-for-field only for `cot_source.cot` and `chain_of_causation`.** The `alpamayo.*` and `scene.*` blocks (`D05.scene_provenance` = `alpamayo-grounding-box` on all records) were censused, not re-derived from A2.

---


## 12. FROZEN-TRUNK READOUT LINE — what the v6 latent does and does not carry [TIER T0-DIAGNOSTIC throughout]

⛔ **Everything in this section is a WORLD-MODEL DIAGNOSTIC and may NEVER be quoted as driving
performance.** T1 capability claims live in §1.12, §1.13c and §5.

**Substrate:** frozen `v6F-SW-30k` snapshots (`/home/nvidia/ckpt_snaps`, fp16 weights-only).
**Estimator:** paired episode-cluster bootstrap throughout. **Instrument:** `pc6_linear_readout`
ridge — ⛔ **pass `intercept_col=-1`**; the default is deliberately the incumbent (biased) behaviour
so banked `pc6_ridge_*` JSONs under `…/incoming/2026-08-17-probe-positive-control/raw/`
reproduce bit-exactly (C92).

### 12.1 ⛔ The 40:1 pooling bottleneck is REFUTED — the ENCODER is the constraint (C104, 2026-08-18)

| | |
|---|---|
| **Design** | pre-registered; 4 pooling ratios (40:1 deployed / 10:1 / 4:1 / 1:1) differing **only in the kernel**, each forced to exactly 2,048 features by a **fixed random projection**, 5 seeds, 1,302 train / 1,507 eval windows in 70 episode clusters |
| **Result** | on the four rungs the hypothesis was built to explain, **removing the pool entirely moves r² by \|Δ\| ≤ 0.0002, CI containing zero on all five seeds** (`lead_closing` Δ = +0.00001 [−0.00597, +0.00504]) ⇒ **`R1 DROPPED` by its own criterion** |
| **Discriminator** | through the **same** deployed `AvgPool2d((4,10))` on the **same** windows, `facebook/dinov2-base` reads `lead_gap` **0.44997** vs ours **0.00496**, `ego_v0` **0.71733** vs **0.05240**, `lead_closing` **0.01713** vs **0.00000** |
| **Not capacity** | DINOv2-B/14 **86 M** params against our encoder's **87.3 M** |
| ⇒ | **the information is in our images, it SURVIVES the pool, and neither pooling nor corpus narrowness is the constraint. The encoder gap is 91×.** |

⚠️ **CONTROL CORRECTION (C109): `PC-2OBJ` — the positive control this result originally cited — is
INERT AT 40:1 BY CONSTRUCTION** (two *opposing* plants inside one cell cancel; at p40 it reproduced
the un-planted arm to 5e-05). **The verdict is unchanged** — `PC-LOCAL`/`PC-DIST` do fire (our own
trained tokens through the deployed pool: 0.0596 → 1.0000, K1 9/9) — **but PC-2OBJ must not be cited
as the control.**

### 12.2 ⚠️ Random init vs trained encoder — `ego_v0` only, and NOT as a ratio (C109 supersedes C106)

⛔ **Write this row from C109, never from C106.** C106 published *"random init beats the trained
encoder 3.6× on both rungs"*; C109 attacked it five ways.

| claim | status |
|---|---|
| `ego_v0`: random init reads better | ✅ **SURVIVES, with a real estimator** — paired episode-cluster bootstrap on Δr²c, **+0.150 [+0.055, +0.226], p(Δ>0) = 1.000**, positive in **27/27 cells** (3 init × 3 projection × 3 ridge seeds) |
| `lead_gap` half | ⛔ **DIES** — 0 of 27 cells CI-separated, p 0.71–0.76, **sign flips in 9/27** |
| the **3.6× ratio** | ⛔ **WITHDRAWN.** It compares a near-constant predictor (`pred_sd/gt_sd` 0.014) to a live one (0.89), and re-drawing the **ridge inner split** moves it to 2.8×/2.0× |
| C106's bracket `[0.1736, 0.2011]` | ⚠️ **a projection-seed SPREAD, not a confidence interval** |
| ⭐ **the reframing** | **our trained arm is NOT CI-separated from its own matched-random null** (`lead_gap` 0/9, `ego_v0` 3/9) while the random arm **is** (9/9) ⇒ **signal vs no-signal on one rung, not a ratio** |

**Mechanism, verified from the weights:** random init has residual fraction **0.0002**, cos **1.0000**
against its own linear path — it **is** the raw-pixel linear map; the trained arm **has moved**
(LayerScale **70× init**, residual **0.38**). **Trajectory:** `ego_v0` **0.1346 → 0.0801** and
`lead_gap` **0.0123 → 0.0059** from step 2000 → 9000, **then flat**. ⚠️ No snapshot exists before
≈step 9100 (whole-filesystem probe) — the step-0 sweep is **UNAVAILABLE**, not unretrieved.
⭐ **New and monitorable from step 0:** the trained token field is **rank-collapsed** — **97.6 %** of
token-channel variance in one direction, effective rank **1.223 vs 67.1–68.2**. A **co-symptom**
(PCA-whitening lifts both arms ~3× and closes nothing), but observable where the headline is not.

### 12.3 ⛔ At three seeds the linear-readout ladder's substantive count is ZERO (C107)

Of **87** banked separated-FAILs, re-read with the C92 repair **and** the C97 degeneracy guard, on
**both** repair routes: **58 dead on all three seeds · 11 flip to PASS (the positive controls) · 9
survive at \|K1B\|/gt_sd ≤ 0.013 — all `ego_yawrate`, one on a random-latent null · 9 seed-unstable ·
⭐ 0 SUBSTANTIVE.** Reproduction gate **3465/3465** fields identical.

⚠️ **A repair can DESTROY apparent stability:** the defective instrument picked the same α on all 3
seeds for **132 of 165** rows, the repaired one for **42** — a **3.1× drop caused by the repair**,
because the biased fit had frozen the α sweep. *(Counter-column, published: max K1 seed spread is
larger on the incumbent, 4.239 vs 2.812.)*
⛔ **Trivial-proxy result: the ego-speed SCALAR matches or beats the 2,048-dim latent on 120 of 154
paired rows** — and wins **all four** of the latent's only 3-seed-stable guarded PASSes.
⇒ ⛔ **"The v6 latent reads scene density" is WITHDRAWN — it is ~80 % `v0`.**

### 12.4 ⛔ PARITY: 201 of 4,729 Alpamayo clips are ALREADY IN THE TRAIN CORPUS (C112)

**MEASURED** against `physicalai-train-e438721ae894` — and **the live trainer reads exactly that
cache** (`--v2-cache …e438721ae894-w120-256x640cyl`, from `/proc/25477/cmdline`, not from a doc).
mtimes prove genuine selection membership, not later contamination.

⛔ **THE 4.3 % FIGURE IS WRONG IN THE FLATTERING DIRECTION — CORRECTED 2026-08-18 (C113). QUOTE
78.21 %.** 4.3 % is 201 of 4,729 *catalogue records*, but **a split can only contain clips that
EXIST**: only **257** of the 4,729 have w120 video built, and **201 of those 257 are parity-train**
⇒ **the Alpamayo eval split buildable today is 78.21 % contaminated — REF-A I-JEPA SCALE (~80 %)**,
not "the same class at smaller scale". ⇒ **ROOT-CAUSE CLASS: a contamination rate quoted over the
CATALOGUE rather than over the BUILDABLE SET. The denominator that flatters is the one that is easy
to count** — the `df`-reports-the-cluster family.

⭐ **And the 201 do not COINCIDE WITH the aug120 perception corpus — they ARE it, exactly.**
`fused_aug120_v2_index.jsonl` and `v3` both hash to `80632f17…`, **byte-identical to the exclusion
list, 201/201 = 100 %** inside parity train. Mechanism is one line — `aug120_pipeline.py:53`,
`todo = (records ∩ w120_corpus) − done`, where the w120 corpus **is** the parity geometry sibling.
**The cohort was SELECTED FROM the train corpus.** ⇒ *A matching count between two sets is a prompt
to test set EQUALITY, not a coincidence to note.*

⭐⭐ **THE OTHER DIRECTION IS WORSE AND NOBODY WAS LOOKING AT IT: 6 of the 40 canonical val episodes
(15.0 %) are inside the Alpamayo record set** — verified two ways, 40/40 `clip_sha8` agreements
against an independently banked artifact. Not *"an eval split contains train clips"* but ⛔ **"a
train corpus is about to swallow the deployed val"** — the episode set behind **every published
open-loop number** (881 stride-8 windows). **Blast radius TODAY is ZERO** (nothing trains on those
labels) and the **trigger is already scheduled: the 4,472-clip build.** ⛔ **No existing guard
fires** — `parity.py` §9 checks a cache against *its own* corpus digest, and an augmentation corpus
is a different corpus by construction. ⇒ **Whoever runs that build MUST call
`parity.filter_train_clips()` first.**

✅ **BLAST RADIUS ON PUBLISHED NUMBERS: ZERO** — all **73** JSONs in `taniteval/results/` opened;
`registry.py:288` lists three eval corpora, **none Alpamayo**; every registry hit sits in §11
*PRODUCED DATASETS*. The aug120 numbers that exist are **label-quality only**, and the ADE numbers
near the word "Alpamayo" are the **Alpamayo-2-Super model** on the 290-clip OOD-val corpus — a
different corpus.

⚠️ **Root cause: non-overlap was ASSUMED FROM PROVENANCE ("different source ⇒ disjoint") rather than
COMPUTED FROM IDS — but it was UNANSWERABLE, not lazy.** The manifest carries only
`clip_id_sha256_sorted`, a whole-list digest: a set **identity** that cannot test one element, and
the ids are pod-only. ⇒ **The fix is the missing ORACLE, not a reminder:** `parity.py` §10/§10b plus
committed per-clip `sha256` sets — **membership exact, enumeration impossible**, §9's confidentiality
rule preserved. The mint **refuses to write** unless its source reproduces the committed corpus
digest, and the chain re-walks inside the repo with **no pod access**. **Derived, never hand-listed**
(C99/C105) — the next 4,472 clips need no update.

**Owning documents:** `…/incoming/2026-08-18-pooling-ladder-ER10/`, `…/2026-08-18-c106-adversarial/`,
`…/2026-08-18-ladder-3seed/`, `…/2026-08-17-thor-concurrency-pilot/`; classes **C92, C97, C100,
C103, C104, C106, C107, C109, C112** in `RETRACTION_LOG.md`.

## 13. v7-tiny WORLD-MODEL LINE — the collapse-elimination arms [TIER T0-DIAGNOSTIC throughout]

⛔ **NOTHING IN THIS SECTION IS A DRIVING NUMBER.** Every row is T0 (world-model diagnostic).
Per `EVAL_DOCTRINE.md` a T0 number may never be presented as driving performance — these arms have
no scorer, no planner and no closed loop.

⛔⛔ **`lead_gap_m` IS A SUPERSEDED TARGET (C150) — every `lead_gap_m` cell in §13 was computed against it.** MEASURED over all 25,790 labelled frames: **4.8 %** of frames have no lead and took an **80.0 m default**, carrying **59.9 % of the total variance**, and 80.0 is **not** a sentinel outside the data (real leads reach **180.84 m**). Split into `lead_present` + `lead_range_m` (lead-present frames only), **the repair flips verdicts**: `scale1` and `champ30k` "beat pixels" on the defective target (t 4.23 / **10.28**) and do **not** on the sound one, where **every arm of ours is worse than a constant** and only frozen DINOv3 carries range (+0.0336). ⭐ Cause identified (E-DEC-25): the readout's **128→64 projection**, not its pooling — at the identical grid the *unprojected* tokens read **+0.0719** against the readout's **−0.1611**. Cells below are kept as the historical record and **may not be quoted as range decodability**; `n_agents` is unaffected. Raw: `…/raw/leadsplit.json`, `…/raw/rowladder.json`.

### 13.10 ⭐ THE DECISION ARMS OF 2026-08-27 — k4, omega, the O14 ladder

All T0-DIAGNOSTIC · parity train corpus · the `postrain30k` recipe unless noted ·
raws under `…/Architecture & Inference/Implementation/incoming/2026-08-27-*`.

| arm | one variable | steps | drift | nrmse | verdict |
|---|---|---|---|---|---|
| **`k4_30k`** | `--o5-k 4` (trainable) | 30k | **0.6701** (t 148.81) | 0.7682 | ⭐ **INTERACTION** — k INERT on the trainable line; the 2×2 closes (E-DEC-66; `PREREG_A7_K4_CELL.md`) |
| **`omega30k`** | `--cond-param omega_accel_v` | 30k | 0.6911 (t 149.16) | ⭐ **0.6911** vs 0.8115 | **MIXED — ADOPTED**: marginal null; nrmse −14.8 % (~4× the 3.5 % 2-seed band; single seed) (E-DEC-65) |
| `o14base2k` | w_o14=0 (+omega) | 2k | 0.4531 | 0.9876 | the ladder base; ⚠️ pixel-marginal NULL at 2k (Amendment B) |
| `o14fut01` / `o14fut10` / `o14rec10` | O14 fut 0.1 / fut 1.0 / rec 1.0 | 2k | 0.4576 / 0.4733 / 0.4704 | 0.9886 / **0.9746** / 0.9769 | gates PASS vs base; cos 0.18→0.24–25 under the aux (below decision grade) |
| `o14dr10` | fut 1.0 + SHUFFLED targets (DR) | 2k | **0.4533** (= base) | 0.9895 | the deliberate-regression arm behaves — exactly inert |
| **`o14fut30k`** | `--w-o14 1.0 --o14-mode fut` vs `postrain30k` (NO omega — one variable) | 30k | ✅ DONE 2026-08-28 (0.979 s/step, ckpt md5 `3e4a7443`) | **ABSORBED**: pixel-marginal **−0.0047 (t −3.09)** vs incumbent +0.0096 (t +5.11); drift 0.6709 (≈ band); nrmse 0.8288 (+2.1 %); cos_ctr 0.6043 (−5.5 % rel) | **the ABSORPTION PRIMARY** (E-DEC-67): R2 adopted into v7r; ⚠️ drift UNCHANGED — anti-displacement, not anti-drift. Raws: ladder package `raw/absorb_o14fut30k.json` etc. T0-DIAGNOSTIC |
| **`emao14_30k`** | o14fut30k line VERBATIM + `--o5-target ema` (config-diff CLEAN, one variable) | 30k | ✅ DONE 2026-08-29 (done:true, ckpt md5 `3a030ba2`) | **MM-E1 stage 2 = EMA-OUT on drift** (0.6952 vs 0.6709, +3.6 % — the 2k gain was warmup transient) **but the LARGEST PREDICTION GAIN ever on the trainable line**: cos_ctr **0.7524** vs 0.6043 (+24.5 %), nrmse **0.7466** vs 0.8288 (−9.9 %), absorption HOLDS (+0.0028, t 2.16, inside null) | E-DEC-69 opened for the prediction finding; ship-with-EMA is a PI decision (τ-ramp required if adopted); EMA×O14 interaction not separable from this pair. Raws: ladder package `raw/absorb_ema30k.json` etc. T0-DIAGNOSTIC |
| **`e4_l1_inno`** | o14fut10 line + `--o6-innovation` | 2k | ✅ DONE 2026-08-29 | drift **0.3551** (−25.0 %) · cos 0.0108 · nrmse 1.0162 | MM-E4 L1. ⛔ PRED-PAYS **and** its mechanism claim is VOID — the shuffled control reproduced −20.1 %. T0 |
| **`e4_l2_frozen`** | + `--o5-target frozen` | 2k | ✅ DONE 2026-08-29 | drift **0.3238** (−31.6 %) · cos 0.0377 · nrmse **10.9050** | MM-E4 L2. DEGENERATE (frozen target space the encoder leaves; scale calibration lost). The pre-committed frozen-teacher lever is hereby SPENT. T0 |
| **`e4_l3_combo`** | + both | 2k | ✅ DONE 2026-08-29 | drift 0.4001 (−15.5 %) · cos 0.0816 · nrmse 0.9979 | MM-E4 L3 — LESS effective than either alone; the two mechanisms interfere. T0 |
| **`e4_l4_crop`** | + `--o5-target-crop 0.8` | 2k | ✅ DONE 2026-08-29 | drift 0.4948 (**+4.5 %**) · cos **0.2105** · nrmse 0.9804 | MM-E4 L4 — ⭐ the informative cell: no drift change AND prediction kept, so the trade belongs to dynamics-perturbing terms, not to a law. T0 |
| **`e4_ctrl_shuf`** | + `--o6-innovation --o6-innovation-shuffle` | 2k | ✅ DONE 2026-08-29 | drift **0.3782** (−20.1 %) · cos 0.0066 · nrmse 1.0153 | ⛔ **THE DELIBERATE-REGRESSION ARM FIRED.** A meaningless constraint reproduces most of L1's “gain” ⇒ drift is trivially reducible and is a SYMPTOM, not a target. T0 |
| **`emao14_30k_tauramp`** | emao14_30k line + `--ema-decay-ramp cosine` (BYOL form; config-diff = {ema_decay_ramp, out}) | 30k | ✅ DONE 2026-08-30 06:1x UTC (ckpt md5 `a64aa48a`) | ⭐ **NEUTRAL — the τ-ramp changes nothing at 30k**: drift **0.6936** (t 148.16) vs fixed-τ 0.6952; nrmse **0.7408** vs 0.7466; cos_ctr **0.7513** vs 0.7524; absorption **−0.0019 (t −1.49) INSIDE_NULL**. Every Δ is **~20× smaller than the only seed spread this recipe has produced** (0.036 at 2k) | ⭐ **D-EMA-ADOPT CLOSED: τ stays FIXED at 0.996, `--ema-decay-ramp` DROPPED — the last open flag in the v7 recipe.** *"Fixed τ is known-suboptimal"* is true in general and does NOT bind at 30k, where 0.996 already sits inside the published band. ⚠️ Single seed at 30k — the claim is "indistinguishable at the resolution we have", not "identical". Raws `tau_drift/tau_nrmse/tau_absorb.json`; rig controls valid (constant reads 0.0000 exactly). **T0-DIAGNOSTIC** |

#### ⭐⭐ T1 — THE PROGRAMME'S FIRST CLOSED-LOOP CAPABILITY READ ON THE v7 LINE (2026-08-30)

**Tier T1 (PRIMARY).** 40 episodes / **6,924 windows**, `--grounding-readout`, **episode-cluster bootstrap** (`taniteval.ci`) — ⛔ never `overlapping_holdout_se`. Geometry AND context window ADOPTED FROM EACH CHECKPOINT (`t1_eval.adopt_ckpt_geometry`, b821ca01f): every run printed `{256, 640, 120.0, cylindrical, window 6}`. `ha` = the **hold-action echo control**.

| arm | ade_dense_m cl / ha | fde_last_m cl / ha | LAT_cross_mae_m cl / ha | LAT_heading_deg cl / ha |
|---|---|---|---|---|
| `emao14_30k` (EMA, fixed τ) | 14.069 / **13.879** | 26.297 / **26.131** | 1.310 / **1.124** | 94.63 / 95.13 |
| `o14fut30k` (incumbent) | 14.293 / **14.116** | 26.690 / **26.442** | 1.461 / **1.426** | 99.41 / 96.39 |
| `emao14_30k_tauramp` (EMA, ramp) | 13.864 / **13.806** | 26.076 / **25.951** | **1.072** / 1.170 | 94.19 / 92.06 |

⛔ **IN EVERY DISTANCE METRIC, FOR EVERY ARM, THE CLOSED-LOOP ARM IS WORSE THAN ITS OWN HOLD-ACTION CONTROL** — the model's own actions make it worse than freezing the action. All three `holdv0=LOSES_TO_HOLDV0`; all three `_longitudinal_claim_admissible=false`, so ⛔ **no longitudinal number from any of these arms is claimable** under the PI's 2026-08-16 anti-echo rule. Heading MAE ~95° is chance; `speed_bias_mps −10.381`; `target_speed_acc within_2.0_mps 0.146`. Sole exception: the τ-ramp arm's lateral cross-track (1.072 < 1.170), one metric on one arm.

⭐ **THE RESULT THAT IS NOT NEGATIVE: `copy_detector=CLEAN, echo_index 0.0000 vs GT 0.2113` on ALL THREE ARMS.** v1.x's entire failure was ECHO (S-curve 97.9 % open-loop → 0.0 % hold-action → ~5 % closed-loop). These arms do **not** echo — they also do not drive. The v7 line has traded *fake skill by echo* for *honest absence of skill*, which is exactly what the anti-echo control exists to reveal.

⚠️ **SCOPE, BINDING — DO NOT QUOTE THIS AS "v7 CANNOT DRIVE".** These are ~19 M-param **v7-TINY** arms trained on stage **S-W ONLY** with EVERY planner objective at zero (`--w-o1-ctrl 0 --w-o1-fact 0 --w-o1-scene 0 --w-o2 0 --w-o3 0`). They are a world-model trunk plus a grounding readout and were **never trained to drive**. The supported claim is that **the untrained-planner FLOOR is now measured at T1**.

⚠️ **S-rate is NOISE at this n, and an unplanned arm proved it.** S-rate(masked) cl/ha: EMA-fixed **0.2807 / 0.2105** (above control), incumbent **0.0702 / 0.1579** (below), τ-ramp **0.1404 / 0.2105** (below). ⭐ The τ-ramp and EMA-fixed arms are **T0-INDISTINGUISHABLE** (row above) yet land on OPPOSITE SIDES of the same control — direct evidence the S-rate gap is noise, not signal. ⇒ **the distance metrics, unanimous across all three arms, are the ones to trust**; per C160 no verdict is drawn from the S-rate/distance disagreement.

⚠️ `strategic` family **UNAVAILABLE** (needs `route_pred`/`route_gt`; a fidelity pass does not traverse the hierarchy) ⇒ `_complete=false`. A missing family is a WORK ITEM, not a pass. Raws `/home/nvidia/t1dumps/{emao14_30k,o14fut30k,emao14_30k_tauramp}/t1.json`.

| **`ema2k_s0`** / **`ema2k_s1`** | the `o14base2k` line verbatim + `--o5-target ema` (+`--seed 1` on s1); config-diff CLEAN (only the admissible set) | 2k | ✅ DONE 2026-08-28 (chain-run; md5 `fb71f49a`/`28b03198`) | 🔶 MIXED (MM-E1): drift 0.4002/0.3644 vs base 0.4531 (BETTER beyond spread) · cos_ctr 0.1336/0.0979 vs 0.1845 (WORSE beyond spread) · nrmse 0.9912/0.9954 vs 0.9876 | the P0 EMA-teacher bake-off; no verdict per the committed table; 30k-pair question → PI. Raws `…/2026-08-28-p0-ema-bakeoff/raw/`. T0-DIAGNOSTIC |

⚠️ ckpt md5s: k4 `c914e6a0a4b0ee7548b469408cacc53e` · omega `8cbd242b4e7c01fc6107f7874439d996` ·
ladder arms in the sweep logs. The 2k arms carry `--tac-vocab-version v6.0` EXPLICITLY
(head-matched to arm 1, which predates the v7-vocab mandate).

### 13.9 ⭐ THE POSTRAIN TRIO (2026-08-26) — and the retraction of the lever they were built to prove

⛔⛔ **READ THIS BEFORE QUOTING ANY DRIFT NUMBER IN §13.** These three arms retract
the claim the section was built around — *"initialisation determines groundedness;
distilled arms 0.175–0.365 vs scratch 0.614–0.642, non-overlapping"* (**C164**).

| arm | encoder | `--init-from` | steps | **drift** | ckpt md5 |
|---|---|---|---|---|---|
| **`postrain30k`** | trained | `distill_init.pt` | 30,000 | **0.6674** | `a58585883c279633c799a6f6968cc4b2` |
| **`postrain30k_seed1`** | trained | `distill_init.pt` | 30,000 | **0.6741** | `85c9ae2cfba3d487f9b0275fef3bf36c` |
| **`postrain30k_freeze`** | ⭐ **FROZEN** | `distill_init.pt` | 30,000 | **0.3905** | `5f5e5c92cd8fb3dc92f7b38580149689` |

**Recipe (all three, byte-identical except where noted):** `--stage S-W`, `--o5-form
l1`, `--w-o5 1.0 --w-o6 0.1`, O1/O2/O3 **off**, `--o5-k 8`, `--sigreg-subspaces 32`,
`--sigreg-slices 512`, `--spectrum-accum 43`, batch 8, `--v2-lru 64`, corpus
**`physicalai-train-e438721ae894-w120-256x640cyl`**. `postrain30k_seed1` differs
only in `--seed 1`; `postrain30k_freeze` only in `--freeze-encoder`.

⛔ **WHAT THEY RETRACT.** `postrain30k` and `splitp30k` are **both** `--init-from`
the same `distill_init.pt` at 30k and read **0.6674** vs **0.199** — *0.47 apart*.
⇒ **Initialisation cannot be the lever.** The old distilled/scratch separation was a
**confounded grouping**: the three "distilled" arms came from different recipe lines
than the five "scratch" ones, so the label stood for a bundle. **The crossed cell
that would have tested it (distilled init on a scratch-line recipe) was never run
until `postrain30k` accidentally was one.**

⭐⭐ **THE PROGRAMME'S FIRST RUN-TO-RUN VARIANCE ESTIMATE.** `postrain30k` **0.6674** vs
`postrain30k_seed1` **0.6741** ⇒ **~1.0 % on the drift metric.** ⇒ A 0.47 between-arm gap
is emphatically **not** seed noise, and every single-seed comparison in §13 may now
be read against a known variance for the first time.

⚠️ **CORRECTED 2026-09-02, AND THE DERIVED NUMBER MOVED WITH ITS INPUTS.** This table
and this estimate were built on **0.669 / 0.679**, which were **prose, not artifact**.
`…/2026-08-24-action-conditioning-and-heldout/raw/seedrep.json` reads **0.6674
(t 146.85)** and **0.6741 (t 143.23)**, and ⭐ **no banked artifact anywhere in the
Architecture & Inference tree reads 0.679** — a sweep of all 1,313 JSONs for a drift
`r` within 5e-4 returns one hit, and it is `rdw8p30k` band-8:16, a **different arm and
band**. Independently confirmed the same night: the MM-E19 k=8 pass recomputed
`postrain30k` from scratch and printed **+0.6674, t 146.85** — matching to four decimals
**and** on the t-statistic. ⇒ the variance estimate falls from the published **1.49 %**
to **1.00 %**, which *strengthens* the conclusion below rather than weakening it (a
smaller seed variance makes a 0.47 gap even less attributable to noise). Both
conclusions in this block stand: `0.6674 − 0.199 = 0.4684`, still "0.47 apart".
⛔ **The lesson is the one this registry exists to enforce:** a derived statistic
inherits its inputs' evidence class, so *"~1.5 % run-to-run"* was quoted as a MEASURED
programme constant while resting on two numbers that agreed with the doc beside them
and with no file on disk. Re-derive, never re-quote.

⭐ **WHAT REPLACED THE RETRACTED LEVER (E-DEC-61).** Six of seven **trained-encoder**
arms converge to drift **0.616–0.674** across 7.5k–30k steps and *both*
initialisations; the two **frozen-encoder** arms (0.199, 0.337) are the only ones
outside it. The load-bearing evidence is a **within-recipe trajectory** —
`postrain10k` **0.359** → `postrain30k` **0.6674**, same recipe, same init, only
training length differing. **Hypothesis: O5 MANUFACTURES drift when the encoder is
trainable**, because the cheapest way to satisfy `ẑ_{t+k} ≈ z_{t+k}` is an easier
target rather than a better prediction. `postrain30k_freeze` is the crossed cell,
pre-registered in `PREREG_FREEZE_CROSSED_CELL.md`.

⭐ **FIRST PARITY T1 (2026-08-27, both arms, 40 eps × 6,924 windows, episode-cluster bootstrap):** ADE dense **14.52 m** [11.55, 17.58] (trained) / **14.21** [11.23, 17.35] (frozen) vs CV floor 0.5352 — **neither arm drives**; `_longitudinal_claim_admissible: False` BOTH (LOSES_TO_HOLDV0, copy CLEAN) so every longitudinal figure is fidelity-diagnostic. Speed bias ≈ −(mean speed): the rollout sheds speed — **E-DEC-63's drift predictor wearing its T1 consequence**. Masked S-rate **0.2632** [0.1404, 0.4182] vs **0.0175** [0.0, 0.0556] (separated; trained = oscillatory jerk 185 m/s³, frozen = inert jerk 5.6 — neither is skill). Strategic + distance-keeping + sel_gap UNAVAILABLE (named work items); `paired_decision_grade` EMPTY (single-arm invocations — paired read queued). Full read: `…/incoming/2026-08-27-t1-parity-first/RESULT.md` + raw JSONs.

⚠️ **`postrain30k` also carries the programme's first T1 execution** (see
`T1_FIRST_RUN_FINDINGS.md`). ⛔ **Its longitudinal numbers are NOT admissible**:
`_longitudinal_claim_admissible: False`, `holdv0 = LOSES_TO_HOLDV0`, though
`copy_detector = CLEAN`. Per the 2026-08-16 rule they are **fidelity diagnostics,
not capability results**, and may not be quoted as driving performance.

⛔ **The crossed cell READ (2026-08-27): DEGENERATE** — drift 0.3905 (< 0.45) but held-out nrmse **0.9301 vs 0.8115** (+14.6 %, over the pre-registered 10 %). Freezing is NOT the v7 encoder policy; see `PREREG_FREEZE_CROSSED_CELL.md` OUTCOME and E-DEC-64. Its parity-T1 masked S-rate is **0.0175** vs the trained arm's **0.2632** (exploratory, raw in `…/incoming/2026-08-27-t1-parity-first/raw/`).

**Instrument:** drift from `latentmotion.py` (K-fold fit / per-clip score, 80
held-out clips, drift control t 143–147), raw at
`…/2026-08-24-action-conditioning-and-heldout/raw/seedrep.json` and
`…/raw/freezedrift.json` *(cited as `freezetest.json` until 2026-08-27 — that name was the armed chain's PLANNED output; the read that actually ran wrote `freezedrift.json`, now banked)*. **Eval tier T0-DIAGNOSTIC** except the T1 row above.

⚠️ **The §13 significance bar has moved.** `|t| ≈ 2.9`, not 2.0 — measured over 104
null draws (`taniteval/taniteval/null_calibration.py`, E-DEC-54/56). Several older
§13 cells sit at t 2–3 and are **not** separable from noise under it.

### 13.0 ⭐⭐⭐ `rdw8p30k` — the settled readout geometry at PARITY SCALE — COMPLETE at 30,000 (2026-08-24)

**The arm that re-scopes the whole collapse campaign.** Identical architecture and identical
two-term objective to the 2k tiny screen `rdw8` — **no teacher, no external target, no PSG** —
run on the sacred corpus for 30,000 steps. Sourced from raw JSON
(`TanitAD Research Lab/Architecture & Inference/Research/2026-08-19-simwam-analysis/raw/p30k_panel.json`).

| field | value |
|---|---|
| recipe | two-term (**O5 rollout + O6 SIGReg only**; O1/O2/O3 **off**), `--o5-k 1`, `--readout-grid 4 --readout-grid-w 8 --readout-dim 64`, `--sigreg-subspaces 32`, `--sigreg-slices 512`, `--o5-form l1`, `--w-o5 1.0 --w-o6 0.1` |
| encoder | `enc-dim 128`, `enc-depth 3`, `enc-heads 4` (0.97 M) · total **19,300,297** params, trainable 10,169,731 |
| train corpus | **`physicalai-train-e438721ae894-w120-256x640cyl`**, `require_parity` **true** |
| steps / batch | 30,000 / 8 · elapsed **29,758 s** on Jetson Thor · `summary.json` `done: true` |
| ckpt md5 | `6e382ebe721ba4b7df97e8305f695767` (verified BOTH sides of the pull) |
| gate | `INCONCLUSIVE` (`stage_gate.json`) |
| eval tier | **T0-DIAGNOSTIC** |
| estimator | paired LOEO over clips; probes fit lambda and PCA basis on the FIT split only; every panel carries a constant control at exactly 0.0000 and a raw-pixel floor |

| metric | `rdw8` (2k, 130 clips) | **`rdw8p30k`** | vs `rdw8` | vs RAW-PIXEL floor (paired) |
|---|---|---|---|---|
| participation val / held24 | 3.80 / 3.62 | **25.58 / 26.96** | — | — |
| predictor cos h=1 (z) | 0.0541 (3.99) | **0.6224 (30.55)** | — | — |
| speed | +0.2830 | +0.1482 | t −3.71 | +0.0326 (t 0.64) |
| `d_ego` | +0.3601 | +0.0963 | t −6.29 | +0.1744 (t 2.77) |
| `lead_gap_m` | −0.3290 | **+0.0063** | t 6.67, 22/24 | −0.0001 (t −0.01) |
| `n_agents` | −1.0407 | **−0.0180** | t 10.06, **24/24** | **+0.1976 (t 10.21, 24/24)** |

⭐ **Participation ~7×**, **predictor cos 11.5× the tiny arm and 3.3× the best previously measured
anywhere in the programme**, and **the first time any trained arm of ours beats the raw-pixel floor
on environment content** — with no external target of any kind.

⚠️ **Bounds, which are not small.** `n_agents` is still **marginally below the constant control**
(−0.0180 vs 0.0000) and **well below frozen DINOv3** (+0.2754); on this clip set the pixel floor
(−0.2156) is itself below the constant control, so clearing it is the weaker of the two bars.
`lead_gap_m` **+0.0063** is above the constant control and level with pixels, just under DINOv3
(+0.0294) — ⚠️ **on the SUPERSEDED target (C150); on the repaired one this arm reads `lead_range_m`
−0.0167, below a constant.** **Ego degrades** — which under E-DEC-17 is the least informative axis, because a frozen
RANDOM encoder reads the best speed of any arm.
⛔ **Confounded three ways** — corpus, steps and batch all moved. Direction unambiguous, cause not
isolated.

⭐ **Validity, checked rather than assumed (MEASURED pod-side):** **130 of 130** lead-corpus clips
are INSIDE the parity train corpus and **0** are in the val cache. ⇒ the ENV rows are **in-sample
for BOTH arms** — a valid contrast, **not** a generalisation claim — and the EGO rows are **held out
for both**. *(Clip ids are gated-confidential and live only on the pod; only the count was returned.)*

⛔⛔ **Consequence for the campaign:** E-DEC-7/14/17/18 were all measured on 2k tiny arms. Per
H-SCALE-2 that is valid for ARCHITECTURE and invalid for CAPABILITY LEVELS. The degeneracy
derivation stands as mathematics; the conclusions *"a frozen part is the only thing that works"* and
*"a teacher-free content source is the whole problem"* were drawn **inside the small-data regime**
and must be re-tested at parity before deciding the v7 design.

### 13.0d ⭐⭐⭐ `splitp30k` — frozen distilled encoder at PARITY, 30,000 steps — the first arm to beat the predictor floor AND carry high scene content

Frozen distilled encoder + trainable readout and predictor, O5+O6 only, `--o5-k 4`, PARITY corpus,
30,000 steps, batch 8. Raw: `…/2026-08-19-simwam-analysis/raw/gatec_panel.json` and
`gatec_meanpred.json`.

| field | value |
|---|---|
| train corpus | `physicalai-train-e438721ae894-w120-256x640cyl`, `require_parity` **true** |
| init / freeze | `init_from = distill_init.pt`, `--freeze-encoder` — **confirmed from the LIVE process args**, not the config's stage block (C146) |
| steps / elapsed | 30,000 / **27,041 s** on Jetson Thor · `summary.json` `done: true` |
| ckpt md5 | `4348cad27dbf1895654c40681d92ea97` (verified BOTH sides of the pull) |
| eval tier | **T0-DIAGNOSTIC** |

| metric (same 24-clip ENV set / 12-clip val) | `rdw8p30k` | **`splitp30k`** | `splitfrz10k` (130 clips) | frozen DINOv3 |
|---|---|---|---|---|
| **predictor `nrmse` vs constant floor** | **0.7903** ✅ | **0.8416** ✅ | 4.1757 ❌ | — |
| predictor cos h=1 (z) | 0.6224 (33.61) | 0.5481 (21.75) | 0.0007 (0.40) | — |
| participation val / held24 | **25.58 / 26.96** | 6.38 / 7.63 | 2.68 / 2.47 | — |
| `n_agents` | −0.0180 | **+0.3881** (t 28.21, 24/24) | +0.4156 | +0.2754 |
| `n_agents` vs raw-pixel floor (paired) | +0.1976 (t 10.21) | **+0.6037 (t 30.86, 24/24)** | +0.6313 (t 36.67) | +0.4911 |
| `lead_gap_m` | **+0.0063** | −0.0940 (t −6.22) | −0.0123 | +0.0294 |
| speed / `d_ego` | +0.1482 / +0.0963 | +0.0971 / −0.0399 | +0.2594 / +0.2939 | +0.4081 / +0.3238 |

⭐⭐⭐ **`splitp30k` is the FIRST arm in the programme to BEAT the constant-predictor floor AND carry high scene content.** It joins `rdw8p30k`, `scale1` and `champ30k` as the fourth arm ever to beat the predictor floor, and its `n_agents` **+0.3881 is above frozen DINOv3 (+0.2754)** and **30.86σ above raw pixels**. ⇒ **E-DEC-20's "no arm wins both axes" is SUPERSEDED.**

⭐ **AND THE FROZEN-FIELD PREDICTOR COLLAPSE WAS ALSO A SMALL-DATA ARTEFACT.** The same frozen encoder at 130 clips (`splitfrz10k`) gives `nrmse` **4.1757 — worse than a constant**; at parity it gives **0.8416 — beating it**. Freezing does **not** destroy the predictor; the 130-clip corpus did. That is the fourth conclusion of this campaign re-scoped by scale (after E-DEC-7/14/17/18).

⚠️ **THE COSTS ARE REAL AND ARE NOT ROUNDED AWAY.** (1) Its predictor is **worse than `rdw8p30k`'s** (0.8416 vs 0.7903) — freezing still costs prediction quality. (2) **`lead_gap_m` goes the WRONG WAY**: +0.0063 → **−0.0940**, below the raw-pixel floor (t −3.91) — ⚠️ on the SUPERSEDED target; on the repaired one it reads `lead_range_m` **−0.1611**, the worst of any arm, so the direction holds and the magnitude is larger (C150 / E-DEC-24) — **the two environment targets dissociate again**, so `n_agents` alone must never be quoted as "environment". (3) **Participation drops 4×** (25.58 → 6.38) and the pre-registered kill-gate REJECTS the arm on rank; that is weighed against C131/C135/E-DEC-7 (rank does not track capability) but it is not dismissed. (4) Ego degrades, `d_ego` **−0.0399 below the constant control** — least informative under E-DEC-17 (ego is free) but recorded. (5) ⛔ **It is TEACHER-DEPENDENT AT INIT**, so it does **not** satisfy the PI's "clear preference without pretrained labels"; the teacher-free question is unchanged and open.

⭐ **VALIDITY:** completed 30,000 steps, `summary.json` `done: true`, elapsed 27,041 s; ckpt md5 `4348cad27dbf1895654c40681d92ea97` verified on BOTH sides of the pull; `--freeze-encoder` + `init_from=distill_init.pt` + `require_parity` confirmed from the LIVE process args, not the config's stage block (C146). ⚠️ ENV rows are IN-SAMPLE for all parity arms (130/130 lead clips are inside parity train, 0 in val — MEASURED pod-side); EGO rows are held out.

### 13.0b ⭐⭐ `splitfrz10k` — frozen distilled encoder, 10,000 steps — the programme's best SCENE-CONTENT carrier, with a predictor worse than a constant

Frozen distilled encoder + trainable readout and predictor, O5+O6 only, `--o5-k 4`,
130-clip corpus, 10,000 steps. Raw:
`…/2026-08-19-simwam-analysis/raw/depth10k_panel.json` and `meanpred_all.json`.

⭐ **The freeze is verified by CONTENT at BOTH checkpoints**: all 41 `encoder.*`
tensors byte-identical to the distill init, **max|Δ| = 0** (2k and 10k alike),
while every trainable arm moved 0.08–0.33. *(The arm's own `config.json` reports
`'encoder': {'trainable': 972032, 'frozen': 0}` — that is the STAGE PLAN, not the
`--freeze-encoder` override. See **C146**.)*

| metric (24-clip in-sample ENV set) | `splitfrz` 2k | **`splitfrz10k`** | `rdw8p30k` | frozen DINOv3 |
|---|---|---|---|---|
| `n_agents` | +0.4035 | **+0.4156** (t 10.65, 24/24) | −0.0180 | +0.2754 |
| `n_agents` vs raw-pixel floor (paired) | +0.6191 (t 36.27) | **+0.6313 (t 36.67, 24/24)** | +0.1976 (t 10.21) | — |
| `lead_gap_m` | −0.0172 | −0.0123 | +0.0063 | +0.0294 |
| speed / `d_ego` | +0.2465 / +0.2878 | +0.2594 / +0.2939 | +0.1482 / +0.0963 | +0.4081 / +0.3238 |
| participation val / held24 | 2.28 / 2.17 | 2.68 / 2.47 | **25.58 / 26.96** | — |
| **predictor nrmse vs constant floor** | 0.9902 / 0.9982 | **4.8321** / 0.9982 | **0.7845** / 0.9978 | — |

⭐ **Highest `n_agents` in the programme — above `rdw8p30k` AND above a frozen
DINOv3 that never saw our data, on the same clips, 36σ over raw pixels — and it
HOLDS and improves over 5× more training,** with ego intact.
⛔ **Its predictor is WORSE THAN A CONSTANT** (nrmse 4.83 against a 0.9982 floor),
with **82 %** of its output a fixed offset and its h=1 head **grown 2.676×** — so
it is **miscalibrated, not dead**. ⚠️ The earlier reading "the predictor dies" is
superseded by this sharper one; the cos-only figure (0.1872 → 0.0007) was quoted
before the constant floor existed (**C149**).

⇒ **Content and prediction DISSOCIATE across arms, and no arm in the registry wins
both.** `splitp30k` (frozen distilled at PARITY scale) is the arm that tests
whether both are obtainable at once.

### 13.0c ⭐⭐⭐ THE PREDICTOR CENSUS — exactly three arms in the programme beat a constant predictor

> ⛔⛔ **READ THIS BEFORE QUOTING ANY `nrmse` BELOW — E-DEC-33, THE FULL
> 32-ARM CENSUS (MEASURED 2026-08-24, 10 held-out val clips).** Every `nrmse` in
> this section is essentially **UNCHANGED when the predictor's actions are
> replaced by a sequence from a random other moment.** Not a selected subset —
> **all 32 arms the programme has ever trained**:
>
> | | value |
> |---|---|
> | max RELATIVE change in `nrmse` from replacing every action with noise | **0.0919 %** |
> | median relative change | **0.0097 %** |
> | **arms exceeding 0.1 %** | **0 of 32** |
> | how far the prediction moves (‖d−d_shuf‖/‖d‖), range | 0.0027 – **0.1163** |
> | for scale: a **10 % LATENT** nudge moves `rdw8p30k` | **0.1768** |
>
> ⇒ **THE LARGEST ACTION RESPONSE ANYWHERE IN THE PROGRAMME (11.6 %) IS SMALLER
> THAN WHAT A 10 % PERTURBATION OF THE LATENT DOES (17.7 %).** The floor-beating
> arms are among the *least* action-sensitive: `rdw8p30k` 0.0077, `scale1`
> 0.0084, `rdw8s30k` 0.0125, `champ30k` 0.0305, `splitp30k` 0.0495.
> `…/2026-08-24-action-conditioning-and-heldout/raw/nrmse_shuf_census.json`
>
> ⚠️ **A TEMPTING PATTERN THAT DOES NOT HOLD, RECORDED SO IT IS NOT RE-DERIVED.**
> The five best-`nrmse` arms cluster at low action sensitivity, which looks like
> *"the better the predictor, the more it ignores actions"*. **Spearman(`nrmse`,
> action-sensitivity) = +0.048 over the 22 non-divergent arms — no monotone
> relation.** The apparent trend is a few extreme points. The mechanism in §3.2
> of the E-DEC-30 report stands on its own argument; it is **not** additionally
> supported by a correlation across arms.
>
> ⇒ **BEATING THE CONSTANT FLOOR IS NOT EVIDENCE OF AN ACTION-CONDITIONED WORLD
> MODEL.** These arms beat the floor by TEMPORAL EXTRAPOLATION — predicting that
> the scene continues — which is a real and non-trivial capability and is
> correctly recorded here. It is **not** the capability of answering *"what
> happens to the scene if I brake?"*, and this census must never be cited for
> that. The full channel factorial (`raw/actchan.json`, 444 windows, 3 arms,
> positive control passing on all three) puts the action pathway at **2–9 %** of
> the latent pathway, with a hard-left→hard-right sign flip moving `rdw8p30k`
> by **1.1 %**.
>
> ⚠️ **The C149 floor did its job and is not in question** — it is why "≈ a
> constant" is 16 arms rather than a ranking of noise. The gap C149 did not
> close is that a *constant-predictor* floor cannot distinguish extrapolation
> from action-conditioning; only a **shuffled-action** control can, and that
> control did not exist until E-DEC-30. ⇒ **Any future row in this census
> carries `nrmse` AND `nrmse_SHUFFLED` side by side.** A row with only the
> former is incomplete in the same way an ADE-only eval is incomplete.
>
> The fix under test is **O11-CF** (`train_v6_staged.py`), pre-registered with
> four outcomes in `PREREG_O11_COUNTERFACTUAL_ACTION.md`.

`meanpred_all.json` — 30 finished arms re-scored against the floor **C149** added
(`nrmse = ||d̂ − t|| / ||t||` versus a dataset-mean-delta predictor;
`nrmse_zero` = 1.0 by construction), h=1, 10 held-out val clips. `rdw8s30k`
excluded: its checkpoint is a mid-run periodic save.

| verdict | n | arms (nrmse) |
|---|---|---|
| **BEATS a constant** | **3** | `rdw8p30k` **0.7845** · `scale1` **0.8200** · `champ30k` **0.9348** |
| ≈ a constant | 16 | every healthy 2k arm — `o5k4` 0.9988 · `o5k8` 0.9984 · `o5k16` 0.9984 · `splitfrz` 0.9902 · `postrain10k` 0.9967 |
| **WORSE than a constant** | 11 | all four O1 (`o1sgw3` **22.72**, `o1sg` 17.47) · all five PSG (`psgenc01` **32.38**) · `frzrand` 3.98 · `splitfrz10k` 4.83 · `rdw8o3` 1.07 |

⭐ **The separation is exact and was checked programmatically, not by eye:** every
arm that beats the floor is **30,000 steps on the PARITY corpus**; every
30k-parity arm beats it; **no sub-30k arm ever does** (`arms <30k that beat` = **[]**,
`30k arms that do not` = **[]**). `champ30k` and `scale1` do it at **batch 4**.

⚠️⚠️ **This census CANNOT separate steps from data** — all three winners are 30k
*and* parity, always together. `rdw8s30k` (30k on 130 clips) is the arm that
separates them and its verdict is pre-registered.

⭐ **A single-number screen falls out:** `mean_fraction_of_prediction` orders the
three classes almost perfectly — BEATS **0.0719 / 0.1148 / 0.1790**, ≈constant
~0.34–0.82, WORSE 0.73–0.87. **A predictor whose output is mostly a fixed offset
is the failure mode**, and this detects it without any baseline arm.

⛔ **Consequence for every row in §13:** a predictor `cos` with a permutation `z`
establishes *there is signal*, never *the predictor works*. Rows written before
2026-08-24 quote the former. **The `--o5-k` depth ranking is entirely inside the
floor** (0.9988 / 0.9984 / 0.9984 against 0.9981 / 0.9975 / 0.9985) and its
ordering does not even match the cos ordering it was drawn from.

### 13.1 `champ30k` — two-term (LeWM-style) + k=1 + 32 SIGReg subspaces — COMPLETE at 30,000

The first arm in the programme whose predictor **beats the HOLD baseline at all**, and the arm
E-PROOF-1 was built to adjudicate. Sourced from raw JSON
(`TanitAD Research Lab/Architecture & Inference/Research/2026-08-19-simwam-analysis/raw/e_proof1_champ30k.json`).

| field | value |
|---|---|
| recipe | two-term objective (**O5 rollout + O6 SIGReg only**; O1/O2/O3 **off**), `--o5-k 1`, `--sigreg-subspaces 32`, `--sigreg-slices 512`, `--o5-form l1`, `--w-o5 1.0 --w-o6 0.1` |
| steps | 30,000 |
| eval corpus | `physicalai-val-0c5f7dac3b11`, **12 clips**, parity `true` |
| eval tier | **T0-DIAGNOSTIC** |
| estimator | episode-cluster bootstrap; probes fit lambda and PCA basis on the FIT split only |

**A - RANK** — participation **6.489** (n=1680, d=2048, top-8 share 0.8805).
⛔ Recorded as FAIL against `O6_PARTICIPATION_FLOOR = 8.56`, **and that FAIL is NOT admissible as of
2026-08-23**: §13.3 shows no live instrument reproduces 8.56, and the reference is d=1024 against
this arm's d=2048. **Status of the rank gate: UNDECIDABLE, not failed.**

**B1 - PREDICTOR vs HOLD** — the positive result, and it is narrow:

| horizon | explained movement | CI95 | beats HOLD |
|---|---|---|---|
| h=1 (0.1 s) | **+0.1303** | [+0.1079, +0.1512] | **yes — the first in the programme** |
| h=2 (0.2 s) | **-0.0** | [-0.0, +0.0] | no |
| h=4 (0.4 s) | **-0.0** | [-0.0, -0.0] | no |

⚠️ **The h>=2 rows are EXACTLY zero with a ZERO-WIDTH CI, which is a signature, not a small effect.**
`EM = 1 - ||z_hat - z_plus||^2 / ||z - z_plus||^2` is identically 0 iff `z_hat = z`, i.e. **the
predictor returns its input unchanged**. Read together with B2 below, the arm behaves as an
**identity map beyond one tick** — and that is now **MEASURED, not inferred: H-PROOF-2 SUPPORTED**
(`…/2026-08-19-simwam-analysis/raw/h_proof2_identity.json`, 8 held-out val clips).
`mean||z_hat(h) - z_last|| / mean||z_true(h) - z_last||` reads **0.0002 at h=2** (0.008 against a
true motion of 46.19) and **0.0002 at h=4** (0.008 against 49.22), while the action-sensitive
control arm `fixed` reads **0.207 / 0.154** on the same probe -- three orders of magnitude larger,
which is what shows the probe measures the arm rather than the harness.
⇒ read with B2, **the two-term recipe learned the TRIVIAL SOLUTION: copy the input, ignore the
actions.** Beating HOLD at h=1 is its only non-trivial behaviour.
⚠️ `fixed` is not thereby a healthy predictor (0.15-0.21 is still near-identity; its h=1 ratio of
30x overshoots because its own latent barely moves, 0.093/tick against champ30k's 42.6). The
contrast is decisive about IDENTITY, not a certificate for `fixed`.

**B2 - COUNTERFACTUAL DIVERGENCE (anti-echo)** — ⛔ **THE "ACTION-BLIND" VERDICT IS RETRACTED
(C137, 2026-08-23). The predictor IS action-conditioned; the metric was confounded.**

The original statistic divided by **true per-tick latent movement**, which is a property of the
ARM, not of the predictor, and spans **0.088 to 41.3 across our arms — a factor of 468**. Two
predictors with identical action sensitivity therefore score up to 468x apart, and champ30k's
"0.0000" meant only *its delta is small in absolute terms*.

Re-measured scale-free — normalising by the predictor's OWN delta,
`rel = ||z_hat(a x100) - z_hat(a)|| / ||z_hat(a) - z_t||`
(`…/2026-08-19-simwam-analysis/raw/action_response_scalefree.json`, 6 val clips):

| arm | relative action response | old (confounded) divergence |
|---|---|---|
| **champ30k** | **0.7194** | 0.0000 |
| `lewm` | 0.5426 | 0.000 |
| `lewm_o1` | 1.1640 | 1031.8 |
| `lewm_o1_detach` | 0.7806 | 254.5 |
| `fixed` | 0.8358 | 925.3 |

**Every arm is substantially action-conditioned. No arm ever ignored actions.**

⭐ Corroborated independently at the WEIGHT level
(`…/raw/wiring_audit.json`): `FiLM.to_scale_shift` is **exactly zero at init**, so its norm is the
entire learned action pathway — champ30k's is **10.92**, the LARGEST of all five arms (2.15x
`fixed`'s 5.08), and its residual heads grew **55.4x** past the down-scaled init. A starved action
path was the first hypothesis and the weights refute it.

⭐ **THE REAL DEFECT, and it is sharper than the retracted one: OUTPUT MAGNITUDE and HORIZON DECAY.**
champ30k's delta is **0.264x the true movement at h=1** (~4x too small) and **0.0002x at h>=2**
(the identity map, §13.1 B1 / H-PROOF-2, which never used this metric and is unaffected). No arm is
magnitude-calibrated: `lewm` **0.020x**, `lewm_o1_detach` **3.57x**, `lewm_o1` **17.6x**,
`fixed` **25.8x**. ⇒ the lever is the delta's SCALE and its decay with horizon, NOT the action
wiring. This also reframes `RESIDUAL_HEAD_INIT_SCALE = 1e-3`: it removed a 1000x-too-large delta and
left us ~4x too small at h=1.

⛔ **ROOT-CAUSE CLASS (C137): a ratio whose DENOMINATOR is not held fixed across the things being
compared** — the same scope family as §13.3's floor and as `df` / `free` / cgroup / `step_s`.

**C - DECODABILITY** — does not clear the raw-pixel floor, and the point estimates are not even
significantly positive (n=700, d=128 PCA, lambda on the FIT split):

| target | latent | pixel floor | frozen DINOv3 | constant control |
|---|---|---|---|---|
| speed | +0.2557 **[-0.4179, +0.3855]** | +0.1976 [-0.1099, +0.3440] | **+0.5045** [+0.1982, +0.5509] | 0.0000 [0, 0] |
| `d_ego` | +0.2256 **[-0.3662, +0.3597]** | +0.1820 [-0.0875, +0.2984] | **+0.5588** [+0.2137, +0.6285] | 0.0000 |
| yaw-rate | -0.0102 [-0.0753, +0.0002] | +0.0049 [-0.1148, +0.0160] | -0.0005 | 0.0000 |

⚠️ **The latent's CI straddles zero on every target**, so "the latent decodes speed at +0.26" is
NOT a supported statement; the honest reading is *indistinguishable from the pixel floor and from
zero*. The **constant control reads exactly 0.0000 with zero width** on all three, which is what
makes the rest of the panel trustworthy. Frozen DINOv3 on the **same clips, same probe** separates
cleanly on two of three, so the target IS decodable and this representation does not carry it.

**VERDICT — `PASS_ALL: false`, and the gate-by-gate reading CHANGED on 2026-08-23 (C137):**

| gate | status |
|---|---|
| **A** rank | **UNDECIDABLE** — the 8.56 floor is not reproducible and is measured at half this arm's `d` (§13.3). Neither pass nor fail. |
| **B1** beats HOLD | **PASSES at h=1 only** (+0.1303 [+0.1079, +0.1512]); identity map at h>=2. |
| **B2** action-conditioned | **PASSES** — relative action response **0.7194**. The earlier FAIL was the retracted metric. |
| **C** decodable above pixels | **SPLIT — and the split is the finding (E-DEC-1, 2026-08-23).** `z_op` (AFTER the 4×4 readout) does NOT beat the pixel floor (`z_op − pix` t = 0.71 on speed). But the **ENCODER TOKENS DO, decisively**: `enc − pix` **+0.2535 (t = 3.68), 12/12 episodes** on speed and **+0.3603 (t = 4.21), 11/12** on `d_ego`, and the encoder is statistically indistinguishable from frozen DINOv3 on `d_ego`. ⇒ **the trunk learned; the readout discards it.** The original FAIL judged `z_op` and concluded about the encoder. |

⇒ the arm proves the collapse can be *prevented* (H-RANK-11) and that the predictor *is* action-
conditioned, **without proving the representation learned anything a raw pixel does not already
carry**. The binding failure is **C (decodability)**, supported by the magnitude/horizon defect in
B1-B2: a correctly-directed delta at ~1/4 the right size one tick out, and none at all thereafter.

### 13.2 The O1 coupling — rank versus action-response strength (H-RANK-18, MEASURED 2026-08-23; divergence column superseded by C137)

Matched 2k-step arms, same 130-clip corpus, same instrument, `.../raw/h_rank18_readout.json`:

| arm | terms | participation (held24 / val) | divergence x100 actions | v0 x3 |
|---|---|---|---|---|
| `lewm` | O5+O6 | **4.43** / 3.42 | **0.000** | 0.000 |
| `lewm_o1` | O5+O6+**O1** | **2.94** / 2.59 | **516.6** | 388.5 |
| `fixed` | all six | 2.94 / 2.61 | 474.9 | 1159.8 |

**O1 is the single term that BOTH buys action-conditioning AND causes the collapse.** Adding it to
the collapse-free recipe restored divergence from exactly zero *and* returned participation to the
six-term value to three significant figures. **H-RANK-18 REFUTED** — the two failure modes are
coupled, not separable by adding O1 at full weight.
⚠️ These are **NON-PARITY 130-clip arms at 2k steps**: the admissible read is the *shape* across
matched arms, never an absolute number, and none is comparable to §13.1's parity numbers.

### 13.3 ⛔ THE PARTICIPATION FLOOR IS NOT REPRODUCIBLE, AND A SCALAR FLOOR IS NOT VALID (2026-08-23)

Frozen DINOv3 ViT-L/16, patch tokens mean-pooled per frame, through **`spectrum_report` itself**
(the gate's own function), **n=1440 in every row**:

| sample | participation |
|---|---|
| 12 physicalai-val clips — *the corpus `8.56` is sourced to* | **5.756** |
| 130-clip lead corpus — *the corpus `40.77` is sourced to* | **20.228 +- 0.327** |
| 130-clip lead corpus, full n=5617 | **20.516** |

**Neither published number survives.** The **3.51x** between rows one and two is **episode diversity
alone** — same encoder, same d=1024, same n=1440, same instrument, only the clips differ
(**H-RANK-23 SUPPORTED**). Sample size is **not** the confound (**H-RANK-21 REFUTED**): a synthetic
control with closed-form truth reads **0.974x / 1.002x** of truth at n=1440 for the concentrated
spectra we actually have, and the real bank is flat in n (19.29@360 -> 20.52@5617).

A participation value is comparable only at matched **CORPUS**, matched **EPISODE COUNT** and
matched **AMBIENT DIMENSION**. ⛔ **No arm may currently be failed on the O6 participation clause**,
and ⛔ **the reverse claim is equally inadmissible** — champ30k is d=2048 and every banked reference
is d=1024, so "6.489 beats 5.756" is not supported either. Recorded in code beside the constant
(`stack/tanitad/models/v6.py`, `O6_PARTICIPATION_REFERENCES`) and pinned by
`stack/tests/test_participation_floor_provenance.py`.
**ROOT-CAUSE CLASS: a number true for one scope, quoted where that scope does not apply** — the
`df` / `free` / cgroup / `step_s` family, this time inside a gate that decides.

**Raw artifacts** — all under `TanitAD Research Lab/Architecture & Inference/Research/`:

* `…/2026-08-19-simwam-analysis/raw/e_proof1_champ30k.json` — the §13.1 battery
* `…/2026-08-19-simwam-analysis/raw/h_rank18_readout.json` — the §13.2 O1 coupling
* `…/2026-08-19-simwam-analysis/raw/h_rank16_floor_reconcile.json` — DINOv3 on the 130-clip corpus, swept in n
* `…/2026-08-19-simwam-analysis/raw/h_rank16_floor_valclips.json` — DINOv3 on the 12 val clips (the apples-to-apples floor)
* `…/2026-08-19-simwam-analysis/raw/h_rank21_partic_nbias.json` — the synthetic finite-n control with closed-form truth


---

## ⭐ 2026-09-07 — THE `os` ADE DISAGREEMENT IS SETTLED: CROSS-RIG ARGMAX TIE-BREAKING, NOT AN INSTRUMENT DEFECT

⛔ **This registry states `os` = 0.2975 with NO caveat.** That figure is the **A40 roll**. Two other
independent rigs read **0.2965**, and `os_navzero` reads 0.3926 against the registry's 0.3928. A
reader quoting 0.2975 as a settled absolute is quoting one rig's tie-break.

**MEASURED, three independent surfaces, refcv4b @ 40,284 (md5 `99b573e8277d94a5e3bfbf630cb4d751`)
on the 141-episode / 4,823-window B1 v7.2 EVAL grid:**

| arm | A40 (this registry) | Thor | dev-box RTX 4060 |
|---|---:|---:|---:|
| `os` | 0.2975 | 0.2965 | **0.2965** |
| `os_navzero` | 0.3928 | — | **0.3926** |
| `ha` / `ha0` / `ha0_ext` | 0.2996 / 0.6723 / 0.2874 | exact | **bit-exact** |

⭐ **THE DISCRIMINATOR IS THAT THE MODEL-FREE ARMS ARE BIT-EXACT ON ALL THREE** — 66 of 66 rows
across all four families. ⇒ it is **not** the grid, **not** the join, **not** the analysis path and
**not** the tool. The only thing that differs is the model's own **discrete selection**: an argmax
over **117 anchors** whose top scores are near-equal resolves differently under different
floating-point orderings. ⇒ **cross-hardware ARGMAX TIE-BREAKING.**

⛔⛔ **NO PAIRED MARGIN MOVES, AND THAT IS THE POINT.** `refcv4b − refcv3` reproduces at
**−0.1455 [−0.1655, −0.1240]** against the published **−0.1444 [−0.1647, −0.1227]**; the trivial
ties hold (`os − ha` −0.0032 vs −0.0021, `os − ha0_ext` +0.0091 vs +0.0101, neither separated);
**13 of 14 paired cells agree on `separated`.**

⚠️ **The single flip is `os − os_navshuf`, and it is a fragility finding, not a disagreement.** Its
published upper bound was **+0.0001 m — one tenth of a millimetre from zero** — and a 1.1 mm
cross-rig shift carried it across. It is a **nav control**, not a bar, so no published conclusion
moves. It is now classified **NOT YET MEASURED (separated but FRAGILE)** rather than as a direction.
⭐ Any cell whose interval clears zero by less than the cross-rig shift is in the same position,
whatever its p-value.

⚠️ **AND ONE PUBLISHED IDENTITY NEEDS ITS SCOPE:** *"`ha` differs on 0/4,823 windows"* holds
**WITHIN a rig**. **Across rigs it is 2/4,823** at float32 — with the paired delta still exactly 0
to ten decimal places. The claim is true; its scope was never stated.

⇒ **THE RULE THIS LEAVES BEHIND: quote `os` WITH ITS RIG, or quote the PAIRED MARGIN instead.**
Absolute ADE is rig-dependent at the third decimal on an anchor-selecting model; paired margins are
not. This is the `scope-error` family with the scope being **hardware** — a sibling of the control
measured on the pod, the status word applied to unobserved records, and the number attributed to the
wrong cause.

**Registered as `D-OS-ADE-CROSSRIG-RESOLVED`.** Evidence:
`…/Benchmarks & Evals/Research/2026-09-07-refcv5-v2-comparison/` (`RESULT.md` §2.1,
`raw/REPRO_CHECK.json`, `raw/refcv4b_devbox.json`).

---

## 14. REFe — DriveZero reproduction on NAVSIM navtrain (their data, their benchmark) [FULL NAVTEST, NAVSIM v1.1 PDMS, 12,146 tokens: §14.2]

### 14.1 `vitl16_navtrain10_grow_tau0.3` — ✅ **TRAINING FINISHED 2026-10-01 02:18 Berlin (00:18:49Z)** (started 2026-09-24 01:17 Berlin / 23:17:34Z; 10,075 steps, 27 trainer epochs = 25 scheduled epochs -- clarified 2026-10-17, see the Status row)

| Field | Value |
|---|---|
| **Status** | ✅ **TRAINING FINISHED** (summary.json `done: true`, 2026-10-01 00:18:49Z, 10,075 steps, 27 epochs (**CLARIFIED 2026-10-17, PAPER-720 C11 -- NOT an error; two different quantities, both primary: 27 is the trainer's grow-mode epoch COUNTER (`summary.json` `epochs_completed: 27`; an epoch is one pass over the bank as it stood, so early epochs were short -- see the Data row -- and the "after epoch N" snapshots, e.g. `snap_epoch027.pt`, are numbered by it). In the schedule's own unit the run is **25 epochs** of the final 103,039-scene bank: `config.json` argv `--epochs 25 --epoch-unit scenes --grow --grow-scenes 103039`, `args.steps` 10,075 = 25 x ceil(103,039 / 256), 2,579,126 samples = 25.03 x 103,039. Quote "25 epochs" against the paper's 25-epoch recipe and "27 epochs" only as the trainer's counter. Sources: `D:/Projects/TanitAD-artifacts/refe-final-2026-10-01/config.json` (sha256 `c7088597d4aaae4388e0`) and `summary.json` (sha256 `43cb75cf516bc99ae78d`)**), 2,579,126 samples; `model_final.pt` sha256 `4246a320be71ad0e315f8f298b7dadab3dbbba2c24f4fc30706e0129f5057e66`, md5 `b54773f8c302b2ec8ff4c5971d1e1370`; ON D: `D:/Projects/TanitAD-artifacts/refe-final-2026-10-01/` + snapshots 021-027; ON HF (PRIVATE, 1,288,484,600 bytes verified) `Sayood/tanitad-refe-vitl16-navtrain10-grow-final`). **FINAL MODEL, 200-token subset (T-tier: NAVSIM v1 PDMS, open loop; navsim_v1 rule; A7 repair ON; A8 sanitisation OFF): PDMS 84.18 [80.56, 88.00], +21.60 [+17.42, +26.18] vs standing still; E-6 selection skill 0.375 [0.232, 0.517] UNDETERMINED against the 0.25 bar.** Snapshot 020 read 84.84 [81.78, 88.20] (+3.28 [+0.18, +6.45] over 019, separated). ⭐⭐ **FULL NAVTEST (all 12,146 tokens, 136 logs; MEASURED 2026-10-04; T-tier: NAVSIM v1.1 PDMS, open loop; navsim_v1 rule; A7 repair ON; A8 OFF): PDMS 83.24 [81.77, 84.63]** (log-cluster bootstrap, 10,000, seed 20260927; harness PASS 12,146/12,146 valid, C1 0.0); NC 97.64 / DAC 93.72 / EP 75.53 / TTC 92.99 / C 99.32 / DDC 96.93. Same tokens, W3's floors: STOP 61.82, CV 20.65. By command L / S / R: 81.83 / 84.35 / 79.76. **On-route 84.37 [83.05, 85.62] (11,671) vs OFF-ROUTE 55.45 [45.97, 65.30] (475 tokens whose scenario route skips the ego's roadblock) -- costs the full mean 1.13.** **983 picks (8.1 %) score exactly 0 (DAC 721, NC 220, both 42; 169 off-route); scored like the rest they would add ~6.7.** Seam frame/time control FAILED its 1 mm bar as written (max 6.18 m) on 36 tokens / 4 logs -- a DB-vs-OpenScene pose disagreement at fixed timestamps (per-pose error exactly 0 before, then a constant value shifting one pose per token; median 9e-16 m); excluding them: 83.24 [81.77, 84.64] on 12,110 -- reported, the 12,146 read is the headline. Seam 17,393 s on the dev box; scored 2026-10-04 with the harness re-pointed D: -> E: (the external drive was re-lettered), reproduction control: the sub200 tokens from this seam re-score to 84.1843 exactly. `…/raw/2026-10-04-navtest-final/` (readout, frame control). ⭐ **SPEC_NAVTEST Amendment 9 (registered 2026-10-04 01:25, before any output): the off-route nav goal -- ADOPT; DEPLOYED 2026-10-04 on the PI's ruling ("adopt the route fix"): `planner.GOAL_FIX = "pdm_route"` is the default, `--goal-fix off` reproduces earlier points. Full navtest with the fix (EXACT, all 12,146 tokens, MEASURED 2026-10-04 15:01; the 341 remaining changed tokens re-run on the dev-box GPU; compose controls 24/24 + 8/8 bit-identical; harness PASS 12,146/12,146): **PDMS 84.46 [83.18, 85.77], paired +1.22 [+0.59, +2.07] over the unfixed 83.24** (1,178 better / 1,039 worse / 9,929 tied; picks scoring 0: 983 -> 837; NC 98.13 / DAC 94.71 / EP 76.70 / TTC 93.69 / C 99.93 / DDC 97.61); four families: longitudinal, lateral and tactical all improve (speed MAE 0.927 -> 0.889 m/s, heading MAE 2.97 -> 2.72 deg, lateral-decision kappa 0.834 -> 0.848), strategic unavailable on navtest (`…/raw/2026-10-04-navtest-final/RESULT_ROUTEFIX_FULL_NAVTEST.md`); the interim read was 84.28, +1.05 [+0.52, +1.70]; off-route tokens 56.26 -> 83.42 (+27.16 [+16.68, +37.08], 422 / 32; exploratory split).** `goal_fix="pdm_route"` (the route corrected by NAVSIM's own privileged-planner route correction, vendored) on 3,045 confirmation tokens / 82 logs: 80.20 -> 84.37, +4.17 [+1.98, +7.21]; fresh-log +12.05 [+4.03, +21.67] (578 / 37); gates (a)-(d) PASS; 0/21 families adverse; ~+1.05 on the full-navtest mean (-> ~84.3). Deployment awaits the PI's admissibility ruling (it reads roadblock-graph topology to repair the route; only the nav goal moves). Map-free straight fallback NOT PROVEN (+13.39 [-1.36, +26.84], 383 / 26); arc arm VOID (R29). `…/raw/2026-10-01-goal-trigger/RESULT_A9_GOAL_FIX.md`. ⭐ **LANE DISCIPLINE (LANE-1, PI video review 2026-10-04; PREREG landed e983685; MEASURED on the 8,760 route-fix-unchanged navtest tokens, NAVSIM v1.1's own simulator + scorer on each metric cache for all 64 hypotheses, reproduction control 12,146/12,146): the selected plan enters an oncoming / off-route lane on 2.83 % [2.03, 3.70] of tokens (human 1.08 %) and runs > 1 m off its lane centre for >= 1 s on 15.72 % [12.82, 18.79] (human 11.74 %); the SELECTION effect dominates the FAN effect (oncoming 1.94 % vs 1.28 %, lane centre 6.39 % vs 3.71 % of human-clean tokens) and 88-97 % of violating picks had a clean hypothesis with >= true PDMS. Not penalised anywhere: NAVSIM v1.1 driving_direction_weight = 0, DAC counts the oncoming carriageway as drivable, no lane term; the scorer's direction label is DriveRL's wrong-way flag (catches 31.2 % of NAVSIM's violations on 200,768 held-out proposals), no lane label; scorer AUC 0.62 (direction) / 0.56 (lane). Zero-training L1 (x direction head): PDMS -0.10 [-0.26, +0.05], oncoming picks 2.83 -> 2.49 % -> NOT ADOPTED (PDMS bar -0.10). Trajectory teacher on 3,137 held-out samples: drivable area 4.97 % [1.30, 10.31] vs human 0.00 % (96/156 in one log), direction and lane keeping at human level.** `…/raw/2026-10-04-lane-discipline/RESULT_LANE1.md`. ⭐ **SCORER FINE-TUNES (scorer modules only, proposals bit-identical). SFT-1 (eval/PREREG_SFT1.md, teacher labels): NOT PASSED -- last held-out read (update 2,400 of 2,733; 3,137 sets / 24 logs, vs the frozen scorer 84.84, paired log-cluster bootstrap 10,000): arm A (BCE) +0.01 [-0.20, +0.25], arm B (BCE + 0.3 ListNet) -0.65 [-1.47, +0.27]; the run was OOM-killed at update 2,550 by a concurrent smoke (RETRACTION_LOG R32), so the registered final read and the final checkpoints do not exist (0.31 % of the LR mass remained; `…/eval/RESULT_SFT1.md`, GOALS_AND_CLAIMS D-REFE-SFT-1). No SFT-1 checkpoint is a model. SFT-2 (NAVSIM direction label) NOT LAUNCHED: the PI chose the paper-pure labels. SFT-3 (eval/PREREG_SFT3.md, teacher labels): stage 1 arm A (BCE control, lr 1e-4) PASSES +0.56 [+0.08, +1.14] vs 84.84 (final read, update 2,733; zero picks 169 -> 161), arm B (+ expected-score objective) +0.30 [-0.38, +1.21] does not; `model_sft_A.pt` md5 0ab46127c28436f889b1fd1c1f5f7c4c (pod /workspace/data/refe_sft3/, dev box E:/Projects/TanitAD/data/refe_runs_eval/sft3/model_sft3_A.pt) went to stage 2: navtest 923 confirmation tokens vs the deployed system -0.20 [-1.30, +0.92] -> NOT PROVEN, NOT ADOPTED; the deployed scorer is unchanged (`…/eval/RESULT_SFT3.md`, GOALS_AND_CLAIMS D-REFE-SFT-3). SFT-4 (eval/PREREG_SFT4.md: the paper's NAVSIM PDM targets of the executed plans + the teacher lane output as a 7th head) chained behind SFT-3 and the PDM training relabel.** Earlier status text follows. Earlier status text follows. **EVALUATED on a 200-token navtest SUBSET only** (W3's `A1_sub200_tokens.json`, 93 logs; tier: NAVSIM v1 PDMS = an open-loop plan pseudo-simulated against the logged agents; log-cluster bootstrap; `…/eval/SPEC_NAVTEST.md`): PDMS after epochs 1/2/3/5/8/11/12/13/14/15/16/17/18/19/20 = **31.33 / 27.51 / 29.60 / 53.48 / 49.28 / 43.83 / 47.88 / 49.40 / 58.91 / 61.18 / 76.52 / 82.63 / 83.71 / 81.56 / 84.84** against STOP 62.58, CV 21.82 and HUMAN 94.12 on the same tokens -- below standing still at every point through epoch 13; **after epoch 14 level with it: -3.67 [-9.42, +2.51], not separated** (the first snapshot picked with NAVSIM v1, Amendment 5). ⭐ **SPEC E-6 (2026-09-26, snapshot after epoch 11): SELECTION-BOUND** -- every one of the 64 proposals scored by the harness: best of 64 **91.2 [89.2, 93.1]**, planner's pick **43.8 [37.4, 50.6]**, random **43.2 [38.9, 47.7]**; selection skill **0.013 [-0.089, 0.121]** (`…/eval/RESULT_E6_sub200_ep011.md`, GOALS_AND_CLAIMS D-REFE-SEL-1); after epoch 12 (the last fixed-candidate snapshot, the Amendment 4 baseline): best 91.3, pick **47.9 [41.7, 54.4]**, random 44.0, skill **0.082 [-0.033, 0.198]**, still SELECTION-BOUND (`…/eval/RESULT_E6_sub200_ep012.md`); ⭐ **SPEC Amendment 4 PRIMARY, after epoch 13 (the first snapshot trained on on-policy labels): FAILURE** -- skill 0.073 [-0.047, 0.199] against the 0.25 bar, best 86.3 / pick 49.4 / random 46.5; the drivable-area output's within-scene AUC rose to 0.65 while comfort fell below chance (`…/eval/RESULT_A4_sub200_ep013.md`, GOALS_AND_CLAIMS D-REFE-OPSWITCH-1). ⭐ **After epoch 14 (the second on-policy snapshot; epoch 13 read 10,885 labelled sets): PDMS 58.91 [53.00, 65.41]; E-6 best 88.0 / pick 58.9 / random 44.7, skill 0.329 [0.233, 0.431] -> UNDETERMINED at 200 tokens (no longer selection-bound; Amendment 4 read reported, not gating); like for like vs after epoch 13 (both re-selected from their E-6 tables with ONE rule, same tokens, EXPLORATORY) +7.97 [+2.07, +14.11] under NAVSIM v1 and +11.38 [+5.63, +17.26] under the v2 shape: the gain is the model's.** (`…/eval/RESULT_E6_sub200_ep014.md`, `…/eval/RESULT_A4_sub200_ep014.md`, `…/eval/raw/e6_sub200_ep014/`, `…/eval/snapshot_pair_under_rule.py`). ⭐ **After epoch 15 (evaluated 2026-09-27 10:19 Berlin; picked with navsim_v1; scorer trained on NAVSIM's own comfort label (label version 3)): PDMS 61.18 [55.75, 66.47], -1.40 [-6.57, +3.77] vs standing still, not separated; E-6 best 84.2 / pick 61.2 / random 44.1, skill 0.426 [0.328, 0.522] -> NOT_SELECTION_BOUND; like for like vs after epoch 14 (both re-selected from their E-6 tables with ONE rule, same tokens, EXPLORATORY): +2.27 [-2.43, +6.56] under NAVSIM v1 (not separated) and +1.63 [-3.30, +6.09] under the v2 shape; comfort within-scene AUC 0.743 [0.676, 0.806] (above chance).** (`…/eval/RESULT_E6_sub200_ep015.md`, `…/eval/RESULT_A4_sub200_ep015.md`, `…/eval/raw/e6_sub200_ep015/`, `…/eval/record_snapshot.py`). ⛔ **LAST-POSE HEADING DEFECT (2026-09-27, EXPLORATORY): the model's own heading at t = 4.0 s is corrupted in every evaluated snapshot (median 1.1 rad off the path); repairing only that heading lifts the pick after epoch 15 from 61.18 to 77.94 PDMS on the 200 tokens; confirmation pre-registered (SPEC_NAVTEST Amendment 7); every PDMS above is WITH the defect** (GOALS_AND_CLAIMS D-REFE-LASTYAW-1). ⭐ **After epoch 16 (evaluated 2026-09-27 17:11 Berlin; picked with navsim_v1; executed plan with the Amendment-7 last-pose heading repair; scorer trained on NAVSIM's own comfort label (label version 3)): PDMS 76.52 [71.34, 81.96], +13.94 [+8.92, +19.34] vs standing still, separated; E-6 best 96.2 / pick 76.5 / random 60.2, skill 0.452 [0.301, 0.598] -> NOT_SELECTION_BOUND; NOT like for like vs after epoch 15: that point is scored WITHOUT SPEC Amendment 7's last-pose heading repair and this one WITH it, so the step on the same tokens (+15.34 [+9.97, +21.41] under NAVSIM v1 and +16.24 [+10.89, +22.10] under the v2 shape) carries the repair itself and is not a training effect -- no separation is claimed for it; the repair ALONE read +16.20 [+12.83, +19.52] after epoch 15 on 923 fresh tokens (`…/eval/raw/a7_confirm/a7_confirm_ep015.json`); comfort within-scene AUC 0.923 [0.822, 0.995] (above chance).** (`…/eval/RESULT_E6_sub200_ep016.md`, `…/eval/RESULT_A4_sub200_ep016.md`, `…/eval/raw/e6_sub200_ep016/`, `…/eval/record_snapshot.py`). ⭐ **Like for like, after epoch 15 → after epoch 16 (BOTH with the Amendment-7 repair; same 200 tokens, 93 logs; EXPLORATORY, 2026-09-27): -1.41 [-6.45, +3.88] PDMS, not separated (40 better / 103 worse / 57 tied) -- one epoch of training moved nothing measurable, and the published +15.34 step IS the repair (+16.76 [+11.72, +22.13] on these tokens; A7: +16.20 on 923 fresh); sub-scores x100: EP -5.74, NC +2.00, TTC +2.50, DAC -1.50, C +0.00, DDC +2.50. Best-of-64 like for like 98.42 → 96.23, -2.19 [-4.90, -0.02] (separated by a hair; ONE training run, so not admissible as a training effect -- H-ESTIM-SEED-1); mean-of-64 -2.81 [-6.59, +0.66]. The intervals answer another draw of episodes only.** (`…/eval/RESULT_like_for_like_016.md`, `…/eval/raw/like_for_like_016/`). ⭐ **After epoch 17 (evaluated 2026-09-28 00:30 Berlin; picked with navsim_v1; executed plan with the Amendment-7 last-pose heading repair; scorer trained on NAVSIM's own comfort label (label version 3)): PDMS 82.63 [78.97, 86.14], +20.05 [+15.56, +24.12] vs standing still, separated; E-6 best 98.8 / pick 82.6 / random 70.2, skill 0.435 [0.305, 0.550] -> NOT_SELECTION_BOUND; like for like vs after epoch 16 (both re-selected from their E-6 tables with ONE rule, same tokens, EXPLORATORY): +6.10 [+0.57, +11.26] under NAVSIM v1 (separated) and +3.51 [-1.47, +8.27] under the v2 shape; comfort within-scene AUC 0.945 [0.842, 1.000] (above chance).** (`…/eval/RESULT_E6_sub200_ep017.md`, `…/eval/RESULT_A4_sub200_ep017.md`, `…/eval/raw/e6_sub200_ep017/`, `…/eval/record_snapshot.py`). ⭐ **After epoch 18 (evaluated 2026-09-28 07:32 Berlin; picked with navsim_v1; executed plan with the Amendment-7 last-pose heading repair; scorer trained on NAVSIM's own comfort label (label version 3)): PDMS 83.71 [80.52, 86.80], +21.13 [+17.02, +25.06] vs standing still, separated; E-6 best 99.3 / pick 83.7 / random 70.0, skill 0.468 [0.369, 0.560] -> NOT_SELECTION_BOUND; like for like vs after epoch 17 (both re-selected from their E-6 tables with ONE rule, same tokens, EXPLORATORY): +1.09 [-2.21, +4.50] under NAVSIM v1 (not separated) and +1.07 [-2.18, +4.36] under the v2 shape; comfort within-scene AUC 0.920 [0.806, 1.000] (above chance).** (`…/eval/RESULT_E6_sub200_ep018.md`, `…/eval/RESULT_A4_sub200_ep018.md`, `…/eval/raw/e6_sub200_ep018/`, `…/eval/record_snapshot.py`). ⭐ **After epoch 19 (evaluated 2026-09-28 13:31 Berlin; picked with navsim_v1; executed plan with the Amendment-7 last-pose heading repair; scorer trained on NAVSIM's own comfort label (label version 3)): PDMS 81.56 [77.56, 85.49], +18.98 [+15.29, +22.96] vs standing still, separated; E-6 best 98.5 / pick 81.6 / random 70.4, skill 0.396 [0.252, 0.530] -> NOT_SELECTION_BOUND; like for like vs after epoch 18 (both re-selected from their E-6 tables with ONE rule, same tokens, EXPLORATORY): -2.15 [-5.99, +1.89] under NAVSIM v1 (not separated) and -2.26 [-6.30, +1.96] under the v2 shape; comfort within-scene AUC 0.935 [0.933, 0.936] (above chance).** (`…/eval/RESULT_E6_sub200_ep019.md`, `…/eval/RESULT_A4_sub200_ep019.md`, `…/eval/raw/e6_sub200_ep019/`, `…/eval/record_snapshot.py`). ⭐ **After epoch 20 (evaluated 2026-09-28 20:34 Berlin; picked with navsim_v1; executed plan with the Amendment-7 last-pose heading repair; scorer trained on NAVSIM's own comfort label (label version 3)): PDMS 84.84 [81.78, 88.20], +22.26 [+18.65, +26.02] vs standing still, separated; E-6 best 99.0 / pick 84.8 / random 71.9, skill 0.479 [0.366, 0.588] -> NOT_SELECTION_BOUND; like for like vs after epoch 19 (both re-selected from their E-6 tables with ONE rule, same tokens, EXPLORATORY): +3.28 [+0.18, +6.45] under NAVSIM v1 (separated) and +4.31 [+1.24, +7.58] under the v2 shape; comfort within-scene AUC 0.888 [0.847, 0.929] (above chance).** (`…/eval/RESULT_E6_sub200_ep020.md`, `…/eval/RESULT_A4_sub200_ep020.md`, `…/eval/raw/e6_sub200_ep020/`, `…/eval/record_snapshot.py`). The trainer's `traj_L1` is a TRAINING curve, not a result. The full 12,146-token navtest is reserved for the final checkpoint. |
| **Recipe change (DECLARED, mid-run)** | ⭐ **2026-09-26 12:31 Berlin (10:31:49Z), at step 3,708 (epoch 11): `--scorer-mode onpolicy`** -- PI decisions in chat: option B, "the paper version" (the scorer supervised by the student's OWN proposals, labelled by the teacher's scorer), pod-local, plus NAVSIM-faithful drivable-area labels. Why (SPEC_NAVTEST E-6, MEASURED): after epoch 5: pick 53.5 PDMS, skill 0.460 [0.376, 0.537]; after epoch 8: pick 49.3 PDMS, skill 0.162 [0.038, 0.296]; after epoch 11: pick 43.8 PDMS, skill 0.013 [-0.089, 0.121] -- selection skill fell with every epoch of the fixed-candidate supervision while the best of 64 rose to 91.2. What changed: the trainer (train.py `47dd5b7a` LF, model.py `719e98b5` LF; fixed mode bit-identical to the pre-switch trainer, `refe/diag_onpolicy_train.py`) reads `/workspace/data/refe_navtrain/onpolicy/sets` (written by `code/op_pipeline.sh`: `refe/onpolicy_dump.py` + `refe/onpolicy_label.py`, the bank's own scorer path plus `refe/navsim_dac.py`, 100.00 % agreement with NAVSIM on 25,600 proposals) and drops the fixed candidates; the trunk, proposal head and schedule are unchanged. Switched by `code/switch_onpolicy.sh` (NOW mode on the 10:21:56Z checkpoint) into `code/pod_train_v2.sh`; metrics.jsonl carries the `declared_change` event. The on-policy sets enter at the epoch-12 boundary (step 3,726). Judged by SPEC Amendment 4 at the first snapshot trained with them. |
| **Finish vs the 7-day budget** | **PI decision 2026-09-26 ~13:35 Berlin: the ~1 h overrun is ACCEPTED** (*"I accept the finish time extension"*). MEASURED: the on-policy dump costs ~5 s/step (56.9 -> 61.8 s/step; 56.7 s with only the dump paused, `…/2026-09-20-refe-plan/raw/2026-09-26-onpolicy-switch/dump_cost_pause_ab.txt`), so the projected finish is Thu 1 Oct ~02:19 Berlin, 7.04 days after launch, against the 7-day line Thu 1 Oct 01:17. The dump keeps its full rate; no restart. |
| **Label change (label_version 3, mid-run)** | 2026-09-26 20:43 Berlin (18:43Z): the pod's four on-policy labellers restarted onto `refe/onpolicy_label.py` label_version 3 (NAVSIM drivable area + NAVSIM comfort from ONE simulation; md5 `b99331c4` / `navsim_dac.py` `96f06317`); a backfill upgrades the ~12,000 existing sets; the trainer is UNCHANGED and reads the new comfort values from its next epoch boundary (epoch 14, ~02:33 Berlin 2026-09-27). **Status 2026-09-27 00:23 Berlin: all 17,409 labelled sets are version 3 (12,290 by backfill; ~1,429/h live); the epoch-14 boundary is projected at step ~4,531, ~02:37 Berlin, so snapshot 015 (~09:31 Berlin; 'after epoch 15' in this registry's naming, i.e. 15 epochs trained) is the first whose scorer trained on NAVSIM's comfort.** `…/2026-09-20-refe-plan/raw/2026-09-26-navsim-comfort/op_status_2026-09-26T2223Z.json` (`code/op_status.py`). Evidence: `…/2026-09-20-refe-plan/raw/2026-09-26-navsim-comfort/`. |
| **Selection rule (declared test-time change)** | ⭐ **From 2026-09-26 21:23 Berlin every REFe evaluation selects with NAVSIM v1's own formula** (`refe/planner.py` DEFAULT_RULE = `navsim_v1`: NC x DAC x (5 EP + 5 TTC + 2 C)/12), replacing the NAVSIM v2 EPDMS shape every earlier point was selected with (RETRACTION_LOG R25). PI decision option 3; SPEC_NAVTEST Amendment 5 (blob `41e25c57`), a harm guard on 923 tokens from the 43 logs outside W3's subset, snapshot after epoch 13: **NO MEASURABLE DIFFERENCE**, v1 50.76 vs shipped 49.98, delta **+0.78 [-0.30, +1.82]** over 222 changed picks (gates: the shipped rule reproduced on 923/923, identical picks score identically); v1 without comfort +1.25 [-0.13, +2.65] (reported, not gating). Earlier points under both rules (re-selected from their E-6 tables, same 200 tokens, EXPLORATORY): after epoch 5: 53.5 -> 35.8 (-17.7 [-24.18, -11.34]); after epoch 8: 49.3 -> 46.3 (-3.0 [-7.23, +1.30]); after epoch 11: 43.8 -> 48.6 (+4.8 [+0.58, +8.34]); after epoch 12: 47.9 -> 47.9 (+0.0 [-3.84, +4.00]); after epoch 13: 49.4 -> 50.9 (+1.5 [-0.23, +3.51]). The epoch-5 'peak' was the old rule's accident on an untrained head (its driving-direction factor favoured short cautious plans). `…/eval/RESULT_A5_a5confirm_ep013.md` · `…/eval/raw/a5_confirm/` |
| **Planner goal: SPEC Amendment 8 sanitisation (NOT DEPLOYED)** | SPEC Amendment 8 (test-time goal sanitisation: when the ego lies > 20 m from its scenario route, the goal is re-derived on a route built from the ego's own LANE GRAPH) -- confirmation on 422 FRESH navtest tokens / 32 logs (snapshot 015, A7 repair ON, T-tier: NAVSIM v1 PDMS, open loop): PDMS 47.55 -> 81.99, D = +34.44 [+24.90, +43.75] (PRIMARY, paired log-cluster bootstrap, 10,000, seed 20260927); FRESH-LOG +35.26 [+23.38, +44.71] (26 selection-free logs); gates (a)-(e) PASS; 0 of 21 longitudinal/lateral components adverse. The analyzer FIRST read NOT PROVEN on `accel_mae_mps2`: an instrument bug (`proxy_eval.fam_direction` matched the substring "acc" -> an error metric read as higher-is-better; ON's accel MAE is 0.686 vs OFF 1.746, i.e. BETTER) -- fixed, pinned by `eval/test_fam_direction.py` (mutant RED), RETRACTION_LOG R26; the first readout is kept as `RESULT_A8_GOAL_SANITISATION.as_first_read_0908_NOT_PROVEN.md`. By its registered rule: **ADOPT. NOT DEPLOYED:** PI ruling 2026-09-28 ~13:50 Berlin -- *"no hd map as input"*, clarified: *"regarding the usage of hd map geometry for planning, nav command are ok as input"*; the registered route goal stays (navigation input); the lane-graph fallback is a new map use, so the switch stays OFF (`--sanitize-goal` is threaded through learning_curve / eval_checkpoint / proposal_table / seam_shards but never passed). Reported, not gating, same tokens: the MAP-FREE straight fallback (goal along the ego heading, max(v0, 5 m/s) x 12 s) +23.87 [+8.76, +37.57]; its trigger reads only the registered route. Promoting it needs FRESH triggered tokens, and navtest has none left (475 triggered = 53 selection + 422 used). `…/refe-plan/raw/2026-09-28-goal-clamp/` |
| **Planner output: last-pose heading repair (declared test-time change)** | ⭐ **From 2026-09-27 ~14:30 Berlin every REFe evaluation executes the chosen plan with its t = 4.0 s heading replaced by its t = 3.8 s heading** (`refe/planner.py` `repair_last_heading` / `REFePlanner.executed`, `REPAIR_LAST_HEADING = True`; `--no-repair-last-heading` reproduces earlier evaluations). Why: the model's own last-pose heading is corrupted in every evaluated snapshot (GOALS_AND_CLAIMS D-REFE-LASTYAW-1). SPEC_NAVTEST Amendment 7 (blob `71fc61b5`, registered before its confirmation data existed): **ADOPT**, 60.76 -> 76.96 PDMS, **+16.20 [+12.83, +19.52]** on 923 tokens / 43 logs disjoint from W3's subset (snapshot after epoch 15; 511 better, 99 worse, 313 tied; all three validity gates pass; sub-scores x100: C +32.4, EP +12.1, DAC +10.0, TTC +9.1, NC +3.9, DDC -0.2; STOP floor on those tokens 62.17); four families identical by construction. Positions and speed are untouched; selection still ranks the raw proposals. Adoption smoke: `…/eval/raw/a7_confirm/adoption_smoke.txt`. `…/eval/RESULT_A7_a7confirm_ep015.md` · `…/eval/raw/a7_confirm/` |
| **Recipe change (DECLARED, mid-run)** | ⭐ **2026-09-26 12:31 Berlin (10:31:49Z), at step 3,708 (epoch 11): `--scorer-mode onpolicy`** -- PI decisions in chat: option B, "the paper version" (the scorer supervised by the student's OWN proposals, labelled by the teacher's scorer), pod-local, plus NAVSIM-faithful drivable-area labels. Why (SPEC_NAVTEST E-6, MEASURED): after epoch 5: pick 53.5 PDMS, skill 0.460 [0.376, 0.537]; after epoch 8: pick 49.3 PDMS, skill 0.162 [0.038, 0.296]; after epoch 11: pick 43.8 PDMS, skill 0.013 [-0.089, 0.121] -- selection skill fell with every epoch of the fixed-candidate supervision while the best of 64 rose to 91.2. What changed: the trainer (train.py `47dd5b7a` LF, model.py `719e98b5` LF; fixed mode bit-identical to the pre-switch trainer, `refe/diag_onpolicy_train.py`) reads `/workspace/data/refe_navtrain/onpolicy/sets` (written by `code/op_pipeline.sh`: `refe/onpolicy_dump.py` + `refe/onpolicy_label.py`, the bank's own scorer path plus `refe/navsim_dac.py`, 100.00 % agreement with NAVSIM on 25,600 proposals) and drops the fixed candidates; the trunk, proposal head and schedule are unchanged. Switched by `code/switch_onpolicy.sh` (NOW mode on the 10:21:56Z checkpoint) into `code/pod_train_v2.sh`; metrics.jsonl carries the `declared_change` event. The on-policy sets enter at the epoch-12 boundary (step 3,726). Judged by SPEC Amendment 4 at the first snapshot trained with them. |
| **Finish vs the 7-day budget** | **PI decision 2026-09-26 ~13:35 Berlin: the ~1 h overrun is ACCEPTED** (*"I accept the finish time extension"*). MEASURED: the on-policy dump costs ~5 s/step (56.9 -> 61.8 s/step; 56.7 s with only the dump paused, `…/2026-09-20-refe-plan/raw/2026-09-26-onpolicy-switch/dump_cost_pause_ab.txt`), so the projected finish is Thu 1 Oct ~02:19 Berlin, 7.04 days after launch, against the 7-day line Thu 1 Oct 01:17. The dump keeps its full rate; no restart. |
| **Label change (label_version 3, mid-run)** | 2026-09-26 20:43 Berlin (18:43Z): the pod's four on-policy labellers restarted onto `refe/onpolicy_label.py` label_version 3 (NAVSIM drivable area + NAVSIM comfort from ONE simulation; md5 `b99331c4` / `navsim_dac.py` `96f06317`); a backfill upgrades the ~12,000 existing sets; the trainer is UNCHANGED and reads the new comfort values from its next epoch boundary (epoch 14, ~02:33 Berlin 2026-09-27). Evidence: `…/2026-09-20-refe-plan/raw/2026-09-26-navsim-comfort/`. |
| **Selection rule (declared test-time change)** | ⭐ **From 2026-09-26 21:23 Berlin every REFe evaluation selects with NAVSIM v1's own formula** (`refe/planner.py` DEFAULT_RULE = `navsim_v1`: NC x DAC x (5 EP + 5 TTC + 2 C)/12), replacing the NAVSIM v2 EPDMS shape every earlier point was selected with (RETRACTION_LOG R25). PI decision option 3; SPEC_NAVTEST Amendment 5 (blob `41e25c57`), a harm guard on 923 tokens from the 43 logs outside W3's subset, snapshot after epoch 13: **NO MEASURABLE DIFFERENCE**, v1 50.76 vs shipped 49.98, delta **+0.78 [-0.30, +1.82]** over 222 changed picks (gates: the shipped rule reproduced on 923/923, identical picks score identically); v1 without comfort +1.25 [-0.13, +2.65] (reported, not gating). Earlier points under both rules (re-selected from their E-6 tables, same 200 tokens, EXPLORATORY): after epoch 5: 53.5 -> 35.8 (-17.7 [-24.18, -11.34]); after epoch 8: 49.3 -> 46.3 (-3.0 [-7.23, +1.30]); after epoch 11: 43.8 -> 48.6 (+4.8 [+0.58, +8.34]); after epoch 12: 47.9 -> 47.9 (+0.0 [-3.84, +4.00]); after epoch 13: 49.4 -> 50.9 (+1.5 [-0.23, +3.51]). The epoch-5 'peak' was the old rule's accident on an untrained head (its driving-direction factor favoured short cautious plans). `…/eval/RESULT_A5_a5confirm_ep013.md` · `…/eval/raw/a5_confirm/` |
| **Location** | A40 pod `growing_orange_anaconda` (RunPod `7ahcdqeljcdlkw`, **no persistent volume**): `/workspace/data/refe_runs/vitl16_navtrain10_grow_tau0.3/` -- `ckpt_last.pt` every 20 min (partial: LoRA + heads + AdamW + schedule + data position + RNG + the epoch's bank snapshot), `snap_epochNNN.pt` per epoch, `model_final.pt` + `summary.json {"done": true}` at the end. Supervisor: `refe-plan/code/pod_train.sh GROW=1` (self-healing, `flock`, stops on done=true), launched by the pod-side watcher `/workspace/wait_then_train.sh`. |
| **Architecture** | REFe (`…/2026-09-20-refe-plan/refe/model.py`): frozen **DINOv3 ViT-L/16** (timm mirror, rev `30c1109559f6…`, weights sha256 `45172f209c95…`, 366 tensors mapped, missing 0) + LoRA, **4 cameras at 512x960**, per-sample PETR camera rig (`calib_table.json`, calib sha256 `a20067579fb4…`, 12 distinct rigs in the first bank), 64 trajectory proposals (WTA) + 6-component PDM scorer. **322,070,854 params total / 18,991,426 trainable** (`config.json`). Frozen-trunk fingerprint `ff2834bf522a4a93…`. |
| **Exact command** (`config.json` argv) | `train.py --backbone vitl16 --targets /workspace/data/refe_navtrain/train_grow --scorer-targets /workspace/data/refe_navtrain/train_grow --images /workspace/data/navtrain_pixels --calib /workspace/data/refe_navtrain/train_grow/calib_table.json --epochs 25 --epoch-unit scenes --batch 4 --accum 64 --out /workspace/data/refe_runs/vitl16_navtrain10_grow_tau0.3 --resume --log-every 1 --ckpt-every-min 20 --amp bf16 --tf32 --compile --workers 2 --grow --grow-scenes 103039` |
| **Schedule** | AdamW lr 2e-4, wd 0.01, cosine -> 0 over **10,075 optimiser steps** = 25 x ceil(103,039 / 256); effective batch **256 = 4 x 64** (paper: 256 on 16 x H20); seed 0; score weight 0.1; torch 2.7.1+cu128. |
| **Source** | sha256 prefixes in `config.json` == the STAGED repo copies (verified 2026-09-24): `train.py d27974182fc5` · `model.py 6ff8a021e8c5` · `load_dinov3.py 92b9c3086943` · `ckpt_io.py c876e2d3c1de`. |
| **Data** | NAVSIM **navtrain** (103,288 tokens / 1,192 logs), OpenScene pixels (413,152 frames, 4 cameras), teacher = DriveRL `checkpoint_2400`. The bank is **GROWING** (`train.py --grow`, D-REFE-GROW-1): epoch 0 read **7,536** scenes, epoch 1 **15,822**, epoch 2 **33,916** (step 91); rank-0 targets first, goal-augmented twins (tau 0.3) and PDM scorer targets appended as data prep produces them (`code/grow_assemble.py`, append-only). Rows are **`sim_hz: 10`** (D-REFE-SIMRATE-1, PI to confirm); the teacher ran on CUDA for the first ~3,641 rows and on CPU after (float-noise difference only, 0 - 7 cm/frame MEASURED). |
| **Speed** | **MEASURED 57.2 s / optimiser step = 0.2236 s/sample** with 7 CPU-teacher data-prep shards running on the same pod (idle-pod benchmark 0.2197, `refe/bench_speed.py`) -> 10,075 steps = **6.67 A40-days, ETA 2026-09-30 ~17:30 Berlin** (the PI's 7-day budget = 0.234 s/sample). **Re-measured 2026-09-24 03:17 Berlin** from `train.log`: steady **56.7-57.6 s/step** over steps 91-122; each grow-epoch boundary adds **~105 s** once (step 90->91 took 162.9 s: bank re-read + `snap_epochNNN.pt`), so a naive average over a boundary reads ~60 s/step and is wrong -> ETA **~2026-09-30 19:00 Berlin, ~6.8 days**. Batch 4 from the pod's resident probe (22.74 GiB peak; 8 predicted 45.47 GiB, not tried). |
| **Declared departures from the paper** | (1) **bf16 autocast** (paper: FP32) -- numerics-checked, gradient cosine 0.99978 compiled vs FP32 (`refe/diag_amp.py`); (2) **growing bank** -- early epochs see fewer twins / scorer targets; (3) **10 Hz teacher rollouts** -- the teacher's own published sim rate, but a decision, not a paper fact; (4) gradient accumulation 4 x 64 instead of data parallel (reproduces the gradient, not the per-device forward statistics); (5) scorer supervision: steps 0-3,707 on a fixed candidate set assigned to the nearest proposal (`train.py:ScorerBank`, not the paper's mechanism); **from step 3,708 on the student's own 64 proposals labelled by the teacher's scorer, as in the paper** (PI decision B, 2026-09-26, the declared mid-run recipe change below), so the final scorer has both histories; (6) the on-policy labels' drivable-area component is **NAVSIM's own check** (`refe/navsim_dac.py`, its LQR simulator vendored; 100.00 % agreement with NAVSIM on 25,600 proposals) instead of the teacher's curb-crossing DAC, which flagged 0.06 % of proposals where NAVSIM fails ~27 % (PI instruction, 2026-09-26).; (7) from label_version 3 (2026-09-26 20:43 Berlin, PI decision option 2) their **comfort component is NAVSIM's own** comfort verdict on the same simulation (100.00 % agreement with the harness on 25,600 proposals), replacing the teacher's, which was a near-constant 0.375 on the student's proposals (GOALS_AND_CLAIMS D-REFE-COMFORT-1). |
| **Evidence** | `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/READINESS.md` (C15-C20, D9, I8, I9) · `Project Steering/GOALS_AND_CLAIMS.md` D-REFE-SIMRATE-1, D-REFE-GROW-1, D-REFE-EPOCH-1, D-REFE-READY-1 · diags `refe/diag_grow.py` (9/9 on the pod), `diag_query_cache.py`, `diag_lever_ab.py`, `diag_sim_rate*.py`. **Data-prep levers added 2026-09-24 (exact, byte-identical on BOTH machines, mutation-controlled):** READINESS C21 scorer ego view (pod 1.77x) and C22 map-step fast path (pod 1.21x rank 0 / 1.31x augmentation), `raw/2026-09-24-levers-v2/`; eval path `eval/eval_checkpoint.py` + `eval/learning_curve.py` (I10, I11). |

<!-- REFE-FULL-NAVTEST-2026-10-11 -->
### 14.2 Full-navtest results (NAVSIM v1.1 PDMS, all 12,146 navtest tokens, 0 failed) — added 2026-10-11

Tier: **T1**, NAVSIM v1.1 non-reactive pseudo-simulation of an open-loop plan against logged agents (not closed loop).
Every row is MEASURED from the harness CSV on the dev box, under `E:/Projects/TanitAD/data/refe_navtest/score/<run>/<run>.csv`. Each sha256 prefix equals the one in the run's `counts.json`. Single seed throughout, and inference is deterministic, so training variance is unmeasured (H-ESTIM-SEED-1). ⚠️ *(Updated 2026-10-17: training variance is now measured for ONE pair -- P2-s1 − P2-s0 = +0.33 [+0.04, +0.64], one draw of a seed difference, in the P2 replicate table below; it remains unmeasured for every other row.)*

| arm | checkpoint (md5) | selection rule | PDMS | NC | DAC | EP | TTC | C | DDC | CSV run (sha256 prefix) |
|---|---|---|---|---|---|---|---|---|---|---|
| **SFT-4 B u400** ⭐ best REFe | `model_sft4_B_u400.pt` md5 `8e382eebb35b3e15…`, sha256 `8b4dba4818b5cc96…` (label corrected 2026-11-08: one file; both MEASURED) = `model_final.pt` (`b54773f8…`) + `scorer_states_u400.pt` (`4dded9b1…`), built by `eval/build_sft_ckpt.py` | `navsim_v1_lane` = navsim_v1 × p(lane), route fix ON, A7 ON | **88.25** | 98.94 | 96.58 | 81.20 | 95.63 | 99.97 | 97.66 | `refe_stage2_sft4_B_u400_navtest_full` (`df005c4750a186de`) |
| **P2-s0** (joint PDM fine-tune, training seed 0) | `model_final.pt` sha256 `ea31db2296210b6a…` (HF private `Sayood/tanitad-refe-p2-joint-pdm`; 1,209 steps; ONE training seed, parser default `--seed 0`) | `navsim_v1`, seam settings equal to u400's (`RESULT_P2.md` §1 gates) | **88.82** | 98.81 | 96.87 | 82.34 | 95.32 | 99.98 | 97.51 | `refe_stage2_p2_full` (`61073a61e44a3dcf`) |
| **P2-s1** (training-seed replicate of P2: P2's argv plus `--seed 1` and its own `--out`) | `model_final.pt` sha256 `0f4a6a2c4a2001cc…` (dev box `data/refe_runs_eval/p2s1/model_final.pt`, 1,288,484,600 bytes; HF repo and step count not re-read here -- UNVERIFIED beyond `PREREG_P2_REPLICATE.md`) | `navsim_v1`, same gates as P2-s0 (all 25 `PREREG_P2_REPLICATE.md` §3 gates PASS) | **89.15** | 98.77 | 97.23 | 82.99 | 95.13 | 99.98 | 97.59 | `refe_stage2_p2s1_full` (`9883e863a31d7499`) |
| model_final + route fix (A9) | `model_final.pt` `b54773f8…` | `navsim_v1`, A7 ON | 84.46 | 98.13 | 94.71 | 76.70 | 93.69 | 99.93 | 97.61 | `refe_navtest_final_routefix` (`bec72778cb6e1a41`) |
| teacher (DriveRL protocol, privileged) | DriveRL `checkpoint_2400` | — | 89.79 | 99.37 | 95.20 | 85.16 | 97.16 | 99.92 | 98.97 | `refe_p4_teacher_navtest` (`23b6a41d636fd37e`) |
| human (logged future) | — | — | 94.55 | 100.00 | 100.00 | 86.96 | 100.00 | 99.90 | 98.83 | `refe_p4_human_navtest` (`5bbe9006e6854246`) |

* **SFT-4 B u400 vs model_final + route fix: +3.79 [+3.05, +4.54] PDMS ×100.** Paired log-cluster bootstrap, 136 logs, 10,000 resamples, seed 20260927. 0 of 21 longitudinal and lateral family components are adverse. Sources: `GOALS_AND_CLAIMS.md` D-REFE-SFT-4 and `…/2026-09-20-refe-plan/eval/RESULT_SFT4.md`. SFT-4 is a **scorer-only** fine-tune; proposals are unchanged from `model_final`. Only update 400 left the stopped pod (`STOP_CONSEQUENCES_2026-10-11.md`).
* **p(lane) is a learned scorer output, not a map read.** It is output 6, trained on the teacher's centre-line distance (`eval/PREREG_SFT4.md`). Map-derived labels are used at training only, which is admissible per the PI on 2026-10-11 (maps as training labels and rewards, never as inference input).
* **Bar:** 94.55, paper Table A13 (DINOv3 ViT-L, rank-32 Q/V LoRA, navtrain only, no SimScale). It equals our harness's human score.
* **Gap decomposition** (D-REFE-GAP-1b -- renamed 2026-10-17 from a duplicate D-REFE-GAP-1; PAPER-720 C4): human − u400 = 6.30 = zeroed tokens 4.15 + TTC 1.31 + EP 0.86 + C −0.01. Source: `…/2026-09-20-refe-plan/raw/2026-10-11-ep-gap-decomposition/ep_lowtail.out`.
* ⚠️ The teacher row is 89.79 over all 12,146 tokens. `eval/RESULT_P4_TEACHER_NAVTEST.md` quotes **89.81** over its 12,110 primary tokens. Both are correct for their populations.

<!-- REFE-PAPER720-C3-2026-10-17 -->
**P2 rows, marginal intervals, the gap decomposition with intervals, and the zero tail -- added 2026-10-17 (PAPER-720 C3).** Append-only: no number in a row above was changed (the two P2 rows are new; the only edits elsewhere in §14 are the dated C11 clarification in 14.1 and the C4 id rename in the 'Gap decomposition' bullet). Every value below is copied from the primary named in its row, not from a summary: `PK` = `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan`. **Tier T1 throughout** (NAVSIM v1.1 PDMS x100, full navtest, 12,146 tokens / 136 logs; a pseudo-simulation of an open-loop plan against logged agents, not closed loop). **Estimators:** `LCB` = log-cluster bootstrap, ratio of sums, 136 logs, 10,000 resamples, seed 20260927 (`zero_tail.Boot`); `PLCB` = the paired version on the same logs and seed (`proxy_eval.boot`). ⚠️ Both answer *would another draw of LOGS say this?* and nothing else: every arm is ONE training seed and inference is deterministic, so neither interval speaks to training variance (H-ESTIM-SEED-1). The training-seed question is answered only by the P2 replicate table (F = 0.33, one draw). In the zero-tail tables, **"P2" means P2-s0** (the 509-zero arm); P2-s1 has no 64-proposal table.

| P2 training-seed replicate (read mechanically 2026-10-16, `PREREG_P2_REPLICATE.md` §3) | PDMS x100, paired 95 % CI | evidence | estimator | artifact |
|---|---|---|---|---|
| P2-s0 - u400 (banked R2, the P6 GO) | **+0.57 [+0.02, +1.18]**; 5,449 better / 3,178 worse / 3,519 tied; zero-PDMS tokens 529 -> 509 | MEASURED | PLCB | `PK/raw/p2_readout/p2_full/r2_result.json` (`R2.primary`); `PK/eval/RESULT_P2REP.md` col. 3; GAC `D-REFE-P2-R2` |
| P2-s1 - u400 (**RR1**) | **+0.90 [+0.36, +1.59]**; 5,945 / 2,694 / 3,507; zero-PDMS tokens 529 -> 472; EP +1.80 [+1.33, +2.41]; **TTC -0.49 [-0.97, -0.07] ADVERSE** | MEASURED | PLCB | `PK/raw/p2_readout/p2s1_full/r2_result.json` (`R2`); `PK/eval/RESULT_P2REP.md` col. 1 |
| P2-s1 - P2-s0 (**RR2, the seed floor**) | **+0.33 [+0.04, +0.64]**; 4,789 / 3,536 / 3,821; zero-PDMS tokens 509 -> 472 => F = abs(mean delta) = **0.33** (unrounded 0.3309), ONE draw of a seed difference, never a variance; F is below min(D_s0 0.57, D_s1 0.90) | MEASURED | PLCB | `PK/raw/2026-10-16-p2s1-read/out/read/p2rep_result.json` (`RR2`); `PK/eval/RESULT_P2REP.md` col. 2 |
| **Verdict (committed in advance)** | **NOT REPLICATED**: RR1 clears its first clause (lo > 0) and fails its second (no PDMS sub-score adverse): TTC is separated below 0. What did not replicate is the safety clause; the size of the PDMS gain did (F < both deltas). P2's lever claim is therefore "not supported" as committed. The committed gloss ("P2's +0.57 lies within run-to-run variance") does not describe this failure, because F is below both deltas; noted in `RESULT_P2REP.md`, outcome unchanged. Same progress-for-TTC signature as R0 / R0b / R0c. | MEASURED (rule fixed before the read) | -- | `PK/raw/2026-10-16-p2s1-read/out/read/p2rep_result.json` (`outcome_detail`); `PK/eval/RESULT_P2REP.md`; GAC `H-REFE-P2-REP-1` |

* ⚠️ **Label note, not re-adjudicated here.** P2-s0 and P2-s1 have higher full-navtest PDMS points than the u400 row above (88.82 and 89.15 against 88.25), so the "⭐ best REFe" mark on the u400 row now sits beside two higher points. It is left exactly as banked 2026-10-11: u400 is the SFT-4 deployment candidate and P2 is NOT REPLICATED (above). Whether the mark moves is the PI's call (PAPER-720 C2).

| marginal PDMS (LCB) | PDMS x100 [95 % CI] | evidence | CSV run | artifact |
|---|---|---|---|---|
| `model_final` (A7 ON, A8 OFF) | 83.24 [81.77, 84.63] | MEASURED, re-computed 2026-10-17 | `refe_navtest_final` | `PK/raw/2026-10-17-paper-s720-recompute/marginal_ci.json` (`model_final`); equals 14.1 |
| `model_final` + route fix (A9) | 84.46 [83.16, 85.69] | MEASURED, re-computed | `refe_navtest_final_routefix` | `marginal_ci.json` (`model_final_routefix_A9`). ⚠️ The banked interval quoted in 14.1 is [83.18, 85.77] (same point; endpoints differ by 0.02 and 0.08 -- a different resampler). Neither is changed (PAPER-720 C12). |
| SFT-4 B u400 | 88.25 [87.05, 89.36] | MEASURED, re-computed | `refe_stage2_sft4_B_u400_navtest_full` | `marginal_ci.json` (`sft4_B_u400`); GAC `D-REFE-GAP-CI` |
| P2-s0 | 88.82 [87.86, 89.77] | MEASURED, re-computed | `refe_stage2_p2_full` | `marginal_ci.json` (`p2_s0`) |
| P2-s1 | 89.15, **interval not computed** (`marginal_ci.json` has no P2-s1 row and no other primary carries a marginal interval for it; its paired intervals are in the replicate table) | point MEASURED (`R2.primary.arm_mean_x100` 89.1493); interval NOT COMPUTED | `refe_stage2_p2s1_full` | `PK/raw/p2_readout/p2s1_full/r2_result.json` |
| teacher (DriveRL `checkpoint_2400`, privileged) | 89.79 [88.55, 90.97] | MEASURED, re-computed | `refe_p4_teacher_navtest` | `marginal_ci.json` (`teacher_driverl`); equals `PK/eval/RESULT_P4_TEACHER_NAVTEST.md` |
| human (logged future) | 94.55 [93.78, 95.23] | MEASURED, re-computed | `refe_p4_human_navtest` | `marginal_ci.json` (`human`). ⚠️ GAC `D-REFE-GAP-1` (first row) and `RESULT_P4_TEACHER_NAVTEST.md` col. 1 print [93.80, 95.24] for the same score; col. 2 of that file equals this recompute (PAPER-720 C12). |

| gap decomposition: human - u400 (PLCB, the SAME draws for every term) | PDMS x100 [95 % CI] | evidence | artifact |
|---|---|---|---|
| **total** | **6.30** [5.39, 7.23] | MEASURED, re-computed 2026-10-17 | `PK/raw/2026-10-17-paper-s720-recompute/gap_decomp_ci.json` |
| zeroed tokens (NC x DAC = 0, gate first; 529 u400 picks, 0 human picks) | **4.15** [3.31, 5.07] = 65.9 % of the gap | MEASURED | `gap_decomp_ci.json` (`gate_zeroed_tokens`, `gate_share_of_gap_pct`) |
| TTC | 1.31 [1.09, 1.53] | MEASURED | `gap_decomp_ci.json` (`TTC`) |
| EP | 0.86 [0.41, 1.28] | MEASURED | `gap_decomp_ci.json` (`EP`) |
| comfort (C) | -0.01 [-0.03, +0.00] | MEASURED | `gap_decomp_ci.json` (`C`) |

* The terms are the exact sequential decomposition of `D-REFE-GAP-1b` with intervals added; no point changed. Unrounded they sum to 6.3045 (4.1546 + 1.3053 + 0.8556 - 0.0110), which prints 6.30; the four rounded terms sum to 6.31 (PAPER-720 C13). Order-dependent (gate first is a choice, not a law) and a decomposition, not a lever claim. The script reproduces `PK/raw/2026-10-11-ep-gap-decomposition/ep_lowtail.out`'s printed line (6.30 = 4.15 + EP 0.86 + TTC 1.31 + C -0.01) as its control.

| zero tail (u400 and P2-s0; no zero-tail measurement exists for P2-s1 beyond its count) | value | evidence | estimator | artifact |
|---|---|---|---|---|
| u400, on its own 64-proposal table | 529 zero-PDMS tokens: SEL 455 / PROP 74; SEL share 86.0 % [80.1, 91.7]; oracle-on-SEL ceiling +3.62 [+2.85, +4.55] PDMS -- a CEILING, not an expected gain | MEASURED | LCB | `PK/raw/2026-10-15-p2-zero-tail/RESULT.json` (`Q1a_u400_own`); GAC `D-REFE-ZEROTAIL-1` |
| P2-s0, on its own 64-proposal table | 509 zeros: SEL 445 / PROP 64; SEL share 87.4 % [81.0, 93.2]; oracle-on-SEL ceiling +3.54 [+2.90, +4.23] PDMS (a ceiling); same-pick proof 509/509 pose-bit-identical and PDMS-exact against the banked CSV | MEASURED | LCB | `PK/raw/2026-10-15-p2-zero-tail/p2_own_table/P2_MEASURED.json`; GAC `D-REFE-ZEROTAIL-2` |
| P2-s0, ZT1's earlier bridged row (SUPERSEDED by the row above; do not quote) | SEL 439 / PROP 70; SEL share 86.2 % [80.4, 91.8]; ceiling +3.49 [+2.86, +4.18]; bridge covered 343 of 509 zeros | INFERRED | LCB | `PK/raw/2026-10-15-p2-zero-tail/RESULT.json` (`reading.P2_INFERRED`) |
| zero-PDMS tokens, three arms | u400 529; P2-s0 509; P2-s1 472 (of 12,146); SEL/PROP split for P2-s1 NOT measured | MEASURED (counts) | -- | the two `r2_result.json` (`R2.primary.zero_base` / `zero_arm`) |
| ZT3, mechanism of u400's 343 DAC-only SEL zeros | ON_PATH near-twin grazes 60.1 % [51.4, 68.0] (P2-s0, n=315: 63.2 % [55.5, 69.6]); PDMS at stake 1.55 [1.06, 2.15] for that class of a total 2.55 [1.83, 3.41]; made by NAVSIM's tracking (TRACKER_MADE) 42.0 % [33.9, 49.4] (P2-s0: 35.6 % [27.1, 43.5]); the scorer's DAC head is blind on these tokens (within-token DAC AUC 0.46 [0.36, 0.57] vs 0.92 on random tokens; conditioned on failure, not a causal scene effect) | MEASURED | LCB | `PK/raw/2026-10-17-zero-tail-mechanism/RESULT.json` (`arms.A.Q3`, `arms.A.Q6_origin`, `arms.B`); GAC `D-REFE-ZEROTAIL-3` |
| ZT3 lever reach on u400 -- ⚠️ **GROSS (the zeros a lever could remove), NOT net; corrected 2026-10-17, RETRACTION_LOG R47** | share / PDMS at stake: P6 trunk DAC gradient 58.0 % / 1.48 [1.04, 1.95]; execution side (tracker-made) 42.0 % / 1.07 [0.71, 1.55]; P7.1 map supervision 25.7 % / 0.65 [0.43, 0.89]; P6 lane-rank twins 2.9 % / 0.06 [0.01, 0.13]. ZT5 below measured the execution-side NET reach at about 0; the trunk and P7.1 figures remain gross until ZT4 runs on P6's fan | MEASURED (gross) | LCB | `…/raw/2026-10-17-zero-tail-mechanism/RESULT.json` (`arms.A.Q5`). The banked `report.lever_coverage_u400.proposal_side` still prints "Y 42.0 %, Y-PDMS 1.07" with no gross/net label (PAPER-720 C5) |
| ZT5 (tracking-execution), navtest mechanism: 144 tracker-made u400 picks / 44 logs, 529 post-stratified random controls | single-factor rescue: heading := path tangent 56.9 % [45.1, 66.0]; actuator lag 47.2 % [38.5, 57.3]; steering 18.1 % [12.0, 26.3]; speed 7.6 % [3.3, 13.2]; controls broken by the heading change 1.7 % [0.2, 3.8]. The tracked car under-turns and runs wide late | MEASURED | PLCB (per its `estimator` field) | `PK/raw/2026-10-17-tracking-execution/RESULT.json` (`report.mechanism_navtest_DAC_level`); GAC `D-REFE-ZEROTAIL-4` |
| ZT5, dev set (2,466 navtrain held-out sets / 13 navtest-disjoint logs; baseline N-s0 PDMS 89.28 [85.53, 91.61]): the admissible fixes against a pre-registered bar | delta PDMS: F_c (heading-consistent plan) -0.30 [-0.72, +0.04]; F_b -0.03 [-0.15, +0.07]; F_bc -0.19 [-0.68, +0.27]; F_m +0.00 [-0.06, +0.05]; inadmissible pre-compensation ceiling F_a -0.19 [-0.76, +0.63]. None eligible; no navtest confirm issued (PREREG section 6). Gate DG1 failed on 1 of 2,466 sets (EP only, 0.0286) | MEASURED (dev; NOT navtest) | PLCB | `…/raw/2026-10-17-tracking-execution/RESULT.json` (`report.dev`) |
| ZT5, POST-HOC (pre-registered nowhere; decides nothing): tracker-SAVED vs tracker-MADE picks | dev N-s0: saved 27 vs made 20, difference +0.28 pp [-0.88, +1.24]; navtest saved ESTIMATED 131.8 [43.8, 236.6] vs 144 made (MEASURED). Both intervals include equality, so "saves about as many as it breaks" is a point-estimate statement; the closure of the execution-side fixes rests on the pre-registered dev failures above, not on this count (PAPER-720 C6) | POST-HOC; the navtest saved figure is ESTIMATED | PLCB | `…/raw/2026-10-17-tracking-execution/RESULT.json` (`posthoc_tracker_saved`) |

<!-- REFCV6-R101-S0-FINAL-STATUS-2026-09-26 -->
### refcv6-r101-s0 — FINAL STATUS: STOPPED by the PI at step 38,250 (2026-09-26 20:40 Berlin)

| | |
|---|---|
| last checkpoint | step **38,000**, md5 `5a2e7222a9f5f8c7aa7bf38ef4698d8a` (full: model + opt + data_pos; 101,001,225 float elements, 0 non-finite) |
| where | Thor `/home/nvidia/refcv6_run/runs/refcv6-r101-s0/ckpt.pt`; dev box `D:/refcv6_eval_kit/ckpt_final/ckpt_step38000.pt`; HF **private** `Sayood/tanitad-refcv6-r101-s0` (upload in progress at this landing; verified in a follow-up) |
| quoting stamp | steps ≤ 34,500: "F3 detach-only, F4 on the last layer only; tactical labels ~0.37 s early". Steps > 34,500: "hybrid: F3 + true label clock from 34,500". EVERY step: "trunk C26 equalisation OFF (declared 43, dropped)"; "2 of 3 declared selection mechanisms unbuilt". |
| last evals | T1 battery at 30k (GOALS `REFCV6-BATTERY-30K-2026-09-26`); NavSim at 5k/30k (`REFCV6-NAVSIM-5K-30K-2026-09-26` + the 30k navtest subset); map head at 35k: drivable IoU 0.70 / 0.62 / 0.73 on 3 clips |
| successor | **refcv7** (`Project Steering/SPEC_REFCV7.md`) |

### refcv7-r101-s0 — ✅ FINISHED 2026-10-03 20:38 Berlin at step 50,400 (trained since 2026-09-28 00:03 Berlin / 2026-09-27 22:03:33Z, on Thor, launched by the launch gate's PASS token)

| | |
|---|---|
| launch | commit `fec3a0dccfda7eeaf34b537337370f1659fd2429`; launch tree digest `537cf4313221ebfc…` (stack + taniteval); canonical argv `stack/ops/runs.d/refcv7-r101-s0.argv.json`, **154 tokens**, gate argv sha256 `6402d33de75b7f1c…`; token `/home/nvidia/refcv7_gate_fec3a0dccf/PASS_fec3a0dccfda.json`. **All 10 checks PASS**: G-HYG, G-DVB, G-LIVE, G-CKPT, G-EVAL, G-CLOCK, G-SUITE, G-SUITE-PINNED, G-MAP-OVERFIT, G-BOX-OVERFIT. The supervisor re-verified the token (MATCH) and started the trainer through `launch_gate.py exec`; the running process's argv EQUALS the gated 154 tokens (MEASURED). |
| arm | refcv6 (SPEC_REFCV6_V2, resnet101.a1_in1k at 416×1024, nav mandatory, strategic layer OFF) + FIX-1..5 + NEW-1 (residual on the `ha0_ext_pose` prior) + NEW-2 (the map at 10 cm, 100 m × ±30 m, near lift 20 m + 1 near refine block, sqrt_mf TRAIN weights) + the A9/A14.1/A17 box head (focal presence, per-layer supervision, VIS-1 IGNORE semantics, 300 queries, `learned_ref`) + the three selection mechanisms (tac8 prior, nav compliance τ, speed-ceiling filter). SPEC_REFCV7 §1–§25. |
| size | **100,468,987** parameters (param_breakdown total, identical in the trainer's and the eval loader's build; MEASURED by G-EVAL) |
| schedule | trainer `stack/scripts/refc_v3_train.py`; batch 16, **50,400 steps**, `--opt dd`, lr 1e-4, warmup 2,000, seed 0; eval every 500 (8 batches), ckpt every 500, log every 50, conflict probe every 10 |
| cost | **9.876 s/step** (early probe, steps 50→100, MEASURED); **9.946 s/step** (G-LIVE smoke, 89 intervals, MEASURED); **1.54×** refcv6's 6.41. The PI approved ≤ 10.5 s/step (SPEC_REFCV7 §25). ⇒ ~5.8 days, ETA ≈ 2026-10-03 evening (ESTIMATED). The +3.5 s/step over refcv6 is NOT yet attributed (a profiling agent is on it). |
| binding overfit records (A11 closure, A19 MAIN-only) | map `/home/nvidia/refcv7_bind/run_map/out/g_map_overfit.json`: all 8 classes pass at 3,000 steps (edge 0.547, lane 0.773); box `/home/nvidia/refcv7_bind/run_box/gbo_binding.json`: all six criteria at 2,000 (AP@2m 1.000, P = R = 1.000, 113/113 confident, median centre 0.010 m). Must-fail evidence is INHERITED per A19 (box `memory_zeros` not measured at full scale on the launch head; accepted by the PI). |
| quoting stamp | "strategic layer OFF: 8 strategic modules + the replaced lat3/lon3 prior pair take zero gradient BY CONSTRUCTION and are admitted by flag in G-LIVE (PI 2026-09-27); their model-side freeze is owed at the next restart". |
| where | Thor run dir `/home/nvidia/refcv7_run/runs/refcv7-r101-s0` (supervisor `sup_refcv7.sh`, manifest `/home/nvidia/refcv7_run/runs.d/refcv7-r101-s0.env`, code tree `/home/nvidia/refcv7_run/fec3a0dccf`); milestone checkpoints go to the PRIVATE HF repo `Sayood/tanitad-refcv7-r101-s0`. |
| status | ✅ **FINISHED** — Thor `summary.json` done=true, `final_step` 50,400 = `steps_requested`, written 2026-10-03T18:38:19Z by the supervisor after it re-read metrics.jsonl. 1 segment, 0 unplanned restarts, 0 eval failures, stderr 0 B (Training Watch final build, MEASURED). Warm-median pace 9.594 s/step (MEASURED, Watch). The R4 restart (SPEC_REFCV7 26) was prepared and never run. |
| final checkpoints | rolling `ckpt.pt` step 50,400 md5 `d5f104ee54ba6b2861e38030b4f6fcf1` (model+opt+step+data_pos) = `D:/refcv7_eval_kit/ckpt/ckpt_50400_full.pt`; model-only `{model, step}` `ckpt_50400.pt` md5 `b418d0fc4a92a6848c246a6a7c50207b` (1131/1131 tensors torch.equal); milestones `ckpt_{5000,15000,20000,30000}.pt` (md5 06eb9dfd…, 2e7fd26c…, 4c0a78e7…, ac4e4fab…), all in `D:/refcv7_eval_kit/ckpt/MD5SUMS` and on Thor. PRIVATE HF `Sayood/tanitad-refcv7-r101-s0`: 5k, 30k, 50.4k + config.json (15k / 20k uploading). |
| results so far (2026-10-04) | ⚠️ Launch tree ⇒ the speed ceiling does not reach the emitted plan (SPEC_REFCV7 26.1) on every planner row. **NavSim (open-loop benchmark, zero-shot):** step 5,000 BAR-R7-N1 **PASS** (navtest PDMS 65.5976 vs STOP 61.8202, paired [+1.58, +5.86]), NW1 **FAILED** (warmup 0.4487 < 0.5212), NH1 **FAILED** (navhard EPDMS 0.1624 vs STOP 0.2985); step 30,000 warmup 0.5224 vs 0.5212 NOT PROVEN; 30k navtest/navhard and 50.4k RUNNING (`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/`). **Four-family battery:** none yet for any checkpoint — G0 failed at 5,000 on an estimator defect (SPEC A5, 24 seeds); the 50,400 chain is queued. **Perception at 50,400 (open-loop diagnostic, 1,112 eval windows / 139 episodes, one seed):** declared map rule hides the thin classes (edge IoU 0.000); opt-in F1 per-class thresholds give lane 0.164 / edge 0.042 / hatched 0.062; box conf_ratio 0.0059 at the 0.5 gate, 0.973 (box3d) / 0.995 (agent) at the TRAIN P=R gate (F4), AP@2m 0.248 / 0.131 (`TanitAD Research Lab/Architecture & Inference/Research/2026-10-04-refcv7-map-box-diagnostics/RESULT.md`; GOALS_AND_CLAIMS REFCV7-MAP-RULE / -MAP-LOC / -BOX-FOCAL). Frame-by-frame reel: `Media/2026-10-04-refcv7-final-reel/`. |
| predecessor | refcv6-r101-s0 (stopped at 38,250) |

### 14.3 `p6_paper_faithful` (P6): paper-faithful REFe, online PDM labeller, 6 outputs [FULL NAVTEST, T1-class, ONE SEED] (added 2026-11-09, Master Mind)

| field | value (MEASURED unless stated) |
|---|---|
| identity | `model_final.pt` sha256 `968a469d5b9abdd279aff19b8031c53e9fec0e2683092bff12cfa93be6a4d3d1`, step 10,075 (`labels_manifest.json`) |
| params | 322,078,274 total, 18,998,850 trainable (pod run `config.json`). 303,079,424 non-trainable. `backbone.*` holds 306,225,152 of the total by checkpoint key count, so about 3.15 M of its parameters are trainable. ⚠️ above the programme's sub-300M line in total count |
| architecture | `--backbone vitl16` (frozen DINOv3, 4 cameras), `--nav-mode command`, `--scorer-sees-trunk`, `--yaw-wrap off`; scorer outputs NC DAC EP TTC C DDC. 64 proposals [M,20,3] at 5 Hz; executed plans [M,8,3] at 0.5 s. Selection rule `navsim_v1` = NC*DAC*(5EP+5TTC+2C)/12 |
| training args | `--labeller online --label-workers 6 --label-chunks 2 --epochs 25 --epoch-unit scenes --batch 4 --accum 64 --lr 2e-4 --weight-decay 0.01 --amp bf16 --score-w 0.1 --tf32 --compile`, seed 0, no warm start; bank 103,037 scenes, 167,300 tuples. Launch gate PASS 2026-11-06T13:31:18; ZZP6_TRAIN_DONE 2026-11-08T18:49:50Z |
| where | HF `Sayood/tanitad-refe-p6-paper-faithful`; dev box `F:/TanitAD_p6read_work/ckpt/run/model_final.pt` |
| result, full navtest, T1-class (NAVSIM v1.1 PDMS, 12,146 tokens, harness PASS, open loop against logged agents) | **PDMS x100 91.20 [90.41, 91.98]**, paired log-cluster bootstrap over 136 logs, 10,000 draws, seed 20260927, which answers another draw of logs only (`level_ci.json`, `raw/2026-11-09-p6-navtest-read/`) |
| sub-scores [95 % CI] | NC 98.85 [98.50, 99.18] · DAC 97.95 [97.50, 98.39] · EP 87.03 [85.76, 88.28] · TTC 95.08 [94.18, 95.93] · C 100.00 · DDC 96.48 [95.65, 97.25] |
| against comparators | u400 88.25: +2.95 [+2.19, +3.77] · P2 88.82: +2.38 [+1.70, +3.05] |
| against the goal | **BELOW GOAL**: 94.55 (DriveZero Table A13, PUBLISHED); upper bound 91.98. Largest sub-score gaps to the paper: EP -5.69, DAC -1.30, TTC -0.66 |
| verdict | `PREREG_P6` as written: **NOT PROVEN** (lower bounds above 0 on both comparators, but longitudinal and lateral components separate adversely: 9 of 21 against u400, 1 of 21 against P2). `H-P6-SPEED-1`: REFUTED as written. Detail and four families: `P6_RESULT.md`, `raw/2026-11-09-p6-navtest-read/` |
| four families | LONGITUDINAL, LATERAL, TACTICAL in `P6_RESULT.md`. TACTICAL, MEASURED on the full navtest: command adherence turn-active 0.887 [0.863, 0.908] (the human's logged future 0.881, a random proposal from P6's fan 0.885); selection quality best of 64 97.90 [97.46, 98.33], regret 6.70 [6.14, 7.30] = zero picks with a non-zero alternative 2.81 + TTC-0 picks 1.58 + the rest 2.32 (2026-11-10, `raw/2026-11-09-p6-navtest-read/selection/`). STRATEGIC: PAUSED (PI 2026-09-19), not a pass |
| caveats | one training seed; deterministic planner, so inference variance does not apply and training variance is unmeasured (`H-ESTIM-SEED-1`). Not closed loop |

### 14.4 `p7_reserve_head` (P7): P6 recipe + drivable-area head + session reserve + yaw input [FULL NAVTEST, T1-class, ONE SEED] (added 2026-11-16, Master Mind)

| field | value (MEASURED unless stated) |
|---|---|
| identity | `model_final.pt` sha256 `2613fc17b9e5d63342c9f42120c5612a6ec7061fda72f83dac46ddd2e70fd3fe`, 1,298,292,047 bytes (`PK/raw/2026-11-16-p7-read/stage3/r2_result.json`, `checkpoint`). 9,075 training steps (MEASURED by the MM 2026-11-16: the run's own `summary.json`, `steps` 9075, `done` true, `model_final_sha256` = the sha256 above) |
| params | **UNVERIFIED** (no `config.json` in the read set; P6 is 322,078,274 total, see 14.3) |
| architecture / recipe | P6's argv (`--scorer-sees-trunk --yaw-wrap off --nav-mode command --labeller online`, seed 0) plus the training-only drivable-area head (P7.1), the session reserve out of every training input (R-A, 16 sessions, 10,141 scenes), the bank on HF, and the measured ego yaw rate as ego slot 4 (`--ego-yaw-table`, `YAW_SCALE` 10.0): `PK/SPEC_P7.md` sections 0-3 and Amendment YAW. P7 minus P6 is a **bundle** of head + reserve (9.84 % fewer scenes) + yaw input + noise; no lever is attributable |
| where | HF `Sayood/tanitad-refe-p7-reserve-head` (INHERITED from the MM's entry); dev box `F:/TanitAD_p7read/run/model_final.pt` |
| result, full navtest, T1-class (NAVSIM v1.1 PDMS, 12,146 tokens, 136 logs, harness PASS, 0 failed, open loop against logged agents) | **PDMS x100 91.0724**, `full_set` mean over all 12,146 tokens (`stage2_p7_full/score_status.json`; `csv_means` equal to the harness 4 dp, `stage3/r2_result.json`). Marginal interval **[90.20, 91.93]**: log-cluster bootstrap over 136 logs, 10,000 draws, numpy `default_rng(20260927)`, an AGENT RECOMPUTE (`PK/raw/2026-11-16-p7-read/marginal_p7_recompute.json`), not the pinned `proxy_eval.boot` stream. Paired intervals below use the pinned stream. Both answer another draw of logs only |
| sub-scores (level, x100) | NC 98.8721 · DAC 97.8594 · EP 86.6816 · TTC 95.2906 · C 99.9918 · DDC 96.5009 (`stage2_p7_full/score_status.json`). Marginal intervals per sub-score: not computed |
| against comparators (paired log-cluster bootstrap, 136 logs, 10,000 draws, seed 20260927; `stage3/r2_result.json`) | **P6 91.1965: -0.12 [-0.51, +0.28]** (3,530 better / 4,560 worse / 4,056 tied; sub-scores NC +0.02, DAC -0.09, EP -0.35 [-0.75, +0.02], TTC +0.21, C -0.01, DDC +0.02, none separated, none adverse) · **P2 88.8184: +2.25 [+1.65, +2.87]** (EP +4.34 [+3.72, +4.98], DAC +0.99 [+0.46, +1.52], DDC -1.00 [-1.46, -0.57] adverse) · **deployed `refe_navtest_final_routefix` 84.4561: +6.62 [+5.76, +7.50]** (`stage2_p7_full/result.json`, `primary`; sub-score intervals vs deployed not computed) |
| against the goal | **BELOW GOAL**: 94.55 (DriveZero A13, PUBLISHED); point 91.07, upper bound 91.93 (agent recompute) |
| verdict | `PK/SPEC_P7.md` section 5 as written: **NOT PROVEN** (lower bound vs P6 -0.51, upper +0.28; `R2.outcome = "NO-GO (NOT PROVEN)"`). Stage 3's own families block is `missing` (a MemoryError traceback), so no family-adverse statement comes from stage 3 |
| determinism | **PASS**: second read bit-identical (`tokens_equal`, `poses_bit_identical`, n 12,146; re-verified from the seams). rc 1 on both reads is the frame-control gate (max 6.18 m, median ~1e-15), the same as P6's, expected |
| four families (`executed_tracked`, P7 minus P6, `PK/raw/2026-11-16-p7-read/chain/fam_ci_P6_vs_P7.json`, per family, never pooled) | LATERAL: 5 of 8 cells separated, all error reductions (heading MAE -0.124 deg [-0.181, -0.067], cross-track MAE -0.026 m [-0.036, -0.016], curvature MAE -0.00024 1/m, yaw-rate MAE -0.047 deg/s [-0.093, -0.002], final cross MAE -0.061 m). LONGITUDINAL: 8 of 20 separated (speed bias -0.045 m/s, along-final bias -0.203 m [-0.257, -0.154], progress ratio mean -0.012, lead progress ratio -0.021), **under-progress rate +0.013 [+0.005, +0.022] the one separated move against P7**; headway, time gap, TTC, speed MAE not separated. TACTICAL: 12 of 33 separated (11 distinct values; brake_stop recall +2.0 pp longitudinal / +2.9 pp 5-way, 5-way accuracy +0.74 pp [+0.01, +1.45], goal-point error -0.049 m [-0.094, -0.001]); command adherence turn-active 0.8805 [0.8555, 0.9025] (P6 0.8869, floor 0.8841), `chain/command_adherence_p7_full.json`. **STRATEGIC: not computed (the instrument still stamps PAUSED; the PI lifted the pause 2026-11-16) = work item, not a pass** |
| caveats | one training seed, deterministic planner: inference variance does not apply, training variance is unmeasured (`H-ESTIM-SEED-1`); bundle attribution; a separated family cell is necessary, not sufficient; not closed loop. Detail: `PK/raw/2026-11-16-p7-read/P7_READ_RESULT.md`; GAC `D-REFE-P7-READ-1` |

### 14.5 `p7field_f` / `p7field_c` (F / C): P7 + 2,000 steps with / without the field loss [FULL NAVTEST, T1-class, ONE SEED] (added 2026-11-22, Master Mind)

| field | value (MEASURED unless stated) |
|---|---|
| recipe | P7 (14.4) as init, 2,000 steps, seed 0, same bank; **F** `--w-field 2.0`, **C** `--w-field 0.0` (`PK/eval/PREREG_AUX_FIELD_LOSS_P7.md`; package `code_10848403`, pod run dirs `refe_runs/p7field_f`, `refe_runs/p7field_c`) |
| result, full navtest, T1-class (NAVSIM v1.1 PDMS, 12,146 tokens, 136 logs, open loop against logged agents) | **F 91.1508 · C 91.2352** (`full_set` mean over all tokens of `refe_stage2_p7field_{f,c}.csv`, sha256 `606740179d98de04…` / `3d3d2936d5dae90d…`) |
| sub-scores (level, x100, F / C) | NC 98.6498 / 98.8762 · DAC 98.0817 / 97.8758 · DDC 96.9043 / 96.4803 · TTC 94.9942 / 95.2248 · EP 86.9820 / 87.0811 · C 100.0000 / 99.9918 |
| F minus C (paired log-cluster bootstrap, 136 logs, 10,000 draws, seed 20260927) | **E1 PDMS -0.0844 [-0.3771, +0.1955]**; DAC-zero share -0.2058 pp [-0.4413, +0.0400]; C3 fan DAC-compliant share +9.4474 pp [8.0722, 10.8551] (failure-enriched subset, not a rate); transparent-frame PDMS -0.7275 [-1.0912, -0.3597] |
| four families | LONGITUDINAL none separated adverse; LATERAL 3 separated adverse (yaw-rate MAE, curvature MAE, last-pose heading); TACTICAL selection = E1; STRATEGIC reported, not gating. Detail `PK/raw/2026-11-22-field-read/FIELD_READ_RESULT.md` |
| against the goal | **BELOW GOAL**: 94.55 (DriveZero A13, PUBLISHED). The best REFe is still C1, 92.5548 |
| verdict | card rule as written: **NOT PROVEN**; K4 not fired; replicates C-seed / F-seed run (adopt_cs). GAC `D-REFE-FIELD-P7-6` |
| caveats | one training seed each; training variance unmeasured until the replicate pair reads (`H-ESTIM-SEED-1`); deterministic planner; not closed loop |

### 14.6 `p5c_c1` / `p5c_c0` (C1 / C0): P7 + 2,000 steps on optimized-driver labels / raw labels [FULL NAVTEST, T1-class, ONE SEED] (added 2026-11-22, Master Mind; the registry had no row for the programme's best REFe)

| field | value (MEASURED unless stated) |
|---|---|
| identity | **C1** `model_final.pt` sha256 `f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4`, 1,288,515,000 B · **C0** sha256 `58fe4aa309ceeb415de9716416a375cdd218eb452f51a5854703bb309ac88ea2`, 1,288,514,552 B. 2,000 steps each, `done` true (the pod runs' own `summary.json`, `refe_runs/p5c_c1`, `refe_runs/p5c_c0`, read 2026-11-22) |
| recipe | P7 (14.4) as init, 2,000 steps, seed 0. **C1** trains on the optimized privileged driver's labels, RJ5 -> Tc20s -> P5-R (`p5r-rj5`, rank 0, table `3b198314`; PI ruling 2026-11-14, GAC `D-REFE-PI-2026-11-15-1`, `D-REFE-P5C-LABEL-1`); **C0** on the raw bank labels. Card `PK/raw/2026-11-11-p5c-readiness/PREREG_P5C.md` + amendments A1-A3.3 |
| where | HF `Sayood/tanitad-refe-p5c` `p5c/c1/model_final.pt`, `p5c/c0/model_final.pt` (LFS sha256 equal to the identity row, checked 2026-11-22) |
| result, full navtest, T1-class (NAVSIM v1.1 PDMS, 12,146 tokens, 136 logs, LQR-tracked, open loop against logged agents) | **C1 92.5548 [91.7982, 93.2579]** · **C0 91.3845 [90.5231, 92.2330]** (marginal log-cluster bootstrap, 136 logs; `PK/raw/2026-11-20-p5c-read/read.json` `levels`; CSVs `refe_stage2_p5c_c1.csv` sha256 `7ae39f85…`, `refe_stage2_p5c_c0.csv` `0071900c…`, identity controls `identity_C1.json` / `identity_C0.json` PASS) |
| sub-scores (tracked, x100, C1 / C0) | NC 98.8021 / 98.8515 · DAC 98.2216 / 98.0240 · DDC 96.1798 / 96.4927 · TTC 95.3318 / 95.2330 · EP 89.7211 / 87.2277 · C 99.9753 / 99.9918 |
| C1 minus C0 (paired log-cluster bootstrap, 10,000 draws, seed 20260927) | tracked **+1.17 [+0.67, +1.65]** (EP +2.49 [+1.69, +3.32]); transparent (no tracker) **-2.31 [-2.82, -1.79]** |
| four families | per GAC `D-REFE-P5C-READ-1`: LONGITUDINAL adverse (speed bias +0.218 m/s [0.168, 0.268], accel MAE +0.070 [0.050, 0.094]); LATERAL cross-track MAE +0.024 m [0.003, 0.047] (heading, curvature, yaw rate not separated adverse); TACTICAL command accuracy not separated; STRATEGIC reported in full |
| against the goal | **BELOW GOAL**: 94.55 (DriveZero A13, PUBLISHED; the logged human scores 94.55 [93.78, 95.23] on our harness). C1 is the best REFe; gap 2.00 |
| verdict | card rule: **GUARD-FAIL, qualifier TM+C, NOT ADOPTED** (`PK/raw/2026-11-20-p5c-read/VERDICT.txt`); C1 is the base of SCORER-FT (`H-SCORERFT-1`) and of the seed-1 replicate C1r |
| determinism | C1 seam re-run identical (12,145 common tokens, max abs dpose 0.0, pick agreement 1.0; `seam_determinism_c1.json`) |
| caveats | deterministic planner; not closed loop. Detail `PK/raw/2026-11-20-p5c-read/report.md` |
| seed replicate C1r (added 2026-11-25, MM) | **C1r** = C1's recipe at `--seed 1` (argv differs by `--seed` and `--out` only; code NEUTRAL). `model_final.pt` sha256 `6e39a57c9a2e3ead0fef2b0d00d1684a708c901b6602ffe0717444f6180654a8`, HF `p5c/c1r`. Full navtest, T1-class: **C1r 92.6706 [91.9481, 93.3795]**. **C1r - C1 = +0.1158 [-0.1783, +0.4007]** (paired log-cluster bootstrap), so **R-NULL**, and the PDMS seed floor is F_REFe = 0.1158 (one draw, 1 df). Seed alone separates 21 of 70 family components, so single-seed REFe family separations need a replicate. C1r is NOT adopted (card rule: selection on noise); **C1 stays the quoted REFe best**. Card `PK/raw/2026-11-25-c1r-read/PREREG_C1R_READ.md`; verdict `PK/raw/2026-11-25-c1r-read/VERDICT_c1r.txt`; GAC `H-ESTIM-SEED-1-REFE` |
| SCORER-FT T (added 2026-11-27, MM) | **T** = C1 + 1,000 steps of the head-level `L_rank` through the trunk (heads `ep,gate`: safe-only EP pairs with `--rank-ep-gap 0.02` + top-8 gate pairs `--rank-gate-topk 8`, `--rank-w 0.03125`, `--scorer-sees-trunk`, `--score-w 0.1`, lr 5e-5, batch 4 x accum 64, bf16, seed 0, init `p5c_c1/model_final.pt`; argv `PK/raw/2026-11-24-scorerft-read/argv_t.json`, from the pod `config.json` sha256 `829586de…`; card `PK/raw/2026-11-20-scorer-ft/PREREG_SCORER_FT.md` sha256 `adc1b2ae…`, `H-SCORERFT-1`). **Control C** = the same recipe with `--rank-w 0.0` (`argv_c.json`; the argvs differ in `--rank-w`, `--rank-heads`, `--rank-ep-gap`, `--rank-gate-topk`, `--out` and the code package, `code_3609aa2b` vs `code_83411c28`); C `model_final.pt` sha256 `d40dd516d48f12a6b4b3330c4ae47ab345c5d969d27ccccb5f251d336a0955e8` (`pod_summary_c.json`, done true, 1,000 steps). **T `model_final.pt` sha256: not banked** in the read folder or any other repo artifact; HF `Sayood/tanitad-refe-p5c` `scorerft/t/model_final.pt` has LFS sha256 `d77e705ef549f7084158624870346ba7c155f28cf584bbe9998268a9664c2839` (1,288,515,000 B; read from the HF API 2026-11-27 by the MM; no pod-side sha exists to cross-check it, but the same query returns C's LFS sha256 `d40dd516…` equal to `pod_summary_c.json`, the control). What the repo does bank: T seam sha256 `d42d79113ca34c3031c03f514766c441f473b86e5b593ff224db4b79ac277884`, proposals dump `ea44c916…` (C seam `914bdd0a…`, dump `848e6561…`; `seam_ledger.json`); T metrics `PK/raw/2026-11-24-scorerft-pick/evidence/metrics_scorerft_t.jsonl` sha256 `09cdaf83…`. Full navtest, T1 (NAVSIM v1.1 PDMS, LQR-tracked, 12,146 tokens, 136 logs): **T 91.77 [90.95, 92.56]** vs **C 92.67 [91.90, 93.40]**; **T − C −0.9015 [−1.2021, −0.5874]**, paired log-cluster bootstrap 10,000 draws, seed 20260927 (`PK/raw/2026-11-24-scorerft-read/read_stage1.json` `levels`, `T_minus_C`); NC −0.77 [−1.01, −0.54], DAC −0.56 [−0.81, −0.31], TTC −2.11 [−2.60, −1.62] separated adverse, DDC −0.93 [−1.28, −0.59], EP +0.94 [+0.60, +1.28], comfort −0.0082 [−0.0279, 0.0000]. Mechanism (64-proposal tables, `read_stage1.json` `families.TACTICAL.(b)_selection_quality`): EP Spearman T − C +0.3534 [0.3340, 0.3748]; regret (oracle − pick) C 6.673 -> T 7.605, T − C +0.932 [+0.609, +1.241], made of regret_ep 2.608 -> 1.697 (−0.911 [−1.003, −0.822]), regret_gate 2.575 -> 3.846 (+1.271 [+0.975, +1.567]), regret_ttc 1.437 -> 1.959 (+0.521 [+0.333, +0.716]); zeroed picks 2.81 % -> 4.07 % (+1.26 pp [0.97, 1.55]); oracle-of-64 +0.030 [−0.031, +0.090] (generator not damaged). The EP term worked on the head it targets and the pick paid for it in the gates. Four families (T − C, `read_stage1.json` `families`, never pooled): LONGITUDINAL 12 rows separated adverse (min TTC −0.498 s [−0.617, −0.380], headway −0.103 m [−0.181, −0.021], time gap −0.042 s [−0.062, −0.023], lead violations +1.09 pp [+0.62, +1.54], speed MAE +0.032 m/s [+0.017, +0.049]; speed bias +0.195 m/s [+0.170, +0.222] is reported, the tool does not flag a bias row); LATERAL 5 rows adverse (heading MAE +0.141 deg, yaw-rate MAE +0.085 deg/s, cross-track MAE +0.039 m, final cross-track MAE +0.139 m, last-pose heading +0.250 deg); curvature MAE not separated; TACTICAL 5 decision rows adverse (lateral accuracy −0.0077, 5-way accuracy −0.0093) plus selection regret and zeroed picks; goal-setting NOT COMPUTABLE (no goal label on navtest); STRATEGIC reported in full, decision accuracy −0.0023 [−0.0063, +0.0016] not separated (`strategic_family_T_C.json`). 25 separated-adverse rows in all, listed in `NOTE.md`. Against the goal: **BELOW GOAL** 94.55 (T and C both). Verdict **O3, FAIL (P1 FAIL, G1 FAIL on NC, DAC, TTC), NOT ADOPTED** (`PK/raw/2026-11-24-scorerft-read/VERDICT_stage1.txt`, GAC `H-SCORERFT-1`); Stage 2 (Cs, Ts) not run; all controls PASS (CTRL-DET full-seam bit-identity). One seed per arm, training variance not measured; deterministic argmax, so no inference variance. Navtest is SNOOPED for the lever choice (card). ⚠️ `PLAN_REFE_9455.md` §1 quotes T as "EP regret 2.47 -> 1.59, safety regret 4.20 -> 6.01": that is a different decomposition (first failing sub-score) whose tables (`scorerft_read/propscore/full_SFTT_*`) are not in the repo, so those two pairs are NOT re-derived here; the figures above are from `read_stage1.json`. |
| SCORER-FT P (added 2026-11-27, MM) | **P** = C1 + 1,000 steps of the routed pick-level `L_rank` (head `pick`, weight w* = 0.125 by the card's weight rule, seed 0; card `PK/raw/2026-11-24-scorerft-pick/PREREG_SCORERFT_PICK.md` sha256 `7c39a57b…`). `model_final.pt` sha256 `e56ee34cf4996d247f4ce5e87291a7458237378832641609709b91f78018ed7f`, HF `Sayood/tanitad-refe-p5c` `scorerft/p/model_final.pt` (LFS sha256 equal, checked 2026-11-26). Full navtest, T1 (NAVSIM v1.1 PDMS, LQR-tracked, 12,146 tokens, 136 logs): **P 90.13 [89.11, 91.09]**; P − C (C = C1 + 1,000 steps matched fine-tune, 92.67 [91.90, 93.40]) **−2.5453 [−3.0485, −2.0851]**, paired log-cluster bootstrap 10,000 draws; NC −1.27, DAC −1.71, TTC −4.07 separated adverse, EP +0.64. Verdict **OP6 FAIL, NOT ADOPTED** (`PK/raw/2026-11-24-scorerft-read/p_stage1/VERDICT_p_stage1.txt`, GAC `H-SCORERFT-2`). One seed; training variance not measured. |

## 15. refcv7-r101-s0 — refcv6 + FIX-1..5 + NEW-1/NEW-2 + A9 box head [NON-PARITY · NavSim zero-shot · ONE SEED]

⚠️ **Not the DrivoR planning heads.** That scope was renamed DrivoR-T on 2026-09-26 (`SPEC_DRIVORT.md`); this
arm passes none of `--refcv7` / `--w-r7-wta` / `--w-r7-scorer` and deploys refcv6's 1,145-parameter
goal-distance scorer. H-REFCV7-1/2/3 are UNTESTED (`GOALS_AND_CLAIMS.md`, correction 2026-10-11).

| Field | Value |
|---|---|
| **Status** | ✅ **TRAINING FINISHED** 2026-10-03 20:38 Berlin at step **50,400** (started 2026-09-28); 0 restarts; ~9.9 s/step. Val plateau from ~35k. |
| **Code** | commit `fec3a0d`; spec `SPEC_REFCV7.md` (PI 2026-09-26) — refcv6 + FIX-1..5 + NEW-1 (`ha0_ext_pose`) + NEW-2 (10 cm map, A6/A7 pooled BEV) + A9 box head (300 queries) + A2 selection mechanisms ON; strategic layer OFF (PI ruling R5). |
| **Params** | **100,468,987** (MEASURED, `ckpt/config.json`). |
| **Corpus** | ⛔ **NON-PARITY** — 4,369 clips, `require_parity False`; not comparable to parity-corpus arms. |
| **Checkpoints** | `ckpt_50400_full.pt` md5 `d5f104ee54ba6b2861e38030b4f6fcf1`; `ckpt_50400.pt` md5 `b418d0fc4a92a6848c246a6a7c50207b`. HF `Sayood/tanitad-refcv7-r101-s0` (private) holds `ckpt_5000`. |
| **Graph audit** | `grad_unreachable`: `core.decoder.control_head`, `offset_head`, `scorer.goal_point`; declared_vs_built **0 mismatches**. |
| **Tier / estimator** | NavSim open-loop benchmark (T1-family), zero-shot, never closed loop. `paired_navsim_log_cluster_bootstrap`, n_boot 2000, navtest 136 / navhard 76 log clusters. Answers *another draw of LOGS?*; inference variance vs the R7_A1_s1 seed floor; **training variance UNTESTED (one seed)**. |
| **Evidence** | `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/raw/milestones/step{5000,30000,50400}/BARS.json`, `families_{navtest,navhard}_R7_A1.json`; narrative `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/RESULT.md` §8. |

### 15.1 Committed bars (MEASURED, `BARS.json`)

| suite (bar) | 5k | 30k | **50.4k** | STOP | CV | ECHO | 50.4k paired Δ vs STOP | verdict |
|---|---|---|---|---|---|---|---|---|
| navtest PDMS ×100 (BAR-R7-N1, 12,146 tokens) | 65.60 | 71.88 | **69.99** | 61.82 | 20.65 | — | **+0.0817 [+0.0612, +0.1007]** | ✅ **PASS** (all steps) |
| navhard two-stage EPDMS (BAR-R7-NH1) | 0.1624 | 0.2269 | **0.2022** | 0.2985 | 0.1148 | 0.1429 | **−0.0964 [−0.136, −0.0589]** | ❌ **FAIL** |
| warmup two-stage EPDMS | 0.4487 | 0.5224 | **0.5042** | 0.5212 | 0.3971 | 0.4287 | margin −0.0171 (interval UNAVAILABLE, 7 logs < 8; seed floor 0.0061) | ❌ **FAIL** (30k: NOT PROVEN) |

**50.4k vs 30k:** navhard −0.0248 [−0.0545, +0.0046], not separated. navtest −1.89 points is cross-device
(30k CPU, 50.4k CUDA) — not admissible as a training effect. ⇒ **no evidence that steps 30k→50.4k helped on NavSim.**

### 15.2 Perception heads (trainer-val — NOT eval-grade)

| head | value |
|---|---|
| map (10 cm) | lane IoU 0.164, edge 0.042; at 0–20 m edge 0.0009, hatched 0.0 |
| box head (A9, 300 queries) | AP 0.248 / 0.131; with NMS 0.349 / 0.300; 2.12 boxes per object; conf_ratio 0.0059 |

### 15.3 Fan ceiling (MEASURED, T0 diagnostic - oracle uses GT, `selected` alone is the T1 open-loop pick; PhysicalAI held-out) *(corrected 2026-10-11: was "MEASURED, T1-family open loop, PhysicalAI held-out")*

**CORRECTED 2026-10-11 - the figures this subsection carried belong to `refc-base-30k`, not to refcv7.** *(corrected 2026-10-11: was "Oracle-in-fan ADE **0.1914 m** vs selected **0.4728 m** (Δ +0.2813 [+0.2127, +0.3543]); a >2× better candidate on **41.09 %** of windows; `sampler_ranks_the_fan` false. Random-pick control **not yet run** — `D-REFCV7-FANCEIL`." - those figures are REF-C-base at step 29,999: 128 anchors, 881 windows / 40 val episodes (`taniteval/results/scaleab_refc-base-30k_vs_refc-xl-30k.json` `gap["refc-base-30k"]` and `comparisons.oracle_in_fan_full.a`; ADE@2s 0.4728 = `taniteval/results/driving_refc-base-30k.json` `headline.ade_0_2s.mean`, MODEL_REGISTRY REF-C-base results).)*
**refcv7-r101-s0 @ 50,400** (ckpt_50400.pt md5 b418d0fc4a92a6848c246a6a7c50207b; 4,754 windows / 139 episodes / 117 candidates; T0 DIAGNOSTIC, FULL-SET mean, episode-cluster bootstrap n_boot 2000 - *another draw of EPISODES?* only): oracle-in-fan **0.1143 m** [0.1057, 0.1257] vs selected **0.2772 m** [0.2527, 0.3051] - delta **+0.1630 m [+0.1446, +0.1825]** (paired); a candidate more than 2x better than the selected one exists on **44.17 %** of windows; inference-seed replicate (seed 1, same checkpoint): 0.1145 / 0.2790 / +0.1645 [+0.1454, +0.1847] / 44.95 %; one training seed; `sampler_ranks_the_fan` false (`ckpt/config.json` `selection`).
Random-pick control now RUN on refcv7 (was: not yet run): uniform-random pick 1.5501 m [1.5081, 1.5905], selected better by +1.2728 [+1.2201, +1.3232], skill fraction 0.8865 (point estimate); but the plain argmax of refined_logits is 0.2732 (-0.0040 [-0.0069, -0.0016] vs selected, separated) and a random pick among the model's own top-2 by refined_logits is 0.2994, so re-ranking by the model's own logits recovers only 0.0040 m of the 0.1630 m gap - the rest is a GT-peeking ceiling. Raw: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/battery/raw/fanctl_x8/ctl_refcv7_50400_fan_s0.json` (+ `_s1`); narrative `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/battery/RESULT.md` section D-REFCV7-FANCEIL. Not comparable with the base-30k panel (different windows, 117 vs 128 anchors): do not pool or difference them. `D-REFCV7-FANCEIL`.

### 15.4 refcv7-r101-s0 @ 50,400 - baseline rows banked for SPEC_REFCV8 (banked 2026-10-11)

*Why this subsection exists.* `Project Steering/SPEC_REFCV8_DRAFT.md` (REGISTERED 2026-10-11) cites refcv7-50,400 values as the baseline refcv8 is read against; its R10 token-presence check found 8 of 29 cited values in neither this registry nor `GOALS_AND_CLAIMS.md`. **Each value below was re-read from the raw JSON named in its row on 2026-10-11 (MEASURED, our artifact)** - not from the SPEC, a RESULT narrative or a summary. Arm throughout: refcv7-r101-s0 step 50,400, **one training seed** (checkpoint md5s: the table at the top of this section; the md5 lines in the route package, `RESULT_A6.md` L10-11, are INHERITED - they are not inside the JSONs). Every interval answers *another draw of EPISODES (or LOGS)?* only: **training variance UNTESTED**; inference variance is shown as the sampler-seed s0 / s1 pair wherever a second seed exists. Raw files are named as repo paths; the copies read were taken from `origin/agent/arch-inf-20260803` @ `83663c9`.

#### 15.4.1 NavSim on the LEGAL inputs (R7_VMAXOFF) - the BAR-R8-N4 baseline

Tier: NavSim PDM scorer on the model's emitted plan - open-loop plan scoring, T1-family, **not** closed loop (`summary_navtest...json` `tier`). Backend: model arms scored on **Thor**, floors (STOP / CV / ECHO) banked on the dev box, so every LEGAL-minus-floor pair is **MIXED-BACKEND**, admitted under `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-04-navsim-thor-backend/RULING_BACKEND_POLICY.md`. Input set (LEGAL): frames + ego pose/velocity at t0-1.0..t0 + BARE driving_command; max speed = UNKNOWN row (`v_max_valid=0`); no route checkpoint, no turn distance. Estimator: `navsim_log_cluster_bootstrap` (paired: `paired_navsim_log_cluster_bootstrap`), unit `log_name`, n_boot 2000 - blind to training and inference variance.

| suite | refcv7-50,400 LEGAL | 95% interval | n | STOP | paired LEGAL - STOP | CV | paired LEGAL - CV |
|---|---|---|---|---|---|---|---|
| navtest PDMS x100 (single-stage token mean) | **70.2048** | [68.55, 71.82] | 12,146 tokens / 136 logs | 61.8202 | **+8.3846** [+6.36, +10.24] separated | 20.6517 | +49.5532 [+47.29, +51.76] separated |
| navhard official two-stage EPDMS (decimal; x100 = 19.8729) | **0.1987** | [0.1653, 0.2336] | 76 logs / 225 two-stage keys | 0.2985 | **-0.0998** [-0.1383, -0.0627] separated | 0.1148 | +0.0839 [+0.0437, +0.1266] separated |

* **navtest.** Sub-scores x100: NC 89.8073, DAC 87.3703, EP 68.2735, TTC 79.1289, C 99.9424, DDC 94.7143; tokens zeroed by NC or DAC 2624 (STOP: 732). Paired against the privileged-input arm R7_A1 (map posted speed limit; PDMS 69.9904, A1 seed 1 69.8506): +0.2144 [+0.04, +0.40] - **below 2x the inference-seed floor** (|A1 - A1_s1| = 0.1398, 2x = 0.2796), so the speed input is not shown to matter on navtest; the LEGAL arm reproduces the official value to |diff| 0.0e+00.
* **navhard.** Stage one 0.5222, stage two 0.3902 (`official_rows`); ECHO `ha0_ext` 0.1429, paired LEGAL - ECHO +0.0558 [+0.0220, +0.0920] separated; CV paired as above; device `cuda as_trained`. The dev-box privileged-input arm R7_A1 reads 0.2022 in section 15.1 - a different input set AND backend, set beside, **not** differenced here. LEGAL < STOP on navhard: the arm **loses to doing nothing** on the decisive NavSim bar, as it does at 15.1.
* **Raw.** `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/raw/milestones/step50400/thor_scores/navtest/summary_navtest_vmaxoff_legal.THOR.json` (`arms.R7_VMAXOFF`, `pairs.R7_VMAXOFF__minus__*`); `.../thor_scores/navhard/summary_navhard_vmaxoff_legal.THOR.json` (`arms`, `intervals`) and `.../navhard/pairs_navhard_vmaxoff_legal.THOR.json` (`pairs`); run list `.../thor_scores/THOR_RUNS.md` (prints the navtest PDMS 70.2048 and the navhard EPDMS x100 as 19.8729). The summary's own `paired_intervals_vmaxoff_vs_each` key reads ERROR (FileNotFoundError); the navhard pairs are in the separate `pairs_` file above - both paired intervals vs STOP exist, contrary to SPEC_REFCV8 section 6.2's "owed" for the navtest one.

#### 15.4.2 Route following: S-ROUTE (dense A6 capture) and S-GRID (A5 eval grid)

Tier: **T1 open-loop pick** (the model's own selected candidate; SPEC_REFCV8 section 8.1 stamps these T1). The ORACLE-117 row is **T0** (a label-side bound that peeks at GT; a denominator, never a driving number). Estimator: full-set point estimate, **episode-cluster bootstrap** intervals (`taniteval.ci`; the artifacts' `_estimator` field; n_boot is not carried by these files); the REGRET interval is the paired `delta_ci95` of the same bootstrap. Sampler seeds 0 and 1 are two draws of the same checkpoint (inference variance). Pick = rule `V0` (the model as trained, no graft). **S-ROUTE** = `a6_dense_score.json`: capture on Thor, 139 episodes; selection (`capture.window_list`) = every GT-turn window of the 23,772 eval windows (n = 2,317) plus an equal-count seeded random sample of the rest, so it is turn-heavy by design; GT-straight n = 1,347; turn + straight + gentle scored together n = 3,940. **S-GRID** = `route_analysis.json`: the A5 eval grid, 1,112 windows (turnL 40, turnR 67, straight 588, gentle 105, unclassified 312), GT-turn n = 107 windows / 38 episodes.

| quantity | seed 0 | seed 1 | n | note |
|---|---|---|---|---|
| S-ROUTE turn direction-correct (V0 pick) | **0.8153** [0.7299, 0.8847] | 0.8131 [0.7259, 0.8860] | 2,317 GT-turn windows | SPEC_REFCV8 cites 0.8153 |
| S-ROUTE straight direction-correct | **0.9629** [0.9476, 0.9762] | 0.9577 [0.9408, 0.9727] | 1,347 GT-straight windows | SPEC cites it rounded to 0.963 |
| S-ROUTE straight ADE (m, key `ade`) | 1.6783 [1.4884, 1.8794] | 1.6500 [1.4577, 1.8498] | 1,347 | SPEC cites 1.678 (horizon as stated in SPEC section 8.1: 0-6 s; the JSON key is `ade`) |
| S-ROUTE turn ADE of the pick (m) | 3.2967 [2.9198, 3.7274] | 3.2736 [2.8897, 3.6909] | 2,317 | |
| S-ROUTE turn ADE of ORACLE-117 (m, **T0 bound**) | 1.2250 [1.1261, 1.3370] | 1.2288 [1.1294, 1.3427] | 2,317 | the ADE-nearest of the 117 candidates |
| **REGRET** (m) = pick ADE - ORACLE-117 ADE, paired | **2.0718** [1.7426, 2.4477] | 2.0448 [1.7141, 2.4142] | 2,317 | T0 denominator only; SPEC cites 2.072 [1.743, 2.448] |
| S-GRID turn direction-correct (pick) | **0.8411** [0.7423, 0.9197] | 0.8505 [0.7553, 0.9241] | 107 windows / 38 ep | `K_core_pick` = `E_e9_pick`; SPEC cites 0.8411 |
| S-GRID heading-15 (`E_e9_pick_headagree`) | 0.5140 [0.4228, 0.6027] | 0.4953 [0.3934, 0.5955] | 107 windows / 38 ep | SPEC cites 0.514 [0.423, 0.603] |
| S-GRID random-in-reach pick (control) | 0.3849 [0.3378, 0.4329] | not read | 107 windows | SPEC: the control must read chance; fan-contains (`C_fan_reach`) 1.0000 |

* **Dense heading-15 (0.505 seed 0 / 0.510 seed 1) stays INHERITED** (`RESULT_R1.md` H0; the artifact is on Thor) - not re-read here. **S-ROUTE PRIOR-WRONG-PICK and S-ROUTE LEAD-VIOL are NOT computed** (SPEC_REFCV8 sections 8.2 / 8.7: no plan capture on the A6 list).
* Raw: `TanitAD Research Lab/Architecture & Inference/Research/2026-10-04-refcv7-route-following/raw/a6_dense_score.json` (`dense_seed{0,1}.V0.{turn,straight}`, `dense_seed{0,1}.ORACLE.turn.ade`) and `.../raw/route_analysis.json` (`chain_eval_s{0,1}.turn`, `class_counts_eval`). A6 and A7 label-file sha256 are recorded inside `a6_dense_score.json` `spec` (expected == on disk).

#### 15.4.3 PRIOR-WRONG-PICK baseline (S-GRID; descriptive, post-hoc, NOT pre-registered)

`TanitAD Research Lab/Architecture & Inference/Research/2026-10-04-refcv8-tactical-conditioning/raw/d0b_prior_follow.json` (`d0b_prior_follow.py`: banked eval fans, CPU; the prior's side = direction class of the terminal heading of `prior_path`, the `ha0_ext_pose` residual prior). **No interval is carried by this artifact** (point rates on a small n), so none is quoted. Keys `eval_s0g` (sampler seed 0) and `eval_s1`. Tier: T1 open-loop pick.

| quantity | seed 0 (`eval_s0g`) | seed 1 (`eval_s1`) | n |
|---|---|---|---|
| **PRIOR-WRONG-PICK**: pick direction-correct on GT-turn windows where the prior's side differs from GT | **0.6739** | 0.6957 | 46 windows (both seeds) |
| pick direction-correct when the prior is right | 0.9672 | 0.9672 | 61 windows |
| pick takes the prior's side when the prior is wrong | 0.3043 | 0.2826 | 46 windows |
| wrong turn picks / of which on the prior's side | 17 / 14 | 16 / 13 | 107 GT-turn windows |
| prior direction-correct on GT-turn windows | 0.5701 | 0.5701 | 107 windows |

#### 15.4.4 X7 LEAD-VIOL baseline (S6, the 6 s block; Tier T1 open loop)

Raw: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-11-r7base-fourfamily/raw/lead_viol_s0.json` and `lead_viol_s1.json` (key `S6`); code `.../code/r7base_stageB.py`; narrative `.../RESULT.md` section 4. S6: 3668 windows, 139 episodes, instants 1..6 s (dt 1.0 s); **lead windows 1,151** (join state `LEAD` of the X7 k12/dt0.5 lead block; 75 episodes); **at-risk windows 830** (63 episodes) = lead window AND the human keeps a time gap >= 1.0 s (the human's gap is undefined on 229 lead windows and below 1.0 s on 92). Estimator: episode-cluster bootstrap, n_boot 2000 (`share_of_at_risk_ci` is the package author's own bootstrap over the at-risk windows; `lead_viol` itself emits only the all-lead-window `ci`); paired rows use `paired_episode_cluster_bootstrap`. Sampler seeds 0 / 1 = inference variance: **|s0 - s1| on `share_of_at_risk` = 0.0012**; training variance UNTESTED.

**Denominator (PI ruling 2026-10-11, restated in SPEC_REFCV8 section 8.7 verbatim):** "the PI wrote 'use the human <=1s gap', read as conditioning on the human's 1 s gap" - so the headline is `share_of_at_risk`, over the 830 at-risk windows; `share` (all 1,151 lead windows) and `share_incl_lost_lead` are sensitivity rows, never the bar. **The columns below carry BOTH denominators for EVERY arm - compare arms only within one column.**

| seed | arm | `share` (all lead windows) [95%] (n_viol/n) | **`share_of_at_risk`** [95%] | n at-risk | plan lost the lead | `share_incl_lost_lead` | r7base progress ratio (see caveat) | progress-matched share (ratio >= 0.9) |
|---|---|---|---|---|---|---|---|---|
| 0 | refcv7-50,400 (`os`) | 0.0426 [0.0197, 0.0734] (49/1,151) | **0.0590** [0.0272, 0.1002] | 830 | 28 | 0.0652 | 1.1078 | 0.0679 (n 707) |
| 0 | hold-v0 (`ha0`) | 0.0765 [0.0415, 0.1214] (88/1,151) | **0.1060** [0.0590, 0.1672] | 830 | 43 | 0.1112 | 1.0586 | 0.1424 (n 597) |
| 0 | echo (`ha0_ext`) | 0.0313 [0.0183, 0.0462] (36/1,151) | **0.0434** [0.0253, 0.0629] | 830 | 33 | 0.0573 | 0.9429 | 0.0501 (n 679) |
| 0 | STOP | 0.0000 [0.0000, 0.0000] (0/1,151) | **0.0000** [0.0000, 0.0000] | 830 | 43 | 0.0348 | 0.0000 | NA |
| 1 | refcv7-50,400 (`os`) | 0.0434 [0.0217, 0.0715] (50/1,151) | **0.0602** [0.0295, 0.0977] | 830 | 28 | 0.0660 | 1.1040 | 0.0697 (n 703) |
| 1 | hold-v0 (`ha0`) | 0.0765 [0.0415, 0.1214] (88/1,151) | **0.1060** [0.0590, 0.1672] | 830 | 43 | 0.1112 | 1.0586 | 0.1424 (n 597) |
| 1 | echo (`ha0_ext`) | 0.0313 [0.0183, 0.0462] (36/1,151) | **0.0434** [0.0253, 0.0629] | 830 | 33 | 0.0573 | 0.9429 | 0.0501 (n 679) |
| 1 | STOP | 0.0000 [0.0000, 0.0000] (0/1,151) | **0.0000** [0.0000, 0.0000] | 830 | 43 | 0.0348 | 0.0000 | NA |

Paired (`paired_episode_cluster_bootstrap`, on the **all-lead-window `share`**, n 1,151 - NOT on the at-risk denominator; the refcv8 - refcv7 bar in SPEC_REFCV8 section 8.7(c) is on `share_of_at_risk`, so that paired read is still to be formed):

| seed | pair | delta | n_viol | verdict |
|---|---|---|---|---|
| 0 | os - STOP | +0.0426 [+0.0197, +0.0734] | 49 vs 0 | separated |
| 0 | os - hold-v0 | -0.0339 [-0.0645, -0.0052] | 49 vs 88 | separated |
| 0 | os - echo | +0.0113 [-0.0074, +0.0352] | 49 vs 36 | NOT separated |
| 1 | os - STOP | +0.0434 [+0.0217, +0.0715] | 50 vs 0 | separated |
| 1 | os - hold-v0 | -0.0330 [-0.0651, -0.0037] | 50 vs 88 | separated |
| 1 | os - echo | +0.0122 [-0.0056, +0.0334] | 50 vs 36 | NOT separated |

* Controls: STOP reads exactly 0.0000 on LEAD-VIOL and 0.000 on progress (STOP is censored by construction: 1003 of 1,151 plan TTCs pinned at the cap); human-as-plan reads 0 by construction (INHERITED from `RESULT.md`/`tests/test_lead_viol.py`, not in the JSON). The arm-to-name mapping hold-v0 = `ha0`, echo = `ha0_ext` is INHERITED from `RESULT.md` section 4 (the JSON carries only the keys). **refcv7 is not better than its echo here** (os - echo not separated at either seed) and is better than hold-v0 (separated).
* **Denominator trap in the SPEC text:** SPEC_REFCV8 section 8.7(b) prints "hold-v0 0.0765; echo 0.0313" beside the headline 0.0590. Those two controls are the **all-lead-window** `share`; the refcv7 headline is the **at-risk** share. On one denominator the at-risk reads are refcv7 0.0590, hold-v0 0.1060, echo 0.0434 (this table). Quote controls from the same column as the headline.
* S2 (2 s block) is nearly blind: refcv7 `share_of_at_risk` 0.0054 (5 violations) / 0.0086 (8) over 927 at-risk windows (`S2` key of the same files): reported, not barred.

⛔ **PROGRESS-RATIO CAVEAT - the baseline's `lead_progress_ratio_clipped` is NOT YET COMPUTED (a work item).** The "progress ratio 1.1078 (seed 0) / 1.1040 (seed 1)" in the table is `mean_progress_ratio_plan_over_human` as written by `r7base_stageB.py` L98-L108: a `nanmean` over **all lead-valid windows (n 1,151)** of plan x(6 s) / human x(6 s) - the along-track coordinate of the last grid instant, **unclipped**. The registered instrument `taniteval/taniteval/lead_metrics.py::lead_progress` (L509-L545; MM ruling 2026-10-11) is a different quantity: a per-window **arc-length** ratio over the **at-risk** windows (human arc >= `min_human_arc_m`), and the DECISION reading is `lead_progress_ratio_clipped` - each ratio clipped at 1.0, then averaged - so out-running the human in some windows cannot buy back crawling in others. The raw JSON carries only the aggregate mean and a count (707 of 830 at-risk windows at ratio >= 0.9, seed 0), not per-window ratios, so the clipped value **cannot be derived from it and is not estimated here**. WORK ITEM (CPU, seconds): rebuild the S6 panel with `r7base_stageA.py` from the banked dumps (the `panel_dir` recorded in the JSON is a scratchpad string that did not resolve) and call `lead_progress` for both inference seeds. Until then 1.108 may be quoted only as "r7base mean x-ratio over lead windows" - **never as `lead_progress_ratio` and never against the 0.90 bar.** Holds regardless: STOP reads exactly 0 on it, and a clipped mean is <= 1.0 by construction.

**15.4.4 sub-row, 2026-10-11 (EvalFlyWheel) - the REGISTERED LEAD-PROGRESS baseline: `lead_progress_ratio_clipped` on the at-risk windows (S6, Tier T1 open loop).** This closes the "NOT YET COMPUTED" work item in the caveat above. The table above is not edited: its "r7base progress ratio" column is still the stage-B x-ratio and must not be read against the 0.90 bar.

Raw: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-11-r7base-fourfamily/raw/leadprog_s6_s0.json` and `leadprog_s6_s1.json`; log `.../raw/leadprog_stageD.log`; code `.../code/r7base_stageD_leadprog.py` (the stage-B join copied call for call, so the windows, lead set and time gaps are the ones in the table above). Instrument: `taniteval/taniteval/lead_metrics.py` blob `bd89520d` at tip `cd64a04` - `lead_viol(..., plan_arc=path_arc_length(plan), human_arc=path_arc_length(human))` and `lead_viol_verdict` - run CPU-only on the dev box against the S6 panel rebuilt by stage A from the banked `D:/refcv7_eval_kit/battery/step50400_a6text/dump_s0|s1` dumps. S6: 3,668 windows, 139 episodes, lead windows 1,151, **at-risk windows 830 (63 episodes), all 830 usable** (0 with a human arc < 0.5 m, 0 non-finite). Arc = polyline length over (origin, the six 1 s waypoints); a sparse grid under-reads a curved path by the same small factor for plan and human, and only the ratio is read. Estimator: episode-cluster bootstrap, n_boot 2000, seed 0, answering "another draw of EPISODES" only (the interval on the unclipped mean is the instrument's; the interval on the clipped mean is computed in the script from the instrument's per-window ratios, key `script_side`). Sampler seeds 0 / 1 = inference variance; training variance UNTESTED.

| seed | arm | n at-risk (usable) | `lead_progress_ratio` (unclipped mean) [95%] | **`lead_progress_ratio_clipped`** [95%] (decision) | `meets_min_progress` (clipped >= 0.90) | `overshoot_masks_crawl` | `lead_viol_verdict` |
|---|---|---|---|---|---|---|---|
| 0 | refcv7-50,400 (`os`) | 830 (830) | 1.1506 [1.0468, 1.2857] | **0.9539** [0.9351, 0.9698] | True | False | ADMISSIBLE-BAR-PENDING-BASELINE |
| 1 | refcv7-50,400 (`os`) | 830 (830) | 1.1453 [1.0473, 1.2753] | **0.9530** [0.9341, 0.9692] | True | False | ADMISSIBLE-BAR-PENDING-BASELINE |
| 0, 1 (model-free, bit-identical) | hold-v0 (`ha0`) | 830 (830) | 1.1283 [1.0027, 1.2982] | **0.8996** [0.8628, 0.9317] | False | True | INADMISSIBLE-CRAWL |
| 0, 1 (model-free, bit-identical) | echo (`ha0_ext`) | 830 (830) | 1.0422 [1.0088, 1.0850] | **0.9265** [0.9009, 0.9479] | True | False | ADMISSIBLE-BAR-PENDING-BASELINE |
| 0, 1 (model-free, bit-identical) | STOP | 830 (830) | 0.0000 [0.0000, 0.0000] | **0.0000** [0.0000, 0.0000] | False | False | INADMISSIBLE-CRAWL |

* **Headline: the refcv7-50,400 baseline `lead_progress_ratio_clipped` is 0.9539 (seed 0) / 0.9530 (seed 1)**, |s0 - s1| = 0.0009, clearing the 0.90 bar by 0.054; `overshoot_masks_crawl` False. The unclipped mean (1.1506 / 1.1453) is lifted by 450 (seed 0) / 451 (seed 1) of 830 at-risk windows (54.2 % / 54.3 %) where os out-runs the human (mean ratio 1.363 / 1.354 there); the median ratio is 1.005, the ratio of means (sum of plan arcs / sum of human arcs) is 1.0154 / 1.0130, and 121 (seed 0) / 126 (seed 1) windows sit below 0.90 (mean deficit 0.101 / 0.103 over the windows below 1.0). `lead_viol_verdict(os)` is ADMISSIBLE-BAR-PENDING-BASELINE at both seeds by construction: os IS the baseline, so no refcv7-vs-refcv7 paired read exists; the refcv8 verdict is formed as `lead_viol_verdict(refcv8, paired=paired_lead_viol(refcv8, os))`.
* **The stage-B 1.108 is NOT this quantity and must not be quoted against the bar.** On the same arm (seed 0): plan x(6 s) / human x(6 s) = 1.1078 over all 1,151 lead windows but 1.0009 over the 830 at-risk windows; the registered arc-length, at-risk, unclipped reading is 1.1506; the decision (clipped) reading is 0.9539. Three different numbers for three different questions.
* **Controls.** STOP reads exactly 0.0000 (all 830 windows at ratio 0) and lands in INADMISSIBLE-CRAWL, as designed. **hold-v0 reads 0.89961 - 0.0004 UNDER the bar** (interval [0.8628, 0.9317] straddles 0.90): INADMISSIBLE-CRAWL on the registered point-estimate rule, with `overshoot_masks_crawl` True (its unclipped 1.128 would have passed) - the case the clipped rule exists for, but also a statement that the 0.90 bar does not separate a constant-velocity line from admissible by more than rounding. Echo reads 0.9265 (ADMISSIBLE); hold-action `ha` reads 0.92648, equal to the echo to 5 dp.
* **Paired at the AT-RISK denominator (the `x7_direction_met_at_risk` key; `paired_lead_viol`, os as arm A, informational - the refcv8 bar pairs refcv8 against os).** os - echo +0.0157 [-0.0121, +0.0485] (seed 0) / +0.0169 [-0.0090, +0.0459] (seed 1): NOT separated, direction not met. os - hold-v0 -0.0470 [-0.0895, -0.0073] / -0.0458 [-0.0892, -0.0058]: separated, direction met (but hold-v0 is itself INADMISSIBLE-CRAWL above). os - STOP +0.0590 [+0.0272, +0.1002] / +0.0602 [+0.0295, +0.0977]: separated, direction not met. These are the at-risk-denominator reads the paragraph above said were "still to be formed", for the three controls.
* **Regression controls that must read known values (script `controls_internal`, both seeds):** human-as-plan ratio 1.0 exactly and n_viol 0; a half-speed plan (G x 0.5) reads exactly 0.5 and INADMISSIBLE-CRAWL; a plan that stands still in even-numbered episodes and runs at 2x the human in odd-numbered ones reads unclipped 0.9566 (would pass), clipped 0.4783, `overshoot_masks_crawl` True, INADMISSIBLE-CRAWL; model-free arms bit-identical across the two seeds. The share reproduces the table above: `share_of_at_risk` os 0.0590 / 0.0602 (49 / 50 violations), hold-v0 0.1060, echo 0.0434, STOP 0.0000.
* Not covered: single training seed (H-ESTIM-SEED-1); S6 only (S-ROUTE not scored); lead windows are the B1 block `LEAD` state, not the v9 `lead_valid`; refcv8 must be scored on the same S6 grid and the same arc definition or the comparison is between different experiments.

## 16. refcv8-r101-s0 — refcv7-50,400 warm start + the refcv8 tactical-conditioning seams [NON-PARITY · ONE SEED · TRAINING]

### refcv8-r101-s0 — ▶ TRAINING since 2026-10-15 04:54 Berlin (02:54:15Z), on Thor, launched by the launch gate's PASS token

| | |
|---|---|
| launch | commit `fb47a583763ff98723e059eaaf07faf413c71a80`; launch tree digest `92afd7417388f6aa…` (stack + taniteval); canonical argv `stack/ops/runs.d/refcv8-r101-s0.argv.json`, **210 tokens**, argv sha256 `188aa439258d28e7…` (its header was corrected after launch in `3b04b89`; the argv list is byte-identical); token `/home/nvidia/refcv8_run/gate_fb47a583763f/PASS_fb47a583763f.json` (md5 `07d9a350d1794809825ef504f484c9bd`, minted 2026-10-15T02:52:32Z), **10/10 checks PASS** (G-HYG, G-DVB, G-LIVE, G-CLOCK, G-EVAL, G-CKPT, G-SUITE, G-SUITE-PINNED, G-MAP-OVERFIT, G-BOX-OVERFIT). Kit `fire`: `launch_gate.py verify` MATCH, supervisor launch #1 of 4. The RUNNING trainer's argv, read from `/proc/<pid>/cmdline`, equals the gated argv token for token (MEASURED). |
| arm | refcv7-r101-s0 @ 50,400 (warm start, `--init-from` refcv7's `ckpt.pt`) + the refcv8 seams (SPEC_REFCV8; PLAN_REFCV8 R8-1). The seams: tactical conditioning of generation and selection; 32 allocated candidates, emitted from step 1,000; the v9 label release (the per-frame nav command and its turn distance; **NO route checkpoint**, `--r8-no-rc`, PI Q-A 2026-10-11); the set-speed channel fed the quantised road-type LABEL (`--r8-speed-input label`, PI Q-B 2026-10-11); the pose-sync correction (X10); v9 constraint supervision. |
| recipe (PI 2026-10-14) | `--w-r8-listwise 0.0` (V-R8-noLW CONFIRMED), `--w-tac-v6 1.0`, `--w-map-hires 1.0`, `--w-r8-alloc-l1 1.0`, `--w-r8-sat 0.1`, `--w-r8-subscore 0.5`, `--w-r8-v9-cons 0.05`, `--r8-lat-prior-dropout 0.3`, `--r8-n-alloc 32`. All are gate-checked literals in `PROFILES["refcv8"]["required_values"]`. Recipe file `stack/ops/runs.d/refcv8-r101-s0.l1_recipe.json`. |
| size | **100,598,182** parameters (G-DVB `model_params`, MEASURED) |
| corpus | ⛔ **NON-PARITY**: the 4,572-clip train view (`--v2-cache /home/nvidia/data/refcv8-b1-416x1024-train-4572`), **781,635** windows (trainer startup log, MEASURED). Not comparable to parity-corpus arms. |
| schedule | trainer `stack/scripts/refc_v3_train.py`. Batch 16; **48,852 steps** = one full pass (SPEC_REFCV8 A2); `--opt dd`; lr 1e-4 (trunk × 0.5); re-warm 1,000; seed 0; EMA 0.9998; eval every 500; log every 50. Gradient-share readings at 1,000 / 16,250 / 32,500 / 48,750. B1 guard at step 1,000, read against refcv7-50,400's EMA box3d AP@2 m 0.21211. |
| cost | G-LIVE smoke (MEASURED): **8.94 s/step** mean, median 8.90, over 86 intervals with the reading rows excluded; peak `cuda_max_mem` **31.26 GB** at batch 16. gs-measure 2026-10-14 (MEASURED): 9.164 s/step, and one gradient-share reading costs 775 s. ⇒ ~121–124 h, ETA ≈ 2026-10-20 (ESTIMATED; never extrapolate from the instantaneous step rate). G-CLOCK PASS against the PI-approved cap (≤ 10.5 s/step, refcv7's approval as SPEC_REFCV8 prescribes). |
| binding overfit records (A11 closure, A19 MAIN-only) | Carried from `bind_2f40f900cfa9`, which the kit's bind ran on that launch tree. The two trees differ only outside both harnesses' code closures (`launch_gate.py`, tests, `refcv8_prelaunch.sh`, byte-identical box-audit input copies). G-MAP-OVERFIT and G-BOX-OVERFIT re-verified each closure against THIS launch tree and PASSED. Provenance: `refcv8_run/bind_fb47a583763f/PROVENANCE.txt`. |
| quoting stamp | "NO route checkpoint: `core.decoder.r8_rc_to_cond` takes zero gradient BY CONSTRUCTION under `--r8-no-rc` and is admitted by flag in G-LIVE (the only dead group of the smoke). Its model-side declaration (`refc_v3.BYPASS_DECLARATIONS`) is owed at the next restart." |
| where | Thor run dir `/home/nvidia/refcv8_run/runs/refcv8-r101-s0`. Supervisor `stack/ops/sup_refcv7.sh`; manifest `/home/nvidia/refcv8_run/runs.d/refcv8-r101-s0.env`; code tree `/home/nvidia/refcv8_run/launch_tree` (= `fb47a58`, `COMMIT` file inside); the trainer pid is in `train.pid` (kill by that pid only). |
| gate history | `bc2816862b8c`: 8/10 PASS, 2 FAIL. G-LIVE saw 101 loss calls against 100: the fp32 gradient-share replay is one extra call, and the RC projection is dead by construction. G-EVAL compared the gate's own smoke record with the RAW launch argv. Both were gaps in the gate's rules, not model defects. They were fixed in `fb47a58` with mutation-tested pins. The re-judgement on the real record caught one more trap: the newest smoke `config.json` is G-CKPT's RESUME run (`--steps 102`). Both tokens are banked: `TanitAD Research Lab/Architecture & Inference/Research/2026-10-04-refcv8-tactical-conditioning/launch_gate_2026-10-14/raw/`. |
| status | ▶ **TRAINING**: first rows MEASURED 2026-10-15 05:16 Berlin: steps 50 / 100 logged, loss 42.709 → 37.855, no non-finite value, train.stderr 0 B; **8.84 s/step** over steps 50→100 (`elapsed_s` 482 → 924); peak `cuda_max_mem` 27.24 GB at step 100; warm start loaded refcv7's `ckpt.pt` (md5 `d5f104ee`, source step 50,400): 1,131 keys + 34 new refcv8 keys, optimiser fresh. Supervisor marker `ZZrefcv8-r101-s0-51-48852-0-1ZZ`. |
| predecessor | refcv7-r101-s0 (FINISHED at 50,400) |

## 17. v8F-mini, full corpus: M1 / M2b × 2 seeds [T0 open loop · eval-141 · box 2 · 2026-10-20]

**Source:** `PREREG_V8F_MINI` Amendment 4.
* Verdict: `TanitAD Research Lab/Architecture & Inference/Research/2026-10-17-v8f-mini/raw/full/eval/verdict.json`.
* Report: `…/2026-10-17-v8f-mini/RESULT_FULL.md`.
* Checkpoints: `…/raw/full/MANIFEST.md` (box 2 `D:\tanitad\runs\v8f_mini_full\<run>`, plus a dev-box copy).

| | |
|---|---|
| architecture | v8F-mini: three readers (strategic / tactical / operational) over frozen DINOv3-L pooled tokens (`--grid pool4x10`); the operational head emits a residual over the frozen P10-yaw-4512 prior as a 12-term cosine basis over 60 steps (`stack/tanitad/models/v8f_mini.py`). M2b adds the H-JEPA WM auxiliary (`wm b`, IDM γ 100, `w_wm` 0.1). |
| params (trainable, MEASURED `summary.json`) | M1 **5,206,621** (adapter 275,712; cond 25,088; S 1,321,737; T 1,463,868; O 2,120,216); M2b **7,214,495** (+ WM 2,007,874) |
| corpus | TRAIN = RA-1 full's **4,512** clips (`--exclude 540:600`, holdout sha `f6a1dee0…` withheld), **306,566** windows, train sha256 `37f4f9ee468e0872…`. ⚠️ Box 2's `cache_full`: **NOT the parity corpus** `physicalai-train-e438721ae894`, so not comparable with parity arms |
| schedule | **19,164** steps (`--steps-mult 4`, S 4,791), batch 64, scheduled sampling p_gt 1.0 → 0.2, lr end 3e-5; about 3.9 h (M1) / 4.4 h (M2b) per run on box 2. Selfcheck: declared_vs_built PASS, no dead params |
| eval | eval-141: **2,399** windows, **141** episodes, kin_mode yaw (`D-PI-YAWRATE-1`). Tier **T0** (open loop, the model's own outputs; the eval stamps `T0-open-loop-own-held-outputs`; the verdict's header calls it "T1-class open loop") |

**6 s ADE** (`full_set` mean, m; MEASURED):

| run | 6 s ADE | − P10-yaw-4512 (paired, B = 2,000) |
|---|---|---|
| P10-yaw-4512 | 2.4870 | — |
| M1 s0 | 2.2466 | −0.2404 [−0.4200, −0.0575] |
| M1 s1 | 2.0244 | −0.4626 [−0.5940, −0.3367] |
| M2b s0 | 2.1753 | −0.3117 [−0.4635, −0.1656] |
| M2b s1 | 2.0546 | −0.4324 [−0.5654, −0.2961] |

**Verdicts:**
* **H-MINI-K-1 PASS on M2b** (2F 0.2415). M1 FAILS on its own floor (2F 0.4444).
* **H-MINI-WM-1 FAIL:** M2b − M1 is −0.0713 at s0 and +0.0302 at s1, neither separated.

**Seed floors:** F_M1 **0.2222**, F_M2b **0.1207** m. These are training variance, common to both arms (`H-V8F-SEED-1`).

**The four families:**
* They are in `RESULT_FULL.md`, per run and paired.
* Acceleration MAE is worse than P10 in all four runs (+0.29 to +0.61 m/s²). Heading and cross-track are better in all four.
* Distance keeping is UNAVAILABLE (no lead track in this eval).

### 16.1 refcv8-r101-s0 — ✅ FINISHED at 48,852 (2026-10-20 ~18:20 Berlin) · SHIP-R8 PASS · raw-plan bars E1 FAILED, E3 PASS, NR FAILED  *(addendum to §16; supersedes §16's "TRAINING" status row)*

| | |
|---|---|
| status | **FINISHED** at step 48,852 (one full pass). `ckpt_full_48852.pt` md5 `904e237658bc26e6473a6b891bd43169`; EMA `ckpt_ema_48852.pt` md5 `b4364029b68f29a33eeb4aebbbbd002b` (strict load clean, weights differ from raw; trainer `model_ema.pt` == derived EMA on every tensor). |
| binding read | Tier **T1** self-action open loop on logged eval139 frames (not driving performance); EMA weights; **per-frame nav feed** (`perframe_full`, SHIP-R8 Amendment 3); inference seeds 0 and 1; paired episode-cluster bootstrap B 2000; ceiling-compliant capped windows. Artifacts: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-20-refcv8-perframe-final/raw/ship_r8/SHIP_R8_step48852ema_pf.json`, `pfpkg/raw/compliant_reread/trees/step48852ema_pf.json`. |
| SHIP-R8 (re-timed stage, `RETIME_DEPLOY8`, table `2aacc9ff…`) | **PASS, every clause.** E1 S2 − `ha0_ext_pose` −0.0342 [−0.0474, −0.0216] s0 / −0.0329 [−0.0452, −0.0206] s1; E3 S6 −0.8682 [−1.1959, −0.5380] / −0.8676 [−1.1891, −0.5429]; FZR-NR ADE/LON/LAT PASS; TAC no cell worse (S2 lon separated better); feed parity 4,754/4,754; prior parity 0.0 m. |
| raw-plan bars (no re-timing) | **E1 FAILED** −0.0069 [−0.0246, +0.0112] / −0.0048 [−0.0210, +0.0124]; **E3 PASS** −0.7285 [−1.0809, −0.3758] / −0.7287 [−1.0635, −0.3826]; **NR FAILED** — ADE S6 +0.1725 [+0.0337, +0.3384] / +0.1801 [+0.0523, +0.3258] separated worse vs refcv7-50,400; LON S2 speed MAE and abs along-track at 2 s separated worse at s1; LATERAL PASS. |
| four families | ADE: above. LONGITUDINAL: speed / along-track / accel worse than refcv7 on raw plans, not worse on the re-timed plans; **distance keeping NOT in this read** (X7 LEAD-VIOL owed). LATERAL: heading / curvature / yaw-rate / cross-track not worse; yaw-rate better. TACTICAL: lateral head 0.9415 vs constant 0.9039; longitudinal head 0.6103 vs constant 0.3352 (both separated); trajectory-derived decisions not worse on re-timed plans. STRATEGIC: NOT APPLICABLE, n = 0 (`--no-strategic`). |
| ⚠️ 40k → 48,852 | The same compliant capped raw read at EMA-40k passed every NR row (ADE S6 +0.0049 [−0.1044, +0.1196]) with E3 −0.8961: **the final 8,852 steps made the raw plans worse.** Two separate reads, not a paired test (owed). |
| caveats | ONE training seed; NON-PARITY corpus; per-frame nav token is ego-future derived (optimistic by construction); the re-timing stage was found post-hoc and registered before the 48,852 rolls; bootstrap = "another draw of EPISODES" only. |

### 16.2 refcv8-r101-s0 — X7 distance keeping (LEAD-VIOL, SPEC_REFCV8 §8.7) at 48,852 and 40k  *(addendum to §16.1; fills its "X7 owed" row)*

| | |
|---|---|
| read | S6, 830 at-risk / 1,151 lead windows (grid identical to the refcv7 baseline), per-frame feed, EMA, inference seeds 0 and 1, paired episode-cluster bootstrap B 2000 (63 episodes). Instrument `taniteval/taniteval/lead_metrics.py`; package `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-20-refcv8-perframe-final/raw/x7_lead_viol_48852/`. Tier T1 open loop. |
| 48,852 | `share_of_at_risk` 0.0446 (37) s0 / 0.0398 (33) s1 vs refcv7 0.0590 / 0.0602; paired −0.0145 [−0.0341, +0.0024] s0 (not separated), −0.0205 [−0.0363, −0.0083] s1 → **bar NOT MET**; progress 0.943 ≥ 0.90; mean min headway +0.30 / +0.37 m vs refcv7 (separated). |
| 40k | paired −0.0169 [−0.0348, −0.0024] s0, −0.0169 [−0.0334, −0.0044] s1 → **bar MET**. 48,852 − 40k not distinguishable. |
| caveats | Small event counts; inference-draw movement of the 48,852 delta (0.0060) exceeds the 48,852 − 40k gap; one training seed. |

### 16.3 refcv8-r101-s0 — NavSim navtrain checkpoint choice (D-R8-CKPT-RULE) · EMA-48,852 stays · shipped stage BELOW its own prior on NavSim  *(addendum to §16.1)*

| | |
|---|---|
| read | NavSim v1 open-loop PDMS (T1-family, NOT closed loop), split **navtrain**, fixed sample 2,089 tokens / 30 logs (sorted-token sha256 `9dd68698…`; every log Las Vegas; a corpus refcv8 never trained on), Thor CUDA rolls + Thor CPU scorer. Rule D-R8-CKPT-RULE + Amendment 1 (GOALS_AND_CLAIMS). Package `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-20-refcv8-navsim-ckpt-select/run_navtrain_2026-10-21/` (1b9f9cd). |
| choice | **DEFAULT_EMA_48852.** R8_RT PDMS ×100: EMA-40k 64.09 / 63.80, EMA-48,852 63.40 / 62.73 (seeds 0 / 1). Paired 40k − 48,852 (log-cluster bootstrap, B 2000): +0.6915 [−0.22, +1.69] / +1.0671 [−0.17, +2.27]; floor 0.3755 → neither clause holds. Controls read known values. |
| beside (never deciding) | STOP 67.57 [65.56, 69.28]; CV 15.80; PRIOR_ha0p (refcv8's own causal prior) **73.84** [70.06, 77.77]. |
| ⚠️ POST-HOC | R8_RT − PRIOR_ha0p **−10.44 [−16.63, −4.80]** (NC −10.5, TTC −11.0, EP −8.9); RETIME neutral (R8_RT − R8_LEGAL +0.005). The loss sits on straight-command tokens (n 1,444: −19.64 [−25.4, −14.9]); right turns gain (n 162: +32.5 [+22.9, +40.7]). Diagnosis `…/prior_gap_diag/PRIOR_GAP_DIAG.md` (0c5b5db). Two fallback gates found here are PRE-REGISTERED for a held-out navtest test (R8-GATE-NAVTEST, 0c5b5db, before any refcv8 navtest score). |
| caveats | One city; one training seed; PDMS only (the four families are not in this read); the post-hoc cells are outcome-selected. |

### 16.4 refcv8-r101-s0 -- NavSim navtest (A-R8-NS1, the one registered read of EMA-48,852): N1 FAILED, N4 FAILED  *(addendum to §16.3)*

| | |
|---|---|
| read | NavSim v1.1 open-loop PDMS (T1-family), navtest 12,146 tokens / 136 logs, zero-shot (trained on PhysicalAI only), Thor CUDA rolls + Thor CPU scorer, paired log-cluster bootstrap B 2000 (log_name AND nuplan_drive). Package `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-21-refcv8-navtest-read/result/`. NOT leaderboard-submitted. |
| bar arm R8_LEGAL | **57.84** [55.79, 59.86] (s1 57.92): NC 85.31 · DAC 76.84 · TTC 77.15 · EP 52.07 · C 99.52. |
| bars | **N1 FAILED** -3.98 [-6.37, -1.65] vs STOP 61.82. **N4 FAILED** -12.36 [-13.90, -10.87] vs refcv7-50,400 LEGAL 70.20. N2 / N3 pending. |
| beside | PRIOR_ha0p 58.66 (= refcv7's prior, token for token); R8_LEGAL - PRIOR -0.82 [-3.46, +1.82] (refcv7: +11.54). R8_RT 56.67; R8_PRIV 59.23. Straight cell 56.90 vs refcv7 72.23; turn cell 59.70 vs 66.20. |
| gates (diagnostic, pre-registered) | G_CMD 62.33 (+3.67 over PRIOR, WORKS); G_ARC 65.52 (+6.86, WORKS); G_CMDCAP pending. |
| caveats | One training seed; the EP-clause stratum control is defective (model-dependent hook), no bar uses it. |

### 16.5 refcv8-r101-s0 -- NavSim navhard (N2) and warmup (N3): both FAILED; all four NavSim bars FAILED  *(addendum to §16.4; fills its "N2 / N3 pending" row)*

| | |
|---|---|
| read | NavSim v2 open-loop two-stage EPDMS (navhard, 5,912 rows per arm, 6 shards) and S2-EPDMS-u (warmup), zero-shot, EMA-48,852, Thor CPU scorer; floors are dev-box banks (mixed backend, stated). Package `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-21-refcv8-navtest-read/nhwu/` (`summaries/`, `bars/NAVSIM_BARS_step48852_ema.json`). |
| N2 | **FAILED.** R8_LEGAL 17.62 / 18.43 (s0 / s1) vs STOP 29.85, CV 11.48, ECHO 14.29, PRIOR_ha0p 13.00; paired vs STOP −12.23 [−15.49, −8.91] s0, −11.43 [−14.64, −8.28] s1 (log_name AND nuplan_drive separated). |
| N3 | **FAILED.** R8_LEGAL 48.73 / 47.00 vs STOP 52.12, CV 39.71, ECHO 42.87; margin −3.40, seed floor 1.73; R8_BLIND 1.55 (fails as it must). No interval (7 logs < 8). |
| bars | **N1, N2, N3, N4 all FAILED** for EMA-48,852. bars8 controls all OK (EP-clause stratum now the PDM reference proposal, 44eec8f: 1,296 navtest tokens). |
| caveats | One training seed; mixed backend; ×100 units. |

### 16.6 refcv8-r101-s0 -- weight-space blend with its refcv7 initialisation (R8-WISEFT) recovers NavSim on navtrain; navtest read running  *(addendum to §16.5)*

| | |
|---|---|
| arm | theta_lam = (1−lam)·refcv7-r101-s0 ckpt.pt (step 50,400, md5 `d5f104ee…`, refcv8's exact `init_from`) + lam·refcv8 EMA-48,852 on the 1,027 shared float keys (100.6 M params); refcv8's 34 new tensors (129,195 params) kept. No training. Builder `…/2026-10-21-refcv8-wiseft/code/build_wiseft.py` (lam=1 → EMA-48,852 and lam=0 → refcv7 shared keys bit-exact). theta_0.5 md5 `d72f7f57…`. |
| navtrain (stage 1, registered e8911b1) | PDMS ×100, 2,089 tokens / 30 logs, s0 / s1: lam 0 71.02 / 71.36 · 0.25 74.12 / 73.19 · **0.5 76.33 / 76.44** · 0.75 71.12 / 71.03 · 1 63.39 / 63.02 (PRIOR 73.84). theta_0.5 − EMA-48,852 +12.94 [+10.54, +15.66] / +13.42; floor 0.47 → **lambda* = 0.5**. |
| snapshots (diagnostic) | EMA-5k 74.61 · 15k 71.12 · 30k 63.73 · 40k 64.49 · 48,852 63.39 (s0): NavSim transfer is lost between 15k and 30k, on straight commands. |
| status | navtest stage 2 (ONE read, registered) running on Thor from 15:03; PhysicalAI per-frame battery of theta_0.5 running on the dev box (R8-WISEFT-PAI, 44eec8f). theta_0.5 is a CANDIDATE arm, not a deliverable. |
| caveats | navtrain = Las Vegas only; one training seed; PDMS only on NavSim; lam 0 is not refcv7. |
### 16.7 refcv8-r101-s0 -- the four metric families on NavSim, and the arc gate stacked on the WiSE blend (R8-WISEFT-GATE stage A)  *(addendum to §16.6)*

| | |
|---|---|
| families read | Paired B − A per component on identical tokens, NavSim v1 open loop, dt 0.5 s; components = four_families geometry via `refav1_arm._components` + pair-masked yaw rate + curvature MAE; paired log-cluster bootstrap B 2000. Controls on all 17 reads: self-pair 0, human-as-prediction 0 / 1 (literal), same GT. Package `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-21-refcv8-wiseft/families/` (01a71dc). |
| navtest, EMA-48,852 − PRIOR_ha0p (12,146 / 136 logs) | worse on **every** family: ADE +0.847*, speed MAE +0.593*, along +0.845*, cross +0.218*, heading +1.146°*, masked yaw rate +0.0126*, curvature +0.0103*, TAC lateral agreement −9.6 pp*, TAC longitudinal −11.5 pp*. Inference-seed floor (s1 − s0) ≤ 0.005 on every masked component. |
| navtrain, theta_0.5 − EMA-48,852 (2,089 / 30, s0 / s1) | better on every family at both seeds: ADE −0.712* / −0.720*, speed −0.407* / −0.416*, cross −0.233* / −0.221*, heading −2.14* / −2.07°*, masked yaw −0.029* / −0.027*, curvature −0.011* / −0.010*, TAC lat +15.1* / +15.4 pp*, TAC lon +7.1* / +7.8 pp*. |
| navtrain, theta_0.5 − PRIOR | LATERAL better (heading −0.50°*, cross −0.043*, masked yaw −0.005*, curvature +0.0009 ns); LONGITUDINAL worse (speed +0.096*, along +0.132*, TAC lon −7.1 pp*); ADE +0.090*. The best blend's remaining deficit is longitudinal. |
| snapshots, families | EMA-5k beats 48,852 on every family (ADE −0.770*); by 15k the ADE gain is −0.283* and TAC lat is no longer separated; 30k / 40k ≈ 48,852 on ADE. Most GEOMETRY is lost between 5k and 15k; most PDMS between 15k and 30k (§16.6). |
| ⛔ instrument note | the UNMASKED per-step yaw-rate component is inadmissible on NavSim: it averages crawl-step heading noise (mean 0.48 vs 0.083 rad/s masked), reads separated at the seed floor, and inverts the 15k reading. Read the pair-masked column only. |
| gate stacked on theta_0.5 (R8-WISEFT-GATE, registered f0ae643; stage A bce05d3) | GW_ARC = PRIOR where the 4 s arc-length log-ratio of theta_0.5's plan to the prior exceeds 0.1368 (R8-GATE-NAVTEST's fixed constant), else theta_0.5 R8_LEGAL. navtrain PDMS **80.77 / 80.11** (theta_0.5 76.33 / 76.44, PRIOR 73.84, EMA-48,852 63.39); GW_ARC − theta_0.5 **+4.43 [+1.86, +7.13]** / **+3.67 [+1.34, +6.34]**, floor 0.76 ⇒ admissible, X* = G_ARC; prior fallback on ~40 % of tokens. GW_CMD not admissible (+2.35 [−0.16, +5.08]). Stage B = one navtest read on R8-WISEFT stage 2's rows, armed. |
| caveats | Diagnostic composites, never bars. NavSim v1 open loop; one training seed; navtrain = Las Vegas only; distance-keeping and STRATEGIC UNAVAILABLE on the NavSim bridge (no lead track; NavSim scores no strategic decision). |
### 16.8 refcv8-r101-s0 -- the WiSE blend theta_0.5 on held-out navtest: R8-WISEFT stage 2 WORKS, 72.78 / 72.90, above refcv7  *(addendum to §16.6 / §16.7)*

| | |
|---|---|
| read | NavSim v1.1 open-loop PDMS, navtest 12,146 tokens / 136 logs, R8_LEGAL seeds 0 / 1, Thor CUDA roll + Thor CPU scorer (12 shard jobs, 0 failed), paired log-cluster bootstrap B 2000 (log_name AND nuplan_drive). The ONE navtest read of lambda* = 0.5 (registered e8911b1). Package `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-21-refcv8-wiseft/result/stage2_navtest/`. |
| arm | theta_0.5 = 0.5·refcv7-r101-s0 (50,400, md5 `d5f104ee…`) + 0.5·refcv8 EMA-48,852 on the 1,027 shared float keys; refcv8's 34 new tensors kept (`ckpt_wiseft_l0p50.pt`, md5 `d72f7f57…`). No training. |
| PDMS ×100 | **72.78 / 72.90** (NC 92.30 · DAC 88.28 · TTC 84.00 · EP 67.85 · C 99.99, s0). EMA-48,852 57.84 / 57.92; refcv7-50,400 LEGAL 70.20; STOP 61.82; PRIOR 58.66. |
| paired | − EMA-48,852 **+14.93 [+13.60, +16.47]** / **+14.98 [+13.62, +16.55]** (verdict **WORKS**); − refcv7 **+2.57 [+1.58, +3.55]**; − STOP **+10.96 [+9.10, +12.77]**; − PRIOR **+14.11 [+11.97, +16.18]** -- all separated at log_name AND nuplan_drive. |
| families (beside) | vs EMA-48,852: ADE −1.03 m*, heading −3.2°*, TAC lat +17 pp*, TAC lon +11 pp* (both seeds); vs PRIOR: ADE −0.18*, heading −2.13°*, cross −0.20*, longitudinal tied. |
| PhysicalAI (beside) | open-loop S6 geometry vs EMA-48,852: ADE +0.06 / +0.04 (ns), heading +0.18°* (s0 only), accel MAE −0.02* (R8-WISEFT-GATE-PAI's beside rows). The registered SHIP-R8 read on theta_0.5 (R8-WISEFT-PAI) is running. |
| status | **CANDIDATE.** Replaces EMA-48,852 only if SHIP-R8 PASSES on it (R8-WISEFT-PAI) and the PI accepts; its own N2 (navhard) / N3 (warmup) reads are not rolled. |
| levers tried on top (all registered, all banked) | arc gate: navtrain 80.77 (+4.43 over theta_0.5) but WORSE on PhysicalAI (lateral + tactical, 5307456) ⇒ NavSim-only; path-preserving gate: WORSE on PhysicalAI tactical agreement (55dbb22) ⇒ no navtest read. |
| caveats | One training seed; NavSim open loop; zero-shot (no NavSim training); mixed backend for the refcv7 row. |
### 16.9 refcv8-r101-s0 -- theta_0.5 on PhysicalAI: SHIP-R8 FAIL on E1 only (2 s ADE ties the prior); the arc gate fails on navtest  *(addendum to §16.8)*

| | |
|---|---|
| SHIP-R8 (R8-WISEFT-PAI, 44eec8f) | **FAIL**, clause (2) only. E1 S2 ADE RETIME_DEPLOY8 − ha0_ext_pose **+0.0014 [−0.0095, +0.0120]** / +0.0012 (EMA-48,852: −0.0342* / −0.0329*). Clauses 1, 1b, 3 (E3 −0.846* / −0.848*), 4, 5, 7 PASS; 6 N/A. Package `…/2026-10-21-refcv8-wiseft/pai/ship_lane_stepwise050/`. |
| paired theta_0.5 − EMA-48,852 (PhysicalAI, compliant capped) | S2 ADE +0.043* / +0.042*, S2 speed MAE +0.036* / +0.037*, S2 final along-track +0.083* / +0.085*; S6 ADE −0.009 (ns); curvature / yaw rate ns. The cost is short-horizon longitudinal. `…/pai/paired_48852_wise050/`. |
| status | theta_0.5 is a **NavSim-only arm** (navtest 72.78 / 72.90, above refcv7) by R8-WISEFT-PAI's committed rule; the shipped refcv8 deliverable remains EMA-48,852 (SHIP-R8 PASS, §16.1). Deliverable choice is the PI's. |
| gate stacked on theta_0.5 | navtest Stage B **FAILED**: GW_ARC 70.58 / 70.68, − theta_0.5 −2.19 / −2.22. PhysicalAI: arc gate WORSE (lateral + tactical), path-preserving gate WORSE (tactical). Closed. |
| next | R8-WISEFT-MOD (7ec285d): which module group carries the NavSim loss; a single-group blend is the registered next PhysicalAI candidate. |
| caveats | One training seed; open loop on both benchmarks. Battery per-clip files (analysis_*, windows_*) stay on the dev box (they carry PhysicalAI clip-id prefixes). |
### 16.10 refcv8-r101-s0 -- the NavSim loss lives in the PLANNING stack (R8-WISEFT-MOD: LOCUS = PLAN); the single-group blend goes to PhysicalAI  *(addendum to §16.9)*

| | |
|---|---|
| R8-WISEFT-MOD (7ec285d), navtrain sample, R8_LEGAL s0 / s1 | **LOCUS = PLAN.** theta_PLAN (λ 0.5 on 290 planning keys, 24.6 M) **73.93 / 73.86**, − EMA-48,852 +10.54* / +10.84* (log level), share of theta_0.5's gain 0.814 / 0.808. theta_PERC (λ 0.5 on 737 perception keys, 76.0 M) 64.54 / 64.66, − EMA +1.15 / +1.64 (ns), share 0.089 / 0.122. Additivity −1.26 (s0). Controls PASS. `…/2026-10-21-refcv8-wiseft/mod/result/`. |
| reading | refcv8's training moved its **planning stack** (core.decoder, tac_decoder_v6, tactical trunk and heads) away from NavSim transfer; its perception stack is not where the loss is. The module refcv9 must protect is named. |
| next (running) | theta_PLAN (md5 47c7fdac…) per-frame PhysicalAI battery under R8-WISEFT-PAI's rule unchanged, locked 16:59; then theta_0.75 (R8-WISEFT-L075-PAI, bda74c7). Family selection (bda74c7): highest navtrain PDMS among arms that PASS SHIP-R8. No navtest read without the PI. |
| caveats | Post-hoc grouping; one training seed; open loop; PDMS only on NavSim for these arms. |
### 16.11 refcv8-r101-s0 -- the NavSim loss is a DECODER drift (R8-WISEFT-MOD2: SUB-LOCUS = DEC); stage note for §16.8  *(addendum to §16.10)*

| | |
|---|---|
| R8-WISEFT-MOD2 (fc67bf6), navtrain sample, R8_LEGAL s0 / s1 | **SUB-LOCUS = DEC.** theta_DEC (λ 0.5 on core.decoder only, 168 keys, 15.26 M) **76.36 / 75.68**, − EMA-48,852 +12.97* / +12.66* (log level), − theta_PLAN +2.43*, − theta_0.5 +0.03 (tie). theta_TAC (other 122 PLAN keys) 59.81 / 58.46, − EMA **−3.58* / −4.57*** (worse). theta_PLAN75 (λ 0.75 on PLAN) 69.12 / 69.07, − EMA +5.73* / +6.04*. Controls PASS. `…/2026-10-21-refcv8-wiseft/mod2/result/`. |
| reading | refcv8's training moved its decoder only 3.7 % (relative L2) and that drift carries the whole NavSim loss; its tactical-stack changes (26–83 % drift) are not the cause — reverting them alone costs NavSim. refcv9: protect the decoder. |
| PhysicalAI (running) | candidates by navtrain PDMS: DEC 76.02 > PLAN 73.90 > theta_0.75 71.08 > PLAN75 69.09; family selection = highest among arms that PASS SHIP-R8. theta_PLAN battery running (locked 16:59), DEC next; theta_0.75 / PLAN75 only if no higher arm passes. |
| stage note for §16.8 (R60) | "EMA-48,852 57.84 / 57.92" in §16.8 is the RAW plan (R8_LEGAL), the like-for-like comparator for theta_0.5 (also R8_LEGAL). The shipped re-timed stage (R8_RT) reads **56.67 / 56.86** on navtest. Every §16.8 delta is vs R8_LEGAL and stands. |
| caveats | Post-hoc split; one training seed; open loop; PDMS only for the MOD2 arms. |
### 16.12 refcv8-r101-s0 -- decoder-only blend λ sweep (R8-WISEFT-DECLAM) and the PhysicalAI candidate order  *(addendum to §16.11)*

| | |
|---|---|
| R8-WISEFT-DECLAM (bf9865d), navtrain sample, R8_LEGAL s0 / s1 | decoder-only λ 0.625 **75.24 / 74.52** (share of theta_DEC's gain 0.91), λ 0.75 **71.61 / 71.25** (0.64), λ 0.875 **66.64 / 66.93** (0.28); all admissible vs EMA-48,852 (+11.9* / +8.2* / +3.3*, s0). `…/2026-10-21-refcv8-wiseft/declam/result/`. |
| PhysicalAI candidate order (family selection = highest navtrain among SHIP-R8 passes) | DEC 76.02 > DEC625 74.88 > PLAN 73.90 > DEC75 71.43 > theta_0.75 71.08 > PLAN75 69.09 > DEC875 66.79. theta_PLAN battery running, theta_DEC next (queue2); the rest by `queue_wise_cands3.sh`, each only if no higher arm passed. |
| caveats | Lambdas post-hoc; one training seed; open loop; PDMS only. |
### 16.13 Corrections owed to §15.2 and §16 (found 2026-10-21 by the R8-WHYPOOR evidence pass; append-only, nothing above edited)

| | |
|---|---|
| §15.2 perception rows | The box 0.248 / 0.131 (NMS 0.349) and lane 0.164 / edge 0.042 figures labelled "trainer-val" are **EVAL-DIAG** (1,061 / 1,112 eval windows, oracle-fit thresholds; WP-D `raw/box_probe0.json`). refcv7's true trainer-val values are box AP 0.2287 and lane 0.062 / edge 0.0. The eval-grade read is `…/2026-09-28-refcv7-standard-tests/battery/raw/step50400_a6text/perc_score.json`: pooled AP@2m **0.2491**, recall at the 0.5 gate 0.008. |
| §16 B1 guard | The B1 guard reference 0.21211 is the minimum of refcv7's **RAW** in-run AP over 40-50.4k (SPEC_REFCV8_DRAFT §10.1). refcv7 had no EMA, so "EMA" in §16 is wrong. At step 1,000 the guard compared refcv8's EMA (about 82 % warm-start weights, 0.9998^1000) at 0.23024 against that reference and said "keep", while the raw head read 0.160. **The guard was blind to that regression.** |
| refcv8 perception status | **No eval-grade read exists for refcv8.** `perc_pass_r8.py` has run only as a 4-window CPU smoke. The eval-grade pass on EMA-48,852 was started 2026-10-21 ~19:20 Berlin (Thor, after the fan-ceiling job). |
| wiring | The planner never reads the box3d slots (`refc_v3_train.py:6418-6420`, `refc.py:5211` at fb47a58). It reads the agent head and the pooled BEV. GOALS_AND_CLAIMS R8-PERC-WIRING-1. |
### 16.14 refcv8-r101-s0 -- the planning-stack-only blend theta_PLAN FAILS SHIP-R8 *(addendum to §16.10-16.12)*

| | |
|---|---|
| SHIP-R8 (AMENDMENT 3, table 2aacc9ff), per-frame feed, seeds 0 / 1 | **FAIL**: clauses (2) E1, (4) NR, (5) TAC fail; 1, 1b, 3 and 7 pass. E1 S2 RETIME vs `ha0_ext_pose` **+0.0563 [+0.0416, +0.0703] / +0.0574 [+0.0425, +0.0717]** (worse). E3 S6 -0.611 / -0.600 (pass). `…/2026-10-21-refcv8-wiseft/pai/ship_lane_stepwplan050/ship_r8/SHIP_R8_stepwplan050_pf.json`. |
| paired vs EMA-48,852 (compliant, capped) | S2 ADE **0.4251 vs 0.2790, +0.1461 [+0.1217, +0.1699]** / +0.1461; S2 speed MAE +0.137; S2 along-track at 2 s +0.272; S6 ADE +0.301 [+0.128, +0.463]. Lateral (heading, curvature, yaw rate) not separated. Controls C1-C5 PASS. `…/pai/paired_48852_wplan050/`. |
| SHIP-R8 across the family so far | EMA-48,852 + RETIME **PASS** (E1 -0.0343); theta_0.5 FAIL on E1 only (+0.0013, tie); theta_PLAN FAIL on E1, NR and TAC (+0.0563). |
| reading | Mixing refcv7's planning stack with refcv8's perception breaks the speed profile on PhysicalAI while NavSim navtrain prefers it (73.9 vs 63.4). Partial blends are not coherent models, so each needs its own PhysicalAI read; NavSim navtrain does not predict SHIP-R8. |
| caveats | One training seed; open loop; post-hoc arms ordered by the registered family rule (bda74c7 / fc67bf6 / bf9865d). |
### 16.15 refcv8-r101-s0 -- EMA-48,852 + the clean-split H2cn progress stage PASSES SHIP-R8 (AMENDMENT 4) *(addendum to §16.1 / §16.14)*

| | |
|---|---|
| what | refcv8 EMA-48,852 (unchanged) with its RETIME stage replaced by the H2cn progress stage: per-surface progress heads fitted on the 300-clip FRESH split (`H-R9-L1C-H2CN-1`), frozen as `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/H2CN_STAGE_FROZEN.pt` (sha256 `f293b7bd…6f32`) and registered 2026-10-26 04:24:43 CET before any eval-window output (`REG-R8-H2CN-STAGE-1`). PI decision D-R8-STAGE-H2CN (a). |
| SHIP-R8 (AMENDMENT 4; per-frame feed; seeds 0 / 1) | **PASS** -- clauses (1) (1b) (2) (3) (4) (5) (7) PASS, (6) N/A. MEASURED `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/out/ship_r8/SHIP_R8_H2CN_DEPLOY8.json`. Tier T1 self-action open loop on logged eval139 frames; paired episode-cluster bootstrap B 2000 over episodes; compliant S2 4,159 / S6 3,251 windows, 138 episodes. |
| E1 / E3 vs `ha0_ext_pose` | E1 S2 **-0.0471 [-0.0585, -0.0363] / -0.0464** (RETIME -0.0342 / -0.0329); E3 S6 **-1.1975 [-1.4942, -0.9168] / -1.1909** (RETIME -0.8682 / -0.8676). |
| vs refcv7-50,400 (S6) | ADE -0.2964 [-0.4396, -0.1606] / -0.2820; along-track final -0.818 / -0.799; speed MAE -0.113 / -0.113 -- all separated better (RETIME's S6 ADE vs refcv7 was +0.033 / +0.041, not separated). TAC lon S2 +0.032 / +0.026, S6 +0.041 / +0.042 separated better; lat not separated. |
| compliance row (beside, no clause) | ⚠️ the stage plans above refcv8's FED speed ceiling on S2 **0.0163** / S6 **0.0169** of compliant windows vs RETIME 0.0055-0.0060 / 0.0049-0.0055 (os 0). ~3x RETIME. Goes to the PI with the ship. |
| status | **Shipping stage for refcv8 per AMENDMENT 4's committed next step** (PhysicalAI). NavSim only with a separate PI go. The factored-decode read (AMENDMENT 5) is gated on the SSGUARD seed-1 replicate; its identity / control arms already pass. |
| caveats | One training seed; open loop; the fresh split is 300 clips (rig A 80 / B 220). |

### 16.16 refcv8-r101-s0 -- the FACTORED decode (native path x self-sharpened progress) PASSES SHIP-R8 (AMENDMENT 5) *(addendum to §16.15)*

| | |
|---|---|
| what | refcv8 EMA-48,852 unchanged; per window the native os-only plan's PATH re-sampled at the per-instant arc length of the SELFSHARP (own lon argmax forced) plan, then the registered RETIME stage. Gated on the SSGUARD seed-1 replicate (REPLICATED, 160f583); PI pre-authorisation D-R8-FACTORED-DECODE. |
| SHIP-R8 (AMENDMENT 5; per-frame feed; seeds 0 / 1) | **PASS** -- (1) (1b) (2) (3) (4) (5) (7) PASS, (6) N/A. MEASURED `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/out/ship_r8/SHIP_R8_FACTORED_DEPLOY8.json`; T1 open loop on logged eval139 frames; paired episode-cluster bootstrap B 2000 over episodes. |
| E1 / E3 vs `ha0_ext_pose` | E1 **-0.0331 [-0.0453, -0.0214] / -0.0309**; E3 **-0.9883 [-1.2959, -0.6863] / -0.9816**. Same os-only draw, refcv8 itself (OSONLY_DEPLOY8): E1 -0.0337 / -0.0329, E3 -0.8793 / -0.8676. |
| vs refcv7-50,400 | FZR-NR ADE / LON / LAT PASS, FZR-LAT holds; TAC lon S2 +0.0257 / +0.0197 separated better, S6 +0.019 n.s.; lat n.s. |
| compliance row (beside) | strict exceed 0.004-0.007 (RETIME's level; the model plan 0). |
| relation to §16.15 | The two stages both re-time progress and are NOT stacked: H2cn (battery draw) cuts false decels 0.137 -> 0.060 (separated) but misses more decels (0.47 -> 0.53, n.s.); the factored decode catches decels (MD -0.08 separated) with FD n.s. (descriptive `refcv9_l2c/result/H2CN_FDMD_DIAG.txt`). Sealed next: Amendment 4b (H2cn ceiling-capped) and 4c (H2cn-L, progress head given the lon decision). |
| status | Deliverable CANDIDATE; ships only after the in-model implementation (two planner passes on one trunk forward) reproduces these plans bit-for-bit. The shipped-stage choice is the PI's. |
| caveats | One training seed; open loop; run from a frozen copy of the landed sub-read code (`ship_r8_sub_fx/`, directory constant re-pointed only) because the 4b build edits the live copy. |

### 16.17 refcv8-r101-s0 -- H2cn clamped to the FED speed ceiling (H2CN_CAP8) PASSES SHIP-R8 (AMENDMENT 4b) *(addendum to §16.15)*

| | |
|---|---|
| what | §16.15's H2cn stage with its progress clamped so each waypoint interval's arc speed <= refcv8's FED ceiling x (1 - 1e-6); amendment sealed 339363f5 before any number. |
| SHIP-R8 (per-frame feed; seeds 0 / 1) | **PASS** -- (1) (1b) (2) (3) (4) (5) (7) PASS, (6) N/A. MEASURED `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/out_4b/ship_r8/SHIP_R8_H2CN_CAP8.json`. E1 **-0.0473 [-0.0587, -0.0364] / -0.0466**; E3 **-1.2038 [-1.5012, -0.9225] / -1.1972** (DEPLOY8 -1.1975 / -1.1909). |
| compliance | **0 strict exceedances** on all 16 cells (2 surfaces x 2 seeds x panel/full plan x all/compliant); DEPLOY8 0.0163 / 0.0169, RETIME 0.0049-0.0060 on the compliant full plan. Clamp touches 1.7 % of compliant windows. |
| controls | K-CAP-ID / K-CAP-COMPLY / K-CAP-MONO PASS; all Amendment 4 controls PASS; DEPLOY8 reproduced bit-for-bit from the same forward (0 mismatches); mutation lim x 1.05 RED; analytic self-test 7/7. |
| status | Recommended shipped stage for capped refcv8 (Master Mind); the choice between DEPLOY8 and CAP8 is the PI's. NavSim only with a separate go. |

### 16.18 refcv8-r101-s0 -- H2cn-L (H2cn + the lon head's softmax as input): SHIP-R8 PASS, bars VOID, L2 FAIL (AMENDMENT 4c) *(addendum to §16.15)*

| | |
|---|---|
| what | §16.15's H2cn recipe with the 6-class lon softmax (`nav_true.tacv6_lon_logits`) as 6 extra inputs; fresh-split fit (S2 wd 0.01 / 17 epochs, S6 wd 1e-4 / 33 epochs); stage 46a6b11a registered 06:08:07 before any eval output; amendment sealed d3a9347b. |
| SHIP-R8 (per-frame feed; seeds 0 / 1) | **PASS** (L3) -- E1 **-0.0504 [-0.0620, -0.0392] / -0.0496**; E3 **-1.1994 [-1.4940, -0.9164] / -1.1935**. MEASURED `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/out_4c/ship_r8/SHIP_R8_H2CNL_DEPLOY8.json`. |
| bars vs H2CN_DEPLOY8 (S6 compliant) | **VOID** (K-MUT-L1: the scrambled-logits refit also passes L1). Mechanical: MD -0.0908 [-0.1362, -0.0505] (0.443 vs 0.534), FD **+0.0436 [+0.0240, +0.0652]** (0.104 vs 0.060) -- L2 FAIL at both seeds. `out_4c/BARS_4C.json`. |
| compliance | strict fed-ceiling exceedance on S6 compliant windows 29/3251 (H2CN 55, RETIME 16, CAP8 0) at s0. |
| status | Not a shipping candidate; H2CN_DEPLOY8 / H2CN_CAP8 stand (§16.15 / §16.17). |

### 16.19 refcv8-r101-s0 -- the H2cn stage at FIT seeds 1 and 2: SHIP-R8 PASS REPLICATED (AMENDMENT 4d) *(addendum to §16.15)*

| | |
|---|---|
| what | §16.15's H2cn recipe re-fit at fit seeds 1 / 2 (the seed sets the CV folds and the MLP init); CV re-selected per seed (S6 wd 0.01 / 25 ep at FS1, 0.1 / 21 at FS2); stages 21780cf8 / b1fb318c registered before any eval output; amendment sealed 624d5d3b. |
| SHIP-R8 (per-frame feed; inference seeds 0 / 1) | **PASS at both fit seeds** (every clause; (6) N/A). E1 FS1 -0.0470 / -0.0463, FS2 -0.0471 / -0.0463; E3 FS1 -1.1190 / -1.1129, FS2 -1.1303 / -1.1247 (seed 0: -1.1975 / -1.1909). MEASURED `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/fitseed_4d/out_4d/READ_4D.json`. |
| fit-seed floor (vs seed 0, same draw) | S6 ADE +0.0785 [+0.0205, +0.1565] (FS1), +0.0671 [+0.0073, +0.1451] (FS2), separated -- seed 0 is the best of three; S2 ADE, FD, MD n.s. |
| vs RETIME_DEPLOY8 | FD separated below in all 6 cells; MD separated WORSE at FS1 (+0.0751), n.s. at FS0 / FS2. |
| status | A4's PASS replicates across stage fits; quote §16.15's E3 with this floor beside it. |

### 16.20 refcv8-r101-s0 -- HSGATE8, a per-window gate between the H2cn and the self-sharpened progress: FAIL (G2), MD gain attributed *(addendum to §16.15 / §16.17)*

| | |
|---|---|
| what | logistic gate (15 inference-available features, lambda 0.1 by CV) emitting FACTORED_DEPLOY8's positions where it fires, H2CN_DEPLOY8's elsewhere; fitted on the L1C FRESH split (7,147 S6 rows, out-of-fold H2cn); frozen 198ef658 and registered 07:44:29 before any eval output; prereg PREREG_HSGATE 2331e1f3. |
| bars (T1 open loop, eval139 S6 compliant, paired vs H2CN_DEPLOY8; inference seeds 0 / 1) | MD -0.0501 [-0.0845, -0.0224] / -0.0454 [-0.0767, -0.0186] separated below (G1 PASS); FD +0.0135 [+0.0047, +0.0243] / +0.0124 [+0.0037, +0.0234] separated above (**G2 FAIL**); G4 vs a rate-matched blind mix: MD -0.0375 / -0.0328 separated, FD n.s. (PASS: selection, not rate); G3 SHIP-R8 OVERALL PASS. MEASURED `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv9-hsgate/result/HSGATE_VERDICT.json`. |
| beside | F-rate 0.0877 / 0.0883 (S6 compliant); E1 -0.0444 / -0.0439, E3 -1.1932 / -1.1924 (vs ha0_ext_pose); S6 compliance exceedance 0.0169 (= H2CN_DEPLOY8; RETIME 0.0049, FACTORED 0.0040). |
| status | NOT a shipped-stage candidate. Successor arm MDFIX8 sealed (PREREG_HSGATE_MDFIX 545ff217): relabelled gate, FD-capped threshold, power rule, G1 at 97.5 % for the second look. |

### 16.21 refcv8-r101-s0 -- MDFIX8, the HSGATE gate relabelled to 'fixes a missed decel': FAIL (G1, G4) -- the post-hoc progress line ends *(addendum to §16.20)*

| | |
|---|---|
| what | §16.20's gate with label `GT-decel AND class(P_F)==decel AND class(P_H-OOF)!=decel`, lambda 0.1 fixed, FD-capped threshold (c 0.002 by a pre-stated power rule); frozen ef760a45, registered 08:23:06 before any eval output; prereg PREREG_HSGATE_MDFIX 545ff217 (second eval look, disclosed; G1 at 97.5 %). |
| bars (T1 open loop, eval139 S6 compliant, paired vs H2CN_DEPLOY8; inference seeds 0 / 1) | MD -0.0078 [-0.0191, +0.0000] / -0.0125 [-0.0283, -0.0016] at 97.5 % (**G1 FAIL** at s0); FD +0.0016 / +0.0011 n.s. (G2 PASS); G4 FAIL (MD vs rate-matched mix n.s. at s0); G3 SHIP-R8 OVERALL PASS. MEASURED `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv9-hsgate/result/MDFIX_VERDICT.json`. |
| beside | eval F-rate 0.68 % / 0.89 % (FIT 1.47 %); E1 -0.0473 / -0.0468, E3 -1.2044 / -1.1989; S6 compliance exceedance 0.0169 (= H2CN); MD effect inside A4d's fit-seed floor. |
| status | NOT a shipped-stage candidate. Per the sealed s5 the refcv8 post-hoc progress line ENDS; candidates for the PI: H2CN_CAP8 / H2CN_DEPLOY8 / FACTORED_DEPLOY8. |

### 16.22 refcv8-r101-s0 -- SHIPPED STAGE (PI, 2026-10-26 ~13:05 Berlin): H2CN_CAP8 *(decision record)*

| | |
|---|---|
| decision | D-R8-SHIP-STAGE -> **H2CN_CAP8** (PI AskUserQuestion answer "H2CN_CAP8 (Recommended)"): the clean-split H2cn progress stage (§16.15, stage f293b7bd) with its progress clamped to the FED ceiling. PhysicalAI only; NavSim needs its own go. |
| evidence (T1 self-action open loop, eval139, per-frame feed; inference seeds 0 / 1) | SHIP-R8 AMENDMENT 4b PASS every clause: E1 -0.0473 [-0.0587, -0.0364] / -0.0466, E3 -1.2038 [-1.5012, -0.9225] / -1.1972 vs ha0_ext_pose; **0 strict fed-ceiling exceedances**; A4d: the uncapped stage replicates across fit seeds (seed 0 best of 3 by ~0.07 m S6 ADE). |
| caveat (H-R9-SPEEDINPUT-1) | the FED ceiling it clamps to is a clip-level future-ego signal (PI 10-11 `label` input); the cap is compliance with that input, not with a posted limit. |
| not shipped | H2CN_DEPLOY8, FACTORED_DEPLOY8 (both PASS); HSGATE8 / MDFIX8 (FAIL, §16.20 / §16.21); H2cn-L (bars VOID). |

## 18. nt-a1-s0 — NT A1, the navtrain decision arm (PREREG_NT_DECIDE) [NAVSIM navtrain · ONE SEED · TRAINING]


### nt-a1-s0 -- ■ NAVTEST READ (X2) 2026-12-03 on backend B_POD: **UNDERTRAINED**, EMA 12,478 reads **83.28** PDMS vs A0 70.15 (MM 4a3d05)

| field | value |
|---|---|
| snapshot | `ckpt_ema_12478.pt` (md5 0dcb5056cde01233cb43185d52cb0118; CORRECTED 2026-12-03, R-A1-MD5-1: this cell carried e3190a46..., the RAW ckpt_12478.pt md5), chosen by the registered selection rule on the navtrain sample (two-seed EMA means 80.57 / 85.43 / 88.49 / 89.22 / **89.57**; F_inf 0.1923; plateau rule FAILS, gap 1.08 > 1.0). `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read/results/selection_pod/SELECTION.json` |
| navtest PDMS (x100) | **83.2801** = mean of s0 83.3449 / s1 83.2153; A0 (theta_DEC) 70.1513; A1 - A0 +13.26 [12.16, 14.40] (s0), +12.99 [11.85, 14.19] (s1), separated at log and drive level. MEASURED, `results/x2_pod/verdict/X2_VERDICT.json` |
| tier / estimator | T1-family, NAVSIM v1.1 PDMS, non-reactive OPEN loop, n 12,146; paired log-cluster bootstrap B 2000 seed 0, 136 logs; RunPod A5000 roll + pod CPU scorer (B_POD, K0-POD PASS) |
| families | A1 - A0 ADE -0.66 m; speed MAE -0.35 m/s; cross-track -0.19 m; heading -1.5 deg; tactical lat +7.6 pp, lon +15.4 pp; distance keeping and STRATEGIC UNAVAILABLE (n 0). `results/x2_pod/families/` |
| verdict | **UNDERTRAINED** (PREREG_NT_DECIDE 4.1, L_D 84.5): next lever = extend to 4 epochs (PI compute). D 0.697, D_M 0.918 ("keep the refc trunk, port the PDM scorer first"). One training seed. |
| X3 (bev_wp gate knockout) | **LOAD-BEARING**: zeroing the 4 `bev_wp` gates at load costs **23.37** PDMS (83.28 -> 59.91 two-seed mean; DAC 93.0 -> 71.2, EP 78.6 -> 56.7), separated at log and drive level at both seeds; refcv8 EMA-48,852 costs 14.02. MEASURED, `results/x3_pod/verdict/X3_VERDICT.json` (PREREG_X3, T1-family NAVSIM v1.1, B_POD). |
| E-NS-HEAD (fan headroom) | **HEADROOM**: the best of A1's 149 candidates scores **H 10.09** PDMS above A1's own pick (9.97 / 10.20 at s0 / s1, own 89.67 / 89.46, oracle 99.65 / 99.66; EP 12.0 and TTC 8.6 hold most of the gap); an ORACLE ceiling, not a capability. 2,089-token navtrain selection sample, 30 logs. MEASURED, `results/fanhead_pod/verdict/FANHEAD_VERDICT.json` (PREREG_A1_FAN_HEADROOM 713edb4c + AMENDMENT-1, T1-family NAVSIM v1.1, B_POD). |
| L7-NS-0 (scene-free re-ranker on A1's fan) | **FAIL**: 23 fan-only features + fixed HGB, 5-fold log-disjoint CV: G +0.27 / +0.53 / -0.35 / +0.53 PDMS (no interval above 0), ~90 % of picks changed, EP -2.6..-3.1 traded for TTC +2.3..+3.3; zero training of A1. MEASURED, `results/l7ns0/verdict/L7NS0_VERDICT.json` (PREREG_L7NS0_RERANK ddcd7a63 + AMENDMENT-1, T1-family NAVSIM v1.1, selection sample). |
| E-GATE-K (bev_wp gate scale k) | **INCONCLUSIVE as sealed; k = 1 best of four**: scaling the 4 trained gates at load gives PDMS (s0 / s1) k 0.5 86.74 / 86.84, k 1 89.67 / 89.46, k 2 88.20 / 87.93, k 4 72.50 / 72.00; every k != 1 separated worse at the log level; the drive level cannot rule (7 drives). Zero training. MEASURED, `results/gatek_pod/verdict/GATEK_VERDICT.json` (PREREG_A1_GATE_SCALE d449a8fb, T1-family NAVSIM v1.1, B_POD). |
| L7-NS-1 (fan + A1 refine-query q re-ranker on A1's fan) | **WEAK**: 23 fan features + 384-d q, fixed HGB, 5-fold log-disjoint CV: G +0.77 / +1.41 / +1.00 / +0.67 PDMS (one interval above 0: +1.41 [+0.24, +2.64]), every G within ~2x its seed floor, picks drive less like the human (every family row separated worse); zero training of A1. MEASURED, `results/l7ns1/verdict/L7NS1_VERDICT.json` (PREREG_L7NS1_QRERANK 4141556b + AMENDMENT-1, T1-family NAVSIM v1.1, selection sample). |
| L7-NS-2 (fan + q re-ranker trained on a 5,000-token navtrain-TRAIN bank) | **FAIL**: L7-NS-1's 407 features and fixed HGB, fit on A1's fans over 5,000 train tokens, scored on the held-out selection sample (dev-box evaluation set, K5): G -0.46 / +1.00 / -0.19 / +0.50 PDMS, no interval above 0, below L7-NS-1 on all four cells (none separated); in-sample SHIFT (own PDMS -2.8, H +2.4 on train tokens); learning curve -0.05; every family row separated worse; zero training of A1. MEASURED, `results/l7ns2/devbox/L7NS2_VERDICT.json` (PREREG_L7NS2_TRAINBANK e8fad612, T1-family NAVSIM v1.1, selection sample). |
| L7-NS-3 (5-fold log cross-validation of the L7-NS-2 train-bank re-ranker inside A1's pool) | **PARTIAL**: out-of-fold G +1.19 [+0.63, +1.73] / +0.80 [+0.16, +1.40] PDMS x100 (training seeds 0 / 1, inference seed s0, 200 bank logs), 6-9 % of H 13.02; misses the 1.0 bar on seed 1; permuted-target control -45.55; zero training of A1. Next lever: trained selection head (PI go). MEASURED, `results/l7ns3/L7NS3_VERDICT.json` (PREREG_L7NS3_BANKCV 653adb11, T1-family NAVSIM v1.1 on navtrain TRAIN tokens; diagnostic, not a driving number). |
### nt-a1-s0 -- ■ TRAINING COMPLETE 2026-10-26 18:50 Berlin (step 12,478 = steps requested); ZERO-GRADIENT GATE **FAIL** -> NO done-marker (MM, ~20:22)

| | |
|---|---|
| run | trainer `summary.json` `"done": true`, `ckpt.pt` at step 12,478 (`ckpt_step_is_final` True); Thor `/home/nvidia/r8ns/nt/runs/nt-a1-s0/`. MEASURED (read-only ssh). |
| gate | the supervisor's post-run zero-gradient gate (binding; a FAIL is FINAL): **21 of 822 registered parameters untrained**, 0 failed controls, allow-list EMPTY. `ZEROGRAD_FAIL.json`, `zerograd_summary.json`, `zerograd_gate.json` beside the run. |
| which | (i) **3 x `a_no_state`** (never received a gradient): `core.decoder.r8_rc_gate`, `core.decoder.r8_rc_to_cond.{weight,bias}` -- the r8 route-command conditioning path. (ii) **18 x `b_zero_state`** (optimizer state, gradient always zero): `_map_hires.refine.*` (11), `_map_hires.near.lift.*` (3), `_map_hires.near_refine.0.*` (4) -- exactly the map modules the PI-authorised map-only fine-tune trains. |
| ~~reading (HYPOTHESIS, not verified)~~ **reading (MEASURED 20:28, `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-nt-a1-zerograd/zg_vs_glive.json`)** | **20 / 21 offenders (106,952 / 106,953 values) sit in groups this run's OWN launch gate admitted dead BEFORE launch** (`launch_gate.py` profile `refcv8-nt`, `live_dead_admitted`, both flags in the argv): `r8_rc_to_cond` under `--r8-no-rc` (PI Q-A 2026-10-11: no route checkpoint, `r8['rc']` is None) and the 12 map-only groups under `--map-min-coverage 0.0` (K4: no NavSim map GT, loss `logits.sum() * 0`). The 21st, `r8_rc_gate` (1 scalar), has the same guard (`refc.py:3887-3891`) but G-LIVE groups by module and could not list it. **Cause of the FAIL: the supervisor's `ZEROGRAD_ALLOW` was never filled from the launch gate's admitted list** -- an instrument-wiring gap, not a training defect. ~~the rc path ... a finding about NT A1's design~~ RETRACTED (RETRACTION_LOG). |
| status | ~~COMPLETE, GATE-FAIL~~ **COMPLETE, ZERO-GRADIENT GATE PASS on re-gate (PI go `D-NT-A1-ZGFAIL`, 2026-10-26 21:29 Berlin)**: `ZEROGRAD_ALLOW` = the 23 launch-gate patterns pre-declared for this argv + `r8_rc_gate` DISCLOSED as not pre-registered; verdict PASS, 0 offenders, 21 allowed (r8_rc_gate by its own pattern only), 11 pre-declared patterns unused (groups not in the optimizer); done-marker written by a fresh supervisor that gated WITHOUT relaunching. Dry runs first: pre-declared only -> FAIL on r8_rc_gate alone; + r8_rc_gate -> PASS. Disclosed deviation: the official r8_rc_gate pattern went in with UNESCAPED dots (`core.decoder.r8_rc_gate`, a quoting slip); it fully matched exactly that one parameter. Evidence `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-nt-a1-zerograd/regate/` (old FAIL marker moved aside on Thor, not deleted). No eval read yet (any NavSim read needs a separate PI go). |

### nt-a1-s0 — ▶ TRAINING since 2026-10-25 11:02 Berlin (CET, 10:02Z), on Thor, launched by the launch gate's PASS token

| | |
|---|---|
| **Status** | ▶ TRAINING. Supervisor `sup_refcv7.sh nt-a1-s0` + trainer `refc_v3_train.py` verified live by process listing 5 min after the fire; step-0 snapshots `ckpt_0.pt` / `ckpt_ema_0.pt` written 11:06. |
| **Design** | `TanitAD Research Lab/Architecture & Inference/Research/2026-10-21-nt-decide/PREREG_NT_DECIDE.md` + `PREREG_NT_DECIDE_AMENDMENT1.md`. A0 = θ_DEC, no training. A1 = θ_DEC fine-tuned on NAVSIM navtrain. |
| **Init** | `--init-from …/navtrain_sel/wiseft/ckpt_mod2/ckpt_wiseft_mod2_DEC.pt` = θ_DEC (A0, md5 `dad4cb5b5fb316922b4e9a7e85cee8f8`; preflight `PF-OK init-from-theta-dec`). |
| **Recipe (config.json argv, MEASURED)** | `--steps 12478 --batch 16 --lr 1e-4 --seed 0 --snapshot-steps 0,1560,3120,6239,9359,12478 --v2-cache /home/nvidia/r8ns/nt/v2ep_a1 --nav-from-v7 --r8-nav-from-v9 --r8-nav-args-dropout 0.5 --graft-nav-compliance --nav-compliance-tau-rad 0.1806411302089691 --map-hires-grad-ckpt on --trunk-chunk-ckpt 8` (217 argv tokens; `argv_sha256 e153b9c1…`). |
| **Location** | Thor `/home/nvidia/r8ns/nt/runs/nt-a1-s0/`; manifest `/home/nvidia/r8ns/nt/runs.d/nt-a1-s0.env`. |
| **Gate** | `PASS_009d1cbad678.json` (md5 `a450855e8da48bcae8b251d35f3d3049`) on commit `009d1cbad6782b2fc68388f9a6e44cd26d64f02c`, profile `refcv8-nt`, `tree_sha256 1826a162…`; `gate_verify_1.json` verdict **MATCH**. 30/30 preflights PF-OK. Map/box bind reused from `f5262ea` (closure blobs and data sha256s unchanged). G-MAP judged by the K4 rule (NavSim rows carry no map GT; d826fb1). |
| **Cost (PI decision)** | G-LIVE measured **8.8937 s/step** in the smoke = 1.39× refcv6's 6.4 (> 1.25×, SPEC 6.2 item 5) → PI-DECISION. PI in chat 2026-10-25 ~10:20 CET: *"Approve up to 9.8 s/step"*. Record: `…/2026-10-21-nt-decide/PI_COST_APPROVAL_NT-A1_2026-10-25.json` (sha256 `7d3641ee75ac19f573f648926dbb9dc3c33c3b40f9d0802a6c167ae97e79560f`), passed to the gate as `--pi-cost-approval`. ESTIMATED wall-clock at the smoke rate: 12,478 × 8.89 s ≈ 30.8 h → ~2026-10-26 18:00 Berlin. |
| **STRATEGIC family (navtest X2 read, MEASURED 2026-12-11, T1-family)** | Measured after the read with the refc-bridge instrument (GOALS `D-S3FAM-1`; `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-s3fam/results/a1/`), controls P1-P4 PASS: A1 minus A0 turn-command adherence S_DEC **+0.168 / +0.163** (0.734 -> 0.902; human 0.881), 4 s endpoint error **-1.58 / -1.60 m**, separated at both seeds. The X2 result itself: GOALS `H-NT-DECIDE-1 X2 READ`. GOALS `D-NT-A1-STRATEGIC-1`. |
| **Not yet** | No result. The live s/step is re-read from the first logged rows. Snapshot choice and the single navtest read follow PREREG_NT_DECIDE §4–§6 only after every control passes and the PI's go is recorded. Thor is not to be shared while it trains (the L7 capture chain yields to `NT_LAUNCH_PENDING`, left in place). |

### 17.1 v8F-mini M2b + HACC post-map, baked (deployable) [T1-class open loop · eval-141 · dev-box CPU · 2026-10-26]  *(addendum to §17)*

| | |
|---|---|
| what | M2b s0 / s1 (§17) with `PREREG_V8F_HACC`'s train-fitted [30, 2] post-map baked into the checkpoint. `forward_infer` (and `forward_diag`) return P + w ⊙ (O − P), with column 0 along and column 1 cross. `_forward` (training) is untouched. Code: the optional buffer `V8FMini.hacc_w` (`ba27d62d`, `stack/tests/test_v8f_hacc_infer.py`). |
| files | `E:\Projects\TanitAD-artifacts\v8f-mini-hacc\M2b_s0_hacc.pt`, sha256 `71de3c6195ce651e…`, and `M2b_s1_hacc.pt`, sha256 `32e4809dc4204e70…`; 86,957,898 bytes each. Sources: the scored checkpoints, sha256 `601cb435267317862539…` / `6104fb15dc21d524b6ed…`. Weights: `raw/2026-10-25-hacc/run/weights_HACC_M2b_s{0,1}.json`, canonical sha256 `5c330a9ba98d66cc…` / `eee64e0667924047…`. Each file carries a `hacc` provenance block (PREREG, result, weights sha256, source sha256, post-map commit). |
| params | §17's M2b plus 60 buffer values per model. No trainable parameter is added. |
| verification (MEASURED, `…/2026-10-17-v8f-mini/raw/2026-10-26-hacc-bake/`) | • Every source tensor is carried bit for bit, plus exactly one new key.<br>• Through the eval harness's own strict `load_state_dict`, the baked file's `forward_infer` equals the runtime-set weights bit for bit on every output tensor (17 cached real eval windows).<br>• Against the banked HACC plans: max 7.7e-6 / 6.6e-6 m.<br>• Power: the other seed's table moves the plan by up to 0.96 / 0.52 m.<br>• The source checkpoint still loads plain (`hacc_w` None).<br>• The baked file is 11,211 bytes smaller than its source; that is `torch.save` re-serialisation, since every tensor compared equal. |
| result (MEASURED, `RESULT_V8F_HACC.md`, `H-V8F-HACC-1`) | HACC − P10 on eval-141 (paired episode-cluster bootstrap, B = 2,000):<br>• ADE2 −0.0106 [−0.0150, −0.0056] / −0.0083 [−0.0133, −0.0026] m;<br>• ADE6 −0.5034 / −0.4708 m;<br>• accel MAE −0.0215 [−0.0345, −0.0087] / −0.0402 [−0.0509, −0.0293] m/s²;<br>• curvature MAE −0.0056 / −0.0051 1/m.<br>Every row of the dominance read is separated-better, except two: distance keeping is not separated, and LEAD-VIOL is not separated at s1. Tier: **T1-class open loop** (own held outputs, no recorded future action). **NOT closed loop.** |
| caveats | ⚠ The eval JSON does not yet record that a post-map is active. An eval of a `_hacc.pt` file reports HACC numbers under that file's sha256 only, so the provenance item is open. ⚠ The corpus is §17's, NOT parity. ⚠ The KEEP margin against H at s1 is thin (+0.0586 against +0.0604). ⚠ One estimator question is answered (another draw of episodes); the two seeds are the training replicate. |

## 19. refcv8-mapft-s0 — refcv8's map-only fine-tune for PRECISION (PREREG_MAPFT) [NON-PARITY · ONE SEED · TRAINING]

### refcv8-mapft-s0 -- ■ COMPLETE 2026-10-27 ~06:15 Berlin (step 4,129 of 4,129, 0 errors, 1 launch, zero-gradient gate PASS); PREREG_MAPFT **FAIL (M1, M2)** -- the map did not improve (MM, ~07:40)

| | |
|---|---|
| run | `summary.json` done, step 4,129; `model_ema.pt` (scored) + `ckpt.pt`; fetched to `F:/refcv9_mapft/post/run/`, 8 files sha256-equal to Thor's `MANIFEST.sha256`. MEASURED. |
| controls | K-FROZEN PASS (only `_map_hires.{refine, near, near_refine}` changed, raw + EMA views); K-PLAN-ID PASS (plan, fan, sel bit-equal on 4,754 / 4,754 windows); K-RAST-MOVED PASS; the MAPPATH controls PASS. |
| bars | M1 sidewalk delta 0.0000 [0, 0], M2 edge delta 0.0000 [0, 0] (the cross-fit chose zero map weight); M3 / M4 / M5 hold. Hard filter on the MAPFT map: off-drivable 0.1710 vs 0.1792 (GT map 0.0219). `GOALS_AND_CLAIMS` `H-R9-MAPFT-1`. |
| why | map loss flat (train 0.886 -> 0.904; in-run eval 0.947 -> 0.935): refcv8's map CE was converged and the recipe kept it; corridor precision 5-40 m unchanged. Next (PREREG s5): a precision-targeted map term -- PI decision. |

### refcv8-mapft-s0 — ▶ TRAINING since 2026-10-27 01:29 Berlin (00:29Z), on Thor, launched by the launch gate's PASS token

| | |
|---|---|
| **Status** | ▶ TRAINING. Supervisor `sup_refcv7.sh refcv8-mapft-s0` (process count 1) + trainer pid 4018221, started through `launch_gate.py exec` (`ZZGATEOK-refcv8-mapft-s0-1ZZ`). First training row: step 50 at 01:39 Berlin, loss 37.91, `map_hires` 0.775, `cuda_max_mem_gb` 14.71. MEASURED (read-only ssh); run dir Thor `/home/nvidia/r8ns/mapft/runs/refcv8-mapft-s0/`. |
| **Design** | `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv9-mapft/PREREG_MAPFT.md` (sha256 `f8774a7b5eed0d8a…`, sealed 2026-10-26 05:58:11). PI go `D-R9-MAPHEAD-PRECISION` (10-26 ~03:30); cost `D-R9-MAPFT-COST` (10-26 ~13:05: cap 6 Thor-h incl. the smoke). |
| **Init** | `--init-from /home/nvidia/r8ns/ckpt/ckpt_ema_48852.pt` = refcv8 EMA-48,852 (md5 `b4364029b68f29a33eeb4aebbbbd002b`). |
| **Recipe (gated argv, MEASURED)** | refcv8's argv + `--r8-train-only-map --conflict-detector off`; trainable `_map_hires.{refine, near, near_refine}` = 18 tensors / 105,032 parameters (the trainer's own count: 830 tensors / 100,493,150 frozen). `--steps 4129 --warmup 200 --lr 1e-4 --batch 16 --eval-every 1032 --ema-decay 0.99758 --seed 0 --w-map-hires 1.0`, `--v2-cache /home/nvidia/data/refcv8-b1-416x1024-train-4572` (refcv8's corpus: NON-PARITY, as §16). argv sha256 `f28cfa44…`. |
| **Budget (PREREG rule)** | 50-step smoke: `s_step` 3.9733 s (the trainer's own figure, steps 20-50), smoke wall 496 s → N = floor(0.85 × (21,600 − 496 − 1,800) / 3.9733) = **4,129**; projected 16,406 s training, 18,702 s with the smoke and the 1,800 s reserve (cap 21,600 s). ESTIMATED finish ~06:15 Berlin. |
| **Gate** | profile `refcv8-mapft`, commit `a0c93c84` (C3), token `PASS_a0c93c8497b9.json` (2026-10-27T00:04Z): G-HYG, G-DVB, G-LIVE, G-CLOCK, G-EVAL, G-CKPT, G-SUITE, G-SUITE-PINNED, G-MAP-OVERFIT all PASS (G-BOX-OVERFIT is not required for this profile, C1 `7e14cad`). Thor G-SUITE 653 files, 0 regressions; dev-box pinned 40 files / 1,576 tests / 0 failures, mutation audit 13/13 caught. **RED arms** (planner made trainable; map frozen): both CAUGHT on G-DVB and G-LIVE with map-only reasons, main token PASS on both -- graded from the arm runs' evidence files by the C4 kit grader (`818d63d`); the kit's original token grader could not see a catch (`finalize` blanks arm evidence) and had refused with "freeze guard is decorative", which was false. Zero-gradient dress rehearsal on the smoke ckpt: PASS (18 registered / 18 trained, control matched). |
| **After the run (PREREG s2-s3)** | K-FROZEN (Thor, `kit/mapft_postrun.sh`); K-PLAN-ID + K-RAST-MOVED (dev box, `kit/mapft_devbox_post.sh`: selfcheck PASS, smoke rehearsal bit-compare PASS 308/308 windows on 2026-10-27 00:36); then PREREG_MAPPATH's M1-M5 on `MAPSOFT-G-XF(MAPFT)`, T1 self-action OPEN LOOP on logged eval139 frames (not driving performance), paired episode-cluster bootstrap B 2000 seed 0 over EPISODES; one training seed; a seed-1 roll replicates on PASS. |

## 20. v8F-mini ROLLHIST stage B: RH_s0 / RH_s1 / RH_s2 — ADOPTED as the stage B of the recipe of record, under readout K (PI, 2026-11-24) [T1-kin/hb0.2 · eval-141 · three training seeds · LoRA pod]

**Decision (PI, 2026-11-24, first-hand, in the MM chat):** "Adopt RH", in answer to "Adopt RH as the stage-B step of the main training recipe, under readout K?".

The candidate spec is the coordinator's (the v8proof fork). This section is the model facts of what was adopted.

| item | value |
|---|---|
| what | stage B of the 10k-union recipe, trained on the model's own rolled history at the replan tick. The DAgger share is p 0.1. The bank is generated by the arm's OWN stage-A checkpoint under readout `causal_g1x` (T1-kin/hb0.2 executor, kappa 0.2) over the 985,048 union TRAIN windows. 3,000 steps from UE_sK.A |
| argv (form) | the union stage B plus `--dagger-p 0.1 --dagger-bank <own bank> --dagger-bank-sha256 <sha> --dagger-seed K --dagger-bank-readout causal_g1x --dagger-bank-kappa 0.2`. RH_s2 in full: `--arm M2b --seed 2 --grid pool4x10 … --batch 64 --steps-mult 4 --init-ckpt …/UE_s2/A/ckpt_last.pt --steps 3000 --lr 1e-4 --warmup 100 --p-gt-start 0.2 --p-gt-end 0.2 --ego-perturb-p 0 --dagger-p 0.1 … --w-acc 49.6969 --detach-upper --fit-join --dagger-bank-readout causal_g1x --dagger-bank-kappa 0.2` (argv sha256 `b54712c3…`, `seed3/pod_s3_run/runs/RH_s2/argv.json`) |
| code | **97fe0a56** on `/root/rollhist/tree_cdb`, as read back from the gate records (`PREREG_V8F_SEED3_AMENDMENT_1.md`). G-SUITE: new 97fe0a56, base cdbff971, 0 / 0 / 0 |
| inits | UE_s0.A; UE_s1.A (`f13df8ce…`); UE_s2.A (`6d434525…`, 86,970,901 B) |
| banks (pod, 2.0 GB each, re-creatable by the generator) | s0 `e5e44c01…`, s1 `bde6566e…`, s2 `60b4eaca…` (`/root/rollhist/bank/sK`). s2 coverage 0.7960 |
| checkpoints (sha256) | RH_s0 `351bb5f2…`, RH_s1 `c387f4ce…` (both also on HF, private `Sayood/tanitad-v8f-rollhist-runs`, hub = local = pod); RH_s2 `0ba5d78e…` (pod `/root/rollhist/runs/RH_s2/train/ckpt_last.pt`) |
| matched control | B0_sK = the same stage B with `--dagger-p 0`: B0_s0 `bd0d87fe…`, B0_s1 `922488d3…`, B0_s2 `eb92a027…` |
| gates | every arm through its launch-gate PASS token; zerograd PASS 252/252; post 252/252 moved |
| estimator | paired episode-cluster bootstrap, B 2,000, seed 0, over the 141 eval episodes (2,399 T0 windows). It answers "another draw of EPISODES"; the three seeds answer "another TRAINING run". Inference is deterministic |

**Results (MEASURED, ours; tier stated per line).**

| read | tier | value | source |
|---|---|---|---|
| G-T0 RH − B0, T0 ADE6 | T0 (world-model diagnostic) | s0 **+0.0503** [+0.0060, +0.0929]; s1 **+0.0217** [−0.0122, +0.0596]; s2 **+0.0455** [+0.0126, +0.0783]. Every seed holds the four-seed stage-A floor 0.1174 m. Against the one-pair floor 0.0705, s0 and s2 fail and s1 holds | `GT0_ROLLHIST.json`, `read_s3/GT0_S3_RH.json` |
| P1 RH_s2 − B0_s2 under C\* (`R0C10XHb20`) | T1-kin/hb0.2 | LATERAL **BETTER**: heading −0.832° [−1.043, −0.633], yaw rate −4.37 °/s [−5.88, −3.06]. LONGITUDINAL, TACTICAL and STRATEGIC NOT-SEPARATED; the speed and 30 / 50 / 80 m cells are BETTER by sign, inside their floors. None WORSE | `seed3/MM_VERDICT_SEED3.md` |
| RH − B0 under readout K (`R0KHb20`), the candidate's readout | T1-kin/hb0.2 | s2: LATERAL **BETTER** (heading −0.301° [−0.427, −0.172], yaw −1.00 °/s [−1.44, −0.60]), the rest NOT-SEPARATED. s0 + s1: LATERAL MIXED (yaw −0.723 [−1.092, −0.442] BETTER, heading −0.207 NOT-SEPARATED), the rest NOT-SEPARATED | `read_s3/RESULT_S3_RH.json`, `RESULT_ROLLHIST.json` |
| P4 (RH under C\* − B0 under K) | T1-kin/hb0.2 | fails at s0 + s1 (LATERAL and TACTICAL WORSE) and at s2 (TACTICAL WORSE): RH does not replace readout K | as above |
| two-seed P1 (s0, s1) | T1-kin/hb0.2 | see the read rows of `H-V8F-ROLLHIST-1` in `GOALS_AND_CLAIMS.md` | `RESULT_ROLLHIST.json` |

**Open costs, stated with every use:**
* the T0 shift of about +0.02 to +0.05 m against B0;
* the headway unsafe rate U against B0 sits on the worse side at every read (s2 under C\* +0.0125 [+0.0000, +0.0267]; under K +0.0071 [+0.0000, +0.0161]), never separated.

**Status:** ADOPTED as the stage B of the recipe of record, carried under readout K. Not yet in the candidate spec: that update is the coordinator's.

### 20.1 RH stage B -- the headway cost read at three seeds: NOT-SEPARATED under readout K (card PREREG_V8F_RHHW3, 3c85a42b) *(addendum to §20)*

| item | value |
|---|---|
| read | headway unsafe rate U, RH − B0, pooled over seeds 0, 1 and 2 by the frozen headway reader (`--seeds 0,1,2`, unchanged). Control R0 reproduces the two-seed read exactly. T1-kin/hb0.2; paired episode-cluster bootstrap, B 2,000, seed 0, over 53 lead episodes and 562 lead windows per seed |
| under K (the adopted readout; decides) | D **+0.0042** [−0.0017, +0.0107]; per seed +0.0071 / −0.0018 / +0.0071 (+4 / −1 / +4 windows of 562); F3 0.0089: **NOT-SEPARATED** |
| under C\* (beside) | D +0.0160 [+0.0070, +0.0266]; per seed +0.0178 / +0.0178 / +0.0125; F3 0.0249: NOT-SEPARATED, straddles on the worse side |
| evidence | MEASURED (ours). The per-seed points were partly seen before the card, which says so |

The second open cost of §20 is restated here: **under readout K, the headway unsafe rate is not separated from B0's at three seeds.** Under C\* the worse-side trend holds at every seed, inside the floor. The T0 shift of §20 is unchanged.

### 20.2 RH stage B rebuilt on the dev box, at 3,000 and 9,000 steps (lever 3, card PREREG_V8F_LEVER3_V2, 707c5225): `LEVER3-NO-GAIN` *(addendum to §20)*

| item | value |
|---|---|
| arms | `D3K_s0`, `D3K_s1`: RH's argv on the rebuilt union, 3,000 steps. `D9K_s0`, `D9K_s1`: the same with `--steps 9000`. Each was trained on the dev-box RTX 4060 behind its launch-gate PASS token (`ARMS_TRAINED_20261130.json`) |
| what differs from RH | a union rebuilt from the HF 10k shards (pod encode 308f36c9) and the dev-box corpus encode (361bc287), a MIXED encode, with the arms' own banks on UE_sK.A. Nothing here is "RH as trained"; RH is printed beside only |
| checkpoints | private HF `Sayood/tanitad-v8f-rollhist-runs`, `lever3/runs_20261130/<ARM>/ckpt_last.pt`, sha256 equal to the hub LFS: D3K_s0 `61e1dc1e…`, D9K_s0 `f632782a…`, D3K_s1 `59b28bf4…`, D9K_s1 `0156eaf4…` (`BANK_CKPTS_HF_20261130.json`) |
| wall time (MEASURED) | D3K 1,419 s and 1,747 s; D9K 4,947 s and 5,791 s |
| estimator | paired episode-cluster bootstrap, two levels (seeds, then episodes, B 2,000), pooled over seeds 0 and 1; floor = the spread of D3K over the seeds. Inference is deterministic |

**Results (MEASURED, ours; T1-kin/hb0.2, readout K).**

| read | value | source |
|---|---|---|
| primary: aged D9K − D3K, tactical track error after a 30-step pre-roll, 1,271 windows | **−0.769 m** [−1.707, +0.087], per seed −1.420 / −0.119, F 0.701: **NOT-SEPARATED → `LEVER3-NO-GAIN`** | `read/NAMES.json`, `read/RESULT_AGED.json` |
| age cost (aged − fresh, same windows), tactical | D3K +13.321 m [+12.058, +14.640]; D9K +12.689 m [+11.551, +13.891]; RH (pod) +13.310 m | `read/RESULT_AGED.json` |
| four families, aged | LONGITUDINAL NOT-SEPARATED; LATERAL MIXED (heading −1.409° BETTER); TACTICAL NOT-SEPARATED; STRATEGIC NOT-SEPARATED at 30 / 50 / 80 m | as above |
| four families, fresh (eval-141) | LONGITUDINAL NOT-SEPARATED; LATERAL MIXED (yaw rate −0.714 °/s BETTER); TACTICAL NOT-SEPARATED on ade_tac_m (the decision rates are BETTER, post-hoc); STRATEGIC NOT-SEPARATED (every interval below 0, inside F) | `read/RESULT_FRESH_DECIDE.json`, `read/work/frozen/` |
| U / C / F | U fresh +0.0018, aged +0.0089 (both NOT-SEPARATED); C fresh +0.0000; F fresh −0.0389, inside the spread | `read/work/frozen/hw_fresh/`, `read/RESULT_AGED.json` |
| rebuild vs pod, D3K − RH, tactical | +0.004 m at both ages, NOT-SEPARATED | as above |

**Status:** read; `LEVER3-NO-GAIN`. A longer stage B is not a lever on the age cost at p 0.1. The recipe of record is unchanged (RH, 3,000 steps). The next lever is a deeper own-history bank (own states up to 6 s), which needs its own card. Full report: `raw/2026-11-28-lever3/RESULT_LEVER3.md`.

## 21. nt-a1x-cont-s0 — A1X-C, A1's warm-restart continuation to 24,956 steps (PREREG_NT_DECIDE_AMENDMENT2) [NAVSIM navtrain · ONE SEED · READ 2026-12-08: 84.06 navtest PDMS, outcome BAND]

### nt-a1x-cont-s0 — ▶ TRAINING since 2026-12-05 07:09:32Z on Thor, launched by the launch gate's PASS token (MM 4a3d05)

| | |
|---|---|
| **Status** | ▶ TRAINING. Fire 3 printed `ZZNTFIRE-OKZZ` at 07:09:32Z. Supervisor `sup_refcv7.sh nt-a1x-cont-s0` (pid 1084682) and trainer `refc_v3_train.py` (pid 1084720) were live at 07:20:39Z by process listing. MEASURED. |
| **End (MEASURED, read 2026-12-07 by the MM)** | ■ TRAINING ENDED at step **24,956** (`summary.json` done true, written 2026-12-06 16:54:39Z). `zerograd_gate` **PASS** (gate_exit_code 0; `zerograd_gate.json`). Last eval row (T0, 8 batches; a curve watch, not a result): traj 0.7661; EMA traj 0.7359, box3d_ap2m 0.16753 (its first row at 12,500: EMA traj 0.6936, box3d_ap2m 0.2097). The navtest read is NOT done (it waits on the PI's A1X-C read go). It is the matched control of R10-BEV (sec. 22). |
| **Design** | PREREG_NT_DECIDE_AMENDMENT2 (A1X-C): A1 (§18) resumed from its own step-12,478 state and run on to `--steps 24956` (twice A1), warm-up 1000, the same cosine schedule. Runbook: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-03-a1x-build/RUNBOOK.md`. |
| **Init** | A1's step-12,478 `ckpt.pt`, staged into the run dir (md5 `ab27768c…`). R1 (stage) and R2 (EMA shadow bit-exact against A1's EMA) passed before the supervisor started. |
| **Gate** | `PASS_bde8fb192c0c.json` (md5 `b5462aac7866a829d944751a4d8d6a02`) on commit `bde8fb192c0c3cde7170d94ca212f41e60093a75`, profile `refcv8-nt-x4c`, `tree_sha256 5fd2b476…`, `argv_sha256 a8d88a96…`. `gate_verify_1.json` verdict **MATCH**. Copies: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-05-a1xc-suite-fix/fire3/`. |
| **R3, the schedule at the first logged step (MEASURED, `…/fire3/a1x_r3.json`)** | **R3_PASS** at 07:17:32Z. First logged step 12,500. Logged lr 2.65694e-05 over the group-0 peak 5e-05 (A1's own row at step 1000) = factor **0.531387**; the schedule at step 12,500 is 0.531322. Factor at the resume step 0.532762 (registered 0.5328). Teacher-forcing ratio at the resume step 0.624985, COMPUTED (registered 0.625). |
| **First rows (trainer log, T0; a curve watch, not a result)** | Step 12,500: train loss 33.20, traj 0.5217. Eval (8 batches): traj 0.7566; EMA traj 0.6936, box3d_ap2m 0.2097. |
| **Watch alarms** | At the first eval: box3d conf_ratio 0.0177 and agent conf_ratio 0.0, both outside [0.5, 1.5]. **Not new:** A1's own `train.log` carries the same two alarms 25 times each (box3d 0.0059 / 0.00295, agent 0.0). A10 §15.3 classes them as Watch alarms, not stops. |
| **Fire history** | Fire 1 was refused: the R2 tool crashed on a 0-dim tensor (fixed in 59c9958b). Fire 2 was stopped 60 s in by a false R3 failure: config.json was not written yet (fixed in 4577c3ec). Fire 3 succeeded. Evidence: `…/2026-12-05-a1xc-suite-fix/r2fix/`, `r3fix/`, `fire3/`. |
| **Cost and disk** | ESTIMATED ~31.7 h for the 12,478 new steps at A1's MEASURED pace; cap 9.8 s/step (A1's PI cost approval). The live s/step is re-read from the logged rows. Snapshots at 15,598 / 18,717 / 21,837 / 24,956. A1's full run dir is 7.6 GB, and Thor had 31 GB free at the fire. |
| **Location** | Thor `/home/nvidia/r8ns/nt/runs/nt-a1x-cont-s0/`; manifest `/home/nvidia/r8ns/nt/runs.d/nt-a1x-cont-s0.env`. |
| **Navtest read (MEASURED 2026-12-07/08, B_POD, T1-family NAVSIM v1.1 PDMS)** | Selected EMA **21,837** on the navtrain sample (90.312 vs the incumbent 12,478's 89.567; plateau holds). ONE navtest read: **84.0609** (s0 84.0963, s1 84.0254; navtest F_inf 0.071). vs A0 70.15: +13.91 [12.70, 15.14]; vs A1 (§18, 83.28) beside: +0.78 [0.40, 1.15], separated on both seeds. NC 97.20, DAC 93.41, TTC 92.29, EP 79.19 (s0). **Outcome BAND** (no verdict without a training-seed replicate). Families vs A1: lateral, tactical and longitudinal speed / along separated better, accel flat, no separated-worse row; strategic and distance keeping UNAVAILABLE with reason. Raw: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-06-a1xc-read/results/read/A1XC_VERDICT.json`, `SELECTION_A1XC.json`, `families/`. GOALS `D-A1XC-READ-1`. |
| **STRATEGIC family (navtest, MEASURED 2026-12-11, T1-family)** | Measured after the read with the new refc-bridge instrument (GOALS `D-S3FAM-1`; `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-s3fam/results/a1xc/`), controls P1-P4 PASS: A1X-C minus A1 turn-command adherence S_DEC **-0.0076 (s0, separated worse) / -0.0037 (s1, not separated)**, A1X-C 0.894 / 0.896 vs A1 0.902 / 0.899 (human 0.881); 4 s endpoint error -0.050 / -0.044 m and heading error better, separated at both seeds. GOALS `D-A1XC-STRATEGIC-1`. |
| **Not yet** | A training-seed replicate (the BAND rule's named item, ~32 Thor-h, needs a PI go). The RAW snapshots (step 7, reported beside, NEVER chosen; same navtrain sample, 2,089 tokens, mean of seeds 0/1): 15,598 89.679, 18,717 89.919, **21,837 90.404**, 24,956 90.160, against EMA 89.903 / 90.123 / 90.312 / 90.296: both peak at 21,837, RAW there +0.092 vs EMA, inside the sample F_inf 0.184 (no difference); `chosen_step` re-read unchanged 21,837, controls PASS (`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-06-a1xc-read/results/read/SELECTION_A1XC_RAW.json`, all 16 sample score files under `selection_sample/`; MEASURED 2026-12-08 02:34Z). |

## 22. nt-r10bev-s0 — R10-BEV, A1X-C's continuation plus a BEV semantic head (refcv10 S2) [NAVSIM navtrain · ONE SEED · first run STOPPED at 19,901; relaunch TRAINED · READ 2026-12-14: ADVERSE]

### nt-r10bev-s0 — ■ STOPPED 2026-12-07 21:28:53Z at step 19,901 by PI ruling (launched 01:46Z by the launch gate's PASS token; MM 4a3d05)

| | |
|---|---|
| **Status** | ■ STOPPED at step **19,901** (2026-12-07 21:28:53Z), `done` false, by PI ruling ("Stop it, start R10-SCR (Recommended)"): the dose controller read a mean share of **0.330** against the sealed band [0.05, 0.15] (1 of 8 reads in band, w pinned at the clamp floor 49.4), so the sealed outcome was projected **INVALID-DOSE**, an ops outcome and not a result. No read; H-R10-BEV-1 stays open. GOALS `D-R10BEV-STOP-1`. MEASURED. (It fired at 01:46Z with `ZZNTFIRE-OKZZ`.) |
| **Design** | A1 (§18) resumed from its own step-12,478 state and run to `--steps 24956`, exactly A1X-C's schedule (§21), plus ONE lever: the R10-BEV semantic head `_perception.r10_bev_sem` (7 classes; d_in 96 -> hidden 64, upsample 2; **55,815 params**), loss weight `--w-r10-bev-sem 59.3` (the banked dose calibration), dose controller read every 500 steps. Labels `r10_bev_navtrain.npz` md5 `25dad256e424e31b4ec2a27018c793c3`. So A1X-C is this arm's matched control (same init, same schedule, same seed). Runbook: `stack/ops/r10_cal/RUNBOOK_R10BEV_LAUNCH.md`. |
| **Init** | A1's step-12,478 `ckpt.pt`, staged into the run dir (md5 `ab27768c25eddeea4c0d39d15589a89d`); `r10bev_stage_record.json` R1_PASS 01:46:18Z, A1's own md5s unchanged. |
| **Gate** | `PASS_1eaeb36aa73c.json` (md5 `9935aa6445d5d9c0060a75d7419a6498`) on commit `1eaeb36aa73c02ee168174a42f9fe3da891f586b`, profile `r10bev`, `tree_sha256 aff15d38…`, `argv_sha256 1f3bf32e…` (the FILLED argv), `data_sha256 08ecc0e0…`. G-BOX-OVERFIT, G-CKPT, G-CLOCK, G-DVB, G-EVAL, G-HYG, G-LIVE, G-MAP-OVERFIT, G-SUITE PASS on Thor; G-SUITE-PINNED PASS on the dev box (re-run; see Fire history). `gate_verify_1.json` verdict **MATCH**; supervisor `ZZGATEOK-nt-r10bev-s0-1ZZ`. Cost line lifted by the PI's 2026-12-06 approval up to 10.5 s/step (`nt/pi_cost_approval_nt-r10bev-s0_20261206.json`). |
| **After-start checks (RUNBOOK sec. 9, MEASURED)** | `[v3] resumed hier at step 12478`; `[r10-bev] warm restart: 4 new _perception.r10_bev_sem.* tensors admitted, optimiser re-keyed by position`; the expected `RESUMED FROM A ckpt.pt WITHOUT RNG STATE` warning (A1's ckpt has no `rng`; not bit-equal to an uninterrupted run); config.json: `r10_bev_sem` built, `r10_bev_labels` n_labelled 99,400 == n_windows 99,400, `r10_bev_warm_restart` 4 keys, `init_from.applied` false. |
| **First rows (trainer log, T0; a curve watch, not a result)** | Step 12,500 eval (8 batches): traj 0.7693; EMA traj 0.6933, box3d_ap2m 0.21007. A1X-C's first row at the same step: EMA traj 0.6936, box3d_ap2m 0.2097. |
| **Pace** | MEASURED 8.85 s/step over steps 12,501 -> 12,651 (150 steps, 1,327 s; metrics.jsonl write times), under A1's ~9.1 and the 10.5 cap; the remaining ~12,300 steps take ~30 h at that pace (ESTIMATED end ~2026-12-08 08:30Z). |
| **Fire history** | The gate at 20c412c7 REFUSED (G-LIVE init-from refusal, G-HYG scipy) -> fixed in 1eaeb36a (GOALS D-R10-GATE-LIVEFIX-1). At 1eaeb36a the dev-box pinned half FAILED once on host disk: 6 tests of `test_r9e3_kit_k2dc02_fl.py` read C: free space (9 GB < the FDISK floor 10); the re-run at the same commit passed with C: at 11 GB, nothing re-bound. That test no longer reads the host (c9ee9532). |
| **Disk** | Thor / at 21.2 GB free at the fire after a sweep of own dead gate scratch. A1X-C wrote snapshots at 15,598 / 18,717 / 21,837 / 24,956; this run's snapshots will need the same room. |
| **Location** | **BANKED 2026-12-10 on HF `Sayood/tanitad-nt-thor-runs` (private), `runs_stopped/nt-r10bev-s0/`: all 16 files, each verified (LFS sha256 = Thor sha256; small files by git blob id); manifest `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-10-thor-run-banking/manifest_nt-r10bev-s0.tsv`.** Thor: the 7 `.pt` (ckpt + EMA at 15,000 / 15,598 / 18,717 and `ckpt.pt` at 19,901, 3.98 GB) DELETED 2026-12-10 after a per-file sha256 re-check (PI 12-07 "delete only banked runs"; `nt/DELETIONS_MM_2026-12-08.log`); the small files stay in Thor `/home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/` with `STOPPED.json`. Manifest renamed `/home/nvidia/r8ns/nt/runs.d/nt-r10bev-s0.env.stopped_20261207`; fire log `/home/nvidia/r8ns/nt/r10bev_fire.out`. |
| **Not yet** | No result, and none will be read from this run: it stopped before its schedule ended. The dose is redesigned before any relaunch (GOALS `D-R10BEV-STOP-1`). The original plan: the read compares against A1X-C (§21) on the four metric families after training ends and the zero-gradient gate passes; one seed, so a separated CI answers another draw of EPISODES only (H-ESTIM-SEED-1). Thor is not shared while this runs. |

### nt-r10bev-s0 (relaunch) — ■ TRAINED 2026-12-13T07:11Z to 2026-12-14T16:21Z on Thor, launched by the launch gate's PASS token; navtest read 2026-12-14: ADVERSE (MM 4a3d05)

| field | value |
|---|---|
| **Status** | ■ TRAINED to step 24,956, zero-gradient gate PASS; read at step 21,837 (A1X-C's sealed read step). **Sealed outcome ADVERSE** (`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-thor-navtest-read/results/r10bev/R10_R10BEV_VERDICT.json`, status OK, no failed control). GOALS `D-R10BEV-READ-1`. Not admitted to S3. Start: resumed A1's step-12,478 state (`resumed hier at step 12478`), 4 new `_perception.r10_bev_sem.*` tensors admitted, first logged row at step 12,500. |
| **Result (navtest, MEASURED, T1-family: NAVSIM v1.1 PDMS, non-reactive open loop, backend THOR, comparator A1X-C re-rolled on Thor)** | PDMS **84.155 / 84.240** (inference seeds 0 / 1) vs A1X-C 84.079 / 84.030: +0.076 (log CI [-0.321, +0.493]) / +0.210 ([-0.135, +0.519]), not separated, bar +1.0. **TTC -0.403 [-0.687, -0.143] / -0.313 [-0.565, -0.078], separated worse: the guard fails.** DAC +0.313 [-0.080, +0.702] / +0.445 [+0.087, +0.779]; NC -0.074 / -0.078; EP +0.123 / +0.274. Families: heading +0.029 deg separated worse at seed 0 only; speed and along-track separated better at seed 1 only; tactical unchanged; STRATEGIC S_DEC 0.897 / 0.900 vs 0.894 / 0.896, not separated. Every separated-worse row: `PI_ROWS_R10BEV.md` there. One training seed. |
| **Dose** | VALID: mean share 0.128 over the 23 readings after the first two (band 0.05 to 0.15); 13 of 25 firings at the lower clamp 16.5 and 8 at 23.1: the clamp, not the controller, set the dose. |
| **Location** | BANKED 2026-12-14 on HF `Sayood/tanitad-nt-thor-runs` (private), `runs/nt-r10bev-s0_relaunch_3201be5c/`: 24 files, each sha256- or blob-equal to Thor. Thor keeps the 21,837 and 24,956 pairs, `ckpt.pt`, `model_ema.pt` and the small files; the 8 mid-run snapshots were DELETED there after the check. |
| **What changed against the first run** | ONLY the dose: Amendment 2's fixed calibration `--w-r10-bev-sem 19.8`, clamp [16.5, 23.1] (the first run held 49.4 to 59.3 and read a share of 0.33 against the band [0.05, 0.15]). Schedule, data, labels and A1 init as in the first run (above). |
| **Gate** | `nt/gate_3201be5ce256_nt-r10bev-s0/PASS_3201be5ce256.json`, sha256 `72b84b09dd7d12e5...`, created 2026-12-13T00:59:22Z, 10 of 10 checks PASS; commit `3201be5ce2566fd461209108a3fd2e31f9c90457`, argv sha256 `a2f632b95a23e6c2...`, tree sha256 `0a4f849542d583ef...`; exec check MATCH at 07:11:19Z, `data_differs` empty. Config md5 `f7cd9cb19904b4c9...`. |
| **Held-out guard (train log)** | 99,400 training clips on 1,154 logs, 0 of the 174 held-out logs. |
| **Cost cap** | 10.5 s/step (PI, `pi_cost_approval_nt-r10bev-s0_20261208.json`). ESTIMATED end about 35 h after the launch. |
| **Delay** | The gate passed at 00:59Z. The launch step ran from the dev box, which restarted, so it was fired by hand at 07:11Z: Thor idled about 6 h. |
| **Read** | Done on Thor under the backend amendment (the sealed RunPod A5000 no longer exists), with A1X-C re-rolled there as the same-backend comparator (GOALS `D-THOR-BACKEND-1`). One training seed: H-ESTIM-SEED-1 applies. |

## 23. nt-r10scr-s0 — R10-SCR, A1X-C's continuation plus the joint online per-term PDM scorer (refcv10 L2b, S2) [NAVSIM navtrain · ONE SEED · TRAINED · READ: ADVERSE · ATTRIBUTION: SELECTOR]

### nt-r10scr-s0 — ■ TRAINED (launched 2026-12-08T09:29:25Z by the launch gate's PASS token); navtest read 2026-12-10: ADVERSE; attribution: SELECTOR-DOMINANT (MM 4a3d05)

| | |
|---|---|
| **Status** | ■ TRAINED to step 24,956; read at step 21,837 (A1X-C's sealed read step, rulings D1/D2). **Sealed outcome ADVERSE** (`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-10-r10scr-read/R10_R10SCR_VERDICT.json`, status OK, every control PASS). GOALS `D-R10SCR-READ-1`. Not admitted. |
| **Design** | A1 (§18) resumed from its own step-12,478 state and run to `--steps 24956`, exactly A1X-C's schedule (§21), plus ONE lever: `--online-pdm-scorer` with `--w-r10-scorer 1.0` -- per-term PDM heads `core.decoder.r10_scr` (NC, DAC, TTC, C, EP; 172,037 params) trained by BCE against online NAVSIM v1.1 PDM labels from the navtrain metric cache (`--r10-label-workers 10`); at inference the survivors are ranked by `log(NC*DAC*(5 TTC + 5 EP + 2 C)/12)` of the heads; the training rank score `sel_score_v3` is bit-identical to A1X-C's. Card `PREREG_R10SCR.md` (sealed 2026-12-05, sha256 feb3359a). A1X-C is the matched control (same init, schedule, seed). Runbook `stack/ops/r10_cal/RUNBOOK_R10SCR_LAUNCH.md`. |
| **Gate** | `PASS_3ef9b2a93ecb.json` (md5 `167d86219dae8c827134833d477124be`) on commit `3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e`, profile `r10scr`, `tree_sha256 d3e701e6579d4ab3…`, `argv_sha256 24180384c2a307d1…` (the FILLED argv), `data_sha256 92bd48fae2738daa…`. Thor checks + G-MAP-OVERFIT + G-BOX-OVERFIT on Thor (the bind records of 1fd86c8c, re-used: their closure files are unchanged at 3ef9b2a9 and the gate accepted them); G-SUITE-PINNED on the dev box PASS (0 failures, 0 flaky); Thor suite 16,019 pass, regressions 0, new_fail 0 (379 failing on the tip too). `gate_verify` **MATCH (gate_verify_1.json 2026-12-08T09:30:14Z; gate_exec_1.json MATCH 09:30:27Z)**; supervisor `ZZGATEOK-nt-r10scr-s0-1ZZ`. Cost line lifted by the PI's 2026-12-07 approval up to 13.0 s/step (`nt/pi_cost_approval_nt-r10scr-s0_20261207.json`). |
| **Fire history** | Bind at 4e09d62d REFUSED (box replay never built the R10-SCR heads; GOALS `D-R10SCR-BIND-GBO-1`) -> fixed in 1c8da6a0; its dev-box pinned half FAILED one host-disk test (kit script ignored its df test hook; GOALS `D-R10SCR-PINNED-FDISK-1`) -> fixed in b2f076ce; re-bound there. The gate at b2f076ce REFUSED on G-DVB + G-EVAL (the scorer heads attached after the gate's capture point; GOALS `D-R10SCR-CAPTURE-1`) -> fixed in 1fd86c8c; the gate there REFUSED on G-EVAL only (`_w_r10` absent in the eval loader; `D-R10SCR-GEVAL-W-1`) -> fixed in 3ef9b2a9 and re-judged on Thor before landing; Thor suite, dev-box half and gate re-run at 3ef9b2a9 -> PASS. |
| **After-start checks (RUNBOOK sec. 9, MEASURED)** | `[v3] resumed hier at step 12478`; `[r10] warm restart: 6 new `core.decoder.r10_scr.*` tensors admitted, optimiser re-keyed by position`; first logged row step 12,500: `r10_n_labelled` 16, `r10_n_failed` 0, `r10_n_no_parts` 0, `r10_scorer` (BCE) 3.129 (1.960 at step 13,000; labelled 16 / failed 0 / no_parts 0 there too). |
| **First rows (trainer log, T0; a curve watch, not a result)** | step 13,000 trainer eval: `eval_traj` 0.93302 vs A1X-C 0.70156 at the same step, `eval_loss` 115.89 vs 114.16 (one seed; the higher trajectory loss at the first eval is a WATCH item -- the scorer's gradient reaches the decoder, `q_detached` false -- not a result); box `eval_box3d_det_ap0p5_all_all` 0.00562 vs A1X-C 0.00651. |
| **Pace** | **PASS: MEASURED median 11.018 s/step over steps 200-1,200 of the launch** (21 logged rows, steps 12,700-13,700; per-row d(`elapsed_s`)/d(`step`) of one launch segment), against the card's ESTIMATED 11.7 and the 13.0 stop line (PREREG S3) -> the run continues. The two rows at 14.64 are the eval steps (13,000, 13,500). Evidence `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-08-r10scr-launch/pace/` (GOALS `D-R10SCR-PACE-1`). ESTIMATED end ~2026-12-10 00:00Z. |
| **Disk** | Thor / at 19 GB free at the fire. |
| **Location** | **BANKED 2026-12-10 on HF `Sayood/tanitad-nt-thor-runs` (private), `runs/nt-r10scr-s0/`: all 26 files (6.83 GB), each verified; manifest `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-10-thor-run-banking/manifest_nt-r10scr-s0.tsv`. Thor: the 11 mid-run snapshots (ckpt/EMA at 15,000 / 15,598 / 18,717 / 20,000 / 24,956 and ckpt_21837) DELETED 2026-12-10 after a per-file sha256 re-check; KEPT on Thor: `ckpt_ema_21837.pt` (the read step), `ckpt.pt`, `model_ema.pt` and every small file.** Thor `/home/nvidia/r8ns/nt/runs/nt-r10scr-s0/`; fire log `/home/nvidia/r8ns/nt/r10scr_fire.out`; launch tree `launch_tree_r10scr_3ef9b2a93ecb`. |
| **Result (navtest, MEASURED, tier T1-family: NAVSIM v1.1 PDMS, non-reactive open loop, B_POD)** | PDMS **81.89 / 81.86** (inference seeds 0 / 1) vs A1X-C 84.10 / 84.03: paired delta **-2.204** (log CI [-3.05, -1.27], drive CI [-3.10, -1.37]) and **-2.162** (log [-3.02, -1.28], drive [-3.12, -1.28]); F_inf 0.0709. Sub-scores x100 (s0 / s1): EP **-7.63 / -7.54** (separated worse; guard fails), NC +0.89 / +0.72 and TTC +1.98 / +1.62 (separated better), DAC -0.03 / +0.21 (not separated). Families (both seeds separated worse): ADE +0.78 m, FDE +1.94 m, speed MAE +0.49 m/s, along-track +0.75 m, cross-track +0.15 m, heading +1.10 deg, TAC lon-correct -18.4 pts, lat-correct -7.3 pts; STRATEGIC and distance keeping UNAVAILABLE on the NAVSIM bridge. CAP guard fails on all_tokens, cap1, cap3_turn, cap3_turn_left, cap5_e_leaving. Mechanism (MEASURED, CPU): selected 4 s plans 2.71 m shorter (17.40 vs 20.12 m), shorter on 76 % of tokens. One training seed (H-ESTIM-SEED-1). |
| **Attribution (navtest, MEASURED, same tier)** | **SELECTOR-DOMINANT** (sealed card `PREREG_R10SCR_ATTR.md`; `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-10-r10scr-attr/results/read/R10_R10SCR_ATTR_VERDICT.json`, status OK, 15/15 controls PASS): the same EMA-21,837 weights ranked by A1X-C's `blended` key read PDMS **84.11 / 84.08** (seeds 0 / 1) vs **81.89 / 81.86** under the trained heads; R = **+2.221**, 102 % of the loss recovered, separated at both seeds. Attr minus A1X-C +0.019 / +0.059, not separated (two runs, one seed each). The heads pick safer (NC, TTC better, separated) and slower (EP -7.7, mean path 17.4 m vs 20.1 m) plans. GOALS `D-R10SCR-ATTR-READ-1`. |
| **STRATEGIC family (navtest, MEASURED, T1-family)** | First STRATEGIC read on the refc bridge (`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-s3fam/results/real/`, controls P1-P4 PASS): turn-command adherence S_DEC heads **0.742** vs A1X-C **0.894** (delta -0.152 / -0.154, separated both seeds; 4,076 turn-active windows; human 0.881); 4 s endpoint error +1.94 / +1.96 m; ranked by A1X-C's key: S_DEC +0.008 / +0.004. GOALS `D-R10SCR-STRATEGIC-1`. |
| **Selector fix (navtest, MEASURED 2026-12-12, same tier)** | **SELFIX-NONE** (sealed card `PREREG_R10SCR_SELFIX.md`; `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-r10scr-selfix/results/read/R10_R10SCR_SELFIX_VERDICT.json`, controls 19/19 PASS), the same EMA-21,837 weights: A1X-C's key + a veto by the NC / DAC heads 84.13 / 84.08 (mean +0.0056 vs the attribution read, NULL); the heads' aggregate with geometric progress 79.85 / 79.94 (mean -4.207, separated worse, ADVERSE). GOALS `D-R10SCR-SELFIX-READ-1`. |
| **Next** | The sealed card's named arm: a listwise / pairwise ranking loss for the heads (training; needs a PI go). Not admitted to S3 meanwhile. **CORRECTED 2026-12-13 (MM, before any SCR-REWEIGHT data): the ranking-loss arm is withdrawn, it is not proposed** (REFe's two ranking losses read -0.90 and -2.55 PDMS; the plan already said never a rank loss); if `H-SCR-REWEIGHT-1` does not pass, the next score lever is L6. GOALS `D-R10-SELLEDGER-1`. |

## 24. nt-r10wps-s0 — R10-WPS, A1X-C's continuation plus waypoint-indexed perception heads, dose controller ON (refcv10 P3/P4, S2) [NAVSIM navtrain · ONE SEED · ⏹️ STOPPED at step 21,851 (PI) · INVALID-DOSE · DIAGNOSTIC READ 2026-12-14]

### nt-r10wps-s0 — ⏹️ STOPPED 2026-12-11T14:18Z at step 21,851 on the PI's ruling "1 stop", after its step-21,837 checkpoint (MM 4a3d05)

| | |
|---|---|
| **Status** | ⏹️ **STOPPED 2026-12-11T14:18:20Z at step 21,851** (last logged row) by the PI's ruling, verbatim *"1 stop"* (answering: stop R10-WPS after its step-21,837 checkpoint, or let it finish to 24,956). Order: supervisor 179883 -> trainer 179929 -> 7 workers, GPU empty afterwards; manifest -> `runs.d/nt-r10wps-s0.env.stopped_20261211` (no supervisor can resurrect it); `STOPPED.json` in the run dir (md5 `2c78d8fe`; EMA-21,837 md5 `b57d6f5a5b3a7287f4a61b9c0baef172`). Trained from 12,478 to 21,851 under the launch gate's PASS token (`ZZNTFIRE-OKZZ` 2026-12-10T13:04:26Z). **Dose: INVALID-DOSE (final, MEASURED)** -- see the dose row. **Zero-gradient gate on the stopped `ckpt.pt`: PASS** (run by hand with the run's own allow / control / exclude patterns: untrained numel outside the allow list 0, inside 106,953; `zerograd_gate_stopped.json` md5 `414c6068`). No supervisor done-marker exists, so the R10 read kit refuses the run until MM ruling D10 (opt-in admission of a PI-stopped run, DIAGNOSTIC only) lands. Evidence: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-06-r10wps-prereg/stop_20261211/`. GOALS `D-R10WPS-STOP-1`. |
| **Design** | A1 (§18) resumed from its own step-12,478 state and run to `--steps 24956`, A1X-C's schedule (§21), plus the R10-WPS lever: waypoint-indexed drivable / occupancy / distance heads `_perception.r10_wps.*` (one per decoder layer, 4 heads, 101,388 params), `--w-r10-wps 93.4`, labels `r10_wps_navtrain_v2.zip` (md5 a47f58b5a04e81a23cb1480df5814daf), and PREREG_R10WPS Amendment 2's P4 dose controller on `r10_wps` (band 0.05-0.15, damping 0.5, w ceiling 109.0, every 500). |
| **Gate** | `PASS_36e701cab852.json` (md5 `13ba9a3d6f8470cdf77755957e366798`) on commit `36e701cab85228089498b9144ef71db712fdc3e2`, profile `r10wps`, `tree_sha256 c8a34c753a2d935a…`, `argv_sha256 e0bbe04f30126405…`, `data_sha256 af9278768d7e7c31…`; all 9 checks PASS. Bind records carried from 7f637476 (the loader is in neither closure). |
| **Fire history** | Bind at 06c40906 REFUSED (box closure: `r10_wps is dosed but --r10-wps is off`) -> fixed in 7f637476; gate at 7f637476 REFUSED on G-EVAL only (`--r10-dose-terms: declared ('r10_wps',) but BUILT None` in the eval loader's replay) -> loader fix 36e701ca (evidence `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-10-r10wps-geval-r10dose/`) -> gate PASS. |
| **After-start checks (RUNBOOK_R10WPS_LAUNCH sec. 9, MEASURED)** | `[v3] resumed hier at step 12478`; `[r10-wps] warm restart: 20 new _perception.r10_wps.* tensors admitted, optimiser re-keyed by position` (4 layers x 5 tensors, as predicted); `config.json` `r10_wps` declared = built, w 93.4; the `RNG STATE` warning appears once (expected). The live argv carries the dose controller; `config.json` does not record it (work item); its first firing in `metrics.jsonl` is the live evidence. `NT_LAUNCH_PENDING` cleared. |
| **Pace** | **PASS: 9.034 and 8.976 s/step** over the runbook's first ~100 steps after the resume (rows 12,600 and 12,650; per-row d(`elapsed_s`)/d(`step`) of this launch segment), 8.93-8.98 over rows 12,700-12,900; the 12.62 at 12,550 is the compile warm-up. Against the runbook's 9.8 (A1 ~9.1) and the PI cost cap 10.5 s/step (`nt/pi_cost_approval_nt-r10wps-s0_20261208.json`). |
| **Dose controller (live, MEASURED)** | First firing at step 12,500: `dose_r10_wps_share` **0.0574** (sealed band 0.05-0.15, target 0.10), `w` 93.4 held (first reading), not clamped; fp32 replay 109 s + forward 27 s per firing (every 500 steps). This is the live evidence the controller runs; `config.json` does not record it (work item). |
| **Dose controller (final, MEASURED)** | 19 firings (12,500 to 21,500, every 500); each reading's recovered triple reproduces its logged share to 1e-6 (19/19). Sealed DOSE-MEAN after the first 2 firings = **0.190** (sd 0.238, n 17, 4 in band) against the band [0.05, 0.15] -> **INVALID-DOSE**; the weight wandered 93.4 -> 13.2 because the damped controller chased single readings whose sd (~0.24) exceeds the band's width (0.10). Next-arm FIXED dose by the R10-BEV Amendment-2 method: last 12 readings **w 18.4** [15.3, 21.5] (was 16.4 at 17 firings: the estimate moved 12 % on 2 readings, not settled); all 17 after the first 2: **w 23.7** [19.7, 27.7]. Source metrics md5 `8cac43cb`; `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-06-r10wps-prereg/inrun_dose_20261211/R10WPS_INRUN_REDERIVE_final.json`. |
| **Location** | Thor `/home/nvidia/r8ns/nt/runs/nt-r10wps-s0/`; fire log `/home/nvidia/r8ns/nt/r10wps_fire.out`; launch tree `launch_tree_r10wps_36e701cab852`. Thor / at 19 GB after the start. |
| **Diagnostic read (navtest, MEASURED 2026-12-14, T1-family: NAVSIM v1.1 PDMS, non-reactive open loop, backend THOR, comparator A1X-C re-rolled on Thor)** | Official outcome **INVALID-DOSE**, `presentable: false` (`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-thor-navtest-read/results/r10wps/R10_R10WPS_VERDICT.json`): never quote it as a verdict on the lever. PDMS 83.778 / 83.753 vs 84.079 / 84.030 (-0.302 / -0.277, not separated); TTC -0.264 (not separated) / -0.469 [-0.758, -0.203]; straight through junctions TTC -0.747 / -0.969, separated worse at both seeds; heading, yaw-rate and curvature error, lateral manoeuvre, 4 s endpoint separated worse at both seeds; nothing separated better at both. Every row: `PI_ROWS_R10WPS.md`. GOALS `D-R10WPS-DIAG-1`. One training seed (H-ESTIM-SEED-1). Thor went to R10-BEV's relaunch at the stop. |

## 25. nt-r10s3h-s0 — R10-H, A1X-C's continuation with the live L8 hierarchy (TGP goal feed, strategic labels, uplink gradient; refcv10 S3) [NAVSIM navtrain · ONE SEED · TRAINED to the planned stop 21,837 · READ 2026-12-20: below A1X-C, guards fail; mechanism LOAD-BEARING]

### nt-r10s3h-s0 — ■ TRAINED 2026-12-19T09:25Z to 2026-12-20 ~09:30Z on Thor, launched by the launch gate's PASS token; reads 2026-12-20 (MM 4a3d05)

| field | value |
|---|---|
| **Status** | ■ TRAINED to `--stop-at-step 21837` as planned (`summary.json` done true, final_step 21,837, `r10_stop` complete false = the card's stop, not a crash); `zerograd_summary.json` PASS (896 registered, 875 trained, 0 untrained). Wall clock ~24.2 h from `elapsed_s`; pace 9.13 to 9.33 s/step (training-watch artifact). |
| **Design** | A1 resumed from its own step-12,478 state (`--init-from .../wiseft/ckpt_mod2/ckpt_wiseft_mod2_DEC.pt`, "resumed hier at step 12478"), A1X-C's 24,956-step schedule, plus the S3 levers: `--r10-hier-feed live --uplink-grad on --r10-tgp --w-r10-tgp 0.5 --r10-tgp-t 4.0 --r10-tgp-tf 1.0,0.5 --r10-tgp-drop 0.1 --r10-man-tf 0.5,0.25 --r10-strategic-tac --r10-str-labels <md5 18b3d237> --w-r10-str 0.1 --grad-share-terms tac_v6,map_hires,r10_tgp`. No S2 lever admitted (D-S3-FINAL-1). Card `2026-12-11-r10s3-prereg/PREREG_R10S3.md` (sealed d766263e). |
| **Gate** | `PASS_a2ebcc5f3312.json`, commit `a2ebcc5f3312ebe90a77a4a77069d001b51f89c4`, profile `r10s3-h`; cost cap 10.5 s/step (PI 2026-12-15 "Yes, up to 10.5"). |
| **Mechanism (MEASURED, navtrain sample 2,089 tokens, both inference seeds)** | OWN 90.156 / 90.063; K-SHUF minus OWN -21.48 [-24.11, -18.50] / -20.65 [-23.17, -17.76] = LOAD-BEARING (A1 on the same sample: -11.06 / -10.41); O-TGP4 (GT 4 s pose fed, T0 ceiling) +1.349 / +1.197; PREREG sec. 2.3 stop rule NOT fired. `results/mech_r10s3h_s0_2026-12-20/XTAC_VERDICT.json`; GOALS `D-R10S3-MECH-READ-1`. |
| **Navtest read (MEASURED, T1-family, NAVSIM v1.1 PDMS x100, both reads on Thor, EMA 21,837, paired log-cluster bootstrap B 2000)** | PDMS **83.815 / 83.691** (inference seeds 0 / 1) vs A1X-C 84.079 / 84.030: **-0.265** (log CI [-0.576, +0.071], drive [-0.598, +0.048]) / **-0.339** (log [-0.679, +0.023], drive [-0.627, -0.048]); not separated at log level. R10-DD D-b FAILS. Metric guard fails (TTC -0.47 / -0.46, EP -0.33 / -0.37 separated worse). CAP guard fails: cap2_left -7.22 / -5.87 (n 64), cap2_any -2.48 / -2.61 (n 223), cap5_c_stopped_queue -0.98 / -1.53 (n 1,607). Families: longitudinal none separated; lateral cross-track better; tactical lon-decision correct worse (-0.004 / -0.006); strategic and distance-keeping UNAVAILABLE on the bridge. F_inf (A1X-C, Thor) 0.0495. Reader outcome BESIDE-ONLY (an arm read is not a HIER-1 verdict: that needs the H - F cells of both training seeds). Raw: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10s3-thor-read/results/navtest_r10s3h_s0_2026-12-20/R10_R10S3H_S0_VERDICT.json` (md5 43c37152); every separated-worse row in `worse_rows_and_families.txt`. GOALS `D-R10S3H-NAVTEST-READ-1`. ⚠ The verdict's tier string says "backend B_POD": hard-coded in the reader; both reads ran on Thor. |
| **Convergence-guard inputs (MEASURED, navtrain sample)** | 18,717: 90.113 / 89.722; 21,837: 90.156 / 90.063; rise +0.043 / +0.342; sample F_inf 0.242. The guard compares R10-F's rise with this (card sec. 3.2): not decidable until R10-F s0. |
| **Location** | Thor `/home/nvidia/r8ns/nt/runs/nt-r10s3h-s0/` (EMA 18,717 and 21,837 kept until the HIER-1 verdict, card sec. 2.4). NOT yet banked on HF. |
| **One seed** | H-ESTIM-SEED-1: a lever effect needs the seed-1 replicate; no claim here is a lever effect. |

## 26. nt-r10rl-s0 — R10-RL, reinforcement fine-tuning of A1X-C's plan generator (refcv10 L6, PREREG_R10RL) [NAVSIM navtrain · ONE SEED · TRAINED 1,422 updates · STAGE-2 READ 2026-12-21: ADVERSE]

### nt-r10rl-s0 — ■ TRAINED (launch-gate PASS, profile r10rl, commit d3e50e9a); offline stage-2 read 2026-12-21: ADVERSE; navtest not run (MM 4a3d05)

| | |
|---|---|
| **Status** | ■ TRAINED to update **1,422** of 1,422 (`summary.json` done true; supervisor done-marker 2026-12-21T02:18:54Z; started 2026-12-20T15:33:33Z). Halt record `{"halted": false, "update": 1422}`. Zero-gradient gate **PASS** (34 registered, 34 trained). **Stage-2 outcome ADVERSE** (GOALS `D-R10RL-S2-READ-1`). |
| **Design** | `PREREG_R10RL_DRAFT.md` (sealed v2.1): RL on A1X-C EMA 21,837's plan generator (the `gen` split, a frozen rank copy: PI ruling D-R10RL-PI-Q2-1), the five DDv2 departures (D-R10RL-PI-Q3-1), one epoch of the pool, halt rules K1-K6 and pace, in-run probes every 284 updates. |
| **Gate** | `PASS_d3e50e9a3666.json` (Thor `/home/nvidia/r8ns/nt/r10rl_kit/a5da9bdec533/gate/`), profile `r10rl`, launch-gate verify MATCH 2026-12-20T15:33:45Z (host thor6). History: GOALS `D-R10RL-THORWIRE-1`, `D-R10RL-FILLFINAL-1`, `D-R10RL-EVOFIX-1`. |
| **Pace and dose (MEASURED)** | `update_s` 25.7 s at the last update (64 clips; micro-step median 6.1 s); about 10.75 h wall for the run including the in-run probes. Dose: chain reward 0.7492 -> 0.7707 (first vs last tenth of 1,422 updates) = **+2.15 points**, bar +1.0: pass. |
| **Location** | Thor `/home/nvidia/r8ns/nt/runs/nt-r10rl-s0/`: `ckpt.pt` (md5 ebecc732…, 454,085,608 B) and the read checkpoint `probe_1422/ckpt_ema_1422.pt` (md5 4182d28e…, 415,838,506 B). Banked on HF (private): `Sayood/tanitad-nt-thor-runs`, `runs/nt-r10rl-s0_d3e50e9a/` -- `ckpt.pt`, all five probe EMAs and the five probe dumps, each with HF sha256 = Thor sha256 (2026-12-21). **Corrected 2026-12-22:** this row first said "Thor only: not yet banked on HF", written without checking the backup log. |
| **Result (offline stage 2, MEASURED 2026-12-21, NAVSIM v1.1 PDMS x100, non-reactive open loop; reader stamp "T0-style open-loop", families T1-family; comparator A1X-C on Thor)** | Pick RL - base, log CI: hold (RL-HOLD, 3,968 tokens / 108 logs never trained on) **+2.138 [+1.609, +2.701]** and **+2.032 [+1.479, +2.601]** (inference seeds 0 / 1); sample (navtrain, 2,089 / 30 logs) +1.308 [+0.442, +2.322] / +2.014 [+1.195, +2.818]. A1X-C pick 87.41 / 87.47 (hold), 90.44 / 90.07 (sample). Sub-scores: TTC +2.4 to +4.6, NC +0.9 to +1.1, DAC +0.5 to +1.6; **EP separated worse on the sample set (-1.39, -0.88)**, not on hold (+0.31, +0.19). Clause 4 fails -> **ADVERSE**. Record `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10rl-design/results/stage2/read_r10rl_s2_fix3b.json` (sha256 3ec40985…). One training seed (H-ESTIM-SEED-1). |
| **Families (same read)** | LONGITUDINAL target-speed error 4.82 -> 4.00 m/s (hold s0, better); distance keeping quotable (frame check PASS, max residual 1.85e-6 m): +1.25 m min headway, +0.33 s min time gap (hold s0). LATERAL cross-track 2.82 -> 2.20 m, heading, yaw rate better; curvature error worse in all four cells (+0.0004 to +0.0008 1/m). TACTICAL lateral decision accuracy 89.24 -> 88.33 % on hold s1 (worse), otherwise not separated. STRATEGIC goal end-point error 9.60 -> 8.08 m (hold s0, better); turn-command adherence worse on the sample (-0.037). Full table `.../results/stage2/families_table.txt`. |
| **Families, CORRECTED 2026-12-23 (`D-R10RL-PLANGRID-1`)** | The row above was read on the wrong time grid and is **withdrawn**. Corrected (same dumps): LONGITUDINAL target-speed error 0.67 -> 0.73 / 0.68 -> 0.73 m/s on the sample (worse), 0.70 -> 0.72 on hold (ns); distance keeping +0.49 to +0.55 m min headway, +0.12 to +0.15 s min time gap. LATERAL yaw rate and curvature worse in all four cells, heading worse on sample s0 and hold s0, cross-track ns. TACTICAL longitudinal decision better on sample s0, the rest ns. STRATEGIC goal end-point error worse in all four cells (hold s0 1.63 -> 1.67 m); turn-command adherence worse on hold s1 (-0.013). `.../results/plan_grid_fix/`. |
| **Next** | Card sec. 7 ADVERSE: "rows to the PI. Next: a veto-only arm, a quarter epoch (H-RL-VETO-1)". Training: needs the PI's permission under the 2026-12-21 power pause. |

## 27. nt-r10rl-veto-s0 — R10-RL with the veto alone, a quarter epoch (refcv10 L6, PREREG_R10RL_VETO) [NAVSIM navtrain · ONE SEED · TRAINED 356 updates · STAGE-2 READ 2026-12-23: OFFLINE-PASS, margin 0.014]

### nt-r10rl-veto-s0 — ■ TRAINED (launch-gate PASS, profile r10rl-veto, commit b941030d); offline stage-2 read 2026-12-23: OFFLINE-PASS; navtest not run (MM 4a3d05)

> **UPDATE 2026-12-23 (later the same day): navtest READ, verdict PASS on the sealed bar, 85.19 / 85.04 (`D-R10RL-VETO-NAVTEST-1`). The "navtest not run" in the headings of this section is superseded.**

| | |
|---|---|
| **Status** | ■ TRAINED to update **356** of 356 (`summary.json` done true; supervisor done-marker 2026-12-23T04:50:04Z; started 2026-12-23T01:40:01Z). Halt record `{"halted": false, "update": 356}`. Zero-gradient gate **PASS**. |
| **Design** | `PREREG_R10RL_VETO.md`: s0's arm (section 26) with `--r10-rl-veto-only` (advantage exactly 0, or -1 where NC, DAC or TTC < 1; no positive part) and 356 updates, probes every fifth. Start: A1X-C EMA 21,837. |
| **Gate** | `PASS_b941030da7dc.json` (8 of 8 checks; Thor `/home/nvidia/r8ns/nt/r10rl_kit/b941030da7dc/gate/`, git `.../results/gate_b941030da7dc/`), launch verify MATCH 2026-12-23T01:40:00Z. |
| **Pace and dose (MEASURED)** | micro-step median 6.23 s; 10,849 s wall including the five probes. Chain reward 0.7456 to 0.7697 (first vs last 36 updates) = **+2.41 points**, bar +1.0: pass. Update 1 equals s0's (reward 0.7513, vetoed share 0.2365). |
| **Location** | Thor `/home/nvidia/r8ns/nt/runs/nt-r10rl-veto-s0/`: read checkpoint `probe_356/ckpt_ema_356.pt` (sha256 2b53f740…, 415,838,506 B), `ckpt.pt` (sha256 c3a75a60…, 453,978,984 B). Banked on HF (private) `Sayood/tanitad-nt-thor-runs`, `runs/nt-r10rl-veto-s0_b941030d/`, 30 files, each HF hash = Thor hash (2026-12-23). The mid-run EMAs (71, 142, 214, 285) are on Thor only. |
| **Result (offline stage 2, MEASURED 2026-12-23, NAVSIM v1.1 PDMS x100, non-reactive open loop; reader stamp "T0-style open-loop", families T1-family; comparator A1X-C on Thor)** | Pick RL - base, log CI: hold (3,968 tokens / 108 logs never trained on) **+1.083 [+0.727, +1.456]** and **+0.945 [+0.580, +1.313]** (inference seeds 0 / 1), seed mean +1.0136 [+0.709, +1.320]; sample (2,089 / 30 logs) +1.039 [+0.456, +1.624] / +1.176 [+0.486, +1.780]. Scores 88.49 / 88.42 (hold), 91.48 / 91.25 (sample). TTC +1.3 to +2.6, NC +0.5 to +0.6, DAC +0.4 to +1.0; EP not separated (-0.54, -0.42, -0.03, -0.18). **OFFLINE-PASS**, by 0.014 on clause 1. Record `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10rl-design/results/stage2_veto/`, GOALS `D-R10RL-VETO-READ-1`. |
| **Families (same read, hold s0)** | LONGITUDINAL target-speed error 4.82 -> 4.00 m/s; distance keeping +0.84 m min headway, +0.23 s min time gap (frame check PASS). LATERAL cross-track 2.82 -> 2.42 m, heading and yaw rate better; curvature error worse (+0.0002 1/m, three of four cells). TACTICAL lateral decision 88.99 -> 89.57 %. STRATEGIC goal end-point error 9.60 -> 8.40 m; turn-command adherence worse on sample seed 0 (-0.019). |
| **Families, CORRECTED 2026-12-23 (`D-R10RL-PLANGRID-1`)** | The row above was read on the wrong time grid and is **withdrawn**. Corrected (same dumps): target speed (hold s0 0.70 -> 0.70 m/s), cross-track (0.52 -> 0.52 m), heading, yaw rate, both decisions and turn-command adherence not separated in any cell; curvature worse in 2 of 4 cells (at most 0.0001 1/m); goal end-point error worse on the sample (1.51 -> 1.55, 1.52 -> 1.57 m), ns on hold (1.63 -> 1.64); distance keeping +0.28 to +0.31 m min headway, +0.07 to +0.09 s min time gap in all cells. 4 s path length over the human's 1.033 -> 1.000 (hold s0). `.../results/plan_grid_fix/`. |
| **Result (navtest, stage 3, MEASURED 2026-12-23, NAVSIM v1.1 PDMS x100, non-reactive open loop, T1-family; comparator A1X-C on Thor)** | **85.1862 / 85.0446** (inference seeds 0 / 1) against 84.0794 / 84.0299: **+1.107 [+0.808, +1.420]** and **+1.015 [+0.740, +1.320]** (paired log-cluster, 136 logs), mean +1.0608, bar 1.0. NC 97.76 / 97.74, DAC 94.15 / 94.00, TTC 93.77 / 93.87 (all separated better), EP 79.15 / 78.96 (ns). **PASS** (LEVER-PASS and OFFLINE-PASS), one training seed. EP on scenes both arms drive cleanly -1.3 points (separated, post-hoc). Record `.../results/stage3_veto/`, GOALS `D-R10RL-VETO-NAVTEST-1`. |
| **Families (navtest, seeds 0 / 1)** | LONGITUDINAL target-speed error 0.768 -> 0.779 / 0.765 -> 0.776 m/s (worse); min headway +0.27 / +0.27 m, min time gap +0.074 / +0.076 s. LATERAL cross-track 0.629 -> 0.627 m, heading, yaw rate, curvature ns. TACTICAL lateral decision 90.7 %, longitudinal 98.9 %, ns. STRATEGIC goal end-point error 1.781 -> 1.805 m at both seeds (worse); turn-command adherence 0.894 -> 0.891 (ns) / 0.896 -> 0.889 (worse). |
| **Next** | Card section 6, OFFLINE-PASS: navtest at both inference seeds, then the same arm at training seed 1. Both need the PI's go (power pause 2026-12-21). |
| **Next (2026-12-23, after navtest)** | The same arm at training seed 1, then the shuffled-label arm. Both need the PI's go. |

## 28. HAct A0, A1, B0, B1, X0 — plan scorer with (A) and without (B) an imagined future on the refcv10 planner (H-V8F-WMSCORE-1) [NAVSIM navtrain · 2 + 2 + 1 seeds · TRAINED 7,860 steps · READ 2026-12-24: HACT-FAIL]

### HAct — ■ TRAINED (launch-gate PASS for each run, commit fe18671e); held-out read 2026-12-24: HACT-FAIL; navtest not read

| | |
|---|---|
| **Status** | ■ TRAINED, 7,860 of 7,860 steps each (`summary.json` done true). 13,568,416 trainable parameters (A), 7,231,584 (B, X). Optimiser census: every tensor moved. Not adopted. |
| **Design** | `SPEC_HACT.md`, `PREREG_HACT.md` (sealed cf32b149…), `IMPL_CHOICES_HACT.md`. Base planner: section 27, `ckpt_ema_356.pt`, frozen. Image encoder DINOv3-L, frozen, 4 x 10 cells. 25,163 training scenes of 305 logs, 10 passes, batch 32. |
| **Pace (MEASURED, Thor)** | A 0.697 s per step, 91 min per run; B and X 0.190 s per step, 25 min per run. |
| **Result (MEASURED, NAVSIM v1.1 PDMS, open loop, non-reactive; paired log bootstrap, B 2,000)** | R1 (2,089 scenes, 30 logs): planner 91.37; A 92.21 / 92.18; B 92.07 / 92.02; X 90.18. A minus planner **+0.83 [+0.10, +1.75]** (bar +1.0). R2 (7,999 scenes, 90 logs): planner 87.73; A 89.66 / 89.83; B 89.66 / 89.51. A minus B **+0.16 [-0.13, +0.48]** (bar +0.5). |
| **Families (R1)** | LONGITUDINAL target-speed error 0.68 m/s, worse by 0.14 to 0.17 (A); headway to the lead +0.17 to +0.18 m. LATERAL cross-track, yaw rate, curvature separated worse in all cells. TACTICAL lateral manoeuvre agreement worse by 1.3 to 1.8 points (A). STRATEGIC end-point error 1.55 m, worse by 0.29 to 0.34 (A); turn command not separated. |
| **Location** | Thor `/home/nvidia/hact/runs/{A0,A1,B0,B1,X0}/final.pt` (sha256 5640ff74…, 3c5c31b0…, 71cd7568…, 9700320b…, 351a86b3…), about 109 MB each. Not on HF. |
| **Next** | `H-HACT-VIEW-1`; needs the PI's go. |

## 29. HAct V0, V1 — plan scorer without imagination, 8 x 20 image cells, on the refcv10 planner (H-HACT-VIEW-1) [NAVSIM navtrain · 2 seeds · TRAINED 7,860 steps · READ 2026-12-24: VIEW-FAIL]

### HAct V — ■ TRAINED (launch-gate PASS for each run, commit 371d0f15); held-out read 2026-12-24: VIEW-FAIL; navtest not read

| | |
|---|---|
| **Status** | ■ TRAINED, 7,860 of 7,860 steps each (`summary.json` done true). 7,285,344 trainable parameters. Optimiser census: 211 tensors, every one moved. Not adopted. |
| **Design** | Arm B of section 28 with one value changed: `--grid 8x20`. `PREREG_HACT_VIEW.md` (sealed ee8629bc…). Same 25,163 training scenes, 10 passes, batch 32. |
| **Pace (MEASURED, Thor)** | 0.50 s per step, 66 min per run. |
| **Result (MEASURED, NAVSIM v1.1 PDMS, open loop, non-reactive; paired log bootstrap, B 2,000)** | R1 (2,089 scenes, 30 logs): planner 91.37; V 91.84 / 92.26; V minus planner **+0.69 [-0.05, +1.65]** (bar +1.0). R2 (7,999 scenes, 90 logs): planner 87.73; V 89.80 / 89.64; V minus B **+0.13 [-0.13, +0.40]** (bar +0.5). |
| **Families (R1)** | LONGITUDINAL target-speed error worse by 0.14 to 0.17 m/s; headway to the lead +0.08 to +0.15 m. LATERAL cross-track, yaw rate, curvature separated worse in all cells, heading in 1 of 4. TACTICAL lateral manoeuvre agreement worse by 1.9 to 2.2 points. STRATEGIC end-point error worse by 0.28 to 0.35 m; turn command not separated. |
| **Location** | Thor `/home/nvidia/hact/runs/{V0,V1}/final.pt` (sha256 dba52c46…, 25aa3922…). Not on HF. |
| **Next** | `H-HACT-PATH-1`; needs the PI's go. |

## 30. HAct P0, P1, PL0, PL1 — plan scorer that reads the image along each plan's path, on the refcv10 planner (H-HACT-PATH-1) [NAVSIM navtrain · 2 + 2 seeds · TRAINED 7,860 steps · READ 2026-12-25: PATH-PASS]

### HAct P and PL — ■ TRAINED (launch-gate PASS for each run, commit 35faff51); held-out read 2026-12-25: PATH-PASS; navtest not read

| | |
|---|---|
| **Status** | ■ TRAINED, 7,860 of 7,860 steps each. 7,519,584 trainable parameters, encoder (DINOv3-L) frozen. Optimiser census: 229 tensors, every one moved. PL is the arm carried on; not adopted before a read on new drives. |
| **Design** | P: arm B of section 28 plus `--path 26x64` (encoder patches, 96 numbers each, read at the plan's front bumper; operative 0.5 to 2 s, tactical 0.5 to 6 s, strategic 4.5 to 6 s). PL: P plus `--w-reg 0.0013` (inverse dynamics, state spread, action spread). `PREREG_HACT_PATH.md` (sealed d36bc781…). 25,163 training scenes, 10 passes, batch 32. No imagination. |
| **Pace (MEASURED, Thor)** | 0.20 s per step, 27 min per run. Image features 36 min once. |
| **Result (MEASURED, NAVSIM v1.1 PDMS, open loop, non-reactive; paired log bootstrap, B 2,000)** | R1 (2,089 scenes, 30 logs): planner 91.37; P 94.21 / 93.92, PL 93.81 / 94.20; P minus planner **+2.70 [+1.80, +3.74]**, PL minus planner **+2.64 [+1.87, +3.65]** (bar +1.0). R2 (7,999 scenes, 90 logs; the planner was trained on it): planner 87.73; P 92.35 / 92.30, PL 92.70 / 92.80; P minus B **+2.74 [+2.09, +3.54]** (bar +0.5); PL minus P +0.43 [+0.19, +0.66]. |
| **Families (R1, PL)** | LONGITUDINAL target-speed error worse by 0.14 to 0.18 m/s; time gap after 2 s shorter by 0.29 to 0.41 s; smallest headway, time gap and time to collision not separated. LATERAL cross-track (0.09 to 0.12 m), yaw rate, curvature separated worse in all cells, heading not. TACTICAL lateral manoeuvre agreement worse by 2.3 to 2.8 points. STRATEGIC end-point error worse by 0.35 to 0.40 m; turn command not separated. |
| **Limits** | R1 is all Las Vegas, median 0.4 m to a training scene of HAct. R1 and R2 read before. |
| **Location** | Thor `/home/nvidia/hact/runs/{P0,P1,PL0,PL1}/final.pt` (sha256 eb9d5193…, 18ce0e43…, 4c5a0c93…, a46b5780…). Not on HF. |
| **Next** | `H-HACT-NAVTEST-1`; needs the PI's go. |

## 31. HAct PL0, PL1 on navtest — adopted plan scorer on the refcv10 planner (H-HACT-NAVTEST-1) [NAVSIM navtest · 2 training x 2 inference seeds · READ 2026-12-25: NAVTEST-PASS]

### HAct PL — ■ ADOPTED as plan scorer (weights of section 30, no further training)

| | |
|---|---|
| **Status** | ■ Read once on navtest, 2026-12-25, code 87d50c66, card `PREREG_HACT_NAVTEST.md` (sealed 951102bf…). Adopted. |
| **Result (MEASURED, NAVSIM v1.1 PDMS, official devkit, open loop, non-reactive; 12,146 scenes, 136 logs)** | Planner alone (section 27) 85.19 / 85.04; with PL **89.79 / 89.75** (PL0, inference seeds 0 / 1), **89.70 / 89.75** (PL1), mean **89.74**. PL minus planner **+4.63 [+3.87, +5.48]** (paired log bootstrap, B 2,000). NC 98.49, DAC 97.42, TTC 95.44, EP 83.94, C 99.99. P 89.57, B 86.70. |
| **Families** | LONGITUDINAL target-speed error worse by 0.29 to 0.32 m/s; time gap after 2 s shorter by 0.34 to 0.43 s; smallest headway and time to collision larger. LATERAL cross-track (0.20 to 0.21 m), heading (1.2 to 1.6 degrees), yaw rate, curvature separated worse in all cells. TACTICAL lateral manoeuvre agreement worse by 1.4 to 1.7 points. STRATEGIC turn command followed less often by 2.9 to 3.3 points (planner 89.1 %), end-point error worse by 0.67 to 0.71 m. |
| **Limits** | Driving direction compliance 97.46 to 96.51 (not in the score). One planner training run. No imagination. |
| **Size** | 414 M weights: planner 103.8 M, DINOv3-L 303.1 M frozen, HAct 7.5 M trainable. Above the 300 M aim. |
| **Location** | Thor `/home/nvidia/hact/runs/{PL0,PL1}/final.pt` (sha256 4c5a0c93…, a46b5780…). Devkit rows: Thor `/home/nvidia/hact/work_nt/official/`. Not on HF. |
| **Next** | `H-HACT-IMAGINE-1`; needs the PI's go. |

## 32. HAct 2 Tf0 — ground map and world model on three clocks, adopted plan scorer on the refcv10 planner (H-HACT2-1, H-HACT2-9) [NAVSIM navtest · 1 training x 2 inference seeds · READ 2026-12-27: BAR 4 PASS]

### HAct 2 Tf0 — ■ TRAINED (launch-gate PASS, commit 1b5ed285), ADOPTED as plan scorer in place of PL (section 31)

| | |
|---|---|
| **Status** | ■ Read once on navtest, 2026-12-27, cards `PREREG_HACT2.md` (sealed e168bd8e…) and `PREREG_HACT2I.md`. Adopted. |
| **Result (MEASURED, NAVSIM v1.1 PDMS, official devkit, open loop, non-reactive; 12,146 scenes, 136 logs)** | **92.12** (92.13 / 92.11, inference seeds 0 / 1). Minus PL **+2.37 [+1.84, +2.92]**, minus the planner **+7.00 [+5.98, +8.01]** (paired log bootstrap, B 2,000). NC 99.11, DAC 98.20, TTC 96.44, EP 87.50, C 100. Goal 95: 2.88 short. On D (8,424 scenes) 94.17, on R1 95.78. |
| **Families** (against the logged human) | STRATEGIC turn command followed in turns +8.6 / +9.1 points over PL, end point 0.36 m closer than PL, 0.31 to 0.32 m further off than the planner. LONGITUDINAL speed error 0.14 m/s smaller than PL, 0.15 to 0.16 larger than the planner; room to the road user ahead smaller than PL (nearest gap -0.27 m). LATERAL better than PL in all four rows, worse than the planner in cross-track (0.09 to 0.10 m), yaw rate, curvature. TACTICAL lateral manoeuvre +1.5 points over PL. |
| **Design** | Planner of section 27 frozen, 149 plans. DINOv3 ViT-L up to block 14 with learned corrections of rank 32 in its last 8 blocks; pictures now and 0.5 s ago; ground map 40 x 24; world model per level (operative 0.5 s, tactical 1 s, strategic 2 s steps); the levels speak only through predicted parts of the score. 82,977 recorded scenes, 3 + 2 passes, batch 32. |
| **Limits** | One training seed. That imagining the future or having three levels causes the gain is not shown (`RESULTS_HACT2B.md`). Open loop. |
| **Size** | 293 M weights: planner 103.8 M, encoder up to block 14 177 M, HAct 2 with corrections 11.7 M. Under the 300 M aim. |
| **Location** | Thor `/home/nvidia/hact/runs2/Tf0/final.pt` (sha256 ebe40420…), second copy on the dev box. Not on HF. Devkit rows: Thor `/home/nvidia/hact/work_nt/official2/`. |
| **Next** | `H-HACT2-11`, `H-HACT2-10` (simulated scenes); progress. |

### 32.1 What Tf0 puts out, and how far it reaches (MEASURED 2026-12-27, open loop, 1 training seed; `HACT2_OUTPUT_INTERFACES.md`)

| | |
|---|---|
| **Horizons as taught** | operative 0.5 s steps to 2 s; tactical 1 s steps, map to 6 s, dangers to 4 s; strategic 2 s steps to **6 s** (its step at 8 s is neither taught nor read). The PI's strategic band is 6 to 30 s: not met. |
| **Goals** | one per level: x, y, speed, stop, at 6 s (strategic), 4 s (tactical), 2 s (operative). Off from the driven place by 3.21 m [2.86, 3.58], 1.53 m [1.38, 1.67], 0.46 m [0.42, 0.50]; straight on at the present speed 14.96, 7.22, 1.88 m (271 scenes of all 136 navtest recordings, interval over recordings). |
| **Do they steer** | Handed down yes (another scene's strategic goal moves the tactical one by 0.59 of its shift), but the length of the picked plan follows a foreign goal by only 0.05 to 0.06. A foreign strategic or tactical goal costs 4.7 [2.4, 7.3] or 5.4 [2.7, 8.3] points. |
| **Not put out** | a named manoeuvre, a route, lights, anything beyond 6 s. The turn command is an input. |
| **Plans** | 149 stored, 117 of them carry a planner score and can be picked. |
| **Map** | the head's number q stands for the chance q / (3 - 2 q); it means something only inside the camera's 120 degrees. |

## 33. HAct 2 Tf0 with its own plans on navtest (H-HACT2-20) [NAVSIM navtest · 1 training · READ 2026-12-28: P HOLDS, B IS BETTER]

The same weights as section 32 (`runs2/Tf0/final.pt`, sha256 ebe40420…), nothing trained. Official NAVSIM v1.1 devkit, 12,146 scenes, 136 logs, open loop, paired bootstrap over logs, B 2,000. Card `PREREG_HACT2U.md`, result `RESULTS_HACT2U.md`, raw `read/H2_NAVTEST_FREE.{txt,json}`, all in `TanitAD Research Lab/Architecture & Inference/Research/2026-12-24-hact/`.

| | PDMS | NC | DAC | TTC | C | EP | direction | turn command |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **P: 298 own plans, no planner, price 1.2 on its doubt** | **93.10** | 99.02 | 98.23 | 96.90 | 99.93 | 89.44 | 97.09 | 94.38 |
| **B: those and the planner's 149, no ranking of the planner, step price 0.006** (mean of 93.35 and 93.29) | **93.32** | 99.26 | 98.42 | 97.24 | 99.99 | 89.23 | 97.75 | 96.22 |
| Tf0 as adopted (section 32) | 92.12 | 99.11 | 98.21 | 96.44 | 100 | 87.50 | 97.66 | 94.63 |

* P minus adopted +0.98 [+0.55, +1.42]; B minus adopted +1.20 [+0.89, +1.55]; B minus P +0.22 [-0.04, +0.51].
* Separated worse, P: traffic direction -0.57, comfort -0.07, all four families against the human's drive (end point 1.71 m, speed 0.72 m/s, cross-track 0.44 m, lateral manoeuvre 2.8 points). B: end point 0.62 m, speed 0.22 m/s, cross-track 0.17 m, yaw rate, curvature, lateral manoeuvre 1.3 points.
* **Status:** the adopted form stays section 32 until the PI decides; the choice between P, B and the adopted form is a change of the architecture.
* **Size of P:** about 189 M weights in use (encoder up to block 14 177 M, HAct 2 with corrections 11.7 M).
