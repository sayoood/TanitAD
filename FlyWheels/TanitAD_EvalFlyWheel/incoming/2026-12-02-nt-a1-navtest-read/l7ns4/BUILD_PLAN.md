# BUILD PLAN: L7-NS-4, the trained selection head on A1 (DRAFT; nothing built, nothing run)

Companion of `PREREG_L7NS4_TRAINHEAD.md` (DRAFT, unsealed). Drafted 2026-12-04 by a design agent. Repo paths are on branch
`agent/arch-inf-20260803` at mirror tip `2d3ef840`. `PKG` = `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read`.
All new package code goes to `PKG/l7ns4/`; the gate module goes to `stack/scripts/`. Every step below that runs longer than
~4 min is a detached job that writes a `HANDOFF.md`; no agent waits on it.

## 0. Order of work (a priority order; the arrows are real dependencies)

```
W1 code A (CPU)  --->  W3 gate A (CPU mint)  --->  W4 train/read A (minutes)  --->  A verdict
W2 mask re-dump (GPU <= 1 h) ---^                                                       |
W5 bank extension 15,000 tokens (CPU ~19 h + GPU ~1 h, pod) --------------------------+  v
W6 code B + scene cache (GPU ~1.7 h) ---> W7 gate B (CPU mint) ---> W8 train B (GPU units) ---> W9 read B
                                                                     W10 navtest (once, after the sealed amendment)
```
W1, W2, W5 and W6's code start in parallel. W5 is the long pole (label CPU); start it first.

## 1. Code to write

| file | what | reuses (unchanged, by blob) |
|---|---|---|
| `PKG/l7ns4/code/fan_dump_mask.py` | wraps `PKG/l7ns1/code/fan_dump_q.py` and adds `ceil_keep`, `r8_emit_keep` to the dumped keys (both are in the model output dict: `refc.py:4044`, `:4081`). New in-roll invariant **I5**: argmax of `sel_score` over `reach_keep & ceil_keep & r8_emit_keep` == `sel_idx`, aborting on the first token that disagrees. A missing key = REFUSED (never a silent all-true mask). | `fanhead/code/fan_dump.py` (I1-I4), `l7ns1/code/fan_dump_q.py` (the q tap, Q1 form) |
| `PKG/l7ns4/code/l7ns4_data.py` | loads fan + q + masks + per-candidate score npz into `[T, 149, ...]` arrays; survivors; top-K by `sel_score` among survivors (K 16 pick, 32 train); labels `[T, 149, 6]` (nc, dac, ttc, c, ep, ddc) + pdms; the 407 features through L7-NS-3's builder; folds (log rank mod 5); `sattolo_labels(seed)`; C-FOLD asserts. Never opens a metric cache (C-LEAKIN). | `l7ns3/code/l7ns3_bankcv.py` (`build_X32`, fold rule), `l7ns2/code/l7ns2_rerank.py` loader |
| `PKG/l7ns4/code/l7ns4_head.py` | `SubTermHead` (sec. 6.1 shape), `expected_pdms(p)` (NC x DAC x (5 TTC + 2 C + 5 EP) / 12), `pick(S, sel_score, survivors, K=16, m)` (ties -> better sel_score rank; m = inf -> own), `qfl(logits, target, gamma=2)`; a frozen `@dataclass(slots=True)` config that refuses unknown keys (G-HYG). | REFe qfl form (H-REFE-LEVEL2-1) re-implemented and pinned by a numeric test |
| `PKG/l7ns4/code/l7ns4_train_a.py` | Stage A trainer: nested CV (outer 5 x inner 4), arms A-SUB / A-PDMS / A-RED, seeds 0/1, saved epochs; writes `models/`, `oof_*.npz`, `cv_select.json`, `run_record.json` (argv, sha256 of every input). Every lever is an explicit flag with NO enabling default (`--w-term` per term, `--k-pick 16`, `--k-train 32`, `--m-grid 0,0.02,0.05`). | - |
| `PKG/l7ns4/code/l7ns4_read.py` | the reader: G, CIs (`fan_headroom.bootstrap_H`, B 2000 seed 0), floors, guard, the sec. 9 outcome table, the L7-NS-3 HGB paired comparator, controls -> `L7NS4A_VERDICT.json` / `L7NS4B_VERDICT.json`; refuses to draw an outcome while any control is missing or FAILED. | `fanhead/code/fan_headroom.py`, `l7ns2/devfam/paired_families_navsim.py` (families) |
| `PKG/l7ns4/code/scene_cache.py` | Stage B: loads A1 through `refcv8_bridge.load_refcv8` (strict load, G-DVB, premises), forward hooks on the emitting decoder pass capturing its exact inputs (trunk tokens `kv`, `cond`, agents / pad, BEV map, waypoint index, time token, r8 `phi`), fp16 shards per 100 tokens + an index; **REPLAY control**: A1's own frozen layers on the cached inputs reproduce the dumped q (<= 1e-5). | `fanhead/code/fan_dump.py` tap pattern |
| `PKG/l7ns4/code/score_dec.py` | builds `score_dec` = `copy.deepcopy` of the pinned emitting-pass modules of the loaded A1 (list pinned in B0), `requires_grad` on the copy only; `forward(cache, x_emitted)` = one conf-only pass on the EMITTED waypoints; `forward(cache, x_in)` at step 0 == A1's q (C-STEP0). | `refc.py` decoder layers as built |
| `PKG/l7ns4/code/l7ns4_train_b.py` | Stage B trainer: one cache pass feeds 6 fold/full models per arm (B-s0 + B-RED share passes) with per-model fold masks; units of <= 1 h (`--max-wall-s 3300`), each taking `flock /workspace/locks/gpu.lock` and exiting if `/workspace/locks/PRIORITY_refcv9` exists or another compute app is on the GPU; bit-identical resume (C-RESUME). | REFe `l2_train.py` / `l3_train.py` unit pattern (read, not imported) |
| `PKG/l7ns4/code/l7ns4_bridge_pick.py` | navtest: wrapper in the `gate_knockout.py` / `fan_dump.py` pattern that patches `refcv8_bridge.run_model8` so the emitted `traj` = `anchor_traj[pick]`; with m = inf it must reproduce X2's banked seam bit-exact (C-DET). | `code/gate_knockout.py`, `code/x3_identity_check.py` |
| `PKG/l7ns4/pod/bankx_chain.py` | W5 chain (idempotent stages with markers, the L7-NS-2 `chain.py` shape): pick -> frames -> AgentInputs -> metric cache (<= 3 workers) -> dump (GPU unit) -> score -> coverage (K7 form). | `l7ns2/code/pick_trainbank.py` (seed 1, excludes), `l7ns2/code/v2ep_to_bank.py`, `l7ns2/vendor_r8ns_navtrain/*`, `fanhead/code/fan_headroom.py score` |
| `stack/scripts/l7ns4_gate.py` | `profiles()` -> `l7ns4-a-s0`, `l7ns4-a-s1`, `l7ns4-a-red`, `l7ns4-b-s0red`, `l7ns4-b-s1` (NEW dicts) and `run_checks()` implementing the seven checks for runner `l7ns4` (sec. 4). | REFe `safehead_gate.py` / `l2_gate.py` structure |
| `stack/scripts/launch_gate.py` (patch, ~6 lines) | `import l7ns4_gate as L7G; PROFILES.update(L7G.profiles())`, and in the `run` sub-command (`launch_gate.py:12396`) a dispatch `if prof.get("runner") == "l7ns4": return L7G.run(...)` before the refc-specific checks; the token is written by the gate's existing writer so its binding format is unchanged. | REFe `refe/launch_gate.py:1448-1470`, `:2203` |
| tests | `PKG/l7ns4/tests/` (pure, CPU, fixtures in `tests/_ref/`) + `stack/tests/test_l7ns4_gate.py` (profile pins incl. a fingerprint test proving no existing profile moved; every deliberate-regression arm goes RED). | `PKG/*/tests/conftest.py` pattern |

## 2. Reachability tests (CLAUDE.md "built, tested and unreachable"; each has a zero control and a mutation)

| test | asserts | zero control (must read EXACTLY 0.0) | mutation that must go RED |
|---|---|---|---|
| T-REACH-A | from the real `l7ns4_train_a.py` argv on 20 bank tokens: every `SubTermHead` parameter has a finite non-zero grad after one step, and each of the 5 per-term losses is finite and > 0 | the cached feature tensors are leaves without grad; the DDC output's gradient into the pick is 0 (it is not in `expected_pdms`) | delete the `loss = loss + w * qfl(...)` line of one term -> that term's last-layer row reads 0 -> FAIL; set `--w-term` default to 0 without naming it in the argv -> the argv rule FAILS |
| T-REACH-B | from `l7ns4_train_b.py` on 20 cached tokens: every `score_dec` group and the head get non-zero grad | every A1 parameter: grad exactly 0.0 AND absent from the optimiser state (Adam allocates lazily: the `probe_zerograd3.py` reading, `...2026-09-10-refcv5v2-zerograd-heads/`) | wire `score_dec` to read the CACHED q instead of recomputing it -> `score_dec` grads read 0 -> FAIL |
| T-FLAG | argparse -> config -> model attribute -> forward -> loss term, `file:line` per hop, for `--k-pick`, `--k-train`, `--m-grid`, `--w-term`, `--cand-dropout`, `--lr-dec` | - | remove one hop (e.g. ignore `--k-train` in the loader) -> the G-DVB built-vs-declared row FAILS |
| T-AGG | `expected_pdms` on true sub-scores reproduces bank PDMS within 1e-6 (MEASURED 3.97e-8) | - | swap TTC and EP weights -> FAIL |
| T-PICK | m = inf -> pick = own on every token; pick never leaves the survivors' top-16 | - | drop the survivor mask -> C-MASK agreement falls to <= 0.90 -> FAIL |
| T-STEP0 | `score_dec(x_in)` at step 0 == dumped q (<= 1e-5) | - | permute candidate rows -> FAIL |
| T-PASS | one pass, N models == N runs (bit-identical, 2 steps, 16 tokens; deterministic algorithms, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) | - | a fold model updating on its held-out fold -> FAIL |
| T-RESUME | a unit stopped at step s and resumed equals an uninterrupted run (parameters + optimiser state bit-identical) | - | drop the RNG state from the checkpoint -> FAIL |
| T-LEAKIN | `l7ns4_data` and `scene_cache` import nothing from the scorer / metric-cache modules; features identical with the cache path unreadable | - | add a metric-cache read to the builder -> FAIL |

## 3. Label generation and costs (rates MEASURED; totals ESTIMATED)

* **Stage A needs no new labels:** bank 5,000 x 149 scored (`C:/Users/Admin/l7ns2_work/scores_bank/`, K7 PASS); sample 2,089 x
  149 x 2 seeds scored (pod `/workspace/r8ns/nt/x2x3/fanhead/`, dev-box copy per `results/l7ns2/controls/DEVSAMPLE_coverage.json`).
  It needs only the MASK re-dump (W2): 5,000 bank + 2 x 2,089 sample tokens through `fan_dump_mask.py`. On the dev box the bank
  dump ran 0.511 s/token (`results/l7ns2/controls/GPU_RATE_4060.json`); on the A5000 ~0.25 s/token (4,218 rolls inside a
  17.5-min hold, `results/fanhead_pod/provenance/fanhead_chain.out`). K5 found cross-device fans differ (median 0.010 m), so the
  re-dump runs on the device that made the bank (the DEV BOX, ~1.3 GPU-h at the measured rate, under its shared lock
  `C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock`) and C-FAN demands bit-identity there.
* **Stage B's 15,000 new tokens (W5, pod, `/workspace/l7ns4/`, never inside `/workspace/r8ns`):**

| stage | rate | 15,000 tokens | where |
|---|---|---|---|
| pick 600 logs x 25 (seed 1; excludes the 200 bank, 38 selection-scan and 136 navtest logs; 878 eligible) | - | seconds | any |
| frames: 600 logs' v2ep files (read-only copy) + 600 log pickles | copy volume UNVERIFIED | - | Thor -> pod (see 3.1) |
| v2ep -> frame bank (t0 PNG) | 0.16 s/token (dev-box smoke) | ~0.7 CPU-h | pod |
| AgentInputs export | 0.10 s/token | ~0.4 CPU-h | pod |
| metric cache | 3.12 s/token sequential (dev-box smoke, 20 tokens) | ~13.0 CPU-h (~4.3 h wall at 3 workers) | pod |
| fan + q + masks dump | ~0.25 s/token (A5000) | ~1.0 GPU-h in <= 1 h units | pod |
| per-candidate scoring | 1.17 cpu-s/token (pod, E-NS-HEAD) | ~4.9 CPU-h | pod |
| storage | frames 1,277,952 B/token (MEASURED) + cache 328,064 B/token (MEASURED) + scores | ~25 GB | pod (329 GB free, MEASURED 2026-12-04) |

* **3.1 The frame source is an MM decision (PREREG sec. 15 item 5).** (a) Read-only copy of the 600 logs' v2ep files from Thor's
  `/home/nvidia/r8ns/nt/v2ep_a1` to the pod, exactly as L7-NS-2's S1a did (no GPU, no queue change, network-limited; L7-NS-2
  measured ~2.2 MiB/s for its copy); or (b) a pod-side download of public OpenScene navtrain camera blobs and A1's own frame build
  (`l7ns2/vendor_r8ns_navtrain/build_navtrain_frames.py`), which needs a PI go (REFe Level 3 had one) and a bit-identity check
  against v2ep-decoded frames on 50 tokens before use. Never push data from home (SHARING.md).
* **Pod CPU is the bottleneck:** quota 7.65 cores, memory limit 50 GB (MEASURED); at the read REFe's `l3_train.py` held ~5.5
  cores and 17.3 GB, v8proof ~1 core. W5 runs <= 3 workers and posts its block in `/workspace/SHARING.md` before starting.

## 4. Launch-gate route (the minimal admissible one)

* **Why a new runner and not `refcv8-nt`:** `refcv8-nt` (`stack/scripts/launch_gate.py:1092-1182`) gates `refc_v3_train.py`
  argv (its `trainer` key, `:159`) and pins A1's full recipe as literals; neither L7-NS-4 trainer is `refc_v3_train.py`, and Stage
  B must not retrain A1. The closest stack precedent is `refcv8-mapft` (`:1244-1300`): a freeze-all-but-X route with
  `--init-from` bound by md5, G-LIVE bit identity of every frozen tensor, and the zero-gradient keys required exactly 0.0. The
  closest runner precedent is REFe's head-only trainers (`refe_safehead_*`, `refe_l2_*`, `refe_level3_*`): own module, own
  runner, NEW profile dicts, so no existing fingerprint moves (`refe/launch_gate.py:1448-1470`).
* **The seven checks for runner `l7ns4`** (each with a deliberate-regression arm that must make the gate FAIL):

| check | Stage A | Stage B |
|---|---|---|
| G-HYG | the config dataclass refuses an undeclared attribute | same, plus `score_dec`'s module list is a declared literal |
| G-DVB | every argv lever == the built value (K, train subset, m grid, terms, loss weights, lr, epochs/steps, seeds) | + init md5 0dcb5056cde01233cb43185d52cb0118 (A1 EMA-12,478), copied module names and numel |
| G-LIVE | a real-data smoke on 20 bank tokens: every per-term loss finite, every head group non-zero grad (T-REACH-A); reads s/step | T-REACH-B + T-STEP0 + C-FROZEN on 20 cached tokens; A1 grads exactly 0.0 |
| G-CLOCK | label time: features and labels are of the SAME token and the SAME inference seed (s0) fan; a one-token shift of the label index must FAIL | same, plus the cache shard's token order equals the label order |
| G-EVAL | `l7ns4_read.py`'s loader rebuilds the trained head from its checkpoint and reproduces the trainer's OOF predictions bit-exact | same for `score_dec` + head through `l7ns4_bridge_pick.py` |
| G-CKPT | save / load round trip bit-exact (wall-clock fields excluded from the compared payload: REFe Level 3's first mint failed G-CKPT on a wall-clock field) | same, plus T-RESUME |
| G-SUITE | clean-tree tests, 0 regressions (the pinned split rules unchanged) | same |

* **Token binding:** commit, argv sha256, and the data manifest sha256s (bank tokens, fan, q, masks, score directory listing;
  Stage B adds the cache index and the bank extension's token file). The trainer is started only by the gate's `run` path; a
  trainer launched without a matching token refuses (the trainer re-checks the token's argv sha256 against its own argv).
* **Landing the patch:** `launch_gate.py` is in the gate's own closure, so its blob changes the profile-closure digest. Land
  it only after A1X-C's (`refcv8-nt-x4c`) and E3's tokens are minted and their runs have launched (memory: closure changes void
  bound records). Run the whole `stack/tests/test_launch_gate*.py` set after the patch (memory: pin edits move fingerprints).
* **Stage A exemption (MM decision, PREREG sec. 15 item 4):** L7-NS-0..3 fitted HGB re-rankers on cached features without a
  token. Stage A is the same class (no A1 weight moves). This plan gates it anyway (the PI rule names "a training session");
  exempting it saves ~1 day of gate build for Stage A only.

## 5. Run sequence, with where each job lives

| id | job | machine | budget | done when |
|---|---|---|---|---|
| W1 | code A + tests | dev box, CPU | - | `pytest -q PKG/l7ns4/tests` green; deliberate-regression arms RED |
| W2 | mask re-dump (bank 5,000 + sample 2 x 2,089), C-FAN + C-MASK | dev box GPU under its lock | ~1.3 GPU-h | both controls PASS; masked known values written into the prereg (sec. 15 item 1) |
| W3 | gate A mint (`l7ns4-a-s0/-s1/-red`) | dev box, CPU | ~1 h (ESTIMATED) | PASS tokens |
| -- | **MM seals the prereg** (after W2, before W4) | - | - | sha256 in `LOOP_STATE` |
| W4 | Stage A fits + read + families | dev box | <= 1 GPU-h or ~3 CPU-h | `L7NS4A_VERDICT.json` |
| W5 | bank extension (sec. 3) | pod CPU + one GPU unit | ~19 CPU-h, ~1 GPU-h | K7-form coverage PASS on 15,000 x 149 |
| W6 | code B; B0 = one A1 forward on CPU to pin the emitting-pass modules and measure the cache bytes/token; then the scene cache | pod GPU units | ~1.7 GPU-h | REPLAY + C-STEP0 PASS; cache index sha256 |
| W7 | gate B mint | pod CPU (<= 4 cores) | ~2 h (ESTIMATED) | PASS tokens |
| W8 | Stage B training (B-s0red, then B-s1) | pod GPU, <= 1 h units | ~3-6 GPU-h cached route | `cv_select.json` |
| W9 | Stage B read + families | pod / dev box | ~1 GPU-h | `L7NS4B_VERDICT.json` |
| W10 | navtest read, ONCE, after the sealed navtest amendment | pod | ~1.7 GPU-h + 1-8 CPU-h | `L7NS4_NAVTEST_VERDICT.json` |

## 6. Temporary data and deletions (PI 2026-11-07)
Delete at the end of the job that made them, by literal absolute path, logged with size: W5's v2ep copies after the frame-bank
bit check (as L7-NS-2 S3 did), chunk dumps after merge, mid-run unit checkpoints after the run's final checkpoint is banked to
HF and verified by sha256. Never delete the bank, the scores, the scene cache before the read is banked, or anything under
`/workspace/r8ns`, `/workspace/refe`, `/workspace/v8proof` or `/workspace/ruled`.

## 7. Risks and UNVERIFIED items
* Stage B's cache size (~2 MB/token ESTIMATED) and the exact emitting-pass tensor list are UNVERIFIED until B0; if the cache does
  not fit, the on-the-fly route costs ~20-33 GPU-h (ESTIMATED) and needs the MM to re-check the GPU share with REFe Level 3.
* The navtest metric cache path on the pod and the families tool's navtest wiring are UNVERIFIED by this agent (X2 scored on
  B_POD, so both exist in some form).
* The frame-copy volume per v2ep file is UNVERIFIED.
* Whether the dev box can re-dump bit-identically today (driver / torch updates since 2026-12-04 02:00) is what C-FAN tests; if it
  fails, the bank is re-dumped and re-scored on one device and the L7-NS-3 comparator re-run on the new bank.
* A1X-C (4-epoch continue) may replace A1: every head here is specific to EMA-12,478's fans.
