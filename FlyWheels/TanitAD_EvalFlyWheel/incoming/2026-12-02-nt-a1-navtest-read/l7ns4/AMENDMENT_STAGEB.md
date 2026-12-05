# Amendment 1 to PREREG L7-NS-4 (card seal 0eacfe751096e7c5497d5c067ac7ab2aea6c0e2f52df32aa153e5479d5527424): Stage B module list, cache, frames, reader
STATUS: **SEALED by the MM (4a3d05) on 2026-12-05, before any Stage B training step or Stage B data.** The sha256 of this file is recorded in `AMENDMENT_STAGEB.sha256.txt` beside it and in `GOALS_AND_CLAIMS.md` row `D-L7NS4-STAGEB-AMEND-1`. The MM's rulings are in sec. F. Drafted by a Sonnet build agent; not run. The card is unchanged. **This amendment changes no bar, no outcome row, no control threshold and no rule of the card.** It closes sec. 15 items 3 and 5 (both "DEFERRED, with a rule": pinned in a dated amendment before any Stage B training step or data) and records one build finding and the reading choices the card leaves open. Code: `package_v2/code/` (`l7ns4b_*.py`; the reader `main` is new); tip `483d691d`. Evidence classes: MEASURED (build, Thor CPU), ESTIMATED, UNVERIFIED.

## A. Sec. 15 item 3: the `score_dec` module list (pinned)
`score_dec` = a deep copy (fresh storage) of A1's emitting-pass decoder `core.decoder` of `ckpt_ema_12478.pt` (**md5 0dcb5056cde01233cb43185d52cb0118**, re-verified on the dev-box copy and on the pod's `r8ns/nt/runs/nt-a1-s0/`), initialised from it. The list is MEASURED from the checkpoint's 188 decoder keys (the real weights load strictly on Thor CPU). `refc.py` at the tip:

| copied, trainable | file:line | shape in A1 |
|---|---|---|
| `traj_proj` | 1796 (used 2873) | Linear 16 -> 384 |
| `time_mlp` (the control path; never `time_embed`) | 2021 (used 2874) | `build_time_mlp(384)` |
| `layers.0..3` = CrossAttnLayer: `cross`, `cross_agent` + `agent_gate`, `bev_wp` (+ gate), `film`, `mlp`, norms | 1804; forward 1605-1632; BEV sampler `refc_bev_coupling.py:157` | d 384, ff 1536, d_bev 96, n_points 8 |
| `r8_mod.proj.0..3` (per-candidate phi, 17 -> 768) | 2520; `refcv8_conditioning.py:376` | 17-wide phi |
| `adaln.0..3` (A1 runs F4) | 2133; `refcv6_diffusion.py:268` | Mish -> Linear 384 -> 768 |

**13,827,880 trainable parameters (MEASURED).** NOT copied (they emit the fan or sit upstream of the cached `kv` / `cond`): `conf_head`, `offset_head`, `control_head`, `cascade.*`, `feat_proj`, `cond_proj`, `ctx_to_cond`, `tgt_*`, `ego_to_cond`, `r8_rc_to_cond`, `r8_sel`, `r8_sub`. Absent in A1 and asserted absent (a copy that would silently drop them is refused): `wp_index`, `box_gate`, `bev_wp.offset_head`. Emitting pass = the last sampler `_decode_ctrl` call (cascade + adaln branch, 2883-2927); its q is tapped after the last layer's adaln (2907-2908). Every other A1 parameter (trunk, perception, map, agents) is frozen and holds no optimiser state (C-REACH (ii), C-FROZEN).

**Cached scene tensors (the cache index):** per token `kv` 416 x 384 (`feat_proj(fmap)`), `cond` 384, `agents` 300 x 384 + `agent_pad`, `bev` 96 x 120 x 64, and the top-32 rows' `phi32`, emitted-fan `x32`, `idx32`, Stage A's 407-column `X32`, `t`; fp16 for `kv`, `agents`, `bev`, fp32 for the rest; **~2.08 MB/token (ESTIMATED from shapes)**. Top-32 only (the decoder has no candidate-candidate interaction, `refc.py:2787-2791`; subset == full within 1e-6, MEASURED on the toy). A separate all-fp32 step-0 fixture (200 bank tokens, all 149 candidates) serves C-STEP0 through A1's own 117 + 32 split passes.

## B. The no-detach finding (build, MEASURED)
A1's cascade does `q = q.detach()` after every layer (`refc.py:2919`). A literal copy therefore gives layers 0-2, `traj_proj`, `time_mlp`, `r8_mod` 0-2 and `adaln` 0-2 **exactly zero gradient** (the trained-from-A1 modules would silently not train). `score_dec` does **not** detach between layers; the forward values are unchanged (so C-STEP0 is unaffected). The launch gate carries a mutation arm that re-adds the detach and must go RED (`G-LIVE/regression_detach`); C-REACH (i) reads it. Side fact: fp32 rounding alone is 3 ulp = 1.1e-5 once |q| ~ 57 (MEASURED on the rig), so the card's absolute 1e-5 for C-STEP0 is tight if A1's q is large; the reader judges the sealed absolute bar and reports `max_abs_q` and `rel` beside it.

## C. Sec. 15 item 5: frames for the 600 new logs
Default as the card says: a read-only copy of the 600 logs' v2ep files from Thor once Thor's scored E3 read has ended (no GPU, no queue change). A pod-side public download stays a PI decision. Placement of every Stage B artifact: `POD_PLACEMENT.md` (peak ~95 GB on the shared A5000 pod, ESTIMATED; the 500 GiB volume size is MEASURED by inference and its enforcement UNVERIFIED).

## D. Choices the card does not fix (none moves a bar; the build's default and why)
1. `score_dec` forward has NO inter-layer detach (sec. B): the only way every copied module can train.
2. The cache stores the top-32 only, fp16 for `kv`/`agents`/`bev`, with an fp32 step-0 fixture: halves the ~2 MB/token bill; C-STEP0 is not judged on a quantised input.
3. One run trains B-s0 and B-RED together (card sec. 13 profile `b-s0red`); B-ID and B-UNTR are read-time arms of B-s0's models (identity pick; step-0 state): same cache pass, no extra run.
4. Warm-up (200 steps, linear) applies to both parameter groups: the card says "warmup 200 steps" without a group.
5. Stream: a seeded permutation per epoch, batches of 8 (last short); a fold model steps on the batch tokens outside its fold (its sub-batch is smaller), the full model on all; the lr schedule follows the stream step: required for ONE pass to serve six models (C-PASS).
6. Candidate dropout: per-candidate Bernoulli keep 0.5 over the 32, >= 1 survivor (best rank restored), mask drawn for the whole stream batch; dropped candidates stay in the forward with zero loss weight (gradient exactly 0.0, tested): GTRS form.
7. Head input = Stage A's 407-column matrix with the q block replaced by `score_dec`'s q (block found by content); z-score statistics from the fitting rows' step-0 features: the card's "d + 23" with Stage A's column layout.
8. `n_heads` 8 is the source default, not recoverable from the checkpoint: a declared lever (`--dec-heads 8`), judged by C-STEP0 (UNVERIFIED for A1 until the fixture runs).
9. cv5m: step 0 is excluded from selection (it is C-UNTR's state); steps {625, 1250, 2500, 5000, 7500} x m; the "epoch" key of `l7ns4_stats.select_cell` carries the step.
10. B-NULL vs B-ADVERSE when (d) fails together with (a)-(c): the table's listed order wins (B-NULL), with `d_also_fails` reported (the card does not say which row wins).
11. Fold rule for the extended bank = rank in sampled order mod 5 (tested: the first 200 logs keep L7-NS-3's folds).
12. Sample and navtest caches are one per inference seed (scene tensors are seed-independent but x32/phi/idx/X32/t differ).
13. ~~The reader `main` is not written~~ **superseded: written** (`l7ns4b_read.py main`, sec. E). `main` / `prepare_b` of the trainer remain verified in parts only (needs the real bank + Stage A kit): UNVERIFIED end to end.
14. The cache for the 5,000 existing tokens is re-run on the dev box and must reproduce the banked fan bit-exactly (C-FAN) before use (K5 device rule); new tokens' fan, labels and cache come from one pass on one device.
15. **(new) In-pool bars (a)-(d) read the cv5m DECISION cell.** Sec. 7: the chosen eligible cell; the arm IS A1 on every held-out read when none is eligible (unchanged). The in-pool bars still need a G and a guard verdict, and sec. 9.4 ("a G that clears its bar while the guard fails is NOT a pass") presupposes G is computed when the guard fails; without this reading B-ADVERSE is unreachable (an ineligible guard-failing cell would force G = 0 and the row would always be B-NULL). So when no cell is eligible, (a)-(d) read the best cell with CI-lo > 0 ignoring the guard (its `guard_ok` decides (d)), else the best cell overall (bar (a) then fails). Tested: every outcome row reachable (`test_read_v2.py`).
16. **(new) "A" in B-HO's paired G_ho(B) - G_ho(A)** = the sealed Stage A arm's own held-out picks (`stageA_read/picks_train{ts}_s{ins}.npz`, banked), read by token. Alternative not built: A-SUB refit on the 20,000-token bank (the (c) comparator) with its own held-out pass. MM to confirm which.
17. **(new) Controls are written, not hand-assembled:** `l7ns4b_read.py make-control` writes C-REACH (every expected evidence key present, every check PASS, every `/regression*` arm FAIL, both profiles), C-LEAKIN (static import check over the six data/head/train/cache/scoredec files + a dynamic run of the feature builder with the metric-cache path made unreadable, bit-identical, zero access attempts), C-PASS (both profiles' G-PASS PASS and regression FAIL; optional live toy re-run) and C-STEP0 (fixture through A1's split passes, plus the rows-permuted mutation which must FAIL). `main` computes C-ID, C-FORM, C-RED, C-UNTR, C-FOLD (incl. disjointness from the 38 scan and 136 navtest logs), C-FROZEN (record before/after + the checkpoint hash now), and reads C-MASK / C-FAN from each cache pass's `C_MASK.json` / `C_FAN.json`. `control.json` carries the seal sha256 and `main` refuses a mismatch. The Stage A hand-built C-REACH rule `endswith("/regression")` would have misjudged `G-LIVE/regression_detach`; fixed.
18. **(new) The gate's tree digest binds `code/`:** the v2 reader lives in `code/`, so the reader and this amendment must be in the tree BEFORE the gate mint.

## E. The reader (what it reads, what it reports)
`l7ns4b_read.py main` (all flags required; refuses without a 64-hex seal sha256; refuses a run record without a gate token): in-pool B-CV on the 800-log bank from `oof_b-sub_s{0,1}.npz` + `cv_select_*.json` + A's nested refit picks; B-HO on the sample for 4 cells (train seed x inference seed) from the full-bank model at the chosen step and the sample caches; paired G_ho(B) - G_ho(A) with CIs; F_train, F_inf; the guard per term; per-term AUC; the outcome by sec. 9.2 with INVALID first. **Families (sec. 11):** LONGITUDINAL, LATERAL and TACTICAL are computed (tactical: G / H_top16, picks changed, own-gated tokens rescued, per-term AUC; the others by the package's paired families tool on the picks files, beside, never deciding); **STRATEGIC is UNAVAILABLE (NAVSIM scores no strategic decision, A1 runs `--no-strategic`; n 0) and LONGITUDINAL distance keeping is UNAVAILABLE (no lead-agent track on the bridge; n 0)**, each named with its reason in the verdict. Tier stamp as Stage A: "T1-family NAVSIM v1.1 PDMS, non-reactive open loop"; in-pool = diagnostic, never a driving number. Estimator: paired log-cluster bootstrap, B 2000, seed 0.

**No bar, outcome row, control threshold or rule of the card changes.**

## F. MM rulings (2026-12-05, sealed with this file)
* **Choices 1-14: ADOPTED as written.**
* **Choice 15: ADOPTED.**
  - The alternative reading forces G = 0 on any ineligible, guard-failing cell. That makes B-ADVERSE unreachable and lets a guard failure read as B-NULL, the milder verdict. The adopted reading keeps the stricter outcome reachable.
  - With the guard failing, (d) fails, so no pass row is reachable either way (sec. 9.4). The max-over-ineligible-cells selection therefore cannot manufacture a pass. It can only decide between two non-pass rows.
  - The held-out arm stays A1 when no cell is eligible (sec. 7, unchanged).
* **Choice 16: ADOPTED: "A" = the sealed Stage A arm's own banked held-out picks** (`stageA_read/picks_train{ts}_s{ins}.npz`), paired by token on the same 4 cells.
  - That is the arm the card pre-registered. It adds no fitting and no researcher degree of freedom.
  - The A-SUB refit is NOT built for B-HO. It stays the (c) comparator in-pool only.
  - ⛔ If any B-HO cell's tokens do not match the banked picks' tokens one to one, that cell is INVALID. It is never re-paired on the intersection.
* **Choice 17: ADOPTED.** Controls are written by `make-control` and verified by `main`. A hand-assembled control is refused.
* **Choice 18: ADOPTED.** The v2 reader (landed d4f3a63a under `stageB_build/code/`) and this sealed file must be in the gate tree before the Stage B mint.
* **Open, and NOT ruled here (a placement question, not a reading rule):** how the ~19 GB of dev-box caches (choice 14, the K5 device rule) reach the pod.
  - `POD_PLACEMENT.md`: a home push is forbidden by SHARING.md, and an HF private relay is an upload.
  - Both are the PI's call. Stage B does not start before that ruling.
