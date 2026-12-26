# HANDOFF: the Level 2 card (MM design work; PI go 2026-12-01 ~20:35Z, "Go on Level 2 fully")

**PI go (verbatim option chosen):** *"Go on Level 2 fully: cache visual_ctx for the training pool and queue the GPU training on the dev box after the forecast heads."*
- Memory: `pi-rulings-1201-ens1r-forecast-l2`.
- **Scope of the go:** GPU training on the dev box, queued AFTER the forecast heads (PREREG_VAGT_FORECAST), which themselves wait for the D7 dumps.
- ⚠ **A download is NOT obviously covered.** The option text named caching, not fetching pixels. If the pool needs a pixel download, ask the PI.

## What Level 2 is
- DATA-SCALE §7.5 / SAFE-HEAD §8.3: train `score_dec` + `score_q_mlp` + `score_head` (C1's scorer) on C1's frozen trunk output `visual_ctx` [7,680, 256], with the trunk frozen and detached.
- Level 1 (the heads only, on frozen `s`) is exhausted:
  - DATA-SCALE NULL-CV at 35-185 logs, best step 0, learning curve −1.35 to −1.52 (`H-REFE-DATASCALE-1`);
  - the veto use was ELIMINATED (`D-SAFEVETO-DS-1`): zeroed-pick AUC 0.77 ≈ C1's own 0.76, NC 0.66.
- **The honest prior, to go in the card's §0:** D-SAFEVETO-DS-1 concluded that C1's score features lack the missing information, and that NC needs NEW information (agent forecasting).
  - Level 2 can only help if `score_dec`, re-trained on `visual_ctx`, extracts information that the frozen `s` lost.
  - It is a real but uncertain lever. State that as written.

## Facts measured this session (2026-12-01, ENS read)
- C1's navtest safety misses: **1,222** picks (a passing proposal existed). **952 are unsafe as planned**, 270 tracker-induced.
  - Definition: PLAN_REFE_9455 §1.2. Source: `PK/raw/2026-11-27-ensscore/read/out/read_ENS1.json`.
  - This is Level 2's target population.
- Head re-weighting (ENS1, ENS-MIN) moves decisions by about ±0.2 pts. ENS-MIN shows that conservatism trades away EP (−0.185, separated).
  - ⇒ Level 2's guard G must be strict on EP. The PI's aim is progress without safety loss.

## Open design questions the card must settle (decide BEFORE any number)
1. **Pool / pixels.** FEASIBILITY_L2 (`PK/raw/2026-11-26-refe-next/FEASIBILITY_L2.md`) says navtrain 4-camera pixels are mostly not local (77.5 GB, re-creatable, not on HF).
   - Check first: do the VDAC-TRK POOL50 key frames (`F:/vdactrk_frames`, 49,841 keys, 524 logs; HC40 excluded) carry all 4 cameras at C1's input resolution?
   - If yes, they are a no-download training pool (navtrain or trainval? check against navtest-log exclusion and C1's own training set: likely in-sample for C1, as HC40 is, D9).
   - The DATA-SCALE cache `F:/safehead_cache` is READ-ONLY for us. It holds `s`, not pixels.
2. **Labels.** Fresh C1 64-proposal forwards on the pool, plus tracked NAVSIM labels (CPU; `navsim-crun` venv). The DATA-SCALE pipeline (`refe/safehead_data.py`, `datascale` scripts) shows the route.
3. **Cache vs on-the-fly.** 3.93 MB/token bf16: 10k tokens = 39 GB. Free now: C 37 G, E 24 G, F 32 G (F keeps a 20 GB floor).
   - An on-the-fly frozen-trunk forward per step (VAGT's pattern, ~3.7 s/step at batch 8) computes the identical input with no storage.
   - The PI's option text said "cache". If the card chooses on-the-fly, say why, since the computed quantity is identical.
4. **Selection / read.** Reuse DATA-SCALE's machinery (5-fold log CV, `cv5m` noise-margin rule, OOF guard on NC/DAC/TTC/EP/C), with a seed replicate and a deliberate-regression arm (e.g. labels deranged).
   - Navtest is read once, only if CV-eligible. Bars P1, P2 0.2316, G strict on all five (EP included), R. Four families.
5. **Launch gate:** new profiles plus G-DVB entries for every new flag, landed only after the running arms finish (closure change).

## GPU queue (as of 20:35Z)
VDAC-TRK s1 (from 19:13Z, ~10.7 h) → VAGT shuf (relaunched 20:20Z, FCFS) / VDAC-TRK dump / VAGT dump → forecast heads (3) → **Level 2** → ENS1r (deferred, PI).

## Feasibility answered (2026-12-02, agent inventory; `level2/FEASIBILITY_LEVEL2.md`)
- **No-download pool: 7,760 tokens.** These are the DATA-SCALE cache tokens (`F:/safehead_cache`, read-only) whose 4-camera frames are local: the 2,272 parent tokens plus the 5,488 x150 tokens that intersect the VDAC-TRK frame index.
  - `props` (20×3), `logits`, `s` and the tracked `tr_*` labels already exist, so the labels are REUSED. No fresh proposal forward or labelling is needed.
  - About **823 tokens in 17 logs are outside C1's training set** (P7 reserve, INHERITED). Report them as a stratum.
- POOL50 has no C1 proposals. Its labels would need the 7 GB metadata re-stream, or a DB route covering only 97 logs locally. Not the default.
- **Trunk on the fly:** 0.46 s/token at batch 8 (VAGT log), about 1 h per epoch over 7,760 tokens. A cache would be 30.5 GB, which does not fit E:.
  - The card should choose on the fly, and state that the computed input is identical to the PI's "cache" wording.
- **Control to put first** (agent's recommendation, adopted): the frozen trunk's `visual_ctx` plus the cached `props`, through `score_trajectories`, must reproduce the cached `logits`. That proves the on-the-fly input is C1's.
- Selection/read: mirror DATA-SCALE's 5-fold log CV (`cv5m`, OOF guard on NC/DAC/TTC/EP/C), plus a seed replicate and a RED arm; navtest read once, only if CV-eligible.
  - Navtest needs C1's `visual_ctx` on 12,146 tokens (on the fly, GPU about 1.5-3 h). The picks are read on the banked C1 64-proposal tables, then CTRL-T on the harness.
