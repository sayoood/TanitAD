# READ_DRIVER_REPORT: vagt_check_run.py (B3 + the numpy half of B4)

Card: `vagt/card/PREREG_VAGT_TRK.md`, sha256 `3379186499a17de2...1145` (re-hashed; the driver refuses to run if it differs). Fixtures only: no head, no real HC40/navtest head number exists.
Evidence tags: `[M]` measured here (artifact in `vagt/read/logs/`); `UNVERIFIED` = not run / not checkable here.

## Stages (all in `vagt_check_run.py`)
| stage | card | what it does |
|---|---|---|
| `make-spec` | §3, §13 | arm spec JSON. HC40 phase 1: `GT0-map` (label side, map logic), `VA-GT0` (MF-T, head BEV range), `A0-HC40` (CV), `HA-s0@tau`, `HA-s1@tau` x 10-point grid. Phase 2 (after CALIB): VA, VA-SHIFT3 (+3 m along ego y), VA-CV, VA-SHUF, VA-r. navtest: VA, VA-r, VA-SHUF, VA-GT0 (needs CALIB + sha) |
| `bits` | §14 B3 | sharded (`--shard i/n`), resumable (part files), per-proposal NC/TTC scores per arm via `vagt_checker` (MF-T for every arm that is read; `mapfree` must be an explicit bool or the spec is refused). Skips the map step unless a map-logic arm needs it. Dedupes identical agent sets across taus. A changed spec in an existing out dir is refused |
| `calibrate` | §6, §7, §11 | tau rule D5 in exact `Fraction` arithmetic (target miss <= 0.25 over ALL proposals' camera-visible failures; fallback = smallest tau with e_fa <= 0.20 + e_fa_floor = `TARGET_MISSED`; else CAL-NULL; step 4 CAL-NULL on no gain > 1e-9), ranking guard g1-g3, next-arm rule. Writes `CALIB.json` + `CALIB.sha256`. Refuses unless gate F2 reads `OUTCOME 2 STANDS (map-free)` (it does today) and unless the full 3,482-token list is covered (`--subset-ok` = FIXTURE, then `full_hc40_list: false`) |
| `controls` | §5 | CTRL-GT0 (+ regression arm), CTRL-RL, CTRL-NOMAP (+ regression arm), CTRL-MONO (i). Functions with tests: CTRL-ID, CTRL-MONO (ii), CTRL-PLAN, CTRL-DET, C-SHUF, C-SHIFT |
| `read` | §9-§11 | navtest read: paired log-cluster bootstrap (10,000, seed 20260927, 136 logs), P1 P2 M G R X, outcome ladder 1-10 + UNNAMED, capture ratio, switched split, every separated-worse row, picks export. REFUSES unless CALIB.json exists, its sha256 equals `--calib-sha256`, the sidecar agrees, the bits were built under that sha, and every arm's tau equals CALIB's |
| quality functions | §6 | veto quality on C1's picks, perception recall/precision at 2 m (class / bearing / range), surplus drops, forecast ADE/FDE vs two CV baselines. Implemented, no CLI, no unit test beyond import |

Head dump format (B2 `vagt_dump.py` must emit it): see the module docstring.

## Results `[M]` (fixtures)
- `tests/test_analysis.py` (numpy): **27 passed**. Hand-computed tau-rule boundaries (0.25 and 0.23 exact), the guard (g1 / g2 / g3 each; the fabricated R_P win with a new separated-worse TTC row gives agg32; the exception when agg32 shares the row), every ladder branch, refusals, and **the analysis path reproduces GATE_F2.json `d0m|agg32` exactly** (point 2.2626, lo 1.8085, hi 2.7413, 520 switched, dTTC; and the pdac*p_ep point) from the merged F2 dump through this driver's loaders, ranking, pick and Boot. CTRL-ID on the real navtest table: 12,146/12,146, mean 92.5548.
- `tests/test_navsim.py` (NAVSIM venv, real caches): **7 passed**, 316 s.
- **CTRL-GT0 PASS: 19,200/19,200 NC and 19,200/19,200 TTC** on the first 300 sorted navtest tokens vs ttcveto d0; the +3 m regression arm reads 13,455 / 13,348 of 19,200 (breaks it). CTRL-RL 19,200/19,200. CTRL-NOMAP 2,048/2,048, regression arm raised on 13/16 tokens. CTRL-MONO (i) 0 violations on 16 HC40 tokens (297 map-logic vetoes, 297 MF-T vetoes: no extra false alarm on those tokens). `logs/CONTROLS_fixture.json`.
- **Perfect-head fixture vs gate F2** (`logs/PERFECT_HEAD_REPRO.json`; SUBSET40 = first 20 sorted + first 20 d0m-switching navtest tokens; dPDMS x100 over the subset, NOT the population): F2 d0m|agg32 on the subset 25.544 (20 switched); adapter GT0-MFT 25.544 (20 switched, bits 100 % equal to d0m); **perfect head through the head path 21.196 (19 switched) = 0.83 of it**, bits 95.2 % NC / 92.0 % TTC equal; the +3 m shifted perfect head 1.548 (< 0.5 x); null head **0.0, 0 switched** (agg32). Under pdac*p_ep a null head is not delta 0 (-4.43): the identity is the agg32 / C1 rule of CTRL-ID.
- HC40 end-to-end on 16 cached tokens with graded fixture heads: tau rule, guard, next-arm rule, CALIB + sha sidecar all run (`logs/HC40_SMOKE_CALIB.json`: TARGET, tau 0.10, R* agg32). The navtest read refuses that CALIB (subset) unless `--allow-subset`. A navtest fixture read ran to an outcome (`logs/NAVTEST_FIXTURE_READ.json`, PROVISIONAL: controls not supplied). These are plumbing checks, not results.

## Findings that change the instrument (found by running it on real caches)
1. **The metric cache holds 51 maps (0 .. 5.0 s) and the TTC loop reads index up to 49; the label stores keep 8 key frames (4.0 s).** With the store's `sc_fut`, CTRL-GT0 read 744/768 NC and 703/768 TTC. The driver builds its own GT0 agents from the pickle with 10 key frames (`LabelSource.agents`).
2. **NAVSIM's scene loader does not stop at a `scene_token` boundary**; `hc40_lib.future_idx` does. Token `000926dd...` had agents in the cache at all 51 steps but 1 future frame in `hc40_lib`'s view (1,670 presence differences). The driver takes the next 10 frames of the log.
3. **The HC40 metric caches no longer exist** (the B2B driver deletes a log's cache after tracked scoring; only 20 g0-gate tokens survive in `g0mc/cache_rebuilt`, none in the token list). A real HC40 sweep needs `mc_build_hc40.py` per log first (8 tokens per log took 12-30 s). `VAGT_HC40_MC` points the driver at a cache root.
4. GT0 on HC40 uses the pickle route for all 40 logs (as navtest, D13), not the DB store for the 13 DB logs: the scorer's own frame sequence.

## Interpretations taken (stricter reading where the card is ambiguous; FLAG for the MM)
- `vis` = GT0 map-logic flags on ALL GT0 agents (no BEV clip); `e_fa_floor` and VA-GT0 use the head BEV range [-32,72) x [-32,32).
- A0-HC40 uses no BEV range (a0 as defined in gate F). VA-SHIFT3 is +3.0 m along ego y; the CTRL-GT0 regression arm also shifts y.
- The tau rule compares exact fractions (inclusive at 0.25 and at the cap).
- CAL-NULL (step 3 or 4) sets `navtest_allowed: false`: the navtest stage refuses (outcome 3).
- C-SHUF "vehicle recall": a GT vehicle matched one-to-one (greedy by distance, 2 m) by a predicted VEHICLE-class agent, |x| < 40 m.
- Outcome 4 ADVERSE is tested before 5 TRADE-DAC, so DAC plus any other separated-worse row is ADVERSE. "No harm" in outcome 6 = G holds on all five.
- A fixture perfect head cannot reproduce F2 exactly through the head path (8 key frames, CV tail, no presence mask): 0.83 of the F2 subset gain. The exact identity is the adapter (`gt_sc`) route.

## UNVERIFIED / not done (work items)
- Real head dumps: the format is defined here; `vagt_dump.py` (B2) is not built. CTRL-PLAN / CTRL-DET are functions tested on fixtures, with no CLI.
- **CTRL-T** and **the four families** (§10): not implemented here; `read` reports PENDING and exports `picks_navtest.npz`. `run_fam_chain_ds.sh` is not in the repo tree I grepped (location UNVERIFIED): a missing instrument, so a work item.
- The 45 time-shifted tokens subset: list not supplied, reported UNMEASURED.
- ZG, the launch gate, a real CTRL-DET second pass: external (`--external` JSON of PASS/FAIL).
- Full-scale cost: about 12 evaluations per token at about 0.4 s plus a 0.5 s simulation per token; not run (UNVERIFIED against the card's 4 h / 2-3 h).
- `controls` ran at n_nomap = n_mono = 16 (only 16 HC40 caches existed); the card's 100 needs rebuilt caches.

## How to run (NAVSIM venv, PYTHONPATH as in the task)
`make-spec --set hc40 --phase 1 --s0 .. --s1 .. --out spec1.json` -> `bits --set hc40 --spec spec1.json --out D --shard i/3` (x3) -> `calibrate --bits D --out CALIB.json` -> MM registers `CALIB.sha256` -> `make-spec --set navtest --s0 .. --s1 .. --shuf .. --calib CALIB.json --calib-sha256 <sha>` -> `bits --set navtest ...` -> `read --bits D --calib CALIB.json --calib-sha256 <sha> --controls CONTROLS.json --out READ.json`.
Test cache fixture: `build_fixture_cache.cmd` re-creates `fixtures/mc_hc40` (deleted after the run).
