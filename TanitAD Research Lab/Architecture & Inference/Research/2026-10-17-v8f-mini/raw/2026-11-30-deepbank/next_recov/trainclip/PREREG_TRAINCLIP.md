# PREREG_TRAINCLIP (FROZEN by the MM): does the gap between g_eval and g_fit come from the clips or from how the rows are built? (diagnostic beside PREREG_DVKEY and PREREG_CODECARRY)

DRAFT by the instrument builder, 2026-12-17. The MM sets the thresholds and freezes it. It applies only if `codecarry` names CODE-NOT (or CODE-PART, after its own reading).
CPU replays only, no training, no name of another pre-registration changes.

## Why (MEASURED, files named)
* `dvkey/RESULT_DVKEY_{BS,BS4}.json`: g_eval on the 141 eval clips, first scored call, 1,271 aged windows: BS_s0 0.036 [0.019, 0.055], BS_s1 0.033 [0.017, 0.053], BS4_s0 0.055 [0.029, 0.083], BS4_s1 0.041 [0.019, 0.069].
* `bs4r/HEADFIT_*.json`: g_fit on training rows (swapped, p_gt 0.5): BS4_s0 0.724, BS_s0 0.657, BS_s1 0.641. BS4_s1: not measured.
* The two numbers differ in the clips (eval vs training) AND in the rows (training: DAgger-swapped, teacher-forced, batch-built; eval: own aged rollout, own code). This read changes ONLY the clips.

## Measurement
`make_inputs.py` picks 141 training clips (rule in `SELECTION.json`: corpus part, sha256 order, 139 x 101 frames + 2 x 104 frames; 1,271 windows by the eval window rule). The four arms' banked aged argv is replayed with only
tracks, cache, grid and join swapped (`INPUTS.md`), through dvkey's own keyed code path (`offset_replay_resume.py --key` -> `dvkey.py`, unchanged). g, Pearson, skill, r_key as `dvkey_read.py`.
`trainclip_read.py` compares g_train with g_eval of the SAME arm: difference with a 95 % interval, train clips and eval clips resampled independently (B 2000, rng 0; clip question only, one training run per seed).

## Names (per arm pair, seeds 0 and 1). PROPOSED thresholds, the MM may change them before the freeze
| name | condition |
|---|---|
| CLIPS-CARRY | g_train >= 0.25 AND Pearson >= 0.30 on both seeds, AND the lower end of the (g_train - g_eval) interval > 0.10 on both seeds |
| ROWS-CARRY | g_train < 0.10 on both seeds |
| UNRESOLVED | otherwise |
Reported beside, names nothing: share of the gap closed = (g_train - g_eval) / (g_fit - g_eval) (BS4_s1 has no g_fit); mean dv_tgt and dv_hat; r_key.
(Same 0.25 / 0.30 / 0.10 bars as PREREG_DVKEY, so the three names read on one scale.)

## Controls (a failure makes the name BLOCKED; the gate set is in `trainclip_read.py`)
* T0 (replaces K0, there is no banked replay for training clips): the keyed (ci, t0) equal the grid's windows in order, n 1,271, dv and dv_hat finite, no bad call.
* K1 as dvkey: the kinematic base the model was given equals the window's own base to 1e-5 m, and differs from the next window's for most.
* K2: dvkey's single shuffle (bar 0.10) is reported (`K2_value`). dvkey showed 4 to 8 % of single shuffles miss that bar, so the gate is K2b: 5,000 shuffles, |null mean| < 0.02 (share missing 0.10 reported).
* K3 as dvkey: dv_hat := dv_tgt reads g 1.0 and skill 1.0, dv_hat := 0 reads 0.0, exactly.
* P1 argv rule (driver refuses): only the 4 swapped values differ from the banked argv. P2 encoder: the clips are the corpus part (same encoder as eval), recorded in SELECTION.json.
* Instrument test: `selftest_read.py` (synthetic, real grid and join index): a g 0.5 head names CLIPS-CARRY, a noise head ROWS-CARRY, a wrong-order key names BLOCKED. PASS 2026-12-17.

## Meaning (committed, for the MM to confirm)
* CLIPS-CARRY: the head says the gap on clips it was trained on and not on new ones, with eval-style rows. The gap is generalisation across clips. First lever: what makes the head generalise across clips (clip count for the term, regularisation, checkpoint choice on held-out clips); not row construction.
* ROWS-CARRY: even on training clips the head says nothing at the aged scored call, so the 0.6 to 0.7 of g_fit comes from the way training rows are built (swapped, teacher-forced rows; with CODE-NOT the true code is not the carrier, so the next suspects are the swapped ego state and the target's scale). First lever: make the eval-style row a training row (supervise on aged own-rollout windows); a CPU headfit on such rows comes first, then a PI card.
* UNRESOLVED: both contribute. Report the share closed; next cheapest read: 400 clips (about 25 min per arm, ESTIMATED), or the 10k part (other encoder) to separate clips from encoder.
It never changes the name of H-ST-BS-1, H-ST-BS4-1, PREREG_DVKEY or PREREG_CODECARRY.

## Caveats the MM should rule on before the freeze
1. Pool membership is not exposure: 3,000 steps x 64 rows is about 192,000 rows of 985,048 windows (arm argv), so a given clip may have been seen few times at this stage (the init checkpoint saw the pool before). The sampler order is not derived here.
2. Eval-141 has 11 clips inside the parity train set (`cache/eval/meta.json` parity_gate) yet none of the 141 is in `cache_union` (checked: 0 of 141). So "eval clips" are not in this pool.
3. Training tracks start at raw frame 2 (first two rows NaN); windows start at t = 35, so unaffected; K1 would show it.

## Stated guess (HYPOTHESIS)
ROWS-CARRY on both kinds: g_train 0.03 to 0.12, because g_eval is flat 0.03 to 0.06 on all arms and 4 seeds.

## MM rulings at the freeze (2026-12-17T12:18:01Z, before any training-clip replay: out/ empty)
1. Thresholds as proposed above (the PREREG_DVKEY bars 0.25 / 0.30 / 0.10): accepted unchanged.
2. Clips: the corpus part only, by the rule in SELECTION.json. The 10k part is not added: it was encoded by another encoder, so it would mix the clip question with the encoder.
3. Exposure (caveat 1): this read asks 'clips from the arms' training pool against the eval clips', not 'clips the head has seen'. That is a limit of the read; it changes no name.
4. BS4_s1 has no g_fit: its share-closed figure is reported as n/a.
5. It runs only if PREREG_CODECARRY names CODE-NOT, or CODE-PART after the first lever. Under CODE-CARRIES it is not run.
6. Memory: run_trainclip_smoke.cmd first; each step starts at its own cap + 6 GiB free commit (the driver's gate). CPU only.
7. Self-test re-run by the MM at the freeze: selftest_read PASS (CLIPS-CARRY, ROWS-CARRY, BLOCKED by T0).

## Instrument files at the freeze (sha256)
* PREREG_TRAINCLIP_DRAFT.md: 7074511a6ffcb1b5a0d41189a536732e862881556132c0ff965ad4878cebb618
* SELECTION.json: 5711da2ce5819d9b95b310ac72a21285da4b6dc2c9b592ac495d60d340562ea6
* grid_trainclip.json: cbc56e6f1f6eead428515253c8b2f88e6be77e88bf05acf7ae218b70d508c579
* make_inputs.py: 236472b0f10fd9740635306aea73f36811578497edf1d1eb961a5a6a53134729
* trainclip_read.py: c2a91e2dc0b0d1a0188e440e8d75c7c0a3ffd498dd38dea871076b20af94529a
* selftest_read.py: 6baa548dd1bf6d1357758faf69d721c0c53dcf4558c2c724396226c589b215b1
* run_trainclip.py: 169fc696b0b4d0fec18026b4d59f67fbfcef51598350f94cd5adb75995066e10
* argv/BS_s0.txt: c9bbcbf4bcb2e48e9f2ae2179f7fa86fb7ffcef757ab66585d0138a5685658f3
* argv/BS_s1.txt: d6199d0e9756fa46cb4f6b9908d46f58c9501267595e965ebe61ec93829976d3
* argv/BS4_s0.txt: 086c9d65be79fef43a1c0e5cd1c2663402579592032b9839c817d799502f3916
* argv/BS4_s1.txt: 69f8f8dde1ed522c63e5b0afe69f42b7512d6ad50c971caba5be926fa2e8bd23
