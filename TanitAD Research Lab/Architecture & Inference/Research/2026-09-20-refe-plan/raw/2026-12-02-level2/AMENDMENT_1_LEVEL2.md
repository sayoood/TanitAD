# PREREG_LEVEL2 AMENDMENT 1: build-time readings pinned before any Level 2 number (MM, 2026-12-02)

**Status:** a dated amendment to the FROZEN card `PREREG_LEVEL2.md` (sha256 `fb33a40a…`), frozen by sha256 in `AMENDMENT_1_LEVEL2.sha256`.
- **Made before any Level 2 number exists.** The build ran only CPU unit tests on a tiny synthetic model (49 PASS, MM re-run). No real C1 forward, CTRL-REPRO run, training, OOF table or navtest read exists.
- **No bar, arm, pool, fold, step grid, lr or outcome changes.** It fixes what the card left open, and corrects one label description.

## 1. Pool, sealed (MEASURED, `build/index_l2/`)
- **7,760 tokens in 107 logs** (parent 2,272 in 35 logs; x150 5,488 in 72 logs). sha256 `55b07a8ec41e91f3d51a38b86660f65f96c053867887259ff6ee6106ce1a326e`. This equals the card's number.
- Folds (log name sorted, mod 5): 1,356 / 1,858 / 1,282 / 1,230 / 2,034 tokens.
- CTRL-LEAK PASS against 136 navtest logs and 12,146 tokens.
- Out-of-sample stratum: **823 tokens in 11 logs**. The feasibility note said 17 logs for the same 823 tokens; the sealed index is the record.
- Parent frame names are image tokens. They map to frames through the VDAC-TRK frame index, or else the local nuPlan DB; all 2,272 resolve.

## 2. Readings fixed now
1. **Soft labels:** `tr_nc` and `tr_ddc` take the values {0, 0.5, 1} (NAVSIM scores some non-at-fault cases 0.5). The card's "binary targets" is corrected: **every row uses its tracked value as the qfl target** (soft qfl form); only EP was described as soft.
2. **Trunk passes:** one launch is one seed. Training runs as **two shared passes:** `--arms s0,red` (seed 0) and `--arms s1` (seed 1). The extra launch-gate profile is `refe_l2_s0red`.
   - Arithmetic is unchanged; the cost is one more trunk pass (≈ +2 GPU-h ESTIMATED).
   - **OOF scoring** runs as one trunk pass over all saved steps of both runs, not four passes.
3. **Trunk precision, scorer precision and calibration source:** the card named none. They are fixed by **CTRL-REPRO's sweep, run before any training**, over this declared list, in this order:
   - (a) trunk bf16 / scorer fp32 / calib from `F:/vdactrk_meta/calib_table_564.json`;
   - (b) trunk fp32 / scorer fp32 / the same calib.
   - The **first** setting that PASSes the card's CTRL-REPRO bar (argmax agreement ≥ 99 %, median max-|Δlogit| ≤ 0.01) is used for training, OOF and navtest alike. **None passes ⇒ INVALID.**
   - This choice uses only the cached C1 logits (a fidelity check), never a label or an outcome.
4. **CTRL-STEP0 tolerance:** parameters exactly equal to C1's, and logits within **1e-5** (two module objects with identical weights differ by about 5e-7 in float32).
5. **Venv:** real runs use `C:/Users/Admin/venvs/driverl-eval` (torch with CUDA, cv2 4.11.0 MEASURED). The `tanitad` venv has no cv2 and is used for CPU tests only.
6. **Build still owed before the navtest read** (§4.2): the navtest seam pass with the two L2 scorers and its CTRL-DET. It is built only if L2_s0 is CV-eligible, and before any navtest token is scored.
7. **No resume:** a crashed run is moved aside and restarted from step 0, as every arm of this programme does.
